"""OpenAI-compatible chat-completions front for the codex / copilot / claude CLIs.

Text only. Requests that carry tools are refused (the CLIs run with tools and
MCP off, so a tool call could never be honoured). ``stream=true`` is emulated:
the CLI runs to completion, then the whole answer goes out as one SSE chunk
followed by ``data: [DONE]``.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import MODELS, BridgeConfig
from .parsers import CliOutputError, CliRunError, CliUnavailableError, Completion
from .runners import BadRequestError, CliRunner, CliTimeoutError

HEALTH_CACHE_S = 60.0

log = logging.getLogger("cli_bridge")


def _error(status: int, code: str, message: str, etype: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": etype or code, "code": code}},
    )


def _completion_body(model: str, completion: Completion, cid: str, created: int) -> dict:
    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion.content},
                "finish_reason": "stop",
            }
        ],
        "usage": _usage(completion),
    }


def _usage(c: Completion) -> dict:
    return {
        "prompt_tokens": c.prompt_tokens,
        "completion_tokens": c.completion_tokens,
        "total_tokens": c.prompt_tokens + c.completion_tokens,
    }


def _sse(model: str, completion: Completion, cid: str, created: int):
    chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": completion.content},
                "finish_reason": "stop",
            }
        ],
        "usage": _usage(completion),
    }

    async def gen():
        yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return gen()


def create_app(config: BridgeConfig, runner: CliRunner | None = None) -> FastAPI:
    runner = runner or CliRunner(config)
    app = FastAPI(title="cli-bridge", docs_url=None, redoc_url=None, openapi_url=None)
    slots = {m: asyncio.Semaphore(config.max_inflight[m]) for m in MODELS}
    health_cache: dict[str, Any] = {"at": 0.0, "models": None}
    # One refresh at a time: concurrent stale /health calls share one CLI probe.
    health_lock = asyncio.Lock()
    expected = f"Bearer {config.api_key}".encode()

    def _authorized(request: Request) -> bool:
        got = request.headers.get("authorization", "").encode()
        return hmac.compare_digest(got, expected)

    @app.get("/health")
    async def health():
        async with health_lock:
            now = time.monotonic()
            if health_cache["models"] is None or now - health_cache["at"] > HEALTH_CACHE_S:
                health_cache["models"] = await runner.login_status()
                health_cache["at"] = time.monotonic()
        return {"status": "ok", "models": health_cache["models"]}

    @app.get("/v1/models")
    async def models(request: Request):
        if not _authorized(request):
            return _error(401, "invalid_api_key", "missing or invalid bearer token")
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "created": 0, "owned_by": "cli-bridge"} for m in MODELS],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if not _authorized(request):
            return _error(401, "invalid_api_key", "missing or invalid bearer token")
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return _error(400, "invalid_request", "body is not JSON")
        if not isinstance(body, dict):
            return _error(400, "invalid_request", "body must be a JSON object")
        if body.get("tools") or body.get("functions"):
            return _error(
                400,
                "tools_unsupported",
                "cli-bridge is text-only: tools/functions are not supported",
                "invalid_request_error",
            )
        model = body.get("model")
        if model not in MODELS:
            return _error(404, "model_not_found", f"unknown model {model!r}; use one of {list(MODELS)}")
        try:
            prompt = runner.prepare(model, body.get("messages") or [])
        except BadRequestError as exc:
            return _error(400, exc.code, str(exc), "invalid_request_error")

        slot = slots[model]
        try:
            await asyncio.wait_for(slot.acquire(), timeout=config.queue_timeout_s)
        except asyncio.TimeoutError:
            return _error(
                429,
                "queue_timeout",
                f"{model}: {config.max_inflight[model]} call(s) in flight, waited {config.queue_timeout_s:g}s",
                "rate_limit_error",
            )
        try:
            completion = await runner.run(model, prompt)
        except BadRequestError as exc:
            return _error(400, exc.code, str(exc), "invalid_request_error")
        except CliUnavailableError as exc:
            return _error(503, "cli_unavailable", str(exc), "service_unavailable")
        except CliTimeoutError as exc:
            return _error(504, "cli_timeout", str(exc), "timeout")
        except (CliRunError, CliOutputError) as exc:
            return _error(502, "cli_error", str(exc), "api_error")
        except OSError as exc:
            # Popen failed: binary removed after it was resolved, not executable, ...
            log.warning("%s could not be started: %s", model, exc)
            return _error(503, "cli_unavailable", f"{model}: the CLI could not be started", "service_unavailable")
        except ValueError:
            log.exception("%s: unexpected ValueError", model)
            return _error(500, "internal_error", f"{model}: internal error", "api_error")
        finally:
            slot.release()

        cid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if body.get("stream"):
            return StreamingResponse(_sse(model, completion, cid, created), media_type="text/event-stream")
        return _completion_body(model, completion, cid, created)

    return app
