"""Turn each CLI's machine output into (content, usage) or a typed error.

Shapes come from real captures (tests/cli_bridge/fixtures):

* codex exec --json      -> JSONL: thread.started, item.completed{agent_message},
                            turn.completed{usage}; failures as error / turn.failed.
* copilot -p --output-format json -> JSONL session events: assistant.message,
                            assistant.usage, session.error, and a final ``result``.
* claude -p --output-format json  -> one JSON object: result, is_error, usage.

A parser never invents a completion: no content means an exception.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


class CliOutputError(Exception):
    """The CLI's output was empty, truncated or not in the expected shape."""


class CliUnavailableError(Exception):
    """The CLI cannot serve requests (binary missing, not signed in, quota/auth)."""


class CliRunError(Exception):
    """The CLI ran and reported an error that is not an availability problem."""


@dataclass(frozen=True)
class Completion:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


# Messages that mean "this CLI cannot serve you right now", not "this request failed".
_UNAVAILABLE_RE = re.compile(
    r"not logged in|log ?in required|please (run )?(/)?login|logged out|sign in|"
    r"authenticat|unauthori[sz]ed|invalid api key|invalid x-api-key|"
    r"credential|quota|exceeded your|billing|subscription|payment required|"
    r"no supported model",
    re.IGNORECASE,
)


def is_unavailable_message(message: str) -> bool:
    return bool(_UNAVAILABLE_RE.search(message))


def _classify(message: str) -> Exception:
    if _UNAVAILABLE_RE.search(message):
        return CliUnavailableError(message)
    return CliRunError(message)


def _json_lines(text: str, cli: str) -> list[dict]:
    events: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CliOutputError(f"{cli}: line {lineno} is not JSON: {line[:120]!r}") from exc
        if isinstance(obj, dict):
            events.append(obj)
    if not events:
        raise CliOutputError(f"{cli}: no JSON events in output")
    return events


def _int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


# ---------------------------------------------------------------- codex


def parse_codex(stdout: str, last_message: str | None = None) -> Completion:
    """Parse ``codex exec --json`` JSONL; ``last_message`` is the -o file, if any."""
    events = _json_lines(stdout, "codex")
    texts: list[str] = []
    final: str | None = None
    usage: dict | None = None
    error: str | None = None
    for ev in events:
        kind = ev.get("type")
        if kind == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                texts.append(item["text"])
                if item.get("phase") == "final_answer":
                    final = item["text"]
        elif kind == "turn.completed":
            usage = ev.get("usage") or {}
        elif kind == "turn.failed":
            err = ev.get("error") or {}
            error = str(err.get("message") or err or "turn failed")
        elif kind == "error":
            error = str(ev.get("message") or "error")
    content = final if final is not None else (texts[-1] if texts else None)
    if content is None and last_message:
        content = last_message
    if error is not None and not content:
        raise _classify(error)
    if usage is None:
        raise CliOutputError("codex: output ended without turn.completed (truncated?)")
    if not content:
        raise CliOutputError("codex: turn completed without an agent_message")
    return Completion(
        content=content,
        prompt_tokens=_int(usage.get("input_tokens")),
        completion_tokens=_int(usage.get("output_tokens")),
    )


# ---------------------------------------------------------------- copilot


def parse_copilot(stdout: str) -> Completion:
    """Parse ``copilot -p --output-format json`` session-event JSONL."""
    events = _json_lines(stdout, "copilot")
    messages: list[dict] = []
    prompt_tokens = completion_tokens = 0
    errors: list[dict] = []
    result: dict | None = None
    for ev in events:
        kind = ev.get("type")
        data = ev.get("data") or {}
        if kind == "assistant.message":
            if isinstance(data.get("content"), str) and data["content"]:
                messages.append(data)
        elif kind == "assistant.usage":
            prompt_tokens += _int(data.get("inputTokens"))
            completion_tokens += _int(data.get("outputTokens"))
        elif kind == "session.error":
            errors.append(data)
        elif kind == "result":
            result = ev
    if errors and not messages:
        err = errors[-1]
        message = str(err.get("message") or err.get("errorType") or "copilot error")
        status = _int(err.get("statusCode"))
        if status in (401, 402, 403, 429) or str(err.get("errorType")) in (
            "quota",
            "authentication",
            "authorization",
            "rate_limit",
        ):
            raise CliUnavailableError(message)
        raise _classify(message)
    if result is None:
        raise CliOutputError("copilot: output ended without a result event (truncated?)")
    if not messages:
        raise CliOutputError(
            f"copilot: no assistant.message (exitCode={result.get('exitCode')!r})"
        )
    # The answer is the last model call's message; a call split at reasoning
    # boundaries shares one apiCallId across its chunks.
    last = messages[-1]
    call_id = last.get("apiCallId")
    if call_id:
        content = "".join(m["content"] for m in messages if m.get("apiCallId") == call_id)
    else:
        content = last["content"]
    return Completion(content=content, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


# ---------------------------------------------------------------- claude


def parse_claude(stdout: str) -> Completion:
    """Parse ``claude -p --output-format json`` (one JSON object)."""
    text = stdout.strip()
    if not text:
        raise CliOutputError("claude: empty output")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        # Not JSON at all: claude prints plain-text errors (e.g. login) this way.
        if _UNAVAILABLE_RE.search(text):
            raise CliUnavailableError(text[:500]) from exc
        raise CliOutputError(f"claude: output is not JSON: {text[:120]!r}") from exc
    if not isinstance(obj, dict) or obj.get("type") != "result":
        raise CliOutputError("claude: JSON is not a result object")
    result = obj.get("result")
    if obj.get("is_error"):
        message = str(result or obj.get("subtype") or "claude error")
        status = _int(obj.get("api_error_status"))
        if status in (401, 402, 403, 429):
            raise CliUnavailableError(message)
        raise _classify(message)
    if not isinstance(result, str) or not result:
        raise CliOutputError(f"claude: no result text (subtype={obj.get('subtype')!r})")
    usage = obj.get("usage") or {}
    prompt = (
        _int(usage.get("input_tokens"))
        + _int(usage.get("cache_creation_input_tokens"))
        + _int(usage.get("cache_read_input_tokens"))
    )
    return Completion(
        content=result,
        prompt_tokens=prompt,
        completion_tokens=_int(usage.get("output_tokens")),
    )
