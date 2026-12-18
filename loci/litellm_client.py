"""The one OpenAI-compatible client Loci uses: ``/v1/chat/completions`` and ``/v1/embeddings``.

The LiteLLM proxy by default; ``base_url`` points it at any other OpenAI-compatible server (Ollama's ``/v1``).
Stdlib only. Where Loci's own calls go is decided in ``mcp/llm_gateway.py``."""
import json, os, time, urllib.request, urllib.error
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

LITELLM_PROXY_URL = os.getenv("LOCI_LITELLM_PROXY_URL", "http://localhost:4000")
LITELLM_API_KEY = os.getenv("LOCI_LITELLM_API_KEY", "")
LITELLM_TIMEOUT_S = float(os.getenv("LOCI_LITELLM_TIMEOUT_S", "30"))

@dataclass
class LiteLLMResponse:
    model: str; content: str; prompt_tokens: int; completion_tokens: int; total_tokens: int; latency_ms: float; raw: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> Dict[str, Any]:
        return {"model": self.model, "content": self.content, "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens, "total_tokens": self.total_tokens}, "latency_ms": round(self.latency_ms, 1)}

CLIENT_NAME = "loci-mcp"    # sent as x-loci-client, which the proxy's callbacks read


class LLMHTTPError(ValueError):
    """The endpoint answered with an HTTP error status."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(f"LiteLLM proxy error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def endpoint_url(base_url: str, path: str) -> str:
    """``base_url`` + ``/v1/...``; a base that already ends in ``/v1`` is accepted."""
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return f"{base}{path}"


def post_json(url: str, body: Dict[str, Any], *, api_key: Optional[str] = None, timeout: Optional[float] = None,
              headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """POST JSON, parse the JSON reply. ``api_key=None`` means the proxy key; ``""`` sends none."""
    payload = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(payload)), "x-loci-client": CLIENT_NAME}
    key = LITELLM_API_KEY if api_key is None else api_key
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=payload, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=LITELLM_TIMEOUT_S if timeout is None else timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMHTTPError(e.code, e.read().decode("utf-8", errors="replace")) from e


def get_json(url: str, *, api_key: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    """GET a JSON object. ``api_key=None`` means the proxy key; ``""`` sends none."""
    key = LITELLM_API_KEY if api_key is None else api_key
    hdrs = {"x-loci-client": CLIENT_NAME}
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def create_embeddings(model: str, inputs: List[str], *, base_url: Optional[str] = None, api_key: Optional[str] = None,
                      timeout: Optional[float] = None, metadata: Optional[Dict[str, Any]] = None,
                      headers: Optional[Dict[str, str]] = None) -> List[List[float]]:
    """One vector per input, in input order. Raises on an HTTP error or a short or malformed reply."""
    body: Dict[str, Any] = {"model": model, "input": list(inputs)}
    if metadata:
        body["metadata"] = metadata
    raw = post_json(endpoint_url(base_url or LITELLM_PROXY_URL, "/v1/embeddings"), body, api_key=api_key,
                    timeout=timeout, headers=headers)
    data = raw.get("data") or []
    if len(data) != len(inputs):
        raise ValueError(f"{len(data)} vector(s) for {len(inputs)} input(s)")
    return [list(d["embedding"]) for d in sorted(data, key=lambda d: d.get("index", 0))]


def call_litellm_proxy(model: str, messages: List[Dict[str, str]], max_tokens: Optional[int] = 1024,
                       temperature: Optional[float] = 0.0, metadata: Optional[Dict[str, Any]] = None,
                       extra_body: Optional[Dict[str, Any]] = None, base_url: Optional[str] = None,
                       api_key: Optional[str] = None, timeout: Optional[float] = None) -> LiteLLMResponse:
    """One chat completion. ``max_tokens=None`` / ``temperature=None`` leave the server's default."""
    body: Dict[str, Any] = {"model": model, "messages": messages}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if metadata:
        body["metadata"] = metadata
    if extra_body:
        body.update({k: v for k, v in extra_body.items() if k not in body})
    t0 = time.monotonic()
    raw = post_json(endpoint_url(base_url or LITELLM_PROXY_URL, "/v1/chat/completions"), body,
                    api_key=api_key, timeout=timeout)
    latency_ms = (time.monotonic() - t0) * 1000
    
    # Extract content robustly across multiple response shapes
    content = ""
    
    # Try 1: choices[0].message.content as a string
    if "choices" in raw and raw["choices"] and isinstance(raw["choices"], list):
        choice_obj = raw["choices"][0]
        if isinstance(choice_obj, dict):
            message = choice_obj.get("message")
            if isinstance(message, dict):
                # Try 1: Direct string content
                msg_content = message.get("content")
                if isinstance(msg_content, str) and msg_content.strip():
                    content = msg_content
                # Try 2: Content as a list of blocks (Anthropic via LiteLLM)
                elif isinstance(msg_content, list) and msg_content:
                    text_parts = []
                    for block in msg_content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text")
                            if text:
                                text_parts.append(text)
                    if text_parts:
                        content = "".join(text_parts)
                
                # Try 3: reasoning_content field
                if not content:
                    reasoning = message.get("reasoning_content") or message.get("reasoning")
                    if isinstance(reasoning, str) and reasoning.strip():
                        content = reasoning
            
            # Try 4: Legacy completion shape (choices[0].text)
            if not content:
                text = choice_obj.get("text")
                if isinstance(text, str) and text.strip():
                    content = text
    
    usage = raw.get("usage", {})
    return LiteLLMResponse(model=raw.get("model", model), content=content, prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0), total_tokens=usage.get("total_tokens", 0), latency_ms=latency_ms, raw=raw)


def check_proxy_health(url: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    """Two cheap probes. ``reachable`` says whether anything answered; ``status`` says how it went.

    1. ``GET <url>/health/liveliness`` (no key): is the proxy up at all?
    2. ``GET <url>/v1/models`` with the key: does the proxy accept the key?

    ``/health`` is deliberately not used: with a valid key LiteLLM calls every configured model deployment from it,
    which takes far longer than ``timeout`` and made a healthy proxy look unreachable.

    ok            both probes answered 2xx
    auth_required /v1/models answered 401/403: the proxy is up but wants a (valid) key (set LOCI_LITELLM_API_KEY)
    error         any other HTTP status, or an unexpected failure
    unreachable   no HTTP answer at all (connection refused, DNS, timeout)
    """
    base = (url or LITELLM_PROXY_URL).rstrip("/")
    key = LITELLM_API_KEY if api_key is None else api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        for path, hdrs in (("/health/liveliness", {}), ("/v1/models", headers)):
            req = urllib.request.Request(f"{base}{path}", headers=hdrs, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
        return {"status": "ok", "reachable": True, "proxy_url": base, "http_status": status, "checked": "/v1/models"}
    except urllib.error.HTTPError as exc:   # before URLError: HTTPError is a URLError, and it did answer
        if exc.code in (401, 403) and path == "/v1/models":
            return {"status": "auth_required", "reachable": True, "proxy_url": base, "http_status": exc.code,
                    "key_sent": bool(key), "hint": "set LOCI_LITELLM_API_KEY to a key the proxy accepts"}
        return {"status": "error", "reachable": True, "proxy_url": base, "http_status": exc.code, "error": str(exc),
                "checked": path}
    except (urllib.error.URLError, OSError) as exc:
        return {"status": "unreachable", "reachable": False, "proxy_url": base, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reachable": False, "proxy_url": base, "error": str(exc)}
