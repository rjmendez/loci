"""The one OpenAI-compatible client Loci uses: ``/v1/chat/completions`` and ``/v1/embeddings``.

The LiteLLM proxy by default; ``base_url`` points it at any other OpenAI-compatible server (Ollama's ``/v1``).
Stdlib only. Where Loci's own calls go is decided in ``mcp/llm_gateway.py``."""
import json, os, re, subprocess, time, urllib.parse, urllib.request, urllib.error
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

# --- routing headers -----------------------------------------------------------------------------
# The proxy's colony router keys its cells by (arm, task class, tier) and the merge labeller (loci-litellm
# merge_labeller) credits the session "<owner/repo>@<branch>" of a merged PR. Every call says who sent it
# (x-loci-client), which session it belongs to (x-loci-session) and in which role (x-loci-task-class: build,
# review, scan, chat). Explicit arguments win, then LOCI_CLIENT / LOCI_SESSION / LOCI_TASK_CLASS, then the session
# derived from the working directory's git remote and branch; outside a repo (or on a detached HEAD) no session
# header is sent. The MCP server turns that derivation off when it is imported (SESSION_FROM_CWD = False): its
# cwd is the deploy checkout, not the caller's work. Owner/repo are case-folded, the branch is not; a GitLab
# subgroup path is kept whole; a local-path remote gives no session.

SESSION_TTL_S = 60.0          # the cwd's branch is re-read at most this often
SESSION_FROM_CWD = True       # derive x-loci-session from the cwd's git checkout (CLI clients); the server sets False
_HEADER_MAX = 200
_SESSION_CACHE: Dict[str, tuple] = {}
_SCP_REMOTE = re.compile(r"^[^/\\:@]+@[^/\\:]+:(?!/)(.+)$")      # user@host:path (not a drive letter)
_monotonic = time.monotonic


def _cwd() -> str:
    try:
        return os.getcwd()
    except OSError:          # the working directory was deleted under the process
        return ""


def remote_repo(url: str) -> str:
    """``owner/repo`` (lower case; a subgroup path kept whole) of a hosted git remote; "" for a local path."""
    url = (url or "").strip()
    match = _SCP_REMOTE.match(url)
    if match:
        path = match.group(1)
    elif "://" in url:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme.lower() not in ("http", "https", "ssh", "git") or not parts.hostname:
            return ""
        path = parts.path
    else:
        return ""
    path = path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return path.lower() if "/" in path else ""


def normalise_session(value: str) -> str:
    """Case-fold the ``owner/repo`` part of ``<owner/repo>@<branch>``; the branch keeps its case."""
    repo, sep, branch = value.partition("@")
    return f"{repo.lower()}{sep}{branch}" if sep else value


def _git(cwd: str, *args: str) -> str:
    try:
        proc = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def git_session(cwd: Optional[str] = None) -> str:
    """``<owner/repo>@<branch>`` of the git checkout at ``cwd`` (origin remote), or "" when there is none."""
    cwd = cwd or _cwd()
    if not cwd:
        return ""
    repo = remote_repo(_git(cwd, "remote", "get-url", "origin"))
    branch = _git(cwd, "symbolic-ref", "--short", "-q", "HEAD")   # fails on a detached HEAD
    if not repo or not branch:
        return ""
    return f"{repo}@{branch}"


def cwd_session(cwd: Optional[str] = None) -> str:
    """``git_session`` of ``cwd``, cached for SESSION_TTL_S so a call does not spawn git every time."""
    cwd = cwd or _cwd()
    if not cwd:
        return ""
    now = _monotonic()
    hit = _SESSION_CACHE.get(cwd)
    if hit is not None and now - hit[0] < SESSION_TTL_S:
        return hit[1]
    value = git_session(cwd)
    _SESSION_CACHE[cwd] = (now, value)
    return value


def _clean_header(value: Any) -> str:
    return "".join(ch for ch in str(value or "") if " " <= ch <= "~").strip()[:_HEADER_MAX]


def routing_headers(task_class: Optional[str] = None, session: Optional[str] = None,
                    client: Optional[str] = None) -> Dict[str, str]:
    """``x-loci-client`` always; ``x-loci-session`` / ``x-loci-task-class`` when known."""
    out = {"x-loci-client": _clean_header(client or os.getenv("LOCI_CLIENT") or CLIENT_NAME) or CLIENT_NAME}
    value = _clean_header(normalise_session(session or os.getenv("LOCI_SESSION")
                                            or (cwd_session() if SESSION_FROM_CWD else "")))
    if value:
        out["x-loci-session"] = value
    value = _clean_header(task_class or os.getenv("LOCI_TASK_CLASS"))
    if value:
        out["x-loci-task-class"] = value
    return out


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
              headers: Optional[Dict[str, str]] = None, routing: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """POST JSON, parse the JSON reply. ``api_key=None`` means the proxy key; ``""`` sends none. ``routing`` are
    the router headers (default ``routing_headers()``); ``headers`` win over them."""
    payload = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(payload)),
            **(routing if routing is not None else routing_headers())}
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
                       api_key: Optional[str] = None, timeout: Optional[float] = None,
                       task_class: Optional[str] = None, session: Optional[str] = None,
                       client: Optional[str] = None) -> LiteLLMResponse:
    """One chat completion. ``max_tokens=None`` / ``temperature=None`` leave the server's default.
    ``task_class`` / ``session`` / ``client`` override the routing headers (see ``routing_headers``)."""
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
                    api_key=api_key, timeout=timeout,
                    routing=routing_headers(task_class=task_class, session=session, client=client))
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
