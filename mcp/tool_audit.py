"""Automatic audit receipts for MCP-dispatched Loci tool runs.

audit_log is a tool an agent has to remember to call after every tool run. Live,
almost nothing did: the global audit log held 82 entries across nine days between
2026-10-04 and 2026-12-18, so investigation_pre_answer_check found its audit lane
empty and investigation_store refused tool_verified for want of a receipt.

:func:`hook` returns the post-call hook :mod:`tool_offload` runs after every
dispatched tool (never for audit_log itself, which writes its own receipt). It
builds one receipt in the tool's thread (so the caller identity is the calling
request's) and hands it to a single background writer, which appends it to:

* the global daily log ``<MEMORY_DIR>/../audit/YYYY-MM-DD.jsonl``;
* the investigation's ``audit.jsonl`` when the call names an existing one
  (attempted even when the global append failed).

A tool call never waits on the audit lock: the queue is bounded and drops its
oldest receipt (counted in :func:`stats`) when full. Any error is logged at debug
and swallowed. ``LOCI_TOOL_AUDIT=0`` turns the hook off.

What a receipt holds: tool, source ``tool_dispatch``, caller, the query (scrubbed,
<= MAX_QUERY_CHARS), the arguments (secret-named keys redacted at every depth,
secret-shaped values scrubbed, long values truncated), status/error, duration, the
output's length and sha256, and a short scrubbed output preview -- none for tools
that return stored corpus text or model output (NO_PREVIEW_TOOLS).

Dispatch receipts are a log of what ran, not evidence. :func:`is_evidence_receipt`
admits hand audit_log receipts, refuses route traces and any other internal source, and admits a dispatch receipt
only for a tool that observes something outside Loci's own memory
(EVIDENCE_TOOLS) and only when it succeeded; a receipt for investigation_store or
pre_answer_check must never support the claim it stored or checked.
"""
from __future__ import annotations

import atexit
import collections
import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

_LOG = logging.getLogger("loci-mcp.tool_audit")

SOURCE = "tool_dispatch"
#: The source audit_log stamps on the receipts an agent writes by hand.
HAND_SOURCE = "audit_log"
#: Tools that are never receipted by the hook: audit_log writes its own receipt.
EXCLUDED_TOOLS = frozenset({"audit_log"})
#: Dispatch receipts that may stand as evidence: tools that observe state outside
#: Loci's memory (backend health, the code graph). Never Loci's own store, check,
#: verify, search or route tools.
EVIDENCE_TOOLS = frozenset({
    "litellm_health", "loci_health", "memory_health",
    "code_graph_query", "symbol_impact", "dead_code_candidates", "wiring_obligation_scan",
})
#: Tools whose output is stored corpus text or model output: no preview is kept.
NO_PREVIEW_TOOLS = frozenset({
    "investigation_load", "investigation_export", "investigation_search",
    "investigation_search_fast", "docs_search", "docs_recall", "docs_ingest_indexer",
    "litellm_call", "llm_local",
})
MAX_ARG_CHARS = 500
MAX_QUERY_CHARS = 300
MAX_OUTPUT_PREVIEW_CHARS = 200
QUEUE_MAX = 1000
_QUERY_KEYS = ("query", "question", "claim", "claims", "text", "prompt", "content", "title")
_SECRET_KEY_RE = re.compile(
    r"(?i)(secret|token|passw|(?:^|[_-])pwd$|api[_-]?key|credential|authorization|bearer|private[_-]?key|cookie"
    r"|session[_-]?key)")
# A pwd key counts as in _SECRET_NAME: the exact name or after a _ / - segment (db_pwd, MYSQL_PWD), never OLDPWD.
# Secret-named keys in "key: value" / "key=value" / JSON text, case-insensitive. Anchored on the right: the name ends
# in a secret word, glued or camelCase on the left (authToken, PGPASSWORD, clientSecret, OPENAI_API_KEY), and the
# separator follows at once, so max_tokens / token_count / secret_scan are not names. A *_key name counts only for
# the credential kinds (api, access, secret, private, signing, ...): primary_key, sort_key, cache_key, public_key,
# idempotency_key and monkey/hotkey are not secrets.
# pwd counts with a prefix segment (MYSQL_PWD, db-pwd), as a JSON-quoted key ("pwd"), after a connection/query-string
# separator (;Pwd= &pwd= ?pwd=) or at the start of a line / after whitespace (PWD=). Only the shell forms -- the
# exact name pwd, JSON-quoted or at the start of a line / after whitespace with no ; & ? as the previous non-space
# character -- keep a path value (_pair_repl). An ODBC value may be braced ({hun;ter2}, "}}" escapes a "}") and
# is taken whole, '"' included ({a" b}). A brace closed by '}' then ';' is an ODBC value even across a '", "'
# ({a", "b};Uid=x). Otherwise it never crosses a JSON boundary -- '", "', '": "', or a '"}' followed by , ] } or the
# end of the text -- so an unterminated brace inside a JSON string stops there. At the end of the text that makes
# Pwd={a"} keep its last '"' and Pwd={a", "b} keep its tail: both read exactly like JSON closing, and JSON wins;
# Pwd={a"},Uid=x keeps '"},' too (ODBC separates pairs with ';'). The ';'-closed form may cross JSON strings
# ({"a": "pwd={x", "b": "y};z"} -> {"a": "pwd=<redacted>;z"}): excluding '", "' there would leak the tail of
# Pwd={a", "b};Uid=x, and over-redaction shows no secret.
# In an unquoted value a '"' -- alone or with a following run of ] } -- ends the token when whitespace , ; } ] or the
# end of the text comes next: it closes the JSON string (and array or object) the pair sits in. Otherwise it is part
# of the secret (hun"ter2, ab"]cd, ab"}cd). So pwd=a"] at the end of the text keeps '"]', exactly like ["pwd=a"].
_MID_QUOTE = r"\"[}\]]*(?=[^\s,;}\]])"
_JSON_BOUNDARY = r"\"\s*(?:[,:]\s*\"|\}\s*(?:[,\]}]|$))"
# A braced value longer than this falls back to the unquoted form: the cap keeps a text full of unterminated '{'
# linear (each '{' would otherwise scan to the end of the text).
_BRACED_MAX = 256
_SECRET_NAME = (r"(?:[a-z0-9_-]*(?:token|secret|passw(?:or)?d|passphrase)"
                r"|[a-z0-9_-]*(?:api|access|secret|private|signing|client|auth|encryption|master|session)[_-]?key"
                r"|[a-z0-9_-]*[a-z0-9][_-]pwd|(?<=[\"';&?])pwd|(?<![^\s])pwd)")
_SECRET_PAIR_RE = re.compile(
    r"(?i)(?P<q>[\"']?)\b(?P<name>" + _SECRET_NAME + r")(?P=q)(?P<sep>\s*[=:]\s*)"
    r"(?P<value>\"(?:[^\"\\]|\\.)*\"|'[^']*'|\{(?:[^}]|\}\}){0," + str(_BRACED_MAX) + r"}\}(?=;)"
    r"|\{(?:(?!" + _JSON_BOUNDARY + r")[^}]|\}\}){0," + str(_BRACED_MAX) + r"}\}"
    r"|(?:[^\s,;}\"]|" + _MID_QUOTE + r")+)")
_AUTH_HEADER_RE = re.compile(
    r"(?i)(?P<q>[\"']?)\b(?P<name>(?:proxy-)?authorization)(?P=q)(?P<sep>\s*[=:]\s*)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|(?:basic|bearer|digest|token|negotiate)\s+[^\s,;}\"']+|[^\s,;}\"']+)")
# Cookie / Set-Cookie headers: every name=value pair of the header goes.
_COOKIE_HEADER_RE = re.compile(
    r"(?i)(?P<q>[\"']?)\b(?P<name>(?:set-)?cookie)(?P=q)(?P<sep>\s*[=:]\s*)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s;,=]+=[^\s;,]*(?:;\s*[^\s;,=]+=[^\s;,]*)*)")
_SECRET_VALUE_RES = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_-]+)?"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),                       # Hugging Face token
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),             # Slack token
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}"),                  # GitLab personal access token
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),                    # Google API key
    re.compile(r"\bnpm_[A-Za-z0-9]{30,}"),                      # npm token
)
# user:password@ in a URL: the scheme and host stay, the credentials go.
_URL_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
REDACTED = "<redacted>"


def enabled() -> bool:
    return os.environ.get("LOCI_TOOL_AUDIT", "1").strip().lower() not in ("0", "false", "no", "off")


_PATH_VALUE_RE = re.compile(r"""^["']?(?:/|~[A-Za-z0-9._-]*/|[A-Za-z]:[\\/])""")   # /x, ~/x, ~bob/x, C:\x


def _is_shell_pwd(m: "re.Match") -> bool:
    """The shell's working directory: the exact name pwd with a path value, written as a JSON key or as a plain
    PWD= at the start of a line or after whitespace. MYSQL_PWD=/x, ;Pwd=/x and ?pwd=/x are passwords, and so are
    "; Pwd=/x" and ";\nPwd=/x": whitespace after a ; & ? separator is still a connection or query string
    when the pair is written with "=". That errs toward hiding: the shell line "echo hi; PWD=/x" is redacted too.

    The look-back walks from the name over whitespace only, so a string of n pairs costs O(n), not O(n^2)."""
    if m.group("name").lower() != "pwd" or not _PATH_VALUE_RE.match(m.group("value")):
        return False
    if m.group("q"):
        return True
    s, i = m.string, m.start("name") - 1
    if i >= 0 and not s[i].isspace():
        return False
    while i >= 0 and s[i].isspace():
        i -= 1
    # ODBC and query strings write key=value; "cd $PWD; pwd: /srv" (a shell command then its output) stays.
    return i < 0 or s[i] not in ";&?" or m.group("sep").strip() != "="


def _is_pwd_path(key: str, value: Any) -> bool:
    """A dict entry that is the shell's working directory: the exact key pwd with a path value, as in the text."""
    return key.lower() == "pwd" and isinstance(value, str) and bool(_PATH_VALUE_RE.match(value))


def _pair_repl(m: "re.Match") -> str:
    """A quoted key keeps its quoting (JSON stays JSON); a bare key is written NAME=<redacted>."""
    if _is_shell_pwd(m):
        return m.group(0)      # PWD=/home/u, "PWD": "C:\\x": a working directory, not a password
    q = m.group("q")
    if not q:
        return f"{m.group('name')}={REDACTED}"
    if m.group("value").lower() in ("true", "false", "null"):
        return m.group(0)      # a JSON flag ("is_secret": true) names no secret value; numbers are still redacted
    vq = m.group("value")[0] if m.group("value")[0] in "\"'" else q
    return f"{q}{m.group('name')}{q}{m.group('sep')}{vq}{REDACTED}{vq}"


def _auth_repl(m: "re.Match") -> str:
    q = m.group("q")
    vq = m.group("value")[0] if m.group("value")[0] in "\"'" else ""
    return f"{q}{m.group('name')}{q}{m.group('sep')}{vq}{REDACTED}{vq}"


def scrub(text: str) -> str:
    """``text`` with secret-shaped values replaced by <redacted>."""
    text = _SECRET_VALUE_RES[0].sub(REDACTED, text)
    text = _URL_USERINFO_RE.sub(lambda m: f"{m.group(1)}{REDACTED}@", text)
    text = _AUTH_HEADER_RE.sub(_auth_repl, text)
    text = _COOKIE_HEADER_RE.sub(_auth_repl, text)
    for rx in _SECRET_VALUE_RES[1:]:
        text = rx.sub(REDACTED, text)
    return _SECRET_PAIR_RE.sub(_pair_repl, text)


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"...<+{len(value) - limit} chars>"


def _redact(value: Any) -> Any:
    """Redact secret-named keys and secret-shaped strings at every depth (no truncation)."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {str(k): (REDACTED if _SECRET_KEY_RE.search(str(k)) and not _is_pwd_path(str(k), v) else _redact(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return scrub(str(value))


def _bound(value: Any, depth: int = 0) -> Any:
    """Truncate an already-redacted structure."""
    if isinstance(value, str):
        return _truncate(value, MAX_ARG_CHARS)
    if isinstance(value, dict):
        if depth >= 2:
            return _truncate(json.dumps(value, default=str), MAX_ARG_CHARS)
        return {k: _bound(v, depth + 1) for k, v in list(value.items())[:50]}
    if isinstance(value, list):
        if depth >= 2:
            return _truncate(json.dumps(value, default=str), MAX_ARG_CHARS)
        return [_bound(v, depth + 1) for v in value[:50]]
    return value


def summarize_args(kwargs: dict) -> str:
    """JSON of the call's arguments: redacted at every depth first, then truncated."""
    return json.dumps(_bound(_redact(dict(kwargs or {}))), default=str)


def query_text(kwargs: dict) -> str:
    for key in _QUERY_KEYS:
        value = (kwargs or {}).get(key)
        if isinstance(value, (list, tuple)) and value:
            value = " | ".join(str(v) for v in value)
        if isinstance(value, str) and value.strip():
            return _truncate(scrub(value), MAX_QUERY_CHARS)
    return ""


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except (TypeError, ValueError):
        return str(result)


def _status(result_text: str, exc: Optional[BaseException]) -> tuple[str, Optional[str]]:
    if exc is not None:
        return "raised", _truncate(scrub(f"{type(exc).__name__}: {exc}"), MAX_ARG_CHARS)
    try:
        obj = json.loads(result_text)
    except (TypeError, ValueError):
        return "ok", None
    if isinstance(obj, dict) and obj.get("error"):
        return "error", _truncate(scrub(str(obj["error"])), MAX_ARG_CHARS)
    return "ok", None


def is_evidence_receipt(entry: Any) -> bool:
    """Whether an audit entry may stand as evidence for a claim. An allowlist by source:

    * a hand-written audit_log receipt (source HAND_SOURCE, or no source but a receipt_id: rows audit_log wrote
      before the tag existed) -- yes;
    * a dispatch receipt -- only for an EVIDENCE_TOOLS tool whose run succeeded;
    * anything else -- no. That includes memory_route's route_trace_sampler rows (Loci's own routing decision) and
      the memcheck hook's mirror rows (source memcheck_hook, or source-less without a receipt_id), and any other
      internal writer: a new source is not evidence until it is added here.
    """
    if not isinstance(entry, dict):
        return False
    source = entry.get("source")
    if source == HAND_SOURCE:
        return True
    if source is None:
        # A legacy hand row: audit_log always gave it a receipt_id. The memcheck hook's rows (before it stamped
        # memcheck_hook) have none, and mirror every Loci call -- investigation_store included -- so they are not.
        rid = entry.get("receipt_id")
        return isinstance(rid, str) and bool(rid.strip())
    if source == SOURCE:
        return entry.get("tool") in EVIDENCE_TOOLS and entry.get("status") == "ok"
    return False


def _caller() -> tuple[str, bool]:
    import caller_identity

    bound = caller_identity.bound_agent_id()
    if bound:
        return bound, True
    return caller_identity.process_agent_id() or "unknown", False


def build_entry(tool_name: str, kwargs: dict, result: Any, exc: Optional[BaseException],
                duration_ms: float, provenance_fields: Callable[[str], dict]) -> dict:
    now = datetime.now(timezone.utc)
    text = _result_text(result) if exc is None else ""
    status, error = _status(text, exc)
    caller, caller_bound = _caller()
    inv_id = kwargs.get("investigation_id") if isinstance(kwargs, dict) else None
    inv_id = inv_id if isinstance(inv_id, str) and inv_id.strip() else None
    preview = "" if tool_name in NO_PREVIEW_TOOLS else _truncate(scrub(text), MAX_OUTPUT_PREVIEW_CHARS)
    return {
        # provenance first, so nothing it returns can overwrite the receipt's own fields
        **provenance_fields(tool_name),
        "ts": now.isoformat(),
        "receipt_id": f"rcpt-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:12]}",
        "created_at_ts": int(now.timestamp()),
        "tool": tool_name,
        "source": SOURCE,
        "caller": caller,
        "caller_bound": caller_bound,
        "investigation_id": inv_id,
        "query": query_text(kwargs),
        "inputs": summarize_args(kwargs),
        "status": status,
        "error": error,
        "duration_ms": round(float(duration_ms), 1),
        "output": preview,
        "output_chars": len(text),
        "output_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
    }


def _append(path: Path, entry: dict) -> None:
    """The store's locked JSONL append (bounded wait; StoreBusyError when contended)."""
    from inv_store import _append_jsonl

    path.parent.mkdir(parents=True, exist_ok=True)
    _append_jsonl(path, entry)


def write_entry(entry: dict, audit_dir: Path, scoped_path: Optional[Path]) -> tuple[bool, bool]:
    """Append to the global log, then the investigation log. Each failure is independent."""
    wrote_global = wrote_scoped = False
    day = str(entry.get("ts") or "")[:10] or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        _append(Path(audit_dir) / f"{day}.jsonl", entry)
        wrote_global = True
    except Exception as e:
        _LOG.debug("tool_audit: global receipt for %s not written: %r", entry.get("tool"), e)
    if scoped_path is not None:
        try:
            _append(Path(scoped_path), entry)
            wrote_scoped = True
        except Exception as e:
            _LOG.debug("tool_audit: scoped receipt for %s not written: %r", entry.get("investigation_id"), e)
    return wrote_global, wrote_scoped


class _Writer:
    """One daemon thread draining a bounded deque; drop-oldest when full."""

    def __init__(self, maxlen: int = QUEUE_MAX) -> None:
        self.maxlen = maxlen
        self._items: collections.deque = collections.deque()
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._busy = 0
        self.counts = {"queued": 0, "written": 0, "write_failed": 0, "dropped": 0}

    def submit(self, job: tuple) -> None:
        with self._cond:
            if len(self._items) >= self.maxlen:
                self._items.popleft()
                self.counts["dropped"] += 1
            self._items.append(job)
            self.counts["queued"] += 1
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="loci-tool-audit", daemon=True)
                self._thread.start()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._items:
                    self._cond.wait()
                job = self._items.popleft()
                self._busy += 1
            try:
                ok_global, _ = write_entry(*job)
                with self._cond:
                    self.counts["written" if ok_global else "write_failed"] += 1
            except Exception as e:  # never let the writer thread die
                _LOG.debug("tool_audit: writer error: %r", e)
                with self._cond:
                    self.counts["write_failed"] += 1
            finally:
                with self._cond:
                    self._busy -= 1
                    self._cond.notify_all()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every queued receipt has been handled. True when drained."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._items and self._busy == 0, timeout=timeout)

    def stats(self) -> dict:
        with self._cond:
            return {**self.counts, "pending": len(self._items) + self._busy, "capacity": self.maxlen,
                    "enabled": enabled()}


_WRITER = _Writer()
atexit.register(_WRITER.flush, 2.0)  # best effort: drain pending receipts on a clean exit


def flush(timeout: float = 5.0) -> bool:
    return _WRITER.flush(timeout)


def stats() -> dict:
    """Writer counters for loci_health: queued, written, write_failed, dropped, pending."""
    return _WRITER.stats()


def hook(*, audit_dir: Callable[[], Path],
         investigation_audit_path: Callable[[str], Optional[Path]],
         provenance_fields: Callable[[str], dict]) -> Callable[..., None]:
    """A fail-open, non-blocking post-call hook for :func:`tool_offload.install`.

    ``audit_dir`` is resolved at call time, so the server can hand over a module
    global that tests patch (MEMORY_DIR).
    """
    def _post_call(tool_name: str, kwargs: dict, result: Any, exc: Optional[BaseException],
                   duration_ms: float) -> None:
        if tool_name in EXCLUDED_TOOLS or not enabled():
            return
        try:
            entry = build_entry(tool_name, kwargs, result, exc, duration_ms, provenance_fields)
            # Paths are resolved now, in the tool's thread, so a write that lands later
            # still goes where this call's store was (MEMORY_DIR can change under tests).
            scoped = None
            if entry.get("investigation_id"):
                try:
                    scoped = investigation_audit_path(entry["investigation_id"])
                except Exception as e:  # invalid or unknown id: the global receipt stands alone
                    _LOG.debug("tool_audit: no investigation log for %r: %r", entry["investigation_id"], e)
            _WRITER.submit((entry, audit_dir(), scoped))
        except Exception as e:  # fail-open: auditing never fails the tool
            _LOG.debug("tool_audit: receipt for %s not queued: %r", tool_name, e)

    return _post_call
