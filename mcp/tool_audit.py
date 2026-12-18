"""Automatic audit receipts for MCP-dispatched Loci tool runs.

audit_log is a tool an agent has to remember to call after every tool run. Live,
almost nothing did: the global audit log held 82 entries across nine days between
2026-10-04 and 2026-12-18, so investigation_pre_answer_check found its audit lane
empty and investigation_store refused tool_verified for want of a receipt.

:func:`record` is the post-call hook :mod:`tool_offload` runs after every
dispatched tool (never for audit_log itself, which writes its own receipt). It
writes one receipt in the same shape audit_log writes, to the same files:

* the global daily log ``<MEMORY_DIR>/../audit/YYYY-MM-DD.jsonl``;
* the investigation's ``audit.jsonl`` when the call names an existing one.

The receipt carries the tool name, a redacted argument summary, the query text,
the caller (transport-bound identity, else the process identity), the result
status and a bounded output preview with the full output's length and sha256.
Secret-named arguments are redacted and long values truncated, so no full
payloads or credentials land in the log.

The hook is fail-open: any error is logged at debug and swallowed, so a failed
audit write never fails the tool. ``LOCI_TOOL_AUDIT=0`` turns it off.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

_LOG = logging.getLogger("loci-mcp.tool_audit")

SOURCE = "tool_dispatch"
#: Tools that are never receipted by the hook: audit_log writes its own receipt.
EXCLUDED_TOOLS = frozenset({"audit_log"})
MAX_ARG_CHARS = 500
MAX_QUERY_CHARS = 1000
MAX_OUTPUT_PREVIEW_CHARS = 1000
_QUERY_KEYS = ("query", "question", "claim", "text", "prompt", "content", "title")
_SECRET_KEY_RE = re.compile(r"(?i)(secret|token|passw|api[_-]?key|credential|authorization|bearer|private[_-]?key)")


def enabled() -> bool:
    return os.environ.get("LOCI_TOOL_AUDIT", "1").strip().lower() not in ("0", "false", "no", "off")


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"...<+{len(value) - limit} chars>"


def _summarize(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return _truncate(value, MAX_ARG_CHARS)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if depth >= 2:
        return _truncate(json.dumps(value, default=str), MAX_ARG_CHARS)
    if isinstance(value, dict):
        return {str(k): ("<redacted>" if _SECRET_KEY_RE.search(str(k)) else _summarize(v, depth + 1))
                for k, v in list(value.items())[:50]}
    if isinstance(value, (list, tuple)):
        return [_summarize(v, depth + 1) for v in list(value)[:50]]
    return _truncate(str(value), MAX_ARG_CHARS)


def summarize_args(kwargs: dict) -> str:
    """JSON of the call's arguments: secret-named keys redacted, long values truncated."""
    return json.dumps(_summarize(dict(kwargs or {})), default=str)


def query_text(kwargs: dict) -> str:
    for key in _QUERY_KEYS:
        value = (kwargs or {}).get(key)
        if isinstance(value, str) and value.strip():
            return _truncate(value, MAX_QUERY_CHARS)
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
        return "raised", _truncate(f"{type(exc).__name__}: {exc}", MAX_ARG_CHARS)
    try:
        obj = json.loads(result_text)
    except (TypeError, ValueError):
        return "ok", None
    if isinstance(obj, dict) and obj.get("error"):
        return "error", _truncate(str(obj["error"]), MAX_ARG_CHARS)
    return "ok", None


def _append(path: Path, entry: dict) -> None:
    """The store's locked JSONL append (bounded wait; StoreBusyError when contended)."""
    from inv_store import _append_jsonl

    path.parent.mkdir(parents=True, exist_ok=True)
    _append_jsonl(path, entry)


def _caller() -> tuple[str, bool]:
    import caller_identity

    bound = caller_identity.bound_agent_id()
    if bound:
        return bound, True
    return caller_identity.process_agent_id() or "unknown", False


def record(
    tool_name: str,
    kwargs: dict,
    result: Any,
    exc: Optional[BaseException],
    duration_ms: float,
    *,
    audit_dir: Path,
    investigation_audit_path: Callable[[str], Optional[Path]],
    provenance_fields: Callable[[str], dict],
) -> Optional[dict]:
    """Write a receipt for one dispatched tool run. Returns the entry, or None when skipped."""
    if tool_name in EXCLUDED_TOOLS or not enabled():
        return None
    now = datetime.now(timezone.utc)
    text = _result_text(result) if exc is None else ""
    status, error = _status(text, exc)
    caller, caller_bound = _caller()
    inv_id = kwargs.get("investigation_id") if isinstance(kwargs, dict) else None
    inv_id = inv_id if isinstance(inv_id, str) and inv_id.strip() else None
    entry = {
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
        "output": _truncate(text, MAX_OUTPUT_PREVIEW_CHARS),
        "output_chars": len(text),
        "output_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
        **provenance_fields(tool_name),
    }
    _append(audit_dir / f"{now.strftime('%Y-%m-%d')}.jsonl", entry)
    if inv_id:
        try:
            scoped = investigation_audit_path(inv_id)
        except Exception as e:  # invalid id: the global receipt stands alone
            _LOG.debug("tool_audit: no investigation log for %r: %r", inv_id, e)
            scoped = None
        if scoped is not None:
            _append(scoped, entry)
    return entry


def hook(**deps: Any) -> Callable[..., None]:
    """A fail-open post-call hook for :func:`tool_offload.install` bound to ``deps``.

    ``deps`` values may be zero-argument callables, resolved at call time, so the
    server can hand over module globals that tests patch (MEMORY_DIR).
    """
    def _post_call(tool_name: str, kwargs: dict, result: Any, exc: Optional[BaseException],
                   duration_ms: float) -> None:
        try:
            resolved = {k: (v() if k == "audit_dir" and callable(v) else v) for k, v in deps.items()}
            record(tool_name, kwargs, result, exc, duration_ms, **resolved)
        except Exception as e:  # fail-open: auditing never fails the tool
            _LOG.debug("tool_audit: receipt for %s not written: %r", tool_name, e)

    return _post_call
