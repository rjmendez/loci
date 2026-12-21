"""The router feature vector. Sizes and counts only -- no prompt text, no embedding (v1 has none; the
field is absent until ARTEX prompt bodies are approved as an input)."""
from __future__ import annotations

from typing import Mapping

BYTES_FIELDS = ("system_static_bytes", "system_dynamic_bytes", "tools_bytes", "messages_user_bytes",
                "messages_assistant_bytes", "messages_other_bytes", "tool_result_bytes", "last_message_bytes")
CTX_EDGES = (4096, 16384, 32768)
CTX_BUCKETS = ("0-4k", "4k-16k", "16k-32k", "32k+")


def _i(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def ctx_tokens(u: Mapping) -> int:
    return _i(u.get("input_tokens")) + _i(u.get("cache_read")) + _i(u.get("cache_write"))


def ctx_bucket(tokens: int) -> str:
    for edge, name in zip(CTX_EDGES, CTX_BUCKETS):
        if tokens < edge:
            return name
    return CTX_BUCKETS[-1]


def cell_of(worker: str, collapse: bool = False) -> str:
    """The colony cell key ``<task_class>|<tier>``. ARTEX cannot send a tier, so the tier is '-'."""
    return "artex|-" if collapse else f"artex-{worker}|-"


def build(u: Mapping, ctx: Mapping | None, led: Mapping | None, governor_level: int | None,
          subsystem: str | None) -> dict:
    tokens = ctx_tokens(u)
    f = {"worker": str(u.get("worker") or ""),
         "has_tools": None if led is None else bool(led.get("has_tools")),
         "stream": None if led is None else bool(led.get("stream")),
         "tool_count": None if ctx is None else _i(ctx.get("tool_count")),
         "message_count": None if ctx is None else _i(ctx.get("message_count")),
         "ctx_tokens": tokens, "ctx_bucket": ctx_bucket(tokens),
         "governor_level": governor_level,
         "goal_subsystem": subsystem}
    for k in BYTES_FIELDS:
        f[k] = None if ctx is None else _i(ctx.get(k))
    return f
