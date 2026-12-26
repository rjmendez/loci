"""Revocation rules for the grounding hook: what a retracted or superseded row looks like.

Stdlib only, and installed beside ``pre_llm_grounding.py``. Two layers:

1. A Qdrant ``must_not`` filter, from the payload flags on the point.
2. The canonical revocation list (``revoked.json``), built from the append-only logs by
   ``scripts/build_revocation_list.py``. It does not depend on the payload being right.

``mcp/revocation_list.py`` writes the list and repeats :func:`norm` and :func:`text_hash`;
both test suites pin the same golden vector.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA = 1
STALE_AFTER_S = 48 * 3600
TEXT_HASH_CHARS = 200

DEFAULT_EXCLUDE_SOURCES = "reflection_loop_tick,litellm"
DEFAULT_EXCLUDE_SOURCES_MNEMOSYNE = "loci-mcp"


def norm(s: str) -> str:
    """Lowercase, stripped, whitespace collapsed."""
    return " ".join(s.lower().split())


def text_hash(s: str) -> str:
    return hashlib.sha256(norm(s[:TEXT_HASH_CHARS]).encode("utf-8", "replace")).hexdigest()[:16]


def list_path(memory_dir: str) -> Path:
    """Beside the server's other logs: ``<memory dir>/../instrumentation/revoked.json``."""
    return Path(memory_dir).parent / "instrumentation" / "revoked.json"


def load_list(path, now: Optional[float] = None) -> tuple[dict, str]:
    """``(data, status)`` with status ``ok``, ``stale`` or ``missing``. Never raises.

    ``data`` is ``{"ids": {id: "r"|"s"}, "text_hashes": set}``. A stale list keeps its
    entries: an old revocation is still a revocation. An unreadable or unrecognised file is
    ``missing`` with empty data.
    """
    empty = {"ids": {}, "text_hashes": set()}
    if path is None:
        return empty, "missing"
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["schema"] != SCHEMA or not isinstance(raw["ids"], dict):
            return empty, "missing"
        data = {"ids": raw["ids"], "text_hashes": set(raw["text_hashes"])}
    except (OSError, ValueError, KeyError, TypeError):
        return empty, "missing"
    try:
        built = datetime.fromisoformat(str(raw.get("built_ts", "")))
        if built.tzinfo is None:
            built = built.replace(tzinfo=timezone.utc)
        current = datetime.now(timezone.utc).timestamp() if now is None else now
        age = current - built.timestamp()
    except (ValueError, OverflowError, OSError):
        return data, "stale"          # age unknown: do not call it fresh
    return data, ("stale" if age > STALE_AFTER_S else "ok")


# ── Qdrant filter ─────────────────────────────────────────────────────────────

def parse_sources(raw: str) -> list[str]:
    """``"a, b"`` -> ``["a", "b"]``; an empty string excludes nothing."""
    return [s.strip() for s in raw.split(",") if s.strip()]


def _source_clause(sources: list[str]) -> list[dict]:
    return [{"key": "source", "match": {"any": list(sources)}}] if sources else []


def loci_memory_filter(exclude_sources: list[str]) -> dict:
    """``wontfix`` and ``intentional`` findings stay; only retracted and superseded go."""
    return {"must_not": [
        {"key": "retracted", "match": {"value": True}},
        {"key": "resolution", "match": {"value": "superseded"}},
    ] + _source_clause(exclude_sources)}


def mnemosyne_filter(exclude_sources: list[str]) -> Optional[dict]:
    """Mnemosyne points carry no revocation flags, only a source."""
    clause = _source_clause(exclude_sources)
    return {"must_not": clause} if clause else None
