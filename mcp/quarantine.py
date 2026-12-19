"""Quarantine investigations (ids starting ``q__``, any case): stored for grading, never indexed or recalled.

Leaf module so the index writers (qdrant_ops, mnemo_ops) can refuse quarantine data at the choke point, whatever
tool called them.
"""
from __future__ import annotations

from typing import Any

QUARANTINE_PREFIX = "q__"
QUARANTINE_ID_KEYS = ("investigation_id", "investigation", "inv_id", "source_investigation")


def is_quarantine(investigation_id: Any) -> bool:
    return isinstance(investigation_id, str) and investigation_id.strip().lower().startswith(QUARANTINE_PREFIX)


def names_quarantine(obj: Any) -> bool:
    """True when a payload or metadata dict (or its nested metadata/payload) names a quarantine investigation."""
    if not isinstance(obj, dict):
        return False
    if any(is_quarantine(obj.get(k)) for k in QUARANTINE_ID_KEYS):
        return True
    inner = obj.get("metadata") or obj.get("payload")
    return isinstance(inner, dict) and any(is_quarantine(inner.get(k)) for k in QUARANTINE_ID_KEYS)
