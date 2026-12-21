"""Producer attribution and the echo taint check. Deterministic and config-driven; no model.

Producer classes of a field: ``local_model``, ``tool``, ``gate``, ``ingest``, ``human``,
``serializer`` (admissible) and ``provider``, ``unknown`` (the field, and so the row, is excluded).

A worker step's model is found by joining ``activity`` to ``llm_usage``: exactly one ok call of
the same task by the mapped worker whose time offset ``step.ts - call.ts`` lies in the configured
window (spec default 0..1 s: the call precedes the step). Its model string
is then looked up in the model registry; a router alias with a mixed backend is ``unknown``.
"""
from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from .config import Config, sha256_hex
from .errors import ArtexDistillError

ADMISSIBLE = frozenset({"local_model", "tool", "gate", "ingest", "human", "serializer"})
EXCLUDING = frozenset({"provider", "unknown"})
SHINGLE_N = 8


@dataclass(frozen=True)
class Attribution:
    cls: str                       # local_model | provider | unknown
    reason: str | None             # exclusion reason when cls is not local_model
    model_sha256: str | None = None
    call_id: int | None = None

    @property
    def admissible(self) -> bool:
        return self.cls == "local_model"


def parse_ts(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    if not isinstance(v, str) or not v:
        raise ArtexDistillError(f"timestamp must be an ISO string, got {type(v).__name__}")
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    except ValueError as e:
        raise ArtexDistillError(f"timestamp is not ISO 8601 ({len(v)} chars)") from e


def resolve_model(model: str | None, cfg: Config) -> Attribution:
    if not model:
        return Attribution("unknown", "unknown_model:unregistered")
    h = sha256_hex(model)
    entry = cfg.models.get(h)
    if entry is None:
        return Attribution("unknown", "unknown_model:unregistered", h)
    cls = entry["class"]
    if cls == "local_open_weight":
        return Attribution("local_model", None, h)
    if cls == "provider":
        return Attribution("provider", "provider_model", h)
    return Attribution("unknown", "ambiguous_router_alias", h)


class UsageIndex:
    """ok ``llm_usage`` calls keyed by (task_id, sha256(worker)), sorted by time."""

    def __init__(self, usage_rows: Iterable[Mapping], cfg: Config):
        self.cfg = cfg
        self.by_key: dict[tuple[str, str], list[tuple[float, int, str]]] = {}
        self.by_id: dict[int, Mapping] = {}
        for r in usage_rows:
            self.by_id[int(r["id"])] = r
            if r.get("status") not in cfg.ok_statuses or r.get("task_id") in (None, ""):
                continue
            key = (str(r["task_id"]), sha256_hex(str(r.get("worker") or "")))
            self.by_key.setdefault(key, []).append((parse_ts(r["ts"]), int(r["id"]), r.get("model") or ""))
        for v in self.by_key.values():
            v.sort()

    def in_window(self, task_id: str, worker_sha: str, ts: float) -> list[tuple[float, int, str]]:
        """Calls with ``offset_min_s <= ts - call.ts <= offset_max_s``."""
        calls = self.by_key.get((task_id, worker_sha), [])
        lo = bisect.bisect_left(calls, (ts - self.cfg.offset_max_s, -1, ""))
        hi = bisect.bisect_right(calls, (ts - self.cfg.offset_min_s, float("inf"), "\uffff"))
        return calls[lo:hi]


def attribute_step(step: Mapping, task_id: int | str | None, index: UsageIndex, cfg: Config) -> Attribution:
    """Model behind one activity step (or anything with ``worker`` and ``created_at``)."""
    if task_id is None:
        return Attribution("unknown", "unknown_model:no_call_match")
    call_id = step.get("call_id")
    if call_id not in (None, ""):
        row = index.by_id.get(int(call_id))
        if row is None or str(row.get("task_id")) != str(task_id) or row.get("status") not in cfg.ok_statuses:
            return Attribution("unknown", "unknown_model:no_call_match")
        a = resolve_model(row.get("model"), cfg)
        return Attribution(a.cls, a.reason, a.model_sha256, int(call_id))
    mapped = cfg.workers.get(sha256_hex(str(step.get("worker") or "")))
    if mapped is None:
        return Attribution("unknown", "unknown_model:worker_unmapped")
    cands = index.in_window(str(task_id), mapped, parse_ts(step["created_at"]))
    if not cands:
        return Attribution("unknown", "unknown_model:no_call_match")
    if len(cands) > 1:
        return Attribution("unknown", "unknown_model:ambiguous_call_match")
    _, cid, model = cands[0]
    a = resolve_model(model, cfg)
    return Attribution(a.cls, a.reason, a.model_sha256, cid)


def attribute_node(node: Mapping, activity_by_id: Mapping[int, Mapping], task_id, index: UsageIndex,
                   cfg: Config) -> Attribution:
    """An exploration node: via ``provenance_activity_id`` when present, else origin/owner as a worker."""
    pa = node.get("provenance_activity_id")
    if pa not in (None, "") and str(pa).isdigit():
        act = activity_by_id.get(int(pa))
        if act is not None:
            return attribute_step(act, task_id, index, cfg)
        return Attribution("unknown", "unknown_model:no_call_match")
    for who in (node.get("origin"), node.get("owner")):
        if who and sha256_hex(str(who)) in cfg.workers:
            return attribute_step({"worker": who, "created_at": node["created_at"]}, task_id, index, cfg)
    return Attribution("unknown", "unknown_model:worker_unmapped")


# ------------------------------------------------------------------ echo taint

_TOKEN = re.compile(r"\w+")


def shingles(text: str, n: int = SHINGLE_N) -> set[str]:
    """sha256[:16] of every n-token window. Tokens are lowercased word runs, so JSON quoting and
    punctuation around a copied phrase do not hide it."""
    toks = _TOKEN.findall(str(text).lower())
    return {hashlib.sha256(" ".join(toks[i:i + n]).encode("utf-8")).hexdigest()[:16]
            for i in range(len(toks) - n + 1)}


def build_shingles(texts: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for t in texts:
        if t:
            out |= shingles(t)
    return out


def write_shingles(path: Path, sh: set[str]) -> None:
    Path(path).write_text("".join(s + "\n" for s in sorted(sh)), encoding="utf-8", newline="\n")


def taint_check(text: str, provider_shingles: set[str]) -> bool:
    """True when ``text`` shares at least one 8-token shingle with provider text (an echo)."""
    return bool(text) and not shingles(text).isdisjoint(provider_shingles)
