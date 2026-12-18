"""Cap how many working-memory items one consolidation summary folds.

Mnemosyne's sleep groups each pass by (session, source) and claims at most
``mnemosyne.core.beam.SLEEP_BATCH_SIZE`` rows per session per pass (default
5000). Loci writes nearly everything as source ``loci-mcp`` in session
``default``, so a pass folded the whole backlog (871 items, live finding
09edf83a) into one AAAK summary.

Real runs: set the batch size to the cap for the call and repeat passes until
the backlog is drained (or ``max_passes``). Each pass claims the oldest ``cap``
rows per session, so every summary holds at most ``cap`` source ids and the
library still records them (``source_wm_ids``) per summary.

Dry runs claim nothing, so repeating them would preview the same rows. One
uncapped preview pass lists every eligible id; the ids are put in the
library's own chronological order and split the way the batched passes would
split them: consecutive slices of ``cap`` per session, grouped by source
within a slice.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Sequence

CAP_ENV = "LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY"
PASSES_ENV = "LOCI_CONSOLIDATE_MAX_PASSES"
DEFAULT_CAP = 100
DEFAULT_MAX_PASSES = 50

_SUM_KEYS = ("items_consolidated", "summaries_created", "llm_used", "errors",
             "conflicts_resolved", "conflicts_detected_only")


class CapConfigError(ValueError):
    pass


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise CapConfigError(f"{name} must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise CapConfigError(f"{name} must be a positive integer, got {raw!r}")
    return value


def max_items_per_summary(env: Mapping[str, str] = os.environ) -> int:
    return _positive_int(env, CAP_ENV, DEFAULT_CAP)


def max_passes(env: Mapping[str, str] = os.environ) -> int:
    return _positive_int(env, PASSES_ENV, DEFAULT_MAX_PASSES)


@contextmanager
def _batch_size(beam_module: Any, n: int) -> Iterator[None]:
    old = beam_module.SLEEP_BATCH_SIZE
    beam_module.SLEEP_BATCH_SIZE = n
    try:
        yield
    finally:
        beam_module.SLEEP_BATCH_SIZE = old


def plan_summaries(rows: Sequence[tuple[str, str]], cap: int) -> list[dict]:
    """Chronological (id, source) rows -> the summaries batched passes write."""
    plan: list[dict] = []
    for start in range(0, len(rows), cap):
        groups: dict[str, list[str]] = {}
        for mid, source in rows[start:start + cap]:
            groups.setdefault(source, []).append(mid)
        for source, ids in groups.items():
            plan.append({"source": source, "item_count": len(ids), "ids": ids})
    return plan


def sqlite_order_rows(conn: Any, ids: Sequence[str], chrono_sql: str,
                      chunk: int = 500) -> list[tuple[str, str]]:
    """(id, source) for ``ids`` sorted by ``chrono_sql``; ties keep input order."""
    pos = {mid: i for i, mid in enumerate(ids)}
    found: list[tuple[Any, int, str, str]] = []
    for start in range(0, len(ids), chunk):
        part = list(ids[start:start + chunk])
        marks = ",".join("?" * len(part))
        cur = conn.execute(
            f"SELECT id, source, {chrono_sql} AS chrono FROM working_memory "
            f"WHERE id IN ({marks})", part)
        for row in cur.fetchall():
            mid, source, chrono = row[0], row[1], row[2]
            found.append((chrono or "", pos[mid], mid, source))
    found.sort(key=lambda t: (t[0], t[1]))
    return [(mid, source) for _, _, mid, source in found]


def _remaining(session_result: Mapping[str, Any], cap: int) -> int:
    items = int(session_result.get("items_consolidated", 0) or 0)
    if "eligible" in session_result:
        return max(0, int(session_result.get("eligible") or 0) - items)
    return cap if items >= cap else 0


def capped_sleep_all_sessions(
    m: Any,
    *,
    dry_run: bool,
    cap: int,
    beam_module: Any,
    order_rows: Callable[[Sequence[str]], list[tuple[str, str]]],
    max_passes: int = DEFAULT_MAX_PASSES,
) -> dict:
    if beam_module is None or not hasattr(beam_module, "SLEEP_BATCH_SIZE"):
        result = dict(m.sleep_all_sessions(dry_run=dry_run))
        result["summary_cap"] = {
            "max_items_per_summary": cap, "applied": False,
            "reason": "mnemosyne beam module has no SLEEP_BATCH_SIZE"}
        return result

    if dry_run:
        result = dict(m.sleep_all_sessions(dry_run=True))
        total = 0
        session_results = []
        for sr in result.get("session_results") or []:
            sr = dict(sr)
            ids = [str(i) for i in (sr.get("consolidated_ids") or [])]
            if ids:
                plan = plan_summaries(order_rows(ids), cap)
                sr["planned_summaries"] = plan
                sr["uncapped_summaries_created"] = sr.get("summaries_created", 0)
                sr["summaries_created"] = len(plan)
            total += int(sr.get("summaries_created", 0) or 0)
            session_results.append(sr)
        result["session_results"] = session_results
        result["uncapped_summaries_created"] = result.get("summaries_created", 0)
        result["summaries_created"] = total
        result["summary_cap"] = {"max_items_per_summary": cap, "applied": True,
                                 "mode": "dry_run_projection"}
        return result

    passes: list[dict] = []
    remaining = 0
    with _batch_size(beam_module, cap):
        while len(passes) < max_passes:
            r = dict(m.sleep_all_sessions(dry_run=False))
            passes.append(r)
            remaining = sum(_remaining(sr, cap) for sr in r.get("session_results") or [])
            if int(r.get("items_consolidated", 0) or 0) == 0 or remaining == 0:
                break

    result = dict(passes[-1])
    for key in _SUM_KEYS:
        result[key] = sum(int(p.get(key, 0) or 0) for p in passes)
    result["session_results"] = [
        dict(sr, **{"pass": n}) for n, p in enumerate(passes, 1)
        for sr in (p.get("session_results") or [])]
    result["status"] = "consolidated" if result["items_consolidated"] else "no_op"
    result["summary_cap"] = {"max_items_per_summary": cap, "applied": True,
                             "mode": "batched_passes", "passes": len(passes),
                             "backlog_remaining": remaining}
    return result

