"""Cap how many working-memory items one consolidation summary folds.

Mnemosyne's sleep groups each pass by (session, source) and claims at most
``mnemosyne.core.beam.SLEEP_BATCH_SIZE`` rows per session per pass (default
5000). Loci writes nearly everything as source ``loci-mcp`` in session
``default``, so a pass folded the whole backlog (871 items, live finding
09edf83a) into one AAAK summary.

Real runs: set the batch size to the cap and repeat passes until the backlog
is drained, ``max_passes`` is reached or the wall-time budget is spent. Pass 1
is the library's full ``sleep_all_sessions`` (consolidation plus its
once-per-pass maintenance: episodic degradation, cross-session MEMORIA dedup,
fleet census). Later passes, when a ``session_sleep`` callable is given, run
only the per-session sleep for sessions that still have a backlog, so the
maintenance runs once per call, not once per pass. Each pass claims the oldest
``cap`` rows per session, so every summary holds at most ``cap`` source ids;
the library records them (``summary_of``) per summary.

A session whose sleep raises -- in pass 1 (the library's own
``error_details``) or a later per-session pass -- ends the run as
``stopped: session_errors`` unless a later pass slept it successfully; a later
pass's failure is recorded in ``error_details`` (as the library records its
own) and dropped from the retry set; the other sessions go on and pass 1's writes are still reported. A
pass that claims nothing for a session ends that session's backlog, even when
the library's eligible count says rows are left (superseded rows are counted
there but never claimed by ``sleep()``).

``SLEEP_BATCH_SIZE`` is a module global, and the Loci server runs tools on
several worker threads, so every capped run holds ``_LOCK`` for its whole
duration: two concurrent runs would otherwise save and restore each other's
value (review of #565: a 5000-row pass inside a capped run). ``_LOCK`` is
re-entrant because ``conflict_llm.conflict_validation`` holds it around the
capped run while it patches the conflict detector's module globals.

Dry runs claim nothing, so repeating them would preview the same rows. One
preview pass (limited by the library to ``SLEEP_BATCH_SIZE`` rows per session)
lists the eligible ids; they are put in the library's own chronological order
and split the way the batched passes would split them: consecutive slices of
``cap`` per session, grouped by source within a slice, at most ``max_passes``
slices. Rows past that, or past the preview limit, are reported as
``projected_backlog_remaining``. Rows with the same timestamp keep the
preview's order; a real pass's ``ORDER BY`` leaves ties to SQLite, so the plan
can differ from the run only in which tied rows fall either side of a chunk
boundary (sizes and counts do not change).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

CAP_ENV = "LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY"
PASSES_ENV = "LOCI_CONSOLIDATE_MAX_PASSES"
BUDGET_ENV = "LOCI_CONSOLIDATE_TIME_BUDGET_S"
LOCK_TIMEOUT_ENV = "LOCI_CONSOLIDATE_LOCK_TIMEOUT_S"
DEFAULT_LOCK_TIMEOUT_S = 10.0
DEFAULT_CAP = 100
DEFAULT_MAX_PASSES = 50
DEFAULT_TIME_BUDGET_S = 900

_LOCK = threading.RLock()

logger = logging.getLogger(__name__)

_SUM_KEYS = ("items_consolidated", "summaries_created", "llm_used",
             "conflicts_resolved", "conflicts_detected_only")


class CapConfigError(ValueError):
    pass


class ConsolidationBusy(RuntimeError):
    """Another capped run (or conflict validation) holds the run lock."""


def lock_timeout_s(env: Mapping[str, str] = os.environ) -> float:
    raw = env.get(LOCK_TIMEOUT_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_LOCK_TIMEOUT_S
    try:
        value = float(raw.strip())
    except ValueError:
        value = -1.0
    # Lock.acquire(timeout=) raises OverflowError past threading.TIMEOUT_MAX.
    if not 0 <= value <= threading.TIMEOUT_MAX:
        raise CapConfigError(f"{LOCK_TIMEOUT_ENV} must be a number >= 0 and <= "
                             f"{threading.TIMEOUT_MAX:g}, got {raw!r}")
    return value


@contextmanager
def run_lock(timeout_s: Optional[float] = None) -> Iterator[None]:
    """Hold ``_LOCK``, waiting at most ``timeout_s`` (default from
    LOCI_CONSOLIDATE_LOCK_TIMEOUT_S, 10 s); raise ConsolidationBusy instead of
    waiting behind a run that may take up to the time budget. Re-entrant."""
    wait = lock_timeout_s() if timeout_s is None else timeout_s
    if not _LOCK.acquire(timeout=wait):
        raise ConsolidationBusy(
            f"another consolidation run holds the lock (waited {wait:g} s)")
    try:
        yield
    finally:
        _LOCK.release()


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


def time_budget_s(env: Mapping[str, str] = os.environ) -> int:
    return _positive_int(env, BUDGET_ENV, DEFAULT_TIME_BUDGET_S)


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


def _items(r: Mapping[str, Any]) -> int:
    return int(r.get("items_consolidated", 0) or 0)


def _unsupported(m: Any, dry_run: bool, cap: int) -> dict:
    result = dict(m.sleep_all_sessions(dry_run=dry_run))
    result["summary_cap"] = {"max_items_per_summary": cap, "applied": False,
                             "reason": "mnemosyne beam module has no SLEEP_BATCH_SIZE"}
    return result


def _dry_run(m: Any, cap: int, order_rows: Callable, passes_limit: int) -> dict:
    result = dict(m.sleep_all_sessions(dry_run=True))
    total = 0
    backlog = 0
    truncated = False
    session_results = []
    for sr in result.get("session_results") or []:
        sr = dict(sr)
        ids = [str(i) for i in (sr.get("consolidated_ids") or [])]
        eligible = sr.get("eligible")
        if eligible is not None and int(eligible) > len(ids):
            truncated = True
            backlog += int(eligible) - len(ids)
        if ids:
            ordered = order_rows(ids)
            kept = ordered[:cap * passes_limit]
            backlog += len(ordered) - len(kept)
            plan = plan_summaries(kept, cap)
            sr["planned_summaries"] = plan
            sr["uncapped_summaries_created"] = sr.get("summaries_created", 0)
            sr["summaries_created"] = len(plan)
        total += int(sr.get("summaries_created", 0) or 0)
        session_results.append(sr)
    result["session_results"] = session_results
    result["uncapped_summaries_created"] = result.get("summaries_created", 0)
    result["summaries_created"] = total
    result["summary_cap"] = {"max_items_per_summary": cap, "applied": True,
                             "mode": "dry_run_projection", "max_passes": passes_limit,
                             "projected_backlog_remaining": backlog,
                             "preview_truncated": truncated}
    return result


def _session_pass(session_sleep: Callable, pending: Mapping[str, int]) -> dict:
    """One later pass over the sessions with a backlog. A session whose sleep
    raises is recorded in ``error_details`` and the pass goes on, as the
    library's ``sleep_all_sessions`` does; earlier passes have already written
    rows, so aborting here would lose their result and the caller's audit."""
    srs, errors = [], []
    for sid in pending:
        try:
            sr = dict(session_sleep(sid))
        except Exception as exc:  # noqa: BLE001 -- reported per session, like the library
            logger.error("capped sleep: session %r failed: %r", sid, exc, exc_info=True)
            errors.append({"session_id": sid, "error": repr(exc)})
            continue
        sr["session_id"] = sid
        srs.append(sr)
    out: dict[str, Any] = {k: sum(int(s.get(k, 0) or 0) for s in srs) for k in _SUM_KEYS}
    out["session_results"] = srs
    out["errors"] = len(errors)
    out["error_details"] = errors
    out["model_refresh"] = {
        "proposals": sum(int((s.get("model_refresh") or {}).get("proposals", 0) or 0) for s in srs),
        "applied": sum(int((s.get("model_refresh") or {}).get("applied", 0) or 0) for s in srs)}
    return out


def _real_run(m: Any, cap: int, session_sleep: Optional[Callable], passes_limit: int,
              budget_s: float, clock: Callable[[], float]) -> dict:
    t0 = clock()
    passes: list[dict] = []
    pending: dict[str, int] = {}
    # Sessions whose sleep raised in any pass (the library's own error_details in
    # a full pass, ours in a per-session pass), with their last known backlog
    # (0 when unknown, e.g. a pass-1 failure). A later successful result for the
    # session (a full pass retries every session) clears it.
    failed: dict[str, int] = {}
    exact: set[str] = set()
    stopped = "drained"
    while True:
        if passes and session_sleep is not None:
            r = _session_pass(session_sleep, pending)
        else:
            r = dict(m.sleep_all_sessions(dry_run=False))
        passes.append(r)
        for e in r.get("error_details") or []:
            sid = str(e.get("session_id") or "default")
            failed[sid] = pending.get(sid, 0)
        new_pending: dict[str, int] = {}
        for sr in r.get("session_results") or []:
            sid = str(sr.get("session_id") or "default")
            failed.pop(sid, None)
            done = _items(sr)
            if sr.get("eligible") is not None:
                left = int(sr["eligible"]) - done
                exact.add(sid)
            elif sid in exact:
                left = pending.get(sid, 0) - done
            else:
                # no eligible count reported: a full batch means "maybe more"
                left = cap if done >= cap else 0
            if done == 0:
                left = 0
            if left > 0:
                new_pending[sid] = left
        pending = new_pending
        if not pending:
            if failed:
                stopped = "session_errors"
            break
        if len(passes) >= passes_limit:
            stopped = "max_passes"
            break
        if clock() - t0 >= budget_s:
            stopped = "time_budget"
            break

    result = dict(passes[0])
    for key in _SUM_KEYS:
        result[key] = sum(int(p.get(key, 0) or 0) for p in passes)
    result["error_details"] = [dict(e, **{"pass": n}) for n, p in enumerate(passes, 1)
                               for e in (p.get("error_details") or [])]
    result["errors"] = len(result["error_details"]) or sum(int(p.get("errors", 0) or 0)
                                                           for p in passes)
    result["model_refresh"] = {
        "proposals": sum(int((p.get("model_refresh") or {}).get("proposals", 0) or 0) for p in passes),
        "applied": sum(int((p.get("model_refresh") or {}).get("applied", 0) or 0) for p in passes)}
    result["pass_details"] = [{"pass": n, "items_consolidated": _items(p),
                               "error_details": p.get("error_details") or [],
                               "model_refresh": p.get("model_refresh"),
                               "degradation": p.get("degradation")}
                              for n, p in enumerate(passes, 1)]
    result["session_results"] = [
        dict(sr, **{"pass": n}) for n, p in enumerate(passes, 1)
        for sr in (p.get("session_results") or [])]
    result["status"] = "consolidated" if result["items_consolidated"] else "no_op"
    result["summary_cap"] = {"max_items_per_summary": cap, "applied": True,
                             "mode": "batched_passes", "passes": len(passes),
                             "backlog_remaining": sum(pending.values()) + sum(failed.values()),
                             "stopped": stopped}
    return result


def library_session_sleeper(beam: Any) -> Optional[Callable[[str], Mapping[str, Any]]]:
    """Per-session sleep for passes 2..N, built the way mnemosyne's
    sleep_all_sessions builds it (a BeamMemory per session, fleet census off).
    ``beam`` is a BeamMemory (or anything with ``sleep`` and ``db_path``)."""
    if beam is None or not callable(getattr(beam, "sleep", None)) or not hasattr(beam, "db_path"):
        return None
    cls = type(beam)

    def sleep(session_id: str):
        b = beam if session_id == getattr(beam, "session_id", None) else cls(
            session_id=session_id,
            db_path=beam.db_path,
            author_id=getattr(beam, "author_id", None),
            author_type=getattr(beam, "author_type", None),
        )
        try:
            return b.sleep(dry_run=False, _fleet_census=False)
        except TypeError:
            return b.sleep(dry_run=False)

    return sleep


def capped_sleep_all_sessions(
    m: Any,
    *,
    dry_run: bool,
    cap: int,
    beam_module: Any,
    order_rows: Callable[[Sequence[str]], list[tuple[str, str]]],
    max_passes: int = DEFAULT_MAX_PASSES,
    session_sleep: Optional[Callable[[str], Mapping[str, Any]]] = None,
    time_budget_s: float = DEFAULT_TIME_BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    if beam_module is None or not hasattr(beam_module, "SLEEP_BATCH_SIZE"):
        return _unsupported(m, dry_run, cap)
    with run_lock():
        if dry_run:
            return _dry_run(m, cap, order_rows, max_passes)
        with _batch_size(beam_module, cap):
            return _real_run(m, cap, session_sleep, max_passes, time_budget_s, clock)
