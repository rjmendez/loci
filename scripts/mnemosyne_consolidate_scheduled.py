#!/usr/bin/env python3
"""Scheduled Mnemosyne consolidation for this host (Windows scheduled task, every 20 min).

Neither scheduler that cron/jobs.json was written for runs it here: the Windows
Hermes gateway has no jobs installed and cannot run the bash sleep job, and
nothing in WSL runs cron. This script is the runner instead:

1. the gate (mnemosyne_activity_check.evaluate, job ``loci-scheduled-consolidate``)
   counts, per bank, the working memory a sleep pass would consolidate and
   fires when that count grew, or when it stayed pending past the gate's
   cooldown after its last fire (a sleep that did not happen is retried);
2. for each bank that fired, the capped consolidation (mcp/consolidation_cap)
   runs with Mnemosyne's LLM conflict validation pointed at the LiteLLM proxy
   (mcp/conflict_llm). ``max_calls_per_run`` is one budget for the whole run,
   shared by every bank;
3. one JSON line per fired bank (or one idle line) is appended to
   ~/.loci/logs/mnemosyne_consolidate.jsonl.

Mode: ``report`` (dry run with the cap; conflict pairs of each planned chunk are
validated by the LLM up to the cap, nothing is written) until
``install_date + report_days``; from that date ``real`` if
``real_after_report_week`` is true, else ``report`` forever. The first run in a
new mode logs a ``mode_switch`` line.

Commands:
  init     write ~/.loci/mnemosyne_consolidate.json with today as install_date
           (never overwrites)
  run      one scheduled run
  summary  aggregate the last --days (default 7) of the log as JSON

The LiteLLM key is read the way start_loci.ps1 reads it (LOCI_LITELLM_API_KEY,
else LITELLM_MASTER_KEY in %LOCALAPPDATA%\\litellm\\.env) and never logged.

``run`` sets MNEMOSYNE_LLM_ENABLED from the config (``mnemosyne_llm_enabled``,
default false: AAAK summaries, no local summarisation model) before mnemosyne
is imported, instead of inheriting whatever the task's environment holds.

Cost log: the library records a ``cost_entries`` row per parsed conflict
verdict. In real runs it writes the bank's own DB; report-mode previews write
~/.loci/logs/mnemosyne_conflict_cost.db (``DEFAULT_COST_DB``), never the bank and
never ~/.mnemosyne/data/cost_log.db.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "mcp"))

JOB = "loci-scheduled-consolidate"
LOCI_DIR = Path(os.path.expanduser("~/.loci"))
DEFAULT_CONFIG = LOCI_DIR / "mnemosyne_consolidate.json"
DEFAULT_LOG = LOCI_DIR / "logs" / "mnemosyne_consolidate.jsonl"
DEFAULT_STATE = LOCI_DIR / "state" / "mnemosyne_consolidate_state.json"
DEFAULT_COST_DB = LOCI_DIR / "logs" / "mnemosyne_conflict_cost.db"
STALE_LOCK_S = 2 * 3600


class ScheduleConfigError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def default_config(install_date: str) -> dict:
    return {
        "install_date": install_date,
        "report_days": 7,
        "real_after_report_week": True,
        "max_items_per_summary": 100,
        "max_passes": 50,
        "time_budget_s": 900,
        "mnemosyne_llm_enabled": False,
        "conflict_llm": {"enabled": True, "base_url": "http://127.0.0.1:4000",
                         "model": "simple-tier", "max_calls_per_run": 20},
    }


def init_config(path: Path, today: date) -> bool:
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(default_config(today.isoformat()), indent=2) + "\n", encoding="utf-8")
    return True


def load_config(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ScheduleConfigError(f"{path} does not exist; run 'init' first") from None
    except ValueError as exc:
        raise ScheduleConfigError(f"{path} is not valid JSON: {exc}") from None


def report_until(cfg: Mapping[str, Any]) -> date:
    raw = cfg.get("install_date")
    if not raw:
        raise ScheduleConfigError("config has no install_date")
    try:
        start = date.fromisoformat(str(raw))
    except ValueError:
        raise ScheduleConfigError(f"install_date is not YYYY-MM-DD: {raw!r}") from None
    return start + timedelta(days=int(cfg.get("report_days", 7)))


def mode_for(cfg: Mapping[str, Any], today: date) -> str:
    if today < report_until(cfg):
        return "report"
    return "real" if cfg.get("real_after_report_week") is True else "report"


def max_calls_per_run(cfg: Mapping[str, Any]) -> int:
    return int((cfg.get("conflict_llm") or {}).get("max_calls_per_run") or 20)


def conflict_env(cfg: Mapping[str, Any], base_env: Mapping[str, str]) -> dict:
    """Environment for conflict_llm.config_from_env: the config's settings over
    the process env (which keeps supplying the key)."""
    c = cfg.get("conflict_llm") or {}
    env = dict(base_env)
    env["LOCI_CONFLICT_LLM"] = "1" if c.get("enabled") else "0"
    env["LOCI_CONFLICT_LLM_BASE_URL"] = str(c.get("base_url") or "http://127.0.0.1:4000")
    env["LOCI_CONFLICT_LLM_MODEL"] = str(c.get("model") or "simple-tier")
    env["LOCI_CONFLICT_LLM_MAX_PER_RUN"] = str(max_calls_per_run(cfg))
    return env


def record_from_result(result: Mapping[str, Any], llm_stats: Mapping[str, Any],
                       preview: Mapping[str, Any] | None) -> dict:
    sizes = [int(p.get("item_count", 0)) for sr in result.get("session_results") or []
             for p in sr.get("planned_summaries") or []]
    rec = {
        "items": int(result.get("items_consolidated", 0) or 0),
        "summaries": int(result.get("summaries_created", 0) or 0),
        "uncapped_summaries": result.get("uncapped_summaries_created"),
        "planned_sizes": sizes,
        "conflicts_detected_uncapped": int(result.get("conflicts_detected_only", 0) or 0),
        "conflicts_resolved": int(result.get("conflicts_resolved", 0) or 0),
        "summary_cap": result.get("summary_cap"),
        "llm": dict(llm_stats),
    }
    if preview is not None:
        rec["conflict_preview"] = dict(preview)
    if "errors" in result:
        rec["errors"] = int(result.get("errors") or 0)
    return rec


def consolidate_bank(bank: str, dry_run: bool, cfg: Mapping[str, Any],
                     budget: Any = None, cost_db: Path | None = None) -> dict:
    """Capped consolidation of one bank with LLM conflict validation
    (library-backed). ``budget`` is the run's shared conflict_llm.CallBudget."""
    import consolidation_cap as cc
    import conflict_llm as cl
    import mnemosyne_banks as banks
    from mnemosyne.core import beam as B
    from mnemosyne.core import llm_conflict_detector as det

    db_path = str(banks.bank_db(bank))
    bm = B.BeamMemory(session_id="default", db_path=db_path)
    try:
        ccfg = cl.config_from_env(conflict_env(cfg, os.environ))
        with cl.conflict_validation(ccfg, det, B, budget) as stats:
            result = cc.capped_sleep_all_sessions(
                bm, dry_run=dry_run, cap=int(cfg.get("max_items_per_summary", 100)),
                beam_module=B,
                order_rows=lambda ids: cc.sqlite_order_rows(bm.conn, ids, B._SQL_CHRONO_TS),
                max_passes=int(cfg.get("max_passes", 50)),
                session_sleep=cc.library_session_sleeper(bm),
                time_budget_s=float(cfg.get("time_budget_s", 900)))
            preview = None
            if dry_run:
                planned = [p for sr in result.get("session_results") or []
                           for p in sr.get("planned_summaries") or []]
                preview = cl.preview_conflicts(bm, planned, det,
                                               Path(cost_db or DEFAULT_COST_DB))
    finally:
        B.close_thread_connection(db_path, allow_main_thread=True)
    return record_from_result(result, stats.as_dict(), preview)


def _new_budget(cfg: Mapping[str, Any]) -> Any:
    import conflict_llm as cl
    return cl.CallBudget(max_calls_per_run(cfg))


def _gate_eval(job: str) -> dict:
    import mnemosyne_activity_check as gate
    return gate.evaluate(job)


def _append(log_path: Path, obj: Mapping[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=False) + "\n")


def _take_lock(lock: Path) -> bool:
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime < STALE_LOCK_S:
                return False
            lock.unlink()
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except OSError:
            return False
    os.write(fd, f"pid {os.getpid()}".encode())
    os.close(fd)
    return True


def run(cfg: Mapping[str, Any], *, now: datetime, log_path: Path, state_path: Path,
        gate_eval: Callable[[str], dict] = _gate_eval,
        consolidate: Callable[[str, bool, Mapping[str, Any], Any], dict] | None = None) -> int:
    consolidate = consolidate or consolidate_bank
    ts = now.isoformat()
    mode = mode_for(cfg, now.date())
    lock = Path(str(state_path) + ".lock")
    if not _take_lock(lock):
        _append(log_path, {"ts": ts, "mode": mode, "gate": "skipped_locked"})
        return 0
    try:
        try:
            state = json.loads(Path(state_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        last = state.get("last_mode")
        if last is not None and last != mode:
            _append(log_path, {"ts": ts, "event": "mode_switch", "from": last, "to": mode,
                               "report_until": report_until(cfg).isoformat(),
                               "real_after_report_week": cfg.get("real_after_report_week") is True})
        Path(state_path).parent.mkdir(parents=True, exist_ok=True)
        Path(state_path).write_text(json.dumps({"last_mode": mode}), encoding="utf-8")

        result = gate_eval(JOB)
        warnings = [f"{n}: {e}" for n, e in result.get("blind") or []]
        warnings += [f"{n}: gate state could not be written: {e}"
                     for n, e in result.get("unwritable") or []]
        fired = [(bank, {"eligible_from": before, "eligible_to": after})
                 for bank, before, after in result.get("grew") or []]
        fired += [(bank, {"pending_eligible": count,
                          "last_fire": last.isoformat(sep=" ") if last else None})
                  for bank, count, last in result.get("pending") or []]
        if not fired:
            _append(log_path, {"ts": ts, "mode": mode, "gate": "idle", "warnings": warnings})
            return 0
        rc = 0
        budget = _new_budget(cfg)       # one conflict-validation budget for every bank
        for bank, why in fired:
            line = {"ts": ts, "mode": mode, "gate": "fired", "bank": bank, **why,
                    "warnings": warnings}
            try:
                line.update(consolidate(bank, mode == "report", cfg, budget))
            except Exception as exc:  # one bank failing must not hide the others
                line["error"] = f"{type(exc).__name__}: {exc}"
                rc = 1
            _append(log_path, line)
        return rc
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def summarize(log_path: Path, *, now: datetime, days: int = 7) -> dict:
    since = now - timedelta(days=days)
    out: dict[str, Any] = {
        "since": since.isoformat(), "until": now.isoformat(), "runs": 0, "idle": 0, "fired": 0,
        "errors": 0, "skipped_locked": 0, "unparsed_lines": 0, "modes": {}, "mode_switches": [],
        "banks": {}, "llm": {"calls": 0, "validated": 0, "failed": 0, "transport_errors": 0,
                             "parse_errors": 0, "validate_errors": 0, "confirmed": 0,
                             "skipped_cap": 0},
        "conflict_preview": {"pairs_detected": 0, "pairs_validated": 0, "pairs_failed": 0,
                             "would_invalidate": 0},
    }
    try:
        text = Path(log_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return out
    for raw in text.splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            ts = datetime.fromisoformat(row["ts"])
        except (ValueError, KeyError, TypeError):
            out["unparsed_lines"] += 1
            continue
        if not (since <= ts <= now):
            continue
        if row.get("event") == "mode_switch":
            out["mode_switches"].append({"ts": row["ts"], "from": row.get("from"), "to": row.get("to")})
            continue
        gate = row.get("gate")
        if gate is None:
            continue
        out["runs"] += 1
        out["modes"][row.get("mode")] = out["modes"].get(row.get("mode"), 0) + 1
        if gate == "idle":
            out["idle"] += 1
        elif gate == "skipped_locked":
            out["skipped_locked"] += 1
        elif gate == "fired":
            out["fired"] += 1
            b = out["banks"].setdefault(row.get("bank"), {"fired": 0, "errors": 0, "latest_items": None,
                                                          "latest_summaries": None, "max_items": 0})
            b["fired"] += 1
            if "error" in row:
                out["errors"] += 1
                b["errors"] += 1
                continue
            b["latest_items"] = row.get("items")
            b["latest_summaries"] = row.get("summaries")
            b["max_items"] = max(b["max_items"], int(row.get("items") or 0))
            llm = dict(row.get("llm") or {})
            if "failed" not in llm and "errors" in llm:
                # log lines written before the validated/failed split: their
                # `errors` were failed calls (and `calls` counted them too)
                llm["failed"] = llm["errors"]
            for k in out["llm"]:
                out["llm"][k] += int(llm.get(k, 0) or 0)
            for k in out["conflict_preview"]:
                out["conflict_preview"][k] += int((row.get("conflict_preview") or {}).get(k, 0) or 0)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_init = sub.add_parser("init")
    p_init.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_run = sub.add_parser("run")
    p_run.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_run.add_argument("--log", default=str(DEFAULT_LOG))
    p_run.add_argument("--state", default=str(DEFAULT_STATE))
    p_sum = sub.add_parser("summary")
    p_sum.add_argument("--log", default=str(DEFAULT_LOG))
    p_sum.add_argument("--days", type=int, default=7)
    args = parser.parse_args(argv)

    if args.cmd == "init":
        created = init_config(Path(args.config), _now().date())
        cfg = load_config(Path(args.config))
        print(json.dumps({"config": args.config, "created": created,
                          "install_date": cfg["install_date"],
                          "report_until": report_until(cfg).isoformat(),
                          "real_after_report_week": cfg.get("real_after_report_week")}))
        return 0
    if args.cmd == "run":
        cfg = load_config(Path(args.config))
        # Read by mnemosyne at import: set before consolidate_bank imports it.
        os.environ["MNEMOSYNE_LLM_ENABLED"] = (
            "true" if cfg.get("mnemosyne_llm_enabled") is True else "false")
        return run(cfg, now=_now(), log_path=Path(args.log), state_path=Path(args.state),
                   consolidate=consolidate_bank)
    print(json.dumps(summarize(Path(args.log), now=_now(), days=args.days), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
