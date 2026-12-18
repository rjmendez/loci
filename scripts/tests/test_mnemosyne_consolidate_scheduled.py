"""scripts/mnemosyne_consolidate_scheduled.py — the 20-minute Windows scheduled runner.

Owner decision 2026-12-17: run the memory consolidation on a schedule,
report-only for one week from the install date, then for real if
``real_after_report_week`` is set. Each run appends one JSON line per fired
bank (or one idle line) to ~/.loci/logs/mnemosyne_consolidate.jsonl.

The gate and the consolidation are dependencies of ``run`` and are faked with
recording fakes; the real gate has its own tests, the capped consolidation and
conflict validation are tested under mcp/tests. One end-to-end test drives
``main run`` through the real gate on a temp bank.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sqlite3
import sys
from datetime import datetime

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import mnemosyne_consolidate_scheduled as sched  # noqa: E402

INSTALL = "2026-12-18"


def _cfg(**over):
    cfg = sched.default_config(INSTALL)
    cfg.update(over)
    return cfg


def _at(day: str) -> datetime:
    return datetime.fromisoformat(f"{day}T12:00:00+00:00")


class Gate:
    def __init__(self, *results):
        self.results = list(results)
        self.jobs: list[str] = []

    def __call__(self, job):
        self.jobs.append(job)
        return self.results.pop(0)


class Consolidate:
    def __init__(self, record=None, exc=None):
        self.calls: list[tuple[str, bool]] = []
        self.record = record or {"items": 874, "summaries": 9, "planned_sizes": [100] * 8 + [74]}
        self.exc = exc

    def __call__(self, bank, dry_run, cfg):
        self.calls.append((bank, dry_run))
        if self.exc:
            raise self.exc
        return dict(self.record)


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _run(tmp_path, cfg, now, gate, cons):
    return sched.run(cfg, now=now, log_path=tmp_path / "log.jsonl",
                     state_path=tmp_path / "state.json", gate_eval=gate, consolidate=cons)


# ── mode by date ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("day,flag,want", [
    ("2026-12-18", True, "report"),
    ("2026-12-24", True, "report"),     # last report day: install + 6
    ("2026-12-25", True, "real"),       # install + 7
    ("2027-01-30", True, "real"),
    ("2026-12-25", False, "report"),
    ("2027-01-30", False, "report"),
])
def test_mode_follows_the_install_date_and_flag(day, flag, want):
    assert sched.mode_for(_cfg(real_after_report_week=flag), _at(day).date()) == want


def test_report_until_date_is_exact():
    assert sched.report_until(_cfg()).isoformat() == "2026-12-25"


def test_config_without_install_date_is_rejected():
    cfg = _cfg()
    del cfg["install_date"]
    with pytest.raises(sched.ScheduleConfigError, match="install_date"):
        sched.mode_for(cfg, _at("2026-12-20").date())


# ── a run ────────────────────────────────────────────────────────────────────

def test_idle_run_logs_one_line_and_does_not_consolidate(tmp_path):
    cons = Consolidate()
    rc = _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [], "blind": []}), cons)
    assert rc == 0
    assert cons.calls == []
    assert _lines(tmp_path / "log.jsonl") == [
        {"ts": "2026-12-19T12:00:00+00:00", "mode": "report", "gate": "idle", "warnings": []}]


def test_report_mode_dry_runs_each_grown_bank_and_logs_it(tmp_path):
    cons = Consolidate()
    gate = Gate({"grew": [("default", 3180, 3182)], "blind": []})
    rc = _run(tmp_path, _cfg(), _at("2026-12-19"), gate, cons)
    assert rc == 0
    assert gate.jobs == ["loci-scheduled-consolidate"]
    assert cons.calls == [("default", True)]
    assert _lines(tmp_path / "log.jsonl") == [{
        "ts": "2026-12-19T12:00:00+00:00", "mode": "report", "gate": "fired",
        "bank": "default", "eligible_from": 3180, "eligible_to": 3182, "warnings": [],
        "items": 874, "summaries": 9, "planned_sizes": [100] * 8 + [74]}]


def test_real_mode_runs_for_real(tmp_path):
    cons = Consolidate()
    _run(tmp_path, _cfg(), _at("2026-12-26"), Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    assert cons.calls == [("default", False)]
    assert _lines(tmp_path / "log.jsonl")[0]["mode"] == "real"


def test_flag_off_keeps_reporting_after_the_week(tmp_path):
    cons = Consolidate()
    _run(tmp_path, _cfg(real_after_report_week=False), _at("2026-12-26"),
         Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    assert cons.calls == [("default", True)]


def test_mode_switch_is_logged_once(tmp_path):
    idle = {"grew": [], "blind": []}
    gate = Gate(idle, idle, idle)
    for day in ("2026-12-24", "2026-12-25", "2026-12-26"):
        _run(tmp_path, _cfg(), _at(day), gate, Consolidate())
    lines = _lines(tmp_path / "log.jsonl")
    assert [x.get("event") for x in lines] == [None, "mode_switch", None, None]
    assert lines[1] == {"ts": "2026-12-25T12:00:00+00:00", "event": "mode_switch",
                        "from": "report", "to": "real", "report_until": "2026-12-25",
                        "real_after_report_week": True}


def test_no_mode_switch_line_while_the_mode_holds(tmp_path):
    idle = {"grew": [], "blind": []}
    gate = Gate(idle, idle)
    for day in ("2026-12-19", "2026-12-20"):
        _run(tmp_path, _cfg(), _at(day), gate, Consolidate())
    assert [x.get("event") for x in _lines(tmp_path / "log.jsonl")] == [None, None]


def test_a_failing_bank_is_logged_as_an_error_and_the_run_continues(tmp_path):
    cons = Consolidate(exc=sqlite3.OperationalError("database is locked"))
    gate = Gate({"grew": [("default", 1, 2), ("deep_think", 0, 4)], "blind": []})
    rc = _run(tmp_path, _cfg(), _at("2026-12-19"), gate, cons)
    assert cons.calls == [("default", True), ("deep_think", True)]
    lines = _lines(tmp_path / "log.jsonl")
    assert [(x["bank"], x["error"]) for x in lines] == [
        ("default", "OperationalError: database is locked"),
        ("deep_think", "OperationalError: database is locked")]
    assert rc == 1


def test_gate_warnings_are_logged(tmp_path):
    _run(tmp_path, _cfg(), _at("2026-12-19"),
         Gate({"grew": [], "blind": [("default", "bank DB not found: X")]}), Consolidate())
    assert _lines(tmp_path / "log.jsonl")[0]["warnings"] == ["default: bank DB not found: X"]


def test_overlapping_run_is_skipped_and_logged(tmp_path):
    cons = Consolidate()
    lock = tmp_path / "state.json.lock"
    lock.write_text("pid 1")
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    assert cons.calls == []
    assert _lines(tmp_path / "log.jsonl") == [
        {"ts": "2026-12-19T12:00:00+00:00", "mode": "report", "gate": "skipped_locked"}]


def test_lock_is_released_after_a_run(tmp_path):
    cons = Consolidate()
    idle = {"grew": [], "blind": []}
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate(idle, idle), cons)
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate(idle), cons)
    assert [x["gate"] for x in _lines(tmp_path / "log.jsonl")] == ["idle", "idle"]
    assert not (tmp_path / "state.json.lock").exists()


# ── config file ──────────────────────────────────────────────────────────────

def test_init_writes_the_install_date_once(tmp_path):
    p = tmp_path / "cfg.json"
    assert sched.init_config(p, _at("2026-12-18").date()) is True
    assert json.loads(p.read_text()) == sched.default_config("2026-12-18")
    assert sched.init_config(p, _at("2026-12-30").date()) is False
    assert json.loads(p.read_text())["install_date"] == "2026-12-18"


def test_default_config_values():
    assert sched.default_config(INSTALL) == {
        "install_date": "2026-12-18", "report_days": 7, "real_after_report_week": True,
        "max_items_per_summary": 100, "max_passes": 50, "time_budget_s": 900,
        "conflict_llm": {"enabled": True, "base_url": "http://127.0.0.1:4000",
                         "model": "simple-tier", "max_calls_per_run": 20},
    }


def test_conflict_env_from_config_keeps_the_key_source_but_sets_the_rest():
    env = sched.conflict_env(_cfg(), {"LOCI_LITELLM_API_KEY": "sk-SECRET", "PATH": "x"})
    assert env == {"LOCI_CONFLICT_LLM": "1", "LOCI_CONFLICT_LLM_BASE_URL": "http://127.0.0.1:4000",
                   "LOCI_CONFLICT_LLM_MODEL": "simple-tier", "LOCI_CONFLICT_LLM_MAX_PER_RUN": "20",
                   "LOCI_LITELLM_API_KEY": "sk-SECRET", "PATH": "x"}


def test_conflict_env_disabled():
    cfg = _cfg()
    cfg["conflict_llm"] = dict(cfg["conflict_llm"], enabled=False)
    assert sched.conflict_env(cfg, {})["LOCI_CONFLICT_LLM"] == "0"


# ── weekly summary ───────────────────────────────────────────────────────────

def test_weekly_summary_aggregates_the_last_seven_days(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [
        {"ts": "2026-12-10T00:00:00+00:00", "mode": "report", "gate": "idle", "warnings": []},  # too old
        {"ts": "2026-12-19T00:00:00+00:00", "mode": "report", "gate": "idle", "warnings": []},
        {"ts": "2026-12-19T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 874, "summaries": 9, "planned_sizes": [100] * 8 + [74],
         "conflict_preview": {"pairs_detected": 120, "pairs_validated": 20, "would_invalidate": 3},
         "llm": {"calls": 20, "errors": 1, "confirmed": 3, "skipped_cap": 100}},
        {"ts": "2026-12-20T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 880, "summaries": 9, "planned_sizes": [100] * 8 + [80],
         "conflict_preview": {"pairs_detected": 125, "pairs_validated": 20, "would_invalidate": 2},
         "llm": {"calls": 20, "errors": 0, "confirmed": 2, "skipped_cap": 105}},
        {"ts": "2026-12-20T00:40:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "error": "OperationalError: database is locked"},
        {"ts": "2026-12-25T12:00:00+00:00", "event": "mode_switch", "from": "report", "to": "real"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n", encoding="utf-8")
    assert sched.summarize(log, now=_at("2026-12-25"), days=7) == {
        "since": "2026-12-18T12:00:00+00:00", "until": "2026-12-25T12:00:00+00:00",
        "runs": 4, "idle": 1, "fired": 3, "errors": 1, "skipped_locked": 0, "unparsed_lines": 1,
        "modes": {"report": 4},
        "mode_switches": [{"ts": "2026-12-25T12:00:00+00:00", "from": "report", "to": "real"}],
        "banks": {"default": {"fired": 3, "errors": 1, "latest_items": 880, "latest_summaries": 9,
                              "max_items": 880}},
        "llm": {"calls": 40, "errors": 1, "confirmed": 5, "skipped_cap": 205},
        "conflict_preview": {"pairs_detected": 245, "pairs_validated": 40, "would_invalidate": 5},
    }


def test_summary_command_prints_json(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"ts": "2026-12-19T00:00:00+00:00", "mode": "report",
                               "gate": "idle", "warnings": []}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sched, "_now", lambda: _at("2026-12-20"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = sched.main(["summary", "--log", str(log)])
    assert rc == 0
    assert json.loads(out.getvalue())["runs"] == 1


# ── main run, end to end through the real gate ───────────────────────────────

def test_main_run_uses_the_real_gate_and_never_logs_the_key(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    conn = sqlite3.connect(data / "mnemosyne.db")
    conn.execute("CREATE TABLE working_memory (id TEXT PRIMARY KEY, content TEXT, source TEXT, "
                 "timestamp TEXT, consolidated_at TEXT, pinned INTEGER, superseded_by TEXT)")
    conn.executemany("INSERT INTO working_memory VALUES (?, 'c', 'loci-mcp', '2026-12-01T00:00:00', "
                     "NULL, 0, NULL)", [(f"r{i}",) for i in range(5)])
    conn.commit()
    conn.close()
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(data))
    monkeypatch.setenv("MNEMOSYNE_GATE_STATE_DIR", str(tmp_path / "gate"))
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "sk-SECRET-xyz")
    cfgp = tmp_path / "cfg.json"
    sched.init_config(cfgp, _at("2026-12-18").date())
    cons = Consolidate()
    monkeypatch.setattr(sched, "consolidate_bank", cons)
    monkeypatch.setattr(sched, "_now", lambda: _at("2026-12-19"))
    log = tmp_path / "log.jsonl"
    rc = sched.main(["run", "--config", str(cfgp), "--log", str(log),
                     "--state", str(tmp_path / "state.json")])
    assert rc == 0
    assert cons.calls == [("default", True)]
    assert "sk-SECRET-xyz" not in log.read_text(encoding="utf-8")
    line = _lines(log)[0]
    assert (line["eligible_from"], line["eligible_to"]) == (0, 5)


def test_main_run_without_config_fails_loudly(tmp_path):
    with pytest.raises(sched.ScheduleConfigError, match="run 'init' first"):
        sched.main(["run", "--config", str(tmp_path / "missing.json"),
                    "--log", str(tmp_path / "l.jsonl"), "--state", str(tmp_path / "s.json")])


# ── the consolidation step itself, with the library faked ───────────────────

def test_consolidate_record_from_a_report_result():
    result = {"items_consolidated": 874, "summaries_created": 9, "uncapped_summaries_created": 1,
              "conflicts_detected_only": 15974, "conflicts_resolved": 0,
              "session_results": [{"session_id": "default", "planned_summaries": [
                  {"item_count": 100}] * 8 + [{"item_count": 74}]}],
              "summary_cap": {"mode": "dry_run_projection", "projected_backlog_remaining": 0,
                              "preview_truncated": False}}
    stats = {"enabled": True, "model": "simple-tier", "max_calls": 20, "calls": 20, "errors": 0,
             "confirmed": 2, "skipped_cap": 7}
    preview = {"pairs_detected": 27, "pairs_validated": 20, "would_invalidate": 2}
    assert sched.record_from_result(result, stats, preview) == {
        "items": 874, "summaries": 9, "uncapped_summaries": 1,
        "planned_sizes": [100] * 8 + [74], "conflicts_detected_uncapped": 15974,
        "conflicts_resolved": 0, "summary_cap": result["summary_cap"],
        "llm": stats, "conflict_preview": preview}


def test_consolidate_record_from_a_real_result():
    result = {"items_consolidated": 874, "summaries_created": 9, "conflicts_detected_only": 300,
              "conflicts_resolved": 4, "errors": 0,
              "session_results": [{"session_id": "default"}],
              "summary_cap": {"mode": "batched_passes", "passes": 9, "backlog_remaining": 0,
                              "stopped": "drained"}}
    stats = {"enabled": True, "model": "simple-tier", "max_calls": 20, "calls": 20, "errors": 1,
             "confirmed": 4, "skipped_cap": 0}
    assert sched.record_from_result(result, stats, None) == {
        "items": 874, "summaries": 9, "uncapped_summaries": None, "planned_sizes": [],
        "conflicts_detected_uncapped": 300, "conflicts_resolved": 4,
        "summary_cap": result["summary_cap"], "llm": stats, "errors": 0}
