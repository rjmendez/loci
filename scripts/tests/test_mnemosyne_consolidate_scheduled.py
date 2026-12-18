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
import os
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
        self.budgets: list = []
        self.record = record or {"items": 874, "summaries": 9, "planned_sizes": [100] * 8 + [74]}
        self.exc = exc

    def __call__(self, bank, dry_run, cfg, budget=None):
        self.calls.append((bank, dry_run))
        self.budgets.append(budget)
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


def test_unwritable_gate_state_is_logged_as_a_warning(tmp_path):
    """The gate reports state it could not write apart from banks it could not
    read; the runner logs both, each with its own wording."""
    _run(tmp_path, _cfg(), _at("2026-12-19"),
         Gate({"grew": [], "blind": [("deep_think", "bank DB not found: Y")],
               "unwritable": [("default", "S/default.count (PermissionError)")]}), Consolidate())
    assert _lines(tmp_path / "log.jsonl")[0]["warnings"] == [
        "deep_think: bank DB not found: Y",
        "default: gate state could not be written: S/default.count (PermissionError)"]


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
        "mnemosyne_llm_enabled": False,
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
         "conflict_preview": {"pairs_detected": 120, "pairs_validated": 17, "pairs_failed": 3,
                              "would_invalidate": 3},
         "llm": {"calls": 20, "validated": 17, "failed": 3, "transport_errors": 2,
                 "parse_errors": 1, "validate_errors": 0, "confirmed": 3, "skipped_cap": 100}},
        {"ts": "2026-12-20T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 880, "summaries": 9, "planned_sizes": [100] * 8 + [80],
         "conflict_preview": {"pairs_detected": 125, "pairs_validated": 19, "pairs_failed": 1,
                              "would_invalidate": 2},
         "llm": {"calls": 20, "validated": 19, "failed": 1, "transport_errors": 0,
                 "parse_errors": 0, "validate_errors": 1, "confirmed": 2, "skipped_cap": 105}},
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
        "llm": {"calls": 40, "validated": 36, "failed": 4, "transport_errors": 2,
                "parse_errors": 1, "validate_errors": 1, "confirmed": 5, "skipped_cap": 205},
        "conflict_preview": {"pairs_detected": 245, "pairs_validated": 36, "pairs_failed": 4,
                             "would_invalidate": 5},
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
    stats = {"enabled": True, "model": "simple-tier", "max_calls": 20, "calls": 20,
             "validated": 20, "failed": 0, "confirmed": 2, "skipped_cap": 7}
    preview = {"pairs_detected": 27, "pairs_validated": 20, "pairs_failed": 0,
               "would_invalidate": 2}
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
    stats = {"enabled": True, "model": "simple-tier", "max_calls": 20, "calls": 20,
             "validated": 19, "failed": 1, "confirmed": 4, "skipped_cap": 0}
    assert sched.record_from_result(result, stats, None) == {
        "items": 874, "summaries": 9, "uncapped_summaries": None, "planned_sizes": [],
        "conflicts_detected_uncapped": 300, "conflicts_resolved": 4,
        "summary_cap": result["summary_cap"], "llm": stats, "errors": 0}


# ── review fixes: pending banks, shared budget, stale lock, env, real library ─

def test_a_pending_bank_is_consolidated_and_logged(tmp_path):
    """The gate re-fires a bank whose eligible rows a sleep did not consume."""
    cons = Consolidate()
    gate = Gate({"grew": [], "pending": [("default", 7, datetime(2026, 12, 19, 6, 0))],
                 "blind": []})
    rc = _run(tmp_path, _cfg(), _at("2026-12-19"), gate, cons)
    assert rc == 0
    assert cons.calls == [("default", True)]
    assert _lines(tmp_path / "log.jsonl") == [{
        "ts": "2026-12-19T12:00:00+00:00", "mode": "report", "gate": "fired",
        "bank": "default", "pending_eligible": 7, "last_fire": "2026-12-19 06:00:00",
        "warnings": [], "items": 874, "summaries": 9, "planned_sizes": [100] * 8 + [74]}]


def test_no_growth_and_nothing_pending_is_idle(tmp_path):
    """Twin of the above."""
    cons = Consolidate()
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [], "pending": [], "blind": []}), cons)
    assert cons.calls == []
    assert _lines(tmp_path / "log.jsonl")[0]["gate"] == "idle"


def test_every_bank_in_a_run_gets_the_same_conflict_budget(tmp_path):
    cfg = _cfg()
    cfg["conflict_llm"] = dict(cfg["conflict_llm"], max_calls_per_run=5)
    cons = Consolidate()
    gate = Gate({"grew": [("default", 1, 2), ("deep_think", 0, 4)],
                 "pending": [("dama-gotchi", 3, None)], "blind": []})
    _run(tmp_path, cfg, _at("2026-12-19"), gate, cons)
    assert [b for b, _ in cons.calls] == ["default", "deep_think", "dama-gotchi"]
    first = cons.budgets[0]
    assert (type(first).__name__, first.limit, first.used) == ("CallBudget", 5, 0)
    assert all(b is first for b in cons.budgets)


def test_each_run_gets_a_fresh_budget(tmp_path):
    """Twin: the budget is per run, not per process."""
    cons = Consolidate()
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [("default", 2, 3)], "blind": []}), cons)
    assert cons.budgets[0] is not cons.budgets[1]
    assert (cons.budgets[1].limit, cons.budgets[1].used) == (20, 0)


def test_a_stale_lock_is_taken_over(tmp_path):
    import os
    import time
    cons = Consolidate()
    lock = tmp_path / "state.json.lock"
    lock.write_text("pid 1")
    old = time.time() - sched.STALE_LOCK_S - 5
    os.utime(lock, (old, old))
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    assert cons.calls == [("default", True)]
    assert _lines(tmp_path / "log.jsonl")[0]["gate"] == "fired"
    assert not lock.exists()


def test_a_lock_just_under_the_stale_age_is_respected(tmp_path):
    """Twin: 60 s younger than the stale age, the other run still owns it."""
    import os
    import time
    cons = Consolidate()
    lock = tmp_path / "state.json.lock"
    lock.write_text("pid 1")
    young = time.time() - sched.STALE_LOCK_S + 60
    os.utime(lock, (young, young))
    _run(tmp_path, _cfg(), _at("2026-12-19"), Gate({"grew": [("default", 1, 2)], "blind": []}), cons)
    assert cons.calls == []
    assert lock.read_text() == "pid 1"


@pytest.mark.parametrize("flag,want", [(False, "false"), (True, "true"), ("absent", "false")])
def test_main_run_sets_mnemosyne_llm_enabled_from_the_config(tmp_path, monkeypatch, flag, want):
    """'absent' is a config written before the key existed (every install so far)."""
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "true" if want == "false" else "false")
    monkeypatch.setenv("MNEMOSYNE_GATE_STATE_DIR", str(tmp_path / "gate"))
    cfgp = tmp_path / "cfg.json"
    cfg = _cfg(mnemosyne_llm_enabled=flag)
    if flag == "absent":
        del cfg["mnemosyne_llm_enabled"]
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(tmp_path / "no-data"))
    monkeypatch.setattr(sched, "_now", lambda: _at("2026-12-19"))
    rc = sched.main(["run", "--config", str(cfgp), "--log", str(tmp_path / "l.jsonl"),
                     "--state", str(tmp_path / "s.json")])
    assert rc == 0
    assert os.environ["MNEMOSYNE_LLM_ENABLED"] == want


# ── consolidate_bank against the installed mnemosyne library ────────────────

def _hash_tables(db) -> dict:
    """sha256 of every non-virtual table's rows, sorted."""
    import hashlib
    conn = sqlite3.connect(db)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND sql NOT LIKE 'CREATE VIRTUAL TABLE%' ORDER BY name")]
        out = {}
        for n in names:
            rows = sorted(repr(tuple(r)) for r in conn.execute(f'SELECT * FROM "{n}"'))
            out[n] = hashlib.sha256("\n".join(rows).encode()).hexdigest()
        return out
    finally:
        conn.close()


@pytest.fixture
def real_bank(tmp_path, monkeypatch):
    """A scratch bank created by the installed library: 30 rows a month old,
    one minute apart, every third from 'hermes'. Embeddings and the
    summarising LLM off."""
    B = pytest.importorskip("mnemosyne.core.beam")
    monkeypatch.setenv("MNEMOSYNE_EMBEDDINGS_OFF", "1")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    monkeypatch.delenv("LOCI_LITELLM_API_KEY", raising=False)
    monkeypatch.setenv("LOCI_LITELLM_ENV_FILE", str(tmp_path / "no.env"))
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(data))
    db = data / "mnemosyne.db"
    bm = B.BeamMemory(session_id="default", db_path=str(db))
    for i in range(30):
        bm.remember(f"note {i}: the build cache for job {i} lives on disk {i % 4}",
                    source="loci-mcp" if i % 3 else "hermes", importance=0.5)
    bm.conn.execute("UPDATE working_memory SET timestamp = "
                    "datetime('2026-11-01 00:00:00', '+' || rowid || ' minutes')")
    bm.conn.commit()
    B.close_thread_connection(str(db), allow_main_thread=True)
    return B, db


def _cfg_llm_off():
    cfg = _cfg(max_items_per_summary=10)
    cfg["conflict_llm"] = dict(cfg["conflict_llm"], enabled=False)
    return cfg


def test_report_mode_on_the_real_library_changes_no_table(real_bank, tmp_path, monkeypatch):
    B, db = real_bank
    closed = []
    real_close = B.close_thread_connection
    monkeypatch.setattr(B, "close_thread_connection",
                        lambda *a, **k: closed.append((a, k)) or real_close(*a, **k))
    before = _hash_tables(db)
    rec = sched.consolidate_bank("default", True, _cfg_llm_off(), None, tmp_path / "cost.db")
    assert _hash_tables(db) == before
    # chunks of 10 in time order; every third row is 'hermes', grouped by source
    assert (rec["items"], rec["summaries"], rec["planned_sizes"]) == (30, 6, [4, 6, 7, 3, 7, 3])
    assert rec["summary_cap"]["mode"] == "dry_run_projection"
    assert closed == [((str(db),), {"allow_main_thread": True})]
    db.unlink()                     # no handle left open (Windows refuses otherwise)


def test_real_mode_on_the_real_library_changes_the_bank(real_bank, tmp_path):
    """Twin: the same bank and call with dry_run=False does write."""
    B, db = real_bank
    before = _hash_tables(db)
    rec = sched.consolidate_bank("default", False, _cfg_llm_off(), None, tmp_path / "cost.db")
    after = _hash_tables(db)
    assert (rec["items"], rec["summaries"]) == (30, 6)
    assert after["working_memory"] != before["working_memory"]
    assert after["episodic_memory"] != before["episodic_memory"]
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM working_memory "
                            "WHERE consolidated_at IS NULL").fetchone()[0] == 0
    finally:
        conn.close()


def test_consolidate_bank_spends_the_runs_shared_budget(real_bank, tmp_path, monkeypatch):
    """The budget passed in is the one validation draws on: its limit is what
    the record reports, and a spent budget leaves the library's pair budget 0."""
    import conflict_llm as cl
    import consolidation_cap
    B, _ = real_bank
    budget = cl.CallBudget(7, used=7)
    seen = []
    real_capped = consolidation_cap.capped_sleep_all_sessions

    def spy(*a, **k):
        seen.append(B._CONFLICT_PAIR_BUDGET)
        return real_capped(*a, **k)

    monkeypatch.setattr(consolidation_cap, "capped_sleep_all_sessions", spy)
    rec = sched.consolidate_bank("default", True, _cfg(max_items_per_summary=10), budget,
                                 tmp_path / "cost.db")
    assert seen == [0]
    assert (rec["llm"]["enabled"], rec["llm"]["max_calls"], rec["llm"]["calls"]) == (True, 7, 0)



def test_summary_reads_legacy_llm_errors_as_failed(tmp_path):
    """Lines logged before the validated/failed split carry llm.errors."""
    log = tmp_path / "log.jsonl"
    rows = [
        {"ts": "2026-12-19T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 10, "summaries": 1, "llm": {"calls": 20, "errors": 3, "confirmed": 2,
                                              "skipped_cap": 4}},
        {"ts": "2026-12-20T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 10, "summaries": 1, "llm": {"calls": 5, "validated": 4, "failed": 1,
                                              "transport_errors": 1, "parse_errors": 0,
                                              "validate_errors": 0, "confirmed": 1,
                                              "skipped_cap": 0}},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert sched.summarize(log, now=_at("2026-12-21"), days=7)["llm"] == {
        "calls": 25, "validated": 4, "failed": 4, "transport_errors": 1, "parse_errors": 0,
        "validate_errors": 0, "confirmed": 3, "skipped_cap": 4}


def test_summary_does_not_double_count_new_lines_that_also_carry_errors(tmp_path):
    """Twin: a new-format line is summed as is even if it has an `errors` key."""
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(
        {"ts": "2026-12-19T00:20:00+00:00", "mode": "report", "gate": "fired", "bank": "default",
         "items": 1, "summaries": 1, "llm": {"calls": 2, "validated": 1, "failed": 1,
                                             "errors": 9}}) + "\n", encoding="utf-8")
    assert sched.summarize(log, now=_at("2026-12-21"), days=7)["llm"]["failed"] == 1
