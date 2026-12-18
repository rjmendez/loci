"""scripts/mnemosyne_activity_check.py — the gate in front of the 20-minute memory jobs.

Contract: print a line when a bank's *consolidatable* working memory grew since
*this job's* last look, print a WARNING when a bank that should be readable is
not, and print nothing when idle (the cron agent reads silence as "nothing to do").

Defects these tests pin:

* The stored count was only written when the count grew, so once the count
  fell below the stored mark the gate never fired again. The gate now records
  every count it observes.
* Sleep never deletes working memory: it stamps ``consolidated_at``. A total
  row count only rises, so the gate counts what a sleep pass would consolidate
  (unconsolidated, unpinned, unsuperseded, older than the sleep cutoff), which
  drops when a sleep ran. The fixtures model a sleep by stamping
  ``consolidated_at``, never by deleting rows.
* Rows the summarizer writes itself (source ``session-summary``) are not
  counted, so the jobs do not re-fire on their own output.
* ``mnemosyne-consolidation`` and ``mnemosyne-session-summarizer`` shared one
  state file, so whichever ran first consumed the growth and the other stayed
  silent. Each job now has its own state directory.

Bank names and paths come from ``scripts/mnemosyne_banks.py``, the same list
``mnemosyne_sleep_all.sh`` iterates. Stdlib only: the test-scripts CI job
installs pytest, pytest-timeout and aiohttp and nothing else.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import mnemosyne_activity_check as gate  # noqa: E402
import mnemosyne_banks as banks  # noqa: E402

JOB_A = "mnemosyne-consolidation"
JOB_B = "mnemosyne-session-summarizer"
OLD = "2026-12-01T00:00:00"          # well before any sleep cutoff


def _recent() -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=1)).replace(tzinfo=None).isoformat()


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    state = tmp_path / "state"
    data.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(data))
    monkeypatch.setenv("MNEMOSYNE_GATE_STATE_DIR", str(state))
    return data, state


def _db(data: pathlib.Path, bank: str) -> pathlib.Path:
    rel = dict(banks.BANKS)[bank]
    return (data if rel == "." else data / rel) / "mnemosyne.db"


def _add(data, bank, n, *, ts=OLD, source="loci-mcp", pinned=0, superseded=None,
         consolidated=None, prefix="r"):
    db = _db(data, bank)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS working_memory (id TEXT PRIMARY KEY, content TEXT, "
                 "source TEXT, timestamp TEXT, consolidated_at TEXT, pinned INTEGER, "
                 "superseded_by TEXT)")
    start = conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
    conn.executemany(
        "INSERT INTO working_memory VALUES (?,?,?,?,?,?,?)",
        [(f"{prefix}{start + i}", "c", source, ts, consolidated, pinned, superseded)
         for i in range(n)])
    conn.commit()
    conn.close()


def _sleep_consolidates(data, bank, n):
    """What a sleep pass does: stamp consolidated_at on the n oldest eligible rows."""
    conn = sqlite3.connect(_db(data, bank))
    conn.execute("UPDATE working_memory SET consolidated_at = '2026-12-17T00:00:00' WHERE id IN "
                 "(SELECT id FROM working_memory WHERE consolidated_at IS NULL LIMIT ?)", (n,))
    conn.commit()
    conn.close()


def run_gate(job: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = gate.main(["--job", job])
    assert rc == 0
    return out.getvalue()


def grew(detail: str, names: str) -> str:
    return (f"consolidatable working_memory grew: {detail}. "
            f"Run mnemosyne_sleep now for bank(s): {names}.\n")


def new_rows(detail: str, names: str) -> str:
    """The summarizer's line: rows written since its last fire, any age."""
    return (f"working_memory grew (new rows since last fire): {detail}. "
            f"Run mnemosyne_sleep now for bank(s): {names}.\n")


def pending(detail: str, fired: str, names: str) -> str:
    return (f"consolidatable working_memory still pending: {detail}; no drop since the "
            f"last fire at {fired}. Run mnemosyne_sleep now for bank(s): {names}.\n")


# ── what is counted ──────────────────────────────────────────────────────────

def test_only_rows_a_sleep_would_consolidate_are_counted(env):
    data, _ = env
    _add(data, "default", 4)                                  # eligible
    _add(data, "default", 3, ts=_recent(), prefix="new")      # younger than the cutoff
    _add(data, "default", 2, consolidated="2026-12-02", prefix="done")
    _add(data, "default", 2, pinned=1, prefix="pin")
    _add(data, "default", 1, superseded="x", prefix="sup")
    _add(data, "default", 5, source="session-summary", prefix="sum")
    _add(data, "default", 1, ts="not a date", prefix="bad")
    assert gate.eligible_count("default") == (4, None)


def test_each_eligible_row_kind_is_counted_when_eligible(env):
    """Positive twin: the same kinds, all made eligible, are all counted."""
    data, _ = env
    _add(data, "default", 4)
    _add(data, "default", 3, prefix="new")
    _add(data, "default", 2, prefix="done")
    _add(data, "default", 2, prefix="pin")
    _add(data, "default", 1, prefix="sup")
    _add(data, "default", 5, source="loci-mcp", prefix="sum")
    _add(data, "default", 1, ts="2026-12-01 00:00:00", prefix="bad")
    _add(data, "default", 2, pinned=None, prefix="pnull")    # pinned NULL = not pinned
    assert gate.eligible_count("default") == (20, None)


def test_fallback_rules_match_the_installed_library():
    beam = pytest.importorskip("mnemosyne.core.beam")
    assert gate.FALLBACK_SQL_CHRONO_TS == beam._SQL_CHRONO_TS
    assert gate.FALLBACK_SQL_PLACEABLE_TS == beam._SQL_PLACEABLE_TS
    assert gate.sleep_rules()["source"] == "mnemosyne"


def test_sleep_cutoff_is_half_the_ttl_in_naive_utc():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    assert gate.sleep_cutoff(now, 168) == "2026-12-14 00:00:00"
    assert gate.sleep_cutoff(now.astimezone(timezone(timedelta(hours=-5))), 168) == "2026-12-14 00:00:00"


def test_db_path_with_uri_special_characters_is_read(tmp_path, monkeypatch):
    data = tmp_path / "odd dir #1 %20"
    data.mkdir()
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(data))
    _add(data, "default", 2)
    assert gate.eligible_count("default") == (2, None)


# ── a sleep resets the baseline ──────────────────────────────────────────────

def test_growth_after_a_sleep_fires(env):
    """10 eligible -> a sleep consolidates 8 (rows stay, stamped) -> 3 more.
    The old gate kept 10 as the mark and never fired again; this fires 2->5."""
    data, _ = env
    _add(data, "default", 10)
    assert run_gate(JOB_A) == grew("default: 0->10 (+10)", "default")

    _sleep_consolidates(data, "default", 8)
    assert run_gate(JOB_A) == ""            # a sleep is not growth

    _add(data, "default", 3, prefix="later")
    assert run_gate(JOB_A) == grew("default: 2->5 (+3)", "default")


def test_unchanged_count_is_silent_and_state_holds_the_count(env):
    data, state = env
    _add(data, "default", 7)
    assert run_gate(JOB_A) == grew("default: 0->7 (+7)", "default")
    assert run_gate(JOB_A) == ""
    assert (state / JOB_A / "default.count").read_text() == "7"


def test_a_sleep_rewrites_the_stored_count(env):
    data, state = env
    _add(data, "default", 40)
    run_gate(JOB_A)
    _sleep_consolidates(data, "default", 37)
    run_gate(JOB_A)
    assert (state / JOB_A / "default.count").read_text() == "3"


def test_the_summarizers_own_writes_do_not_refire_the_gate(env):
    data, state = env
    _add(data, "default", 6)
    assert run_gate(JOB_B) == new_rows("default: +6 (rowid 0->6)", "default")
    _add(data, "default", 4, source="session-summary", prefix="sum")
    _add(data, "default", 2, ts=_recent(), source="session-summary", prefix="sumnew")
    assert run_gate(JOB_B) == ""
    assert (state / JOB_B / "default.rowid").read_text() == "12"   # watermark passes them


def test_other_new_rows_do_refire_the_gate(env):
    """Positive twin of the above: the same 4 rows from another source fire."""
    data, _ = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _add(data, "default", 4, source="loci-mcp", prefix="more")
    _add(data, "default", 2, ts=_recent(), source="loci-mcp", prefix="morenew")
    assert run_gate(JOB_B) == new_rows("default: +6 (rowid 6->12)", "default")


# ── one state per job ────────────────────────────────────────────────────────

def test_two_jobs_do_not_share_state(env):
    """Job A consuming growth must not hide it from job B."""
    data, state = env
    _add(data, "default", 12)
    assert run_gate(JOB_A) == grew("default: 0->12 (+12)", "default")
    assert run_gate(JOB_B) == new_rows("default: +12 (rowid 0->12)", "default")
    assert run_gate(JOB_A) == ""
    assert run_gate(JOB_B) == ""
    assert sorted(p.name for p in state.iterdir()) == sorted([JOB_A, JOB_B])


def test_job_is_required():
    with pytest.raises(SystemExit, match="2"):
        with contextlib.redirect_stderr(io.StringIO()):
            gate.main([])


@pytest.mark.parametrize("bad", ["../escape", "a/b", "", "."])
def test_job_name_cannot_leave_the_state_dir(env, bad):
    with pytest.raises(gate.GateError, match="invalid job name"):
        gate.main(["--job", bad])


def test_valid_job_name_is_accepted(env):
    data, state = env
    _add(data, "default", 1)
    run_gate("job_1.x-y")
    assert (state / "job_1.x-y" / "default.count").read_text() == "1"


# ── several banks, probes that cannot run ────────────────────────────────────

def test_growth_in_two_banks_names_both_in_config_order(env):
    data, _ = env
    _add(data, "default", 4)
    _add(data, "deep_think", 9)
    _add(data, "dama-gotchi", 6)
    assert run_gate(JOB_A) == grew(
        "default: 0->4 (+4), dama-gotchi: 0->6 (+6), deep_think: 0->9 (+9)",
        "default, dama-gotchi, deep_think")


def test_missing_default_bank_warns_instead_of_reading_idle(env):
    assert run_gate(JOB_A) == (
        "WARNING: working_memory could not be read for default "
        f"(bank DB not found: {env[0] / 'mnemosyne.db'}). This is NOT idle -- "
        "that bank is unmonitored until the probe is fixed.\n")


def test_optional_bank_never_seen_is_silent(env):
    """dama-gotchi/deep_think are optional (the sleep script skips them when
    absent). Never having existed on this host is not a fault."""
    data, _ = env
    _add(data, "default", 0)
    assert run_gate(JOB_A) == ""


def test_optional_bank_that_disappears_warns(env):
    """Positive twin of the above: once seen, a vanished bank DB means the bank
    moved, not that it is empty."""
    data, _ = env
    _add(data, "default", 0)
    _add(data, "dama-gotchi", 3)
    run_gate(JOB_A)
    (data / "banks" / "dama-gotchi" / "mnemosyne.db").unlink()
    out = run_gate(JOB_A)
    assert out == (
        "WARNING: working_memory could not be read for dama-gotchi "
        f"(bank DB not found: {data / 'banks' / 'dama-gotchi' / 'mnemosyne.db'}). "
        "This is NOT idle -- that bank is unmonitored until the probe is fixed.\n")


def test_dead_probe_does_not_suppress_other_bank_growth(env):
    data, _ = env
    _add(data, "dama-gotchi", 8)
    out = run_gate(JOB_A)
    assert out.splitlines()[0] + "\n" == grew("dama-gotchi: 0->8 (+8)", "dama-gotchi")
    assert out.splitlines()[1].startswith("WARNING: working_memory could not be read for default")


def test_unreadable_db_warns(env):
    data, _ = env
    db = data / "mnemosyne.db"
    db.write_text("not a sqlite database")
    assert run_gate(JOB_A) == (
        f"WARNING: working_memory could not be read for default ({db} query failed: "
        "DatabaseError('file is not a database')). This is NOT idle -- "
        "that bank is unmonitored until the probe is fixed.\n")


def test_old_schema_without_consolidation_columns_warns(env):
    data, _ = env
    conn = sqlite3.connect(data / "mnemosyne.db")
    conn.execute("CREATE TABLE working_memory (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    out = run_gate(JOB_A)
    assert out.startswith("WARNING: working_memory could not be read for default (")
    assert "no such column" in out


# ── the summarizer counts new rows; consolidation re-fires a pending sleep ────

T0 = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)


def test_summarizer_fires_on_rows_younger_than_the_sleep_cutoff(env):
    """3 rows written an hour ago: nothing a sleep would take yet (consolidation
    silent, eligible 0) but 3 new rows for the summarizer -- it used to wait ~84 h."""
    data, state = env
    _add(data, "default", 3, ts=_recent(), prefix="new")
    assert run_gate(JOB_A) == ""
    assert run_gate(JOB_B) == new_rows("default: +3 (rowid 0->3)", "default")
    assert (state / JOB_A / "default.count").read_text() == "0"
    assert (state / JOB_B / "default.rowid").read_text() == "3"


def test_summarizer_count_ignores_a_sleep_and_counts_only_later_rows(env):
    data, state = env
    _add(data, "default", 6)
    assert run_gate(JOB_B) == new_rows("default: +6 (rowid 0->6)", "default")
    _sleep_consolidates(data, "default", 6)
    assert run_gate(JOB_B) == ""
    _add(data, "default", 2, ts=_recent(), prefix="later")
    assert run_gate(JOB_B) == new_rows("default: +2 (rowid 6->8)", "default")
    assert (state / JOB_B / "default.rowid").read_text() == "8"


def test_summarizer_does_not_refire_without_new_rows(env):
    data, _ = env
    _add(data, "default", 6)
    assert gate.check(JOB_B, T0) == new_rows("default: +6 (rowid 0->6)", "default")
    assert gate.check(JOB_B, T0 + timedelta(hours=7)) == ""
    _add(data, "default", 1, prefix="more")
    assert gate.check(JOB_B, T0 + timedelta(hours=8)) == new_rows("default: +1 (rowid 6->7)", "default")


def test_count_flag_overrides_the_jobs_default_counter(env):
    data, _ = env
    _add(data, "default", 2, ts=_recent(), prefix="new")
    assert run_gate_args(["--job", "custom", "--count", "new"]) == new_rows("default: +2 (rowid 0->2)", "default")
    assert run_gate_args(["--job", "custom2", "--count", "eligible"]) == ""


def run_gate_args(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert gate.main(argv) == 0
    return out.getvalue()


def test_unslept_eligible_rows_refire_after_the_cooldown(env):
    """A sleep that was skipped or failed leaves the eligible count where it was.
    The gate used to fire only on a rise, so it never asked again."""
    data, state = env
    _add(data, "default", 10)
    assert gate.check(JOB_A, T0) == grew("default: 0->10 (+10)", "default")
    assert gate.check(JOB_A, T0 + timedelta(minutes=20)) == ""
    assert gate.check(JOB_A, T0 + timedelta(hours=5, minutes=59)) == ""
    assert gate.check(JOB_A, T0 + timedelta(hours=6)) == pending(
        "default: 10 eligible", "2026-12-17 12:00:00", "default")
    # the re-fire restarts the cooldown
    assert gate.check(JOB_A, T0 + timedelta(hours=6, minutes=20)) == ""
    assert gate.check(JOB_A, T0 + timedelta(hours=12)) == pending(
        "default: 10 eligible", "2026-12-17 18:00:00", "default")
    assert (state / JOB_A / "default.fired").read_text() == "2026-12-18 00:00:00"


def test_a_sleep_that_ran_does_not_refire(env):
    """Twin of the above: the sleep consumed every eligible row, nothing to retry."""
    data, _ = env
    _add(data, "default", 10)
    assert gate.check(JOB_A, T0) == grew("default: 0->10 (+10)", "default")
    _sleep_consolidates(data, "default", 10)
    assert gate.check(JOB_A, T0 + timedelta(hours=6)) == ""
    assert gate.check(JOB_A, T0 + timedelta(hours=24)) == ""


def test_refire_threshold_is_inclusive(env, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_MIN", "5")
    data, _ = env
    _add(data, "default", 9)
    assert gate.check(JOB_A, T0) == grew("default: 0->9 (+9)", "default")
    _sleep_consolidates(data, "default", 5)                 # 4 left: below 5
    assert gate.check(JOB_A, T0 + timedelta(hours=7)) == ""
    _add(data, "default", 1, prefix="x")                    # 5: rise, fires as growth
    assert gate.check(JOB_A, T0 + timedelta(hours=7, minutes=20)) == grew(
        "default: 4->5 (+1)", "default")
    assert gate.check(JOB_A, T0 + timedelta(hours=13, minutes=20)) == pending(
        "default: 5 eligible", "2026-12-17 19:20:00", "default")


def test_refire_cooldown_is_configurable(env, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_HOURS", "1")
    data, _ = env
    _add(data, "default", 3)
    assert gate.check(JOB_A, T0) == grew("default: 0->3 (+3)", "default")
    assert gate.check(JOB_A, T0 + timedelta(minutes=59)) == ""
    assert gate.check(JOB_A, T0 + timedelta(hours=1)) == pending(
        "default: 3 eligible", "2026-12-17 12:00:00", "default")


def test_state_without_a_fire_record_refires_once(env):
    """State written before fires were recorded: the count is known, the fire
    time is not -- ask once rather than wait for a rise that may never come."""
    data, state = env
    _add(data, "default", 4)
    (state / JOB_A).mkdir(parents=True)
    (state / JOB_A / "default.count").write_text("4")
    assert gate.check(JOB_A, T0) == pending("default: 4 eligible", "never", "default")
    assert gate.check(JOB_A, T0 + timedelta(minutes=20)) == ""


def test_growth_and_pending_in_different_banks_both_print(env):
    data, _ = env
    _add(data, "default", 4)
    assert gate.check(JOB_A, T0) == grew("default: 0->4 (+4)", "default")
    _add(data, "deep_think", 2)
    assert gate.check(JOB_A, T0 + timedelta(hours=6)) == (
        grew("deep_think: 0->2 (+2)", "deep_think")
        + pending("default: 4 eligible", "2026-12-17 12:00:00", "default"))


# ── review fixes 2: state writes, env fallbacks, rowid watermark ─────────────

def _replace_onto_dir_error(tmp_path) -> str:
    """The OSError class this platform raises for os.replace(file, directory)."""
    d = tmp_path / "probe-dir"
    d.mkdir()
    f = tmp_path / "probe-file"
    f.write_text("x")
    try:
        os.replace(f, d)
    except OSError as exc:
        return type(exc).__name__
    raise AssertionError("os.replace onto a directory succeeded")


def _write_onto_dir_error(tmp_path) -> str:
    """The OSError class this platform raises for writing a file onto a directory."""
    d = tmp_path / "probe-dir2"
    d.mkdir()
    try:
        d.write_text("x")
    except OSError as exc:
        return type(exc).__name__
    raise AssertionError("writing onto a directory succeeded")


def unwritable(detail: str) -> str:
    """The gate's line for state it could not write: its own line, not a read failure."""
    return (f"WARNING: gate state could not be written for {detail}. Its growth is "
            "reported again once the state is writable.\n")


def _tmp_files(state):
    return sorted(p.name for p in state.rglob("*.tmp"))


def test_an_unwritable_state_file_blinds_only_that_bank(env, tmp_path):
    """default.fired cannot be written: default is reported blind, dama-gotchi
    still fires, no .tmp is left, and default's growth is not consumed."""
    data, state = env
    exc_name = _replace_onto_dir_error(tmp_path)
    _add(data, "default", 5)
    _add(data, "dama-gotchi", 3)
    fired = state / JOB_A / "default.fired"
    fired.mkdir(parents=True)
    assert run_gate(JOB_A) == (
        grew("dama-gotchi: 0->3 (+3)", "dama-gotchi")
        + unwritable(f"default ({fired} ({exc_name}))"))
    assert _tmp_files(state) == []
    assert not (state / JOB_A / "default.count").exists()
    fired.rmdir()
    assert run_gate(JOB_A) == grew("default: 0->5 (+5)", "default")


def test_writable_state_reports_both_banks(env):
    """Twin: the same fixture with writable state."""
    data, state = env
    _add(data, "default", 5)
    _add(data, "dama-gotchi", 3)
    assert run_gate(JOB_A) == grew("default: 0->5 (+5), dama-gotchi: 0->3 (+3)",
                                   "default, dama-gotchi")
    assert _tmp_files(state) == []


def test_an_unwritable_watermark_blinds_the_summarizer_bank(env, tmp_path):
    data, state = env
    exc_name = _replace_onto_dir_error(tmp_path)
    _add(data, "default", 4)
    mark = state / JOB_B / "default.rowid"
    mark.mkdir(parents=True)
    assert run_gate(JOB_B) == unwritable(f"default ({mark} ({exc_name}))")
    mark.rmdir()
    assert run_gate(JOB_B) == new_rows("default: +4 (rowid 0->4)", "default")


@pytest.mark.parametrize("raw_min,raw_hours,notes", [
    ("0", "0", ["note: MNEMOSYNE_GATE_REFIRE_MIN='0' is not an integer >= 1; using 1",
                "note: MNEMOSYNE_GATE_REFIRE_HOURS='0' is not a number > 0; using 6"]),
    ("many", "-2", ["note: MNEMOSYNE_GATE_REFIRE_MIN='many' is not an integer >= 1; using 1",
                    "note: MNEMOSYNE_GATE_REFIRE_HOURS='-2' is not a number > 0; using 6"]),
    ("1.5", "nan", ["note: MNEMOSYNE_GATE_REFIRE_MIN='1.5' is not an integer >= 1; using 1",
                    "note: MNEMOSYNE_GATE_REFIRE_HOURS='nan' is not a number > 0; using 6"]),
    ("-1", "inf", ["note: MNEMOSYNE_GATE_REFIRE_MIN='-1' is not an integer >= 1; using 1",
                   "note: MNEMOSYNE_GATE_REFIRE_HOURS='inf' is not a number > 0; using 6"]),
])
def test_bad_refire_settings_fall_back_to_the_defaults_with_a_note(env, monkeypatch,
                                                                    raw_min, raw_hours, notes):
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_MIN", raw_min)
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_HOURS", raw_hours)
    data, _ = env
    _add(data, "default", 3)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert gate.check(JOB_A, T0) == grew("default: 0->3 (+3)", "default")
        assert gate.check(JOB_A, T0 + timedelta(hours=5, minutes=59)) == ""
        assert gate.check(JOB_A, T0 + timedelta(hours=6)) == pending(
            "default: 3 eligible", "2026-12-17 12:00:00", "default")
    assert err.getvalue().splitlines() == notes * 3


def test_good_refire_settings_are_used_without_a_note(env, monkeypatch):
    """Twin: valid values apply (1 h cooldown) and print nothing to stderr."""
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_MIN", "1")
    monkeypatch.setenv("MNEMOSYNE_GATE_REFIRE_HOURS", "0.5")
    data, _ = env
    _add(data, "default", 3)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert gate.check(JOB_A, T0) == grew("default: 0->3 (+3)", "default")
        assert gate.check(JOB_A, T0 + timedelta(minutes=30)) == pending(
            "default: 3 eligible", "2026-12-17 12:00:00", "default")
    assert err.getvalue() == ""


def _sql(data, bank, stmt, args=()):
    conn = sqlite3.connect(_db(data, bank))
    conn.execute(stmt, args)
    conn.commit()
    conn.close()


def test_new_rows_are_seen_when_a_trim_deletes_older_rows(env):
    """6 rows, then 3 old rows trimmed and 2 written: COUNT(*) went 6 -> 5 and
    masked the 2 new rows; the watermark sees them."""
    data, _ = env
    _add(data, "default", 6)
    assert run_gate(JOB_B) == new_rows("default: +6 (rowid 0->6)", "default")
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid <= 3")
    _add(data, "default", 2, ts=_recent(), prefix="new")
    assert run_gate(JOB_B) == new_rows("default: +2 (rowid 6->8)", "default")


def test_new_rows_are_seen_when_a_dedup_rewrites_a_source(env):
    data, _ = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _sql(data, "default", "UPDATE working_memory SET source = 'session-summary' WHERE rowid = 2")
    _add(data, "default", 1, ts=_recent(), prefix="new")
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 6->7)", "default")


def test_a_trim_alone_does_not_fire(env):
    """Twin of the two above: deletions and rewrites without new rows are silent."""
    data, state = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid <= 3")
    _sql(data, "default", "UPDATE working_memory SET source = 'session-summary' WHERE rowid = 4")
    assert run_gate(JOB_B) == ""
    assert (state / JOB_B / "default.rowid").read_text() == "6"


def test_rows_deleted_at_the_top_reset_the_watermark_without_firing(env):
    data, state = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid >= 5")
    assert run_gate(JOB_B) == ""
    assert (state / JOB_B / "default.rowid").read_text() == "4"
    _add(data, "default", 1, prefix="new")
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 4->5)", "default")


def test_upgrade_from_the_count_state_does_not_fire_one_big_jump(env):
    """The count-based gate left default.count; the first watermark run starts
    at the current maximum silently, later rows fire normally."""
    data, state = env
    _add(data, "default", 8)
    (state / JOB_B).mkdir(parents=True)
    (state / JOB_B / "default.count").write_text("6")
    assert run_gate(JOB_B) == ""
    assert (state / JOB_B / "default.rowid").read_text() == "8"
    _add(data, "default", 1, prefix="new")
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 8->9)", "default")


def test_a_fresh_install_fires_on_every_existing_row(env):
    """Twin: no state at all (not an upgrade) reports the rows already there."""
    data, state = env
    _add(data, "default", 8)
    assert run_gate(JOB_B) == new_rows("default: +8 (rowid 0->8)", "default")


# ── review fixes 3: reused rowid, refire write order, legacy + missing bank ───

def _rowid_of(data, bank, row_id) -> int:
    conn = sqlite3.connect(_db(data, bank))
    try:
        return conn.execute("SELECT rowid FROM working_memory WHERE id = ?", (row_id,)).fetchone()[0]
    finally:
        conn.close()


@pytest.mark.parametrize("inserted,expected", [
    (1, new_rows("default: +1 (rowid 6->6)", "default")),
    (2, new_rows("default: +2 (rowid 6->7)", "default")),
])
def test_new_rows_on_a_reused_top_rowid_are_reported(env, inserted, expected):
    """Watermark 6, the row at rowid 6 is deleted and new rows are written:
    SQLite hands rowid 6 out again, so rowid > 6 missed the first new row."""
    data, state = env
    _add(data, "default", 6)
    assert run_gate(JOB_B) == new_rows("default: +6 (rowid 0->6)", "default")
    assert (state / JOB_B / "default.topid").read_text() == "r5"
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid = 6")
    _add(data, "default", inserted, prefix="new")
    assert _rowid_of(data, "default", "new5") == 6           # the premise: rowid reused
    assert run_gate(JOB_B) == expected
    assert (state / JOB_B / "default.topid").read_text() == f"new{4 + inserted}"


def test_an_unchanged_top_row_is_silent(env):
    """Twin: same fixture, the row at the watermark is untouched (an update to it
    keeps its id) and nothing is written: silent, watermark and id unchanged."""
    data, state = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _sql(data, "default", "UPDATE working_memory SET content = 'edited' WHERE rowid = 6")
    assert run_gate(JOB_B) == ""
    assert (state / JOB_B / "default.rowid").read_text() == "6"
    assert (state / JOB_B / "default.topid").read_text() == "r5"


def test_a_torn_watermark_write_does_not_double_count(env, tmp_path):
    """.topid is written, .rowid is not: the stored id (r7, the new top) still
    exists, so the row at the old watermark is not taken for a reused rowid and
    the retry reports the same 2 rows, not 3."""
    data, state = env
    exc_name = _write_onto_dir_error(tmp_path)
    _add(data, "default", 6)
    run_gate(JOB_B)
    _add(data, "default", 2, prefix="r")
    blocker = state / JOB_B / "default.rowid.tmp"
    blocker.mkdir()
    assert run_gate(JOB_B) == unwritable(f"default ({state / JOB_B / 'default.rowid'} ({exc_name}))")
    assert (state / JOB_B / "default.topid").read_text() == "r7"
    assert (state / JOB_B / "default.rowid").read_text() == "6"
    blocker.rmdir()
    assert run_gate(JOB_B) == new_rows("default: +2 (rowid 6->8)", "default")


def _null_id_bank(data, ids):
    """A working_memory whose id is a plain nullable TEXT column, not a key."""
    db = _db(data, "default")
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS working_memory (id TEXT, content TEXT, source TEXT, "
                 "timestamp TEXT, consolidated_at TEXT, pinned INTEGER, superseded_by TEXT)")
    conn.executemany("INSERT INTO working_memory (id, content, source, timestamp) VALUES (?,?,?,?)",
                     [(i, "c", "loci-mcp", OLD) for i in ids])
    conn.commit()
    conn.close()


@pytest.mark.parametrize("top_id", [None, ""])
def test_a_top_row_without_an_id_is_not_re_reported(env, top_id):
    """The top row's id is NULL or "": there is nothing to recognise it by, so no
    .topid is kept and later runs are silent (they used to report it every run)."""
    data, state = env
    _null_id_bank(data, [top_id])
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 0->1)", "default")
    assert run_gate(JOB_B) == ""
    assert run_gate(JOB_B) == ""
    assert not (state / JOB_B / "default.topid").exists()


@pytest.mark.parametrize("top_id", [None, ""])
def test_a_new_row_above_an_id_less_top_row_still_fires(env, top_id):
    """Twin: same schema, one more row written above it: reported once."""
    data, state = env
    _null_id_bank(data, [top_id])
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 0->1)", "default")
    _null_id_bank(data, ["b1"])
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 1->2)", "default")
    assert (state / JOB_B / "default.topid").read_text() == "b1"
    assert run_gate(JOB_B) == ""


def test_a_stored_empty_topid_is_ignored(env):
    """A .topid of "" (written by the first version of this check) means no id:
    no reuse check, so the row at the watermark is not reported again."""
    data, state = env
    _null_id_bank(data, [None])
    (state / JOB_B).mkdir(parents=True)
    (state / JOB_B / "default.rowid").write_text("1")
    (state / JOB_B / "default.topid").write_text("")
    assert run_gate(JOB_B) == ""
    assert not (state / JOB_B / "default.topid").exists()


def test_a_stored_topid_still_detects_reuse(env):
    """Twin: same state with a real stored id whose row was replaced at that rowid."""
    data, state = env
    _null_id_bank(data, ["a0"])
    run_gate(JOB_B)
    _sql(data, "default", "DELETE FROM working_memory WHERE id = 'a0'")
    _null_id_bank(data, [None])
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 1->1)", "default")


def test_an_id_less_top_row_drops_a_stale_topid(env):
    """The stored id belongs to a row that is no longer the top; the new top
    has no id. The stale .topid is removed, so deleting its row later is not
    taken for a reused rowid."""
    data, state = env
    _null_id_bank(data, ["a0"])
    run_gate(JOB_B)
    assert (state / JOB_B / "default.topid").read_text() == "a0"
    _null_id_bank(data, [None])
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 1->2)", "default")
    assert not (state / JOB_B / "default.topid").exists()
    _sql(data, "default", "DELETE FROM working_memory WHERE id = 'a0'")
    assert run_gate(JOB_B) == ""


def test_upgrade_from_a_watermark_without_topid_starts_tracking_the_id(env):
    """State from before .topid (a .rowid only): the first run counts strictly
    above the watermark and stores the top id, so a later reused rowid is seen."""
    data, state = env
    _add(data, "default", 6)
    (state / JOB_B).mkdir(parents=True)
    (state / JOB_B / "default.rowid").write_text("6")
    assert run_gate(JOB_B) == ""
    _add(data, "default", 1, prefix="new")
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 6->7)", "default")
    assert (state / JOB_B / "default.topid").read_text() == "new6"
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid = 7")
    _add(data, "default", 1, prefix="again")
    assert run_gate(JOB_B) == new_rows("default: +1 (rowid 7->7)", "default")


@pytest.mark.xfail(strict=True, reason="only a single reused top rowid is detected: when "
                   "several top rows are deleted and rewritten, rows below the watermark "
                   "are missed (#575 review; would need MAX(created_at) or similar)")
@pytest.mark.parametrize("inserted,expected", [
    (3, new_rows("default: +3 (rowid 6->7)", "default")),
    (1, new_rows("default: +1 (rowid 6->5)", "default")),
])
def test_several_rewritten_top_rows_are_all_counted(env, inserted, expected):
    """Watermark 6, rows 5 and 6 deleted, then rows written: every one is new.
    Today 3 inserts report +2 (row 5 is below the watermark) and 1 insert,
    fewer than were deleted, is silent (the maximum fell below the watermark)."""
    data, _ = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _sql(data, "default", "DELETE FROM working_memory WHERE rowid >= 5")
    _add(data, "default", inserted, prefix="new")
    assert run_gate(JOB_B) == expected


def test_an_unwritable_count_on_a_refire_keeps_the_fire_time(env, tmp_path):
    """Pending re-fire with default.count unwritable: blind, .fired unchanged, so
    the next run asks again instead of waiting out a cooldown it never used."""
    data, state = env
    exc_name = _write_onto_dir_error(tmp_path)
    _add(data, "default", 4)
    assert gate.check(JOB_A, T0) == grew("default: 0->4 (+4)", "default")
    blocker = state / JOB_A / "default.count.tmp"
    blocker.mkdir()
    assert gate.check(JOB_A, T0 + timedelta(hours=6)) == unwritable(
        f"default ({state / JOB_A / 'default.count'} ({exc_name}))")
    assert (state / JOB_A / "default.fired").read_text() == "2026-12-17 12:00:00"
    blocker.rmdir()
    assert gate.check(JOB_A, T0 + timedelta(hours=6, minutes=20)) == pending(
        "default: 4 eligible", "2026-12-17 12:00:00", "default")


def test_a_writable_refire_restarts_the_cooldown(env):
    """Twin: same fixture, writable state: the re-fire records its time."""
    data, state = env
    _add(data, "default", 4)
    assert gate.check(JOB_A, T0) == grew("default: 0->4 (+4)", "default")
    assert gate.check(JOB_A, T0 + timedelta(hours=6)) == pending(
        "default: 4 eligible", "2026-12-17 12:00:00", "default")
    assert (state / JOB_A / "default.fired").read_text() == "2026-12-17 18:00:00"
    assert gate.check(JOB_A, T0 + timedelta(hours=6, minutes=20)) == ""


def test_legacy_count_for_a_missing_optional_bank_warns(env):
    """The count-based gate saw dama-gotchi (a .count, no .rowid); its DB is gone
    now: the bank moved, it is not empty."""
    data, state = env
    _add(data, "default", 0)
    (state / JOB_B).mkdir(parents=True)
    (state / JOB_B / "dama-gotchi.count").write_text("3")
    assert run_gate(JOB_B) == (
        "WARNING: working_memory could not be read for dama-gotchi "
        f"(bank DB not found: {data / 'banks' / 'dama-gotchi' / 'mnemosyne.db'}). "
        "This is NOT idle -- that bank is unmonitored until the probe is fixed.\n")


def test_missing_optional_bank_without_legacy_state_is_silent(env):
    """Twin: same fixture without the legacy .count: never seen, silent."""
    data, state = env
    _add(data, "default", 0)
    assert run_gate(JOB_B) == ""


# ── wrappers and the jobs file ───────────────────────────────────────────────

@pytest.mark.parametrize("wrapper,job,expected", [
    ("mnemosyne_gate_consolidation.py", JOB_A, grew("default: 0->5 (+5)", "default")),
    ("mnemosyne_gate_session_summarizer.py", JOB_B,
     new_rows("default: +8 (rowid 0->8)", "default")),
])
def test_wrapper_uses_its_own_job_state(env, wrapper, job, expected):
    """5 old rows + 3 written in the last hour: consolidation counts the 5 a sleep
    would take, the summarizer the 8 new rows."""
    data, state = env
    _add(data, "default", 5)
    _add(data, "default", 3, ts=_recent(), prefix="new")
    proc = subprocess.run([sys.executable, str(SCRIPTS / wrapper)],
                          capture_output=True, text=True, timeout=60,
                          env=dict(os.environ))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == expected
    assert [p.name for p in state.iterdir()] == [job]


def _jobs() -> dict:
    payload = json.loads((REPO / "cron" / "jobs.json").read_text(encoding="utf-8"))
    return {j["name"]: j for j in payload["jobs"]}


def test_jobs_file_has_no_placeholder_bank():
    text = (REPO / "cron" / "jobs.json").read_text(encoding="utf-8")
    assert "my-project" not in text


def test_memory_jobs_name_only_configured_banks_and_one_the_sleep_script_uses():
    jobs = _jobs()
    configured = [name for name, _ in banks.BANKS]
    for name in (JOB_A, JOB_B):
        named = set(re.findall(r'bank="([^"]+)"', jobs[name]["prompt"]))
        assert named == {"default"}, (name, named)
        assert named <= set(configured)


def test_memory_job_prompts_quote_the_line_the_gate_prints(env):
    """The prompts sleep the banks listed after the phrase the gate prints; the
    phrase in each prompt must be the one the gate emits for that job."""
    data, _ = env
    _add(data, "default", 1)
    jobs = _jobs()
    for job in (JOB_A, JOB_B):
        out = run_gate(job)
        assert out.endswith(" Run mnemosyne_sleep now for bank(s): default.\n"), (job, out)
        assert "Run mnemosyne_sleep now for bank(s): <names>." in jobs[job]["prompt"], job
        trigger = out.split(":", 1)[0]
        assert f'"{trigger}' in jobs[job]["prompt"], (job, trigger)


def test_memory_jobs_use_separate_gate_scripts():
    jobs = _jobs()
    assert jobs[JOB_A]["script"] == "mnemosyne_gate_consolidation.py"
    assert jobs[JOB_B]["script"] == "mnemosyne_gate_session_summarizer.py"


# ── the sleep script reads the same bank list ────────────────────────────────

BASH = shutil.which("bash")


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_sleep_script_sleeps_exactly_the_configured_banks_that_exist(tmp_path):
    home = tmp_path / "home"
    data = home / ".hermes/mnemosyne/data"
    log = tmp_path / "calls.log"
    cli = home / ".hermes/hermes-agent/venv/bin/mnemosyne"
    cli.parent.mkdir(parents=True)
    cli.write_text(f'#!/bin/sh\necho "$MNEMOSYNE_DATA_DIR $1" >> "{log.as_posix()}"\n')
    cli.chmod(0o755)
    for rel in (".", "banks/deep_think"):           # dama-gotchi absent
        d = data / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "mnemosyne.db").write_bytes(b"")
    env = dict(os.environ, HOME=home.as_posix(), LOCI_PY=pathlib.Path(sys.executable).as_posix())
    env.pop("MNEMOSYNE_DATA_ROOT", None)
    proc = subprocess.run([BASH, (SCRIPTS / "mnemosyne_sleep_all.sh").as_posix()],
                          capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    lines = log.read_text().splitlines()
    assert [ln.rsplit(" ", 1)[1] for ln in lines] == ["sleep", "sleep"]
    got = [pathlib.Path(ln.rsplit(" ", 1)[0]).as_posix().rstrip("/") for ln in lines]
    assert [g.split("/.hermes/mnemosyne/data", 1)[1] for g in got] == ["", "/banks/deep_think"]


def test_bank_paths_cli_lists_every_bank_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_ROOT", str(tmp_path))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        banks.main(["--paths"])
    assert out.getvalue().splitlines() == [
        f"default\t{tmp_path}",
        f"dama-gotchi\t{tmp_path / 'banks' / 'dama-gotchi'}",
        f"deep_think\t{tmp_path / 'banks' / 'deep_think'}",
    ]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_sleep_script_fails_loudly_when_the_cli_is_missing(tmp_path):
    home = tmp_path / "home"
    d = home / ".hermes/mnemosyne/data"
    d.mkdir(parents=True)
    (d / "mnemosyne.db").write_bytes(b"")
    env = dict(os.environ, HOME=home.as_posix(), LOCI_PY=pathlib.Path(sys.executable).as_posix())
    env.pop("MNEMOSYNE_DATA_ROOT", None)
    env.pop("MNEMOSYNE_CLI", None)
    proc = subprocess.run([BASH, (SCRIPTS / "mnemosyne_sleep_all.sh").as_posix()],
                          capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr.startswith("mnemosyne_sleep_all: mnemosyne CLI not found or not executable: ")


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_sleep_script_uses_the_cli_named_by_env(tmp_path):
    home = tmp_path / "home"
    d = home / ".hermes/mnemosyne/data"
    d.mkdir(parents=True)
    (d / "mnemosyne.db").write_bytes(b"")
    log = tmp_path / "calls.log"
    cli = tmp_path / "bin" / "mnem"
    cli.parent.mkdir()
    cli.write_text(f'#!/bin/sh\necho "$1" >> "{log.as_posix()}"\n')
    cli.chmod(0o755)
    env = dict(os.environ, HOME=home.as_posix(), LOCI_PY=pathlib.Path(sys.executable).as_posix(),
               MNEMOSYNE_CLI=cli.as_posix())
    env.pop("MNEMOSYNE_DATA_ROOT", None)
    proc = subprocess.run([BASH, (SCRIPTS / "mnemosyne_sleep_all.sh").as_posix()],
                          capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    assert log.read_text().splitlines() == ["sleep"]
