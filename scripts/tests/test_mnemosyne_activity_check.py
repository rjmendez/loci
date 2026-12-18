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
    assert gate.eligible_count("default") == (18, None)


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
    data, _ = env
    _add(data, "default", 6)
    assert run_gate(JOB_B) == grew("default: 0->6 (+6)", "default")
    _add(data, "default", 4, source="session-summary", prefix="sum")
    assert run_gate(JOB_B) == ""


def test_other_new_rows_do_refire_the_gate(env):
    """Positive twin of the above: the same 4 rows from another source fire."""
    data, _ = env
    _add(data, "default", 6)
    run_gate(JOB_B)
    _add(data, "default", 4, source="loci-mcp", prefix="more")
    assert run_gate(JOB_B) == grew("default: 6->10 (+4)", "default")


# ── one state per job ────────────────────────────────────────────────────────

def test_two_jobs_do_not_share_state(env):
    """Job A consuming growth must not hide it from job B."""
    data, state = env
    _add(data, "default", 12)
    expected = grew("default: 0->12 (+12)", "default")
    assert run_gate(JOB_A) == expected
    assert run_gate(JOB_B) == expected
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
    out = run_gate(JOB_A)
    assert out.startswith("WARNING: working_memory could not be read for default (")
    assert "query failed" in out


def test_old_schema_without_consolidation_columns_warns(env):
    data, _ = env
    conn = sqlite3.connect(data / "mnemosyne.db")
    conn.execute("CREATE TABLE working_memory (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    out = run_gate(JOB_A)
    assert out.startswith("WARNING: working_memory could not be read for default (")
    assert "no such column" in out


# ── wrappers and the jobs file ───────────────────────────────────────────────

@pytest.mark.parametrize("wrapper,job", [
    ("mnemosyne_gate_consolidation.py", JOB_A),
    ("mnemosyne_gate_session_summarizer.py", JOB_B),
])
def test_wrapper_uses_its_own_job_state(env, wrapper, job):
    data, state = env
    _add(data, "default", 5)
    proc = subprocess.run([sys.executable, str(SCRIPTS / wrapper)],
                          capture_output=True, text=True, timeout=60,
                          env=dict(os.environ))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == grew("default: 0->5 (+5)", "default")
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
    # the sleep script iterates exactly the configured banks (see the sleep test)
    assert "default" in configured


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
