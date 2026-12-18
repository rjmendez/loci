"""memory_consolidate applies LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY (finding 09edf83a).

The Mnemosyne class and its beam module are dependencies and are faked; the
ordering query runs against a real SQLite working_memory table.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import server  # noqa: E402

N = 871


class FakeBeamModule:
    SLEEP_BATCH_SIZE = 5000
    _SQL_CHRONO_TS = "datetime(timestamp)"


def _fake_class(beam_module, written):
    class FakeMnemosyne:
        def __init__(self):
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.execute("CREATE TABLE working_memory (id TEXT, source TEXT, timestamp TEXT, "
                         "session_id TEXT, done INTEGER DEFAULT 0)")
            conn.execute("CREATE TABLE episodic_memory (id TEXT, content TEXT, source TEXT, "
                         "session_id TEXT, summary_of TEXT)")
            # inserted newest-first so the chronological ordering is exercised
            conn.executemany(
                "INSERT INTO working_memory (id, source, timestamp, session_id) VALUES (?,?,?,?)",
                [(f"wm-{i:04d}", "loci-mcp",
                  f"2026-12-{11 + i // 288:02d}T{(i % 288) // 12:02d}:{(i % 12) * 5:02d}:00",
                  "default") for i in reversed(range(N))])
            conn.commit()
            self.beam = type("Beam", (), {"conn": conn, "db_path": "/fake/mnemosyne.db"})()

        def sleep_all_sessions(self, dry_run=False):
            conn = self.beam.conn
            batch = beam_module.SLEEP_BATCH_SIZE
            eligible = conn.execute("SELECT COUNT(*) FROM working_memory WHERE done = 0").fetchone()[0]
            ids = [r[0] for r in conn.execute(
                "SELECT id FROM working_memory WHERE done = 0 ORDER BY datetime(timestamp) LIMIT ?",
                (batch,))]
            if not dry_run and ids:
                written.append(ids)
                conn.executemany("UPDATE working_memory SET done = 1 WHERE id = ?", [(i,) for i in ids])
                conn.commit()
            return {
                "status": "dry_run" if dry_run else ("consolidated" if ids else "no_op"),
                "sessions_scanned": 1, "items_consolidated": len(ids),
                "summaries_created": 1 if ids else 0, "llm_used": 0, "errors": 0,
                "conflicts_resolved": 0, "conflicts_detected_only": 0,
                "session_results": [{"session_id": "default", "status": "dry_run" if dry_run else "consolidated",
                                     "eligible": eligible, "items_consolidated": len(ids),
                                     "summaries_created": 1 if ids else 0, "consolidated_ids": ids}],
            }

    return FakeMnemosyne


@pytest.fixture
def wired(monkeypatch):
    beam = FakeBeamModule()
    written: list[list[str]] = []
    monkeypatch.setattr(server, "_load_mnemosyne_class", lambda: _fake_class(beam, written))
    monkeypatch.setattr(server, "_load_mnemosyne_beam_module", lambda: beam)
    monkeypatch.setattr(server, "_find_most_recent_investigation", lambda: (None, []))
    monkeypatch.setattr(server, "_run_consolidation_quality_audit", lambda *a, **k: None)
    monkeypatch.setenv("LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY", "100")
    return beam, written


def test_dry_run_reports_the_capped_plan_and_writes_nothing(wired):
    beam, written = wired
    out = json.loads(server.memory_consolidate(dry_run=True))
    assert out["status"] == "ok"
    res = out["result"]
    assert written == []
    assert res["summaries_created"] == 9
    assert res["uncapped_summaries_created"] == 1
    assert res["summary_cap"] == {"max_items_per_summary": 100, "applied": True,
                                  "mode": "dry_run_projection", "max_passes": 50,
                                  "projected_backlog_remaining": 0, "preview_truncated": False}
    plan = res["session_results"][0]["planned_summaries"]
    assert [p["item_count"] for p in plan] == [100] * 8 + [71]
    assert [i for p in plan for i in p["ids"]] == [f"wm-{i:04d}" for i in range(N)]
    assert out["bank_db"] == "/fake/mnemosyne.db"


def test_real_run_writes_capped_summaries(wired):
    beam, written = wired
    out = json.loads(server.memory_consolidate(dry_run=False))
    assert out["status"] == "ok"
    assert [len(ids) for ids in written] == [100] * 8 + [71]
    assert [i for ids in written for i in ids] == [f"wm-{i:04d}" for i in range(N)]
    assert out["result"]["summaries_created"] == 9
    assert out["result"]["summary_cap"]["passes"] == 9
    assert beam.SLEEP_BATCH_SIZE == 5000


def test_bad_cap_is_reported_not_silently_uncapped(wired, monkeypatch):
    beam, written = wired
    monkeypatch.setenv("LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY", "zero")
    out = json.loads(server.memory_consolidate(dry_run=True))
    assert out["status"] == "error"
    assert out["type"] == "CapConfigError"
    assert written == []


def test_real_library_later_passes_use_the_per_session_sleep(tmp_path, monkeypatch):
    """Installed mnemosyne: pass 1 is sleep_all_sessions, passes 2..N the
    per-session sleep; every summary still holds at most the cap."""
    beam_mod = pytest.importorskip("mnemosyne.core.beam")
    local_llm = pytest.importorskip("mnemosyne.core.local_llm")
    if not hasattr(beam_mod, "SLEEP_BATCH_SIZE"):
        pytest.skip("installed mnemosyne has no SLEEP_BATCH_SIZE")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("MNEMOSYNE_FLEET_ROOT", str(tmp_path / "hermes"))
    monkeypatch.setattr(local_llm, "llm_available", lambda: False)
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")   # no model download in tests
    monkeypatch.setenv("LOCI_CONSOLIDATE_MAX_ITEMS_PER_SUMMARY", "10")
    bm = beam_mod.BeamMemory(session_id="default", db_path=str(tmp_path / "m.db"))
    bm.conn.executemany(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, importance) "
        "VALUES (?,?,?,?,?,?)",
        [(f"wm-{i:03d}", f"fact {i} about topic {i * 7}", "loci-mcp",
          f"2026-11-01T00:{i:02d}:00", "default", 0.5) for i in range(25)])
    bm.conn.commit()

    class M:
        beam = bm
        full = 0

        def sleep_all_sessions(self, dry_run=False):
            M.full += 1
            return bm.sleep_all_sessions(dry_run=dry_run)

    out = server._capped_sleep_all_sessions(M(), False)
    summary_of = [len(r[0].split(",")) for r in bm.conn.execute(
        "SELECT summary_of FROM episodic_memory WHERE source = 'sleep_consolidation' ORDER BY rowid")]
    assert summary_of == [10, 10, 5]
    assert M.full == 1
    assert out["summary_cap"]["passes"] == 3
    assert out["summary_cap"]["stopped"] == "drained"
    assert out["items_consolidated"] == 25


class FakeDetector:
    """Dependency fake with the attributes conflict_llm configures."""
    LLM_CONFLICT_DETECTION_ENABLED = False
    CONFLICT_LLM_BASE_URL = ""
    CONFLICT_LLM_API_KEY = ""
    CONFLICT_LLM_MODEL = "google/gemini-flash-1.5"

    def __init__(self):
        self.seen: list[tuple] = []

        def safe():
            return False

        def call(prompt, **k):
            return None

        def validate(older, newer, session_id, **k):
            self.seen.append((self.LLM_CONFLICT_DETECTION_ENABLED, self.CONFLICT_LLM_MODEL,
                              self.CONFLICT_LLM_BASE_URL))
            return True, 0.9, "x"

        self.conflict_endpoint_is_safe = safe
        self._call_conflict_llm_with_retry = call
        self.validate_conflict_pair = validate


def test_memory_consolidate_configures_conflict_validation_from_env(wired, monkeypatch):
    beam, written = wired
    det = FakeDetector()
    monkeypatch.setattr(server, "_load_mnemosyne_conflict_detector", lambda: det)
    monkeypatch.setenv("LOCI_CONFLICT_LLM", "1")
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", "http://127.0.0.1:4000")
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "sk-test")
    monkeypatch.setenv("LOCI_CONFLICT_LLM_MAX_PER_RUN", "5")

    seen_inside = []
    real_capped = server._capped_run

    def spy(*a, **k):
        seen_inside.append((det.LLM_CONFLICT_DETECTION_ENABLED, det.CONFLICT_LLM_BASE_URL,
                            det.CONFLICT_LLM_MODEL, det.CONFLICT_LLM_API_KEY))
        return real_capped(*a, **k)

    monkeypatch.setattr(server, "_capped_run", spy)
    out = json.loads(server.memory_consolidate(dry_run=True))
    assert out["status"] == "ok"
    assert seen_inside == [(True, "http://127.0.0.1:4000", "simple-tier", "sk-test")]
    assert out["result"]["conflict_llm"] == {
        "enabled": True, "model": "simple-tier", "max_calls": 5, "calls": 0, "validated": 0,
        "failed": 0, "transport_errors": 0, "parse_errors": 0, "validate_errors": 0,
        "confirmed": 0, "skipped_cap": 0}
    assert det.LLM_CONFLICT_DETECTION_ENABLED is False          # restored
    assert "sk-test" not in json.dumps(out)


def test_memory_consolidate_leaves_conflict_validation_off_by_default(wired, monkeypatch):
    det = FakeDetector()
    monkeypatch.setattr(server, "_load_mnemosyne_conflict_detector", lambda: det)
    monkeypatch.delenv("LOCI_CONFLICT_LLM", raising=False)
    out = json.loads(server.memory_consolidate(dry_run=True))
    assert out["result"]["conflict_llm"]["enabled"] is False
    assert det.LLM_CONFLICT_DETECTION_ENABLED is False


def _hold_run_lock():
    """A thread holding the consolidation run lock until released."""
    import threading
    import consolidation_cap as cc
    held, release = threading.Event(), threading.Event()

    def hold():
        with cc.run_lock():
            held.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    assert held.wait(10)
    return t, release


def test_memory_consolidate_reports_busy_instead_of_waiting(wired, monkeypatch):
    beam, written = wired
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "0.05")
    t, release = _hold_run_lock()
    try:
        out = json.loads(server.memory_consolidate(dry_run=False))
    finally:
        release.set()
        t.join(10)
    assert out == {"status": "busy",
                   "error": "another consolidation run holds the lock (waited 0.05 s)",
                   "dry_run": False, "causal_edges_inferred": 0}
    assert written == []


def test_memory_consolidate_runs_once_the_lock_is_free(wired, monkeypatch):
    """Twin: same settings, the holder has released."""
    beam, written = wired
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "0.05")
    t, release = _hold_run_lock()
    release.set()
    t.join(10)
    out = json.loads(server.memory_consolidate(dry_run=False))
    assert out["status"] == "ok"
    assert [len(w) for w in written] == [100] * 8 + [71]


def test_bad_lock_timeout_env_fails_before_anything_runs(wired, monkeypatch):
    beam, written = wired
    loads = []
    real_load = server._load_mnemosyne_class
    monkeypatch.setattr(server, "_load_mnemosyne_class",
                        lambda: loads.append(1) or real_load())
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "-1")
    out = json.loads(server.memory_consolidate(dry_run=False))
    assert (out["status"], out["type"]) == ("error", "CapConfigError")
    assert written == []
    assert loads == []                 # rejected before Mnemosyne was even loaded


def test_good_lock_timeout_env_loads_and_runs(wired, monkeypatch):
    """Twin: a valid timeout reaches the library."""
    beam, written = wired
    loads = []
    real_load = server._load_mnemosyne_class
    monkeypatch.setattr(server, "_load_mnemosyne_class",
                        lambda: loads.append(1) or real_load())
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "3")
    out = json.loads(server.memory_consolidate(dry_run=False))
    assert out["status"] == "ok"
    assert loads == [1]


def test_memory_consolidate_reports_a_failed_cap_import_as_an_error(wired, monkeypatch):
    """consolidation_cap failing to import is a status:error payload, not an
    exception out of the tool, and nothing is loaded or written."""
    beam, written = wired
    loads = []
    real_load = server._load_mnemosyne_class
    monkeypatch.setattr(server, "_load_mnemosyne_class",
                        lambda: loads.append(1) or real_load())
    monkeypatch.setitem(sys.modules, "consolidation_cap", None)   # import -> ModuleNotFoundError
    out = json.loads(server.memory_consolidate(dry_run=True))
    assert out == {"status": "error", "error": "internal error", "type": "ModuleNotFoundError",
                   "causal_edges_inferred": 0}
    assert (written, loads) == ([], [])


def test_memory_consolidate_dry_run_busy_says_dry_run(wired, monkeypatch):
    """The busy payload names the mode the caller asked for."""
    beam, written = wired
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "0.05")
    t, release = _hold_run_lock()
    try:
        out = json.loads(server.memory_consolidate(dry_run=True))
    finally:
        release.set()
        t.join(10)
    assert out == {"status": "busy",
                   "error": "another consolidation run holds the lock (waited 0.05 s)",
                   "dry_run": True, "causal_edges_inferred": 0}
