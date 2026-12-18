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
