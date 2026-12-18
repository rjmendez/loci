"""mcp/consolidation_cap.py — a cap on how many working-memory items one summary folds.

Live finding 09edf83a: memory_consolidate(dry_run=true) would fold 871 working
memories from one source into ONE summary. Mnemosyne groups a sleep pass by
source and its per-pass row limit is ``mnemosyne.core.beam.SLEEP_BATCH_SIZE``
(5000), so a single source never splits. The cap runs repeated passes with the
batch size set to the cap (real runs) and projects the same split for dry runs.

The library is a dependency, so it is faked here with the same contract: the
batch size is read at call time, rows are claimed oldest first, grouped by
source per session, and a dry run writes nothing.
"""
from __future__ import annotations

import math
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import consolidation_cap as cc  # noqa: E402


class FakeBeamModule:
    SLEEP_BATCH_SIZE = 5000


class FakeMnemosyne:
    """Mnemosyne's sleep_all_sessions contract over an in-memory row list."""

    def __init__(self, rows, beam_module):
        # rows: list of (id, source, ts, session); ts sorts chronologically
        self.rows = list(rows)
        self.beam_module = beam_module
        self.consumed: set[str] = set()
        self.written: list[tuple[str, str, list[str]]] = []   # (session, source, ids)
        self.calls: list[tuple[bool, int]] = []

    def _eligible(self, session):
        return sorted((r for r in self.rows if r[3] == session and r[0] not in self.consumed),
                      key=lambda r: r[2])

    def sleep_all_sessions(self, dry_run=False):
        batch = self.beam_module.SLEEP_BATCH_SIZE
        self.calls.append((dry_run, batch))
        sessions = sorted({r[3] for r in self.rows if r[0] not in self.consumed})
        session_results, items, summaries = [], 0, 0
        for s in sessions:
            eligible = self._eligible(s)
            take = eligible[:batch]
            groups: dict[str, list[str]] = {}
            for r in take:
                groups.setdefault(r[1], []).append(r[0])
            ids = [i for g in groups.values() for i in g]
            if not dry_run:
                for src, gids in groups.items():
                    self.written.append((s, src, gids))
                self.consumed.update(ids)
            session_results.append({
                "status": "dry_run" if dry_run else "consolidated",
                "session_id": s, "eligible": len(eligible),
                "items_consolidated": len(ids), "summaries_created": len(groups),
                "consolidated_ids": ids, "method": "aaak", "llm_used": 0,
                "conflicts_resolved": 0, "conflicts_detected_only": 3,
            })
            items += len(ids)
            summaries += len(groups)
        return {
            "status": "dry_run" if dry_run else ("consolidated" if items else "no_op"),
            "sessions_scanned": len(sessions), "items_consolidated": items,
            "summaries_created": summaries, "llm_used": 0, "errors": 0,
            "conflicts_resolved": 0, "conflicts_detected_only": 3 * len(sessions),
            "session_results": session_results,
        }

    def order_rows(self, ids):
        by_id = {r[0]: r for r in self.rows}
        return [(i, by_id[i][1]) for i in sorted(ids, key=lambda i: by_id[i][2])]


def _rows(n, source="loci-mcp", session="default", start=0):
    return [(f"wm-{start + i:04d}", source, f"2026-12-{11 + (start + i) // 1000:02d}T{(start + i) % 1000:06d}",
             session) for i in range(n)]


def _run(m, beam, *, dry_run, cap, max_passes=50):
    return cc.capped_sleep_all_sessions(m, dry_run=dry_run, cap=cap, beam_module=beam,
                                        order_rows=m.order_rows, max_passes=max_passes)


# ── real runs ────────────────────────────────────────────────────────────────

def test_871_items_with_cap_100_become_9_summaries_keeping_every_source_id():
    beam = FakeBeamModule()
    rows = _rows(871)
    m = FakeMnemosyne(rows, beam)
    out = _run(m, beam, dry_run=False, cap=100)

    assert [len(ids) for _, _, ids in m.written] == [100] * 8 + [71]
    assert len(m.written) == math.ceil(871 / 100) == 9
    assert [i for _, _, ids in m.written for i in ids] == [r[0] for r in rows]
    assert out["summaries_created"] == 9
    assert out["items_consolidated"] == 871
    assert out["summary_cap"] == {"max_items_per_summary": 100, "applied": True,
                                  "mode": "batched_passes", "passes": 9,
                                  "backlog_remaining": 0, "stopped": "drained"}
    assert [b for _, b in m.calls] == [100] * 9
    assert beam.SLEEP_BATCH_SIZE == 5000   # restored


def test_under_cap_is_one_summary():
    beam = FakeBeamModule()
    rows = _rows(50)
    m = FakeMnemosyne(rows, beam)
    out = _run(m, beam, dry_run=False, cap=100)
    assert m.written == [("default", "loci-mcp", [r[0] for r in rows])]
    assert out["summaries_created"] == 1
    assert out["summary_cap"]["passes"] == 1


def test_exactly_cap_is_one_pass_one_summary():
    beam = FakeBeamModule()
    m = FakeMnemosyne(_rows(100), beam)
    out = _run(m, beam, dry_run=False, cap=100)
    assert [len(ids) for _, _, ids in m.written] == [100]
    assert out["summary_cap"]["passes"] == 1
    assert len(m.calls) == 1


def test_pass_limit_reports_the_backlog_left():
    beam = FakeBeamModule()
    m = FakeMnemosyne(_rows(871), beam)
    out = _run(m, beam, dry_run=False, cap=100, max_passes=3)
    assert [len(ids) for _, _, ids in m.written] == [100, 100, 100]
    assert out["items_consolidated"] == 300
    assert out["summary_cap"]["passes"] == 3
    assert out["summary_cap"]["backlog_remaining"] == 571
    assert out["summary_cap"]["stopped"] == "max_passes"


def test_batch_size_restored_when_a_pass_raises():
    beam = FakeBeamModule()

    class Boom(FakeMnemosyne):
        def sleep_all_sessions(self, dry_run=False):
            raise sqlite3.OperationalError("database is locked")

    m = Boom(_rows(5), beam)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _run(m, beam, dry_run=False, cap=7)
    assert beam.SLEEP_BATCH_SIZE == 5000


# ── dry runs ─────────────────────────────────────────────────────────────────

def test_dry_run_projects_9_summaries_and_writes_nothing():
    beam = FakeBeamModule()
    rows = _rows(871)
    m = FakeMnemosyne(rows, beam)
    out = _run(m, beam, dry_run=True, cap=100)

    assert m.written == []
    assert m.calls == [(True, 5000)]        # one uncapped preview pass
    sr = out["session_results"][0]
    assert [p["item_count"] for p in sr["planned_summaries"]] == [100] * 8 + [71]
    assert [i for p in sr["planned_summaries"] for i in p["ids"]] == [r[0] for r in rows]
    assert {p["source"] for p in sr["planned_summaries"]} == {"loci-mcp"}
    assert sr["summaries_created"] == 9
    assert sr["uncapped_summaries_created"] == 1
    assert out["summaries_created"] == 9
    assert out["uncapped_summaries_created"] == 1
    assert out["summary_cap"] == {"max_items_per_summary": 100, "applied": True,
                                  "mode": "dry_run_projection", "max_passes": 50,
                                  "projected_backlog_remaining": 0, "preview_truncated": False}


def test_dry_run_under_cap_projects_one_summary():
    beam = FakeBeamModule()
    m = FakeMnemosyne(_rows(40), beam)
    out = _run(m, beam, dry_run=True, cap=100)
    assert [p["item_count"] for p in out["session_results"][0]["planned_summaries"]] == [40]
    assert out["summaries_created"] == 1


def test_dry_run_projection_matches_what_a_real_run_writes():
    """Two sources interleaved in time and two sessions: the projection must be
    the exact list of (session, source, ids) the batched real run writes."""
    rows = []
    for i in range(23):
        rows.append((f"a{i:02d}", "src-b" if i % 3 == 0 else "src-a", f"t{i:03d}", "default"))
    rows += [(f"s{i:02d}", "loci-mcp", f"t{i:03d}", "sess-2") for i in range(8)]
    beam = FakeBeamModule()
    projected = _run(FakeMnemosyne(rows, beam), beam, dry_run=True, cap=5)
    plan = [(sr["session_id"], p["source"], p["ids"])
            for sr in projected["session_results"] for p in sr["planned_summaries"]]

    beam2 = FakeBeamModule()
    real = FakeMnemosyne(rows, beam2)
    _run(real, beam2, dry_run=False, cap=5)

    assert sorted(plan) == sorted(real.written)
    assert projected["summaries_created"] == len(real.written) == 12


# ── library without the batch knob, config ───────────────────────────────────

def test_library_without_batch_size_runs_uncapped_and_says_so():
    class OldBeam:
        pass

    beam = OldBeam()
    m = FakeMnemosyne(_rows(30), FakeBeamModule())
    out = _run(m, beam, dry_run=False, cap=10)
    assert len(m.calls) == 1
    assert out["summary_cap"] == {"max_items_per_summary": 10, "applied": False,
                                  "reason": "mnemosyne beam module has no SLEEP_BATCH_SIZE"}


@pytest.mark.parametrize("raw,want", [(None, 100), ("250", 250), (" 7 ", 7)])
def test_cap_from_env(raw, want):
    env = {} if raw is None else {cc.CAP_ENV: raw}
    assert cc.max_items_per_summary(env) == want


@pytest.mark.parametrize("raw", ["0", "-3", "abc", "1.5"])
def test_bad_cap_env_is_rejected(raw):
    with pytest.raises(cc.CapConfigError, match=cc.CAP_ENV):
        cc.max_items_per_summary({cc.CAP_ENV: raw})


# ── chronological ordering helper used by the server ────────────────────────

def test_sqlite_order_rows_uses_the_given_chronology_and_keeps_input_order_on_ties():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE working_memory (id TEXT, source TEXT, timestamp TEXT)")
    conn.executemany("INSERT INTO working_memory VALUES (?,?,?)", [
        ("c", "s1", "2026-12-12T00:00:00"), ("a", "s2", "2026-12-10T00:00:00"),
        ("b", "s1", "2026-12-11T00:00:00"), ("d", "s2", "2026-12-11T00:00:00"),
    ])
    got = cc.sqlite_order_rows(conn, ["c", "d", "a", "b"], "datetime(timestamp)", chunk=2)
    assert got == [("a", "s2"), ("d", "s2"), ("b", "s1"), ("c", "s1")]


# ── against the installed Mnemosyne library, when present ────────────────────

def _real_beam(tmp_path, monkeypatch, n):
    beam_mod = pytest.importorskip("mnemosyne.core.beam")
    if not hasattr(beam_mod, "SLEEP_BATCH_SIZE"):
        pytest.skip("installed mnemosyne has no SLEEP_BATCH_SIZE")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    # keep the sleep pass's fleet conflict census off the real ~/.hermes
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("MNEMOSYNE_FLEET_ROOT", str(tmp_path / "hermes"))
    # no model download / LLM call: the summary text is irrelevant, its source ids are not
    local_llm = pytest.importorskip("mnemosyne.core.local_llm")
    monkeypatch.setattr(local_llm, "llm_available", lambda: False)
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")   # no model download in tests
    bm = beam_mod.BeamMemory(session_id="default", db_path=str(tmp_path / "m.db"))
    bm.conn.executemany(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id, importance) "
        "VALUES (?,?,?,?,?,?)",
        [(f"wm-{i:03d}", f"fact {i} about topic {i * 7}", "loci-mcp",
          f"2026-11-01T{i // 60:02d}:{i % 60:02d}:00", "default", 0.5) for i in reversed(range(n))])
    bm.conn.commit()
    order = lambda ids: cc.sqlite_order_rows(bm.conn, ids, beam_mod._SQL_CHRONO_TS)  # noqa: E731
    return beam_mod, bm, order


def test_real_library_writes_capped_summaries_with_their_source_ids(tmp_path, monkeypatch):
    beam_mod, bm, order = _real_beam(tmp_path, monkeypatch, 25)
    before = beam_mod.SLEEP_BATCH_SIZE
    dry = cc.capped_sleep_all_sessions(bm, dry_run=True, cap=10, beam_module=beam_mod,
                                       order_rows=order, max_passes=10)
    assert bm.conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0] == 0
    real = cc.capped_sleep_all_sessions(bm, dry_run=False, cap=10, beam_module=beam_mod,
                                        order_rows=order, max_passes=10)
    summary_of = [r[0].split(",") for r in bm.conn.execute(
        "SELECT summary_of FROM episodic_memory WHERE source = 'sleep_consolidation' ORDER BY rowid")]
    ids = [f"wm-{i:03d}" for i in range(25)]
    assert summary_of == [ids[0:10], ids[10:20], ids[20:25]]
    assert [p["ids"] for p in dry["session_results"][0]["planned_summaries"]] == summary_of
    assert real["summaries_created"] == 3
    assert real["summary_cap"]["passes"] == 3
    assert beam_mod.SLEEP_BATCH_SIZE == before


def test_real_library_under_cap_writes_one_summary(tmp_path, monkeypatch):
    beam_mod, bm, order = _real_beam(tmp_path, monkeypatch, 6)
    real = cc.capped_sleep_all_sessions(bm, dry_run=False, cap=10, beam_module=beam_mod,
                                        order_rows=order, max_passes=10)
    summary_of = [r[0] for r in bm.conn.execute(
        "SELECT summary_of FROM episodic_memory WHERE source = 'sleep_consolidation'")]
    assert summary_of == [",".join(f"wm-{i:03d}" for i in range(6))]
    assert real["summary_cap"]["passes"] == 1


# ── review fixes: concurrency, per-pass details, cheap later passes, budgets ─

import threading  # noqa: E402


class SlowFake(FakeMnemosyne):
    """Records the batch size each pass saw. Before pass ``wait_pass`` it waits
    (bounded) for ``wait_for``; when the two runs are serialised the event is
    already set and nothing waits."""

    def __init__(self, rows, beam_module, name, entered, wait_for=None, wait_pass=0):
        super().__init__(rows, beam_module)
        self.name = name
        self.entered = entered
        self.wait_for = wait_for
        self.wait_pass = wait_pass
        self.log: list[tuple[str, int]] = []

    def sleep_all_sessions(self, dry_run=False):
        if self.wait_for is not None and len(self.calls) + 1 == self.wait_pass:
            self.wait_for.wait(2)
        self.log.append((self.name, self.beam_module.SLEEP_BATCH_SIZE))
        self.entered.set()
        return super().sleep_all_sessions(dry_run)


def test_concurrent_runs_never_see_each_others_batch_size():
    """Review #565 #1: A (300 rows) and B (800 rows), cap 100, two workers.
    Interleave: A is mid-run when B starts; B's second pass waits until A has
    finished (and, unserialised, restored the global to 5000). Unserialised,
    B's later passes ran at 5000 and folded 700 rows into one summary."""
    beam = FakeBeamModule()
    a_in, b_in, a_done = threading.Event(), threading.Event(), threading.Event()
    a = SlowFake(_rows(300), beam, "A", a_in, wait_for=b_in, wait_pass=2)
    b = SlowFake(_rows(800, start=300), beam, "B", b_in, wait_for=a_done, wait_pass=2)
    out = {}

    def run_a():
        out["A"] = _run(a, beam, dry_run=False, cap=100)
        a_done.set()

    ta = threading.Thread(target=run_a)
    ta.start()
    a_in.wait(5)
    tb = threading.Thread(target=lambda: out.__setitem__("B", _run(b, beam, dry_run=False, cap=100)))
    tb.start()
    ta.join(30)
    tb.join(30)
    assert [len(ids) for _, _, ids in a.written] == [100, 100, 100]
    assert [len(ids) for _, _, ids in b.written] == [100] * 8
    assert a.log + b.log == [("A", 100)] * 3 + [("B", 100)] * 8
    assert beam.SLEEP_BATCH_SIZE == 5000
    assert (out["A"]["summaries_created"], out["B"]["summaries_created"]) == (3, 8)


def test_sequential_runs_each_restore_the_batch_size():
    beam = FakeBeamModule()
    for n in (300, 800):
        _run(FakeMnemosyne(_rows(n), beam), beam, dry_run=False, cap=100)
        assert beam.SLEEP_BATCH_SIZE == 5000


class PerSessionFake(FakeMnemosyne):
    """sleep_all_sessions is the expensive maintenance pass; session_sleep is
    the per-session sleep the library runs inside it."""

    def __init__(self, rows, beam_module, errors_on_pass=None):
        super().__init__(rows, beam_module)
        self.full_passes = 0
        self.session_calls: list[str] = []
        self.errors_on_pass = errors_on_pass or {}

    def sleep_all_sessions(self, dry_run=False):
        self.full_passes += 1
        r = super().sleep_all_sessions(dry_run)
        n = len(self.calls)
        r["degradation"] = {"pass": n}
        r["model_refresh"] = {"proposals": 1, "applied": 0}
        r["error_details"] = self.errors_on_pass.get(n, [])
        r["errors"] = len(r["error_details"])
        return r

    def session_sleep(self, session_id):
        self.session_calls.append(session_id)
        batch = self.beam_module.SLEEP_BATCH_SIZE
        take = self._eligible(session_id)[:batch]
        groups: dict[str, list[str]] = {}
        for r in take:
            groups.setdefault(r[1], []).append(r[0])
        for src, gids in groups.items():
            self.written.append((session_id, src, gids))
        ids = [i for g in groups.values() for i in g]
        self.consumed.update(ids)
        return {"status": "consolidated" if ids else "no_op", "items_consolidated": len(ids),
                "summaries_created": len(groups), "consolidated_ids": ids, "llm_used": 0,
                "conflicts_resolved": 0, "conflicts_detected_only": 0,
                "model_refresh": {"proposals": 2, "applied": 1}}


def _run_ps(m, beam, **kw):
    return cc.capped_sleep_all_sessions(m, dry_run=kw.pop("dry_run", False), cap=kw.pop("cap", 100),
                                        beam_module=beam, order_rows=m.order_rows,
                                        session_sleep=m.session_sleep, **kw)


def test_later_passes_sleep_only_the_sessions_with_backlog():
    beam = FakeBeamModule()
    rows = _rows(250) + _rows(30, session="sess-2", start=500)
    m = PerSessionFake(rows, beam)
    out = _run_ps(m, beam, max_passes=50)
    assert m.full_passes == 1
    assert m.session_calls == ["default", "default"]
    assert sorted(len(ids) for s, _, ids in m.written if s == "default") == [50, 100, 100]
    assert out["items_consolidated"] == 280
    assert out["summaries_created"] == 4
    assert out["summary_cap"] == {"max_items_per_summary": 100, "applied": True,
                                  "mode": "batched_passes", "passes": 3,
                                  "backlog_remaining": 0, "stopped": "drained"}


def test_pass_details_and_errors_are_kept_for_every_pass():
    beam = FakeBeamModule()
    m = FakeMnemosyne(_rows(250), beam)
    errs = {1: [{"session_id": "default", "error": "e1"}], 3: [{"session_id": "default", "error": "e3"}]}

    class Detailed(FakeMnemosyne):
        def sleep_all_sessions(self, dry_run=False):
            r = super().sleep_all_sessions(dry_run)
            n = len(self.calls)
            r["error_details"] = errs.get(n, [])
            r["errors"] = len(r["error_details"])
            r["degradation"] = {"pass": n}
            r["model_refresh"] = {"proposals": n, "applied": 1}
            return r

    m = Detailed(_rows(250), beam)
    out = _run(m, beam, dry_run=False, cap=100)
    assert out["errors"] == 2
    assert out["error_details"] == [{"session_id": "default", "error": "e1", "pass": 1},
                                    {"session_id": "default", "error": "e3", "pass": 3}]
    assert out["model_refresh"] == {"proposals": 6, "applied": 3}
    assert [d["degradation"] for d in out["pass_details"]] == [{"pass": 1}, {"pass": 2}, {"pass": 3}]


def test_time_budget_stops_starting_new_passes_and_reports_the_backlog():
    beam = FakeBeamModule()
    m = PerSessionFake(_rows(871), beam)
    ticks = iter(range(0, 10000, 100))
    out = _run_ps(m, beam, max_passes=50, time_budget_s=250, clock=lambda: next(ticks))
    assert len(m.written) == 3
    assert out["summary_cap"]["passes"] == 3
    assert out["summary_cap"]["stopped"] == "time_budget"
    assert out["summary_cap"]["backlog_remaining"] == 571


def test_without_a_time_limit_hit_the_run_drains():
    beam = FakeBeamModule()
    m = PerSessionFake(_rows(871), beam)
    ticks = iter(range(0, 10000, 1))
    out = _run_ps(m, beam, max_passes=50, time_budget_s=250, clock=lambda: next(ticks))
    assert out["summary_cap"]["stopped"] == "drained"
    assert out["summary_cap"]["backlog_remaining"] == 0
    assert len(m.written) == 9


def test_dry_plan_stops_at_max_passes_and_projects_the_backlog():
    beam = FakeBeamModule()
    m = FakeMnemosyne(_rows(871), beam)
    out = _run(m, beam, dry_run=True, cap=100, max_passes=3)
    sr = out["session_results"][0]
    assert [p["item_count"] for p in sr["planned_summaries"]] == [100, 100, 100]
    assert out["summaries_created"] == 3
    assert out["summary_cap"] == {"max_items_per_summary": 100, "applied": True,
                                  "mode": "dry_run_projection", "max_passes": 3,
                                  "projected_backlog_remaining": 571, "preview_truncated": False}


def test_dry_plan_flags_a_truncated_preview():
    beam = FakeBeamModule()
    beam.SLEEP_BATCH_SIZE = 500          # the library's preview limit
    m = FakeMnemosyne(_rows(871), beam)
    out = _run(m, beam, dry_run=True, cap=100, max_passes=50)
    assert [p["item_count"] for p in out["session_results"][0]["planned_summaries"]] == [100] * 5
    assert out["summary_cap"]["preview_truncated"] is True
    assert out["summary_cap"]["projected_backlog_remaining"] == 371
