"""audit_retention groom pass: bound the audit logs without losing cited evidence.

Every dispatched tool run now writes a receipt, so <data home>/audit/*.jsonl and
each investigation's audit.jsonl grow by one line per call. The pass drops
dispatch receipts after LOCI_AUDIT_RETENTION_DAYS (default 14) and everything else
(hand audit_log receipts, route traces) after LOCI_AUDIT_LONG_RETENTION_DAYS
(default 90). A receipt cited by any finding's metadata.receipt_ids is never
dropped. Dry run by default; --apply rewrites under the store's lock.

Mutations run (each reverted): cited-id guard removed -> cited tests FAILED;
dispatch/long limits swapped -> age tests FAILED; apply ignored -> apply test FAILED.
"""
import importlib.util
import json
import pathlib
import time

import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("loci_groom_ar", _SCRIPTS / "loci_groom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


groom = _load()
NOW = 1_800_000_000.0
DAY = 86400


def _row(rid, age_days, source=None, inv=None):
    row = {"receipt_id": rid, "created_at_ts": int(NOW - age_days * DAY), "tool": "t", "investigation_id": inv}
    if source:
        row["source"] = source
    return row


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _ids(path):
    return [json.loads(l)["receipt_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCI_AUDIT_RETENTION_DAYS", raising=False)
    monkeypatch.delenv("LOCI_AUDIT_LONG_RETENTION_DAYS", raising=False)
    mem = tmp_path / "memory-sessions"
    g = tmp_path / "audit" / "2026-12-01.jsonl"
    s = mem / "inv-a" / "audit.jsonl"
    _write(g, [
        _row("d-new", 3, "tool_dispatch"),          # dispatch, young: kept
        _row("d-old", 20, "tool_dispatch"),         # dispatch, past 14 d: dropped
        _row("d-cited", 200, "tool_dispatch"),      # dispatch, old but cited: kept
        _row("h-mid", 60),                          # hand receipt, 60 d: kept
        _row("h-old", 120),                         # hand receipt, past 90 d: dropped
        _row("r-old", 100, "route_trace_sampler"),  # route trace past 90 d: dropped
    ])
    _write(s, [_row("s-old", 20, "tool_dispatch", "inv-a"), _row("s-hand", 20, None, "inv-a"),
               _row("s-cited", 400, None, "inv-a")])
    _write(mem / "inv-a" / "findings.jsonl", [
        {"id": "f1", "text": "x", "metadata": {"receipt_ids": ["d-cited"]}},
        {"id": "f2", "text": "y", "metadata": {"receipt_ids": "s-cited"}},
    ])
    return mem, g, s


def _run(mem, apply=False):
    return groom.pass_audit_retention(apply=apply, memory_dir=mem, now=NOW)


def test_dry_run_reports_and_changes_nothing(store):
    mem, g, s = store
    before = (g.read_bytes(), s.read_bytes())
    report = _run(mem)
    assert (g.read_bytes(), s.read_bytes()) == before
    assert {k: report[k] for k in ("status", "applied", "files", "dropped_dispatch", "dropped_other",
                                    "kept_cited", "kept")} == {
        "status": "ok", "applied": False, "files": 2, "dropped_dispatch": 2, "dropped_other": 2,
        "kept_cited": 2, "kept": 3}


def test_apply_drops_exactly_the_expired_uncited_rows(store):
    mem, g, s = store
    report = _run(mem, apply=True)
    assert report["applied"] is True
    assert _ids(g) == ["d-new", "d-cited", "h-mid"]
    assert _ids(s) == ["s-hand", "s-cited"]


def test_cited_receipts_survive_any_age(store):
    mem, g, s = store
    _run(mem, apply=True)
    assert "d-cited" in _ids(g) and "s-cited" in _ids(s)


def test_uncited_twin_of_a_cited_receipt_is_dropped(store):
    # positive twin of the cited guard: same age and source, not cited
    mem, g, s = store
    rows = [json.loads(l) for l in g.read_text(encoding="utf-8").splitlines()]
    rows.append({**[r for r in rows if r["receipt_id"] == "d-cited"][0], "receipt_id": "d-uncited"})
    _write(g, rows)
    _run(mem, apply=True)
    assert "d-uncited" not in _ids(g)


def test_retention_days_come_from_the_environment(store, monkeypatch):
    mem, g, s = store
    monkeypatch.setenv("LOCI_AUDIT_RETENTION_DAYS", "30")
    monkeypatch.setenv("LOCI_AUDIT_LONG_RETENTION_DAYS", "130")
    report = _run(mem, apply=True)
    assert (report["dispatch_days"], report["long_days"]) == (30, 130)
    assert _ids(g) == ["d-new", "d-old", "d-cited", "h-mid", "h-old", "r-old"]
    assert _ids(s) == ["s-old", "s-hand", "s-cited"]


def test_rows_without_a_timestamp_are_kept(store):
    mem, g, s = store
    _write(g, [{"receipt_id": "no-ts", "source": "tool_dispatch"}, _row("d-old", 20, "tool_dispatch")])
    _run(mem, apply=True)
    assert _ids(g) == ["no-ts"]


def test_registered_as_an_applyable_pass():
    assert groom.PASSES["audit_retention"] == {"fn": groom.pass_audit_retention, "applyable": True}


def test_default_now_is_the_clock(store, monkeypatch):
    mem, g, s = store
    monkeypatch.setattr(time, "time", lambda: NOW)
    assert groom.pass_audit_retention(memory_dir=mem)["dropped_dispatch"] == 2


# --- review fixes (#567) ------------------------------------------------------------------------------------------

import contextlib  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(_SCRIPTS.parent / "mcp"))
import inv_store  # noqa: E402


@pytest.fixture
def fast_lock(monkeypatch):
    """Bound the wait on a held findings lock so the locked-file tests stay fast."""
    monkeypatch.setattr(groom, "_AUDIT_FINDINGS_LOCK_TIMEOUT_S", 0.2)


def test_apply_aborts_when_a_findings_file_is_locked(store, fast_lock):
    """An append in flight holds findings.jsonl (mandatory on Windows, flock on POSIX). Its citations cannot be
    read, so --apply must not drop anything: before the fix d-cited was dropped because the read failed silently."""
    mem, g, s = store
    before = (g.read_bytes(), s.read_bytes())
    with inv_store._locked_file(mem / "inv-a" / "findings.jsonl", "a", exclusive=True):
        report = _run(mem, apply=True)
    assert (g.read_bytes(), s.read_bytes()) == before
    assert {k: report[k] for k in ("status", "applied", "dropped_dispatch", "dropped_other")} == {
        "status": "aborted", "applied": False, "dropped_dispatch": 0, "dropped_other": 0}
    assert report["unreadable_findings"] == [str(mem / "inv-a" / "findings.jsonl")]


def test_apply_drops_as_before_when_the_findings_file_is_readable(store, fast_lock):
    """Twin of the locked case: same store, no lock held -> the expired uncited rows go, the cited ones stay."""
    mem, g, s = store
    report = _run(mem, apply=True)
    assert {k: report[k] for k in ("status", "applied", "dropped_dispatch", "dropped_other")} == {
        "status": "ok", "applied": True, "dropped_dispatch": 2, "dropped_other": 2}
    assert report["unreadable_findings"] == []
    assert _ids(g) == ["d-new", "d-cited", "h-mid"]


def test_dry_run_reports_a_locked_findings_file_as_degraded(store, fast_lock):
    mem, g, s = store
    with inv_store._locked_file(mem / "inv-a" / "findings.jsonl", "a", exclusive=True):
        report = _run(mem)
    assert (report["status"], report["applied"]) == ("degraded", False)
    assert report["unreadable_findings"] == [str(mem / "inv-a" / "findings.jsonl")]


def _recording_lock(monkeypatch, before_enter=None):
    """Wrap inv_store._locked_file: record (event, file, mode, exclusive, size) at enter and exit; optionally run a
    side effect just before the lock is taken."""
    real = inv_store._locked_file
    events = []

    @contextlib.contextmanager
    def wrapper(path, mode, *, exclusive=True, timeout_s=None):
        path = pathlib.Path(path)
        if before_enter:
            before_enter(path, mode)
        with real(path, mode, exclusive=exclusive, timeout_s=timeout_s) as fh:
            events.append(("enter", path.name, mode, exclusive, path.stat().st_size))
            yield fh
            fh.flush()
            events.append(("exit", path.name, mode, exclusive, path.stat().st_size))

    monkeypatch.setattr(inv_store, "_locked_file", wrapper)
    return events


def test_rewrite_happens_inside_the_exclusive_lock(store, monkeypatch):
    mem, g, s = store
    sizes = (g.stat().st_size, s.stat().st_size)
    events = _recording_lock(monkeypatch)
    _run(mem, apply=True)
    rewrites = [e for e in events if e[1] in (g.name, s.name)]
    assert rewrites == [
        ("enter", g.name, "r+", True, sizes[0]), ("exit", g.name, "r+", True, g.stat().st_size),
        ("enter", s.name, "r+", True, sizes[1]), ("exit", s.name, "r+", True, s.stat().st_size),
    ]
    assert g.stat().st_size < sizes[0] and s.stat().st_size < sizes[1]


def test_finding_stored_during_the_pass_protects_its_receipt(store, monkeypatch):
    """A finding citing h-old lands after the pass started, just before the global log is rewritten. The citations
    are re-read under that file's lock, so h-old stays."""
    mem, g, s = store

    def store_finding(path, mode):
        if path == g and mode == "r+":
            inv_store._append_jsonl(mem / "inv-a" / "findings.jsonl",
                                    {"id": "f3", "text": "late", "metadata": {"receipt_ids": ["h-old"]}})

    _recording_lock(monkeypatch, store_finding)
    report = _run(mem, apply=True)
    assert _ids(g) == ["d-new", "d-cited", "h-mid", "h-old"]
    assert (report["dropped_other"], report["kept_cited"]) == (1, 3)


def test_without_a_late_finding_the_same_receipt_is_dropped(store, monkeypatch):
    """Twin: same wrapper, no finding stored -> h-old is dropped."""
    mem, g, s = store
    _recording_lock(monkeypatch)
    _run(mem, apply=True)
    assert _ids(g) == ["d-new", "d-cited", "h-mid"]


def test_findings_locked_mid_pass_stops_the_remaining_rewrites(store, fast_lock, monkeypatch):
    """The global log is rewritten; then an append takes findings.jsonl before the investigation log's rewrite and
    is still writing (the file has changed, the lock is held). Its citations are unknown, so that rewrite (and any
    after it) is skipped and the pass reports aborted. (A locked file that has not changed since it was read keeps
    its known citations: the stamp check never needs the lock.)"""
    mem, g, s = store
    s_before = s.read_bytes()
    held = contextlib.ExitStack()

    def lock_findings(path, mode):
        if path == s and mode == "r+":
            fh = held.enter_context(real_lock(mem / "inv-a" / "findings.jsonl", "a", exclusive=True))
            fh.write(json.dumps({"id": "f4", "text": "mid-append", "metadata": {"receipt_ids": ["s-old"]}}) + "\n")
            fh.flush()

    real_lock = inv_store._locked_file
    _recording_lock(monkeypatch, lock_findings)
    with held:
        report = _run(mem, apply=True)
    assert _ids(g) == ["d-new", "d-cited", "h-mid"]
    assert s.read_bytes() == s_before
    assert {k: report[k] for k in ("status", "applied", "files_rewritten", "unreadable_findings")} == {
        "status": "aborted", "applied": False, "files_rewritten": 1,
        "unreadable_findings": [str(mem / "inv-a" / "findings.jsonl")]}


def test_expiry_reads_the_iso_ts_when_created_at_ts_is_missing(store):
    """Rows with only an ISO ``ts`` (older writers): a 20-day-old dispatch row is dropped, a 3-day-old one kept."""
    from datetime import datetime, timezone
    mem, g, s = store

    def iso(age_days):
        return datetime.fromtimestamp(NOW - age_days * DAY, tz=timezone.utc).isoformat()

    _write(g, [{"receipt_id": "ts-old", "source": "tool_dispatch", "ts": iso(20)},
               {"receipt_id": "ts-new", "source": "tool_dispatch", "ts": iso(3)},
               {"receipt_id": "ts-naive", "source": "tool_dispatch", "ts": iso(20).replace("+00:00", "")}])
    report = _run(mem, apply=True)
    assert _ids(g) == ["ts-new"]
    assert report["dropped_dispatch"] == 3      # ts-old, ts-naive, and s-old in the investigation log
