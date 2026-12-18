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
        "kept_cited": 2, "kept": 5}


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
