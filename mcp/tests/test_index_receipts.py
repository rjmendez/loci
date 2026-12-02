"""investigation_store must say whether the index took a finding, and index_backlog must list the ones it did not.

Friction (a) of the 2026-12 discovery survey: with Qdrant writes failing, every store returned stored=true and
the unindexed findings were invisible to search with nothing recording which ones. Receipt based, read-only;
no repair and no query against Qdrant.
"""
from __future__ import annotations

import json

import pytest

import server


@pytest.fixture
def inv(tmp_path, monkeypatch):
    original = server.MEMORY_DIR
    server.MEMORY_DIR = tmp_path
    server._manifest_cache.clear()
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(tmp_path))
    monkeypatch.delenv("HERMES_AGENT_ID", raising=False)
    server.investigation_start("idx-case", title="index receipts", context="x")
    yield "idx-case"
    server.MEMORY_DIR = original
    server._manifest_cache.clear()


def _store(inv_id, text, tier="warm"):
    return json.loads(server.investigation_store(
        investigation_id=inv_id, finding_type="observed", text=text, source="t", confidence="high", tier=tier))


def _backlog(inv_id, **kw):
    return json.loads(server.index_backlog(inv_id, **kw))


def test_index_backlog_denies_a_non_member_and_serves_a_member(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: False)
    res = _store(inv, "alice private finding")
    server.investigation_share(inv, ["alice", "bob"])
    denied = _backlog(inv, requesting_agent_id="mallory")
    assert denied.get("error") == "permission_denied", denied
    assert res["finding_id"] not in json.dumps(denied)
    assert "pending_ids" not in denied
    allowed = _backlog(inv, requesting_agent_id="bob")
    assert allowed["pending_ids"] == [res["finding_id"]]


def test_failed_index_write_is_reported_degraded_and_listed_pending(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: False)
    res = _store(inv, "lost to the index")
    assert (res["stored"], res["qdrant_stored"], res["index_state"], res["index_receipt_logged"]) == (
        True, False, "degraded", True)
    rep = _backlog(inv)
    assert rep["counts"]["degraded"] == 1
    assert rep["pending_ids"] == [res["finding_id"]]


def test_indexed_write_is_not_pending(inv, monkeypatch):
    # positive twin on the same fixture: a successful upsert must not appear in the backlog
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: True)
    res = _store(inv, "indexed fine")
    assert (res["qdrant_stored"], res["index_state"]) == (True, "indexed")
    rep = _backlog(inv)
    assert rep["counts"]["indexed_per_receipt"] == 1
    assert (rep["pending_count"], rep["pending_ids"]) == (0, [])


def test_mixed_outcomes_are_separated_and_latest_receipt_wins(inv, monkeypatch):
    ok = {"v": False}
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: ok["v"])
    first = _store(inv, "first fails")
    ok["v"] = True
    second = _store(inv, "second indexes")
    cold = _store(inv, "cold tier", tier="cold")
    assert cold["index_state"] == "not_attempted"
    # a repair later re-records the first finding as indexed: the latest receipt must win
    server._record_index_receipt(inv, {"id": first["finding_id"], "tier": "warm"}, True)
    rep = _backlog(inv)
    assert rep["counts"] == {"indexed_per_receipt": 2, "degraded": 0, "no_receipt": 0,
                             "cold_not_eligible": 1, "retracted_excluded": 0}
    assert rep["total_findings"] == 3
    assert second["finding_id"] != first["finding_id"]


def test_finding_without_receipt_is_unknown_pending_not_failed(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: True)
    res = _store(inv, "legacy write")
    (server._inv_dir(inv) / server.INDEX_RECEIPTS_NAME).unlink()
    rep = _backlog(inv)
    assert rep["counts"]["no_receipt"] == 1 and rep["counts"]["degraded"] == 0
    assert rep["pending_ids"] == [res["finding_id"]]
    assert "no_receipt is unknown" in rep["basis"]


def test_retracted_degraded_finding_is_excluded_not_pending(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: False)
    gone = _store(inv, "retracted one")
    kept = _store(inv, "kept one")
    monkeypatch.setattr(server, "_load_retracted_ids", lambda _i: {gone["finding_id"]})
    rep = _backlog(inv)
    assert rep["counts"]["retracted_excluded"] == 1
    assert rep["pending_ids"] == [kept["finding_id"]]


def test_pending_list_is_capped_and_flagged(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: False)
    ids = [_store(inv, f"lost {n}")["finding_id"] for n in range(3)]
    rep = _backlog(inv, limit=2)
    assert (rep["pending_count"], len(rep["pending_ids"]), rep["truncated"]) == (3, 2, True)
    assert set(rep["pending_ids"]) <= set(ids)


def test_receipt_write_failure_is_reported_and_does_not_fail_the_store(inv, monkeypatch):
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: True)
    real = server._append_jsonl

    def flaky(path, entry):
        if str(path).endswith(server.INDEX_RECEIPTS_NAME):
            raise OSError("disk full")
        return real(path, entry)

    monkeypatch.setattr(server, "_append_jsonl", flaky)
    res = _store(inv, "receipt cannot be written")
    assert (res["stored"], res["index_state"], res["index_receipt_logged"]) == (True, "indexed", False)
    assert _backlog(inv)["counts"]["no_receipt"] == 1
