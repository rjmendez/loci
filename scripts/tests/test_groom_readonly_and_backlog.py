"""A dry run must not write to Qdrant, and an apply run must not embed the whole backlog.

Both run against the real `qdrant_ops` connection code with a recording
`QdrantClient` in place of the network client, so the calls counted are the ones
the groomer would really make.

Measured on the live store (2026-12-17) before this change: `loci_groom.py index`
without `--apply` connected through `qdrant_ops._get_qdrant()`, which runs
`update_collection`, 17 `create_payload_index` calls and `_purge_old_records`.
And 43,711 eligible findings were missing from the index, so the next
`index --apply` would have embedded all of them in one run.
"""
import importlib.util
import json
import pathlib
import sys
import types

import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPTS.parent / "mcp"))


def _load():
    spec = importlib.util.spec_from_file_location("loci_groom_ro", _SCRIPTS / "loci_groom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


groom = _load()
import qdrant_ops  # noqa: E402  (the real module; only its network client is replaced)

_READS = {"scroll", "count", "retrieve", "get_collection", "get_collections", "get_aliases",
          "query_points"}
_PAYLOAD_INDEXES = 17  # fields `_create_payload_indexes` declares


class _RecordingClient:
    """Stands in for qdrant_client.QdrantClient. Records every call; never raises."""

    instances: list = []

    def __init__(self, *_a, **_kw):
        self.calls = []
        self.points = list(_RecordingClient.seed_points)
        _RecordingClient.instances.append(self)

    seed_points: list = []
    neighbours: list = []

    def _rec(self, name):
        self.calls.append(name)

    def get_collections(self):
        self._rec("get_collections")
        return types.SimpleNamespace(collections=[types.SimpleNamespace(name="loci_memory")])

    def get_aliases(self):
        self._rec("get_aliases")
        return types.SimpleNamespace(aliases=[])

    def scroll(self, offset=None, limit=1024, **_kw):
        self._rec("scroll")
        start = offset or 0
        chunk = self.points[start:start + 2]
        nxt = start + 2
        return [types.SimpleNamespace(id=p) for p in chunk], (nxt if nxt < len(self.points) else None)

    def count(self, **_kw):
        self._rec("count")
        return types.SimpleNamespace(count=5)

    def query_points(self, **_kw):
        self._rec("query_points")
        return types.SimpleNamespace(points=[
            types.SimpleNamespace(id=n["id"], score=0.9, payload=n) for n in _RecordingClient.neighbours])

    def __getattr__(self, name):  # every other client method is a write here
        if name.startswith("__"):
            raise AttributeError(name)

        def _call(*_a, **_kw):
            self._rec(name)
            return None
        return _call


def _uid(n):
    """Qdrant takes only UUIDs and unsigned ints as point ids, so indexable fixtures use UUIDs."""
    return f"00000000-0000-4000-8000-{n:012d}"


A, B, X1, X2 = _uid(901), _uid(902), _uid(903), _uid(904)


def _writes(client):
    return [c for c in client.calls if c not in _READS]


@pytest.fixture
def live_like(monkeypatch, tmp_path):
    """The real qdrant_ops with a recording client, a fresh connection cache and a corpus."""
    import qdrant_client
    _RecordingClient.instances = []
    _RecordingClient.seed_points = []
    _RecordingClient.neighbours = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", _RecordingClient)
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.invalid:6333")
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "0")
    monkeypatch.setattr(qdrant_ops, "_qdrant_client", None)
    monkeypatch.setattr(qdrant_ops, "_qdrant_failed_at", None)
    monkeypatch.setattr(qdrant_ops, "_embed", lambda text, use_cache=True: [0.25] * 4)
    monkeypatch.setattr(qdrant_ops, "_embed_sparse", lambda text: None)
    monkeypatch.setattr(qdrant_ops, "_endpoint_ready", lambda url: True)
    monkeypatch.setitem(sys.modules, "qdrant_ops", qdrant_ops)

    def corpus(rows):
        d = tmp_path / "inv"
        d.mkdir(exist_ok=True)
        with open(d / "findings.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"investigation_id": "inv", **r}) + "\n")
        monkeypatch.setattr(groom, "MEMORY_DIR", tmp_path)
        return tmp_path
    return corpus


# --- problem 1: a dry run is read-only ---------------------------------------

def test_index_dry_run_makes_no_mutating_call(live_like):
    live_like([{"id": A, "text": "alpha"}, {"id": B, "text": "beta"}])
    _RecordingClient.seed_points = [A]
    report = groom.pass_index()
    assert (report["status"], report["indexed"], report["missing"]) == ("ok", 1, 1)
    [client] = _RecordingClient.instances
    assert _writes(client) == []
    assert client.calls == ["scroll"]


def test_index_apply_twin_makes_the_setup_and_upsert_writes(live_like):
    live_like([{"id": A, "text": "alpha"}, {"id": B, "text": "beta"}])
    _RecordingClient.seed_points = [A]
    report = groom.pass_index(apply=True)
    assert (report["status"], report["applied"], report["failed"]) == ("ok", 1, 0)
    [client] = _RecordingClient.instances
    assert _writes(client) == (["update_collection"] + ["create_payload_index"] * _PAYLOAD_INDEXES
                               + ["upsert"])


def test_dry_run_never_purges_even_with_a_retention_window(live_like, monkeypatch):
    # Read-only cannot purge, so a non-zero window is no reason to refuse a report.
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "30")
    live_like([{"id": A, "text": "alpha"}])
    report = groom.pass_index()
    assert (report["status"], report["missing"]) == ("ok", 1)
    [client] = _RecordingClient.instances
    assert _writes(client) == []
    assert "count" not in client.calls  # the purge counts before it deletes


def test_apply_with_a_retention_window_still_refuses_before_connecting(live_like, monkeypatch):
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "30")
    live_like([{"id": A, "text": "alpha"}])
    report = groom.pass_index(apply=True)
    assert report["status"] == "refused"
    assert _RecordingClient.instances == []


def test_knn_tags_searches_through_the_readonly_connection(live_like, tmp_path, monkeypatch):
    rows = [{"id": f"t{i}", "text": f"tagged {i}", "tags": ["mqtt"]} for i in range(6)]
    rows.append({"id": "u", "text": "untagged about mqtt"})
    live_like(rows)
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "30")
    _RecordingClient.neighbours = [{"id": "t1", "tags": ["mqtt"]}, {"id": "t2", "tags": ["mqtt"]}]
    report = groom.pass_knn_tags(memory_dir=tmp_path, groom_dir=tmp_path / "_groom")
    assert (report["status"], report["candidates"], report["proposed"]) == ("ok", 1, 1)
    [client] = _RecordingClient.instances
    assert client.calls == ["query_points"]
    assert _writes(client) == []


def test_recall_searches_through_the_readonly_connection(live_like, tmp_path, monkeypatch):
    live_like([{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}])
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "30")
    _RecordingClient.seed_points = ["a", "b"]
    _RecordingClient.neighbours = [{"id": "a"}]
    report = groom.pass_recall(sample=2, paraphrase=False, rerank=False,
                               memory_dir=tmp_path, groom_dir=tmp_path / "_groom")
    assert (report["status"], report["indexed_with_text"], report["search_errors"]) == ("ok", 2, 0)
    assert report["identity"]["recall_at_1"] == 0.5
    [client] = _RecordingClient.instances
    assert client.calls == ["scroll", "query_points", "query_points"]
    assert _writes(client) == []


# --- problem 2: the backlog drains in bounded runs ---------------------------

def _rows(n, newest_last=True):
    # created_at_ts rises with i, so input order is oldest first
    return [{"id": _uid(i), "text": f"finding {i}", "created_at_ts": 1_700_000_000 + i}
            for i in range(n)]


def test_apply_is_capped_by_default_and_reports_the_backlog(live_like, monkeypatch):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 3)
    live_like(_rows(5))
    report = groom.pass_index(apply=True)
    assert (report["applied"], report["cap"], report["backlog"]) == (3, 3, 2)
    [client] = _RecordingClient.instances
    assert _writes(client).count("upsert") == 3


def test_an_uncapped_backlog_twin_applies_everything(live_like, monkeypatch):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 10)
    live_like(_rows(5))
    report = groom.pass_index(apply=True)
    assert (report["applied"], report["cap"], report["backlog"]) == (5, 10, 0)


def test_capped_apply_restores_the_newest_findings_first(live_like, monkeypatch):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 2)
    live_like(_rows(5))
    upserted = []
    real = qdrant_ops._qdrant_upsert
    monkeypatch.setattr(qdrant_ops, "_qdrant_upsert",
                        lambda pid, text, payload: upserted.append(pid) or real(pid, text, payload))
    groom.pass_index(apply=True)
    assert upserted == [_uid(4), _uid(3)]


def test_an_explicit_limit_overrides_the_cap(live_like, monkeypatch):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 2)
    live_like(_rows(5))
    report = groom.pass_index(apply=True, limit=4)
    assert (report["applied"], report["cap"], report["backlog"]) == (4, 4, 1)


def test_dry_run_says_what_the_next_apply_would_do(live_like, monkeypatch):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 3)
    live_like(_rows(5))
    report = groom.pass_index()
    assert (report["missing"], report["would_apply"], report["cap"]) == (5, 3, 3)
    [client] = _RecordingClient.instances
    assert _writes(client) == []


def test_the_cap_is_logged_when_it_holds_back_findings(live_like, monkeypatch, caplog):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 3)
    live_like(_rows(5))
    with caplog.at_level("WARNING", logger="loci-groom"):
        groom.pass_index(apply=True)
    assert [r.getMessage() for r in caplog.records if r.name == "loci-groom"] == [
        "index: 5 missing, applying 3 this run (cap 3, LOCI_GROOM_INDEX_MAX); 2 left for later runs"]


def test_nothing_is_logged_when_the_cap_holds_nothing_back(live_like, monkeypatch, caplog):
    monkeypatch.setattr(groom, "INDEX_MAX_PER_RUN", 5)
    live_like(_rows(5))
    with caplog.at_level("WARNING", logger="loci-groom"):
        groom.pass_index(apply=True)
    assert [r.getMessage() for r in caplog.records if r.name == "loci-groom"] == []


def test_index_counts_points_that_belong_to_no_local_finding(live_like):
    # The collection is shared: points from other hosts' investigations must not
    # read as coverage of this corpus.
    live_like([{"id": A, "text": "alpha"}, {"id": B, "text": "beta"}])
    _RecordingClient.seed_points = [A, X1, X2]
    report = groom.pass_index()
    assert (report["indexed"], report["indexed_eligible"], report["foreign_points"]) == (3, 1, 2)
    assert report["coverage"] == 0.5


def test_a_fully_local_index_has_no_foreign_points(live_like):
    live_like([{"id": A, "text": "alpha"}, {"id": B, "text": "beta"}])
    _RecordingClient.seed_points = [A, B]
    report = groom.pass_index()
    assert (report["indexed"], report["indexed_eligible"], report["foreign_points"]) == (2, 2, 0)


# --- ids Qdrant cannot take as point ids -------------------------------------
# Live, one finding carries the id `browser-analysis-icepick-20261029`. Qdrant
# accepts only UUIDs and unsigned ints, so every apply that reached it reported
# failed=1 and degraded, for ever.

def test_an_unindexable_id_is_skipped_and_listed_not_failed(live_like, monkeypatch):
    live_like([{"id": A, "text": "alpha"}, {"id": "browser-analysis-x", "text": "beta"}])
    upserted = []
    real = qdrant_ops._qdrant_upsert
    monkeypatch.setattr(qdrant_ops, "_qdrant_upsert",
                        lambda pid, text, payload: upserted.append(pid) or real(pid, text, payload))
    report = groom.pass_index(apply=True)
    assert (report["status"], report["applied"], report["failed"]) == ("ok", 1, 0)
    assert (report["unindexable"], report["unindexable_ids"]) == (1, ["browser-analysis-x"])
    assert report["missing"] == 1
    assert upserted == [A]


def test_with_only_indexable_ids_nothing_is_listed_unindexable(live_like):
    live_like([{"id": A, "text": "alpha"}, {"id": B, "text": "beta"}])
    report = groom.pass_index(apply=True)
    assert (report["status"], report["applied"], report["failed"]) == ("ok", 2, 0)
    assert (report["unindexable"], report["unindexable_ids"]) == (0, [])


def test_a_dry_run_reports_unindexable_ids_apart_from_missing(live_like):
    live_like([{"id": A, "text": "alpha"}, {"id": "17", "text": "uint id"},
               {"id": "not-a-uuid", "text": "beta"}])
    report = groom.pass_index()
    assert (report["missing"], report["would_apply"], report["coverage"]) == (2, 2, 0.0)
    assert (report["unindexable"], report["unindexable_ids"]) == (1, ["not-a-uuid"])


def test_the_unindexable_list_is_capped_but_the_count_is_not(live_like, monkeypatch):
    monkeypatch.setattr(groom, "UNINDEXABLE_LIST_MAX", 2)
    live_like([{"id": f"bad-{i}", "text": f"t{i}"} for i in range(3)])
    report = groom.pass_index()
    assert (report["unindexable"], report["unindexable_ids"]) == (3, ["bad-0", "bad-1"])
