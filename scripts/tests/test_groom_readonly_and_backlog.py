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
import os
import time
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
        # The collection qdrant_ops is configured for already exists. Its name
        # comes from QDRANT_COLLECTION_PREFIX, which the hermetic harness pins
        # to a test-only name, so it is read rather than spelled here.
        return types.SimpleNamespace(
            collections=[types.SimpleNamespace(name=qdrant_ops.QDRANT_COLLECTION_PREFIX)])

    def get_aliases(self):  # called by qdrant_ops through the patched QdrantClient
        self._rec("get_aliases")
        return types.SimpleNamespace(aliases=[])

    _ = get_aliases  # vulture: reached only via qdrant_ops, which it does not trace into tests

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
    qdrant_client = pytest.importorskip("qdrant_client")
    _RecordingClient.instances = []
    _RecordingClient.seed_points = []
    _RecordingClient.neighbours = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", _RecordingClient)
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.invalid:6333")
    monkeypatch.setenv("LOCI_QDRANT_RETENTION_DAYS", "0")
    monkeypatch.setattr(qdrant_ops, "_qdrant_client", None)
    monkeypatch.setattr(qdrant_ops, "_qdrant_failed_at", None)
    monkeypatch.setattr(qdrant_ops, "_embed", lambda text, **_kw: [0.25] * 4)
    monkeypatch.setattr(qdrant_ops, "_embed_sparse", lambda text: None)
    monkeypatch.setattr(qdrant_ops, "_endpoint_ready", lambda url: True)
    monkeypatch.setitem(sys.modules, "qdrant_ops", qdrant_ops)

    def corpus(rows):
        d = tmp_path / "inv"
        d.mkdir(exist_ok=True)
        with open(d / "findings.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"investigation_id": "inv", **r}) + "\n")
        settled = time.time_ns() - 60 * 10**9  # out of the racy window: no settle wait
        os.utime(d / "findings.jsonl", ns=(settled, settled))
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

def _rows(n):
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
    # A digit-string id is unindexable too: Qdrant takes ints, not "17".
    live_like([{"id": A, "text": "alpha"}, {"id": B.upper(), "text": "upper-case uuid"},
               {"id": "17", "text": "digit string"}, {"id": "not-a-uuid", "text": "beta"}])
    report = groom.pass_index()
    assert (report["missing"], report["would_apply"], report["coverage"]) == (2, 2, 0.0)
    assert (report["unindexable"], report["unindexable_ids"]) == (2, ["17", "not-a-uuid"])


def test_the_unindexable_list_is_capped_but_the_count_is_not(live_like, monkeypatch):
    monkeypatch.setattr(groom, "UNINDEXABLE_LIST_MAX", 2)
    live_like([{"id": f"bad-{i}", "text": f"t{i}"} for i in range(3)])
    report = groom.pass_index()
    assert (report["unindexable"], report["unindexable_ids"]) == (3, ["bad-0", "bad-1"])


# --- review of #568: point-id rule, id normalisation, --limit, order, lock spans ----

@pytest.mark.parametrize("pid", [
    "00000000-0000-4000-8000-000000000001",
    "00000000-0000-4000-8000-00000000000A".upper(),
    "{00000000-0000-4000-8000-000000000001}",
    "urn:uuid:00000000-0000-4000-8000-000000000001",
    "00000000000040008000000000000001",
    "12345678-1234-1234-1234-123456789abc",  # twin of the misplaced-hyphen reject below
    0,
    2**64 - 1,
])
def test_valid_point_id_accepts_what_qdrant_takes(pid):
    assert qdrant_ops._valid_point_id(pid) is True


@pytest.mark.parametrize("pid", [
    "123",            # _qdrant_upsert sends str ids; Qdrant rejects a digit string
    "\u0661\u0662",   # Arabic-Indic digits pass str.isdigit()
    "\u00b2",         # superscript two passes str.isdigit()
    "browser-analysis-icepick-20261029",
    "",
    # uuid.UUID drops every hyphen before parsing; Qdrant wants 8-4-4-4-12 or 32 hex.
    "12345678-1234-1234-1234-1234-56789abc",
    "1234567812341234-1234-123456789abc",
    "{12345678123412341234123456789abc}",
    "uuid:12345678-1234-1234-1234-123456789abc",
    -1,
    2**64,
    True,
    None,
    1.0,
])
def test_valid_point_id_rejects_what_qdrant_rejects(pid):
    assert qdrant_ops._valid_point_id(pid) is False


def test_an_upper_case_uuid_on_disk_matches_its_canonical_point(live_like):
    live_like([{"id": A.upper(), "text": "alpha"}, {"id": "{" + B + "}", "text": "beta"}])
    _RecordingClient.seed_points = [A, B]  # scroll returns the canonical form
    report = groom.pass_index()
    assert (report["missing"], report["indexed_eligible"], report["foreign_points"]) == (0, 2, 0)


def test_a_differently_cased_uuid_that_is_not_indexed_stays_missing(live_like):
    live_like([{"id": A.upper(), "text": "alpha"}, {"id": "{" + B + "}", "text": "beta"}])
    _RecordingClient.seed_points = [A, X1]
    report = groom.pass_index()
    assert (report["missing"], report["indexed_eligible"], report["foreign_points"]) == (1, 1, 1)
    assert report["sample_missing"] == ["{" + B + "}"]


@pytest.mark.parametrize("bad", [0, -5])
def test_a_non_positive_limit_is_rejected(live_like, bad):
    live_like(_rows(3))
    with pytest.raises(ValueError, match=r"--limit must be a positive integer, got " + str(bad)):
        groom.pass_index(apply=True, limit=bad)
    assert _RecordingClient.instances == []


def test_a_non_positive_limit_is_rejected_on_the_command_line(live_like, monkeypatch, capsys):
    monkeypatch.setattr(groom, "load_env", lambda: {})
    live_like(_rows(3))
    with pytest.raises(SystemExit) as exc:
        groom.main(["index", "--apply", "--limit", "-5"])
    assert exc.value.code == 2
    assert "--limit must be a positive integer, got -5" in capsys.readouterr().err
    assert _RecordingClient.instances == []


def test_a_positive_limit_twin_applies_that_many(live_like, monkeypatch, capsys):
    monkeypatch.setattr(groom, "load_env", lambda: {})
    live_like(_rows(3))
    assert groom.main(["index", "--apply", "--limit", "1", "--json"]) == 0
    [report] = json.loads(capsys.readouterr().out)
    assert (report["applied"], report["cap"], report["backlog"]) == (1, 1, 2)


def test_dry_run_samples_missing_newest_first(live_like):
    live_like(_rows(7))
    report = groom.pass_index()
    assert report["sample_missing"] == [_uid(6), _uid(5), _uid(4), _uid(3), _uid(2)]


def test_dry_run_samples_untimestamped_findings_in_file_order(live_like):
    live_like([{"id": _uid(i), "text": f"t{i}"} for i in range(3)])
    report = groom.pass_index()
    assert report["sample_missing"] == [_uid(0), _uid(1), _uid(2)]


def test_the_summary_line_names_unindexable_beside_coverage(live_like, monkeypatch, capsys):
    monkeypatch.setattr(groom, "load_env", lambda: {})
    live_like([{"id": A, "text": "alpha"}, {"id": "bad-id", "text": "beta"}])
    groom.main(["index"])
    line = capsys.readouterr().out.strip()
    assert " unindexable=1 " in line and " coverage=0.0 " in line


def test_the_summary_line_twin_shows_zero_unindexable(live_like, monkeypatch, capsys):
    monkeypatch.setattr(groom, "load_env", lambda: {})
    live_like([{"id": A, "text": "alpha"}])
    groom.main(["index"])
    line = capsys.readouterr().out.strip()
    assert " unindexable=0 " in line and " coverage=0.0 " in line


# Lock spans. Store calls give up on the investigation lock after 1.5 s, and a log
# written within the racy window is re-parsed on every lookup, so a check on a
# just-written investigation must not parse it under the lock.

class _Clock:
    """groom's clock: sleep advances it, so the racy window passes deterministically."""

    def __init__(self, now_ns):
        self.now = now_ns
        self.slept = []

    def time_ns(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += int(s * 1e9)


def _lock_spans(monkeypatch, root):
    """Record every parse with whether groom holds an investigation lock at that moment."""
    held = []
    parses = []
    real_lock = groom._investigation_lock

    import contextlib

    @contextlib.contextmanager
    def lock(inv_dir):
        with real_lock(inv_dir):
            held.append(inv_dir.name)
            try:
                yield
            finally:
                held.pop()

    monkeypatch.setattr(groom, "_investigation_lock", lock)
    for name in ("_parse_findings_file", "_parse_retractions_file"):
        real = getattr(groom, name)

        def wrapper(path, _real=real):
            parses.append((path.parent.name, path.name, bool(held)))
            return _real(path)
        monkeypatch.setattr(groom, name, wrapper)
    return parses


def _write_inv(root, name, rows, mtime_ns):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "findings.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps({"investigation_id": name, **r}) + "\n")
    os.utime(d / "findings.jsonl", ns=(mtime_ns, mtime_ns))


def test_a_just_written_investigation_is_never_parsed_under_the_lock(live_like, monkeypatch, tmp_path):
    live_like([])
    clock = _Clock(time.time_ns())
    monkeypatch.setattr(groom, "time", clock)
    _write_inv(tmp_path, "inv", [{"id": _uid(i), "text": f"t{i}", "created_at_ts": i} for i in range(3)],
               clock.now)  # written "now": racy for the whole window
    parses = _lock_spans(monkeypatch, tmp_path)
    report = groom.pass_index(apply=True)
    assert (report["applied"], report["failed"]) == (3, 0)
    assert [p for p in parses if p[2]] == []
    assert clock.slept == [(groom._RACY_WINDOW_NS + 1) / 1e9]


def test_a_write_between_refresh_and_lock_costs_exactly_one_locked_parse(live_like, monkeypatch, tmp_path):
    # Twin: the recorder does see a parse under the lock when one happens.
    live_like([])
    clock = _Clock(time.time_ns())
    monkeypatch.setattr(groom, "time", clock)
    _write_inv(tmp_path, "inv", [{"id": A, "text": "alpha"}], clock.now - 60 * 10**9)  # settled
    parses = _lock_spans(monkeypatch, tmp_path)
    real_lock = groom._investigation_lock
    import contextlib
    landed = []

    @contextlib.contextmanager
    def writer_then_lock(inv_dir):
        if not landed:  # a store lands just before the first locked check
            landed.append(1)
            with open(inv_dir / "findings.jsonl", "a") as fh:
                fh.write(json.dumps({"id": B, "text": "stored now"}) + "\n")
            os.utime(inv_dir / "findings.jsonl", ns=(clock.now, clock.now))
        with real_lock(inv_dir):
            yield

    monkeypatch.setattr(groom, "_investigation_lock", writer_then_lock)
    report = groom.pass_index(apply=True)
    assert (report["applied"], report["failed"]) == (1, 0)
    assert [p for p in parses if p[2]] == [("inv", "findings.jsonl", True)]


def test_a_racy_investigation_is_requeued_behind_settled_ones(live_like, monkeypatch, tmp_path):
    live_like([])
    clock = _Clock(time.time_ns())
    monkeypatch.setattr(groom, "time", clock)
    _write_inv(tmp_path, "busy", [{"id": A, "text": "newest, just written", "created_at_ts": 20}], clock.now)
    _write_inv(tmp_path, "quiet", [{"id": B, "text": "older, settled", "created_at_ts": 10}],
               clock.now - 60 * 10**9)
    upserted = []
    real = qdrant_ops._qdrant_upsert
    monkeypatch.setattr(qdrant_ops, "_qdrant_upsert",
                        lambda pid, text, payload: upserted.append(pid) or real(pid, text, payload))
    report = groom.pass_index(apply=True)
    assert upserted == [B, A]
    assert report["applied"] == 2


def test_with_nothing_racy_the_batch_keeps_newest_first(live_like, monkeypatch, tmp_path):
    live_like([])
    clock = _Clock(time.time_ns())
    monkeypatch.setattr(groom, "time", clock)
    _write_inv(tmp_path, "busy", [{"id": A, "text": "newest", "created_at_ts": 20}], clock.now - 60 * 10**9)
    _write_inv(tmp_path, "quiet", [{"id": B, "text": "older", "created_at_ts": 10}], clock.now - 60 * 10**9)
    upserted = []
    real = qdrant_ops._qdrant_upsert
    monkeypatch.setattr(qdrant_ops, "_qdrant_upsert",
                        lambda pid, text, payload: upserted.append(pid) or real(pid, text, payload))
    groom.pass_index(apply=True)
    assert upserted == [A, B]
    assert clock.slept == []
