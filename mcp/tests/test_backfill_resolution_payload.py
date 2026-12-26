"""scripts/backfill_resolution_payload.py against qdrant_client's ``:memory:`` engine."""
from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import backends
import qdrant_ops

REPO = Path(__file__).resolve().parents[2]
COL = "backfill_test"
TS = "2026-02-01T00:00:00+00:00"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "_backfill_resolution_payload", REPO / "scripts" / "backfill_resolution_payload.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


backfill = _load_script()


def _uid(label):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, label))


class Recorder:
    """The real client, with every call that could change the collection written down."""

    WRITES = ("set_payload", "delete_payload", "overwrite_payload", "clear_payload", "delete",
              "upsert", "update_collection", "create_collection", "delete_collection",
              "create_payload_index", "batch_update_points")

    def __init__(self, client):
        self.client = client
        self.writes: list[tuple[str, dict]] = []
        self.fail_on_write: int | None = None

    def __getattr__(self, name):
        real = getattr(self.client, name)
        if name not in self.WRITES:
            return real

        def _call(*args, **kwargs):
            self.writes.append((name, kwargs))
            if len(self.writes) == self.fail_on_write:
                raise RuntimeError("write refused")
            return real(*args, **kwargs)

        return _call


# label -> payload already on the point
POINTS = {
    "sup-stale": {"text": "a", "resolution": "open"},
    "sup-flagged": {"resolution": "superseded"},
    "ret-stale": {"text": "c"},
    "ret-flagged": {"retracted": True, "retracted_at": "earlier"},
    "open": {"text": "e"},
    "reopened": {"text": "f"},
}


@pytest.fixture
def index():
    client = QdrantClient(location=":memory:")
    client.create_collection(COL, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    client.upsert(COL, points=[PointStruct(id=_uid(label), vector=[1.0, 0.0], payload=payload)
                               for label, payload in POINTS.items()])
    return Recorder(client)


@pytest.fixture
def memory(tmp_path):
    inv = tmp_path / "memory-sessions" / "inv-a"
    inv.mkdir(parents=True)

    def _jsonl(name, rows):
        (inv / name).write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")

    labels = [*POINTS, "sup-nopoint"]
    _jsonl("findings.jsonl", [{"id": _uid(x), "text": x} for x in labels] + [{"id": "not-a-uuid"}])
    _jsonl("retractions.jsonl", [{"finding_id": _uid(x), "active": True, "ts": TS}
                                 for x in ("ret-stale", "ret-flagged")])
    _jsonl("finding_updates.jsonl", [
        {"record_type": "resolution", "finding_id": fid, "resolution": res}
        for fid, res in [(_uid("sup-stale"), "superseded"), (_uid("sup-flagged"), "superseded"),
                         (_uid("sup-nopoint"), "superseded"), ("not-a-uuid", "superseded"),
                         (_uid("reopened"), "superseded"), (_uid("reopened"), "open")]])
    return inv.parent


def _payloads(index):
    points = index.client.retrieve(COL, ids=[_uid(x) for x in POINTS], with_payload=True)
    by_id = {str(p.id): p.payload for p in points}
    return {label: by_id[_uid(label)] for label in POINTS}


def _run(capsys, index, *argv):
    code = backfill.main(["--collection", COL, *argv], client=index)
    out = capsys.readouterr().out
    return code, (json.loads(out) if out else None)


def _apply(capsys, index, memory, tmp_path):
    return _run(capsys, index, "--memory-dir", str(memory), "--apply",
                "--journal", str(tmp_path / "journal.jsonl"))


BEFORE = {"retracted": {"listed": 2, "present": 2, "flagged": 1, "stale": 1},
          "superseded": {"listed": 3, "present": 2, "flagged": 1, "stale": 1}}
AFTER = {"retracted": {"listed": 2, "present": 2, "flagged": 2, "stale": 0},
         "superseded": {"listed": 3, "present": 2, "flagged": 2, "stale": 0}}


def test_a_dry_run_reports_and_writes_nothing(capsys, index, memory, tmp_path):
    code, report = _run(capsys, index, "--memory-dir", str(memory))

    assert code == 0
    assert (report["mode"], report["before"], report["stale_points"]) == ("dry_run", BEFORE, 2)
    assert index.writes == []
    assert _payloads(index) == POINTS
    assert [p.name for p in tmp_path.iterdir()] == ["memory-sessions"]


def test_apply_writes_exactly_the_stale_points(capsys, index, memory, tmp_path, monkeypatch):
    server_path_calls = []
    monkeypatch.setattr(qdrant_ops, "_get_qdrant", lambda: server_path_calls.append(1) or (None, None))

    code, report = _apply(capsys, index, memory, tmp_path)

    assert code == 0
    assert (report["before"], report["after"], report["changed"], report["failed"]) == (BEFORE, AFTER, 2, 0)
    expected = {
        _uid("sup-stale"): {"resolution": "superseded"},
        _uid("ret-stale"): {"retracted": True, "retracted_at": TS},
    }
    assert [name for name, _ in index.writes] == ["set_payload", "set_payload"]
    assert {kw["points"][0]: kw["payload"] for _, kw in index.writes} == expected
    assert _payloads(index) == {**POINTS,
                                "sup-stale": {"text": "a", "resolution": "superseded"},
                                "ret-stale": {"text": "c", "retracted": True, "retracted_at": TS}}
    journal = [json.loads(x) for x in (tmp_path / "journal.jsonl").read_text("utf-8").splitlines()]
    assert {r["id"]: (r["set"], r["previous"], r["collection"]) for r in journal} == {
        _uid("sup-stale"): (expected[_uid("sup-stale")], {"resolution": "open"}, COL),
        _uid("ret-stale"): (expected[_uid("ret-stale")], {}, COL),
    }
    assert server_path_calls == []


def test_a_second_apply_writes_nothing(capsys, index, memory, tmp_path):
    _apply(capsys, index, memory, tmp_path)
    journal = (tmp_path / "journal.jsonl").read_text("utf-8")
    index.writes.clear()

    code, report = _apply(capsys, index, memory, tmp_path)

    assert (code, report["changed"], report["stale_points"]) == (0, 0, 0)
    assert index.writes == []
    assert (tmp_path / "journal.jsonl").read_text("utf-8") == journal


def test_undo_removes_exactly_what_apply_added(capsys, index, memory, tmp_path):
    _apply(capsys, index, memory, tmp_path)
    index.writes.clear()

    code, report = _run(capsys, index, "--undo", str(tmp_path / "journal.jsonl"))

    assert code == 0
    assert report == {"mode": "undo", "records": 2, "undone": 2, "changed_since": 0, "missing": 0}
    assert _payloads(index) == POINTS
    deleted = [(kw["points"], kw["keys"]) for name, kw in index.writes if name == "delete_payload"]
    assert deleted == [([_uid("ret-stale")], ["retracted", "retracted_at"])]
    assert {name for name, _ in index.writes} == {"delete_payload", "set_payload"}


def test_undo_leaves_a_point_that_was_changed_since(capsys, index, memory, tmp_path):
    _apply(capsys, index, memory, tmp_path)
    index.client.set_payload(COL, payload={"retracted_at": "retracted again"}, points=[_uid("ret-stale")])

    code, report = _run(capsys, index, "--undo", str(tmp_path / "journal.jsonl"))

    assert (code, report["undone"], report["changed_since"]) == (0, 1, 1)
    assert _payloads(index) == {**POINTS, "ret-stale": {"text": "c", "retracted": True,
                                                        "retracted_at": "retracted again"}}


def test_a_failed_write_stops_the_run_and_stays_undoable(capsys, index, memory, tmp_path):
    index.fail_on_write = 2

    code, report = _apply(capsys, index, memory, tmp_path)

    assert (code, report["changed"], report["failed"]) == (1, 1, 1)
    index.fail_on_write = None
    code, undone = _run(capsys, index, "--undo", str(tmp_path / "journal.jsonl"))
    assert (code, undone["records"], undone["undone"], undone["changed_since"]) == (0, 2, 1, 1)
    assert _payloads(index) == POINTS


def test_an_unreadable_memory_dir_writes_nothing(capsys, index, tmp_path):
    code, report = _run(capsys, index, "--memory-dir", str(tmp_path / "absent"), "--apply",
                        "--journal", str(tmp_path / "journal.jsonl"))

    assert (code, report) == (2, None)
    assert index.writes == []
    assert not (tmp_path / "journal.jsonl").exists()


def test_an_index_that_cannot_be_read_exits_2(capsys, index, memory, tmp_path):
    code = backfill.main(["--collection", "no-such-collection", "--memory-dir", str(memory), "--apply",
                          "--journal", str(tmp_path / "journal.jsonl")], client=index)

    assert code == 2
    assert "cannot read points from 'no-such-collection'" in capsys.readouterr().err
    assert index.writes == []


def test_without_a_qdrant_url_it_exits_2(capsys, memory, monkeypatch):
    loaded = []
    monkeypatch.setattr(backends, "load_env", lambda *a: loaded.append(1) or {})
    monkeypatch.delenv("QDRANT_URL", raising=False)

    assert backfill.main(["--memory-dir", str(memory)]) == 2

    assert loaded == [1]
    assert "no Qdrant URL" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["--memory-dir", "m", "--apply"],
    ["--memory-dir", "m", "--journal", "j"],
    ["--undo", "j", "--apply", "--journal", "k"],
    [],
])
def test_half_given_write_flags_are_refused(argv, index):
    with pytest.raises(SystemExit) as excinfo:
        backfill.main(argv, client=index)

    assert excinfo.value.code == 2
    assert index.writes == []
