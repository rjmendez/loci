"""Revocation stays true on the index and in server recall.

The store, the upsert, the resolve and the three search tools are real. Only their
dependencies are faked: the embedder returns a fixed vector, and Qdrant is either a
recording dict (writes) or qdrant_client's local ``:memory:`` engine (searches).
"""
from __future__ import annotations

import json
import sys
import threading
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import inv_store  # noqa: E402
import mnemo_ops  # noqa: E402
import qdrant_ops  # noqa: E402
import recall_filter  # noqa: E402
import revocation_list  # noqa: E402
import server  # noqa: E402

MAIN = server.QDRANT_COLLECTION_PREFIX


def _j(s: str) -> dict:
    return json.loads(s)


class FakeQdrant:
    """Records writes and keeps the resulting payloads, like the server would."""

    def __init__(self):
        self.points: dict[str, dict] = {}
        self.set_payloads: list[dict] = []
        self.fail: Exception | None = None

    def upsert(self, col, points):
        for p in points:
            self.points[p.id] = dict(p.payload)

    def set_payload(self, collection_name, payload, points, wait):
        self.set_payloads.append({"collection_name": collection_name, "payload": dict(payload),
                                  "points": list(points), "wait": wait})
        if self.fail is not None:
            raise self.fail
        for pid in points:
            self.points.setdefault(pid, {}).update(payload)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def rebuilds(monkeypatch):
    """The server's rebuilder on an injected clock, with no thread: tests run it by hand."""
    clock, spawned = Clock(), []
    monkeypatch.setattr(revocation_list, "_rebuilder", revocation_list.DebouncedRebuild(
        clock=clock, sleep=clock.sleep, spawn=spawned.append))
    return clock, spawned


@pytest.fixture
def store(tmp_path, monkeypatch, rebuilds):
    mem = tmp_path / "mem"
    mem.mkdir()
    monkeypatch.setattr(server, "MEMORY_DIR", mem)
    monkeypatch.setenv("LOCI_CODE_ROOT", str(tmp_path / "code"))
    monkeypatch.setenv("LOCI_RAG_EXPAND", "0")
    for var in ("QDRANT_URL", "LOCI_UPSERT_OVERLAY", "LOCI_RECALL_EXCLUDE_SOURCES", "LOCI_SLOW_NEUROMOD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(inv_store, "_STORE_LOCK_TIMEOUT_S", 0.5)
    inv_store._manifest_cache.clear()
    server._session_hints.clear()
    no = lambda *a, **k: None  # noqa: E731
    no_mnemo = lambda: (None, None)  # noqa: E731
    for name, value in {
        "_mnemo_remember": lambda *a, **k: False,
        "_mnemo_recall": lambda *a, **k: [],
        "_get_mnemo_funcs": no_mnemo,
        "_event_log_append": no,
        "_mirror_finding_to_ladybug": no,
        "_autolink_finding_to_ladybug": no,
        "_retract_quarantine_verdict": lambda *a, **k: False,
        "_forget_finding_verdicts": lambda *a, **k: 0,
        "_semantic_neighbor_ids": lambda *a, **k: [],
        "_get_cross_encoder": no,
    }.items():
        monkeypatch.setattr(server, name, value, raising=False)
    monkeypatch.setattr(mnemo_ops, "_get_mnemo_funcs", no_mnemo)
    monkeypatch.setattr(qdrant_ops, "_get_cross_encoder", no)
    monkeypatch.setattr(qdrant_ops, "_embed", lambda text, use_cache=True: [1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(qdrant_ops, "_embed_sparse", no)
    yield mem
    inv_store._manifest_cache.clear()
    server._session_hints.clear()


def _use_client(monkeypatch, client):
    conn = (client, MAIN) if client is not None else (None, None)
    monkeypatch.setattr(server, "_get_qdrant", lambda: conn)
    monkeypatch.setattr(qdrant_ops, "_get_qdrant", lambda: conn)


@pytest.fixture
def qdrant(store, monkeypatch):
    fake = FakeQdrant()
    _use_client(monkeypatch, fake)
    return fake


def _start(inv):
    assert _j(server.investigation_start(investigation_id=inv, title="revocation")).get("status") == "created"
    return inv


def _store(inv, text, ftype="procedure", **kw):
    r = _j(server.investigation_store(inv, ftype, text, "unit-test", **kw))
    assert r.get("stored"), r
    return r["finding_id"]


def _resolve(inv, fid, resolution="superseded"):
    r = _j(server.finding_resolve(inv, fid, resolution))
    assert r.get("resolved") is True, r
    return r


def _retract(inv, fid):
    r = _j(server.memory_retract(inv, fid, reason="hallucination", dry_run=False, scope_semantic=False))
    assert r.get("applied") is True, r


def _attempt(inv, fid):
    assert _j(server.procedure_attempt(inv, fid, True))["attempt_count"] >= 1


def _last_retraction_ts(mem, inv, fid):
    rows = [json.loads(line) for line in (mem / inv / "retractions.jsonl").read_text("utf-8").splitlines()]
    return [r["ts"] for r in rows if r["finding_id"] == fid][-1]


# ── the upsert overlay ──────────────────────────────────────────────────────

def test_reupsert_of_a_superseded_finding_keeps_the_resolution(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _resolve(inv, fid)
    del qdrant.points[fid]["resolution"]      # only the upsert may put it back

    _attempt(inv, fid)

    assert qdrant.points[fid]["resolution"] == "superseded"
    assert qdrant.points[fid]["procedure_meta"]["attempt_count"] == 1     # it was a real re-upsert


def test_reupsert_of_a_retracted_finding_keeps_the_flag_and_its_time(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _retract(inv, fid)

    _attempt(inv, fid)

    assert qdrant.points[fid]["retracted"] is True
    assert qdrant.points[fid]["retracted_at"] == _last_retraction_ts(store, inv, fid)


def test_an_open_finding_gains_neither_key(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")

    _attempt(inv, fid)

    point = qdrant.points[fid]
    assert point["procedure_meta"]["attempt_count"] == 1
    assert "retracted" not in point and "retracted_at" not in point
    assert point.get("resolution", "open") == "open"


def test_a_reopened_finding_overwrites_a_stale_superseded(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _resolve(inv, fid)
    _resolve(inv, fid, "open")
    payload = {"id": fid, "investigation_id": inv, "resolution": "superseded"}

    assert qdrant_ops._qdrant_upsert(fid, "t", payload) is True

    assert qdrant.points[fid]["resolution"] == "open"


def test_a_restored_finding_upserts_without_the_retracted_flag(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _retract(inv, fid)
    assert _j(server.memory_restore(inv, finding_id=fid))["restored"] is True

    stale = {"id": fid, "investigation_id": inv, "retracted": True, "retracted_at": "old", "text": "t"}
    assert qdrant_ops._qdrant_upsert(fid, "t", stale) is True

    assert qdrant.points[fid] == {"id": fid, "investigation_id": inv, "text": "t", "sparse": False}
    assert stale["retracted"] is True          # the caller's dict is not edited


def test_a_flag_the_logs_say_nothing_about_is_left_alone(store, qdrant):
    inv = _start("case")
    fid = str(uuid.uuid4())
    payload = {"id": fid, "investigation_id": inv, "retracted": True, "resolution": "superseded"}

    assert qdrant_ops._qdrant_upsert(fid, "t", payload) is True

    assert qdrant.points[fid] == {**payload, "sparse": False}


@pytest.mark.parametrize("setting, expected", [("0", None), ("1", "superseded")])
def test_the_overlay_can_be_switched_off(store, qdrant, monkeypatch, setting, expected):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _resolve(inv, fid)
    monkeypatch.setenv("LOCI_UPSERT_OVERLAY", setting)
    payload = {"id": fid, "investigation_id": inv}

    assert qdrant_ops._qdrant_upsert(fid, "t", payload) is True

    assert qdrant.points[fid].get("resolution") == expected


def test_an_unknown_investigation_is_not_created_by_an_upsert(store, qdrant):
    fid = str(uuid.uuid4())

    assert qdrant_ops._qdrant_upsert(fid, "t", {"id": fid, "investigation_id": "ghost"}) is True

    assert qdrant.points[fid] == {"id": fid, "investigation_id": "ghost", "sparse": False}
    assert not (store / "ghost").exists()


def test_the_overlay_works_in_a_script_that_registered_no_store(store, qdrant, monkeypatch):
    inv = _start("case")
    fid = _store(inv, "restart the relay before flashing")
    _resolve(inv, fid)
    monkeypatch.setattr(inv_store, "_get_memory_dir", None)
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(store))

    assert qdrant_ops._qdrant_upsert(fid, "t", {"id": fid, "investigation_id": inv}) is True

    assert qdrant.points[fid]["resolution"] == "superseded"


def test_an_overlay_error_is_logged_and_the_finding_is_still_indexed(store, qdrant, monkeypatch, caplog):
    inv = _start("case")
    calls = []

    def _boom(path):
        calls.append(path.name)
        raise OSError("log unreadable")

    monkeypatch.setattr(recall_filter, "_final_resolutions", _boom)
    fid = str(uuid.uuid4())

    with caplog.at_level("WARNING", logger="loci-mcp"):
        assert qdrant_ops._qdrant_upsert(fid, "t", {"id": fid, "investigation_id": inv}) is True

    assert calls == ["case"]
    assert qdrant.points[fid]["investigation_id"] == "case"
    assert "overlay failed" in caplog.text


# ── finding_resolve mirrors onto the point ──────────────────────────────────

def _update_rows(mem, inv):
    return [json.loads(line) for line in (mem / inv / "finding_updates.jsonl").read_text("utf-8").splitlines()]


def test_finding_resolve_writes_exactly_one_payload_update(store, qdrant):
    inv = _start("case")
    fid = _store(inv, "the cache holds ten rows", ftype="observed")

    result = _resolve(inv, fid)

    ts = _update_rows(store, inv)[0]["ts"]
    assert result["index_payload"] == "ok"
    assert qdrant.set_payloads == [{"collection_name": MAIN, "points": [fid], "wait": True,
                                    "payload": {"resolution": "superseded", "resolved_at": ts}}]


@pytest.mark.parametrize("error, expected", [
    (RuntimeError("connection refused"), "failed"),
    (RuntimeError("Not found: No point with id 1 found"), "missing"),
])
def test_finding_resolve_still_resolves_when_the_index_write_fails(store, qdrant, error, expected):
    inv = _start("case")
    fid = _store(inv, "the cache holds ten rows", ftype="observed")
    qdrant.fail = error

    result = _resolve(inv, fid)

    assert result["index_payload"] == expected
    assert [(r["finding_id"], r["resolution"]) for r in _update_rows(store, inv)] == [(fid, "superseded")]


def test_finding_resolve_without_an_index_says_unavailable(store, monkeypatch):
    _use_client(monkeypatch, None)
    inv = _start("case")
    fid = _store(inv, "the cache holds ten rows", ftype="observed")

    assert _resolve(inv, fid)["index_payload"] == "unavailable"


# ── revoked.json rebuild ────────────────────────────────────────────────────

@pytest.fixture
def writes(monkeypatch, rebuilds):
    """Every build, with the clock time it ran at; the real builder still runs."""
    clock, _ = rebuilds
    calls, real = [], revocation_list.write

    def _record(memory_dir, now=None):
        calls.append((str(memory_dir), clock.now))
        return real(memory_dir, now)

    monkeypatch.setattr(revocation_list, "write", _record)
    return calls


def _listed(mem):
    return _j((mem.parent / "instrumentation" / "revoked.json").read_text("utf-8"))["ids"]


def test_three_resolves_within_five_seconds_build_once(store, qdrant, rebuilds, writes):
    clock, spawned = rebuilds
    inv = _start("case")
    fids = [_store(inv, f"finding number {n}", ftype="observed") for n in range(3)]
    for fid in fids:
        _resolve(inv, fid)
        clock.now += 1.0
    assert len(spawned) == 1
    assert writes == []                     # nothing is built on the tool's own thread

    spawned[0]()

    assert writes == [(str(store), 105.0)]
    assert _listed(store) == {fid: "s" for fid in fids}


def test_a_resolve_after_a_build_builds_again(store, qdrant, rebuilds, writes):
    clock, spawned = rebuilds
    inv = _start("case")
    first, second = (_store(inv, f"finding number {n}", ftype="observed") for n in range(2))
    _resolve(inv, first)
    spawned[0]()
    _resolve(inv, second)
    spawned[1]()

    assert [t for _, t in writes] == [105.0, 110.0]
    assert _listed(store) == {first: "s", second: "s"}


def test_retract_and_restore_each_rebuild_and_a_dry_run_does_not(store, qdrant, rebuilds, writes):
    _, spawned = rebuilds
    inv = _start("case")
    fid = _store(inv, "the cache holds ten rows", ftype="observed")

    assert _j(server.memory_retract(inv, fid, scope_semantic=False))["applied"] is False
    assert spawned == []

    _retract(inv, fid)
    spawned[0]()
    assert _listed(store) == {fid: "r"}

    assert _j(server.memory_restore(inv, finding_id=fid))["restored"] is True
    spawned[1]()
    assert _listed(store) == {}
    assert len(writes) == 2


def test_a_request_during_a_build_gets_its_own_build(tmp_path, monkeypatch):
    clock, spawned, calls = Clock(), [], []
    rebuilder = revocation_list.DebouncedRebuild(clock=clock, sleep=clock.sleep, spawn=spawned.append)

    def _write(memory_dir):
        calls.append(clock.now)
        if len(calls) == 1:
            rebuilder.request(tmp_path)

    monkeypatch.setattr(revocation_list, "write", _write)
    rebuilder.request(tmp_path)
    spawned[0]()

    assert calls == [105.0, 110.0]
    assert len(spawned) == 1


def test_a_failed_build_does_not_stop_the_next_one(tmp_path, monkeypatch, caplog):
    clock, spawned, calls = Clock(), [], []
    rebuilder = revocation_list.DebouncedRebuild(clock=clock, sleep=clock.sleep, spawn=spawned.append)

    def _write(memory_dir):
        calls.append(memory_dir)
        if len(calls) == 1:
            raise OSError("disk full")

    monkeypatch.setattr(revocation_list, "write", _write)
    with caplog.at_level("WARNING", logger="loci-mcp.revocation_list"):
        rebuilder.request(tmp_path)
        spawned[0]()
        rebuilder.request(tmp_path)
        spawned[1]()

    assert calls == [str(tmp_path), str(tmp_path)]
    assert "disk full" in caplog.text


def test_a_thread_that_will_not_start_does_not_wedge_the_rebuilder(tmp_path):
    attempts = []

    def _spawn(target):
        attempts.append(target)
        if len(attempts) == 1:
            raise RuntimeError("can't start new thread")

    rebuilder = revocation_list.DebouncedRebuild(spawn=_spawn)

    rebuilder.request(tmp_path)
    rebuilder.request(tmp_path)

    assert len(attempts) == 2


def test_the_default_rebuilder_writes_on_a_background_thread(tmp_path, monkeypatch):
    memory = tmp_path / "memory-sessions"
    memory.mkdir()
    done, threads, real = threading.Event(), [], revocation_list.write

    def _write(memory_dir):
        threads.append(threading.current_thread().name)
        real(memory_dir)
        done.set()

    monkeypatch.setattr(revocation_list, "write", _write)

    revocation_list.DebouncedRebuild(delay_s=0.01).request(memory)

    assert done.wait(20)
    assert threads == ["revocation-list-rebuild"]
    assert _listed(memory) == {}


# ── recall: superseded and self-reflection rows ─────────────────────────────

QUERY = "relay flashing order"


def _uid(label: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, label))


def _memory_index(monkeypatch, points, collections=(MAIN,)):
    """A real in-memory Qdrant. ``points`` is ``[(label, payload, collection)]``, best match first."""
    client = QdrantClient(location=":memory:")
    for col in collections:
        client.create_collection(col, vectors_config={"dense": VectorParams(size=4, distance=Distance.COSINE)})
    for rank, (label, payload, col) in enumerate(points):
        body = {"label": label, "text": f"{label} note about relay flashing order", **payload}
        client.upsert(col, points=[PointStruct(
            id=_uid(label), vector={"dense": [1.0, 0.05 * rank, 0.0, 0.0]}, payload=body)])
    _use_client(monkeypatch, client)
    return client


def _finding(label, inv="case", source="agent", **extra):
    return (label, {"id": _uid(label), "investigation_id": inv, "source": source, **extra}, MAIN)


def _llm(label, col=MAIN):
    """A gateway row: no id, no investigation."""
    return (label, {"investigation_id": "", "source": "litellm"}, col)


def _logs(mem, inv, findings, updates=()):
    path = mem / inv
    path.mkdir(exist_ok=True)
    (path / "findings.jsonl").write_text(
        "".join(json.dumps({"id": _uid(label), "text": label}) + "\n" for label in findings), "utf-8")
    (path / "finding_updates.jsonl").write_text("".join(json.dumps(
        {"record_type": "resolution", "finding_id": _uid(label), "resolution": res}) + "\n"
        for label, res in updates), "utf-8")


@pytest.fixture
def mixed(store, monkeypatch):
    """open, superseded (payload not flagged), reflection-loop and gateway rows."""
    _logs(store, "case", ["open", "sup"], [("sup", "superseded")])
    _logs(store, "loop-inv", ["refl"])
    _memory_index(monkeypatch, [
        _finding("open"), _finding("sup"),
        _finding("refl", inv="loop-inv", source="reflection_loop_tick"), _llm("llm"),
    ])
    return store


def _search(**kw):
    out = _j(server.investigation_search(QUERY, **kw))
    return ([r["label"] for r in out["results"]],
            out["excluded_superseded"], out["excluded_self_reflection"])


@pytest.mark.parametrize("kwargs, expected", [
    ({}, (["open"], 1, 2)),
    ({"include_superseded": True}, (["open", "sup"], 0, 2)),
    ({"include_self_reflection": True}, (["open", "refl", "llm"], 1, 0)),
    ({"include_superseded": True, "include_self_reflection": True}, (["open", "sup", "refl", "llm"], 0, 0)),
    ({"resolution": "superseded"}, (["sup"], 0, 2)),
    ({"investigation_id": "loop-inv"}, (["refl"], 0, 0)),
    ({"investigation_id": "case"}, (["open"], 1, 0)),
])
def test_investigation_search_exact_rows_per_flag(mixed, kwargs, expected):
    assert _search(**kwargs) == expected


@pytest.mark.parametrize("setting, expected", [
    ("", (["open", "refl", "llm"], 1, 0)),
    ("litellm", (["open", "refl"], 1, 1)),
    ("reflection_loop_tick", (["open", "llm"], 1, 1)),
])
def test_investigation_search_follows_the_configured_sources(mixed, monkeypatch, setting, expected):
    monkeypatch.setenv("LOCI_RECALL_EXCLUDE_SOURCES", setting)

    assert _search() == expected


def test_the_logs_overrule_a_payload_that_still_says_superseded(store, monkeypatch):
    _logs(store, "case", ["reopened", "gone"], [("reopened", "superseded"), ("reopened", "open")])
    _memory_index(monkeypatch, [
        _finding("reopened", resolution="superseded"),
        _finding("elsewhere", inv="other-host", resolution="superseded"),   # no local log: payload counts
        _finding("plain", inv="other-host"),
    ])

    assert _search() == (["reopened", "plain"], 1, 0)


def test_a_search_with_everything_excluded_says_so(store, monkeypatch):
    _logs(store, "case", ["sup"], [("sup", "superseded")])
    _memory_index(monkeypatch, [_finding("sup"), _llm("llm")])
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.invalid")
    monkeypatch.setattr(qdrant_ops, "_endpoint_ready", lambda url: True)

    out = _j(server.investigation_search(QUERY))

    assert (out["mode"], out["results"]) == ("all_excluded", [])
    assert (out["excluded_superseded"], out["excluded_self_reflection"]) == (1, 1)


def test_excluded_rows_do_not_shorten_an_investigation_search(store, monkeypatch):
    _memory_index(monkeypatch, [_llm("llm1"), _llm("llm2"), _finding("open1"), _finding("open2"),
                                _finding("open3")])

    assert _search(limit=2) == (["open1", "open2"], 0, 2)
    assert _search(limit=2, include_self_reflection=True) == (["llm1", "llm2"], 0, 0)


def _rag(**kw):
    out = _j(server.rag_context_search(QUERY, decay=False, **kw))
    assert out["mode"] == "rag_hybrid", out
    return [s["id"] for s in out["sources"]], out["excluded_self_reflection"]


def test_rag_context_search_drops_and_refills(store, monkeypatch):
    _memory_index(monkeypatch, [_llm("llm1"), _finding("refl", inv="loop-inv", source="reflection_loop_tick"),
                                _finding("open1"), _finding("open2"), _finding("open3")])

    assert _rag(limit=2) == ([_uid("open1"), _uid("open2")], 2)
    assert _rag(limit=2, include_self_reflection=True) == ([_uid("llm1"), _uid("refl")], 0)
    monkeypatch.setenv("LOCI_RECALL_EXCLUDE_SOURCES", "")
    assert _rag(limit=2) == ([_uid("llm1"), _uid("refl")], 0)


def test_rag_refill_keeps_the_type_exclusion(store, monkeypatch):
    chunks = "agent_core_chunks"
    _memory_index(monkeypatch, [
        _llm("llm", chunks),
        ("ping", {"source": "gps", "type": "gps_trajectory"}, chunks),
        ("doc", {"source": "docs"}, chunks),
    ], collections=(MAIN, chunks))

    assert _rag(limit=1, collections=[chunks]) == ([_uid("doc")], 1)


def test_rag_context_search_reports_a_failed_refill(store, monkeypatch):
    _memory_index(monkeypatch, [_llm("llm1"), _finding("open1")])
    real = server._qdrant_search_collection

    def _fails_when_filtered(query, collection_name, limit=10, query_filter=None):
        if query_filter is not None:
            raise RuntimeError("qdrant timed out")
        return real(query, collection_name=collection_name, limit=limit, query_filter=query_filter)

    monkeypatch.setattr(server, "_qdrant_search_collection", _fails_when_filtered)

    out = _j(server.rag_context_search(QUERY, decay=False, limit=1))

    assert (out["result_count"], out["excluded_self_reflection"]) == (0, 1)
    assert out["refill_errors"] == [f"{MAIN}: qdrant timed out"]


def _surface(**kw):
    out = _j(server.memory_surface(QUERY, **kw))
    return [r["finding_id"] for r in out["surfaced"]], out["excluded_self_reflection"]


def test_memory_surface_drops_and_refills(store, monkeypatch):
    _memory_index(monkeypatch, [
        _finding("refl", inv="loop-inv", source="reflection_loop_tick"),
        _llm("llm1"), _llm("llm2"), _finding("open1"),
    ])

    assert _surface(top_k=1) == ([_uid("open1")], 3)
    assert _surface(top_k=1, include_self_reflection=True) == ([_uid("refl")], 0)
    assert _surface(top_k=1, investigation_id="loop-inv") == ([_uid("refl")], 0)


# ── investigation_load(resolution=...) ──────────────────────────────────────

@pytest.fixture
def lifecycle(store, qdrant):
    inv = _start("case")
    ids = {name: _store(inv, f"{name} finding", ftype="observed") for name in ("open", "fixed", "sup")}
    _resolve(inv, ids["fixed"], "fixed")
    _resolve(inv, ids["sup"])
    return ids


def _load(**kw):
    out = _j(server.investigation_load("case", **kw))
    return out, [f["id"] for f in out.get("recent_findings", [])]


@pytest.mark.parametrize("resolution, names", [
    (None, ["open", "fixed", "sup"]), ("open", ["open"]), ("fixed", ["fixed"]),
    ("SUPERSEDED", ["sup"]), ("wontfix", []),
])
def test_investigation_load_filters_by_resolution(lifecycle, resolution, names):
    out, ids = _load(resolution=resolution)

    assert ids == [lifecycle[n] for n in names]
    assert out["total_findings"] == len(names)
    assert out.get("resolution_filter") == (resolution.lower() if resolution else None)


def test_the_resolution_filter_applies_before_the_window(lifecycle):
    assert _load(last_n_findings=1)[1] == [lifecycle["sup"]]
    assert _load(last_n_findings=1, resolution="open")[1] == [lifecycle["open"]]


def test_the_summary_view_counts_only_the_filtered_state(lifecycle):
    assert _load(fidelity="summary", resolution="open")[0]["total_findings"] == 1
    assert _load(fidelity="summary")[0]["total_findings"] == 3


def test_investigation_load_rejects_an_unknown_resolution(lifecycle):
    assert _load(resolution="done")[0] == {
        "error": "resolution must be one of: open, fixed, intentional, wontfix, superseded"}
