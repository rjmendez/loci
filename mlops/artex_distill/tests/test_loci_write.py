"""loci_write.py and the ingest CLI: idempotent writes, supersede, crash reconcile, dry run, MCP client.

Proving mutations (each run, each turned the named test red, each reverted):
  * plan: never skip (always store)                                  -> test_rerun_is_noop
  * write: drop the resolve after a superseding store                -> test_rerun_is_noop
  * write: skip the ledger reconcile loop                            -> test_crash_reconcile
  * fold: ignore finding_updates                                     -> test_rerun_is_noop,
                                                                        test_fold_drops_retracted_and_applies_last_resolution
  * run_ingest: call loci_write.write in dry-run mode too            -> test_dry_run_writes_nothing
  * McpHttpClient._call: put str(e) in the LociError message         -> test_mcp_client_never_prints_auth
  * _load_transport: ignore the new name (new = None)                -> test_http_session_uses_new_transport_name
  * _load_transport: drop the old-name fallback (old = None)         -> test_http_session_falls_back_to_old_transport_name
  * _call: drop ``except LociImportError: raise`` (becomes LociError) -> test_http_session_import_failures_are_a_distinct_loud_error
  * pending_supersedes: drop the derived_from scan                   -> test_crash_reconcile
  * pending_supersedes: drop the same-slot condition                 -> test_pending_supersedes_from_derived_from
"""
import hashlib
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from mlops.artex_distill import cli
from mlops.artex_distill import fixtures as F
from mlops.artex_distill import loci_write as W
from mlops.artex_distill.export import tree_digest

from . import _ingest_fx as X

INV = "inv-zzz"


def test_store_args_are_exact(tmp_path):
    r = X.by_goal(X.build(tmp_path).compute(), 1501)
    a = W.store_args(r, INV, ["old-1"])
    assert {k: v for k, v in a.items() if k != "metadata"} == {
        "investigation_id": INV, "finding_type": "inferred", "source": "artex-ingest-v3", "confidence": "medium",
        "text": f"[T-FW-D t15 g1501 stamped] {X.QD1} | {X.A1} | {X.M} the clock divides 48000 by div | 1 spans",
        "tags": f"artex,ingest-v3,T-FW-D,task-15,goal-1501,ik:{r['ingest_key'][:16]},ck-a1b2c3d4",
        "code_refs": ["zynq/egress/demo_clock.c"], "derived_from": ["old-1"]}
    assert a["metadata"] == r
    low = W.store_args(X.by_goal(X.build(tmp_path / "b").compute(), 1503), INV)
    assert low["confidence"] == "low" and "derived_from" not in low


def test_rerun_is_noop(tmp_path):
    sc = X.build(tmp_path)
    ledger = tmp_path / "ingest" / "write_ledger.jsonl"
    fake = X.FakeLoci()
    recs = sc.compute()
    assert W.write(fake, recs, ledger, INV, now=lambda: "T") == {"store": 3, "skip_noop": 0, "supersede": 0,
                                                                  "reconciled": 0}
    assert [c[0] for c in fake.calls] == ["export", "store", "store", "store"]
    first = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert first == [{"ingest_key": r["ingest_key"], "finding_id": f"fid-00{i}", "superseded_id": None, "ts": "T"}
                     for i, r in enumerate(recs, start=1)]

    fake.reset_calls()
    assert W.write(fake, sc.compute(), ledger, INV) == {"store": 0, "skip_noop": 3, "supersede": 0, "reconciled": 0}
    assert (fake.stores, fake.resolves) == ([], [])
    assert W.plan_counts(W.plan(sc.compute(), W.fold(fake.export(INV)))) == {"store": 0, "skip_noop": 3,
                                                                              "supersede": 0}

    # twin: one fact id changes -> exactly one superseding store and one resolve
    nodes = sc.nodes()
    nodes[[n["id"] for n in nodes].index(1701)]["id"] = 1711
    fake.reset_calls()
    assert W.write(fake, sc.compute(), ledger, INV) == {"store": 0, "skip_noop": 2, "supersede": 1, "reconciled": 0}
    assert [s["derived_from"] for s in fake.stores] == [["fid-001"]]
    assert fake.stores[0]["metadata"]["fact_ids"] == [1711]
    assert fake.resolves == [("fid-001", "superseded", "fid-004")]
    assert json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1])["superseded_id"] == "fid-001"
    # and that state is itself a fixed point
    fake.reset_calls()
    assert W.write(fake, sc.compute(), ledger, INV)["skip_noop"] == 3
    assert fake.calls == [("export", INV)]          # the ledger's finished supersede is not redone


def test_crash_reconcile(tmp_path):
    sc = X.build(tmp_path)
    ledger = tmp_path / "ingest" / "write_ledger.jsonl"
    fake = X.FakeLoci()
    W.write(fake, sc.compute(), ledger, INV)
    nodes = sc.nodes()
    nodes[[n["id"] for n in nodes].index(1701)]["id"] = 1711
    fake.drop_resolves = True                     # the store and ledger line land; the resolve does not
    W.write(fake, sc.compute(), ledger, INV)
    assert fake.updates == []
    fake.drop_resolves = False
    fake.reset_calls()
    assert W.write(fake, sc.compute(), ledger, INV) == {"store": 0, "skip_noop": 3, "supersede": 0, "reconciled": 1}
    assert fake.calls == [("export", INV), ("resolve", "fid-001", "superseded", "fid-004")]

    # the ledger is gone (the process died between the store and the ledger append): the new finding's
    # derived_from still names the live old one, so Loci's own export reconciles it
    fake2 = X.FakeLoci()
    W.write(fake2, X.build(tmp_path / "b").compute(), tmp_path / "l2.jsonl", INV)
    fake2.drop_resolves = True
    W.write(fake2, sc.compute(), tmp_path / "l2.jsonl", INV)
    (tmp_path / "l2.jsonl").unlink()
    fake2.drop_resolves = False
    fake2.reset_calls()
    W.write(fake2, sc.compute(), tmp_path / "l2.jsonl", INV)
    assert fake2.calls == [("export", INV), ("resolve", "fid-001", "superseded", "fid-004")]

    # twin: no ledger and nothing derived from a live finding -> nothing to reconcile, no resolve
    fake3 = X.FakeLoci()
    W.write(fake3, X.build(tmp_path / "c").compute(), tmp_path / "l3.jsonl", INV)
    fake3.reset_calls()
    W.write(fake3, sc.compute(), tmp_path / "l3.jsonl", INV)
    assert fake3.calls[0] == ("export", INV) and [c[0] for c in fake3.calls] == ["export", "store", "resolve"]


def _v3(fid, key, ts, derived=None, goal=2, res=None):
    f = {"id": fid, "ts": ts, "tags": ["ingest-v3"], "derived_from": derived or [],
         "metadata": {"ingest_key": key, "artex_task": 1, "artex_goal": goal}}
    if res:
        f["resolution"] = res
    return f


def test_pending_supersedes_from_derived_from():
    old, new = _v3("old", "k1", "1"), _v3("new", "k2", "2", derived=["old"])
    assert W.pending_supersedes([], W.fold({"findings": [old, new]})) == [("old", "new")]

    # twins: each differs from the positive case in one thing and yields no reconcile
    def pend(*fs):
        return W.pending_supersedes([], W.fold({"findings": list(fs)}))
    assert pend(_v3("old", "k1", "1", res="superseded"), new) == []                       # old already closed
    assert pend(_v3("old", "k1", "1", goal=3), new) == []                                 # another goal slot
    assert pend(_v3("old", "k2", "1"), new) == []                                         # same ingest key
    assert pend(dict(old, tags=[]), new) == []                                            # old is not ingest-v3
    assert pend(old, dict(new, derived_from=["elsewhere"])) == []                         # names nothing live
    assert pend(old, _v3("new", "k2", "2", derived=["old"], res="superseded")) == []      # new is not live
    # the ledger and derived_from naming the same pair give it once
    led = [{"finding_id": "new", "superseded_id": "old"}]
    assert W.pending_supersedes(led, W.fold({"findings": [old, new]})) == [("old", "new")]


# ------------------------------------------------------------------ MCP transport import shapes

def _stub_sdk(monkeypatch, *, new=None, old=None, client_session=True):
    """Install fake mcp / httpx2 modules that record every call into the returned list."""
    import sys
    import types
    rec = []

    class Sess:
        def __init__(self, read, write):
            rec.append(("session", read, write))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def initialize(self):
            rec.append(("initialize",))

    class Client:
        def __init__(self, **kw):
            rec.append(("http_client", kw))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    mods = {name: types.ModuleType(name) for name in ("mcp", "mcp.client", "mcp.client.streamable_http", "httpx2")}
    if client_session:
        mods["mcp"].ClientSession = Sess
    mods["mcp"].client = mods["mcp.client"]
    mods["mcp.client"].streamable_http = mods["mcp.client.streamable_http"]
    mods["httpx2"].AsyncClient = Client
    mods["httpx2"].Timeout = lambda t, read=None: ("timeout", t, read)
    sh = mods["mcp.client.streamable_http"]

    @asynccontextmanager
    async def new_fn(url, *, http_client=None):
        rec.append(("new_transport", url, type(http_client).__name__))
        yield ("R", "W", lambda: None)

    @asynccontextmanager
    async def old_fn(url, headers=None, timeout=30, sse_read_timeout=300):
        rec.append(("old_transport", url, headers, timeout, sse_read_timeout))
        yield ("R", "W", lambda: None)

    if new:
        sh.streamable_http_client = new_fn
    if old:
        sh.streamablehttp_client = old_fn
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return rec


def _open(headers):
    import asyncio

    async def go():
        async with W.http_session("http://loci.invalid:9/mcp", headers, 30.0) as s:
            return type(s).__name__
    return asyncio.run(go())


def test_http_session_uses_new_transport_name(monkeypatch):
    rec = _stub_sdk(monkeypatch, new=True)
    assert _open({"Authorization": "x"}) == "Sess"
    assert rec == [("http_client", {"headers": {"Authorization": "x"}, "timeout": ("timeout", 30.0, 30.0)}),
                   ("new_transport", "http://loci.invalid:9/mcp", "Client"),
                   ("session", "R", "W"), ("initialize",)]
    # twin: with both names installed (mcp 1.x) the new one is still the one used
    rec = _stub_sdk(monkeypatch, new=True, old=True)
    _open({})
    assert [r[0] for r in rec] == ["http_client", "new_transport", "session", "initialize"]
    assert rec[0][1]["headers"] is None


def test_http_session_falls_back_to_old_transport_name(monkeypatch):
    rec = _stub_sdk(monkeypatch, old=True)
    assert _open({"Authorization": "x"}) == "Sess"
    assert rec == [("old_transport", "http://loci.invalid:9/mcp", {"Authorization": "x"}, 30.0, 30.0),
                   ("session", "R", "W"), ("initialize",)]


def test_http_session_import_failures_are_a_distinct_loud_error(monkeypatch, tmp_path, capsys):
    import pytest
    _stub_sdk(monkeypatch)                                                    # neither transport name
    with pytest.raises(W.LociImportError, match="neither streamable_http_client nor streamablehttp_client"):
        _open({})
    _stub_sdk(monkeypatch, new=True, client_session=False)
    with pytest.raises(W.LociImportError, match=r"mcp SDK not importable: ClientSession \(ImportError\)"):
        _open({})
    assert not issubclass(W.LociImportError, W.LociError)

    # through the client and the CLI: not LociError, so not "loci_unreachable"; exit 2 with the reason
    cfg = _claude_json(tmp_path)
    sc, data, m = _data_dir(tmp_path)
    _stub_sdk(monkeypatch)
    rc, _ = _run(monkeypatch, sc, W.McpHttpClient(config_path=cfg), data, m)
    out, err = capsys.readouterr()
    assert (rc, out) == (2, "")
    assert err == "artex_distill: mcp SDK has neither streamable_http_client nor streamablehttp_client\n"
    assert F.MARKER not in err

    # twin: a transport that is importable but refuses the connection is still "loci_unreachable"
    _stub_sdk(monkeypatch, new=True)

    @asynccontextmanager
    async def refused(url, headers, timeout):
        raise ConnectionError("down")
        yield  # pragma: no cover

    rc, _ = _run(monkeypatch, sc, W.McpHttpClient(config_path=cfg, session_factory=refused), data, m)
    out, err = capsys.readouterr()
    assert (rc, json.loads(out)["plan"]) == (0, "loci_unreachable")


def test_installed_sdk_exposes_a_transport():
    # Skips only when the mcp SDK is absent; the CI MLOps job installs it, so there this runs.
    pytest.importorskip("mcp.client.session", reason="the mcp SDK is not importable here")
    import mcp
    client_session, open_streams = W._load_transport()
    assert client_session is mcp.ClientSession and callable(open_streams)


def test_ingest_extract_is_strict_about_a_non_object_row(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    real = F.RecordingRun(sc.tables)

    def injected(argv, stdin, timeout_s):
        res = real(argv, stdin, timeout_s)
        if real.calls[-1][1] != "ingest_nodes":
            return res
        first, _, rest = res.stdout.partition(b"\n")
        return F.RunResult(0, first + b"\n[1, 2]\n" + rest, b"")

    monkeypatch.setattr(cli, "subprocess_runner", injected)
    monkeypatch.setattr(cli, "make_loci_client", lambda: X.FakeLoci())
    args = ["ingest", "--data-dir", str(data), "--map", str(m), "--investigation", INV]
    rc = cli.main(args)
    out, err = capsys.readouterr()
    assert (rc, out) == (2, "")
    assert err == "artex_distill: extract ingest_nodes: line 2 is not a JSON object\n"

    # twin: the same extract without the stray non-object line runs clean
    rc2, _ = _run(monkeypatch, sc, X.FakeLoci(), data, m)
    out2, err2 = capsys.readouterr()
    assert (rc2, err2) == (0, "") and json.loads(out2)["mode"] == "dry_run"


def test_fold_drops_retracted_and_applies_last_resolution():
    b = {"findings": [{"id": "a", "ts": "1", "tags": ["ingest-v3"], "metadata": {"ingest_key": "k1",
                                                                              "artex_task": 1, "artex_goal": 2}},
                      {"id": "b", "ts": "2", "tags": [], "metadata": {"ingest_key": "k2"}},
                      {"id": "c", "ts": "3", "tags": [], "metadata": {}, "resolution": "wontfix"},
                      {"id": "d", "ts": "4", "tags": ["ingest-v3"], "metadata": {"ingest_key": "k4",
                                                                              "artex_task": 1, "artex_goal": 2}}],
         "retractions": [{"finding_id": "b", "active": True}],
         "finding_updates": [{"record_type": "resolution", "finding_id": "a", "resolution": "superseded"},
                             {"record_type": "resolution", "finding_id": "a", "resolution": "open"},
                             {"record_type": "resolution", "finding_id": "d", "resolution": "superseded"}]}
    f = W.fold(b)
    assert sorted(f.findings) == ["a", "c", "d"]
    assert f.resolution == {"a": "open", "c": "wontfix", "d": "superseded"}
    assert list(f.live_by_key) == ["k1"] and f.live_by_goal == {(1, 2, False): b["findings"][0]}
    b["retractions"].append({"finding_id": "b", "active": False})        # twin: a restore brings b back
    assert sorted(W.fold(b).live_by_key) == ["k1", "k2"]


# ------------------------------------------------------------------ CLI

def _data_dir(tmp_path):
    sc = X.build(tmp_path / "data" / "inputs")       # tree lands in data/inputs/trees/15
    reg = tmp_path / "data" / "inputs" / "registries" / "T-FW-D-registry.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text("".join(json.dumps(r) + "\n" for r in sc.regs["T-FW-D"]), encoding="utf-8")
    m = tmp_path / "map.toml"
    m.write_text('schema = "artex-distill/ingest-map/v1"\n[[slate]]\nregistry = "T-FW-D"\ntask_id = 15\n'
                 'kind = "text"\n', encoding="utf-8")
    return sc, tmp_path / "data", m


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _goal_map(tmp_path):
    """Fixture goal map (T-FW-E is not part of these runs), so no test reads the shipped config/goal_map.toml."""
    gm = tmp_path / "fixture_goal_map.toml"
    gm.write_text('schema = "artex-distill/goal-map/v1"\n[[goal]]\nregistry = "T-FW-E"\nnode = 1201\n'
                  'gid = "G1"\nwhy = "fixture"\n', encoding="utf-8")
    return gm


def _run(monkeypatch, sc, fake, data, m, *mode):
    run = F.RecordingRun(sc.tables)
    monkeypatch.setattr(cli, "subprocess_runner", run)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    rc = cli.main(["ingest", "--data-dir", str(data), "--map", str(m), "--investigation", INV, *mode])
    return rc, run


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    gm = _goal_map(tmp_path)
    fake = X.FakeLoci()
    before = _snapshot(tmp_path)
    rc, run = _run(monkeypatch, sc, fake, data, m, "--goal-map", str(gm))
    out, err = capsys.readouterr()
    assert (rc, err) == (0, "")
    assert _snapshot(tmp_path) == before
    assert fake.calls == [("export", INV)] and (fake.stores, fake.resolves) == ([], [])
    assert [(c[1], c[2]) for c in run.calls] == [("tasks", 120.0), ("ingest_nodes", 120.0), ("activity_links", 120.0)]
    assert X.M not in out and X.A1 not in out and "demo_clock" not in out
    o = json.loads(out)
    reg_sha = hashlib.sha256((data / "inputs" / "registries" / "T-FW-D-registry.jsonl").read_bytes()).hexdigest()
    ex_sha = {t: hashlib.sha256(F._jsonl(sc.tables[t]).encode("utf-8")).hexdigest() for t in sc.tables}
    assert o == {
        "schema": "artex-ingest-run/v1", "mode": "dry_run", "investigation": INV,
        "map_sha256": hashlib.sha256(m.read_bytes()).hexdigest(), "extract_sha256": ex_sha,
        "goal_map_sha256": hashlib.sha256(gm.read_bytes()).hexdigest(),
        "extract_rows": {"tasks": 2, "ingest_nodes": 10, "activity_links": 3},
        "plan": {"store": 3, "skip_noop": 0, "supersede": 0, "reconcile": 0},
        "registries": {"T-FW-D": {
            "task": 15, "exploration": 150, "kind": "text", "goals": 4, "met": 3, "open": 1, "inconclusive": 0,
            "join": {"unique": 3, "ambiguous": 0, "none": 0}, "join_via": {"prose": 3}, "records": 3,
            "eligible": 2, "ineligible_reasons": {"anchor_unverified": 1},
            "verdict_kind": {"stamped": 3, "recall_ambiguous": 0, "evidence_unlinked": 0,
                             "recall_unreproduced": 0, "divergence": 0},
            "inputs": {"registry_sha256": reg_sha, "registry_rows": 3, "registry_bad_json": 0,
                       "tree_digest": tree_digest(data / "inputs" / "trees" / "15"), "source_commit": X.COMMIT}}}}

    # twin: --write on the same inputs stores and appends the ledger
    rc, _ = _run(monkeypatch, sc, fake, data, m, "--goal-map", str(gm), "--write")
    o = json.loads(capsys.readouterr().out)
    assert (rc, o["mode"], o["write"]) == (0, "write", {"store": 3, "skip_noop": 0, "supersede": 0, "reconciled": 0})
    assert len(fake.stores) == 3
    assert len((data / "ingest" / "write_ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_ingest_cli_refuses_a_goal_map_the_extract_does_not_bear_out(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    gm = tmp_path / "gm.toml"
    gm.write_text('schema = "artex-distill/goal-map/v1"\n[[goal]]\nregistry = "T-FW-D"\nnode = 9999\n'
                  'gid = "G1"\nwhy = "no such node"\n', encoding="utf-8")
    fake = X.FakeLoci()
    rc, run = _run(monkeypatch, sc, fake, data, m, "--goal-map", str(gm))
    assert (rc, capsys.readouterr().err) == (
        2, "artex_distill: goal map T-FW-D: node 9999 is not a goal in the extract\n")
    assert (fake.calls, fake.stores) == ([], [])
    # twin: the same file naming a real goal of task 15 maps cleanly and the run completes
    gm.write_text(gm.read_text(encoding="utf-8").replace("9999", "1501"), encoding="utf-8")
    rc, _ = _run(monkeypatch, sc, fake, data, m, "--goal-map", str(gm))
    o = json.loads(capsys.readouterr().out)
    assert (rc, o["registries"]["T-FW-D"]["join_via"]) == (0, {"map": 1, "prose": 2})
    assert o["goal_map_sha256"] == hashlib.sha256(gm.read_bytes()).hexdigest()


def test_ingest_cli_refuses_a_map_that_disagrees(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    m.write_text(m.read_text(encoding="utf-8").replace("task_id = 15", "task_id = 12"), encoding="utf-8")
    rc, run = _run(monkeypatch, sc, X.FakeLoci(), data, m)
    assert rc == 2 and run.calls == []
    assert capsys.readouterr().err == ("artex_distill: ingest map disagrees with slate_task_map: "
                                       "T-FW-D: slate_task_map 'task:15' != ingest_map 'task:12'\n")


def test_sweep_legacy_prints_plan_only(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    fake = X.FakeLoci()
    fake.findings.append({"id": "legacy-1", "ts": "0", "tags": ["artex", "v2"], "metadata": {}, "source": "artex-task-10"})
    rc, run = _run(monkeypatch, sc, fake, data, m, "--sweep-legacy")
    o = json.loads(capsys.readouterr().out)
    assert rc == 0 and run.calls == [] and (fake.stores, fake.resolves) == ([], [])
    assert o["legacy"] == {"legacy_live": 1, "superseded_by_v3_ck": 0, "keep": 1,
                           "by_source": {"artex-task-10": 1}, "action": "plan_only"}
    rc, _ = _run(monkeypatch, sc, fake, data, m, "--sweep-legacy", "--write")
    assert rc == 2 and fake.stores == []
    assert capsys.readouterr().err == "artex_distill: ingest --sweep-legacy --write is not implemented yet (plan only)\n"


# ------------------------------------------------------------------ MCP client

class _Session:
    def __init__(self, calls):
        self.calls = calls

    async def call_tool(self, tool, args):
        self.calls.append((tool, args))
        body = {"exported": True, "bundle": {"schema_version": "1.1", "findings": []}}
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text=json.dumps(body))])


def _claude_json(tmp_path):
    p = tmp_path / "claude.json"
    p.write_text(json.dumps({"mcpServers": {"loci": {"type": "http", "url": "http://loci.invalid:9/mcp",
                                                     "headers": {"Authorization": f"Bearer {F.MARKER}-tok"}}}}),
                 encoding="utf-8")
    return p


def test_mcp_client_never_prints_auth(tmp_path, monkeypatch, capsys):
    cfg = _claude_json(tmp_path)

    @asynccontextmanager
    async def refused(url, headers, timeout):
        raise ConnectionError(f"cannot reach {url} with {headers}")
        yield  # pragma: no cover

    sc, data, m = _data_dir(tmp_path)
    rc, _ = _run(monkeypatch, sc, W.McpHttpClient(config_path=cfg, session_factory=refused), data, m)
    out, err = capsys.readouterr()
    assert rc == 0 and json.loads(out)["plan"] == "loci_unreachable"
    assert err == "artex_distill: loci investigation_export: ConnectionError; plan skipped\n"
    assert F.MARKER not in out + err and "invalid" not in out + err
    # write mode and coverage-export stop on the same failure, with the same redaction
    rc, _ = _run(monkeypatch, sc, W.McpHttpClient(config_path=cfg, session_factory=refused), data, m, "--write")
    rc2 = cli.main(["coverage-export", "--data-dir", str(data)])
    out, err = capsys.readouterr()
    assert (rc, rc2, out) == (2, 2, "")
    assert err == "artex_distill: loci investigation_export: ConnectionError\n" * 2

    # twin: a working transport gets the configured URL and headers, and the plan runs
    seen, calls = [], []

    @asynccontextmanager
    async def ok(url, headers, timeout):
        seen.append((url, headers, timeout))
        yield _Session(calls)

    rc, _ = _run(monkeypatch, sc, W.McpHttpClient(config_path=cfg, session_factory=ok), data, m)
    out, err = capsys.readouterr()
    assert (rc, err, json.loads(out)["plan"]) == (0, "", {"store": 3, "skip_noop": 0, "supersede": 0, "reconcile": 0})
    assert seen == [("http://loci.invalid:9/mcp", {"Authorization": f"Bearer {F.MARKER}-tok"}, 30.0)]
    assert calls == [("investigation_export", {"investigation_id": INV})]


@pytest.mark.parametrize("status", ["created", "resumed"])
def test_mcp_client_starts_an_investigation(tmp_path, status):
    calls, answers = [], [{"status": status, "manifest": {}}, {"status": "odd"}]

    class Session:
        async def call_tool(self, tool, args):
            calls.append((tool, args))
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=json.dumps(answers.pop(0)))])

    @asynccontextmanager
    async def ok(url, headers, timeout):
        yield Session()

    client = W.McpHttpClient(config_path=_claude_json(tmp_path), session_factory=ok)
    assert client.start("loci-loop-gaps", "a title") is None
    assert calls == [("investigation_start", {"investigation_id": "loci-loop-gaps", "title": "a title"})]
    with pytest.raises(W.LociError, match="loci investigation_start: not started"):
        client.start("loci-loop-gaps", "a title")
