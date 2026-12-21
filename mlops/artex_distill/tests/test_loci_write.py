"""loci_write.py and the ingest CLI: idempotent writes, supersede, crash reconcile, dry run, MCP client.

Proving mutations (each run, each turned the named test red, each reverted):
  * plan: never skip (always store)                                  -> test_rerun_is_noop
  * write: drop the resolve after a superseding store                -> test_rerun_is_noop
  * write: skip the ledger reconcile loop                            -> test_crash_reconcile
  * fold: ignore finding_updates                                     -> test_rerun_is_noop,
                                                                        test_fold_drops_retracted_and_applies_last_resolution
  * run_ingest: call loci_write.write in dry-run mode too            -> test_dry_run_writes_nothing
  * McpHttpClient._call: put str(e) in the LociError message         -> test_mcp_client_never_prints_auth
"""
import hashlib
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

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

    # twin: the same state without the ledger -> nothing to reconcile, no resolve
    fake2 = X.FakeLoci()
    W.write(fake2, X.build(tmp_path / "b").compute(), tmp_path / "l2.jsonl", INV)
    fake2.drop_resolves = True
    W.write(fake2, sc.compute(), tmp_path / "l2.jsonl", INV)
    (tmp_path / "l2.jsonl").unlink()
    fake2.drop_resolves = False
    fake2.reset_calls()
    W.write(fake2, sc.compute(), tmp_path / "l2.jsonl", INV)
    assert fake2.calls == [("export", INV)]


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


def _run(monkeypatch, sc, fake, data, m, *mode):
    run = F.RecordingRun(sc.tables)
    monkeypatch.setattr(cli, "subprocess_runner", run)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    rc = cli.main(["ingest", "--data-dir", str(data), "--map", str(m), "--investigation", INV, *mode])
    return rc, run


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    sc, data, m = _data_dir(tmp_path)
    fake = X.FakeLoci()
    before = _snapshot(tmp_path)
    rc, run = _run(monkeypatch, sc, fake, data, m)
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
        "extract_rows": {"tasks": 2, "ingest_nodes": 10, "activity_links": 3},
        "plan": {"store": 3, "skip_noop": 0, "supersede": 0, "reconcile": 0},
        "registries": {"T-FW-D": {
            "task": 15, "exploration": 150, "kind": "text", "goals": 4, "met": 3, "open": 1,
            "join": {"unique": 3, "ambiguous": 0, "none": 0}, "join_via": {"prose": 3}, "records": 3,
            "eligible": 2, "ineligible_reasons": {"anchor_unverified": 1},
            "verdict_kind": {"stamped": 3, "recall_ambiguous": 0, "evidence_unlinked": 0,
                             "recall_unreproduced": 0, "divergence": 0},
            "inputs": {"registry_sha256": reg_sha, "registry_rows": 3, "registry_bad_json": 0,
                       "tree_digest": tree_digest(data / "inputs" / "trees" / "15"), "source_commit": X.COMMIT}}}}

    # twin: --write on the same inputs stores and appends the ledger
    rc, _ = _run(monkeypatch, sc, fake, data, m, "--write")
    o = json.loads(capsys.readouterr().out)
    assert (rc, o["mode"], o["write"]) == (0, "write", {"store": 3, "skip_noop": 0, "supersede": 0, "reconciled": 0})
    assert len(fake.stores) == 3
    assert len((data / "ingest" / "write_ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 3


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
