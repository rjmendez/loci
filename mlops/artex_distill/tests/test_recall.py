"""recall.py: the all-task ARTEX -> Loci lane, on a synthetic two-task extract and a recording fake Loci.

Proving mutations (each run, each turned the named test red, each reverted):
  * compute: weak = False                                        -> test_goal_records_follow_the_proves_edges
  * compute: tier always "warm"                                  -> test_fact_tier_and_confidence_follow_provenance
  * compute: drop the settled check                              -> test_task_summary_only_when_settled
  * _record: cut before redacting                                -> test_redaction_runs_before_the_cut
  * plan: settled_keys = keys of live findings only              -> test_a_finding_a_person_removed_is_not_stored_again
  * plan: unfinished = []                                        -> test_cut_short_supersede_is_finished
  * write: drop the resolve after a superseding store            -> test_rerun_is_noop_and_a_change_supersedes
  * write: ignore limit                                          -> test_limit_bounds_a_run_and_the_next_run_continues
  * write: break on the first failure                            -> test_one_rejected_record_does_not_block_the_rest
  * run_recall: return 0 when a store failed                     -> test_cli_exit_code_reports_failed_stores
  * run_recall: write in dry-run mode                            -> test_cli_dry_run_stores_nothing
"""
import copy
import json

import pytest

from mlops.artex_distill import cli, recall as R
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.extract_artex import RunResult
from mlops.artex_distill.loci_write import LociError

from ._ingest_fx import FakeLoci

INV = "inv-zzz"


def _node(i, kind, state="confirmed", x=70, title="", **kw):
    return {"id": i, "exploration_id": x, "kind": kind, "state": state, "created_epoch": 1000 + i, "title": title,
            "detail": None, "evidence": None, "outcome": None, "provenance": None, "severity": None, **kw}


def _task(i, x, settled=True):
    return {"id": i, "exploration_id": x, "name": f"task {i}", "status": "done", "created_epoch": 500 + i,
            "settled": settled, "tool_calls": 9, "tool_errors": 4, "llm_calls": 7, "llm_failed": 2,
            "tokens_in": 100, "tokens_out": 20, "denied_calls": 1}


def tables():
    return {
        "recall_tasks": [_task(3, 80, settled=False), _task(7, 70)],
        "recall_nodes": [
            _node(1, "goal", "met", title="is the ring full"),
            _node(2, "goal", "met", title="is the clock right"),
            _node(3, "goal", "open", title="is the lane mapped"),
            _node(4, "intent", "done", title="serves goal #1: read the ring"),
            _node(5, "intent", "blocked", title="serves goal #3: read the lane"),
            _node(6, "fact", title="ring holds 8", outcome="verified", provenance="recorded_activity",
                  detail="ring.c:4", evidence="N = 8"),
            _node(7, "fact", title="clock not reached", outcome="incomplete", provenance="recorded_activity"),
            _node(8, "fact", title="ring maybe 9", outcome="verified", provenance="unverified"),
            _node(9, "finding", title="no token gate", severity="low", detail="write path"),
            _node(10, "goal", "open", x=80, title="other task goal"),
        ],
        "exploration_edges": [
            {"src_id": 6, "dst_id": 1, "rel": "proves"}, {"src_id": 7, "dst_id": 2, "rel": "proves"},
            {"src_id": 4, "dst_id": 6, "rel": "yields"}, {"src_id": 8, "dst_id": 1, "rel": "spawns"}],
    }


def by_node(records, kind, i):
    hits = [r for r in records if (r["metadata"]["kind"], r["metadata"]["node"]) == (kind, i)]
    assert len(hits) == 1
    return hits[0]


class Loci(FakeLoci):
    """FakeLoci whose store rejects records of the listed nodes with the client's own error type."""

    reject: tuple = ()

    def store(self, **kw):
        if kw["metadata"]["node"] in self.reject:
            self.calls.append(("rejected", kw["metadata"]["node"]))
            raise LociError("loci investigation_store: not stored")
        return super().store(**kw)


def test_goal_records_follow_the_proves_edges():
    recs = R.compute(tables())
    strong, weak, unmet = (by_node(recs, "goal", i) for i in (1, 2, 3))
    assert strong["text"] == ("[ARTEX t7 goal 1 met] is the ring full => "
                              "(verified, recorded_activity) ring holds 8")
    assert (strong["finding_type"], strong["confidence"], strong["metadata"]["weak_proof"]) == ("inferred", "medium", False)
    assert strong["metadata"]["proof_facts"] == [6]             # fact 8 only spawned the goal
    assert strong["tags"] == ["artex", "recall-v1", "task-7", "goal"]
    assert weak["text"] == ("[ARTEX t7 goal 2 met WEAK PROOF] is the clock right => "
                            "(incomplete, recorded_activity) clock not reached")
    assert (weak["confidence"], weak["metadata"]["weak_proof"], weak["tags"][-1]) == ("low", True, "weak-proof")
    assert (unmet["finding_type"], unmet["text"]) == ("gap", "[ARTEX t7 goal 3 open] is the lane mapped")


def test_fact_tier_and_confidence_follow_provenance():
    recs = R.compute(tables())
    got = {i: (by_node(recs, "fact", i)["tier"], by_node(recs, "fact", i)["confidence"]) for i in (6, 7, 8)}
    assert got == {6: ("warm", "medium"), 7: ("warm", "low"), 8: ("cold", "low")}
    f = by_node(recs, "fact", 6)
    assert f["tags"][-1] == "goal-1"
    assert {k: f["metadata"][k] for k in ("goals", "summary", "detail", "evidence")} == {
        "goals": [1], "summary": "ring holds 8", "detail": "ring.c:4", "evidence": "N = 8"}
    assert by_node(recs, "fact", 8)["metadata"]["goals"] == []


def test_task_summary_only_when_settled():
    recs = R.compute(tables())
    assert [r["metadata"]["node"] for r in recs if r["metadata"]["kind"] == "task"] == [7]
    t = by_node(recs, "task", 7)
    assert (t["finding_type"], t["confidence"]) == ("observed", "high")
    assert t["metadata"]["stats"] == {
        "tool_calls": 9, "tool_errors": 4, "llm_calls": 7, "llm_failed": 2, "tokens_in": 100, "tokens_out": 20,
        "denied_calls": 1, "goals_met": 2, "goals_weak_proof": 1, "goals_not_met": 1, "intents_done": 1,
        "intents_blocked": 1, "facts_recorded": 2, "facts_unverified": 1, "findings": 1}
    tb = tables()
    tb["recall_tasks"][0]["settled"] = True
    assert [r["metadata"]["node"] for r in R.compute(tb) if r["metadata"]["kind"] == "task"] == [3, 7]


def test_node_without_a_task_is_an_error():
    tb = tables()
    assert len(R.compute(tb)) == 9
    tb["recall_nodes"].append(_node(11, "goal", x=99))
    with pytest.raises(ArtexDistillError, match=r"1 exploration\(s\) belong to no task: \[99\]"):
        R.compute(tb)


@pytest.mark.parametrize("text, want, name", [
    ("x -----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY----- y", "x [REDACTED:private_key] y", "private_key"),
    ("t eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.abc-d end", "t [REDACTED:jwt] end", "jwt"),
    ("Authorization: Bearer abcdefghijklmnop1234", "Authorization: [REDACTED:bearer]", "bearer"),
    ("key sk-abcdefghijklmnop1234", "key [REDACTED:api_key]", "api_key"),
    ("root:$6$saltsalt$hashhashhash:1", "root:[REDACTED:password_hash]:1", "password_hash"),
    ("http://bob:hunter22@host/x", "http://[REDACTED:url_credentials]@host/x", "url_credentials"),
    ("password = 'correct horse'", "[REDACTED:credential]", "credential"),
])
def test_redaction_patterns(text, want, name):
    assert R.redact(text) == (want, {name: 1})


@pytest.mark.parametrize("text", [
    "add keyword-only param confirm_token: str|None=None", "loop with no token: bma_routed runs",
    "sha256 " + "ab" * 32, "http://host:3000/x@y", "password: none"])
def test_ordinary_text_is_not_redacted(text):
    assert R.redact(text) == (text, {})


def test_redaction_runs_before_the_cut():
    tb = tables()
    key = "sk-" + "a" * 40
    head = len("[ARTEX t7 fact 6 verified, recorded_activity] ")
    tb["recall_nodes"][5]["title"] = "b" * (R.TEXT_CHARS - head - 11) + " " + key       # 10 key chars fit
    r = by_node(R.compute(tb), "fact", 6)
    assert len(r["text"]) == R.TEXT_CHARS and r["text"].endswith("b [REDACTED:")
    assert "sk-a" not in json.dumps(r)
    # title and metadata summary of the fact, and nothing else in it
    assert r["redactions"] == {"api_key": 2}


def test_rerun_is_noop_and_a_change_supersedes():
    fake, tb = Loci(), tables()
    assert R.write(fake, R.compute(tb), INV) == {
        "planned": {"store": 9, "supersede": 0, "skip": 0, "reconcile": 0}, "stored": 9, "failed": 0, "remaining": 0}
    a = fake.stores[0]
    assert {k: a[k] for k in ("investigation_id", "source", "code_refs", "tier", "evidence_provenance_tier")} == {
        "investigation_id": INV, "source": "artex-recall-v1", "code_refs": [], "tier": "warm",
        "evidence_provenance_tier": "model_asserted"}
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 0, "skip": 9, "reconcile": 0}
    assert fake.calls == [("export", INV)]

    old = next(f["id"] for f in fake.findings if (f["metadata"]["kind"], f["metadata"]["node"]) == ("goal", 3))
    tb["recall_nodes"][2]["state"] = "met"
    tb["exploration_edges"].append({"src_id": 6, "dst_id": 3, "rel": "proves"})
    tb["recall_tasks"][1]["settled"] = False                    # the run statistics are out of this comparison
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 1, "skip": 7, "reconcile": 0}
    assert [s["derived_from"] for s in fake.stores] == [[old]]
    assert fake.resolves == [(old, "superseded", "fid-010")]


@pytest.mark.parametrize("how", ["retracted", "wontfix"])
def test_a_finding_a_person_removed_is_not_stored_again(how):
    fake, recs = Loci(), R.compute(tables())
    R.write(fake, recs, INV)
    if how == "retracted":
        fake.retractions.append({"finding_id": "fid-001", "active": True})
    else:
        fake.updates.append({"record_type": "resolution", "finding_id": "fid-001", "resolution": how})
    fake.reset_calls()
    assert R.write(fake, recs, INV)["planned"] == {"store": 0, "supersede": 0, "skip": 9, "reconcile": 0}
    assert fake.stores == []


def test_a_superseded_version_that_comes_back_is_stored():
    fake, tb = Loci(), tables()
    first = R.compute(tb)
    R.write(fake, first, INV)
    tb["recall_nodes"][2]["title"] = "is the lane mapped now"
    R.write(fake, R.compute(tb), INV)
    fake.reset_calls()
    assert R.write(fake, first, INV)["planned"] == {"store": 0, "supersede": 1, "skip": 8, "reconcile": 0}
    assert fake.resolves == [("fid-010", "superseded", "fid-011")]


def test_cut_short_supersede_is_finished():
    fake, tb = Loci(), tables()
    R.write(fake, R.compute(tb), INV)
    old = next(f["id"] for f in fake.findings if f["metadata"]["node"] == 3)
    tb["recall_nodes"][2]["title"] = "changed"
    fake.drop_resolves = True
    R.write(fake, R.compute(tb), INV)
    fake.drop_resolves = False
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 0, "skip": 9, "reconcile": 1}
    assert fake.calls == [("export", INV), ("resolve", old, "superseded", "fid-010")]


def test_limit_bounds_a_run_and_the_next_run_continues():
    fake, recs = Loci(), R.compute(tables())
    got = R.write(fake, recs, INV, limit=4)
    assert (got["stored"], got["remaining"], len(fake.findings)) == (4, 5, 4)
    got = R.write(fake, recs, INV, limit=5)
    assert (got["planned"]["skip"], got["stored"], got["remaining"]) == (4, 5, 0)


def test_one_rejected_record_does_not_block_the_rest():
    fake, recs = Loci(), R.compute(tables())
    fake.reject = (1,)
    got = R.write(fake, recs, INV)
    assert (got["stored"], got["failed"], got["remaining"]) == (8, 1, 1)
    # five rejections in a row stop the run: Loci is down, not the record
    down = Loci()
    down.reject = tuple(r["metadata"]["node"] for r in recs)
    got = R.write(down, recs, INV)
    assert (got["stored"], got["failed"], got["remaining"]) == (0, 5, 9)
    assert len(down.calls) == 1 + R.MAX_CONSECUTIVE_FAILURES


def _cli(monkeypatch, fake, *args):
    tb = copy.deepcopy(tables())

    def run(argv, stdin, timeout_s):
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    monkeypatch.setattr(cli, "subprocess_runner", run)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    return cli.main(["recall", "--investigation", INV, *args])


def test_cli_dry_run_stores_nothing(monkeypatch, capsys):
    fake = Loci()
    assert _cli(monkeypatch, fake) == 0
    text = capsys.readouterr().out
    out = json.loads(text)
    assert fake.calls == [("export", INV)]
    assert out["plan"] == {"store": 9, "supersede": 0, "skip": 0, "reconcile": 0}
    assert out["computed"] == {"records": 9, "by_kind": {"fact": 3, "finding": 1, "goal": 4, "task": 1},
                               "by_tier": {"cold": 1, "warm": 8}, "weak_proof": 1, "tasks": 2, "redactions": {}}
    assert "ring" not in text                                   # aggregates only, no ARTEX text
    assert _cli(monkeypatch, fake, "--write") == 0
    assert len(fake.stores) == 9


def test_cli_exit_code_reports_failed_stores(monkeypatch, capsys):
    fake = Loci()
    fake.reject = (1,)
    assert _cli(monkeypatch, fake, "--write") == 2
    assert json.loads(capsys.readouterr().out)["write"]["failed"] == 1
    fake.reject = ()
    assert _cli(monkeypatch, fake, "--write") == 0
    assert _cli(monkeypatch, fake, "--limit", "0") == 2
    assert "--limit must be at least 1" in capsys.readouterr().err
