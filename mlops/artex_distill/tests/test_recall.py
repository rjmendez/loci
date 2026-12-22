"""recall.py: the all-task ARTEX -> Loci lane, on a synthetic two-task extract and a recording fake Loci.

Proving mutations (each run, each turned the named test red, each reverted):
  * compute: weak = False                                        -> test_goal_records_follow_the_proves_edges
  * cli: <data-dir>/inputs/staging not read                       -> test_cli_links_a_rewrite_only_when_its_file_is_staged
  * compute: tier always "warm"                                  -> test_fact_tier_and_confidence_follow_provenance
  * compute: drop the settled check                              -> test_task_summary_only_when_settled
  * _record: cut before redacting                                -> test_redaction_runs_before_the_cut
  * compute: STRONG without "negative"                           -> test_a_negative_result_is_a_strong_proof
  * compute: keep dismissed facts as proof                       -> test_a_dismissed_fact_is_closed_and_comes_back
  * plan: held = keys of live findings only                      -> test_a_finding_a_person_removed_is_not_stored_again
  * _replaced: every superseded finding counts                   -> test_a_finding_a_person_removed_is_not_stored_again
  * plan: live without the TAG filter                            -> test_findings_of_other_sources_are_left_alone
  * slot: drop created_epoch                                     -> test_a_reused_node_id_is_a_new_record
  * write: tier "warm" / confidence "high" for all               -> test_store_arguments_by_kind
  * write: task records sent as deterministic_derived            -> test_store_arguments_by_kind
  * write: do not close dismissed records                        -> test_a_dismissed_fact_is_closed_and_comes_back
  * REDACTIONS: leading \\b instead of (?<![\\w-])                 -> test_redaction_time_does_not_grow_with_the_square
  * plan: skip a held key even when another version is live      -> test_going_back_to_a_removed_version_closes_the_live_one
  * write: never reset the failure streak                        -> test_one_rejected_record_does_not_block_the_rest
  * plan: unfinished = []                                        -> test_cut_short_supersede_is_finished
  * write: drop the resolve after a superseding store            -> test_rerun_is_noop_and_a_change_supersedes
  * write: ignore limit                                          -> test_limit_bounds_a_run_and_the_next_run_continues
  * write: break on the first failure                            -> test_one_rejected_record_does_not_block_the_rest
  * run_recall: return 0 when a store failed                     -> test_cli_exit_code_reports_failed_stores
  * run_recall: write in dry-run mode                            -> test_cli_dry_run_stores_nothing
"""
import copy
import json
import time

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
    """FakeLoci whose store rejects the listed nodes, and any provenance tier the real server refuses
    (mcp/server.py _resolve_write_provenance), with the client's own error type."""

    reject: tuple = ()

    def store(self, **kw):
        needs_citation = kw["evidence_provenance_tier"] != "model_asserted" and not kw.get("derived_from")
        if kw["metadata"]["node"] in self.reject or needs_citation:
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


def test_an_inconclusive_goal_is_neither_met_nor_not_met():
    tb = tables()
    tb["recall_nodes"][2].update(state="inconclusive", ending_reason="Tooling_Gap", ending_needs="a decoder\nfor it",
                                 ended_epoch="1500")
    recs = R.compute(tb)
    g = by_node(recs, "goal", 3)
    assert (g["finding_type"], g["text"], g["tags"][-1]) == (
        "gap", "[ARTEX t7 goal 3 inconclusive, tooling_gap] is the lane mapped => needs: a decoder for it",
        "inconclusive")
    assert {k: g["metadata"][k] for k in ("state", "reason", "needs")} == {
        "state": "inconclusive", "reason": "tooling_gap", "needs": "a decoder for it"}
    stats = by_node(recs, "task", 7)["metadata"]["stats"]
    assert (stats["goals_inconclusive"], stats["goals_met"], "goals_not_met" in stats) == (1, 2, False)
    # an ARTEX that writes none of the fields, or a class this code does not know
    for said in (None, "tired"):
        tb["recall_nodes"][2] = _node(3, "goal", "inconclusive", title="is the lane mapped", ending_reason=said)
        assert R.ending(tb["recall_nodes"][2]) == {"reason": "inconclusive_unstated", "needs": "", "epoch": None}
        assert by_node(R.compute(tb), "goal", 3)["text"].endswith(
            "inconclusive_unstated] is the lane mapped => needs: not stated")
    assert R.ending(_node(3, "goal", "open", ending_reason="tooling_gap")) is None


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
    ("password = hunter2", "[REDACTED:credential]", "credential"),
    ("password=correct(horse)battery x", "[REDACTED:credential] x", "credential"),
    ("the password is hunter22 now", "the [REDACTED:credential] now", "credential"),
    ("PGPASSWORD=abcdef12 psql", "[REDACTED:credential] psql", "credential"),
    ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG", "[REDACTED:credential]", "credential"),
    ("X-Auth-Token: 0a1b2c3d4e5f6a7b8c9d", "[REDACTED:credential]", "credential"),
    ("CF_API_TOKEN=abcDEF1234567890xyz", "[REDACTED:credential]", "credential"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "Authorization: [REDACTED:basic_auth]", "basic_auth"),
    ("hook xoxb-1234567890-abcdef", "hook [REDACTED:api_key]", "api_key"),
])
def test_redaction_patterns(text, want, name):
    assert R.redact(text) == (want, {name: 1})


@pytest.mark.parametrize("text", [
    "add keyword-only param confirm_token: str|None=None", "loop with no token: bma_routed runs",
    "sha256 " + "ab" * 32, "http://host:3000/x@y", "password: none",
    "claim_key: str = row_key_for(goal)", "key=0x1c6470aabbccddee0011", "a basic understanding of it",
    "std::token::kind", "the password is stored", "secret: null"])
def test_ordinary_text_is_not_redacted(text):
    assert R.redact(text) == (text, {})


def test_redaction_time_does_not_grow_with_the_square():
    def cost(n):
        text = "a-" * n
        t = time.process_time()
        for _ in range(3):
            assert R.redact(text) == (text, {})
        return time.process_time() - t
    small, big = "a-" * 50 + "password=hunter22", cost(20000)
    assert R.redact(small) == ("[REDACTED:credential]", {"credential": 1})
    # linear: about 0.02 s here. Quadratic: more than 100 s for one call of this size
    assert big < 5


def test_going_back_to_a_removed_version_closes_the_live_one():
    fake, tb = Loci(), tables()
    first = R.compute(tb)
    R.write(fake, first, INV)
    a = next(f["id"] for f in fake.findings if f["metadata"]["node"] == 3)
    fake.updates.append({"record_type": "resolution", "finding_id": a, "resolution": "wontfix", "note": "no"})
    tb["recall_nodes"][2]["title"] = "changed"
    changed = R.compute(tb)
    assert R.write(fake, changed, INV)["planned"]["store"] == 1         # new content is a new record
    fake.reset_calls()
    assert R.write(fake, first, INV)["planned"] == {"store": 0, "supersede": 0, "close": 1, "skip": 8, "reconcile": 0}
    assert (fake.resolves, fake.stores) == ([("fid-010", "superseded", "artex-reverted")], [])
    fake.reset_calls()
    assert R.write(fake, first, INV)["planned"]["skip"] == 9
    assert R.write(fake, changed, INV)["planned"]["store"] == 1         # and it can come back again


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
        "planned": {"store": 9, "supersede": 0, "close": 0, "skip": 0, "reconcile": 0}, "stored": 9, "failed": 0, "remaining": 0}
    a = fake.stores[0]
    assert {k: a[k] for k in ("investigation_id", "source", "code_refs", "tier", "evidence_provenance_tier")} == {
        "investigation_id": INV, "source": "artex-recall-v1", "code_refs": [], "tier": "warm",
        "evidence_provenance_tier": "model_asserted"}
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 0, "close": 0, "skip": 9, "reconcile": 0}
    assert fake.calls == [("export", INV)]

    old = next(f["id"] for f in fake.findings if (f["metadata"]["kind"], f["metadata"]["node"]) == ("goal", 3))
    tb["recall_nodes"][2]["state"] = "met"
    tb["exploration_edges"].append({"src_id": 6, "dst_id": 3, "rel": "proves"})
    tb["recall_tasks"][1]["settled"] = False                    # the run statistics are out of this comparison
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 1, "close": 0, "skip": 7, "reconcile": 0}
    assert [s["derived_from"] for s in fake.stores] == [[old]]
    assert fake.resolves == [(old, "superseded", "fid-010")]


@pytest.mark.parametrize("how", ["retracted", "wontfix", "superseded"])
def test_a_finding_a_person_removed_is_not_stored_again(how):
    fake, recs = Loci(), R.compute(tables())
    R.write(fake, recs, INV)
    if how == "retracted":
        fake.retractions.append({"finding_id": "fid-001", "active": True})
    else:
        fake.updates.append({"record_type": "resolution", "finding_id": "fid-001", "resolution": how,
                             "note": "replaced by my own note"})
    fake.reset_calls()
    assert R.write(fake, recs, INV)["planned"] == {"store": 0, "supersede": 0, "close": 0, "skip": 9, "reconcile": 0}
    assert fake.stores == []


def test_a_negative_result_is_a_strong_proof():
    tb = tables()
    tb["recall_nodes"][6]["outcome"] = "negative"               # fact 7, the only proof of goal 2
    recs = R.compute(tb)
    assert (by_node(recs, "goal", 2)["metadata"]["weak_proof"], by_node(recs, "goal", 2)["confidence"]) == (False, "medium")
    assert by_node(recs, "fact", 7)["confidence"] == "medium"
    assert by_node(R.compute(tables()), "goal", 2)["metadata"]["weak_proof"] is True


def test_store_arguments_by_kind():
    fake = Loci()
    assert R.write(fake, R.compute(tables()), INV)["failed"] == 0
    got = {(s["metadata"]["kind"], s["metadata"]["node"]): (s["tier"], s["confidence"], s["evidence_provenance_tier"])
           for s in fake.stores}
    assert got == {("goal", 1): ("warm", "medium", "model_asserted"), ("goal", 2): ("warm", "low", "model_asserted"),
                   ("goal", 3): ("warm", "medium", "model_asserted"), ("goal", 10): ("warm", "medium", "model_asserted"),
                   ("fact", 6): ("warm", "medium", "model_asserted"), ("fact", 7): ("warm", "low", "model_asserted"),
                   ("fact", 8): ("cold", "low", "model_asserted"), ("finding", 9): ("warm", "low", "model_asserted"),
                   ("task", 7): ("warm", "high", "model_asserted")}
    finding = next(s for s in fake.stores if s["metadata"]["kind"] == "finding")["metadata"]
    assert (finding["name"], finding["summary"], finding["severity"]) == ("no token gate", "write path", "low")


def test_a_dismissed_fact_is_closed_and_comes_back():
    fake, tb = Loci(), tables()
    tb["recall_tasks"][1]["settled"] = False                    # leave the run statistics out
    R.write(fake, R.compute(tb), INV)
    fact, goal = (next(f["id"] for f in fake.findings if f["metadata"]["node"] == n) for n in (6, 1))
    tb["recall_nodes"][5]["state"] = "dismissed"
    recs = R.compute(tb)
    assert by_node(recs, "goal", 1)["metadata"]["proof_facts"] == []
    fake.reset_calls()
    assert R.write(fake, recs, INV)["planned"] == {"store": 0, "supersede": 1, "close": 1, "skip": 6, "reconcile": 0}
    assert fake.resolves == [(fact, "superseded", "artex-dismissed"), (goal, "superseded", "fid-009")]
    fake.reset_calls()
    assert R.write(fake, recs, INV)["planned"] == {"store": 0, "supersede": 0, "close": 0, "skip": 8, "reconcile": 0}
    tb["recall_nodes"][5]["state"] = "confirmed"
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 1, "supersede": 1, "close": 0, "skip": 6,
                                                            "reconcile": 0}


def test_findings_of_other_sources_are_left_alone():
    fake, recs = Loci(), R.compute(tables())
    other = {k: recs[0]["metadata"][k] for k in ("artex_task", "kind", "node", "created_epoch")}
    fake.findings.append({"id": "other-1", "ts": "2026-12-20", "tags": ["artex"], "metadata": other})
    assert R.write(fake, recs, INV)["planned"] == {"store": 9, "supersede": 0, "close": 0, "skip": 0, "reconcile": 0}
    assert fake.resolves == []


def test_a_reused_node_id_is_a_new_record():
    fake, tb = Loci(), tables()
    R.write(fake, R.compute(tb), INV)
    tb["recall_nodes"][2]["created_epoch"] = 999999             # goal 3 of a rebuilt database
    fake.reset_calls()
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 1, "supersede": 0, "close": 0, "skip": 8,
                                                            "reconcile": 0}
    assert fake.resolves == []


def test_a_superseded_version_that_comes_back_is_stored():
    fake, tb = Loci(), tables()
    first = R.compute(tb)
    R.write(fake, first, INV)
    tb["recall_nodes"][2]["title"] = "is the lane mapped now"
    R.write(fake, R.compute(tb), INV)
    fake.reset_calls()
    assert R.write(fake, first, INV)["planned"] == {"store": 0, "supersede": 1, "close": 0, "skip": 8, "reconcile": 0}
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
    assert R.write(fake, R.compute(tb), INV)["planned"] == {"store": 0, "supersede": 0, "close": 0, "skip": 9, "reconcile": 1}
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
    # five rejections that are not in a row do not stop the run
    spread = Loci()
    spread.reject = tuple(r["metadata"]["node"] for r in recs)[::2]
    got = R.write(spread, recs, INV)
    assert (got["stored"], got["failed"]) == (3, 6)             # node 7 is both a fact and the task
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
    assert out["plan"] == {"store": 9, "supersede": 0, "close": 0, "skip": 0, "reconcile": 0}
    assert out["computed"] == {"records": 9, "dismissed": 0, "by_kind": {"fact": 3, "finding": 1, "goal": 4, "task": 1},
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


def test_cli_links_a_rewrite_only_when_its_file_is_staged(monkeypatch, tmp_path, capsys):
    """Goal 2 asks the rewrite of goal 1 (same task, later). Recall reads <data-dir>/inputs/staging like next-slate."""
    from mlops.artex_distill import scorecard
    inputs = tmp_path / "inputs"
    (inputs / "rewrites").mkdir(parents=True)
    (inputs / "rewrites" / "a.jsonl").write_text(json.dumps({
        "original": 1, "question": "is the clock right", "path": "src/clock.c:T",
        "acceptance": "Quote the line of T. Negative: T is not defined."}) + "\n", encoding="utf-8")

    def lineage():
        fake = Loci()
        assert _cli(monkeypatch, fake, "--write", "--rewrites", str(inputs / "rewrites")) == 0
        capsys.readouterr()
        return {s["metadata"]["node"]: s["metadata"].get("rewrite_of") for s in fake.stores
                if s["metadata"]["kind"] == "goal"}
    assert lineage() == {1: None, 2: 1, 3: None, 10: None}
    (inputs / "staging").mkdir()
    lane = scorecard._task_lanes().get(7, "task-7")
    (inputs / "staging" / f"{lane}.jsonl").write_text(json.dumps(
        {"path": "src/other.c", "sha256": "0" * 64, "size": 1, "source": "x"}) + "\n", encoding="utf-8")
    assert lineage() == {1: None, 2: None, 3: None, 10: None}            # src/clock.c is not staged: returned
