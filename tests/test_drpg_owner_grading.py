"""Owner-only grading (PR #564 review fixes 4).

A re-review reproduced that anyone could steer any policy: an unidentified caller demoted it with five empty,
truncated or invalid-JSON answers; an identified stranger demoted it by labelling its own ok calls 0.0; a stranger
re-promoted a demoted policy through probation calls.  Identities are free, so counting distinct callers does not
help.  Now a policy records its owners when stored (metadata.owners, from the transport-bound caller), each
adherence row records whether its caller was bound, and evolution grades only the rows (and labels) of a bound
owner.  Everything else is kept and counted as ``unowned_caller_calls``.

Every negative test has a positive twin with the same calls made by the bound owner.  Mutation runs are listed in
the PR body ("Review fixes 4: owner-only grading").
"""
import asyncio
import json
import sys

import pytest

from loci.adherence import AdherenceStore, PolicyAdherenceRecord, read_labels, record_label
from loci.drpg import TrajectoryStore, evolve_policy
from loci.policy import PolicyBackend
from tests.test_drpg_local_loop import (  # noqa: F401  (home and call are fixtures)
    ON_PROBATION, OWNER, REPO, _graded_records, _Recorder, _policy, _records, call, home,
)


def _evolve(home, pid):
    return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                         adherence_dir=home / "adherence")


def _meta(home, pid):
    m = PolicyBackend(home / "policies").load(pid).metadata
    return m.status, m.version


def _decision(out):
    return out["action"], out["steps_analyzed"], out["unowned_caller_calls"]


# ---------------------------------------------------------------------------
# an unidentified caller cannot demote; the owner's same answers do
# ---------------------------------------------------------------------------

_BAD_ANSWERS = {
    "empty": dict(rec=lambda: _Recorder(content=""), kw={}),
    "truncated": dict(rec=lambda: _Recorder(content="word " * 200, finish_reason="length"),
                      kw={"max_tokens": 256, "content": "Write 10,000 words."}),
    "invalid_json": dict(rec=lambda: _Recorder(content="not json"),
                         kw={"temperature": 2.0, "response_format": {"type": "json_object"}}),
}


@pytest.mark.parametrize("outcome", sorted(_BAD_ANSWERS))
def test_an_unknown_caller_cannot_demote(home, call, monkeypatch, outcome):
    monkeypatch.delenv("HERMES_AGENT_ID", raising=False)
    _policy(home, "p1")
    case = _BAD_ANSWERS[outcome]
    for _ in range(5):
        call(rec=case["rec"](), model="medium-tier", policy_id="p1", bound_as=None, **case["kw"])
    assert [(r["context"]["caller"], r["context"]["caller_bound"], r["context"]["outcome"])
            for r in _records(home, "p1")] == [("unknown", False, outcome)] * 5
    out = _evolve(home, "p1")
    assert _decision(out) == ("keep", 0, 5)
    assert _meta(home, "p1") == ("active", 1)


@pytest.mark.parametrize("outcome", sorted(_BAD_ANSWERS))
def test_the_owners_bad_answers_demote(home, call, outcome):
    _policy(home, "p1")
    case = _BAD_ANSWERS[outcome]
    for _ in range(5):
        call(rec=case["rec"](), model="medium-tier", policy_id="p1", bound_as=OWNER, **case["kw"])
    assert [(r["context"]["caller"], r["context"]["caller_bound"], r["context"]["outcome"])
            for r in _records(home, "p1")] == [(OWNER, True, outcome)] * 5
    out = _evolve(home, "p1")
    assert _decision(out) == ("demote", 5, 0)
    assert _meta(home, "p1") == ("demoted", 2)


def test_an_unbound_caller_named_like_the_owner_is_not_graded(home, call, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_ID", OWNER)            # self-asserted: the owner's name with no token
    _policy(home, "p2")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p2", bound_as=None)
    assert {(r["context"]["caller"], r["context"]["caller_bound"]) for r in _records(home, "p2")} == {(OWNER, False)}
    assert _decision(_evolve(home, "p2")) == ("keep", 0, 5)
    assert _meta(home, "p2") == ("active", 1)


def test_the_same_id_bound_by_the_transport_is_graded(home, call, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_ID", OWNER)
    _policy(home, "p2")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p2", bound_as=OWNER)
    assert {(r["context"]["caller"], r["context"]["caller_bound"]) for r in _records(home, "p2")} == {(OWNER, True)}
    assert _decision(_evolve(home, "p2")) == ("demote", 5, 0)


def test_a_bound_stranger_is_not_graded(home, call):
    _policy(home, "p3")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p3", bound_as="stranger")
    assert _decision(_evolve(home, "p3")) == ("keep", 0, 5)
    assert _meta(home, "p3") == ("active", 1)


def test_a_co_owner_is_graded(home, call):
    _policy(home, "p3", owners=(OWNER, "stranger"))
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p3", bound_as="stranger")
    assert _decision(_evolve(home, "p3")) == ("demote", 5, 0)


# ---------------------------------------------------------------------------
# labels: only a bound owner
# ---------------------------------------------------------------------------

def _ok_calls(call, pid, bound_as):
    ids = []
    for i in range(5):
        out, _ = call(model="medium-tier", policy_id=pid, call_id=f"call-{100 + i}", bound_as=bound_as)
        ids.append(out["policy"]["call_id"])
    return ids


def test_a_stranger_cannot_label_and_cannot_demote(home, call):
    _policy(home, "p4")
    for cid in _ok_calls(call, "p4", "stranger"):
        assert record_label(home / "adherence", "p4", cid, 0.0, "stranger", caller_bound=True, owners=[OWNER]) == \
            (False, "not_owner: stranger does not own policy p4")
    assert read_labels(home / "adherence", "p4") == []
    assert _decision(_evolve(home, "p4")) == ("keep", 0, 5)
    assert _meta(home, "p4") == ("active", 1)


def test_the_owner_labels_its_own_calls_and_demotes(home, call):
    _policy(home, "p4")
    for cid in _ok_calls(call, "p4", OWNER):
        assert record_label(home / "adherence", "p4", cid, 0.0, OWNER, caller_bound=True, owners=[OWNER]) == \
            (True, "labelled")
    assert [e["r_cor"] for e in read_labels(home / "adherence", "p4")] == [0.0] * 5
    assert _decision(_evolve(home, "p4")) == ("demote", 5, 0)
    assert _meta(home, "p4") == ("demoted", 2)


def test_an_unbound_owner_name_cannot_label(home, call):
    _policy(home, "p4")
    [cid, *_] = _ok_calls(call, "p4", OWNER)
    assert record_label(home / "adherence", "p4", cid, 0.0, OWNER, caller_bound=False, owners=[OWNER]) == \
        (False, "unbound_caller: agent-a is not authenticated by the transport; only a token-bound owner may label")
    assert read_labels(home / "adherence", "p4") == []
    # twin: bound, the same label is written
    assert record_label(home / "adherence", "p4", cid, 0.0, OWNER, caller_bound=True, owners=[OWNER]) == \
        (True, "labelled")


def test_a_removed_owners_calls_and_labels_no_longer_count(home, call):
    _policy(home, "p4")
    cids = _ok_calls(call, "p4", OWNER)
    for cid in cids:
        record_label(home / "adherence", "p4", cid, 0.0, OWNER, caller_bound=True, owners=[OWNER])
    pol = PolicyBackend(home / "policies").load("p4")
    pol.metadata.owners = ["someone-else"]
    PolicyBackend(home / "policies").store(pol)
    assert _decision(_evolve(home, "p4")) == ("keep", 0, 5)


# ---------------------------------------------------------------------------
# probation: a stranger cannot re-promote; the owner can
# ---------------------------------------------------------------------------

def _demoted_by_owner(home, call, pid):
    _policy(home, pid)
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id=pid, bound_as=OWNER)
    assert _evolve(home, pid)["action"] == "demote"


def test_a_stranger_cannot_re_promote_through_probation(home, call):
    _demoted_by_owner(home, call, "p6")
    for _ in range(5):
        out, _ = call(model="medium-tier", policy_id="p6", call_id=ON_PROBATION, bound_as="stranger")
        assert out["policy"]["probation"] is True
    assert _decision(_evolve(home, "p6")) == ("keep", 0, 5)
    assert _meta(home, "p6") == ("demoted", 2)


def test_the_owner_re_promotes_through_probation(home, call):
    _demoted_by_owner(home, call, "p6")
    for _ in range(5):
        out, _ = call(model="medium-tier", policy_id="p6", call_id=ON_PROBATION, bound_as=OWNER)
        assert out["policy"]["probation"] is True
    assert _decision(_evolve(home, "p6")) == ("promote", 5, 0)
    assert _meta(home, "p6") == ("active", 3)


# ---------------------------------------------------------------------------
# a policy without owners grades nothing, and says so
# ---------------------------------------------------------------------------

def test_a_legacy_policy_without_owners_is_kept_with_no_owner(home, call):
    _policy(home, "p7", owners=())
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p7", bound_as=OWNER)
    out = _evolve(home, "p7")
    assert (*_decision(out), out["no_owner"], out["reason"]) == \
        ("keep", 0, 5, True, "no_owner: the policy has no owners, so none of its 5 governed calls is graded")
    assert _meta(home, "p7") == ("active", 1)


def test_the_same_policy_with_an_owner_decides(home, call):
    _policy(home, "p7")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="p7", bound_as=OWNER)
    out = _evolve(home, "p7")
    assert (*_decision(out), out["no_owner"], "reason" in out) == ("demote", 5, 0, False, False)


def test_a_legacy_policy_file_without_the_owners_key_loads_with_none(home):
    pol = _policy(home, "p8")
    path = home / "policies" / "p8.json"
    data = json.loads(path.read_text())
    del data["metadata"]["owners"]
    path.write_text(json.dumps(data))
    from loci import policy as policy_mod
    policy_mod._POLICY_CACHE.invalidate("p8")
    assert PolicyBackend(home / "policies").load("p8").metadata.owners == []
    assert pol.metadata.owners == [OWNER]           # twin: a fresh _policy has its owner


# ---------------------------------------------------------------------------
# promote of an already-active policy writes nothing
# ---------------------------------------------------------------------------

def test_promoting_an_active_policy_keeps_its_version(home, call):
    _policy(home, "p9")
    before = (home / "policies" / "p9.json").read_bytes()
    for _ in range(5):
        call(model="medium-tier", policy_id="p9", bound_as=OWNER)
    for _ in range(3):                              # nightly, three nights in a row
        out = _evolve(home, "p9")
        assert (out["action"], out["already_active"]) == ("keep", True)
    assert (home / "policies" / "p9.json").read_bytes() == before
    assert _meta(home, "p9") == ("active", 1)


def test_promoting_a_demoted_policy_bumps_its_version_once(home, call):
    _demoted_by_owner(home, call, "p9")
    for _ in range(5):
        call(model="medium-tier", policy_id="p9", call_id=ON_PROBATION, bound_as=OWNER)
    out = _evolve(home, "p9")
    assert (out["action"], "already_active" in out) == ("promote", False)
    assert _meta(home, "p9") == ("active", 3)


# ---------------------------------------------------------------------------
# the report counts unowned calls
# ---------------------------------------------------------------------------

def _row(store, i, caller, bound):
    store.record(PolicyAdherenceRecord(
        policy_id="pr", call_id=f"c{i}", tier_requested="standard", model_requested="m", model_used="m",
        was_downgraded=False, r_cor=1.0, r_step=-0.01,
        context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                 "caller": caller, "caller_bound": bound}))


def test_the_report_counts_only_owner_calls(home):
    store = AdherenceStore(home / "adherence")
    for i in range(3):
        _row(store, i, "stranger", True)
    for i in range(3, 5):
        _row(store, i, OWNER, False)
    for i in range(5, 11):
        _row(store, i, OWNER, True)
    report = store.compute_report("pr", owners=[OWNER])
    assert (report["record_count"], report["unowned_caller_count"], report["no_owner"]) == (6, 5, False)
    # twin: without owners (the legacy view) every governed call counts
    assert "unowned_caller_count" not in store.compute_report("pr")
    assert store.compute_report("pr")["record_count"] == 11
    none = store.compute_report("pr", owners=[])
    assert (none["record_count"], none["unowned_caller_count"], none["no_owner"], none["recommendation"]) == \
        (0, 11, True, "insufficient_data")


# ---------------------------------------------------------------------------
# where the owners and the binding come from
# ---------------------------------------------------------------------------

@pytest.fixture
def identity(monkeypatch):
    sys.path.insert(0, str(REPO / "mcp"))
    import caller_identity
    return caller_identity


def test_caller_binding_is_bound_only_from_the_transport(identity, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_ID", "proc")
    assert identity.caller_binding() == ("proc", False)
    with identity.bound("tok-agent"):
        assert identity.caller_binding() == ("tok-agent", True)
    monkeypatch.delenv("HERMES_AGENT_ID")
    assert identity.caller_binding() == ("unknown", False)


@pytest.fixture
def store_tool(home, identity):
    from tools import policy_tools

    class Server:
        tools = {}

        def tool(self):
            return lambda fn: self.tools.setdefault(fn.__name__, fn)

    server = Server()
    policy_tools.register(server)

    def go(bound_as=None, **kw):
        with identity.bound(bound_as):
            return json.loads(asyncio.run(server.tools["policy_store"](title="t", **kw)))
    return go


def test_policy_store_records_the_bound_caller_as_owner(home, store_tool):
    out = store_tool(bound_as="tok-agent")
    assert out["owners"] == ["tok-agent"]
    assert PolicyBackend(home / "policies").load(out["policy_id"]).metadata.owners == ["tok-agent"]


def test_policy_store_by_a_bound_caller_adds_listed_owners(home, store_tool):
    out = store_tool(bound_as="tok-agent", owners=["ops", "tok-agent", "ops"])
    assert PolicyBackend(home / "policies").load(out["policy_id"]).metadata.owners == ["tok-agent", "ops"]


def test_policy_store_by_an_unbound_caller_cannot_list_owners(home, store_tool, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_ID", "tok-agent")
    assert store_tool(owners=["tok-agent"]) == {"error": (
        "owners can only be set by a transport-bound caller (a per-agent token, LOCI_MCP_AGENT_TOKENS); "
        "nothing was stored")}
    assert list((home / "policies").glob("*.json")) == []


def test_policy_store_by_an_unbound_caller_stores_no_owner(home, store_tool, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_ID", "tok-agent")
    out = store_tool()
    assert (out["status"], out["owners"]) == ("stored", [])
    assert PolicyBackend(home / "policies").load(out["policy_id"]).metadata.owners == []


@pytest.mark.parametrize("bad", ["", "  ", "unknown", 7])
def test_policy_store_refuses_an_unusable_owner(home, store_tool, bad):
    assert store_tool(bound_as="tok-agent", owners=[bad]) == {"error": f"invalid owner {bad!r}; nothing was stored"}
    assert list((home / "policies").glob("*.json")) == []


# ---------------------------------------------------------------------------
# Review fixes 5
# ---------------------------------------------------------------------------

def _flood(home, call, pid, n, bound_as="stranger"):
    """*n* refused calls (context over the standard limit): no model runs, a row is still written."""
    for _ in range(n):
        out, rec = call(model="medium-tier", policy_id=pid, content="x" * 9000, bound_as=bound_as)
        assert rec.models == []


def test_a_stranger_refusal_flood_does_not_evict_the_owners_rows(home, call, monkeypatch):
    from loci import adherence as adh
    monkeypatch.setattr(adh, "append_bounded",
                        lambda path, line, max_rows=50, keep_rotated=5, _real=adh.append_bounded:
                        _real(path, line, max_rows=50, keep_rotated=keep_rotated))
    _policy(home, "pf")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="pf", bound_as=OWNER)
    _flood(home, call, "pf", 120)
    _flood(home, call, "pf", 5, bound_as=None)
    assert [r["context"]["caller"] for r in _graded_records(home, "pf")] == [OWNER] * 5
    assert list((home / "adherence").glob("pf.jsonl.*")) == []
    assert len(list((home / "adherence" / "unowned").glob("pf.jsonl.*"))) == 2     # the flood rotated its own file
    out = _evolve(home, "pf")
    # 125 refusals, rotated at 50 rows: the live side file holds the last 25, and only those are counted
    assert (out["action"], out["steps_analyzed"], out["refused_calls"]) == ("demote", 5, 25)


def test_without_a_flood_the_owners_rows_demote(home, call):
    _policy(home, "pf")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="pf", bound_as=OWNER)
    out = _evolve(home, "pf")
    assert (out["action"], out["steps_analyzed"], out["refused_calls"]) == ("demote", 5, 0)


def test_stranger_and_refusal_rows_go_to_the_unowned_file(home, call):
    _policy(home, "pf")
    call(model="medium-tier", policy_id="pf", bound_as="stranger")              # ran, not an owner
    call(model="medium-tier", policy_id="pf", bound_as=None)                    # ran, unbound
    _flood(home, call, "pf", 1, bound_as=OWNER)                                  # the owner's refusal
    call(model="medium-tier", policy_id="pf", bound_as=OWNER)                   # the owner's graded call
    unowned = [json.loads(line) for line in (home / "adherence" / "unowned" / "pf.jsonl").read_text().splitlines()]
    assert [(r["context"]["caller"], r["context"]["outcome"]) for r in unowned] == \
        [("stranger", "ok"), ("agent-a", "ok"), (OWNER, "context_over_limit")]
    assert [unowned[1]["context"]["caller_bound"]] == [False]
    assert [(r["context"]["caller"], r["context"]["outcome"]) for r in _graded_records(home, "pf")] == [(OWNER, "ok")]
    out = _evolve(home, "pf")
    assert (out["steps_analyzed"], out["refused_calls"], out["unowned_caller_calls"]) == (1, 1, 2)
    report = AdherenceStore(home / "adherence").compute_report("pf", min_records=1, owners=[OWNER])
    assert (report["record_count"], report["refused_count"], report["unowned_caller_count"]) == (1, 1, 2)


def test_owner_rows_alone_still_rotate(home, call, monkeypatch):
    from loci import adherence as adh
    monkeypatch.setattr(adh, "append_bounded",
                        lambda path, line, max_rows=3, keep_rotated=5, _real=adh.append_bounded:
                        _real(path, line, max_rows=3, keep_rotated=keep_rotated))
    _policy(home, "pf")
    for _ in range(4):
        call(model="medium-tier", policy_id="pf", bound_as=OWNER)
    assert sorted(p.name for p in (home / "adherence").glob("pf.jsonl*")) == ["pf.jsonl", "pf.jsonl.1"]
    assert not (home / "adherence" / "unowned").exists()


def test_a_stranger_label_for_its_unowned_call_is_refused_not_a_manual_row(home, call):
    sys.path.insert(0, str(REPO / "mcp"))
    import caller_identity
    import server
    _policy(home, "pf")
    out, _ = call(model="medium-tier", policy_id="pf", bound_as="stranger")
    cid = out["policy"]["call_id"]
    with caller_identity.bound("stranger"):
        res = json.loads(server.policy_adherence_record(
            policy_id="pf", call_id=cid, tier_requested="standard", model_requested="m", model_used="m",
            was_downgraded=False, r_cor=0.0))
    assert (res["recorded"], res["status"]) == (False, "not_owner")
    assert not (home / "adherence" / "manual").exists()
    # twin: an owner's own call is labelled
    out, _ = call(model="medium-tier", policy_id="pf", bound_as=OWNER, call_id="call-30")
    with caller_identity.bound(OWNER):
        res = json.loads(server.policy_adherence_record(
            policy_id="pf", call_id="call-30", tier_requested="standard", model_requested="m", model_used="m",
            was_downgraded=False, r_cor=0.0))
    assert res == {"recorded": True, "policy_id": "pf", "call_id": "call-30", "label": True}


def test_a_row_bound_as_unknown_is_never_an_owner_row():
    from loci.adherence import is_owner_row

    def rec(caller):
        return PolicyAdherenceRecord(policy_id="p", call_id="c", tier_requested="s", model_requested="m",
                                     model_used="m", was_downgraded=False, r_cor=1.0, r_step=-0.01,
                                     context={"caller": caller, "caller_bound": True})
    assert is_owner_row(rec("unknown"), {"unknown"}) is False
    assert is_owner_row(rec("a2a-agent"), {"a2a-agent"}) is True       # twin


def test_a_caller_bound_as_unknown_is_unbound(identity):
    with identity.bound("unknown"):
        assert identity.caller_binding() == ("unknown", False)
    with identity.bound("a2a-agent"):                                    # twin
        assert identity.caller_binding() == ("a2a-agent", True)


def test_policy_store_by_a_caller_bound_as_unknown_stores_no_owner(home, store_tool):
    out = store_tool(bound_as="unknown")
    assert (out["status"], out["owners"]) == ("stored", [])
    assert store_tool(bound_as="unknown", owners=["ops"])["error"].startswith(
        "owners can only be set by a transport-bound caller")
    out = store_tool(bound_as="a2a-agent")                               # twin
    assert out["owners"] == ["a2a-agent"]


def test_promoting_an_active_policy_is_reported_as_keep(home, call):
    _policy(home, "pk")
    for _ in range(5):
        call(model="medium-tier", policy_id="pk", bound_as=OWNER)
    out = _evolve(home, "pk")
    assert (out["action"], out["reason"], out["already_active"]) == \
        ("keep", "already_active: the score would promote, but the policy is already active", True)
    assert _meta(home, "pk") == ("active", 1)


def test_the_nightly_does_not_count_an_active_policy_as_promoted(home, call):
    from tests.test_drpg_local_loop import _nightly
    _policy(home, "pk")
    _demoted_by_owner(home, call, "pd")
    for _ in range(5):
        call(model="medium-tier", policy_id="pk", bound_as=OWNER)
        call(model="medium-tier", policy_id="pd", call_id=ON_PROBATION, bound_as=OWNER)
    module = _nightly()
    code = module.main(["--loci-home", str(home), "--log", str(home / "nightly.jsonl")])
    summary = json.loads((home / "nightly.jsonl").read_text().splitlines()[-1])
    assert (code, summary["promoted"], summary["kept"]) == (0, 1, 1)
    assert sorted((r["policy_id"], r["action"]) for r in summary["results"]) == [("pd", "promote"), ("pk", "keep")]


def test_rows_in_the_unowned_file_stay_ungraded_after_their_caller_becomes_an_owner(home, call):
    # The side file is outside the graded window by construction: adding an owner later does not reach back into it.
    _policy(home, "pu")
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="pu", bound_as="stranger")
    pol = PolicyBackend(home / "policies").load("pu")
    pol.metadata.owners = [OWNER, "stranger"]
    PolicyBackend(home / "policies").store(pol)
    assert _decision(_evolve(home, "pu")) == ("keep", 0, 5)
    # twin: the same caller's calls made while it is an owner are graded
    for _ in range(5):
        call(rec=_Recorder(content=""), model="medium-tier", policy_id="pu", bound_as="stranger")
    assert _decision(_evolve(home, "pu")) == ("demote", 5, 5)


# ---------------------------------------------------------------------------
# Review fixes 6
# ---------------------------------------------------------------------------

def _gov_row(i, caller, bound, outcome, ts, r_cor=0.0):
    return PolicyAdherenceRecord(
        policy_id="ps", call_id=f"s{i}", tier_requested="standard", model_requested="m", model_used="m",
        was_downgraded=False, r_cor=r_cor, r_step=-0.01, timestamp=ts,
        context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": outcome,
                 "caller": caller, "caller_bound": bound})


def _owner_rows_then(home, side_ts):
    _policy(home, "ps")
    store = AdherenceStore(home / "adherence")
    for i in range(5):
        store.record(_gov_row(i, OWNER, True, "empty", f"2026-07-01T00:00:0{i}+00:00"))
    if side_ts:
        store.record_unowned(_gov_row(9, "stranger", True, "ok", side_ts, r_cor=1.0))
    assert _evolve(home, "ps")["action"] == "demote"
    return PolicyBackend(home / "policies").load("ps").metadata.status_since


def test_a_newer_stranger_row_does_not_move_the_demotion_stamp(home):
    # the stamp is the newest *graded* row read: a side-file row is never read as a step, so it must not stamp
    assert _owner_rows_then(home, "2026-07-09T00:00:00+00:00") == "2026-07-01T00:00:04+00:00"


def test_without_a_side_row_the_stamp_is_the_owners_newest_row(home):
    assert _owner_rows_then(home, None) == "2026-07-01T00:00:04+00:00"


def _small_side_file(monkeypatch):
    from loci import adherence as adh
    monkeypatch.setattr(adh, "append_bounded",
                        lambda path, line, max_rows=3, keep_rotated=5, _real=adh.append_bounded:
                        _real(path, line, max_rows=3, keep_rotated=keep_rotated))


def _label_tool(cid, bound_as, pid="pf"):
    sys.path.insert(0, str(REPO / "mcp"))
    import caller_identity
    import server
    with caller_identity.bound(bound_as):
        return json.loads(server.policy_adherence_record(
            policy_id=pid, call_id=cid, tier_requested="standard", model_requested="m", model_used="m",
            was_downgraded=False, r_cor=0.0))


def test_a_label_for_a_call_rotated_out_of_the_side_file_is_rotated_out(home, call, monkeypatch):
    _small_side_file(monkeypatch)
    _policy(home, "pf")
    for i in range(4):
        call(model="medium-tier", policy_id="pf", bound_as="stranger", call_id=f"call-{40 + i}")
    assert [p.name for p in (home / "adherence" / "unowned").glob("pf.jsonl.*")] == ["pf.jsonl.1"]
    assert _label_tool("call-40", "stranger") == {
        "recorded": False, "policy_id": "pf", "call_id": "call-40", "status": "rotated_out",
        "error": "call call-40 has rotated out of the evolution window; not labelled"}
    assert not (home / "adherence" / "manual").exists()
    # twin: a call still in the live side file is refused as not_owner, also without a manual row
    assert _label_tool("call-43", "stranger")["status"] == "not_owner"
    assert not (home / "adherence" / "manual").exists()


def test_the_owner_cannot_label_its_refused_or_ungraded_call(home, call):
    from loci.litellm_client import LLMHTTPError
    _policy(home, "pf")
    call(model="medium-tier", policy_id="pf", content="x" * 9000, bound_as=OWNER, call_id="call-50")   # refused
    call(rec=_Recorder(exc=LLMHTTPError(503, "down")), model="medium-tier", policy_id="pf", bound_as=OWNER,
         call_id="call-51")                                                                            # error
    assert _label_tool("call-50", OWNER) == {
        "recorded": False, "policy_id": "pf", "call_id": "call-50", "status": "not_graded",
        "error": "not_graded: call call-50 was context_over_limit; refused and ungraded calls cannot be labelled"}
    assert _label_tool("call-51", OWNER) == {
        "recorded": False, "policy_id": "pf", "call_id": "call-51", "status": "not_graded",
        "error": "not_graded: call call-51 was error; refused and ungraded calls cannot be labelled"}
    assert not (home / "adherence" / "labels").exists()
    assert not (home / "adherence" / "manual").exists()
    # twin: the owner's graded call is labelled
    call(model="medium-tier", policy_id="pf", bound_as=OWNER, call_id="call-52")
    assert _label_tool("call-52", OWNER)["label"] is True


def _active_promoting(home, owners, unowned_rows):
    _policy(home, "pn", owners=owners)
    store = TrajectoryStore(home / "trajectories")
    for i in range(5):
        store.push("pn", {"step": i, "action": "SEARCH", "reward": {
            "r_ret": 1.0, "r_mem": 0.0, "r_ovp": 0.0, "r_bkp": 0.0, "r_ref": 0.0, "r_step": 0.0, "r_cor": 1.0}})
    side = AdherenceStore(home / "adherence")
    for i in range(unowned_rows):
        side.record_unowned(PolicyAdherenceRecord(
            policy_id="pn", call_id=f"u{i}", tier_requested="standard", model_requested="m", model_used="m",
            was_downgraded=False, r_cor=1.0, r_step=-0.01,
            context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                     "caller": "stranger", "caller_bound": True}))
    return _evolve(home, "pn")


def test_an_active_policy_without_owners_keeps_the_no_owner_reason(home):
    out = _active_promoting(home, (), 3)
    assert (out["action"], out["already_active"], out["no_owner"], out["reason"]) == \
        ("keep", True, True, "no_owner: the policy has no owners, so none of its 3 governed calls is graded")


def test_an_active_owned_policy_reports_already_active(home):
    out = _active_promoting(home, (OWNER,), 3)
    assert (out["action"], out["already_active"], out["no_owner"], out["reason"]) == \
        ("keep", True, False, "already_active: the score would promote, but the policy is already active")


# ---------------------------------------------------------------------------
# Review fixes 7
# ---------------------------------------------------------------------------

def test_a_new_owner_cannot_label_its_call_from_before_it_owned_the_policy(home, call):
    _policy(home, "pl")
    call(model="medium-tier", policy_id="pl", bound_as="late", call_id="call-60")      # not an owner yet: unowned/
    pol = PolicyBackend(home / "policies").load("pl")
    pol.metadata.owners = [OWNER, "late"]
    PolicyBackend(home / "policies").store(pol)
    assert record_label(home / "adherence", "pl", "call-60", 0.0, "late", caller_bound=True,
                        owners=[OWNER, "late"]) == \
        (False, "not_graded: call call-60 was made while its caller did not own the policy; it is never graded")
    assert _label_tool("call-60", "late", pid="pl")["status"] == "not_graded"
    assert read_labels(home / "adherence", "pl") == []
    # twin: the same caller's call made as an owner is labelled
    call(model="medium-tier", policy_id="pl", bound_as="late", call_id="call-61")
    assert record_label(home / "adherence", "pl", "call-61", 0.0, "late", caller_bound=True,
                        owners=[OWNER, "late"]) == (True, "labelled")


def test_an_owner_does_not_learn_the_outcome_of_another_callers_call(home, call):
    _policy(home, "pl", owners=(OWNER, "co"))
    call(model="medium-tier", policy_id="pl", content="x" * 9000, bound_as="co", call_id="call-62")   # refused
    assert record_label(home / "adherence", "pl", "call-62", 0.0, OWNER, caller_bound=True,
                        owners=[OWNER, "co"]) == (False, "caller mismatch: call call-62 was made by co")
    # twin: the caller that made it learns it was refused
    assert record_label(home / "adherence", "pl", "call-62", 0.0, "co", caller_bound=True,
                        owners=[OWNER, "co"]) == \
        (False, "not_graded: call call-62 was context_over_limit; refused and ungraded calls cannot be labelled")
