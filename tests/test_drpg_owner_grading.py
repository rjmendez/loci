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
    ON_PROBATION, OWNER, REPO, _Recorder, _policy, _records, call, home,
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
        assert (out["action"], out["already_active"]) == ("promote", True)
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
