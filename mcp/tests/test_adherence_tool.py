"""policy_adherence_record reports what was written: an id that is not a safe store key is not written and the
tool says recorded=false (it used to say true unconditionally).

Mutation run: mcp/server.py back to ``"recorded": True`` -> test_an_unsafe_id_is_reported_not_recorded goes red.
"""
import json

import caller_identity
import server


def _call(policy_id, bound_as="agent-a"):
    """The tool, called with *bound_as* as the transport-bound caller (None: unbound, HERMES_AGENT_ID fallback)."""
    with caller_identity.bound(bound_as):
        return json.loads(server.policy_adherence_record(
            policy_id=policy_id, call_id="c1", tier_requested="light", model_requested="a", model_used="b",
            was_downgraded=True, r_cor=0.9))


def _owned_policy(tmp_path, monkeypatch, owners=("agent-a",)):
    """Store pol-ok under a scratch LOCI_HOME with *owners* (the tool loads the owners from the policy store)."""
    from loci.policy import Policy, PolicyBackend
    monkeypatch.setenv("LOCI_HOME", str(tmp_path / "home"))
    pol = Policy(policy_id="pol-ok", title="pol-ok")
    pol.metadata.owners = list(owners)
    PolicyBackend().store(pol)


def test_an_unsafe_id_is_reported_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    assert _call("../escape") == {"recorded": False, "policy_id": "../escape", "call_id": "c1"}
    assert sorted(p.name for p in tmp_path.rglob("*.jsonl")) == []


def test_a_safe_id_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    assert _call("pol-ok") == {"recorded": True, "policy_id": "pol-ok", "call_id": "c1"}
    assert sorted(p.name for p in tmp_path.rglob("*.jsonl")) == ["pol-ok.jsonl"]


def _governed_row(base):
    from loci.adherence import AdherenceStore, PolicyAdherenceRecord
    AdherenceStore(base).record(PolicyAdherenceRecord(
        policy_id="pol-ok", call_id="c1", tier_requested="light", model_requested="a", model_used="b",
        was_downgraded=False, r_cor=1.0, r_step=-0.01,
        context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                 "caller": "agent-a", "caller_bound": True}))


def test_the_tool_labels_a_governed_call(tmp_path, monkeypatch):
    from loci.drpg import adherence_steps
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    _owned_policy(tmp_path, monkeypatch)
    _governed_row(tmp_path / "adh")
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=["agent-a"])] == [1.0]
    assert _call("pol-ok")["recorded"] is True                # label: call c1, r_cor 0.9
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=["agent-a"])] == [0.9]


def test_a_stranger_cannot_label_an_owners_call(tmp_path, monkeypatch):
    from loci.drpg import adherence_steps
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    _owned_policy(tmp_path, monkeypatch)
    _governed_row(tmp_path / "adh")
    assert _call("pol-ok", bound_as="stranger") == {
        "recorded": False, "policy_id": "pol-ok", "call_id": "c1", "status": "not_owner",
        "error": "not_owner: stranger does not own policy pol-ok"}
    assert not (tmp_path / "adh" / "labels").exists()
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=["agent-a"])] == [1.0]
    # twin: the bound owner's label is applied
    assert _call("pol-ok", bound_as="agent-a") == {"recorded": True, "policy_id": "pol-ok", "call_id": "c1",
                                                   "label": True}
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=["agent-a"])] == [0.9]


def test_an_unbound_caller_named_like_the_owner_cannot_label(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    monkeypatch.setenv("HERMES_AGENT_ID", "agent-a")         # self-asserted: the owner's name, no token
    _owned_policy(tmp_path, monkeypatch)
    _governed_row(tmp_path / "adh")
    assert _call("pol-ok", bound_as=None) == {
        "recorded": False, "policy_id": "pol-ok", "call_id": "c1", "status": "unbound_caller",
        "error": "unbound_caller: agent-a is not authenticated by the transport; only a token-bound owner may label"}
    assert not (tmp_path / "adh" / "labels").exists()
    # twin: the same id, bound by the transport, labels
    assert _call("pol-ok", bound_as="agent-a")["recorded"] is True


def test_a_policy_with_no_owner_takes_no_label(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    _owned_policy(tmp_path, monkeypatch, owners=())
    _governed_row(tmp_path / "adh")
    assert _call("pol-ok")["status"] == "not_owner"
    assert not (tmp_path / "adh" / "labels").exists()


def test_a_tool_row_alone_is_not_a_step(tmp_path, monkeypatch):
    from loci.drpg import adherence_steps
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    assert _call("pol-ok")["recorded"] is True
    assert adherence_steps("pol-ok", tmp_path / "adh") == []


def _governed_by(base, caller):
    from loci.adherence import AdherenceStore, PolicyAdherenceRecord
    AdherenceStore(base).record(PolicyAdherenceRecord(
        policy_id="pol-ok", call_id="c1", tier_requested="light", model_requested="a", model_used="b",
        was_downgraded=False, r_cor=1.0, r_step=-0.01,
        context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                 "caller": caller, "caller_bound": True}))


def test_the_tool_labels_only_the_callers_own_call(tmp_path, monkeypatch):
    from loci.drpg import adherence_steps
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    _owned_policy(tmp_path, monkeypatch, owners=("agent-a", "agent-b"))   # a co-owner still labels only its own
    _governed_by(tmp_path / "adh", "agent-a")
    owners = ["agent-a", "agent-b"]
    assert _call("pol-ok", bound_as="agent-b") == {"recorded": False, "policy_id": "pol-ok", "call_id": "c1",
                                                   "error": "caller mismatch: call c1 was made by agent-a"}
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=owners)] == [1.0]
    assert _call("pol-ok", bound_as="agent-a") == {"recorded": True, "policy_id": "pol-ok", "call_id": "c1",
                                                   "label": True}
    assert [s["reward"]["r_cor"] for s in adherence_steps("pol-ok", tmp_path / "adh", owners=owners)] == [0.9]


def test_manual_rows_never_touch_the_governed_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    monkeypatch.setenv("HERMES_AGENT_ID", "agent-a")
    _governed_by(tmp_path / "adh", "agent-a")
    governed = (tmp_path / "adh" / "pol-ok.jsonl").read_bytes()
    for i in range(10):
        out = json.loads(server.policy_adherence_record(
            policy_id="pol-ok", call_id=f"m{i}", tier_requested="light", model_requested="a", model_used="b",
            was_downgraded=True, r_cor=0.5))
        assert out == {"recorded": True, "policy_id": "pol-ok", "call_id": f"m{i}"}
    assert (tmp_path / "adh" / "pol-ok.jsonl").read_bytes() == governed
    assert len((tmp_path / "adh" / "manual" / "pol-ok.jsonl").read_text().splitlines()) == 10


def _rotate(base):
    main = base / "pol-ok.jsonl"
    main.rename(base / "pol-ok.jsonl.1")


def test_a_label_for_a_rotated_out_call_says_so(tmp_path, monkeypatch):
    from loci.adherence import AdherenceStore, PolicyAdherenceRecord
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    monkeypatch.setenv("HERMES_AGENT_ID", "agent-a")
    _governed_by(tmp_path / "adh", "agent-a")
    _rotate(tmp_path / "adh")
    AdherenceStore(tmp_path / "adh").record(PolicyAdherenceRecord(
        policy_id="pol-ok", call_id="c2", tier_requested="light", model_requested="a", model_used="b",
        was_downgraded=False, r_cor=1.0, r_step=-0.01,
        context={"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                 "caller": "agent-a"}))
    assert _call("pol-ok") == {"recorded": False, "policy_id": "pol-ok", "call_id": "c1", "status": "rotated_out",
                               "error": "call c1 has rotated out of the evolution window; not labelled"}
    assert not (tmp_path / "adh" / "manual").exists()
    assert not (tmp_path / "adh" / "labels").exists()


def test_a_label_for_a_call_in_the_window_is_applied(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    _owned_policy(tmp_path, monkeypatch)
    _governed_by(tmp_path / "adh", "agent-a")
    assert _call("pol-ok") == {"recorded": True, "policy_id": "pol-ok", "call_id": "c1", "label": True}
    assert not (tmp_path / "adh" / "manual").exists()


def test_a_rotated_file_with_a_bad_byte_still_reports_rotated_out(tmp_path, monkeypatch):
    from loci import adherence as adherence_mod
    monkeypatch.setattr(adherence_mod, "_ROTATED_CALLS", {})
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    monkeypatch.setenv("HERMES_AGENT_ID", "agent-a")
    _governed_by(tmp_path / "adh", "agent-a")
    main = tmp_path / "adh" / "pol-ok.jsonl"
    main.write_bytes(b"\xff\n" + main.read_bytes())
    _rotate(tmp_path / "adh")
    assert _call("pol-ok") == {"recorded": False, "policy_id": "pol-ok", "call_id": "c1", "status": "rotated_out",
                               "error": "call c1 has rotated out of the evolution window; not labelled"}
    assert not (tmp_path / "adh" / "manual").exists()
