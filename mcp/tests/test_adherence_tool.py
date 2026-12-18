"""policy_adherence_record reports what was written: an id that is not a safe store key is not written and the
tool says recorded=false (it used to say true unconditionally).

Mutation run: mcp/server.py back to ``"recorded": True`` -> test_an_unsafe_id_is_reported_not_recorded goes red.
"""
import json

import server


def _call(policy_id):
    return json.loads(server.policy_adherence_record(
        policy_id=policy_id, call_id="c1", tier_requested="light", model_requested="a", model_used="b",
        was_downgraded=True, r_cor=0.9))


def test_an_unsafe_id_is_reported_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    assert _call("../escape") == {"recorded": False, "policy_id": "../escape", "call_id": "c1"}
    assert sorted(p.name for p in tmp_path.rglob("*.jsonl")) == []


def test_a_safe_id_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCI_ADHERENCE_DIR", str(tmp_path / "adh"))
    assert _call("pol-ok") == {"recorded": True, "policy_id": "pol-ok", "call_id": "c1"}
    assert sorted(p.name for p in tmp_path.rglob("*.jsonl")) == ["pol-ok.jsonl"]
