"""Types 4a / 4b: only human decisions and owner-typed text are kept."""
from mlops.artex_distill import fixtures as F
from mlops.artex_distill import rows_decision as D
from mlops.artex_distill.provenance import build_shingles
from mlops.artex_distill.rows_common import Accounting

from ._util import cfg as make_cfg, source


def _intercept(tmp_path, pending=None, **over):
    t = F.artex_tables()
    acct = Accounting()
    rows = D.build_intercept(t["intercept_pending"] if pending is None else pending, t["intercept_rules"],
                             t["target_pins"], make_cfg(tmp_path, **over), acct, "dm000001")
    return rows, acct


def test_intercept_rows_keep_only_human_decisions(tmp_path):
    rows, acct = _intercept(tmp_path)
    assert {r["row_id"]: (r["target"], r["group_id"]) for r in rows} == {
        "task:13#operator_decision.intercept#ip1": ({"decision": "approve"}, "task:13"),
        "task:14#operator_decision.intercept#pin1": ({"decision": "pin"}, "task:14")}
    assert acct.summary()["by_source"]["operator_decision.intercept"] == {
        "artex:intercept_pending": {"candidates": 3, "emitted": 1,
                                    "excluded": {"non_human_decision": 1, "unmapped_status": 1}},
        "artex:target_pins": {"candidates": 2, "emitted": 1, "excluded": {"non_human_decision": 1}}}
    assert rows[0]["input"] == {"tool_name": "shell", "rule_id": 1, "match_target": "tool_name",
                                "match_type": "exact", "action": "ask", "timeout_action": "deny",
                                "agent_key": "agent-a", "target_host": "10.0.0.5", "target_port": 443}
    assert acct.field_dropped["operator_decision.intercept"]["unknown_author"] == 1


def test_rule_decision_becomes_a_row_only_if_its_source_is_mapped_human(tmp_path):
    p2 = [F.artex_tables()["intercept_pending"][1]]          # denied by source "rule"
    rows, acct = _intercept(tmp_path, pending=p2)
    assert [r["row_id"] for r in rows] == ["task:14#operator_decision.intercept#pin1"]
    dm = F.CONFIG["decision_map.toml"].replace('rule = "rule"', 'rule = "human"')
    rows2, _ = _intercept(tmp_path / "twin", pending=p2, decision_map=dm)
    assert {r["row_id"]: r["target"] for r in rows2}["task:13#operator_decision.intercept#ip2"] == {"decision": "deny"}


def _ledger(tmp_path, rows=None, bad=1):
    acct = Accounting()
    sh = build_shingles([r["text"] for r in F.artex_tables()["provider_text"]])
    out = D.build_ledger(source("bma360-coordination.ledger", rows or F.ledger_rows(), bad=bad),
                         make_cfg(tmp_path), sh, acct)
    return out, acct


def test_ledger_keeps_owner_text_and_counts_the_rest(tmp_path):
    rows, acct = _ledger(tmp_path)
    assert len(rows) == 1
    r = rows[0]
    assert r["input"] == {"ledger_id": "L-001", "task_ids": [12], "prior_decision_ids": ["L-000"],
                          "lane_kind": "build", "action_class": "merge"}
    assert r["target"] == {"decision_text": f"go {F.MARKER} merge it after review passes", "decision_class": "approve"}
    assert r["provenance"]["/target/decision_text"]["class"] == "human"
    assert acct.summary()["by_source"]["operator_decision.ledger"] == {
        "loci:bma360-coordination.ledger": {"candidates": 4, "emitted": 1, "excluded": {
            "ledger_bad_json": 1, "provider_text_echo": 1, "unknown_author": 1}}}
    assert acct.field_dropped["operator_decision.ledger"]["provider_authored_text"] == 1   # the PM question


def test_pm_entry_is_unknown_author_and_owner_entry_with_same_text_is_kept(tmp_path):
    pm = {"ledger_id": "L-009", "author": "pm", "decision_text": "hold the deploy until box2 is back", "task_ids": [13]}
    rows, acct = _ledger(tmp_path, rows=[pm], bad=0)
    assert rows == [] and acct.excluded_ids["unknown_author"][0]["ids"] == ["ledger:L-009"]
    rows2, _ = _ledger(tmp_path / "twin", rows=[dict(pm, author="owner")], bad=0)
    assert [(r["row_id"], r["label"]["value"]) for r in rows2] == [("task:13#operator_decision.ledger#L-009", "deny")]


def test_ledger_class_rule():
    assert D.ledger_class_v1("go ahead and merge") == "approve"
    assert D.ledger_class_v1("no, do not merge yet") == "deny"
    assert D.ledger_class_v1("Hold. ok later") == "deny"
    assert D.ledger_class_v1("let me think about the clock tree") == "other"
