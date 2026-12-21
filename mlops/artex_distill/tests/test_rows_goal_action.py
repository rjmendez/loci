"""Type 1 goal_next_action: provider / unknown models excluded and counted, local-model steps kept."""
import copy

from mlops.artex_distill import fixtures as F
from mlops.artex_distill import rows_goal_action as R
from mlops.artex_distill.config import sha256_hex
from mlops.artex_distill.provenance import UsageIndex, build_shingles
from mlops.artex_distill.rows_common import Accounting

from ._util import cfg as make_cfg, pinned

ROUTER_AS_LOCAL = F.CONFIG["model_registry.toml"].replace('class = "router_mixed"', 'class = "local_open_weight"')


def _cov():
    regs = F.registry_rows()
    return regs["T-FW-D"] + regs["T-FW-E"] + F.coverage_rows()


def _run(tmp_path, tables=None, shingles=None, **cfg_over):
    t = tables or F.artex_tables()
    c = make_cfg(tmp_path, **cfg_over)
    acct = Accounting()
    sh = build_shingles([r["text"] for r in t["provider_text"]]) if shingles is None else shingles
    rows, steps = R.build(t["activity"], t["tasks"], t["exploration_nodes"], t["exploration_edges"],
                          UsageIndex(t["llm_usage"], c), c, pinned(tmp_path), _cov(), sh, acct, "tree0001")
    return rows, steps, acct


def test_each_step_gets_one_counted_reason(tmp_path):
    rows, _, acct = _run(tmp_path)
    s = acct.summary()
    assert s["candidates"] == {"goal_next_action": 7}
    assert s["emitted"] == {"goal_next_action": 2}
    assert s["excluded"] == {"goal_next_action": {
        "ambiguous_router_alias": 1, "provider_text_echo": 1, "tool_pair_missing": 1,
        "unknown_model:no_call_match": 1, "unknown_model:worker_unmapped": 1}}
    acct.check()
    assert [r["row_id"] for r in rows] == ["task:13#goal_next_action#11", "task:13#goal_next_action#13"]


def test_local_model_row_has_descriptor_history_and_target_exactly(tmp_path):
    rows, _, _ = _run(tmp_path)
    r = rows[1]
    assert r["input"] == {
        "goal": {"goal_node_id": 1001, "anchor_file": "zynq/egress/demo_clock.c", "anchor_symbol": "demo_clock_rate",
                 "subsystem": "zynq", "claim_key": "a1b2c3d4"},
        "history": [{"tool": "read_file", "args": {"path": "zynq/egress/demo_clock.c"},
                     "result_head": f"{F.MARKER} int demo_clock_rate(int div) returns 48000 over div",
                     "result_sha256": "bca194021d38a73aa495f140486a580c40a534f2dd7a5e249c698bf268e94b35",
                     "is_error": False}]}
    assert r["target"] == {"tool": "grep", "args": {"pattern": "demo_clock_rate", "dir": "zynq"}}
    assert r["label"]["value"] == "met_eligible"
    assert r["provenance"]["/target/args"] == {"class": "local_model", "producer": sha256_hex(F.LOCAL_MODEL),
                                               "model_sha256": sha256_hex(F.LOCAL_MODEL),
                                               "source_ref": "artex:activity:13"}
    # the goal prose never enters the row
    assert "egress path" not in str(r) and "divide the base rate" not in str(r)


def test_router_step_is_excluded_but_passes_the_model_check_when_registered_local(tmp_path):
    _, steps, acct = _run(tmp_path)
    assert acct.excluded[("goal_next_action", "artex:activity")]["ambiguous_router_alias"] == 1
    assert [s["reason"] for s in steps if s["activity_id"] == 15] == ["ambiguous_router_alias"]
    # positive twin: same step, alias registered as a local open-weight model -> next check decides
    _, steps2, acct2 = _run(tmp_path / "twin", model_registry=ROUTER_AS_LOCAL)
    ex = acct2.excluded[("goal_next_action", "artex:activity")]
    assert "ambiguous_router_alias" not in ex
    assert ex["no_outcome_label"] == 1                       # goal 1002 is still open
    assert [s["class"] for s in steps2 if s["activity_id"] == 15] == ["local_model"]


def test_open_goal_gets_a_label_once_its_state_is_terminal(tmp_path):
    t = F.artex_tables()
    for n in t["exploration_nodes"]:
        if n["id"] == 1002:
            n["state"] = "failed"
            n["goal_text"] = "G2 | text | Path: zynq/egress/demo_wire.c:demo_wire_mode | Acceptance: -"
    rows, _, _ = _run(tmp_path, tables=t, model_registry=ROUTER_AS_LOCAL)
    assert {r["row_id"]: r["label"]["value"] for r in rows}["task:14#goal_next_action#15"] == "not_met"


def test_echoed_goal_text_in_args_is_excluded_and_kept_without_the_echo(tmp_path):
    _, _, acct = _run(tmp_path)
    assert acct.excluded[("goal_next_action", "artex:activity")]["provider_text_echo"] == 1
    assert acct.excluded_ids["provider_text_echo"] == [
        {"row_type": "goal_next_action", "source": "artex:activity", "ids": ["activity:23"], "n": 1}]
    rows, _, _ = _run(tmp_path / "twin", shingles=set())
    assert "task:13#goal_next_action#23" in [r["row_id"] for r in rows]


def test_tool_use_without_result_is_excluded_and_kept_once_paired(tmp_path):
    _, _, acct = _run(tmp_path)
    assert acct.excluded_ids["tool_pair_missing"][0]["ids"] == ["activity:19"]
    t = F.artex_tables()
    t["activity"].append({"id": 20, "exploration_id": 130, "node_id": None, "worker": "tool", "kind": "tool_result",
                          "tool": None, "tool_use_id": "tu19", "is_error": True, "detail": "x", "call_id": None,
                          "created_at": F.ts(26.1)})
    t["llm_usage"].append({"id": 6, "ts": F.ts(25.8), "task_id": "13", "worker": "planner-w",
                           "model": F.LOCAL_MODEL, "status": "ok"})
    rows, _, acct2 = _run(tmp_path / "twin", tables=t)
    assert "tool_pair_missing" not in acct2.excluded[("goal_next_action", "artex:activity")]
    r = {r["row_id"]: r for r in rows}["task:13#goal_next_action#19"]
    # 17 is a pair from an unmapped worker: it stays in history with its args dropped
    assert [(h["tool"], h["args"]) for h in r["input"]["history"]] == [
        ("read_file", {"path": "zynq/egress/demo_clock.c"}), ("grep", {"pattern": "demo_clock_rate", "dir": "zynq"}),
        ("list_dir", None)]


def test_history_args_of_an_unknown_model_step_are_dropped_not_kept(tmp_path):
    t = F.artex_tables()
    t["llm_usage"].append({"id": 7, "ts": F.ts(27.8), "task_id": "13", "worker": "planner-w",
                           "model": F.LOCAL_MODEL, "status": "ok"})
    t["activity"] += [
        {"id": 31, "exploration_id": 130, "node_id": 2001, "worker": "planner", "kind": "tool_use", "tool": "list_dir",
         "tool_use_id": "tu31", "is_error": False, "detail": '{"path": "pl"}', "call_id": None, "created_at": F.ts(28)},
        {"id": 32, "exploration_id": 130, "node_id": None, "worker": "tool", "kind": "tool_result", "tool": None,
         "tool_use_id": "tu31", "is_error": False, "detail": "sw", "call_id": None, "created_at": F.ts(28.1)}]
    rows, _, acct = _run(tmp_path, tables=t)
    r = {r["row_id"]: r for r in rows}["task:13#goal_next_action#31"]
    ghost = r["input"]["history"][2]
    assert ghost == {"tool": "list_dir", "args": None, "result_head": f"{F.MARKER} egress pl",
                     "result_sha256": "4f55df591948531d9910b59dc7ae22e52890da80bd61fe0c8c7c859e9d5ce920",
                     "is_error": False}
    assert acct.field_dropped["goal_next_action"]["history_args:unknown_model:worker_unmapped"] == 1
    assert r["input"]["history"][0]["args"] == {"path": "zynq/egress/demo_clock.c"}


def test_goal_link_through_facts_and_missing_link(tmp_path):
    g = R.GoalGraph(F.artex_tables()["exploration_nodes"], F.artex_tables()["exploration_edges"])
    assert g.goal_of(2001) == (1001, None)
    assert g.goal_of(1002) == (1002, None)
    assert g.goal_of(None) == (None, "no_goal_link")
    nodes = copy.deepcopy(F.artex_tables()["exploration_nodes"])
    edges = F.artex_tables()["exploration_edges"] + [{"src_id": 3001, "dst_id": 1002, "rel": "serves"}]
    assert R.GoalGraph(nodes, edges).goal_of(2001) == (None, "ambiguous_goal_link")


def test_outcome_label_rule(tmp_path):
    c = make_cfg(tmp_path)
    eligible = {"pre_close_eligible": True, "span_shas": [["a", "1", "b"]]}
    assert R.outcome_label("met", [eligible], c) == "met_eligible"
    assert R.outcome_label("met", [{"pre_close_eligible": False, "span_shas": []}], c) == "met"
    assert R.outcome_label("met", [], c) == "evidence_unlinked"
    assert R.outcome_label("met", [dict(eligible, evidence_unlinked=True)], c) == "evidence_unlinked"
    assert R.outcome_label("failed", [eligible], c) == "not_met"
    assert R.outcome_label("open", [eligible], c) is None
