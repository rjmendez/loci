"""Router joins and labels on the synthetic fixture (router/fixtures.py): exact counts, hand-computed."""
import hashlib
import json

import pytest

from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.router import fixtures as RF
from mlops.artex_distill.router import pipeline as P
from mlops.artex_distill.router.policy import arm_stats


def _run(tmp_path, ledger=None, tables=None):
    fx = RF.build(tmp_path / "fx", ledger=ledger, tables=tables)
    m, out = P.run_router(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, n_boot=0)
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    report = json.loads((out / "join_report.json").read_text(encoding="utf-8"))
    return m, out, rows, report


def _by_id(rows):
    return {r["usage_id"]: r for r in rows}


def test_join_counts_exact(tmp_path):
    m, _, rows, rep = _run(tmp_path)
    assert rep["ledger"]["methods"] == {"ambiguous": 1, "error_ts": 2, "exact": 7, "none": 1, "out_ts": 1}
    assert rep["ledger"]["ledger_orphan"] == 1
    assert rep["ledger"]["methods_by_status"] == {"error": {"error_ts": 2},
                                                  "ok": {"ambiguous": 1, "exact": 7, "none": 1, "out_ts": 1}}
    assert rep["ledger"]["ledger_orphan_by_error_class"] == {"ok": 1}
    assert rep["ledger"]["pool"] == 13                       # the other key alias is not in the pool
    assert rep["context"] == {"exact": 11, "none": 1}
    assert rep["ledger_bad_json"] == 1
    assert [_by_id(rows)[i]["join"]["call_id"] for i in range(1, 9)] == ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]
    by_src = m["accounting"]["by_source"]["router_call"]
    assert by_src["artex:llm_usage"] == {"candidates": 12, "emitted": 8, "excluded": {
        "ambiguous_ledger_match": 1, "governor_reject": 1, "no_deployment": 1, "no_ledger_match": 1}}
    assert by_src["loci:cost_ledger"] == {"candidates": 1, "emitted": 0, "excluded": {"ledger_bad_json": 1}}
    for v in by_src.values():
        assert v["candidates"] == v["emitted"] + sum(v["excluded"].values())


def test_ambiguous_ledger_match_not_used(tmp_path):
    _, _, rows, rep = _run(tmp_path)
    r = _by_id(rows)[9]
    assert (r["join"]["ledger"], r["join"]["call_id"], r["exclusion"], r["train_eligible"]) == \
        ("ambiguous", None, "ambiguous_ledger_match", False)
    assert rep["ledger"]["ledger_tied_unclaimed"] == 2


def test_ambiguous_ledger_match_twin_shifted_row_is_exact(tmp_path):
    ledger = RF.ledger_rows()
    for e in ledger:
        if e["call_id"] == "L9b":
            e["ts"] -= 1.0                                   # 3 s before usage 9, L9a stays 2 s after
    _, _, rows, rep = _run(tmp_path, ledger=ledger)
    r = _by_id(rows)[9]
    assert (r["join"]["ledger"], r["join"]["call_id"], r["join"]["dt_s"], r["exclusion"]) == ("exact", "L9a", 2.0, None)
    assert rep["ledger"]["methods"] == {"error_ts": 2, "exact": 8, "none": 1, "out_ts": 1}
    assert rep["ledger"]["ledger_orphan"] == 2                # L9b is now unclaimed and not tied


def _eligible(rows, arm):
    return [r for r in rows if r["train_eligible"] and r["arm"] == arm]


def test_governor_reject_not_charged_to_arm(tmp_path):
    _, _, rows, _ = _run(tmp_path)
    assert _by_id(rows)[11]["exclusion"] == "governor_reject"
    assert _by_id(rows)[11]["arm"] == RF.ARM_B
    b = _eligible(rows, RF.ARM_B)
    assert [r["usage_id"] for r in b] == [5, 7]
    assert arm_stats(b).success == 1.0                        # 2/2; with the reject charged it would be 2/3


def test_governor_reject_twin_timeout_is_charged(tmp_path):
    tables = RF.artex_tables()
    tables["llm_usage_router"].append({"id": 13, "ts": RF.iso(1300), "task_id": "41", "exploration_id": 410,
                                       "worker": "worker", "status": "error", "latency_ms": 9, "input_tokens": 0,
                                       "output_tokens": 0, "cache_read": 0, "cache_write": 0})
    ledger = RF.ledger_rows() + [RF.led("L14", 1300.4, RF.ARM_B, group="local-tools", ok=False,
                                        error_class="Timeout", tools=True)]
    _, _, rows, _ = _run(tmp_path, ledger=ledger, tables=tables)
    r = _by_id(rows)[13]
    assert (r["join"]["ledger"], r["join"]["call_id"], r["exclusion"], r["labels"]["success"]) == \
        ("error_ts", "L14", None, 0)
    assert arm_stats(_eligible(rows, RF.ARM_B)).success == 2 / 3


def test_unmatched_counted_and_written(tmp_path):
    m, _, rows, _ = _run(tmp_path)
    assert len(rows) == m["accounting"]["by_source"]["router_call"]["artex:llm_usage"]["candidates"] == 12
    assert [(r["usage_id"], r["train_eligible"], r["exclusion"]) for r in rows] == [
        (1, True, None), (2, True, None), (3, True, None), (4, True, None), (5, True, None), (6, True, None),
        (7, True, None), (8, True, None), (9, False, "ambiguous_ledger_match"), (10, False, "no_ledger_match"),
        (11, False, "governor_reject"), (12, False, "no_deployment")]
    assert _by_id(rows)[10]["join"] == {"call_id": None, "context": "none", "dt_s": None, "goal_link": "no_step",
                                        "ledger": "none", "shadow": False, "steps": 0}


def test_tool_call_valid(tmp_path):
    _, _, rows, rep = _run(tmp_path)
    by = _by_id(rows)
    # usage 2: its step's result is_error=false and its args parse -> valid
    assert (by[2]["labels"]["tool_call_valid"], by[2]["labels"]["success"]) == (True, 1)
    # usage 3: its step's result is_error=true -> invalid, and a tool call that is invalid is not a success
    assert (by[3]["labels"]["tool_call_valid"], by[3]["labels"]["success"]) == (False, 0)
    # usage 6: a tool call with no matched step -> null, success from the ledger alone
    assert (by[6]["labels"]["tool_call_valid"], by[6]["labels"]["success"]) == (None, 1)
    assert rep["steps"] == {"step_linked": 2}
    assert (by[2]["labels"]["goal_outcome"], by[2]["features"]["goal_subsystem"]) == ("evidence_unlinked", "zynq")


def test_governor_level_and_shadow_fields(tmp_path):
    _, _, rows, rep = _run(tmp_path)
    by = _by_id(rows)
    assert [(by[i]["features"]["governor_level"], by[i]["governor_action"]) for i in (1, 11, 12)] == \
        [(0, "pass"), (1, "reject"), (2, "reject")]
    assert by[1]["shadow"] == {"chosen_arm": RF.ARM_A, "control_reason": "no_session", "decision_id": "d-L1",
                               "epsilon_reason": "tools", "greedy_arm": RF.ARM_A, "propensity": 1.0}
    assert by[8]["shadow"] is None
    assert rep["shadow"]["arm_universe"] == ["cli-fx", RF.ARM_A, RF.ARM_B]
    assert rep["shadow"]["bad_json"] == 1


def test_malformed_ledger_row_is_counted_not_fatal(tmp_path):
    bad = {"key_alias": RF.KEY, "group": "medium-tier", "ts": RF.T0 + 50}       # no call_id
    _, _, _, rep = _run(tmp_path, ledger=RF.ledger_rows() + [bad])
    assert (rep["ledger"]["malformed"], rep["ledger"]["pool"]) == (1, 13)
    assert rep["ledger"]["methods"] == {"ambiguous": 1, "error_ts": 2, "exact": 7, "none": 1, "out_ts": 1}


def test_malformed_twin_clean_ledger_counts_zero(tmp_path):
    _, _, _, rep = _run(tmp_path)
    assert (rep["ledger"]["malformed"], rep["ledger"]["pool"]) == (0, 13)


class BadLineRunner:
    """Delegates to the recording fake psql, then appends a non-JSON line to the named tables' output."""
    def __init__(self, inner, tables):
        self.inner, self.tables = inner, set(tables)

    def __call__(self, argv, stdin, timeout_s):
        res = self.inner(argv, stdin, timeout_s)
        table = stdin.decode("utf-8").splitlines()[0].removeprefix("-- extract: ").strip()
        if table in self.tables:
            return type(res)(res.returncode, res.stdout + b"{not json\n", res.stderr)
        return res


def _run_with_bad(tmp_path, tables):
    fx = RF.build(tmp_path / "fx")
    runner = BadLineRunner(fx.runner, tables)
    return P.run_router(fx.data_dir, "r1", fx.inputs, runner, config_dir=fx.config_dir, n_boot=0)


def test_bad_llm_context_line_is_counted_not_fatal(tmp_path):
    m, out = _run_with_bad(tmp_path, ["llm_context"])
    rep = json.loads((out / "join_report.json").read_text(encoding="utf-8"))
    assert rep["context_bad_json"] == 1
    assert rep["context"] == {"exact": 11, "none": 1}            # the join is unchanged by the skipped line
    assert m["sources"]["artex"]["llm_context"]["bad_json"] == 1
    assert m["sources"]["artex"]["llm_context"]["rows"] == 12


def test_clean_llm_context_counts_zero(tmp_path):
    m, _, _, rep = _run(tmp_path)
    assert rep["context_bad_json"] == 0
    assert m["sources"]["artex"]["llm_context"]["bad_json"] == 0


def test_bad_llm_usage_line_stays_fatal(tmp_path):
    with pytest.raises(ArtexDistillError, match=r"^extract llm_usage_router: line 13 is not a JSON object$"):
        _run_with_bad(tmp_path, ["llm_usage_router"])


def test_deploy_note_states_snapshot_role_and_rollback_restart_rules(tmp_path):
    _, out, _, _ = _run(tmp_path)
    note = (out / "deploy_note.md").read_text(encoding="utf-8").split("\n")
    assert ("- What the snapshot does: it supplies the canary's incumbent per cell (`_incumbent_of` / `arm_for`). "
            "It does not choose the served arm: the greedy choice among the safe arms still comes from the learned "
            "cells. Per non-tool cell (n_train, incumbent success):") in note
    assert "  - `artex-compactor|-`: n_train 1, incumbent `fx-hosted-alpha`, incumbent success 1.0, in mapping: False" in note
    assert "  - `artex-planner|-`: n_train 2, incumbent `fx-hosted-alpha`, incumbent success 1.0, in mapping: False" in note
    assert ("- Create the file named by `LOCI_ROUTER_PAUSE_FILE`: the canary stops acting at once, no restart "
            "needed.") in note
    assert ("- Unsetting `LOCI_ROUTER_SNAPSHOT` (or setting `LOCI_ROUTER_CANARY_SHARE=0`) needs a proxy restart "
            "(owner-only), unlike the PAUSE file.") in note
    assert not any("no restart needed for PAUSE" in ln for ln in note)


# ------------------------------------------------------------------ ledger rotation (<ledger>.1, .2, ...)

def test_ledger_rotation_sibling_restores_dropped_match(tmp_path):
    """L7 (usage 7's match) exists only in the rotated-out ledger.jsonl.1 sibling, not the current
    ledger.jsonl; the router must still join usage 7 against it by reading the rotation file."""
    dropped = [r for r in RF.ledger_rows() if r["call_id"] != "L7"]
    fx = RF.build(tmp_path / "fx", ledger=dropped)
    l7 = next(r for r in RF.ledger_rows() if r["call_id"] == "L7")
    rotated = fx.inputs.ledger.with_name(fx.inputs.ledger.name + ".1")
    rotated.write_text(RF._jsonl([l7]) + "{also bad\n", encoding="utf-8")
    m, out = P.run_router(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, n_boot=0)
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    rep = json.loads((out / "join_report.json").read_text(encoding="utf-8"))
    assert rep["ledger"]["methods"] == {"ambiguous": 1, "error_ts": 2, "exact": 7, "none": 1, "out_ts": 1}
    assert rep["ledger_bad_json"] == 2                          # 1 in ledger.jsonl, 1 in the rotated .1
    assert _by_id(rows)[7]["join"]["call_id"] == "L7"
    assert m["sources"]["ledger_rotations"] == [
        {"file": "loci_cost_ledger.jsonl.1", "lines": 2, "rows": 1, "bad_json": 1,
         "sha256": hashlib.sha256(rotated.read_bytes()).hexdigest()}]


def test_ledger_rotation_second_and_third_sibling_are_both_read(tmp_path):
    """.1 and .2 both exist (two rotations since the last run); both must be read, in order."""
    l7 = next(r for r in RF.ledger_rows() if r["call_id"] == "L7")
    l8 = next(r for r in RF.ledger_rows() if r["call_id"] == "L8")
    dropped = [r for r in RF.ledger_rows() if r["call_id"] not in ("L7", "L8")]
    fx = RF.build(tmp_path / "fx", ledger=dropped)
    fx.inputs.ledger.with_name(fx.inputs.ledger.name + ".1").write_text(RF._jsonl([l7]), encoding="utf-8")
    fx.inputs.ledger.with_name(fx.inputs.ledger.name + ".2").write_text(RF._jsonl([l8]), encoding="utf-8")
    m, out = P.run_router(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, n_boot=0)
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    rep = json.loads((out / "join_report.json").read_text(encoding="utf-8"))
    assert rep["ledger"]["methods"] == {"ambiguous": 1, "error_ts": 2, "exact": 7, "none": 1, "out_ts": 1}
    assert _by_id(rows)[7]["join"]["call_id"] == "L7"
    assert _by_id(rows)[8]["join"]["call_id"] == "L8"
    assert [s["file"] for s in m["sources"]["ledger_rotations"]] == [
        "loci_cost_ledger.jsonl.1", "loci_cost_ledger.jsonl.2"]


def test_ledger_rotation_absent_sibling_is_not_an_error(tmp_path):
    """The common case: no rotation has happened since the last run. load_sources must not require
    a .1 file to exist, and must report an empty rotation list rather than guessing or erroring."""
    m, _, _, rep = _run(tmp_path)
    assert m["sources"]["ledger_rotations"] == []
    assert rep["ledger"]["methods"] == {"ambiguous": 1, "error_ts": 2, "exact": 7, "none": 1, "out_ts": 1}


def test_ledger_max_rotations_zero_disables_rotation_reading(tmp_path):
    """--ledger-max-rotations 0 (or any explicit cap) must be honored: a .1 sibling that exists is
    deliberately not read, and usage 7 falls back to no_ledger_match exactly as it would with no
    rotation support at all."""
    dropped = [r for r in RF.ledger_rows() if r["call_id"] != "L7"]
    fx = RF.build(tmp_path / "fx", ledger=dropped)
    l7 = next(r for r in RF.ledger_rows() if r["call_id"] == "L7")
    fx.inputs.ledger.with_name(fx.inputs.ledger.name + ".1").write_text(RF._jsonl([l7]), encoding="utf-8")
    fx.inputs.ledger_max_rotations = 0
    m, out = P.run_router(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, n_boot=0)
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    assert m["sources"]["ledger_rotations"] == []
    assert _by_id(rows)[7]["exclusion"] == "no_ledger_match"
