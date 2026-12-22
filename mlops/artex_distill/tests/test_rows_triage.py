"""Type 2 coverage_triage: structured input only, label from the real slate gate, every drop counted."""
from mlops.artex_distill import fixtures as F
from mlops.artex_distill import gate as G
from mlops.artex_distill import rows_triage as T
from mlops.artex_distill.anchors import verify_anchor
from mlops.artex_distill.rows_common import Accounting

from ._util import cfg as make_cfg, pinned, source

D1_SHA = "c9e9a8230fefca15fa9c73c2f11476e6e76c672d53d10ff88ffdbc83f5bbe107"


def _run(tmp_path, regs=None, cov_rows=None, cov_bad=0):
    regs = regs if regs is not None else F.registry_rows()
    srcs = [source(name, rows, bad=1 if name == "T-FW-E" else 0) for name, rows in regs.items()]
    cov = source("bma360-firmware-coverage", F.coverage_rows() if cov_rows is None else cov_rows, bad=cov_bad)
    acct = Accounting()
    rows, cases = T.build(srcs, cov, make_cfg(tmp_path), pinned(tmp_path), tmp_path / "work", acct, "tree0001")
    return rows, cases, acct


def test_rows_labels_and_counts(tmp_path):
    rows, cases, acct = _run(tmp_path, cov_bad=2)
    assert {r["row_id"]: r["target"] for r in rows} == {
        "task:10#coverage_triage#T-FW-D.G1": {"action": "pre_close", "finding_id": "T-FW-D#G1"},
        "task:10#coverage_triage#T-FW-D.G2": {"action": "submit_live", "reason": "span_changed_or_unverifiable"},
        "task:12#coverage_triage#T-FW-E.G1": {"action": "pre_close", "finding_id": "T-FW-E#G1"},
        "finding:f0000001#coverage_triage#f0000001": {"action": "submit_live", "reason": "no_eligible_match"}}
    assert {r["row_id"]: r["label"]["rule"] for r in rows} == {r["row_id"]: f"slate_gate@{G.SLATE_GATE_SHA256[:8]}"
                                                               for r in rows}
    s = acct.summary()
    assert s["by_source"]["coverage_triage"] == {
        "loci:bma360-firmware-coverage": {"candidates": 3, "emitted": 1, "excluded": {"coverage_bad_json": 2}},
        "registry:T-FW-D": {"candidates": 3, "emitted": 2, "excluded": {"anchor_unverified": 1}},
        "registry:T-FW-E": {"candidates": 2, "emitted": 1, "excluded": {"coverage_bad_json": 1}}}
    assert s["field_dropped"] == {"coverage_triage": {"anchor_symbol_unverifiable": 1, "provider_authored_text": 4}}
    acct.check()
    assert [c.row_id for c in cases] == [r["row_id"] for r in rows]


def test_input_is_structural_and_question_free(tmp_path):
    rows, _, _ = _run(tmp_path)
    r = rows[0]
    assert r["input"] == {
        "anchor": "zynq/egress/demo_clock.c:demo_clock_rate", "claim_key": "a1b2c3d4",
        "finding": {"acceptance_matches": True, "finding_id": "T-FW-D#G1", "anchor": "zynq/egress/demo_clock.c:demo_clock_rate",
                    "claim_key": "a1b2c3d4", "pre_close_eligible": True, "evidence_unlinked": False, "n_spans": 1},
        "spans": [{"path": "zynq/egress/demo_clock.c", "range": "3-5", "expected_sha256": D1_SHA,
                   "observed_sha256": D1_SHA}]}
    for row in rows:
        assert F.MARKER not in str(row)
    assert r["provenance"]["/input/spans/0/observed_sha256"]["class"] == "tool"
    assert r["provenance"]["/target"]["class"] == "gate"


def test_unverifiable_anchor_symbol_excluded_and_existing_symbol_kept(tmp_path):
    root = pinned(tmp_path)
    assert verify_anchor(root, "zynq/egress/demo_clock.c:no_such_symbol") is None
    a = verify_anchor(root, "zynq/egress/demo_clock.c:demo_clock_rate")
    assert (a.file, a.symbol, a.subsystem) == ("zynq/egress/demo_clock.c", "demo_clock_rate", "zynq")
    img = verify_anchor(root, "sharc_image/demo.ldr:core1:0x10")
    assert (img.file, img.symbol, img.text) == ("sharc_image/demo.ldr", None, "sharc_image/demo.ldr")
    assert verify_anchor(root, "../outside.c:x") is None
    assert verify_anchor(root, "zynq/egress/missing.c:demo_clock_rate") is None


def test_changed_span_goes_live_and_unchanged_span_pre_closes(tmp_path):
    regs = F.registry_rows()
    regs["T-FW-D"][1]["span_shas"] = [["zynq/egress/demo_wire.c", "2", F.span_sha(F.WIRE_C, 2, 2)]]
    rows, _, _ = _run(tmp_path, regs=regs)
    assert {r["row_id"]: r["target"]["action"] for r in rows}["task:10#coverage_triage#T-FW-D.G2"] == "pre_close"


def test_unmapped_registry_is_counted_not_dropped(tmp_path):
    regs = {"T-FW-Z": F.registry_rows()["T-FW-D"][:1]}
    rows, _, acct = _run(tmp_path, regs=regs, cov_rows=[])
    assert rows == []
    assert acct.summary()["by_source"]["coverage_triage"] == {
        "registry:T-FW-Z": {"candidates": 1, "emitted": 0, "excluded": {"no_group": 1}}}


def test_cut_row_types_are_counted(tmp_path):
    acct = Accounting()
    srcs = [source(n, rows) for n, rows in F.registry_rows().items()]
    check = T.count_cuts(srcs, source("cov", F.coverage_rows()), acct)
    assert check == {"registry_goals": 4, "with_coverage_record": 0}
    assert acct.summary()["excluded"] == {
        "goal_slate_join": {"row_type_cut:join_is_pure_function": 4},
        "hypothesis_outcome": {"row_type_cut:no_deterministic_comparator": 1}}
    cov = F.coverage_rows()[0] | {"anchor": F.registry_rows()["T-FW-D"][0]["anchor"], "claim_key": "A1B2C3D4"}
    assert T.count_cuts(srcs, source("cov", [cov]), Accounting()) == {"registry_goals": 4, "with_coverage_record": 1}
