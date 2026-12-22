"""The per-cell trainer and the frozen snapshot."""
import copy

import pytest

from mlops.artex_distill.router import policy, report
from mlops.artex_distill.router.fixtures import synth_row

INC, ALT, PRICEY = "m-incumbent", "z-cheap", "a-pricey"
UNIVERSE = {INC, ALT, PRICEY, "cli-free"}


def _cell(worker, n_alt_train, *, tools=False, start=0, alt_ok=None, alt_latency=2.0):
    """Train: 40 incumbent calls (36 ok, $0.01), 5 pricier calls ($0.05), n_alt_train cheaper calls (all ok,
    $0). Eval (ts >= 10_000): 30 incumbent + 30 cheaper calls. One stratum, equal ctx sizes."""
    uid, train, ev = [start], [], []

    def add(dst, ts, arm, **kw):
        uid[0] += 1
        dst.append(synth_row(uid[0], ts, worker, arm, tools=tools, **kw))
    for i in range(40):
        add(train, i, INC, success=1 if i < 36 else 0, cost=0.01, latency=2.0)
    for i in range(5):
        add(train, 50 + i, PRICEY, cost=0.05, latency=2.0)
    for i in range(n_alt_train):
        add(train, 100 + i, ALT, success=1 if alt_ok is None or i < alt_ok else 0, cost=0.0, latency=alt_latency)
    for i in range(30):
        add(ev, 10_000 + i, INC, success=1 if i < 27 else 0, cost=0.01, latency=2.0)
        add(ev, 20_000 + i, ALT, success=1 if i < 29 else 0, cost=0.0, latency=2.0)
    return train, ev


def test_policy_keeps_incumbent_without_support():
    train, ev = _cell("planner", 29)
    pol = policy.fit(train, ev, UNIVERSE)
    c = pol.cells[("artex-planner|-", False)]
    assert (c.incumbent, c.chosen, c.reason) == (INC, INC, "kept_incumbent:n<30")
    assert pol.mapping == {"artex-planner|-": INC, "*": INC}
    assert pol.candidates == [PRICEY, INC, ALT]              # cli-* never a candidate


def test_policy_twin_n30_cheaper_equal_quality_is_chosen():
    train, ev = _cell("planner", 30)
    pol = policy.fit(train, ev, UNIVERSE)
    c = pol.cells[("artex-planner|-", False)]
    assert (c.incumbent, c.chosen, c.reason) == (INC, ALT, "chosen")
    assert pol.mapping == {"artex-planner|-": ALT, "*": INC}
    assert c.arms[ALT] == {"n": 30, "success": 1.0, "wilson": [0.886487, 1.0], "median_cost_usd": 0.0,
                           "median_latency_s": 2.0, "p95_latency_s": 2.0}
    assert c.support[ALT] == {"reason": None, "diag": {"n_eval": 30, "strata": 1, "min_pi_b": 0.4, "ess": 30.0,
                                                       "smd": 0.0, "downgraded_train": 0}}


def test_tool_cells_never_in_mapping():
    train, ev = _cell("worker", 30, tools=True)
    pol = policy.fit(train, ev, UNIVERSE)
    c = pol.cells[("artex-worker|-", True)]
    assert (c.chosen, c.reason) == (ALT, "chosen")             # the trainer would pick it ...
    assert pol.mapping == {"*": INC}                           # ... but a tool cell is never mapped
    rep = report.evaluate(pol, train, ev, seed=7, n_boot=0)
    assert [(e["cell"], e["status"]) for e in rep["cells"]] == [("artex-worker|-", "no_deploy_path")]
    assert [e["cell"] for e in rep["no_deploy_path"]] == ["artex-worker|-"]
    assert rep["no_deploy_path"][0]["support"][ALT]["reason"] is None
    assert rep["claims"] == [] and rep["unsupported"] == []


def test_tool_cells_twin_non_tool_cell_is_mapped():
    train, ev = _cell("worker", 30, tools=False)
    pol = policy.fit(train, ev, UNIVERSE)
    assert pol.mapping == {"artex-worker|-": ALT, "*": INC}


def test_governor_downgraded_arm_is_flagged_and_not_chosen():
    train, ev = _cell("planner", 30)
    for r in train:
        if r["arm"] == ALT:
            r["governor_action"] = "downgrade"
    pol = policy.fit(train, ev, UNIVERSE)
    c = pol.cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason, c.unsupported) == (INC, "kept_incumbent:unsupported:confounded:governor",
                                                   "unsupported:confounded:governor")
    rep = report.evaluate(pol, train, ev, seed=7, n_boot=0)
    assert rep["cells"][0]["flags"] == {ALT: "confounded:governor"}


def test_policy_rejects_arm_with_lower_wilson_bound():
    # incumbent 36/40 = 0.9; ALT 20/30 ok: Wilson lower 0.487801 < 0.9 - 0.02
    train, ev = _cell("planner", 30, alt_ok=20)
    c = policy.fit(train, ev, UNIVERSE).cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason) == (INC, "kept_incumbent:wilson_lo<incumbent-0.02")
    assert c.arms[ALT]["wilson"] == [0.487801, 0.807695]
    assert ALT not in c.support                    # stopped before the support rule


def test_policy_twin_arm_with_all_ok_passes_wilson_bound():
    train, ev = _cell("planner", 30, alt_ok=30)
    c = policy.fit(train, ev, UNIVERSE).cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason) == (ALT, "chosen")
    assert c.arms[ALT]["wilson"][0] == 0.886487


def test_policy_rejects_arm_with_p95_latency_over_twice_incumbent():
    train, ev = _cell("planner", 30, alt_latency=4.5)      # incumbent p95 2.0, limit 4.0
    c = policy.fit(train, ev, UNIVERSE).cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason) == (INC, "kept_incumbent:p95_latency>2x_incumbent")
    assert c.arms[ALT]["p95_latency_s"] == 4.5
    assert ALT not in c.support


def test_policy_twin_p95_latency_exactly_twice_incumbent_passes():
    train, ev = _cell("planner", 30, alt_latency=4.0)
    c = policy.fit(train, ev, UNIVERSE).cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason) == (ALT, "chosen")
    assert c.arms[ALT]["p95_latency_s"] == 4.0


def _inc_only(n, worker="planner"):
    return [synth_row(i + 1, i, worker, INC, cost=0.01) for i in range(n)], []


def test_cell_below_min_arm_n_is_left_out_of_mapping():
    train, ev = _inc_only(29)
    pol = policy.fit(train, ev, UNIVERSE)
    c = pol.cells[("artex-planner|-", False)]
    assert (c.n_train, c.chosen) == (29, INC)                   # the cell is fitted and reported ...
    assert pol.mapping == {"*": INC}                            # ... but not frozen: it falls back to '*'


def test_cell_twin_at_min_arm_n_is_in_mapping():
    train, ev = _inc_only(30)
    pol = policy.fit(train, ev, UNIVERSE)
    assert (pol.cells[("artex-planner|-", False)].n_train, pol.mapping) == (30, {"artex-planner|-": INC, "*": INC})


GOLDEN_MAPPING = {"artex-planner|-": "fx-local-beta", "artex-worker|-": "fx-hosted-alpha", "*": "fx-hosted-alpha"}


def test_snapshot_digest_golden():
    # digests produced once by loci_litellm.colony_router.freeze_snapshot (loci-litellm checkout d6f6f22)
    assert policy.freeze(policy.DEFAULT_CAPS, GOLDEN_MAPPING)["sha256"] == \
        "57b4e1223341bed46b28729e112432e81439c63b1178391f855b9e8960da7383"
    caps40 = dict(policy.DEFAULT_CAPS, daily_hard_cap_usd="40")
    assert policy.freeze(caps40, GOLDEN_MAPPING)["sha256"] == \
        "cffdedc1363868d0db14c6f5ad1bd1641db0d6ddfbc775347ca6965ca5bbc6f3"
    assert policy.freeze(policy.DEFAULT_CAPS, GOLDEN_MAPPING)["caps"] == {
        "daily_hard_cap_usd": "50", "provider_share": "0.45", "eps_max": "0.05", "control_share": "0.10",
        "canary_eps": "0.03", "lambda_max": "5.0", "min_arm_n": "30"}


def test_snapshot_rejects_edit():
    snap = policy.freeze(policy.DEFAULT_CAPS, GOLDEN_MAPPING)
    edited = copy.deepcopy(snap)
    edited["mapping"]["artex-worker|-"] = "fx-local-beta"
    with pytest.raises(policy.SnapshotInvalid, match="sha256"):
        policy.verify_snapshot(edited)


def test_snapshot_twin_unedited_verifies():
    snap = policy.freeze(policy.DEFAULT_CAPS, GOLDEN_MAPPING)
    assert policy.verify_snapshot(snap) == "57b4e1223341bed46b28729e112432e81439c63b1178391f855b9e8960da7383"


def test_snapshot_with_other_caps_is_rejected_by_default_envelope():
    snap = policy.freeze(dict(policy.DEFAULT_CAPS, daily_hard_cap_usd="40"), GOLDEN_MAPPING)
    with pytest.raises(policy.SnapshotInvalid, match="daily_hard_cap_usd.*differs"):
        policy.verify_snapshot(snap)
    assert policy.verify_snapshot(snap, dict(policy.DEFAULT_CAPS, daily_hard_cap_usd="40")) == snap["sha256"]
