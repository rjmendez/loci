"""Off-policy evaluation: no claim without support; exact estimator values where there is support."""
from mlops.artex_distill.router import ope, policy, report
from mlops.artex_distill.router.fixtures import synth_row

INC, ALT = "m-incumbent", "z-cheap"
UNIVERSE = {INC, ALT}


def _rows():
    """Cell X (planner) and cell Y (compactor), the same training data: 40 incumbent (36 ok, $0.01) and
    30 cheaper (all ok, $0). Eval: X logged the incumbent only (30 calls, 27 ok); Y logged 30 incumbent
    (27 ok) and 30 cheaper (29 ok)."""
    uid, train, ev = [0], [], []

    def add(dst, ts, worker, arm, ok, cost):
        uid[0] += 1
        dst.append(synth_row(uid[0], ts, worker, arm, success=ok, cost=cost, latency=2.0))
    for w in ("planner", "compactor"):
        for i in range(40):
            add(train, i, w, INC, 1 if i < 36 else 0, 0.01)
        for i in range(30):
            add(train, 100 + i, w, ALT, 1, 0.0)
        for i in range(30):
            add(ev, 10_000 + i, w, INC, 1 if i < 27 else 0, 0.01)
    for i in range(30):
        add(ev, 20_000 + i, "compactor", ALT, 1 if i < 29 else 0, 0.0)
    return train, ev


def test_ope_no_claim_on_unsupported_cell():
    train, ev = _rows()
    pol = policy.fit(train, ev, UNIVERSE)
    x = pol.cells[("artex-planner|-", False)]
    assert (x.chosen, x.reason) == (INC, "kept_incumbent:unsupported:n_eval<30")
    rep = report.evaluate(pol, train, ev, seed=7, n_boot=0)
    assert rep["unsupported"] == [{"cell": "artex-planner|-", "reason": "n_eval<30", "pi_value": None, "n_eval": 30}]
    cell_x = next(c for c in rep["cells"] if c["cell"] == "artex-planner|-")
    assert (cell_x["status"], cell_x["pi"]) == ("unsupported:n_eval<30", None)
    assert "artex-planner|-" not in [c["cell"] for c in rep["claims"]]
    assert pol.mapping["artex-planner|-"] == INC


def test_ope_twin_supported_cell_has_exact_values():
    train, ev = _rows()
    pol = policy.fit(train, ev, UNIVERSE)
    rep = report.evaluate(pol, train, ev, seed=7, n_boot=0)
    assert [c["cell"] for c in rep["claims"]] == ["artex-compactor|-"]
    y = rep["claims"][0]
    assert (y["pi_arm"], y["incumbent"], y["changed"], y["n_eval"]) == (ALT, INC, True, 60)
    # pi_b(z|s) = 30/70 on train; SNIPS = replay = mean of the 30 logged z outcomes = 29/30
    assert y["pi"]["snips"] == {"success": 0.966667, "cost_usd": 0.0, "latency_s": 2.0}
    assert y["pi"]["replay"] == {"success": 0.966667, "cost_usd": 0.0, "latency_s": 2.0}
    # DR: q(s,z) = 1.0; 1 + (1/60) * (7/3) * (-1) = 0.961111
    assert y["pi"]["dr"]["success"] == 0.961111
    assert y["logged"] == {"success": 0.933333, "cost_usd": 0.005, "latency_s": 2.0}
    assert rep["overall_gain_supported_cells"]["snips"] == {"success": 0.033333, "cost_usd": -0.005, "latency_s": 0.0}
    assert rep["supported_share"] == {"of_eval": 0.666667, "of_non_tool_eval": 0.666667,
                                      "supported_eval_calls": 60, "eval_calls": 90, "non_tool_eval_calls": 90}
    assert pol.mapping == {"artex-compactor|-": ALT, "artex-planner|-": INC, "*": INC}


def test_bootstrap_ci_brackets_point_and_is_seeded():
    train, ev = _rows()
    pol = policy.fit(train, ev, UNIVERSE)
    a = report.evaluate(pol, train, ev, seed=7, n_boot=200)
    b = report.evaluate(pol, train, ev, seed=7, n_boot=200)
    ci = a["claims"][0]["ci95"]["value"]["snips"]["success"]
    assert ci == b["claims"][0]["ci95"]["value"]["snips"]["success"]
    assert ci[0] <= 0.966667 <= ci[1] and ci[0] < ci[1]


def test_temporal_split_last_30_percent():
    rows = [synth_row(i, float(i), "planner", INC) for i in range(10)]
    rows.append(dict(synth_row(99, 0.5, "planner", INC), train_eligible=False))
    train, ev, at = ope.temporal_split(rows, None, 0.3)
    assert ([r["usage_id"] for r in train], [r["usage_id"] for r in ev], at) == (list(range(7)), [7, 8, 9], 7.0)


def test_second_cheapest_arm_chosen_when_cheapest_lacks_support():
    """Cheapest alternative z1 was never logged in eval; the next one, y2, has support. pi picks y2 and the
    cell is a claim -- z1's support failure is kept in the table but does not mark the cell unsupported."""
    uid, train, ev = [0], [], []

    def add(dst, ts, arm, ok, cost):
        uid[0] += 1
        dst.append(synth_row(uid[0], ts, "planner", arm, success=ok, cost=cost, latency=2.0))
    for i in range(40):
        add(train, i, INC, 1 if i < 36 else 0, 0.01)
    for i in range(30):
        add(train, 100 + i, "z1-cheapest", 1, 0.0)
        add(train, 200 + i, "y2-cheaper", 1, 0.005)
        add(ev, 10_000 + i, INC, 1, 0.01)
        add(ev, 20_000 + i, "y2-cheaper", 1, 0.005)
    pol = policy.fit(train, ev, {INC, "z1-cheapest", "y2-cheaper"})
    c = pol.cells[("artex-planner|-", False)]
    assert (c.chosen, c.reason, c.unsupported) == ("y2-cheaper", "chosen", "unsupported:n_eval<30")
    rep = report.evaluate(pol, train, ev, seed=7, n_boot=0)
    assert ([cl["cell"] for cl in rep["claims"]], rep["unsupported"]) == (["artex-planner|-"], [])
    assert rep["claims"][0]["pi"]["snips"] == {"success": 1.0, "cost_usd": 0.005, "latency_s": 2.0}


# ------------------------------------------------------------------ hard support gates, one pair each

def _support_case(train_spec, eval_spec):
    """train_spec / eval_spec: [(arm, level, ctx, count)] for cell planner. Returns ope.support(ALT, ...)."""
    uid, train, ev = [0], [], []
    for dst, spec, base in ((train, train_spec, 0), (ev, eval_spec, 10_000)):
        for arm, level, ctx, count in spec:
            for _ in range(count):
                uid[0] += 1
                dst.append(synth_row(uid[0], base + uid[0], "planner", arm, level=level, ctx=ctx))
    return ope.support(ALT, ev, train, ope.Behaviour(train))


def test_support_rejects_low_propensity_stratum():
    # pi_b(ALT|s) = 1/40 = 0.025 < CLIP; 30 eval calls and equal weights, so n, ESS and SMD all pass
    why, diag = _support_case([(INC, 0, 1000, 39), (ALT, 0, 1000, 1)],
                              [(ALT, 0, 1000, 30), (INC, 0, 1000, 10)])
    assert why == "pi_b<0.05"
    assert (diag["n_eval"], diag["min_pi_b"], diag["ess"], diag["smd"]) == (30, 0.025, 30.0, 0.0)


def test_support_twin_propensity_at_clip_passes():
    why, diag = _support_case([(INC, 0, 1000, 38), (ALT, 0, 1000, 2)],
                              [(ALT, 0, 1000, 30), (INC, 0, 1000, 10)])
    assert why is None
    assert (diag["min_pi_b"], diag["ess"], diag["smd"]) == (0.05, 30.0, 0.0)


def test_support_rejects_low_effective_sample_size():
    # strata level 0 (pi_b 0.5, weight 2) and level 1 (pi_b 0.05, weight 20): ESS = 240^2/4080 = 14.117647
    why, diag = _support_case([(INC, 0, 1000, 20), (ALT, 0, 1000, 20), (INC, 1, 1000, 38), (ALT, 1, 1000, 2)],
                              [(ALT, 0, 1000, 20), (ALT, 1, 1000, 10)])
    assert why == "ess<30"
    assert (diag["n_eval"], diag["min_pi_b"], diag["ess"]) == (30, 0.05, 14.118)


def test_support_twin_equal_weights_give_full_ess():
    why, diag = _support_case([(INC, 0, 1000, 20), (ALT, 0, 1000, 20), (INC, 1, 1000, 20), (ALT, 1, 1000, 20)],
                              [(ALT, 0, 1000, 20), (ALT, 1, 1000, 10)])
    assert why is None
    assert (diag["n_eval"], diag["min_pi_b"], diag["ess"]) == (30, 0.5, 30.0)


def _smd_case(inc_ctx):
    """ALT eval ctx 1000/1200 (mean 1100, sd 100); INC eval ctx pair ``inc_ctx``. One stratum, pi_b 0.5."""
    return _support_case([(INC, 0, 1000, 20), (ALT, 0, 1000, 20)],
                         [(ALT, 0, 1000, 15), (ALT, 0, 1200, 15), (INC, 0, inc_ctx[0], 5), (INC, 0, inc_ctx[1], 5)])


def test_support_rejects_covariate_imbalance():
    why, diag = _smd_case((1100, 1300))          # INC mean 1200: SMD = (1100 - 1200) / 100 = -1.0
    assert why == "smd>0.25"
    assert (diag["ess"], diag["smd"]) == (30.0, -1.0)


def test_support_twin_smd_at_limit_passes():
    why, diag = _smd_case((1025, 1225))          # INC mean 1125: SMD = -0.25, the limit itself
    assert why is None
    assert (diag["ess"], diag["smd"]) == (30.0, -0.25)

