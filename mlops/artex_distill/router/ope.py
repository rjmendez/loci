"""Off-policy evaluation of a per-cell deterministic policy against ARTEX's logged calls.

The logging policy (LiteLLM simple-shuffle/order + capability gate + governor) is close to
deterministic given the context, so positivity is not assumed: a cell's value for the trained policy
counts only when the support rule holds for the arm it picks.

* split: temporal holdout (last ``holdout_frac`` of train-eligible calls by ts; ``split_at`` overrides);
  a group-by-task split is the secondary check.
* stratum s = (cell, has_tools, ctx_bucket, governor_level); behaviour propensity
  pi_b(a|s) = n(s,a)/n(s) on the training split.
* estimators per outcome (success, cost_usd, latency_s): per-stratum replay, SNIPS (pi_b clipped at
  CLIP) with its ESS, DR with the per-stratum arm mean (training split) as the outcome model, and the
  logged value (the current policy).
* support rule (hard): picked arm n >= MIN_N in the eval split, every eval stratum pi_b >= CLIP,
  ESS >= MIN_N, |SMD of ctx_tokens| <= MAX_SMD, and the arm is not assigned by the governor.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from typing import Callable, Iterable, Mapping, Sequence

CLIP = 0.05
MIN_N = 30
MAX_SMD = 0.25
OUTCOMES = ("success", "cost_usd", "latency_s")
ESTIMATORS = ("replay", "snips", "dr")


def stratum(r: Mapping) -> tuple:
    f = r["features"]
    return (r["cell"], f["has_tools"], f["ctx_bucket"], f["governor_level"])


def group_key(r: Mapping) -> tuple[str, bool]:
    return (r["cell"], bool(r["features"]["has_tools"]))


def outcome(r: Mapping, k: str) -> float:
    return float(r["labels"].get(k) or 0.0)


# ------------------------------------------------------------------ splits

def temporal_split(rows: Sequence[Mapping], split_at: float | None, holdout_frac: float
                   ) -> tuple[list, list, float | None]:
    elig = sorted((r for r in rows if r["train_eligible"]), key=lambda r: (r["ts"], r["usage_id"]))
    if split_at is None:
        if not elig:
            return [], [], None
        k = int(math.floor(len(elig) * (1.0 - holdout_frac)))
        split_at = elig[k]["ts"] if k < len(elig) else math.inf
    train = [r for r in elig if r["ts"] < split_at]
    ev = [r for r in elig if r["ts"] >= split_at]
    return train, ev, split_at


def task_split(rows: Sequence[Mapping], seed: int, holdout_frac: float) -> tuple[list, list]:
    def is_eval(task: str) -> bool:
        h = hashlib.sha256(f"{seed}:{task}".encode("utf-8")).hexdigest()
        return int(h[:8], 16) / 2 ** 32 < holdout_frac
    elig = [r for r in rows if r["train_eligible"]]
    return [r for r in elig if not is_eval(r["task_id"])], [r for r in elig if is_eval(r["task_id"])]


# ------------------------------------------------------------------ behaviour and outcome models

class Behaviour:
    def __init__(self, train: Iterable[Mapping]):
        self.n: Counter = Counter()
        self.na: Counter = Counter()
        sums: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        for r in train:
            s = stratum(r)
            self.n[s] += 1
            self.na[(s, r["arm"])] += 1
            acc = sums[(s, r["arm"])]
            acc[0] += 1
            for i, k in enumerate(OUTCOMES, start=1):
                acc[i] += outcome(r, k)
        self.q = {key: {k: acc[i] / acc[0] for i, k in enumerate(OUTCOMES, start=1)} for key, acc in sums.items()}

    def p(self, s: tuple, a: str) -> float:
        return self.na[(s, a)] / self.n[s] if self.n[s] else 0.0


def smd(xs: Sequence[float], ys: Sequence[float]) -> float:
    if not xs or not ys:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs) / len(xs)
    vy = sum((y - my) ** 2 for y in ys) / len(ys)
    sd = math.sqrt((vx + vy) / 2.0)
    if sd == 0.0:
        return 0.0 if mx == my else math.inf
    return (mx - my) / sd


def _w(r: Mapping, arm: str, beh: Behaviour) -> float:
    return 1.0 / max(beh.p(stratum(r), arm), CLIP) if r["arm"] == arm else 0.0


def ess(rows: Sequence[Mapping], arm: str, beh: Behaviour) -> float:
    ws = [_w(r, arm, beh) for r in rows]
    s2 = sum(w * w for w in ws)
    # rounded: equal weights of 1/(3/7) give 29.999999999999996 for 30 calls
    return round((sum(ws) ** 2) / s2, 9) if s2 else 0.0


def support(arm: str, cell_eval: Sequence[Mapping], cell_train: Sequence[Mapping], beh: Behaviour
            ) -> tuple[str | None, dict]:
    """(None, diag) when the support rule holds for ``arm`` in this cell, else (reason, diag)."""
    n_eval = sum(1 for r in cell_eval if r["arm"] == arm)
    strata = sorted({stratum(r) for r in cell_eval}, key=repr)
    min_pb = min((beh.p(s, arm) for s in strata), default=0.0)
    e = ess(cell_eval, arm, beh)
    d = smd([r["features"]["ctx_tokens"] for r in cell_eval if r["arm"] == arm],
            [r["features"]["ctx_tokens"] for r in cell_eval if r["arm"] != arm])
    down = sum(1 for r in cell_train if r["arm"] == arm and r["governor_action"] == "downgrade")
    diag = {"n_eval": n_eval, "strata": len(strata), "min_pi_b": round(min_pb, 6), "ess": round(e, 3),
            "smd": None if math.isinf(d) else round(d, 6), "downgraded_train": down}
    if n_eval < MIN_N:
        return f"n_eval<{MIN_N}", diag
    if min_pb < CLIP:
        return f"pi_b<{CLIP}", diag
    if e < MIN_N:
        return f"ess<{MIN_N}", diag
    if not abs(d) <= MAX_SMD:
        return f"smd>{MAX_SMD}", diag
    if down:
        return "confounded:governor", diag
    return None, diag


# ------------------------------------------------------------------ estimators

def logged(rows: Sequence[Mapping], k: str) -> float | None:
    return sum(outcome(r, k) for r in rows) / len(rows) if rows else None


def replay(rows: Sequence[Mapping], arm: str, k: str) -> float | None:
    by_s: dict[tuple, list[Mapping]] = defaultdict(list)
    for r in rows:
        by_s[stratum(r)].append(r)
    total = 0.0
    for s, rs in by_s.items():
        served = [r for r in rs if r["arm"] == arm]
        if not served:
            return None
        total += (len(rs) / len(rows)) * (sum(outcome(r, k) for r in served) / len(served))
    return total if rows else None


def snips(rows: Sequence[Mapping], arm: str, beh: Behaviour, k: str) -> float | None:
    ws = [(_w(r, arm, beh), r) for r in rows]
    sw = sum(w for w, _ in ws)
    return sum(w * outcome(r, k) for w, r in ws) / sw if sw else None


def dr(rows: Sequence[Mapping], arm: str, beh: Behaviour, k: str) -> float | None:
    if not rows:
        return None
    total = 0.0
    for r in rows:
        q = beh.q.get((stratum(r), arm))
        if q is None:
            return None
        w = _w(r, arm, beh)
        total += q[k] + (w * (outcome(r, k) - q[k]) if w else 0.0)
    return total / len(rows)


ESTIMATOR_FN: dict[str, Callable] = {
    "replay": lambda rows, arm, beh, k: replay(rows, arm, k),
    "snips": snips, "dr": dr}


def values(rows: Sequence[Mapping], arm: str, beh: Behaviour) -> dict:
    out = {"logged": {k: logged(rows, k) for k in OUTCOMES}}
    for e, fn in ESTIMATOR_FN.items():
        out[e] = {k: fn(rows, arm, beh, k) for k in OUTCOMES}
    return out


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 6)


def rounded(v: dict) -> dict:
    return {e: {k: _r(x) for k, x in d.items()} for e, d in v.items()}


def _ci(xs: list[float]) -> list[float] | None:
    if not xs:
        return None
    xs = sorted(xs)
    lo = xs[int(math.floor(0.025 * (len(xs) - 1)))]
    hi = xs[int(math.ceil(0.975 * (len(xs) - 1)))]
    return [round(lo, 6), round(hi, 6)]


def bootstrap(cells: Mapping[str, tuple[Sequence[Mapping], str]], beh: Behaviour, seed: int, n_boot: int
              ) -> tuple[dict, dict]:
    """Percentile 95% CIs of each cell's value and gain (pi - logged) and of the eval-weighted overall
    gain, resampling each cell's eval rows independently. Returns (per_cell, overall)."""
    rng = random.Random(seed)
    per: dict[str, dict] = {c: {"value": defaultdict(list), "gain": defaultdict(list)} for c in cells}
    overall: dict = defaultdict(list)
    total_n = sum(len(rs) for rs, _ in cells.values())
    for _ in range(n_boot):
        acc: dict = defaultdict(float)
        complete: dict = defaultdict(lambda: True)
        for c, (rs, arm) in sorted(cells.items()):
            n = len(rs)
            sample = [rs[i] for i in rng.choices(range(n), k=n)]
            v = values(sample, arm, beh)
            for e in ESTIMATORS:
                for k in OUTCOMES:
                    x, lg = v[e][k], v["logged"][k]
                    if x is None:
                        complete[(e, k)] = False
                        continue
                    per[c]["value"][(e, k)].append(x)
                    per[c]["gain"][(e, k)].append(x - lg)
                    acc[(e, k)] += (n / total_n) * (x - lg)
        for e in ESTIMATORS:
            for k in OUTCOMES:
                if complete[(e, k)] and cells:
                    overall[(e, k)].append(acc[(e, k)])
    out_cells = {c: {part: {e: {k: _ci(d[part].get((e, k), [])) for k in OUTCOMES} for e in ESTIMATORS}
                     for part in ("value", "gain")} for c, d in per.items()}
    out_all = {e: {k: _ci(overall.get((e, k), [])) for k in OUTCOMES} for e in ESTIMATORS}
    return out_cells, out_all
