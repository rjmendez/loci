"""Per-cell backend choice, frozen as a colony ``IncumbentSnapshot``.

Cell = ``artex-<worker>|-`` (ARTEX cannot send a tier), computed for has_tools true and false. Only
non-tool cells enter the mapping: the colony canary never routes a request that carries tools.

Per cell, walk the candidate arms cheapest first (median cost_usd, median latency_s, arm_id). Candidates
are served deployments in the colony arm universe (shadow ``safe_arms``), never ``cli-*``. The first
alternative that is cheaper than the incumbent (the modal served arm of the training split) and passes
all of

    n >= MIN_ARM_N  -  Wilson-95 lower(success) >= success_incumbent - 0.02
    p95 latency <= 2 x incumbent p95  -  the OPE support rule (ope.support)

is chosen; otherwise the incumbent is kept and the first failed condition is the reason. ``"*"`` maps
to the overall incumbent. A cell with fewer than MIN_ARM_N training calls is left out of the mapping, so
it falls back to ``"*"`` (a cell mean of a handful of calls is not an incumbent worth freezing).

``freeze`` reproduces ``loci_litellm.colony_router.freeze_snapshot`` byte for byte and
``verify_snapshot`` mirrors ``IncumbentSnapshot.load``'s checks (that source is read-only to us).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Mapping, Sequence

from ..errors import ArtexDistillError
from . import ope

MIN_ARM_N = 30
SUCCESS_MARGIN = 0.02
P95_FACTOR = 2.0
Z95 = 1.959963984540054
SNAPSHOT_VERSION = 1
MAX_SNAPSHOT_MAPPING = 4096
CAP_KEYS = ("daily_hard_cap_usd", "provider_share", "eps_max", "control_share", "canary_eps", "lambda_max",
            "min_arm_n")
DEFAULT_CAPS = {"daily_hard_cap_usd": "50", "provider_share": "0.45", "eps_max": "0.05", "control_share": "0.10",
                "canary_eps": "0.03", "lambda_max": "5.0", "min_arm_n": "30"}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / den, (mid + half) / den


def p95(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


@dataclass
class ArmStats:
    n: int
    success: float | None
    wilson: tuple[float, float]
    median_cost: float | None
    median_latency: float | None
    p95_latency: float | None

    def as_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 6)  # noqa: E731
        return {"n": self.n, "success": r(self.success), "wilson": [r(self.wilson[0]), r(self.wilson[1])],
                "median_cost_usd": r(self.median_cost), "median_latency_s": r(self.median_latency),
                "p95_latency_s": r(self.p95_latency)}


def arm_stats(rows: Sequence[Mapping]) -> ArmStats:
    n = len(rows)
    k = sum(int(r["labels"]["success"]) for r in rows)
    cost = [ope.outcome(r, "cost_usd") for r in rows]
    lat = [ope.outcome(r, "latency_s") for r in rows]
    return ArmStats(n, k / n if n else None, wilson(k, n), statistics.median(cost) if cost else None,
                    statistics.median(lat) if lat else None, p95(lat))


def modal_arm(rows: Sequence[Mapping]) -> str | None:
    c = Counter(r["arm"] for r in rows)
    if not c:
        return None
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


@dataclass
class CellResult:
    cell: str
    has_tools: bool
    incumbent: str | None
    chosen: str | None
    reason: str                          # chosen | kept_incumbent:<first failed condition>
    arms: dict[str, dict] = field(default_factory=dict)
    support: dict[str, dict] = field(default_factory=dict)   # arm -> {reason, diag} for arms that reached it
    n_train: int = 0                     # training calls of the cell (all arms)
    unsupported: str | None = None       # first support failure of an arm that passed the training conditions

    def as_dict(self) -> dict:
        return {"cell": self.cell, "has_tools": self.has_tools, "incumbent": self.incumbent, "chosen": self.chosen,
                "reason": self.reason, "n_train": self.n_train, "arms": self.arms, "support": self.support, "unsupported": self.unsupported}


@dataclass
class PolicyResult:
    cells: dict[tuple[str, bool], CellResult]
    mapping: dict[str, str]
    overall_incumbent: str | None
    candidates: list[str]

    def table(self) -> dict:
        return {"overall_incumbent": self.overall_incumbent, "candidate_arms": self.candidates,
                "cells": [c.as_dict() for _, c in sorted(self.cells.items())]}


def candidate_arms(train: Sequence[Mapping], universe: set[str]) -> list[str]:
    served = {r["arm"] for r in train if r["arm"]}
    return sorted(a for a in served if a in universe and not a.startswith("cli-"))


def fit(train: Sequence[Mapping], ev: Sequence[Mapping], universe: set[str]) -> PolicyResult:
    by_group: dict[tuple, list] = defaultdict(list)
    by_group_eval: dict[tuple, list] = defaultdict(list)
    by_arm: dict[str, list] = defaultdict(list)
    for r in train:
        by_group[ope.group_key(r)].append(r)
        by_arm[r["arm"]].append(r)
    for r in ev:
        by_group_eval[ope.group_key(r)].append(r)
    beh = ope.Behaviour(train)
    cands = candidate_arms(train, universe)
    global_stats = {a: arm_stats(by_arm[a]) for a in cands}
    cells: dict[tuple, CellResult] = {}
    for key in sorted(set(by_group) | set(by_group_eval)):
        rows, erows = by_group.get(key, []), by_group_eval.get(key, [])
        by_a: dict[str, list] = defaultdict(list)
        for r in rows:
            by_a[r["arm"]].append(r)
        inc = modal_arm(rows)
        res = CellResult(key[0], key[1], inc, inc, "kept_incumbent:no_cheaper_arm", n_train=len(rows))
        stats = {a: arm_stats(rs) for a, rs in by_a.items()}
        for a in cands:
            stats.setdefault(a, ArmStats(0, None, wilson(0, 0), None, None, None))
        res.arms = {a: st.as_dict() for a, st in sorted(stats.items())}
        if inc is None:
            res.reason = "kept_incumbent:no_training_rows"
            cells[key] = res
            continue

        def order(a: str, stats: dict = stats) -> tuple:
            st = stats[a] if stats[a].n else global_stats.get(a, stats[a])
            return (st.median_cost if st.median_cost is not None else math.inf,
                    st.median_latency if st.median_latency is not None else math.inf, a)
        si = stats[inc]
        first_fail = None
        for a in sorted(set(cands) | {inc}, key=order):
            if a == inc:
                break
            st = stats[a]
            fail = None
            if st.n < MIN_ARM_N:
                fail = f"n<{MIN_ARM_N}"
            elif st.wilson[0] < (si.success or 0.0) - SUCCESS_MARGIN:
                fail = f"wilson_lo<incumbent-{SUCCESS_MARGIN}"
            elif si.p95_latency is not None and st.p95_latency > P95_FACTOR * si.p95_latency:
                fail = "p95_latency>2x_incumbent"
            else:
                why, diag = ope.support(a, erows, rows, beh)
                res.support[a] = {"reason": why, "diag": diag}
                if why is not None:
                    fail = f"unsupported:{why}"
                    res.unsupported = res.unsupported or fail
            if fail is None:
                res.chosen, res.reason = a, "chosen"
                break
            first_fail = first_fail or fail
        if res.chosen == inc and first_fail:
            res.reason = f"kept_incumbent:{first_fail}"
        if res.chosen == inc:
            why, diag = ope.support(inc, erows, rows, beh)
            res.support[inc] = {"reason": why, "diag": diag}
        cells[key] = res
    mapping = {c.cell: c.chosen for (cell, tools), c in sorted(cells.items()) if not tools and c.chosen and c.n_train >= MIN_ARM_N}
    overall = modal_arm(train)
    if overall is not None:
        mapping["*"] = overall
    return PolicyResult(cells, mapping, overall, cands)


# ------------------------------------------------------------------ snapshot

class SnapshotInvalid(ArtexDistillError):
    """A snapshot the colony loader would reject (mirror of SnapshotRejected)."""


def _digest(body: Mapping) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_caps(path: Path | None) -> dict[str, str]:
    """Caps as the decimal strings ``Caps.as_dict()`` would produce; defaults are colony ``Caps()``."""
    if path is None:
        return dict(DEFAULT_CAPS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ArtexDistillError(f"--caps-json: unreadable ({type(e).__name__})") from e
    if not isinstance(data, dict) or set(data) != set(CAP_KEYS):
        raise ArtexDistillError(f"--caps-json: need exactly the keys {list(CAP_KEYS)}")
    out = {}
    for k in CAP_KEYS:
        v = data[k]
        if isinstance(v, bool) or not isinstance(v, str):
            raise ArtexDistillError(f"--caps-json: {k} must be a decimal string")
        try:
            d = Decimal(v)
        except InvalidOperation as e:
            raise ArtexDistillError(f"--caps-json: {k} is not a number") from e
        if not d.is_finite():
            raise ArtexDistillError(f"--caps-json: {k} is not finite")
        out[k] = str(int(d)) if k == "min_arm_n" else str(d)
    return out


def freeze(caps: Mapping[str, str], mapping: Mapping[str, str], version: int = SNAPSHOT_VERSION) -> dict:
    body = {"version": version, "caps": dict(caps), "mapping": dict(mapping)}
    return {**body, "sha256": _digest(body)}


def verify_snapshot(data, pinned: Mapping[str, str] | None = None) -> str:
    """The checks of ``IncumbentSnapshot.load``; returns the digest or raises SnapshotInvalid."""
    pinned = dict(DEFAULT_CAPS if pinned is None else pinned)
    if not isinstance(data, Mapping):
        raise SnapshotInvalid("snapshot is not a JSON object")
    caps = data.get("caps")
    if not isinstance(caps, Mapping):
        raise SnapshotInvalid("snapshot cap table is missing")
    for key in caps:
        if key not in pinned:
            raise SnapshotInvalid(f"snapshot cap {key!r} is not a known cap")
    for key, pv in pinned.items():
        if key not in caps:
            raise SnapshotInvalid(f"snapshot cap {key!r} is missing")
        v = caps[key]
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise SnapshotInvalid(f"snapshot cap {key!r} must be a decimal string")
        try:
            same = Decimal(str(v)) == Decimal(pv)
        except InvalidOperation:
            raise SnapshotInvalid(f"snapshot cap {key!r} is not a number") from None
        if not same:
            raise SnapshotInvalid(f"snapshot cap {key!r} differs from the pinned envelope: {v} != {pv}")
    if data.get("version") != SNAPSHOT_VERSION:
        raise SnapshotInvalid(f"unsupported snapshot version {data.get('version')!r}")
    mapping = data.get("mapping")
    if not isinstance(mapping, Mapping) or len(mapping) > MAX_SNAPSHOT_MAPPING or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
        raise SnapshotInvalid("snapshot mapping must be a bounded string-to-string object")
    digest = _digest({"version": data["version"], "caps": dict(caps), "mapping": dict(mapping)})
    if data.get("sha256") != digest:
        raise SnapshotInvalid("snapshot sha256 does not match its contents (edited after freezing)")
    return digest
