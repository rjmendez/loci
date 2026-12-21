"""Assemble the router dataset: one row per ARTEX ``llm_usage`` row, excluded ones included (with
``train_eligible=false`` and ``exclusion``), so nothing disappears. Accounting (row type ``router_call``,
source ``artex:llm_usage``) keeps candidates == emitted_train + sum(excluded).

Exclusion order (the first that applies): empty_worker, no_ledger_match, ambiguous_ledger_match,
no_deployment, governor_reject. Bad JSON lines of the ledger are counted at load as their own source
(``loci:cost_ledger``); bad llm_context lines are counted in ``context_bad_json`` (that table is
enrichment, so a bad line is skipped, not fatal); a bad llm_usage line stays fatal.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..provenance import parse_ts
from ..rows_common import Accounting
from . import features as FT
from . import join as J
from . import labels as LB
from .sources import RouterSources

ROW_TYPE = "router_call"
SOURCE = "artex:llm_usage"


@dataclass
class Dataset:
    rows: list[dict]
    acct: Accounting
    report: dict
    universe: set[str]


def exclusion_of(u: dict, m: J.LedgerMatch) -> str | None:
    if not str(u.get("worker") or ""):
        return "empty_worker"
    if m.method == "none":
        return "no_ledger_match"
    if m.method == "ambiguous":
        return "ambiguous_ledger_match"
    led = m.row or {}
    if not led.get("deployment"):
        return "no_deployment"
    if led.get("error_class") == "GovernorRejection":
        return "governor_reject"
    return None


def build(src: RouterSources, cfg: Config, pinned: Path | None, key_alias: str = J.KEY_ALIAS,
          collapse_workers: bool = False) -> Dataset:
    usage = src.artex["llm_usage_router"]
    acct = Accounting()
    if src.ledger is not None and src.ledger.bad_lines:
        acct.candidate(ROW_TYPE, "loci:cost_ledger", src.ledger.bad_lines)
        acct.exclude(ROW_TYPE, "loci:cost_ledger", "ledger_bad_json", [], src.ledger.bad_lines)
    ctx_of, ctx_stats = J.join_context(usage, src.artex["llm_context"])
    pool, pool_stats = J.ledger_pool(src.ledger.rows if src.ledger else [], key_alias)
    led_of, led_stats = J.join_ledger(usage, pool, cfg)
    shadow_rows = [r for s in src.shadow for r in s.rows]
    shadow_of, universe = J.shadow_decisions(shadow_rows)
    gov = J.GovernorIndex(src.governor.rows if src.governor else [])
    links = J.link_steps(usage, src.artex["activity"], src.artex["tasks"], cfg)
    goals = J.GoalIndex(src.artex["exploration_nodes"], src.artex["exploration_edges"],
                        src.coverage.rows if src.coverage else [], cfg, pinned)
    retry = J.retried(usage, cfg)

    rows: list[dict] = []
    gov_src: Counter = Counter()
    goal_status: Counter = Counter()
    shadow_hit = 0
    for u in sorted(usage, key=lambda r: (parse_ts(r["ts"]), int(r["id"]))):
        uid = int(u["id"])
        acct.candidate(ROW_TYPE, SOURCE)
        m = led_of[uid]
        led = m.row
        steps = links.steps.get(uid, [])
        valid = J.tool_call_valid(steps, links.results)
        gl = goals.link(steps)
        goal_status[gl.status] += 1
        level, action, shadow = None, None, None
        if led is not None:
            level, how = gov.level(str(led.get("call_id")), float(led["ts"]))
            action = J.governor_action(led)
            if action == "downgrade":
                level = max(level, 1)
            gov_src[how] += 1
            d = shadow_of.get(str(led.get("call_id")))
            if d is not None:
                shadow_hit += 1
                shadow = {k: d.get(k) for k in J.SHADOW_FIELDS}
        ex = exclusion_of(u, m)
        if ex is None:
            acct.emit(ROW_TYPE, SOURCE)
        else:
            acct.exclude(ROW_TYPE, SOURCE, ex, [f"llm_usage:{uid}"])
        worker = str(u.get("worker") or "")
        rows.append({
            "usage_id": uid, "ts": parse_ts(u["ts"]), "task_id": str(u.get("task_id")), "worker": worker,
            "status": u.get("status"), "cell": FT.cell_of(worker, collapse_workers) if worker else None,
            "train_eligible": ex is None, "exclusion": ex,
            "join": {"context": "exact" if ctx_of.get(uid) is not None else "none", "ledger": m.method,
                     "call_id": None if led is None else str(led.get("call_id")),
                     "dt_s": None if m.dt_s is None else round(m.dt_s, 3), "shadow": shadow is not None,
                     "steps": len(steps), "goal_link": gl.status},
            "arm": None if led is None else (led.get("deployment") or None),
            "group": None if led is None else led.get("group"),
            "governor_action": action,
            "features": FT.build(u, ctx_of.get(uid), led, level, gl.subsystem),
            "labels": LB.build(u, led, valid, retry.get(uid), gl.outcome),
            "shadow": shadow,
        })
    acct.check()
    report = {
        "candidates": len(rows),
        "context": dict(sorted(ctx_stats.items())),
        "context_bad_json": src.artex_meta.get("llm_context", {}).get("bad_json", 0),
        "ledger": dict(led_stats, pool=pool_stats.get("pool", 0), out_of_group=pool_stats.get("out_of_group", 0),
                       malformed=pool_stats.get("malformed", 0)),
        "ledger_bad_json": src.ledger.bad_lines if src.ledger else 0,
        "shadow": {"rows_with_decision": shadow_hit, "arm_universe": sorted(universe),
                   "bad_json": sum(s.bad_lines for s in src.shadow)},
        "governor": {"source": dict(sorted(gov_src.items())), "budget_events": len(gov.events),
                     "bad_json": src.governor.bad_lines if src.governor else 0},
        "steps": dict(sorted(links.stats.items())),
        "goal_link": dict(sorted(goal_status.items())),
        "accounting": acct.summary(),
    }
    return Dataset(rows, acct, report, universe)
