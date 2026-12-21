"""The router joins. The candidate unit is one ARTEX ``llm_usage`` row; every join records its method so
the join report can count every candidate.

a) usage -> llm_context on (task_id, worker, input_tokens, output_tokens), |dt| < 5 s, nearest first,
   each context row used once.                                                  methods: exact | none
b) usage -> cost ledger (key alias + groups below). ok rows: ``exact`` (completion == output, prompt in
   {in, in+cache_read, in+cache_read+cache_write}, |dt| <= 120 s, nearest), else ``out_ts`` (output tokens
   and time only); a tie at the minimal |dt| is ``ambiguous`` (counted, nothing consumed). error rows:
   ``error_ts`` = nearest ok=false ledger row within 120 s. Unclaimed pool rows are ``ledger_orphan``.
c) ledger -> colony shadow decision on call_id (informational: colony's would-pick, not the logger).
d) ledger -> governor level / action. The audit has no call_id today, so the level is the one of the
   nearest preceding budget event within GOV_HOLD_S; the action comes from the ledger row itself.
e) usage -> tool_use steps (the attribution window of worker_map.toml, used in reverse: a step belongs
   to the single ok call whose window holds it) -> goal -> goal outcome.
"""
from __future__ import annotations

import bisect
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..anchors import parse_goal_anchor, verify_anchor
from ..config import Config, sha256_hex
from ..provenance import UsageIndex, parse_ts
from ..rows_goal_action import GoalGraph, outcome_label

KEY_ALIAS = "artex-owasp-runner"
GROUPS = ("medium-tier", "complex-tier", "reasoning-tier", "local-tools")
REQUESTED_GROUP = "medium-tier"          # ARTEX_LLM_MODEL
LEDGER_WINDOW_S = 120.0
CONTEXT_WINDOW_S = 5.0
RETRY_WINDOW_S = 120.0
GOV_HOLD_S = 60.0                        # a budget level is held this long after its last audit event
GOV_LEVEL = {"downgrade": 1, "reject": 2}


def _i(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def ok_status(u: Mapping, cfg: Config) -> bool:
    return u.get("status") in cfg.ok_statuses


# ------------------------------------------------------------------ a) context

def join_context(usage: list[dict], context: list[dict]) -> tuple[dict[int, dict | None], Counter]:
    idx: dict[tuple, list[tuple[float, int, dict]]] = defaultdict(list)
    for c in context:
        k = (str(c.get("task_id")), str(c.get("worker") or ""), _i(c.get("input_tokens")), _i(c.get("output_tokens")))
        idx[k].append((parse_ts(c["ts"]), int(c["id"]), c))
    used: set[int] = set()
    out: dict[int, dict | None] = {}
    stats: Counter = Counter()
    for u in sorted(usage, key=lambda r: (parse_ts(r["ts"]), int(r["id"]))):
        t = parse_ts(u["ts"])
        k = (str(u.get("task_id")), str(u.get("worker") or ""), _i(u.get("input_tokens")), _i(u.get("output_tokens")))
        best = sorted((abs(ct - t), cid, c) for ct, cid, c in idx.get(k, []) if cid not in used
                      and abs(ct - t) < CONTEXT_WINDOW_S)
        if best:
            used.add(best[0][1])
            out[int(u["id"])] = best[0][2]
            stats["exact"] += 1
        else:
            out[int(u["id"])] = None
            stats["none"] += 1
    return out, stats


# ------------------------------------------------------------------ b) ledger

@dataclass
class LedgerMatch:
    method: str                     # exact | out_ts | ambiguous | error_ts | none
    row: dict | None = None
    dt_s: float | None = None
    tied: list[str] = field(default_factory=list)


def ledger_pool(ledger_rows: list[dict], key_alias: str = KEY_ALIAS) -> tuple[list[dict], Counter]:
    pool, stats = [], Counter()
    for r in ledger_rows:
        if r.get("key_alias") != key_alias:
            continue
        try:
            float(r["ts"])
            ok_id = bool(r["call_id"])
        except (KeyError, TypeError, ValueError):
            ok_id = False
        if not ok_id:
            stats["malformed"] += 1
        elif r.get("group") in GROUPS:
            pool.append(r)
            stats["pool"] += 1
        else:
            stats["out_of_group"] += 1
    return pool, stats


def _prompt_ok(u: Mapping, led: Mapping) -> bool:
    i, cr, cw = _i(u.get("input_tokens")), _i(u.get("cache_read")), _i(u.get("cache_write"))
    return _i(led.get("prompt_tokens")) in (i, i + cr, i + cr + cw)


def join_ledger(usage: list[dict], pool: list[dict], cfg: Config) -> tuple[dict[int, LedgerMatch], dict]:
    ok_pool: dict[int, list[tuple[float, str, dict]]] = defaultdict(list)
    err_pool: list[tuple[float, str, dict]] = []
    for r in pool:
        item = (float(r["ts"]), str(r["call_id"]), r)
        if r.get("ok") is True:
            ok_pool[_i(r.get("completion_tokens"))].append(item)
        else:
            err_pool.append(item)
    for v in ok_pool.values():
        v.sort(key=lambda x: (x[0], x[1]))
    err_pool.sort(key=lambda x: (x[0], x[1]))
    err_ts = [x[0] for x in err_pool]

    used: set[str] = set()
    tied_ids: set[str] = set()
    out: dict[int, LedgerMatch] = {}
    for u in sorted(usage, key=lambda r: (parse_ts(r["ts"]), int(r["id"]))):
        uid, t = int(u["id"]), parse_ts(u["ts"])
        if ok_status(u, cfg):
            cands = [(abs(lt - t), cid, r) for lt, cid, r in ok_pool.get(_i(u.get("output_tokens")), [])
                     if cid not in used and abs(lt - t) <= LEDGER_WINDOW_S]
            exact = [c for c in cands if _prompt_ok(u, c[2])]
            tier, method = (exact, "exact") if exact else (cands, "out_ts")
            if not tier:
                out[uid] = LedgerMatch("none")
                continue
            dmin = min(c[0] for c in tier)
            best = sorted((c for c in tier if c[0] == dmin), key=lambda c: c[1])
            if len(best) > 1:
                out[uid] = LedgerMatch("ambiguous", tied=[c[1] for c in best])
                tied_ids.update(c[1] for c in best)
                continue
            used.add(best[0][1])
            out[uid] = LedgerMatch(method, best[0][2], float(best[0][2]["ts"]) - t)
        else:
            lo = bisect.bisect_left(err_ts, t - LEDGER_WINDOW_S)
            hi = bisect.bisect_right(err_ts, t + LEDGER_WINDOW_S)
            cands = sorted((abs(lt - t), cid, r) for lt, cid, r in err_pool[lo:hi] if cid not in used)
            if not cands:
                out[uid] = LedgerMatch("none")
                continue
            used.add(cands[0][1])
            out[uid] = LedgerMatch("error_ts", cands[0][2], float(cands[0][2]["ts"]) - t)
    orphans: Counter = Counter()
    for r in pool:
        cid = str(r["call_id"])
        if cid not in used and cid not in tied_ids:
            orphans[r.get("error_class") or "ok"] += 1
    ok_of = {int(u["id"]): ("ok" if ok_status(u, cfg) else "error") for u in usage}
    by_status: dict[str, Counter] = defaultdict(Counter)
    for uid, m in out.items():
        by_status[ok_of[uid]][m.method] += 1
    stats = {"methods": dict(sorted(Counter(m.method for m in out.values()).items())),
             "methods_by_status": {k: dict(sorted(v.items())) for k, v in sorted(by_status.items())},
             "ledger_orphan": sum(orphans.values()),
             "ledger_orphan_by_error_class": dict(sorted(orphans.items())),
             "ledger_tied_unclaimed": len(tied_ids - used)}
    return out, stats


# ------------------------------------------------------------------ c) shadow

def shadow_decisions(shadow_rows: list[dict]) -> tuple[dict[str, dict], set[str]]:
    """{call_id: decision} and the colony arm universe (union of safe_arms over all decisions)."""
    by_call: dict[str, dict] = {}
    universe: set[str] = set()
    for r in shadow_rows:
        if r.get("kind") != "decision":
            continue
        for a in r.get("safe_arms") or []:
            if isinstance(a, str):
                universe.add(a)
        cid = r.get("call_id")
        if cid:
            by_call.setdefault(str(cid), r)
    return by_call, universe


SHADOW_FIELDS = ("decision_id", "greedy_arm", "chosen_arm", "propensity", "epsilon_reason", "control_reason")


# ------------------------------------------------------------------ d) governor

class GovernorIndex:
    def __init__(self, audit_rows: list[dict]):
        self.events: list[tuple[float, int]] = []
        self.by_call: dict[str, int] = {}
        for r in audit_rows:
            d = r.get("data") if isinstance(r.get("data"), dict) else {}
            code, action = str(d.get("code") or ""), d.get("action")
            if not code.startswith("budget") or action not in GOV_LEVEL:
                continue
            lvl = GOV_LEVEL[action]
            if d.get("call_id"):
                self.by_call[str(d["call_id"])] = lvl
            try:
                self.events.append((float(r["ts"]), lvl))
            except (KeyError, TypeError, ValueError):
                continue
        self.events.sort()
        self.ts = [e[0] for e in self.events]

    def level(self, call_id: str | None, ts: float) -> tuple[int, str]:
        if call_id and call_id in self.by_call:
            return self.by_call[call_id], "call_id"
        i = bisect.bisect_right(self.ts, ts) - 1
        if i >= 0 and ts - self.ts[i] <= GOV_HOLD_S:
            return self.events[i][1], "preceding"
        return 0, "none"


def governor_action(led: Mapping) -> str:
    if led.get("error_class") == "GovernorRejection":
        return "reject"
    if led.get("group") != REQUESTED_GROUP:
        return "downgrade"
    return "pass"


# ------------------------------------------------------------------ e) steps and goals

@dataclass
class StepLinks:
    steps: dict[int, list[dict]]            # usage id -> its tool_use steps
    results: dict[str, dict]                # tool_use_id -> tool_result
    stats: Counter


def link_steps(usage: list[dict], activity: list[dict], tasks: list[dict], cfg: Config) -> StepLinks:
    task_of = {t["exploration_id"]: str(t["id"]) for t in tasks if t.get("exploration_id") is not None}
    index = UsageIndex(usage, cfg)
    results: dict[str, dict] = {}
    for a in activity:
        if a.get("kind") == "tool_result" and a.get("tool_use_id") and a["tool_use_id"] not in results:
            results[a["tool_use_id"]] = a
    steps: dict[int, list[dict]] = defaultdict(list)
    stats: Counter = Counter()
    for a in sorted((a for a in activity if a.get("kind") == "tool_use"), key=lambda a: int(a["id"])):
        t = task_of.get(a.get("exploration_id"))
        mapped = cfg.workers.get(sha256_hex(str(a.get("worker") or "")))
        if t is None or mapped is None:
            stats["step_unlinked"] += 1
            continue
        cands = index.in_window(t, mapped, parse_ts(a["created_at"]))
        if len(cands) == 1:
            steps[cands[0][1]].append(a)
            stats["step_linked"] += 1
        elif cands:
            stats["step_ambiguous"] += 1
        else:
            stats["step_no_call"] += 1
    return StepLinks(dict(steps), results, stats)


def _json_args(detail) -> bool:
    if isinstance(detail, (dict, list)):
        return True
    if not isinstance(detail, str):
        return False
    try:
        json.loads(detail)
    except ValueError:
        return False
    return True


def tool_call_valid(steps: list[dict], results: Mapping[str, dict]) -> bool | None:
    """True when every step has a tool_result with is_error false and JSON args; False when any fails;
    None when no step matched."""
    if not steps:
        return None
    for s in steps:
        r = results.get(s.get("tool_use_id")) if s.get("tool_use_id") else None
        if r is None or r.get("is_error") is not False or not _json_args(s.get("detail")):
            return False
    return True


@dataclass
class GoalLink:
    outcome: str | None
    subsystem: str | None
    status: str          # linked | no_step | no_goal_link | ambiguous_goal_link | no_outcome_label


class GoalIndex:
    def __init__(self, nodes: list[dict], edges: list[dict], coverage: list[dict], cfg: Config,
                 pinned: Path | None):
        self.graph = GoalGraph(nodes, edges)
        self.cfg, self.pinned = cfg, pinned
        self.cov: dict[tuple, list] = {}
        for r in coverage:
            self.cov.setdefault((r.get("anchor"), (r.get("claim_key") or None)), []).append(r)
            self.cov.setdefault((r.get("anchor"), "*"), []).append(r)

    def link(self, steps: list[dict]) -> GoalLink:
        if not steps:
            return GoalLink(None, None, "no_step")
        goals, ambiguous = set(), False
        for s in steps:
            gid, why = self.graph.goal_of(s.get("node_id"))
            if gid is not None:
                goals.add(gid)
            elif why == "ambiguous_goal_link":
                ambiguous = True
        if ambiguous or len(goals) > 1:
            return GoalLink(None, None, "ambiguous_goal_link")
        if not goals:
            return GoalLink(None, None, "no_goal_link")
        goal = self.graph.nodes[goals.pop()]
        anchor_raw, ck = parse_goal_anchor(goal.get("goal_text"))
        anchor = verify_anchor(self.pinned, anchor_raw)
        linked = self.cov.get((anchor_raw, ck) if ck else (anchor_raw, "*"), []) if anchor_raw else []
        label = outcome_label(goal.get("state"), linked, self.cfg)
        return GoalLink(label, anchor.subsystem if anchor else None,
                        "linked" if label is not None else "no_outcome_label")


def retried(usage: list[dict], cfg: Config) -> dict[int, bool | None]:
    """Error rows: True when a row of the same (task_id, worker) follows within RETRY_WINDOW_S.
    ok rows: None (the label is about failures)."""
    by_key: dict[tuple, list[float]] = defaultdict(list)
    for u in usage:
        by_key[(str(u.get("task_id")), str(u.get("worker") or ""))].append(parse_ts(u["ts"]))
    for v in by_key.values():
        v.sort()
    out: dict[int, bool | None] = {}
    for u in usage:
        if ok_status(u, cfg):
            out[int(u["id"])] = None
            continue
        t = parse_ts(u["ts"])
        ts = by_key[(str(u.get("task_id")), str(u.get("worker") or ""))]
        i = bisect.bisect_right(ts, t)
        out[int(u["id"])] = i < len(ts) and ts[i] - t <= RETRY_WINDOW_S
    return out
