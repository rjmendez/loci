"""Type 1 ``goal_next_action``: given a goal descriptor and the last tool steps, the next tool call.

One candidate per ARTEX ``tool_use`` step. The target (tool + args) must come from a registered
local model; today every step resolves to a router alias with a mixed backend, so every candidate is
excluded and counted. The goal enters only as a deterministic descriptor: node id, tool-verified
anchor file / symbol, subsystem and claim key -- never the goal prose.

Checks run in this order; the first failure is the candidate's one exclusion reason:
no_task_link, tool_pair_missing, <model attribution>, provider_text_echo, no_goal_link /
ambiguous_goal_link, no_outcome_label, anchor_unverified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from .anchors import parse_goal_anchor, verify_anchor
from .config import Config
from .provenance import Attribution, UsageIndex, attribute_step, parse_ts, taint_check
from .rows_common import Accounting, dumps, make_row, prov

ROW_TYPE = "goal_next_action"
SOURCE = "artex:activity"
K_HISTORY = 8
RESULT_HEAD_BYTES = 2000
RULE = "goal_outcome_v1"


def _head(text: str, n: int = RESULT_HEAD_BYTES) -> str:
    return text.encode("utf-8")[:n].decode("utf-8", "ignore")


def _args(detail):
    if isinstance(detail, str):
        try:
            return json.loads(detail)
        except ValueError:
            return detail
    return detail


class GoalGraph:
    """Goal of a step: its node if a goal, else the unique goal two hops away through facts."""

    def __init__(self, nodes: list[Mapping], edges: list[Mapping]):
        self.nodes = {int(n["id"]): n for n in nodes}
        self.nbrs: dict[int, set[int]] = {}
        for e in edges:
            a, b = int(e["src_id"]), int(e["dst_id"])
            self.nbrs.setdefault(a, set()).add(b)
            self.nbrs.setdefault(b, set()).add(a)

    def _kind(self, i: int) -> str | None:
        n = self.nodes.get(i)
        return n.get("kind") if n else None

    def goal_of(self, node_id) -> tuple[int | None, str | None]:
        if node_id is None or int(node_id) not in self.nodes:
            return None, "no_goal_link"
        nid = int(node_id)
        if self._kind(nid) == "goal":
            return nid, None
        goals = {g for g in self.nbrs.get(nid, ()) if self._kind(g) == "goal"}
        for f in self.nbrs.get(nid, ()):
            if self._kind(f) == "fact":
                goals |= {g for g in self.nbrs.get(f, ()) if self._kind(g) == "goal"}
        if not goals:
            return None, "no_goal_link"
        if len(goals) > 1:
            return None, "ambiguous_goal_link"
        return goals.pop(), None


def outcome_label(state: str | None, linked: list[Mapping], cfg: Config) -> str | None:
    if state in cfg.state_not_met:
        return "not_met"
    if state not in cfg.state_met:
        return None
    if not linked:
        return "evidence_unlinked"
    if any(r.get("evidence_unlinked") is True for r in linked):
        return "evidence_unlinked"
    if any(r.get("pre_close_eligible") is True and r.get("span_shas") for r in linked):
        return "met_eligible"
    return "met"


def build(activity: list[Mapping], tasks: list[Mapping], nodes: list[Mapping], edges: list[Mapping],
          index: UsageIndex, cfg: Config, repo_root: Path | None, coverage_records: list[Mapping],
          shingles: set[str], acct: Accounting, tree_tag: str) -> tuple[list[dict], list[dict]]:
    """Returns (rows, step_attribution records). Attribution records hold ids, classes and hashes only."""
    task_of = {t["exploration_id"]: int(t["id"]) for t in tasks if t.get("exploration_id") is not None}
    results = {}
    for a in activity:
        if a.get("kind") == "tool_result" and a.get("tool_use_id") and a["tool_use_id"] not in results:
            results[a["tool_use_id"]] = a
    uses = sorted((a for a in activity if a.get("kind") == "tool_use"),
                  key=lambda a: (parse_ts(a["created_at"]), int(a["id"])))
    graph = GoalGraph(nodes, edges)
    cov: dict[tuple, list] = {}
    for r in coverage_records:
        cov.setdefault((r.get("anchor"), (r.get("claim_key") or None)), []).append(r)
        cov.setdefault((r.get("anchor"), "*"), []).append(r)

    attrib: dict[int, Attribution] = {}
    steps: list[dict] = []
    by_task: dict[int, list[Mapping]] = {}
    pos: dict[int, int] = {}
    for u in uses:
        t = task_of.get(u.get("exploration_id"))
        att = attribute_step(u, t, index, cfg)
        attrib[int(u["id"])] = att
        steps.append({"activity_id": int(u["id"]), "task_id": t, "class": att.cls, "reason": att.reason,
                      "call_id": att.call_id, "model_sha256": att.model_sha256})
        if t is not None:
            pos[int(u["id"])] = len(by_task.setdefault(t, []))
            by_task[t].append(u)

    rows: list[dict] = []
    for u in uses:
        aid = int(u["id"])
        ids = [f"activity:{aid}"]
        acct.candidate(ROW_TYPE, SOURCE)
        t = task_of.get(u.get("exploration_id"))
        if t is None:
            acct.exclude(ROW_TYPE, SOURCE, "no_task_link", ids)
            continue
        res = results.get(u.get("tool_use_id")) if u.get("tool_use_id") else None
        if res is None:
            acct.exclude(ROW_TYPE, SOURCE, "tool_pair_missing", ids)
            continue
        att = attrib[aid]
        if not att.admissible:
            acct.exclude(ROW_TYPE, SOURCE, att.reason, ids)
            continue
        args = _args(u.get("detail"))
        if taint_check(dumps(args), shingles):
            acct.exclude(ROW_TYPE, SOURCE, "provider_text_echo", ids)
            continue
        gid, why = graph.goal_of(u.get("node_id"))
        if gid is None:
            acct.exclude(ROW_TYPE, SOURCE, why, ids)
            continue
        goal = graph.nodes[gid]
        anchor_raw, ck = parse_goal_anchor(goal.get("goal_text"))
        anchor = verify_anchor(repo_root, anchor_raw)
        linked = cov.get((anchor_raw, ck) if ck else (anchor_raw, "*"), []) if anchor_raw else []
        label = outcome_label(goal.get("state"), linked, cfg)
        if label is None:
            acct.exclude(ROW_TYPE, SOURCE, "no_outcome_label", ids)
            continue
        if anchor is None:
            acct.exclude(ROW_TYPE, SOURCE, "anchor_unverified", ids)
            continue

        src_ref = f"artex:activity:{aid}"
        pv = {"/input/goal/goal_node_id": prov("ingest", "ingest", f"artex:exploration_nodes:{gid}"),
              "/input/goal/anchor_file": prov("tool", f"pinned_tree@{tree_tag}", f"file:{anchor.file}@{anchor.file_sha8}"),
              "/input/goal/anchor_symbol": prov("tool", f"pinned_tree@{tree_tag}", f"file:{anchor.file}@{anchor.file_sha8}"),
              "/input/goal/subsystem": prov("tool", f"pinned_tree@{tree_tag}", f"file:{anchor.file}@{anchor.file_sha8}"),
              "/input/goal/claim_key": prov("ingest", "ingest", f"artex:exploration_nodes:{gid}"),
              "/input/history": prov("serializer", "serializer", src_ref),
              "/target/tool": prov("local_model", att.model_sha256 or "", src_ref, att.model_sha256),
              "/target/args": prov("local_model", att.model_sha256 or "", src_ref, att.model_sha256)}
        if anchor.symbol is None:
            acct.drop_field(ROW_TYPE, "anchor_symbol_unverifiable")
        prior = [p for p in by_task[t][:pos[aid]] if p.get("tool_use_id") in results][-K_HISTORY:]
        history = []
        for i, p in enumerate(prior):
            pr = results[p["tool_use_id"]]
            pid, rid = int(p["id"]), int(pr["id"])
            pa = attrib[pid]
            p_args = _args(p.get("detail")) if pa.admissible else None
            if not pa.admissible:
                acct.drop_field(ROW_TYPE, f"history_args:{pa.reason}")
            elif taint_check(dumps(p_args), shingles):
                p_args = None
                acct.drop_field(ROW_TYPE, "history_args:provider_text_echo")
            out = pr.get("detail") or ""
            head = _head(out)
            if taint_check(head, shingles):
                head = None
                acct.drop_field(ROW_TYPE, "history_result:provider_text_echo")
            history.append({"tool": p.get("tool"), "args": p_args, "result_head": head,
                            "result_sha256": hashlib.sha256(out.encode("utf-8")).hexdigest(),
                            "is_error": bool(pr.get("is_error"))})
            pv[f"/input/history/{i}/tool"] = prov("serializer", "tool_registry", f"artex:activity:{pid}")
            pv[f"/input/history/{i}/args"] = prov("local_model" if pa.admissible else "serializer",
                                                  pa.model_sha256 or "null", f"artex:activity:{pid}",
                                                  pa.model_sha256 if pa.admissible else None)
            for key in ("result_head", "result_sha256", "is_error"):
                pv[f"/input/history/{i}/{key}"] = prov("tool", str(p.get("tool") or "tool"), f"artex:activity:{rid}")
        inp = {"goal": {"goal_node_id": gid, "anchor_file": anchor.file, "anchor_symbol": anchor.symbol,
                        "subsystem": anchor.subsystem, "claim_key": ck},
               "history": history}
        target = {"tool": u.get("tool"), "args": args}
        rows.append(make_row(ROW_TYPE, f"task:{t}", aid, inp, target, label, RULE, pv,
                             {"system": "artex", "task_id": t, "commit": None, "ids": ids + [f"activity:{res['id']}"]}))
        acct.emit(ROW_TYPE, SOURCE)
    return rows, steps
