"""eval_report.json, deploy_note.md and the opt-in replay plan. Nothing here deploys or calls anything."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Mapping, Sequence

from . import ope
from .policy import MIN_ARM_N, PolicyResult


def _counts(c: Counter) -> dict:
    return {str(k): v for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}


def evaluate(pol: PolicyResult, train: Sequence[Mapping], ev: Sequence[Mapping], seed: int, n_boot: int) -> dict:
    beh = ope.Behaviour(train)
    eval_by: dict[tuple, list] = defaultdict(list)
    train_by: dict[tuple, list] = defaultdict(list)
    for r in ev:
        eval_by[ope.group_key(r)].append(r)
    for r in train:
        train_by[ope.group_key(r)].append(r)
    cells, claims, unsupported, no_deploy = [], [], [], []
    boot_in: dict[str, tuple] = {}
    for key, c in sorted(pol.cells.items()):
        erows, trows = eval_by.get(key, []), train_by.get(key, [])
        down = Counter(r["arm"] for r in trows if r["governor_action"] == "downgrade")
        entry = {"cell": c.cell, "has_tools": c.has_tools, "incumbent": c.incumbent, "pi_arm": c.chosen,
                 "trainer_reason": c.reason, "n_train": len(trows),
                 "incumbent_success": (c.arms.get(c.incumbent) or {}).get("success") if c.incumbent else None,
                 "n_eval": len(erows),
                 "arms_eval": _counts(Counter(r["arm"] for r in erows)),
                 "arms_train": _counts(Counter(r["arm"] for r in trows)),
                 "support": c.support, "flags": {a: "confounded:governor" for a in sorted(down)}}
        if c.has_tools:
            entry["status"] = "no_deploy_path"
            no_deploy.append(entry)
        else:
            sup = c.support.get(c.chosen, {}).get("reason") if c.chosen else "no_arm"
            # an arm that failed support only matters when pi fell back to the incumbent because of it
            held = c.unsupported if c.chosen == c.incumbent else None
            status = held or (f"unsupported:{sup}" if sup else "supported")
            entry["status"] = status
            entry["logged"] = {k: ope._r(ope.logged(erows, k)) for k in ope.OUTCOMES}
            if status == "supported":
                v = ope.values(erows, c.chosen, beh)
                entry["pi"] = ope.rounded({e: v[e] for e in ope.ESTIMATORS})
                entry["gain"] = {e: {k: ope._r(None if v[e][k] is None else v[e][k] - v["logged"][k])
                                     for k in ope.OUTCOMES} for e in ope.ESTIMATORS}
                boot_in[c.cell] = (erows, c.chosen)
            else:
                entry["pi"] = None
                unsupported.append({"cell": c.cell, "reason": status.removeprefix("unsupported:"),
                                    "pi_value": None, "n_eval": len(erows)})
        cells.append(entry)
    boot_cells, boot_all = ope.bootstrap(boot_in, beh, seed, n_boot) if n_boot and boot_in else ({}, {})
    for e in cells:
        if e.get("status") == "supported":
            if e["cell"] in boot_cells:
                e["ci95"] = boot_cells[e["cell"]]
            claims.append({k: e[k] for k in ("cell", "incumbent", "pi_arm", "n_eval", "pi", "logged", "gain")}
                          | {"changed": e["pi_arm"] != e["incumbent"], "ci95": e.get("ci95")})
    n_sup = sum(cl["n_eval"] for cl in claims)
    n_nt = sum(len(rs) for k, rs in eval_by.items() if not k[1])
    overall = {}
    for est in ope.ESTIMATORS:
        overall[est] = {}
        for k in ope.OUTCOMES:
            gains = [(cl["n_eval"], cl["gain"][est][k]) for cl in claims]
            ok = n_sup and all(g is not None for _, g in gains)
            overall[est][k] = round(sum(n * g for n, g in gains) / n_sup, 6) if ok else None
    return {"split": {"train": len(train), "eval": len(ev)}, "cells": cells, "claims": claims,
            "unsupported": unsupported,
            "no_deploy_path": [{"cell": e["cell"], "n_train": e["n_train"], "n_eval": e["n_eval"],
                                "arms_eval": e["arms_eval"], "support": e["support"], "flags": e["flags"]}
                               for e in no_deploy],
            "overall_gain_supported_cells": overall, "overall_gain_ci95": boot_all or None,
            "supported_share": {"of_eval": round(n_sup / len(ev), 6) if ev else 0.0,
                                "of_non_tool_eval": round(n_sup / n_nt, 6) if n_nt else 0.0,
                                "supported_eval_calls": n_sup, "eval_calls": len(ev), "non_tool_eval_calls": n_nt}}


def goal_tables(rows: Sequence[Mapping]) -> dict:
    """Descriptive only, never a decision metric (the goal link rate is low)."""
    out: dict[str, dict] = {}
    by_arm: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["arm"]:
            by_arm[r["arm"]].append(r)
    for a, rs in sorted(by_arm.items()):
        out[a] = {"calls": len(rs),
                  "goal_outcome": _counts(Counter(str(r["labels"]["goal_outcome"]) for r in rs)),
                  "retried_after_error": _counts(Counter(str(r["labels"]["retried"]) for r in rs
                                                         if r["labels"]["retried"] is not None))}
    return out


def replay_plan(pol: PolicyResult, ev: Sequence[Mapping], report: dict, seed: int) -> list[dict]:
    """Ids only: per unsupported non-tool cell and arm, the extra calls needed to reach MIN_ARM_N in the
    eval split and a stratified sample of eval usage ids to replay. Executes nothing."""
    unsup = {u["cell"] for u in report["unsupported"]}
    rng = random.Random(seed)
    out = []
    for key, c in sorted(pol.cells.items()):
        if c.has_tools or c.cell not in unsup:
            continue
        erows = [r for r in ev if ope.group_key(r) == key]
        by_s: dict[tuple, list[int]] = defaultdict(list)
        for r in erows:
            by_s[ope.stratum(r)].append(r["usage_id"])
        for arm in sorted(set(pol.candidates) | ({c.incumbent} if c.incumbent else set())):
            have = sum(1 for r in erows if r["arm"] == arm)
            extra = max(0, MIN_ARM_N - have)
            sample: list[int] = []
            if extra and erows:
                for s, ids in sorted(by_s.items(), key=lambda kv: repr(kv[0])):
                    k = max(1, round(extra * len(ids) / len(erows)))
                    ids = sorted(ids)
                    rng.shuffle(ids)
                    sample += sorted(ids[:k])
            out.append({"cell": c.cell, "arm": arm, "n_eval": have, "extra_calls": extra,
                        "sample_usage_ids": sample[:max(extra, 0)] if extra else []})
    return out


def deploy_note(snapshot_file: str, snapshot: Mapping, report: Mapping, ds_report: Mapping,
                collapsed: bool) -> str:
    claims, unsup = report["claims"], report["unsupported"]
    nt_share = report["supported_share"]
    tool_calls = sum(e["n_train"] + e["n_eval"] for e in report["no_deploy_path"])
    all_calls = sum(e["n_train"] + e["n_eval"] for e in report["cells"])
    nt = all_calls - tool_calls
    cell_lines = [f"  - `{e['cell']}`: n_train {e['n_train']}, incumbent `{e['incumbent']}`, incumbent success "
                  f"{e['incumbent_success']}, in mapping: {e['cell'] in snapshot['mapping']}"
                  for e in report["cells"] if not e["has_tools"]] or ["  - none"]
    lines = [
        "# ARTEX router snapshot: deploy note (generated; nothing has been deployed)",
        "",
        f"- Snapshot: `{snapshot_file}`, sha256 `{snapshot['sha256']}`.",
        f"- Caps frozen in it: `{snapshot['caps']}`. `IncumbentSnapshot.load` rejects a snapshot whose caps differ "
        "from the proxy's pinned envelope (prod `LOCI_ROUTER_DAILY_CAP_USD`). Check that value first; if it is not "
        "the frozen `daily_hard_cap_usd`, re-run with `--caps-json` (re-freezing is deterministic).",
        f"- Mapping cells: {len(snapshot['mapping'])} (including `*`). `*` maps every cell without an entry, for "
        "every client whose session falls in the learned slice, not only ARTEX. Non-tool cells with fewer than "
        f"{MIN_ARM_N} training calls are left out of the mapping on purpose, so they fall back to `*`.",
        "- What the snapshot does: it supplies the canary's incumbent per cell (`_incumbent_of` / `arm_for`). It "
        "does not choose the served arm: the greedy choice among the safe arms still comes from the learned "
        "cells. Per non-tool cell (n_train, incumbent success):",
        *cell_lines,
        "- Out of scope: retuning `auto-router` (complexity_router). ARTEX calls `medium-tier` directly and never "
        "reaches it.",
        "",
        "## Preconditions in ARTEX",
        "",
        "- ARTEX must send `x-loci-session: artex-task-<id>` and `x-loci-task-class: artex-<worker>`. Without a "
        "session every call stays in the control slice (`control_reason=no_session`) and the snapshot never acts. "
        "Today ARTEX sends no session.",
        "- ARTEX has profile-level `custom_headers` only, so it cannot send a per-worker task class. Until it can, "
        "the per-worker cells never match: the cells collapse to `artex|-` (run with `--collapse-workers` to fit "
        "that cell) and the header must be `x-loci-task-class: artex`." if not collapsed else
        "- This snapshot was fitted with `--collapse-workers`: the single cell is `artex|-`; ARTEX must send "
        "`x-loci-task-class: artex` (profile-level `custom_headers` suffice).",
        f"- The canary acts only on non-tool calls: {nt} of {all_calls} train-eligible ARTEX calls "
        f"({(nt / all_calls * 100 if all_calls else 0):.1f}%). Tool cells are reported as `no_deploy_path`.",
        "",
        "## Operator step (owner only)",
        "",
        "1. Copy the snapshot to a hash-suffixed path next to the proxy config (never overwrite an existing file).",
        "2. Set `LOCI_ROUTER_SNAPSHOT=<that path>` and `LOCI_ROUTER_CANARY_SHARE=0.1`.",
        "3. This needs a proxy restart. A restart is an owner-only action: an agent must not do it (a past proxy "
        "restart caused an outage).",
        "",
        "## Rollback",
        "",
        "- Create the file named by `LOCI_ROUTER_PAUSE_FILE`: the canary stops acting at once, no restart needed.",
        "- Unsetting `LOCI_ROUTER_SNAPSHOT` (or setting `LOCI_ROUTER_CANARY_SHARE=0`) needs a proxy restart "
        "(owner-only), unlike the PAUSE file.",
        "- A watchdog DEGENERATE verdict rolls the router back and writes `<LOCI_ROUTER_LEARN_DIR>/ROLLED_BACK`. "
        "The router never resumes by itself; while the marker exists it stays rolled back across restarts. "
        "Delete the marker only after the cause is understood.",
        "",
        "## Evaluation (copied from eval_report.json)",
        "",
        f"- Supported cells cover {nt_share['supported_eval_calls']} of {nt_share['eval_calls']} eval calls "
        f"({nt_share['of_eval'] * 100:.1f}%; {nt_share['of_non_tool_eval'] * 100:.1f}% of non-tool eval calls).",
        f"- Join: ledger {ds_report['ledger']['methods']}, orphans {ds_report['ledger']['ledger_orphan']}.",
        "",
        "### claims[]",
        "",
    ]
    if not claims:
        lines.append("- none")
    for cl in claims:
        lines.append(f"- `{cl['cell']}`: pi `{cl['pi_arm']}` (incumbent `{cl['incumbent']}`, changed={cl['changed']}), "
                     f"n_eval {cl['n_eval']}, SNIPS {cl['pi']['snips']}, replay {cl['pi']['replay']}, "
                     f"logged {cl['logged']}")
    lines += ["", "### unsupported[]", ""]
    if not unsup:
        lines.append("- none")
    for u in unsup:
        lines.append(f"- `{u['cell']}`: {u['reason']} (pi value null; pi keeps the incumbent)")
    return "\n".join(lines) + "\n"
