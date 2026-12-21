#!/usr/bin/env python3
"""Nightly DRPG policy evolution on the machine that runs Loci (replaces the GitHub workflow, which ran on an
empty runner and could never see data).

Evolves every stored policy and every policy that has trajectory or governed adherence rows under the real Loci
home (an id with rows but no stored policy and no steps is reported as skipped), in batches of at most
64 (loci.drpg.MAX_POLICIES_PER_CALL), and appends ONE JSON summary line to the log (and prints it):

    {"ts", "status": "ok"|"no_data"|"error", "total", "promoted", "demoted", "kept", "errors", "rows_read",
     "results": [...], "exit": 0|1[, "error"]}

Exit 0 for ok and no_data (no policy has rows yet: reported as such, never silent); exit 1 when any policy
evolved to an error (e.g. rows for a policy that is not stored) or the run itself failed.

Defaults: --loci-home is $LOCI_HOME or ~/.loci (policies/, trajectories/, adherence/ under it); --log is
<loci home>/logs/policy_evolve_nightly.jsonl.  Registration as a Windows scheduled task: docs/drpg_loop.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loci.adherence import list_adherence_policies  # noqa: E402
from loci.drpg import MAX_POLICIES_PER_CALL, TrajectoryStore, evolve_all_policies  # noqa: E402
from loci.jsonl_bounds import append_bounded  # noqa: E402
from loci.policy import loci_home, validate_policy_id  # noqa: E402


def stored_policy_ids(policy_dir: Path) -> List[str]:
    """Ids of the policy files in *policy_dir* (stray names skipped)."""
    ids = []
    for path in Path(policy_dir).glob("*.json"):
        try:
            ids.append(validate_policy_id(path.stem))
        except ValueError:
            continue
    return ids


def run(home: Path, policy_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    policy_dir, traj_dir, adh_dir = home / "policies", home / "trajectories", home / "adherence"
    if policy_ids:
        ids = sorted(set(policy_ids))
    else:
        ids = sorted(set(stored_policy_ids(policy_dir)) | set(TrajectoryStore(traj_dir).list_policies())
                     | set(list_adherence_policies(adh_dir)))
    results: List[Dict[str, Any]] = []
    for i in range(0, len(ids), MAX_POLICIES_PER_CALL):
        batch = ids[i:i + MAX_POLICIES_PER_CALL]
        results += asyncio.run(evolve_all_policies(batch, policy_dir, traj_dir, adherence_dir=adh_dir))
    for r in results:
        # rows for a policy that is not stored, none of them a step or a governed call (e.g. a manual row with a
        # made-up id): skipped, not an error, so one stray file cannot fail every night.  Steps or governed calls
        # (unowned_caller_calls: a missing policy has no owners) for a missing policy stay an error.
        if r.get("action") == "error" and r.get("error") == "policy_not_found" and not r.get("steps_analyzed") \
                and not r.get("unowned_caller_calls"):
            r["action"] = "skipped"
            r["reason"] = r.pop("error")
    count = lambda action: sum(1 for r in results if r.get("action") == action)  # noqa: E731
    errors = count("error")
    rows_read = sum(int(r.get("steps_analyzed", 0)) for r in results)
    summary: Dict[str, Any] = {
        "status": "error" if errors else ("ok" if rows_read else "no_data"),
        "total": len(results), "promoted": count("promote"), "demoted": count("demote"), "kept": count("keep"),
        "skipped": count("skipped"), "errors": errors, "rows_read": rows_read,
        "results": results,
    }
    summary["exit"] = 1 if errors else 0
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--loci-home", type=Path, default=None, help="Loci state dir (default $LOCI_HOME or ~/.loci)")
    ap.add_argument("--log", type=Path, default=None, help="summary log (default <home>/logs/policy_evolve_nightly.jsonl)")
    ap.add_argument("--policy-id", action="append", default=None, help="evolve only these (repeatable)")
    args = ap.parse_args(argv)
    home = args.loci_home or loci_home()
    log = args.log or home / "logs" / "policy_evolve_nightly.jsonl"
    ts = datetime.now(timezone.utc).isoformat()
    try:
        summary = run(home, args.policy_id)
    except Exception as exc:  # the run failed: logged and non-zero, never swallowed
        summary = {"status": "error", "error": repr(exc), "exit": 1}
    line = json.dumps({"ts": ts, **summary})
    print(line)
    log.parent.mkdir(parents=True, exist_ok=True)
    append_bounded(log, line)
    return summary["exit"]


if __name__ == "__main__":
    sys.exit(main())
