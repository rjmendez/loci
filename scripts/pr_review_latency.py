#!/usr/bin/env python3
"""PR review latency: hours from a PR opening to its first non-author review (team metric d).

Reads ``gh pr list --json number,createdAt,author,reviews,comments,state,isDraft`` (read-only) and prints, per PR,
the hours to the first review, plus a summary (PRs, reviewed, median, max).

Two review signals count, whichever comes first:
  * a formal GitHub review by a login other than the PR's author;
  * a PR comment whose first line matches ``--marker`` (default: ``Review at <sha>`` / ``Delta re-review at <sha>``).
    Every agent here posts as the same GitHub login, so a review by another session shows up as a comment under the
    author's own login; the marker is how it is told apart from ordinary comments.
A PR with neither is "none" and is left out of the median.

    python scripts/pr_review_latency.py --repo rjmendez/loci --limit 30
    python scripts/pr_review_latency.py --json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import UTC, datetime

DEFAULT_MARKER = r"^\s*(?:delta\s+re-?review|re-?review|review)\s+at\s+[0-9a-f]{7,40}\b"
GH_FIELDS = "number,createdAt,author,reviews,comments,state,isDraft"


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)      # py311+ reads the trailing Z


def first_review(pr: dict, marker: re.Pattern) -> tuple:
    """``(datetime, kind)`` of the earliest review of ``pr``, or ``(None, None)``. kind: "review" or "comment"."""
    author = (pr.get("author") or {}).get("login", "")
    found = []
    for r in pr.get("reviews") or []:
        who = (r.get("author") or {}).get("login", "")
        if r.get("submittedAt") and who and who != author:
            found.append((parse_time(r["submittedAt"]), "review"))
    for c in pr.get("comments") or []:
        first_line = (c.get("body") or "").lstrip().split("\n", 1)[0]
        if c.get("createdAt") and marker.match(first_line):
            found.append((parse_time(c["createdAt"]), "comment"))
    return min(found, key=lambda x: x[0]) if found else (None, None)


def latency_rows(prs: list, marker: re.Pattern) -> list:
    """One dict per PR, newest number first: number, state, draft, hours (float or None), via."""
    rows = []
    for pr in sorted(prs, key=lambda p: p["number"], reverse=True):
        when, kind = first_review(pr, marker)
        hours = None
        if when is not None:
            hours = max(0.0, (when - parse_time(pr["createdAt"])).total_seconds() / 3600.0)
        rows.append({"number": pr["number"], "state": pr.get("state", ""), "draft": bool(pr.get("isDraft")),
                     "hours": hours, "via": kind})
    return rows


def summarize(rows: list) -> dict:
    hours = [r["hours"] for r in rows if r["hours"] is not None]
    return {"prs": len(rows), "reviewed": len(hours), "unreviewed": len(rows) - len(hours),
            "median_hours": statistics.median(hours) if hours else None,
            "max_hours": max(hours) if hours else None}


def fetch(repo: str, limit: int, run=None) -> list:
    run = run or subprocess.run                # looked up at call time, so a caller or test can replace subprocess.run
    cmd = ["gh", "pr", "list", "--repo", repo, "--state", "all", "--limit", str(limit), "--json", GH_FIELDS]
    proc = run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh pr list failed ({proc.returncode}): {(proc.stderr or '').strip()[:300]}")
    return json.loads(proc.stdout)


def render(rows: list, summary: dict, stamp: str, repo: str) -> str:
    out = [f"PR review latency, {repo}, read {stamp}"]
    for r in rows:
        h = "none" if r["hours"] is None else f"{r['hours']:.1f} h ({r['via']})"
        out.append(f"#{r['number']:<5} {r['state']:<7}{' draft' if r['draft'] else '      '} {h}")
    med = "n/a" if summary["median_hours"] is None else f"{summary['median_hours']:.1f} h"
    mx = "n/a" if summary["max_hours"] is None else f"{summary['max_hours']:.1f} h"
    out.append(f"{summary['prs']} PRs; {summary['reviewed']} reviewed, {summary['unreviewed']} none; "
               f"median {med}, max {mx}")
    return "\n".join(out)


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description="Hours from PR open to first non-author review.")
    p.add_argument("--repo", default="rjmendez/loci")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--marker", default=DEFAULT_MARKER, help="regex for the first line of a review comment")
    p.add_argument("--json", action="store_true", help="print rows and summary as JSON")
    args = p.parse_args(argv)
    try:
        marker = re.compile(args.marker, re.IGNORECASE)
    except re.error as exc:
        sys.stderr.write(f"bad --marker: {exc}\n")
        return 2
    try:
        prs = fetch(args.repo, args.limit)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    rows = latency_rows(prs, marker)
    summary = summarize(rows)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.json:
        print(json.dumps({"repo": args.repo, "read_at": stamp, "rows": rows, "summary": summary}))
    else:
        print(render(rows, summary, stamp, args.repo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
