#!/usr/bin/env python3
"""Queue re-verification for findings that cite files a merged PR changed.

A merge can make a finding about the code wrong. This poller asks `gh` for the
PRs merged since its per-repo high-water mark, reads each PR's changed files
(with the previous path of a rename and the changed line ranges), and for every
finding that cites one of those paths puts ONE item into the finding's own
investigation coordination queue: re-verify finding F against merge M. It never
demotes, retracts or edits a finding; a re-verifier works the queue.

Matching is exact: a finding cites `mcp/server.py` when its text carries that
path (parsed with the same grammar `investigation_store` stamps `code_refs` with,
`code_ref_paths.FILE_REF_RE`) or its `code_refs` names it. A bare `server.py`
does not match `mcp/server.py`, and nothing is keyword-matched. Each repo is
scoped to the investigations whose findings are about it (`DEFAULT_SCOPES`,
override with `--config`), because generic paths such as `README.md` or
`scripts/build.js` exist in many repos.

Cold and retracted findings are skipped with PR #563's state rules: the last row
for the id decides the tier, and the investigation's `retractions.jsonl` is
folded last-entry-wins. The state is read again under the investigation `.lock`
at enqueue time (the lock `memory_demote`/`memory_retract` write under), so a
finding demoted after the scan is not queued.

Idempotent: the item id is `reverify:<finding id>:<merge sha[:12]>`, and the
queue refuses an existing id, so a rerun (or a reset mark) never duplicates.
`--dry-run` prints what would be queued and writes nothing, not even the mark.

No webhook: nothing on this host accepts inbound connections, so this polls.
Scheduling: see docs/OPERATIONS.md "Merge re-verification poller".

Usage:
    merge_reverify.py --dry-run [--repo OWNER/NAME ...] [--initial 20] [--json]
    merge_reverify.py            # real run: enqueue + advance the marks
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

_SCRIPTS = Path(os.path.dirname(os.path.abspath(__file__)))
_REPO = _SCRIPTS.parent
sys.path.insert(0, str(_REPO / "mcp"))
sys.path.insert(0, str(_SCRIPTS))

import loci_groom  # noqa: E402  - the #563 state rules and the JSONL row reader
from code_ref_paths import FILE_REF_RE  # noqa: E402

GH_TIMEOUT_S = 90
SCOPE_KIND = "finding_reverify"
ACTION = "re-verify this finding against the merged code; do not demote or retract on this item alone"

# Repo -> investigation-id globs whose findings are about that repo. Measured on
# the live corpus 2026-12-17: investigations citing paths that exist only in that
# repo's tree.
DEFAULT_SCOPES: dict[str, list[str]] = {
    "rjmendez/loci": ["loci-*"],
    "rjmendez/bma360dx-firmware": ["bma360*", "bma-*", "edge-p2p-*"],
    "rjmendez/flybrain": ["flybrain-*", "swarm-cooperation-*"],
    "rjmendez/dama-gotchi": ["dama-*"],
    "rjmendez/hugbot5000": ["hugbot5000-*"],
    "rjmendez/Circuit-Sword-Trixie": ["circuit-sword-*", "circuitsword-*", "diy-rtk-*"],
    "rjmendez/tnm5000": ["tnm5000*"],
    "rjmendez/bio-automation": ["bio-*"],
}


class GhError(RuntimeError):
    """A `gh` call failed or timed out."""


def run_gh(args: list) -> str:
    try:
        proc = subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf-8",
                              timeout=GH_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise GhError(f"gh timed out after {GH_TIMEOUT_S}s: {' '.join(args[:3])}") from exc
    except OSError as exc:
        raise GhError(f"gh not runnable: {exc}") from exc
    if proc.returncode != 0:
        raise GhError((proc.stderr or "").strip() or f"gh exited {proc.returncode}")
    return proc.stdout


# --- citations ----------------------------------------------------------------

def _norm(path: str) -> str:
    path = str(path or "").strip()
    while path.startswith("./"):
        path = path[2:]
    return path


def finding_citations(finding: dict) -> dict:
    """`{path: set(cited line numbers)}` from the text and the stamped `code_refs`."""
    out: dict = {}
    for m in FILE_REF_RE.finditer(str(finding.get("text") or "")):
        lines = out.setdefault(_norm(m.group(1)), set())
        if m.group(2):
            lines.add(int(m.group(2)))
    for ref in finding.get("code_refs") or []:
        if isinstance(ref, dict) and ref.get("path"):
            out.setdefault(_norm(str(ref["path"]).split(":")[0]), set())
    out.pop("", None)
    return out


def _in_scope(investigation_id: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(investigation_id, p) for p in patterns)


def build_citation_index(memory_dir: Path, patterns) -> tuple:
    """Index in-scope, live findings by the paths they cite.

    Returns `({path: [{investigation_id, finding_id, lines}]}, counts)`. The last
    row for an id is the finding as it stands; cold and retracted findings are
    counted and left out.
    """
    import inv_store
    index: dict = {}
    counts = {"skipped_cold": 0, "skipped_retracted": 0, "findings_citing": 0}
    for path in sorted(Path(memory_dir).glob("*/findings.jsonl")):
        inv = path.parent.name
        if not _in_scope(inv, patterns):
            continue
        last: dict = {}
        for _p, row in loci_groom._iter_located_file(path):
            if isinstance(row, dict) and row.get("id"):
                last[str(row["id"])] = row
        retracted = inv_store._fold_retracted_ids(path.parent / "retractions.jsonl")
        for fid, row in last.items():
            cites = finding_citations(row)
            if not cites:
                continue
            if (row.get("tier") or "warm") == "cold":
                counts["skipped_cold"] += 1
                continue
            if fid in retracted:
                counts["skipped_retracted"] += 1
                continue
            counts["findings_citing"] += 1
            for cpath, lines in cites.items():
                index.setdefault(cpath, []).append(
                    {"investigation_id": inv, "finding_id": fid, "lines": sorted(lines)})
    return index, counts


# --- GitHub -------------------------------------------------------------------

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def parse_hunks(patch: Optional[str]) -> tuple:
    """`(old_ranges, new_ranges)` as inclusive `[start, end]` pairs from a unified diff."""
    old, new = [], []
    for m in _HUNK_RE.finditer(patch or ""):
        for start, count, out in ((m.group(1), m.group(2), old), (m.group(3), m.group(4), new)):
            n = 1 if count is None else int(count)
            if n:
                out.append([int(start), int(start) + n - 1])
    return old, new


def list_merged_prs(repo: str, mark: Optional[dict], gh: Callable, initial: int, limit: int) -> list:
    """Merged PRs after `mark`, oldest first; the newest `initial` when there is no mark."""
    args = ["pr", "list", "--repo", repo, "--state", "merged",
            "--limit", str(limit if mark else initial),
            "--json", "number,title,mergedAt,mergeCommit"]
    if mark:
        args += ["--search", f"merged:>={mark['merged_at'][:10]}"]
    rows = json.loads(gh(args) or "[]")
    prs = sorted(
        ({"number": int(r["number"]), "title": r.get("title") or "", "merged_at": r["mergedAt"],
          "merge_sha": (r.get("mergeCommit") or {}).get("oid") or ""} for r in rows if r.get("mergedAt")),
        key=lambda p: (p["merged_at"], p["number"]))
    if mark:
        key = (mark["merged_at"], int(mark["pr"]))
        return [p for p in prs if (p["merged_at"], p["number"]) > key]
    return prs[-initial:] if initial else []


def pr_files(repo: str, number: int, gh: Callable) -> list:
    out = gh(["api", "--paginate", "--jq", ".[] | {filename, previous_filename, status, patch}",
              f"repos/{repo}/pulls/{number}/files?per_page=100"])
    files = []
    for line in (out or "").splitlines():
        if line.strip():
            r = json.loads(line)
            old, new = parse_hunks(r.get("patch"))
            files.append({"path": r["filename"], "previous_path": r.get("previous_filename") or None,
                          "status": r.get("status") or "", "old": old, "new": new})
    return files


def match_pr(files: list, index: dict, patterns) -> dict:
    """`{(investigation, finding): [file notes]}` for in-scope findings citing a changed path."""
    hits: dict = {}
    for f in files:
        for cited in [f["path"]] + ([f["previous_path"]] if f["previous_path"] else []):
            for e in index.get(_norm(cited), []):
                if not _in_scope(e["investigation_id"], patterns):
                    continue
                in_hunks = [ln for ln in e["lines"] if any(a <= ln <= b for a, b in f["old"])]
                hits.setdefault((e["investigation_id"], e["finding_id"]), []).append({
                    "path": f["path"], "previous_path": f["previous_path"], "status": f["status"],
                    "cited_as": _norm(cited), "cited_lines": e["lines"],
                    "cited_lines_in_changed_hunks": in_hunks,
                    "changed_old_ranges": f["old"], "changed_new_ranges": f["new"],
                })
    return hits


# --- queue --------------------------------------------------------------------

def item_id(finding_id: str, merge_sha: str) -> str:
    return f"reverify:{finding_id}:{merge_sha[:12]}"


def _existing_item_ids(investigation_id: str) -> set:
    """Read-only: the ids already in the investigation's queue (no lock, no mkdir)."""
    import inv_store
    manifest = inv_store._load_manifest_fresh(investigation_id) or {}
    return {str(i.get("id")) for i in ((manifest.get("coordination") or {}).get("items") or [])
            if isinstance(i, dict)}


def _enqueue(memory_dir: Path, inv: str, fid: str, iid: str, notes: str) -> str:
    """One queue write under the investigation lock: `queued`, `already_queued`,
    `now_<state>` when the finding turned cold/retracted/gone, `acl_denied`, or `failed:<why>`."""
    import inv_store
    import investigation_tools as it
    if inv_store.acl_denied_json(inv, None):
        return "acl_denied"
    findings = Path(memory_dir) / inv / "findings.jsonl"

    def locked(manifest):
        state = loci_groom._current_state(findings, fid)
        if state != "indexable":
            return json.dumps({"skipped": state})
        return it._queue_enqueue_locked(manifest, inv, item_id=iid, scope_kind=SCOPE_KIND,
                                        scope_targets=[fid], notes=notes)

    res = json.loads(it._queue_locked(inv, locked))
    if res.get("queued") is True:
        return "queued"
    if res.get("skipped"):
        return f"now_{res['skipped']}"
    err = str(res.get("error") or res)
    if err == f"Queue item '{iid}' already exists.":
        return "already_queued"
    return f"failed:{err} {res.get('detail') or ''}".strip()


# --- state --------------------------------------------------------------------

def load_state(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1, "repos": {}}
    data.setdefault("repos", {})
    return data


def save_state(path: Path, state: dict) -> None:
    import inv_store
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    inv_store._atomic_write_text(Path(path), json.dumps(state, indent=2, sort_keys=True))


# --- run ----------------------------------------------------------------------

def run(memory_dir: Path, state_path: Path, scopes: dict, gh: Callable = run_gh,
        dry_run: bool = True, initial: int = 20, limit: int = 200) -> dict:
    import inv_store
    memory_dir = Path(memory_dir)
    prev_root = inv_store._get_memory_dir
    inv_store.register(lambda: memory_dir)
    try:
        return _run(memory_dir, Path(state_path), scopes, gh, dry_run, initial, limit)
    finally:
        inv_store._get_memory_dir = prev_root


def _run(memory_dir, state_path, scopes, gh, dry_run, initial, limit) -> dict:
    all_patterns = [p for pats in scopes.values() for p in pats]
    index, counts = build_citation_index(memory_dir, all_patterns)
    state = load_state(state_path)
    report = {"dry_run": dry_run, "status": "ok", **counts, "repos": {}}
    changed = False
    for repo, patterns in scopes.items():
        rep = {"prs_scanned": 0, "matched": 0, "queued": 0, "already_queued": 0,
               "would_queue": [], "skipped_now_cold": 0, "skipped_now_retracted": 0,
               "skipped_now_gone": 0, "acl_denied": 0, "failed": []}
        report["repos"][repo] = rep
        mark = state["repos"].get(repo)
        try:
            prs = list_merged_prs(repo, mark, gh, initial, limit)
        except (GhError, ValueError, KeyError) as exc:
            rep["error"] = str(exc)
            report["status"] = "degraded"
            continue
        for pr in prs:
            try:
                files = pr_files(repo, pr["number"], gh)
            except (GhError, ValueError, KeyError) as exc:
                rep["error"] = f"PR #{pr['number']}: {exc}"
                break
            rep["prs_scanned"] += 1
            hits = match_pr(files, index, patterns)
            pr_ok = True
            for (inv, fid), fnotes in sorted(hits.items()):
                rep["matched"] += 1
                iid = item_id(fid, pr["merge_sha"])
                if dry_run:
                    if iid in _existing_item_ids(inv):
                        rep["already_queued"] += 1
                    else:
                        rep["would_queue"].append({"investigation_id": inv, "finding_id": fid,
                                                   "pr": pr["number"], "item_id": iid,
                                                   "files": [f["path"] for f in fnotes]})
                    continue
                notes = json.dumps({
                    "kind": "merge_reverify", "action": ACTION, "finding_id": fid,
                    "investigation_id": inv, "repo": repo, "pr": pr["number"],
                    "pr_title": pr["title"], "merge_sha": pr["merge_sha"],
                    "merged_at": pr["merged_at"], "files": fnotes,
                }, sort_keys=True)
                outcome = _enqueue(memory_dir, inv, fid, iid, notes)
                if outcome in ("queued", "already_queued", "acl_denied"):
                    rep[outcome] += 1
                elif outcome.startswith("now_"):
                    rep[f"skipped_{outcome}"] += 1
                else:
                    rep["failed"].append({"item_id": iid, "why": outcome})
                    pr_ok = False
            if not pr_ok:
                break  # keep the mark before this PR so the next run retries it
            if not dry_run:
                state["repos"][repo] = {"merged_at": pr["merged_at"], "pr": pr["number"],
                                        "merge_sha": pr["merge_sha"]}
                changed = True
        if rep.get("error") or rep["failed"]:
            report["status"] = "degraded"
    if changed:
        save_state(state_path, state)
    return report


def _summary(report: dict) -> str:
    lines = [f"merge_reverify dry_run={report['dry_run']} status={report['status']} "
             f"findings_citing={report['findings_citing']} skipped_cold={report['skipped_cold']} "
             f"skipped_retracted={report['skipped_retracted']}"]
    for repo, rep in report["repos"].items():
        n = len(rep["would_queue"]) if report["dry_run"] else rep["queued"]
        lines.append(f"  {repo}: prs={rep['prs_scanned']} matched={rep['matched']} "
                     f"{'would_queue' if report['dry_run'] else 'queued'}={n} "
                     f"already={rep['already_queued']}" + (f" ERROR={rep['error']}" if rep.get("error") else ""))
        for w in rep["would_queue"]:
            lines.append(f"    PR #{w['pr']} -> {w['investigation_id']}/{w['finding_id']} {','.join(w['files'])}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print what would be queued; write nothing")
    ap.add_argument("--repo", action="append", help="limit to these OWNER/NAME repos")
    ap.add_argument("--config", help="JSON {repo: [investigation globs]} replacing DEFAULT_SCOPES")
    ap.add_argument("--initial", type=int, default=20, help="PRs to scan for a repo with no mark yet")
    ap.add_argument("--state", help="state file (default <memory dir>/_reverify/state.json)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    scopes = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else dict(DEFAULT_SCOPES)
    if a.repo:
        scopes = {r: scopes[r] for r in a.repo}
    memory_dir = loci_groom.MEMORY_DIR
    state_path = Path(a.state) if a.state else memory_dir / "_reverify" / "state.json"
    report = run(memory_dir, state_path, scopes, dry_run=a.dry_run, initial=a.initial)
    print(json.dumps(report, indent=2) if a.json else _summary(report))
    return 0 if report["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
