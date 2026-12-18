#!/usr/bin/env python3
"""Queue re-verification for findings that cite files a merged PR changed.

A merge can make a finding about the code wrong. This poller asks `gh` for the
PRs merged since its per-repo high-water mark, reads each PR's changed files
(with the previous path of a rename and the changed line ranges), and for every
finding that cites one of those paths records the merge on ONE open re-verify
item in the finding's own investigation coordination queue. It never demotes,
retracts or edits a finding; a re-verifier works the queue.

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

Coalescing: a finding has at most one OPEN (queued or claimed) re-verify item.
A later merge citing it is appended to that item's `notes.merges`; once the item
is completed (done/blocked/cancelled) the next merge opens a new one. The item id
is `reverify:<finding id>:<sha[:12] of the merge that opened it>`. A merge SHA
already recorded on any of the finding's items is never recorded again, so a
rerun (or a reset mark) changes nothing.

Churn: a file changed by more than `--churn-threshold` (3) of the repo's merges in
the last `--churn-days` (14) is churned (ci manifests, AGENTS.md). The window is
time-based so a repo merging 150 PRs a week and one merging 3 are weighed over the
same span; both values can be overridden per repo in the config. The window
ends at the run time, so every merge recorded in one run sees the same counts. A churned file
still queues, but a merge whose every cited file is churned is marked
`low_priority` in the notes, and an item
whose merges are all low priority carries `priority: low`.

First run per repo: only PRs merged in the last `--initial-days` (7) are
considered, and the mark is always set, to the newest merge recorded or to the
run time minus `SETTLE` (so `--initial-days 0` queues nothing and starts from now).
Searches start a day before the mark (date-only search, non-UTC day boundary);
only merges older than `SETTLE` are recorded, so a merge the search index shows
within `SETTLE` is not skipped (one indexed later than that can be). A search page
as long as `--limit` (at most `SEARCH_CAP`) degrades the repo and keeps its mark.
Bad config entries degrade only their repo; an unreadable findings or retraction
log degrades the repos whose scope covers it and keeps their marks.
`--dry-run` prints what would be queued and writes nothing, not even the mark.

No webhook: nothing on this host accepts inbound connections, so this polls.
Scheduling: see docs/OPERATIONS.md "Merge re-verification poller".

Usage:
    merge_reverify.py --dry-run [--repo OWNER/NAME ...] [--initial-days 7] [--json]
    merge_reverify.py            # real run: enqueue + advance the marks
"""
from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import logging
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

_SCRIPTS = Path(os.path.dirname(os.path.abspath(__file__)))
_REPO = _SCRIPTS.parent
sys.path.insert(0, str(_REPO / "mcp"))
sys.path.insert(0, str(_SCRIPTS))

import loci_groom  # noqa: E402  - the #563 state rules and the JSONL row reader
from code_ref_paths import FILE_REF_RE  # noqa: E402

logger = logging.getLogger("loci-reverify")

GH_TIMEOUT_S = 90
SCOPE_KIND = "finding_reverify"
ACTION = "re-verify this finding against the merged code; do not demote or retract on this item alone"
OPEN_STATES = ("queued", "claimed")
CHURN_DAYS = 14
MAX_DAYS = 3650
# A merge is only processed (and the mark only moves over it) once it is this
# old: the search index can lag a fresh merge, and a merge it had not indexed
# yet would otherwise sit behind the mark for good.
SETTLE = timedelta(minutes=5)
# GitHub search returns at most this many results, so a larger --limit could
# never see a full page and the cut-off check would pass a truncated list.
SEARCH_CAP = 1000
CHURN_THRESHOLD = 3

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


class ConfigError(ValueError):
    """A repo entry or a setting is invalid."""


def _check_days(name: str, value, allow_zero: bool) -> float:
    # nan fails both comparisons and inf fails the upper bound, so this also
    # rejects non-finite values.
    ok = (isinstance(value, (int, float)) and not isinstance(value, bool)
          and (value >= 0 if allow_zero else value > 0) and value <= MAX_DAYS)
    if not ok:
        span = f"[0, {MAX_DAYS}]" if allow_zero else f"(0, {MAX_DAYS}]"
        raise ConfigError(f"{name} must be a finite number in {span}, got {value!r}")
    return float(value)


def _check_count(name: str, value, minimum: int, maximum: Optional[int] = None) -> int:
    if not (isinstance(value, int) and not isinstance(value, bool) and value >= minimum
            and (maximum is None or value <= maximum)):
        if maximum is not None:
            kind = f"an integer in [{minimum}, {maximum}]"
        else:
            kind = "a non-negative integer" if minimum == 0 else "a positive integer"
        raise ConfigError(f"{name} must be {kind}, got {value!r}")
    return value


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


def build_citation_index(memory_dir: Path, patterns, cache=None) -> tuple:
    """Index in-scope, live findings by the paths they cite.

    Returns `({path: [{investigation_id, finding_id, lines}]}, counts)`. The
    finding's state comes from loci_groom's `_StateCache` (the index pass's rules:
    last row for an id wins, retraction log folded last-entry-wins); cold and
    retracted findings are counted and left out.
    """
    cache = cache if cache is not None else loci_groom._StateCache()
    index: dict = {}
    counts = {"skipped_cold": 0, "skipped_retracted": 0, "findings_citing": 0,
              "retractions_unreadable": []}
    for path in sorted(Path(memory_dir).glob("*/findings.jsonl")):
        inv_dir = path.parent
        inv = inv_dir.name
        if not _in_scope(inv, patterns):
            continue
        try:
            fids = list(cache.findings(inv_dir))
            cache.retractions(inv_dir)
        except OSError as exc:
            # The findings' state is unknown: leave them out and say so; the
            # repos whose scope covers this investigation are degraded.
            counts["retractions_unreadable"].append(inv)
            logger.warning("reverify: state unreadable in %s: %r", inv, exc)
            continue
        for fid in fids:
            state, row, _ts = cache.state(inv_dir, fid)
            cites = finding_citations(row or {})
            if not cites:
                continue
            if state == "cold":
                counts["skipped_cold"] += 1
                continue
            if state == "retracted":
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


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pr_rows(rows) -> list:
    return sorted(
        ({"number": int(r["number"]), "title": r.get("title") or "", "merged_at": r["mergedAt"],
          "merge_sha": (r.get("mergeCommit") or {}).get("oid") or ""} for r in rows if r.get("mergedAt")),
        key=lambda p: (p["merged_at"], p["number"]))


def _search_merged(repo: str, gh: Callable, since: str, limit: int) -> list:
    """Merged PRs from the day before `since` on (the search is date-only and its
    day boundary need not be UTC); callers filter exactly. A page as long as
    `limit` may be cut off, so it raises instead of returning a partial list."""
    day = (datetime.strptime(since[:10], "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    args = ["pr", "list", "--repo", repo, "--state", "merged", "--limit", str(limit),
            "--json", "number,title,mergedAt,mergeCommit", "--search", f"merged:>={day}"]
    rows = json.loads(gh(args) or "[]")
    if len(rows) >= limit:
        raise GhError(f"gh pr list returned {len(rows)} PRs, which is --limit; the list may be cut off")
    return _pr_rows(rows)


def list_merged_prs(repo: str, mark: dict, gh: Callable, limit: int, until: str) -> list:
    """Merged PRs strictly after `mark` (`{merged_at, pr}`) and at or before
    `until` (the settle cutoff), oldest first."""
    key = (mark["merged_at"], int(mark["pr"]))
    return [p for p in _search_merged(repo, gh, mark["merged_at"], limit)
            if (p["merged_at"], p["number"]) > key and p["merged_at"] <= until]


def recent_merged_prs(repo: str, gh: Callable, since: str, limit: int) -> list:
    """The repo's PRs merged at or after `since` up to now (the churn window), oldest first."""
    return [p for p in _search_merged(repo, gh, since, limit) if p["merged_at"] >= since]


_REPO_KEYS = {"investigations", "churn_days", "churn_threshold"}


def _check_globs(value) -> list:
    if not (isinstance(value, list) and value and all(isinstance(g, str) and g for g in value)):
        raise ConfigError("investigations must be a non-empty list of strings")
    return list(value)


def repo_config(value, churn_days: float, churn_threshold: int) -> tuple:
    """`(investigation globs, churn_days, churn_threshold)` from a config entry.

    An entry is a list of globs, or `{"investigations": [...], "churn_days": N,
    "churn_threshold": K}` to override the churn defaults for that repo. Raises
    `ConfigError` for anything else, unknown keys included.
    """
    if isinstance(value, dict):
        unknown = sorted(set(value) - _REPO_KEYS)
        if unknown:
            raise ConfigError(f"unknown keys: {', '.join(unknown)}")
        if "investigations" not in value:
            raise ConfigError("investigations is required")
        return (_check_globs(value["investigations"]),
                _check_days("churn_days", value.get("churn_days", churn_days), allow_zero=False),
                _check_count("churn_threshold", value.get("churn_threshold", churn_threshold), 0))
    if isinstance(value, list):
        return _check_globs(value), churn_days, churn_threshold
    raise ConfigError(f"a repo entry must be a list of investigation globs or an object, got {value!r}")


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


def match_pr(files: list, index: dict, patterns, churn: Optional[dict] = None) -> dict:
    """`{(investigation, finding): [file notes]}` for in-scope findings citing a changed path.

    `churn` maps a path to how many recent merges changed it; each file note
    carries that count as `recent_merges_touching`.
    """
    churn = churn or {}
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
                    "recent_merges_touching": churn.get(f["path"], 0),
                })
    return hits


def churn_counts(file_lists) -> dict:
    """`{path: number of merges that changed it}` over the given merges' file lists."""
    counts: dict = {}
    for paths in file_lists:
        for path in set(paths):
            counts[path] = counts.get(path, 0) + 1
    return counts


# --- queue --------------------------------------------------------------------

def item_id(finding_id: str, merge_sha: str) -> str:
    return f"reverify:{finding_id}:{merge_sha[:12]}"


def _notes(item: dict) -> dict:
    try:
        notes = json.loads(item.get("notes") or "")
    except ValueError:
        return {}
    return notes if isinstance(notes, dict) else {}


def _item_notes(inv: str, fid: str, merges: list) -> str:
    return json.dumps({
        "kind": "merge_reverify", "action": ACTION, "finding_id": fid, "investigation_id": inv,
        "priority": "low" if all(m["low_priority"] for m in merges) else "normal",
        "merges": merges,
    }, sort_keys=True)


def plan_merge(items: list, fid: str, merge_sha: str) -> tuple:
    """Decide what one merge does to a finding's queue items.

    `("already", item)` when an item already records this SHA; `("append", item)`
    when the finding has an open item; else `("create", None)`.
    """
    mine = [i for i in items if isinstance(i, dict) and i.get("scope_kind") == SCOPE_KIND
            and i.get("scope_targets") == [fid]]
    for i in mine:
        if merge_sha in [m.get("merge_sha") for m in _notes(i).get("merges") or []]:
            return "already", i
    open_items = [i for i in mine if i.get("state") in OPEN_STATES]
    if open_items:
        return "append", open_items[-1]
    return "create", None


def _append_merge(item: dict, inv: str, fid: str, merge: dict) -> None:
    item["notes"] = _item_notes(inv, fid, (_notes(item).get("merges") or []) + [merge])


def _apply_locked(memory_dir: Path, inv: str, fid: str, merge: dict, cache) -> str:
    """One queue write under the investigation lock: `queued`, `appended`,
    `already_queued`, `now_<state>`, `acl_denied`, or `failed:<why>`.

    `_queue_locked` holds `<investigation>/.lock` while `locked` runs, so the
    state re-read (`_StateCache.state`, which takes no lock itself) and the queue
    write happen under that one lock acquisition.
    """
    import inv_store
    import investigation_tools as it
    if inv_store.acl_denied_json(inv, None):
        return "acl_denied"
    inv_dir = Path(memory_dir) / inv

    def locked(manifest):
        try:
            state, _row, _ts = cache.state(inv_dir, fid)
        except OSError:
            return json.dumps({"error": "finding state unreadable (OSError)"})
        if state != "indexable":
            return json.dumps({"skipped": state})
        action, item = plan_merge(manifest["coordination"]["items"], fid, merge["merge_sha"])
        if action == "already":
            return json.dumps({"already": True})
        if action == "append":
            _append_merge(item, inv, fid, merge)
            item["updated_at"] = inv_store._now()
            inv_store._save_manifest(manifest)
            return json.dumps({"appended": True})
        return it._queue_enqueue_locked(manifest, inv, item_id=item_id(fid, merge["merge_sha"]),
                                        scope_kind=SCOPE_KIND, scope_targets=[fid],
                                        notes=_item_notes(inv, fid, [merge]))

    res = json.loads(it._queue_locked(inv, locked))
    if res.get("queued") is True:
        return "queued"
    if res.get("appended") is True:
        return "appended"
    if res.get("already") is True:
        return "already_queued"
    if res.get("skipped"):
        return f"now_{res['skipped']}"
    return f"failed:{res.get('error') or res} {res.get('detail') or ''}".strip()


class _DryQueue:
    """Read-only copy of each investigation's queue that a dry run plans against."""

    def __init__(self):
        self._items: dict = {}

    def apply(self, inv: str, fid: str, merge: dict) -> str:
        import inv_store
        if inv not in self._items:
            manifest = inv_store._load_manifest_fresh(inv) or {}
            self._items[inv] = copy.deepcopy((manifest.get("coordination") or {}).get("items") or [])
        items = self._items[inv]
        action, item = plan_merge(items, fid, merge["merge_sha"])
        if action == "already":
            return "already_queued"
        if action == "append":
            _append_merge(item, inv, fid, merge)
            return "appended"
        items.append({"id": item_id(fid, merge["merge_sha"]), "scope_kind": SCOPE_KIND,
                      "scope_targets": [fid], "state": "queued", "notes": _item_notes(inv, fid, [merge])})
        return "queued"


# --- state --------------------------------------------------------------------

def load_state(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1, "repos": {}, "churn_files": {}}
    data.setdefault("repos", {})
    data.setdefault("churn_files", {})
    return data


def save_state(path: Path, state: dict, now: datetime) -> None:
    import inv_store
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _iso(now)
    inv_store._atomic_write_text(Path(path), json.dumps(state, indent=2, sort_keys=True))


# --- run ----------------------------------------------------------------------

def run(memory_dir: Path, state_path: Path, scopes: dict, gh: Callable = run_gh,
        dry_run: bool = True, initial_days: float = 7, limit: int = 1000,
        churn_days: float = CHURN_DAYS, churn_threshold: int = CHURN_THRESHOLD,
        now: Optional[datetime] = None) -> dict:
    import inv_store
    initial_days = _check_days("initial_days", initial_days, allow_zero=True)
    churn_days = _check_days("churn_days", churn_days, allow_zero=False)
    churn_threshold = _check_count("churn_threshold", churn_threshold, 0)
    limit = _check_count("limit", limit, 1, SEARCH_CAP)
    if not isinstance(scopes, dict):
        raise ConfigError(f"the config must be a JSON object of repo entries, got {type(scopes).__name__}")
    memory_dir = Path(memory_dir)
    prev_root = inv_store._get_memory_dir
    inv_store.register(lambda: memory_dir)
    try:
        return _run(memory_dir, Path(state_path), scopes, gh, dry_run, initial_days, limit,
                    churn_days, churn_threshold, now or datetime.now(timezone.utc))
    finally:
        inv_store._get_memory_dir = prev_root


def _run(memory_dir, state_path, scopes, gh, dry_run, initial_days, limit,
         churn_days, churn_threshold, now) -> dict:
    configs, bad = {}, {}
    for repo, value in scopes.items():
        try:
            configs[repo] = repo_config(value, churn_days, churn_threshold)
        except ConfigError as exc:
            bad[repo] = str(exc)
    all_patterns = [p for cfg in configs.values() for p in cfg[0]]
    settled = _iso(now - SETTLE)
    cache = loci_groom._StateCache()
    index, counts = build_citation_index(memory_dir, all_patterns, cache)
    state = load_state(state_path)
    unreadable = counts["retractions_unreadable"]
    report = {"dry_run": dry_run, "status": "ok", **counts, "repos": {}}
    dry = _DryQueue()
    changed = False
    for repo, why in bad.items():
        report["repos"][repo] = {"error": f"config: {why}", "prs_scanned": 0, "matched": 0,
                                 "queued": 0, "appended": 0, "already_queued": 0, "low_priority": 0,
                                 "would_queue": [], "failed": []}
        report["status"] = "degraded"
    for repo, (patterns, repo_churn_days, repo_churn_threshold) in configs.items():
        rep = {"prs_scanned": 0, "matched": 0, "queued": 0, "appended": 0, "already_queued": 0,
               "low_priority": 0, "would_queue": [], "skipped_now_cold": 0,
               "skipped_now_retracted": 0, "skipped_now_gone": 0, "acl_denied": 0, "failed": []}
        report["repos"][repo] = rep
        mark = state["repos"].get(repo)
        first_run = mark is None
        if first_run:
            mark = {"merged_at": _iso(now - timedelta(days=initial_days)), "pr": 0, "merge_sha": ""}
        churn_cache = {str(k): v for k, v in (state["churn_files"].get(repo) or {}).items()}

        def files_of(number):
            if str(number) not in fetched:
                fetched[str(number)] = pr_files(repo, number, gh)
            return fetched[str(number)]

        fetched: dict = {}
        try:
            prs = list_merged_prs(repo, mark, gh, limit, settled)
            window = recent_merged_prs(repo, gh, _iso(now - timedelta(days=repo_churn_days)), limit)
            window_files = []
            for w in window:
                if str(w["number"]) in churn_cache:
                    window_files.append(churn_cache[str(w["number"])])
                else:
                    window_files.append([f["path"] for f in files_of(w["number"])])
        except (GhError, ValueError, KeyError) as exc:
            rep["error"] = str(exc)
            report["status"] = "degraded"
            continue
        churn = churn_counts(window_files)
        # Findings in these investigations were left out of the index, so the
        # PRs below may miss them: record what can be recorded, keep the mark.
        blind = [inv for inv in unreadable if _in_scope(inv, patterns)]
        if blind:
            rep["error"] = f"retraction log unreadable in: {', '.join(blind)}"
        new_mark = None
        for pr in prs:
            try:
                files = files_of(pr["number"])
            except (GhError, ValueError, KeyError) as exc:
                rep["error"] = f"PR #{pr['number']}: {exc}"
                break
            rep["prs_scanned"] += 1
            hits = match_pr(files, index, patterns, churn)
            pr_ok = True
            for (inv, fid), fnotes in sorted(hits.items()):
                rep["matched"] += 1
                low = all(f["recent_merges_touching"] > repo_churn_threshold for f in fnotes)
                rep["low_priority"] += int(low)
                merge = {"repo": repo, "pr": pr["number"], "pr_title": pr["title"],
                         "merge_sha": pr["merge_sha"], "merged_at": pr["merged_at"],
                         "low_priority": low, "files": fnotes}
                if dry_run:
                    outcome = dry.apply(inv, fid, merge)
                    if outcome != "already_queued":
                        rep["would_queue"].append({
                            "investigation_id": inv, "finding_id": fid, "pr": pr["number"],
                            "action": "append" if outcome == "appended" else "create",
                            "low_priority": low, "files": [f["path"] for f in fnotes]})
                    else:
                        rep["already_queued"] += 1
                    continue
                outcome = _apply_locked(memory_dir, inv, fid, merge, cache)
                if outcome in ("queued", "appended", "already_queued", "acl_denied"):
                    rep[outcome] += 1
                elif outcome.startswith("now_"):
                    rep[f"skipped_{outcome}"] += 1
                else:
                    rep["failed"].append({"finding_id": fid, "pr": pr["number"], "why": outcome})
                    pr_ok = False
            if not pr_ok:
                break  # keep the mark before this PR so the next run retries it
            new_mark = {"merged_at": pr["merged_at"], "pr": pr["number"], "merge_sha": pr["merge_sha"]}
        if rep.get("error") or rep["failed"]:
            report["status"] = "degraded"
        if dry_run:
            continue
        if new_mark and not blind:
            state["repos"][repo] = new_mark
        elif first_run and not rep.get("error") and not rep["failed"]:
            state["repos"][repo] = {"merged_at": settled, "pr": 0, "merge_sha": ""}
        changed = True
        keep = {str(w["number"]) for w in window}
        state["churn_files"][repo] = {
            k: v for k, v in {**churn_cache, **{n: [f["path"] for f in fs] for n, fs in fetched.items()}}.items()
            if k in keep}
    if changed:
        save_state(state_path, state, now)
    return report


def _summary(report: dict) -> str:
    lines = [f"merge_reverify dry_run={report['dry_run']} status={report['status']} "
             f"findings_citing={report['findings_citing']} skipped_cold={report['skipped_cold']} "
             f"skipped_retracted={report['skipped_retracted']}"]
    for repo, rep in report["repos"].items():
        if report["dry_run"]:
            created = sum(1 for w in rep["would_queue"] if w["action"] == "create")
            appended = len(rep["would_queue"]) - created
        else:
            created, appended = rep["queued"], rep["appended"]
        lines.append(f"  {repo}: prs={rep['prs_scanned']} matched={rep['matched']} new_items={created} "
                     f"appended={appended} low_priority={rep['low_priority']} already={rep['already_queued']}"
                     + (f" ERROR={rep['error']}" if rep.get("error") else ""))
        for w in rep["would_queue"]:
            lines.append(f"    PR #{w['pr']} {w['action']}{' (low)' if w['low_priority'] else ''} -> "
                         f"{w['investigation_id']}/{w['finding_id']} {','.join(w['files'])}")
    return "\n".join(lines)


def _cli(check, *args):
    def parse(text):
        try:
            return check(*args[:1], float(text) if check is _check_days else int(text), *args[1:])
        except ConfigError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid {'float' if check is _check_days else 'int'} "
                                             f"value: {text!r}") from exc
    return parse


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print what would be queued; write nothing")
    ap.add_argument("--repo", action="append", help="limit to these OWNER/NAME repos")
    ap.add_argument("--config", help="JSON {repo: [investigation globs] | {investigations, churn_days, "
                                     "churn_threshold}} replacing DEFAULT_SCOPES")
    ap.add_argument("--initial-days", type=_cli(_check_days, "initial_days", True), default=7.0,
                    help="first run per repo: consider merges from the last N days (0 = start now)")
    ap.add_argument("--churn-days", type=_cli(_check_days, "churn_days", False), default=float(CHURN_DAYS),
                    help="merges in the last N days are counted for churn (per-repo override in --config)")
    ap.add_argument("--churn-threshold", type=_cli(_check_count, "churn_threshold", 0), default=CHURN_THRESHOLD,
                    help="a file changed by more than this many of the window's merges is churned")
    ap.add_argument("--state", help="state file (default <memory dir>/_reverify/state.json)")
    ap.add_argument("--limit", type=_cli(_check_count, "limit", 1, SEARCH_CAP), default=SEARCH_CAP,
                    help="max PRs per gh search; a full page degrades the repo instead of guessing")
    ap.add_argument("--json", action="store_true")
    return ap.parse_args(argv)


def select_scopes(config_path: Optional[str], repos) -> dict:
    """The repo entries to run: the config file (or `DEFAULT_SCOPES`), narrowed to
    `repos`. Raises `ConfigError` for unreadable or non-object JSON and unknown repos;
    each entry itself is validated per repo by `run`."""
    if config_path:
        try:
            scopes = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ConfigError(f"the config is not valid JSON: {exc}") from exc
        except OSError as exc:
            raise ConfigError(f"the config could not be read: {exc}") from exc
        if not isinstance(scopes, dict):
            raise ConfigError(f"the config must be a JSON object of repo entries, got {type(scopes).__name__}")
    else:
        scopes = dict(DEFAULT_SCOPES)
    if repos:
        unknown = [r for r in repos if r not in scopes]
        if unknown:
            raise ConfigError(f"unknown repo: {', '.join(unknown)}")
        scopes = {r: scopes[r] for r in repos}
    return scopes


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        scopes = select_scopes(a.config, a.repo)
    except ConfigError as exc:
        sys.stderr.write(f"merge_reverify.py: error: {exc}\n")
        return 2
    memory_dir = loci_groom.MEMORY_DIR
    state_path = Path(a.state) if a.state else memory_dir / "_reverify" / "state.json"
    report = run(memory_dir, state_path, scopes, dry_run=a.dry_run, initial_days=a.initial_days, limit=a.limit,
                 churn_days=a.churn_days, churn_threshold=a.churn_threshold)
    print(json.dumps(report, indent=2) if a.json else _summary(report))
    return 0 if report["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
