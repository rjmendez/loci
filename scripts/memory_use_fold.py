#!/usr/bin/env python3
"""Fold the memory injection log into a weekly metrics row and open gaps past the thresholds.

    memory_use_fold.py --memory-dir <memory-sessions dir> [--hook-path <installed hook>] ...

Reads, beside the server's other logs (``<memory dir>/../instrumentation``):

  memory_use_hook.jsonl[.N]   what the grounding hook injected (schema 1), and the
                              ``referenced`` rows of session_end_sync.py
  memory_use.jsonl[.N]        the server's ``cited`` and ``answer_check`` rows

and the investigation logs under ``<memory dir>``, which alone say what was revoked and when.
A payload flag is never read.

Writes there: ``memory_use_state.json`` (so log rotation loses nothing), one row per run in
``memory_use_weekly.jsonl`` (the 7 days up to the run; readers take the last row per ISO
week), ``would_suppress.jsonl`` (listed only, nothing acts on it), ``use_prior.json`` (uses
and injections per finding before today, for the hook's v3+use_prior arm) and, once per
ranker experiment, one verdict in ``ab_verdicts.jsonl``. Nothing changes a default.
A breached threshold stores one ``gap`` in investigation ``loci-loop-gaps``, counts only.

``referenced_items`` counts the injected items whose tag the assistant named
(HOOK_BLOCK_TAGS=1). It is never part of ``use_rate``, and is null while no turn in the
window showed a tag.

``use_rate`` is a lower bound: a finding can only be cited from its own investigation, so an
injected item from another investigation can hardly be cited. Read it with its counts.

stdout: ``{"log_path", "rows_read", "state"}``, plus ``ab`` while the log holds experiment
rows. Exit 0 ok; 1 a gap could not be stored or the revocation probe could not search; 2 no
usable injection log (``use_rate`` is then null, never 0) or no usable memory dir.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import tempfile
from collections.abc import Collection
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Optional

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
# Appended, not prepended: mcp/fcntl.py is a Windows shim and must not shadow the real one.
for _entry in (str(_REPO / "mcp"), str(_REPO)):
    if _entry not in sys.path:
        sys.path.append(_entry)

from inv_store import _RESOLUTION_STATES, _read_jsonl, _retraction_events  # noqa: E402
from mlops.artex_distill import loci_write  # noqa: E402
from mlops.artex_distill.errors import ArtexDistillError  # noqa: E402
from revocation_list import MemoryDirUnreadable, text_hash  # noqa: E402

HOOK_LOG_NAME = "memory_use_hook.jsonl"
USE_LOG_NAME = "memory_use.jsonl"
STATE_NAME = "memory_use_state.json"
WEEKLY_NAME = "memory_use_weekly.jsonl"
WOULD_SUPPRESS_NAME = "would_suppress.jsonl"
REFLECTION_LEDGER_NAME = "reflection_signatures.json"
USE_PRIOR_NAME = "use_prior.json"
AB_VERDICTS_NAME = "ab_verdicts.jsonl"

# Ranker A/B: one look, when both arms have this many selected items.
AB_MIN_ITEMS = 1100
AB_SHUFFLES = 10_000
AB_SEED = 20261226
AB_ALPHA = 0.05
AB_TEST = "session-label permutation, one-sided"

GAPS_INVESTIGATION = "loci-loop-gaps"
GAPS_TITLE = "Loci loop gaps"
GAP_SOURCE = "memory_use_fold"

# Citations from these are pipelines talking to themselves, not a use.
AUTOMATED_INVESTIGATIONS = frozenset({
    "artex-results", "copilot-self-reflection-loop", "flybrain-queue-health", "ops-logs-rag",
    GAPS_INVESTIGATION,
})
# Hits from these carry no finding id, so only their text can be matched (as in the hook).
IDLESS_COLLECTIONS = ("mnemosyne", "mnemosyne_sa", "mnemosyne_beam")

DAY_S = 86400.0
WINDOW_S = 7 * DAY_S                # one row covers this long, ending at the run
USE_WITHIN_S = 7 * DAY_S            # a use this long after its injection still counts
NO_END_AFTER_S = 120.0              # a turn_start with no turn_end by then is lost (hook_no_end)
NO_TURN_END_S = 48 * 3600.0         # no turn_end in this long: state no_injection_rows
FOLD_STALE_S = 48 * 3600.0          # no fold row in this long: gap fold-stale
RETAIN_S = 35 * DAY_S               # kept in the state file
SUPPRESS_WINDOW_S = 28 * DAY_S
SUPPRESS_MIN_INJECTIONS = 20
SUPPRESS_EXEMPT_TIER = "human_authored"
SUPPRESS_EXEMPT_TAGS = frozenset({"owner-decision", "approval-ledger"})
NEVER_SUPPRESS_ENV = "HOOK_NEVER_SUPPRESS_INVESTIGATIONS"
NEVER_SUPPRESS_DEFAULT = "bma360-coordination"

# Thresholds. Each opens a gap only when passed, not when met.
MAX_NEW_GAPS = 5
REVOCATION_LIST_BAD_PERCENT = 5     # stale + missing, of turn_end rows
HOOK_LOST_PERCENT = 10              # hook_no_end + hook_unreachable, of turns
USE_RATE_FRACTION = 0.5             # of the median of the previous weeks
USE_RATE_PREVIOUS_WEEKS = 4
USE_RATE_MIN_INJECTED = 300
IDENTIFIED_MIN_PERCENT = 90         # search_probe identified, of rows
DEPLOY_MAX_BEHIND = 20              # commits the server may be behind main
POOL_MIN_OK_RATE = 0.90
POOL_MIN_CALLS = 200

PROBE_PER_KIND = 20
PROBE_TEXT_CHARS = 2000
SEARCH_QUERIES = (
    "revocation of retracted findings in recall",
    "superseded finding resolution",
    "grounding hook injection into the prompt",
    "memory use and citation logging",
    "reflection loop recurring error signature",
    "policy evolution nightly task",
    "model pool ranked role resolution",
    "model lease GPU headroom",
    "teacher month total ledger",
    "coordination queue handoff between sessions",
    "investigation provenance tier",
    "Qdrant payload upsert flags",
    "Mnemosyne recall metadata",
    "offload tool loop command lane",
    "deploy drift between server and main",
    "test honesty rules mutation",
    "callgraph dead code candidates",
    "contradiction judging between findings",
    "docs search and ingest",
    "rate limit and timeout failures in tool calls",
)


class FoldClient(loci_write.McpHttpClient):
    """The ingest writer's client plus the one search the probe needs."""

    def search(self, query: str) -> dict:
        return self._call("investigation_search", {"query": query, "limit": 10})


make_client = FoldClient                # tests swap in a recording fake


# ── reading ───────────────────────────────────────────────────────────────────

def _epoch(value) -> Optional[float]:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _generations(path: Path) -> list[Path]:
    """``path.N`` ... ``path.1``, ``path``: the files that exist, oldest first."""
    rotated = []
    for candidate in path.parent.glob(path.name + ".*"):
        suffix = candidate.name[len(path.name) + 1:]
        if suffix.isdigit():
            rotated.append((int(suffix), candidate))
    files = [p for _, p in sorted(rotated, reverse=True)]
    if path.is_file():
        files.append(path)
    return files


def _rows(files: list[Path]) -> list[dict]:
    rows = []
    for file in files:
        try:
            raw = file.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:       # rotated away while we were reading
            continue
        for line in raw.split("\n"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def instrumentation_dir(memory_dir) -> Path:
    """Where the server and the hook log: ``<memory dir>/../instrumentation``."""
    return Path(os.path.abspath(memory_dir)).parent / "instrumentation"


# ── the canonical revocation logs ─────────────────────────────────────────────

class Canon:
    """What the investigation logs say was retracted or superseded, and since when."""

    def __init__(self, memory_dir):
        root = Path(memory_dir)
        try:
            directories = sorted(p for p in root.iterdir() if p.is_dir())
        except OSError as exc:
            raise MemoryDirUnreadable(f"cannot list memory dir {root}: {exc}") from exc
        self.findings: dict[str, dict] = {}
        self.retractions: dict[str, list] = {}
        self.resolutions: dict[str, list] = {}
        self.skipped = 0
        for directory in directories:
            try:
                findings = _read_jsonl(directory / "findings.jsonl")
                events = _retraction_events(directory / "retractions.jsonl")
                updates = _read_jsonl(directory / "finding_updates.jsonl")
            except Exception:  # noqa: BLE001 — one bad dir must not lose the rest
                self.skipped += 1
                continue
            for finding in findings:
                if isinstance(finding, dict) and finding.get("id"):
                    self._add_finding(finding, directory.name)
            for fid, entries in events.items():
                self.retractions.setdefault(fid, []).extend(
                    (self._since(ts), active) for ts, active in entries)
            for record in updates:
                if not isinstance(record, dict) or record.get("record_type") != "resolution":
                    continue
                fid = str(record.get("finding_id") or "")
                value = str(record.get("resolution") or "").lower()
                if fid and value in _RESOLUTION_STATES:
                    self.resolutions.setdefault(fid, []).append(
                        (self._since(record.get("ts")), value))
        self.ever = set(self.retractions) | set(self.resolutions)
        self.by_text: dict[str, list[str]] = {}
        for fid in self.ever:
            text = self.text(fid)
            if text:
                self.by_text.setdefault(text_hash(text), []).append(fid)

    @staticmethod
    def _since(ts) -> float:
        """A record with no readable time counts as always having been there."""
        parsed = _epoch(ts)
        return float("-inf") if parsed is None else parsed

    def _add_finding(self, finding: dict, investigation: str) -> None:
        fid = str(finding["id"])
        meta = finding.get("metadata") if isinstance(finding.get("metadata"), dict) else {}
        tags = finding.get("tags")
        self.findings[fid] = {
            "text": str(finding.get("text") or ""),
            "tier": str(finding.get("evidence_provenance_tier")
                        or meta.get("evidence_provenance_tier") or ""),
            "tags": [str(t) for t in tags] if isinstance(tags, list) else [],
            "inv": investigation,
        }
        if finding.get("resolution"):
            self.resolutions.setdefault(fid, []).append(
                (self._since(finding.get("ts")), str(finding["resolution"]).lower()))

    def text(self, fid: str) -> str:
        return self.findings.get(fid, {}).get("text", "").strip()

    def state_at(self, fid: str, at: float = float("inf")) -> Optional[str]:
        """``r`` (retracted, which wins), ``s`` (superseded) or None, as of ``at``."""
        active = False
        for since, value in self.retractions.get(fid, ()):
            if since <= at:
                active = value
        if active:
            return "r"
        resolution = None
        for since, value in self.resolutions.get(fid, ()):
            if since <= at:
                resolution = value
        return "s" if resolution == "superseded" else None

    def text_revoked_at(self, hashed: str, at: float = float("inf")) -> bool:
        return any(self.state_at(fid, at) for fid in self.by_text.get(hashed, ()))


# ── state ─────────────────────────────────────────────────────────────────────

def _empty_state() -> dict:
    return {"schema": 1, "turns": {}, "unreachable": {}, "uses": [], "referenced": []}


def load_state(path: Path, now: float) -> dict:
    """The kept rows. A file that is not a state file is moved aside, not overwritten."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _empty_state()
    except ValueError:
        data = None
    if (isinstance(data, dict) and data.get("schema") == 1 and isinstance(data.get("turns"), dict)
            and isinstance(data.get("unreachable"), dict) and isinstance(data.get("uses"), list)):
        data.setdefault("referenced", [])   # a state file from before tags
        return data
    aside = path.with_name(f"{path.name}.corrupt-{int(now)}")
    os.replace(path, aside)
    print(f"memory_use_fold: unreadable state moved to {aside.name}; starting from the logs",
          file=sys.stderr)
    return _empty_state()


def _injected_items(row: dict) -> list[dict]:
    items = []
    seen = set()
    for candidate in row.get("candidates") or []:
        if not isinstance(candidate, dict) or candidate.get("sel") is not True:
            continue
        item = {key: str(candidate.get(key) or "") for key in ("id", "c", "src", "tier", "th", "inv")}
        if item["id"]:
            if (item["c"], item["id"]) in seen:
                continue
            seen.add((item["c"], item["id"]))
        items.append(item)
    return items


def ingest_hook(state: dict, rows: list[dict]) -> None:
    """Merge hook rows into the state. Reading a row twice changes nothing."""
    referenced = {(str(event_id), str(fid)): ts for ts, event_id, fid in state["referenced"]}
    for row in rows:
        ts = _epoch(row.get("ts"))
        event = row.get("event")
        if ts is None:
            continue
        if event == "hook_unreachable":
            key = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            state["unreachable"][key] = ts
            continue
        event_id = str(row.get("event_id") or "")
        if event == "referenced":
            if event_id and row.get("id"):
                referenced.setdefault((event_id, str(row["id"])), ts)
            continue
        if event not in ("turn_start", "turn_end") or not event_id:
            continue
        turn = state["turns"].setdefault(event_id, {})
        turn["host_event"] = str(row.get("host_event") or turn.get("host_event") or "")
        if event == "turn_start":
            turn["start"] = ts
            continue
        revocation = row.get("revocation") if isinstance(row.get("revocation"), dict) else {}
        observer = row.get("observer", turn["host_event"] != "SubagentStart")
        turn.update(end=ts, observer=observer is True, outcome=str(row.get("outcome") or ""),
                    list=str(revocation.get("list") or ""),
                    dropped=revocation.get("dropped") or {}, items=_injected_items(row))
        if row.get("variant"):
            turn.update(variant=str(row["variant"]), arm=str(row.get("arm") or ""),
                        session=str(row.get("session") or ""), prior=str(row.get("prior") or ""))
        if row.get("block_format") == 2:
            turn["tagged"] = True
    state["referenced"] = sorted([ts, event_id, fid] for (event_id, fid), ts in referenced.items())


def ingest_uses(state: dict, rows: list[dict]) -> None:
    uses = {tuple(use) for use in state["uses"]}
    for row in rows:
        ts = _epoch(row.get("ts"))
        if ts is None:
            continue
        investigation = str(row.get("investigation_id") or "")
        if row.get("event") == "cited":
            for fid in row.get("cited_ids") or []:
                uses.add((ts, "use", str(fid), investigation))
        elif row.get("event") == "answer_check":
            for claim in row.get("claims") or []:
                for kind, key in (("use", "support"), ("contradiction", "contradiction")):
                    for ref in claim.get(key) or []:
                        if ref.get("id"):
                            uses.add((ts, kind, str(ref["id"]), investigation))
    state["uses"] = sorted(list(use) for use in uses)


def prune(state: dict, now: float, judged: Collection[str] = ()) -> None:
    """Drop rows older than ``RETAIN_S``. An experiment still being collected (seen within
    that time, not in ``judged``) keeps all its turns and the uses after them."""
    cutoff = now - RETAIN_S
    collecting = {t["variant"] for t in state["turns"].values()
                  if t.get("variant") and t.get("end", 0.0) > cutoff} - set(judged)
    state["turns"] = {k: t for k, t in state["turns"].items()
                      if max(t.get("start", 0.0), t.get("end", 0.0)) > cutoff
                      or t.get("variant") in collecting}
    state["unreachable"] = {k: ts for k, ts in state["unreachable"].items() if ts > cutoff}
    oldest = min([cutoff] + [t["end"] for t in state["turns"].values()
                             if t.get("variant") in collecting])
    state["uses"] = [use for use in state["uses"] if use[0] > oldest]
    state["referenced"] = [row for row in state["referenced"] if row[0] > cutoff]


# ── metrics ───────────────────────────────────────────────────────────────────

def credit(turns: dict, uses: list, canon: Canon) -> tuple[set, set]:
    """``(used, contradicted)`` sets of ``(event_id, finding id)``.

    A use credits the latest injection of that id strictly before it, if that is at most
    ``USE_WITHIN_S`` earlier. Injections nobody observes (subagents), citations from
    automated investigations and revoked ids count for nothing.
    """
    injections: dict[str, list[tuple[float, str]]] = {}
    for event_id, turn in turns.items():
        if turn.get("observer") and "end" in turn:
            for item in turn["items"]:
                if item["id"]:
                    injections.setdefault(item["id"], []).append((turn["end"], event_id))
    used: set = set()
    contradicted: set = set()
    for ts, kind, fid, investigation in uses:
        if investigation in AUTOMATED_INVESTIGATIONS or canon.state_at(fid):
            continue
        earlier = [entry for entry in injections.get(fid, ()) if entry[0] < ts]
        if not earlier:
            continue
        injected_at, event_id = max(earlier)
        if ts - injected_at > USE_WITHIN_S:
            continue
        (used if kind == "use" else contradicted).add((event_id, fid))
    return used, contradicted


def leak_kind(item: dict, canon: Canon, at: float) -> Optional[str]:
    """Which leak an item injected at ``at`` was, judged by the logs as of then."""
    if item["id"]:
        state = canon.state_at(item["id"], at)
        if state:
            return "injected_retracted" if state == "r" else "injected_superseded"
    by_text = not item["id"] or (item["c"] in IDLESS_COLLECTIONS and item["id"] not in canon.findings)
    if by_text and canon.text_revoked_at(item["th"], at):
        return "text_match"
    return None


def _bump(table: dict, key: str, by: int = 1) -> None:
    table[key] = table.get(key, 0) + by


def metrics(state: dict, canon: Canon, now: float) -> dict:
    """The counts of the 7 days up to ``now``."""
    since = now - WINDOW_S
    turns = state["turns"]
    window = [(k, t) for k, t in turns.items() if since < t.get("end", t.get("start", 0.0)) <= now]
    used, contradicted = credit(turns, state["uses"], canon)

    out = {
        "turns": 0, "turn_end_rows": 0, "hook_no_end": 0, "hook_unavailable": 0,
        "hook_unreachable": sum(1 for ts in state["unreachable"].values() if since < ts <= now),
        "subagent_starts": 0, "subagent_injected": 0, "injected_events": 0, "injected_items": 0,
        "distinct_items": 0, "injected_by_collection": {}, "injected_by_source": {},
        "injected_no_finding_id": 0, "use_eligible_items": 0, "used_items": 0, "use_rate": None,
        "use_rate_by_tier": {}, "contradicted_items": 0, "referenced_items": None,
        "leaks": {"injected_retracted": 0, "injected_superseded": 0, "text_match": 0},
        "revocation_list": {"ok": 0, "stale": 0, "missing": 0},
        "dropped": {"retracted": 0, "superseded": 0, "text_match": 0, "source": {}},
    }
    distinct = set()
    referenced = {(event_id, fid) for _, event_id, fid in state["referenced"]}
    pending = 0
    for event_id, turn in window:
        lost_after = turn.get("end", now) - turn.get("start", now)
        if "start" in turn and lost_after > NO_END_AFTER_S:
            out["hook_no_end"] += 1
        subagent = turn.get("host_event") == "SubagentStart"
        out["subagent_starts"] += subagent
        if "end" not in turn:
            pending += lost_after <= NO_END_AFTER_S
            continue
        out["turn_end_rows"] += 1
        out["hook_unavailable"] += turn["outcome"] == "unavailable"
        if turn["list"] in out["revocation_list"]:
            out["revocation_list"][turn["list"]] += 1
        for key in ("retracted", "superseded", "text_match"):
            out["dropped"][key] += int(turn["dropped"].get(key) or 0)
        for source, count in (turn["dropped"].get("source") or {}).items():
            _bump(out["dropped"]["source"], source, int(count))
        items = turn["items"]
        out["subagent_injected"] += bool(subagent and items)
        for item in items:
            kind = leak_kind(item, canon, turn["end"])
            if kind:
                out["leaks"][kind] += 1
        if not turn["observer"] or not items:
            continue
        out["injected_events"] += 1
        if turn.get("tagged") and out["referenced_items"] is None:
            out["referenced_items"] = 0
        for item in items:
            fid = item["id"]
            out["injected_items"] += 1
            distinct.add(fid or (item["c"], item["th"]))
            _bump(out["injected_by_collection"], item["c"] or "unknown")
            _bump(out["injected_by_source"], item["src"] or "unknown")
            out["injected_no_finding_id"] += fid not in canon.findings
            if fid and canon.state_at(fid):
                continue                    # revoked: neither a use nor a chance of one
            tier = out["use_rate_by_tier"].setdefault(
                item["tier"] or "untagged", {"eligible": 0, "used": 0, "use_rate": None})
            if turn.get("tagged"):
                out["referenced_items"] += (event_id, fid) in referenced
            was_used = (event_id, fid) in used
            out["use_eligible_items"] += 1
            tier["eligible"] += 1
            out["used_items"] += was_used
            tier["used"] += was_used
            out["contradicted_items"] += (event_id, fid) in contradicted
    out["turns"] = len(window) - pending + out["hook_unreachable"]
    out["distinct_items"] = len(distinct)
    for tier in out["use_rate_by_tier"].values():
        tier["use_rate"] = round(tier["used"] / tier["eligible"], 6)
    if out["use_eligible_items"]:
        out["use_rate"] = round(out["used_items"] / out["use_eligible_items"], 6)
    return out


def would_suppress(state: dict, canon: Canon, now: float) -> list[dict]:
    """Ids injected often and never used. Listed for a person; nothing acts on the list."""
    turns = state["turns"]
    used, _ = credit(turns, state["uses"], canon)
    since = now - SUPPRESS_WINDOW_S
    never = {s.strip() for s in os.environ.get(NEVER_SUPPRESS_ENV, NEVER_SUPPRESS_DEFAULT).split(",")
             if s.strip()}
    injections: dict[str, list[dict]] = {}
    for turn in turns.values():
        if turn.get("observer") and since < turn.get("end", 0.0) <= now:
            for item in turn["items"]:
                if item["id"]:
                    injections.setdefault(item["id"], []).append(item)
    used_ids = {fid for event_id, fid in used if turns[event_id]["end"] > since}
    out = []
    for fid, items in sorted(injections.items()):
        if len(items) < SUPPRESS_MIN_INJECTIONS or fid in used_ids or canon.state_at(fid):
            continue
        finding = canon.findings.get(fid, {})
        investigation = finding.get("inv") or items[-1]["inv"]
        if (SUPPRESS_EXEMPT_TIER in (finding.get("tier"), items[-1]["tier"])
                or SUPPRESS_EXEMPT_TAGS & set(finding.get("tags", ()))
                or investigation in never):
            continue
        out.append({"id": fid, "inv": investigation, "injections": len(items)})
    return out


# ── use prior and ranker A/B ──────────────────────────────────────────────────

def fit_use_prior(state: dict, canon: Canon, now: datetime) -> dict:
    """Uses and injections per finding, from the events before the current UTC day."""
    today = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    before = today.timestamp()
    since = now.timestamp() - RETAIN_S
    turns = {k: t for k, t in state["turns"].items() if since < t.get("end", 0.0) < before}
    used, _ = credit(turns, [use for use in state["uses"] if use[0] < before], canon)
    ids: dict[str, dict] = {}
    for event_id, turn in turns.items():
        if not turn.get("observer"):
            continue
        for item in turn["items"]:
            fid = item["id"]
            if fid and not canon.state_at(fid):
                entry = ids.setdefault(fid, {"uses": 0, "injections": 0})
                entry["injections"] += 1
                entry["uses"] += (event_id, fid) in used
    return {"schema": 1, "fitted_ts": now.isoformat(), "cutoff_ts": today.isoformat(), "ids": ids}


def ab_sessions(state: dict, canon: Canon, variant: str) -> tuple[dict, int]:
    """``({session: {arm, items, used, contradicted}}, leaks)`` over the experiment's
    observed turns. A turn whose use prior was stale or missing is left out in both arms:
    arm B ran as arm A there."""
    used, contradicted = credit(state["turns"], state["uses"], canon)
    sessions: dict[str, dict] = {}
    leaks = 0
    for event_id, turn in state["turns"].items():
        if not (turn.get("variant") == variant and turn.get("observer") and turn.get("session")
                and turn.get("arm") in ("A", "B") and turn.get("prior", "") in ("", "ok")):
            continue
        for item in turn["items"]:
            fid = item["id"]
            leaks += leak_kind(item, canon, turn["end"]) is not None
            if fid and canon.state_at(fid):
                continue                    # as in use_rate: neither a use nor a chance of one
            counts = sessions.setdefault(turn["session"], {
                "arm": turn["arm"], "items": 0, "used": 0, "contradicted": 0})
            counts["items"] += 1
            counts["used"] += (event_id, fid) in used
            counts["contradicted"] += (event_id, fid) in contradicted
    return sessions, leaks


def permutation_p(sessions: dict) -> tuple[float, float]:
    """``(use_rate_B - use_rate_A, one-sided p)`` in the direction of the difference.
    The arm labels are shuffled over sessions, not items: a session's items are not
    independent. Both arms need a session with an item."""
    counts = [(sessions[k]["used"], sessions[k]["items"]) for k in sorted(sessions)]
    in_b = [i for i, k in enumerate(sorted(sessions)) if sessions[k]["arm"] == "B"]
    used = sum(u for u, _ in counts)
    items = sum(n for _, n in counts)

    def difference(chosen) -> float:
        used_b = sum(counts[i][0] for i in chosen)
        items_b = sum(counts[i][1] for i in chosen)
        return used_b / items_b - (used - used_b) / (items - items_b)

    observed = difference(in_b)
    sign = 1 if observed >= 0 else -1
    rng = random.Random(AB_SEED)
    order = list(range(len(counts)))
    extreme = 0
    for _ in range(AB_SHUFFLES):
        rng.shuffle(order)
        extreme += sign * difference(order[:len(in_b)]) >= sign * observed - 1e-12
    return observed, (extreme + 1) / (AB_SHUFFLES + 1)


def ab_result(variant: str, sessions: dict, leaks: int, now: datetime) -> dict:
    """The counts so far; once both arms reach ``AB_MIN_ITEMS``, the verdict too."""
    out = {"variant": variant, "state": "collecting", "test": AB_TEST}
    for arm in ("A", "B"):
        mine = [s for s in sessions.values() if s["arm"] == arm]
        for key in ("used", "items", "contradicted"):
            out[f"{key}_{arm.lower()}"] = sum(s[key] for s in mine)
        out[f"sessions_{arm.lower()}"] = len(mine)
    out["leaks"] = leaks
    if min(out["items_a"], out["items_b"]) < AB_MIN_ITEMS:
        return out
    difference, p = permutation_p(sessions)
    no_more_contradicted = (out["contradicted_b"] / out["items_b"]
                            <= out["contradicted_a"] / out["items_a"])
    if difference > 0 and p < AB_ALPHA and no_more_contradicted and not leaks:
        verdict = "pass"
    elif difference < 0 and p < AB_ALPHA:
        verdict = "fail"
    else:
        verdict = "no_difference"
    out.update(state=verdict, diff=round(difference, 6), p=p, shuffles=AB_SHUFFLES, seed=AB_SEED,
               judged_ts=now.isoformat())
    return out


def stored_verdicts(instrumentation: Path) -> dict:
    return {str(row.get("variant")): row
            for row in _rows(_generations(instrumentation / AB_VERDICTS_NAME))}


def ab_section(state: dict, canon: Canon, instrumentation: Path, now: datetime) -> dict:
    """Take any verdict that is due, once per variant; report the latest experiment.
    A variant with a stored verdict is never judged again: move the file aside to rerun it."""
    seen = [t for t in state["turns"].values() if t.get("variant")]
    if not seen:
        return {"variant": "", "state": "none"}
    verdicts = stored_verdicts(instrumentation)
    results = {}
    for variant in sorted({t["variant"] for t in seen}):
        if variant in verdicts:
            results[variant] = verdicts[variant]
            continue
        results[variant] = ab_result(variant, *ab_sessions(state, canon, variant), now)
        if results[variant]["state"] != "collecting":
            with open(instrumentation / AB_VERDICTS_NAME, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(results[variant]) + "\n")
    return results[max(seen, key=lambda t: t["end"])["variant"]]


# ── the other loops' numbers ──────────────────────────────────────────────────

def _load_module(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"not a Python file: {Path(path).name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def installed_hook(hook_path, memory_dir):
    """The installed hook module, under the environment its Windows wrapper gives it.

    Nothing is left behind: not the environment, ``sys.path``, the sibling modules the hook
    imports, or bytecode in the hooks dir.
    """
    saved_env, saved_path = dict(os.environ), list(sys.path)
    saved_modules, saved_bytecode = set(sys.modules), sys.dont_write_bytecode
    hooks_dir = os.path.dirname(os.path.abspath(hook_path))
    try:
        sys.dont_write_bytecode = True
        os.environ["LOCI_MEMORY_DIR"] = os.path.abspath(memory_dir)
        wrapper = _load_module("_fold_run_hook", _SCRIPTS / "hooks" / "run_hook_windows.py")
        config = wrapper.load_config()
        hooks = config.get("hooks") if isinstance(config.get("hooks"), dict) else {}
        wsl_home = os.environ.get("LOCI_HOOK_WSL_HOME") or hooks.get("wsl_home")
        if isinstance(wsl_home, str) and wsl_home:
            for name, value in wrapper.hook_env(config, wsl_home).items():
                if name != "USERPROFILE" and not os.environ.get(name):
                    os.environ[name] = value
        yield _load_module("_fold_installed_hook", hook_path)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_bytecode
        for name in set(sys.modules) - saved_modules:
            origin = getattr(sys.modules[name], "__file__", None)
            if origin and os.path.dirname(os.path.abspath(origin)) == hooks_dir:
                del sys.modules[name]


def revocation_probe(hook, canon: Canon, week: str) -> dict:
    """Ask the installed hook for revoked findings by their own text; none may come back.

    Judged by what its search and drop functions return, not by what it logs. ``probed``
    counts the searches in which every collection answered.
    """
    revoked = {fid: canon.state_at(fid) for fid in canon.ever}
    rng = random.Random(week)
    sample = []
    for kind in ("r", "s"):
        pool = sorted(fid for fid, state in revoked.items() if state == kind and canon.text(fid))
        sample += rng.sample(pool, min(PROBE_PER_KIND, len(pool)))
    probed = 0
    leaked: set[str] = set()
    for fid in sample:
        vector = hook._embed(canon.text(fid)[:PROBE_TEXT_CHARS])
        if vector is None:
            continue
        hits, failed = hook.search_filtered(vector)
        kept, _status = hook.drop_revoked(hits)
        probed += not failed
        for hit in kept:
            payload = hit.get("payload") or {}
            named = [str(v) for v in (payload.get("id"), payload.get("finding_id")) if v]
            point = str(hit.get("point_id") or "")
            found = [i for i in named + [point] if revoked.get(i)]
            if found:
                leaked.add(found[0])
            elif not named and (hit.get("collection") in IDLESS_COLLECTIONS or not point):
                hashed = text_hash(str(hit.get("content") or "").strip())
                if canon.text_revoked_at(hashed):
                    leaked.add("text:" + hashed)
    # Nothing searched and nothing seen is unmeasured, not zero.
    count = len(leaked) if probed or leaked or not sample else None
    return {"sampled": len(sample), "probed": probed, "leaked": count}


def search_probe(client) -> Optional[dict]:
    """How many search rows carry their ids; None while the server does not say."""
    totals = {"rows": 0, "identified": 0, "defaulted": 0}
    for query in SEARCH_QUERIES:
        summary = client.search(query).get("provenance_summary")
        if not isinstance(summary, dict):
            return None
        for key in totals:
            totals[key] += int(summary.get(key) or 0)
    return totals


def pool_section(instrumentation: Path) -> dict:
    import model_pool

    report = model_pool.pool_report(
        decisions_path=instrumentation / model_pool.SHADOW_LOG_NAME,
        outcomes_path=instrumentation / model_pool.OUTCOMES_LOG_NAME,
        grades_path=instrumentation / model_pool.GRADES_LOG_NAME)
    arms = {f"{role}/{model}": {"calls": arm["outcomes"], "ok_rate": arm["ok_rate"]}
            for role, info in report["roles"].items() for model, arm in info["arms"].items()}
    return {"decisions": report["decisions"], "outcomes": report["outcomes"], "arms": arms}


def deploy_rows(namespace) -> list[dict]:
    return _load_module("_fold_deploy_manifest", _SCRIPTS / "deploy_manifest.py").rows(namespace)


_DEPLOY_ARGS = ("repo", "server", "settings", "hooks_dir", "wrapper", "ingest", "cli_bridge")


def deploy_section(args) -> Optional[dict]:
    """None unless every ``--deploy-*`` path was given."""
    given = {name: getattr(args, "deploy_" + name) for name in _DEPLOY_ARGS}
    if not all(given.values()):
        return None
    rows = deploy_rows(argparse.Namespace(ref=args.deploy_ref, **given))
    server = next(row for row in rows if row["component"] == "server")
    hooks = [row for row in rows
             if row["component"] == "wrapper" or row["component"].startswith("hook:")]
    return {"behind_main": server["behind_main"],
            "hooks_matching": sum(1 for row in hooks if row["matches_main"]),
            "hooks_total": len(hooks)}


def neuromod_section(memory_dir) -> Optional[dict]:
    import slow_neuromod

    path = slow_neuromod._state_path(Path(memory_dir))
    if not isinstance(_read_json(path), dict):
        return None
    state = slow_neuromod.load_state(Path(memory_dir))
    return {"routing_tone": state["routing_tone"], "events_seen": state["events_seen"]}


def reflection_section(instrumentation: Path) -> Optional[dict]:
    ledger = _read_json(instrumentation / REFLECTION_LEDGER_NAME)
    counts = ledger.get("counts") if isinstance(ledger, dict) else None
    return counts if isinstance(counts, dict) else None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ── thresholds and gaps ───────────────────────────────────────────────────────

def breaches(row: dict, previous_use_rates: list[float]) -> list[tuple[str, dict]]:
    """``(metric, counts)`` for every threshold the row passes, most serious first."""
    out: list[tuple[str, dict]] = []
    if any(row["leaks"].values()):
        out.append(("leaks", dict(row["leaks"])))
    probe = row["revocation_probe"]
    if probe and probe["leaked"]:
        out.append(("revocation_probe", dict(probe)))
    if row["state"] != "ok":
        out.append(("state", {"state": row["state"]}))
    lists, ends = row["revocation_list"], row["turn_end_rows"]
    if (lists["stale"] + lists["missing"]) * 100 > ends * REVOCATION_LIST_BAD_PERCENT:
        out.append(("revocation_list", {**lists, "turn_end_rows": ends}))
    lost = row["hook_no_end"] + row["hook_unreachable"]
    if lost * 100 > row["turns"] * HOOK_LOST_PERCENT:
        out.append(("hook_no_end", {"hook_no_end": row["hook_no_end"],
                                    "hook_unreachable": row["hook_unreachable"],
                                    "turns": row["turns"]}))
    if (row["use_rate"] is not None and row["injected_items"] >= USE_RATE_MIN_INJECTED
            and len(previous_use_rates) == USE_RATE_PREVIOUS_WEEKS
            and row["use_rate"] < USE_RATE_FRACTION * median(previous_use_rates)):
        out.append(("use_rate", {"use_rate": row["use_rate"], "used_items": row["used_items"],
                                 "use_eligible_items": row["use_eligible_items"],
                                 "previous_median": median(previous_use_rates)}))
    search = row["search_probe"]
    if search and search["identified"] * 100 < search["rows"] * IDENTIFIED_MIN_PERCENT:
        out.append(("search_probe", dict(search)))
    deploy = row["deploy"]
    if deploy and ((deploy["behind_main"] or 0) > DEPLOY_MAX_BEHIND
                   or deploy["hooks_matching"] < deploy["hooks_total"]):
        out.append(("deploy", dict(deploy)))
    failing = {name: f"{arm['ok_rate']} of {arm['calls']}"
               for name, arm in ((row["pool"] or {}).get("arms") or {}).items()
               if arm["calls"] >= POOL_MIN_CALLS and arm["ok_rate"] < POOL_MIN_OK_RATE}
    if failing:
        out.append(("pool", failing))
    return out


def open_gaps(client, wanted: list[tuple[str, dict]], opened: list[str], week: str) -> None:
    """Store a gap for each metric that has none open, at most ``MAX_NEW_GAPS`` a run.

    ``opened`` collects the names as they are written, so a failure part way is still told.
    """
    if not wanted:
        return
    client.start(GAPS_INVESTIGATION, GAPS_TITLE)    # idempotent: a store needs the investigation
    folded = loci_write.fold(client.export(GAPS_INVESTIGATION))
    held = {str(tag) for finding in folded.live() for tag in (finding.get("tags") or [])}
    for name, counts in wanted:
        tag = f"metric-{name}"
        if tag in held or len(opened) >= MAX_NEW_GAPS:
            continue
        summary = ", ".join(f"{key} {value}" for key, value in counts.items())
        client.store(
            investigation_id=GAPS_INVESTIGATION, finding_type="gap",
            text=f"[loop metric {name}, {week}] {summary}. Resolve with finding_resolve once the "
                 "cause is fixed.",
            source=GAP_SOURCE, confidence="high", tags=tag, code_refs=[],
            # A count taken from logs has no parent findings to be derived from.
            evidence_provenance_tier="model_asserted",
            metadata={"kind": "loop_metric", "metric": name, "week": week, "counts": counts})
        opened.append(name)


def week_of(when: datetime) -> str:
    iso = when.astimezone(timezone.utc).isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def previous_use_rates(weekly: list[dict], week: str) -> list[float]:
    """The use_rate of the last row of each of the latest earlier weeks that has one."""
    last: dict[str, dict] = {}
    for row in weekly:
        if str(row.get("week") or "") < week:
            last[str(row.get("week") or "")] = row
    rates = [last[w].get("use_rate") for w in sorted(last, reverse=True)]
    return [r for r in rates if r is not None][:USE_RATE_PREVIOUS_WEEKS]


def check_fold(memory_dir, client=None, now: Optional[datetime] = None) -> dict:
    """For a second process: a gap when the newest fold row is older than 48 h or absent."""
    now = now or datetime.now(timezone.utc)
    weekly = _rows(_generations(instrumentation_dir(memory_dir) / WEEKLY_NAME))
    stamps = [ts for ts in (_epoch(row.get("fold_ts")) for row in weekly) if ts is not None]
    age = now.timestamp() - max(stamps) if stamps else None
    if age is not None and age <= FOLD_STALE_S:
        return {"fold_stale": False, "gap_opened": False}
    counts = {"fold_age_hours": "no fold row" if age is None else int(age // 3600)}
    opened: list[str] = []
    open_gaps(client or make_client(), [("fold-stale", counts)], opened, week_of(now))
    return {"fold_stale": True, "gap_opened": bool(opened)}


# ── run ───────────────────────────────────────────────────────────────────────

def _section(errors: dict, name: str, build, *args):
    try:
        return build(*args)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 — one loop's numbers must not lose the rest
        errors[name] = type(exc).__name__   # a class name only: a message can quote a URL
        print(f"memory_use_fold: {name} unmeasured ({type(exc).__name__})", file=sys.stderr)
        return None


def _probe_hook(hook_path, memory_dir, canon: Canon, week: str) -> dict:
    with installed_hook(hook_path, memory_dir) as hook:
        return revocation_probe(hook, canon, week)


def fold(args, client, now: datetime) -> tuple[int, dict]:
    """One run. Returns ``(exit code, the weekly row appended)``."""
    memory_dir = args.memory_dir
    instrumentation = instrumentation_dir(memory_dir)
    canon = Canon(memory_dir)
    now_ts = now.timestamp()
    week = week_of(now)

    log = instrumentation / HOOK_LOG_NAME
    files = _generations(log)
    hook_rows = _rows(files)
    instrumentation.mkdir(parents=True, exist_ok=True)
    state = load_state(instrumentation / STATE_NAME, now_ts)
    ingest_hook(state, hook_rows)
    ingest_uses(state, _rows(_generations(instrumentation / USE_LOG_NAME)))
    prune(state, now_ts, stored_verdicts(instrumentation))
    _write_atomic(instrumentation / STATE_NAME, json.dumps(state))

    if not files:
        status = "log_missing"
    elif not any(t.get("end", 0.0) >= now_ts - NO_TURN_END_S for t in state["turns"].values()):
        status = "no_injection_rows"
    else:
        status = "ok"

    errors: dict = {}
    counts = metrics(state, canon, now_ts)
    if status != "ok":
        counts["use_rate"] = None
    suppress = would_suppress(state, canon, now_ts)
    _write_atomic(instrumentation / WOULD_SUPPRESS_NAME,
                  "".join(json.dumps(row) + "\n" for row in suppress))

    if status == "ok":          # otherwise the last fit stays and ages out
        _write_atomic(instrumentation / USE_PRIOR_NAME,
                      json.dumps(fit_use_prior(state, canon, now)))
    ab = _section(errors, "ab", ab_section, state, canon, instrumentation, now)

    probe = None
    if args.hook_path:
        probe = _section(errors, "revocation_probe", _probe_hook,
                         args.hook_path, memory_dir, canon, week)
    else:
        print("memory_use_fold: no --hook-path, revocation probe not run", file=sys.stderr)

    row = {
        "schema": 2, "week": week, "fold_ts": now.isoformat(), "log_path": str(log), "state": status,
        "rows_read": len(hook_rows),
        **counts,
        "revocation_probe": probe, "would_suppress": len(suppress),
        "ab": ab or {"variant": "", "state": "none"},
        "reflection": _section(errors, "reflection", reflection_section, instrumentation),
        "search_probe": _section(errors, "search_probe", search_probe, client),
        "pool": _section(errors, "pool", pool_section, instrumentation),
        "deploy": _section(errors, "deploy", deploy_section, args),
        "slow_neuromod": _section(errors, "slow_neuromod", neuromod_section, memory_dir),
        "policy_evolve": "disabled",
        "skipped_investigations": canon.skipped,
        "gaps_opened": [], "errors": errors,
    }

    weekly_path = instrumentation / WEEKLY_NAME
    wanted = breaches(row, previous_use_rates(_rows(_generations(weekly_path)), week))
    try:
        open_gaps(client, wanted, row["gaps_opened"], week)
    except ArtexDistillError as exc:        # LociError names the tool and a class only
        errors["gaps"] = str(exc)
        print(f"memory_use_fold: gaps not stored: {exc}", file=sys.stderr)
    with open(weekly_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")

    unsearched = probe is not None and probe["sampled"] and not probe["probed"]
    if status != "ok":
        code = 2
    elif "gaps" in errors or "revocation_probe" in errors or unsearched:
        code = 1
    else:
        code = 0
    return code, row


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--memory-dir", default=os.environ.get("LOCI_MEMORY_DIR"),
                        help="the server's investigation store (default: LOCI_MEMORY_DIR)")
    parser.add_argument("--hook-path", help="the installed pre_llm_grounding.py, for the revocation probe")
    parser.add_argument("--claude-config", help="file holding mcpServers.loci (default: ~/.claude.json)")
    parser.add_argument("--deploy-ref", default="origin/main")
    for name in _DEPLOY_ARGS:
        parser.add_argument("--deploy-" + name.replace("_", "-"),
                            help=f"deploy_manifest.py --{name.replace('_', '-')}")
    return parser


def main(argv: Optional[list[str]] = None, client=None, now: Optional[datetime] = None) -> int:
    args = _parser().parse_args(argv)
    if not args.memory_dir:
        print("memory_use_fold: give --memory-dir or set LOCI_MEMORY_DIR", file=sys.stderr)
        return 2
    client = client or make_client(args.claude_config)
    try:
        code, row = fold(args, client, now or datetime.now(timezone.utc))
    except MemoryDirUnreadable as exc:
        print(f"memory_use_fold: {exc}; nothing was written", file=sys.stderr)
        return 2
    shown = {key: row[key] for key in ("log_path", "rows_read", "state")}
    if row["ab"]["variant"]:
        shown["ab"] = row["ab"]         # the four counts and the test name, every run
    print(json.dumps(shown))
    return code


if __name__ == "__main__":
    sys.exit(main())
