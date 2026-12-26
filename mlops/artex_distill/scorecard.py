"""Scorecard: did a change to ARTEX help or hurt? Counts from the ARTEX database, zero LLM.

Every measure is a ratio where lower is better, kept per finished task as (bad, of). A group of tasks is
always pooled (sum of bad / sum of of), never averaged.

  tasks_dead               finished tasks that failed or have no goal at all / finished tasks
  goals_not_met            goals not met / goals
  goals_weak_proof         met goals with no proving fact of outcome verified or negative / met goals
  facts_unrecorded         confirmed facts not tied to a recorded tool output / confirmed facts
  intents_repeat           intents that repeat work / intents (rule below)
  tool_errors              tool results that are errors / tool results, also per tool
  prove_goal_refused       refused prove_goal calls / prove_goal calls, refusals also by reason class
  planning_wait_refused    the same for report_planning_wait
  llm_failed               failed LLM calls / LLM calls
  tokens_per_proven_goal   input + output tokens from llm_usage / goals met with a strong proof
  guard_denied             tool calls the guard denied / tool results

A goal that ended ``inconclusive`` is neither met nor not met: it is in no ratio above and has its own count,
``goals_inconclusive`` (a row carries it only when it is not 0, so the rows of older tasks are unchanged). Its tokens
still count in tokens_per_proven_goal: they were spent and proved nothing.
``rewrites``: what became of the narrow goals written for a goal that was not ready (rewrites.py). Counts only.

A task counts for a measure unless both numbers are 0: tokens spent with no goal proven are the worst case,
not a missing one.

Repeat work. An intent repeats an earlier one when, in the same task, that earlier intent serves a goal in
common, had finished before this one was created, produced a confirmed fact, and either
  (a) every source file this intent names was named by that earlier intent, or
  (b) this intent says so (re-read, re-verify, re-run ...).
(a) does not depend on wording: a planner told to stop writing "re-verify" would beat a word match without
doing less work, and many repeats never use such a word. (b) covers intents that name no source file, such
as work on one binary image. A retry of an intent that produced nothing is not a repeat.

Finished task: a finished status and no activity for ``settle_seconds``. One that failed before any activity
or LLM call counts too, at the time it was closed; it has no build when that time is missing. A panel that marks
old, never-started tasks as failed after its start would therefore credit them to the new build.
ARTEX can delete a task, so each finished one is kept in ``<data-dir>/scorecard/history.jsonl`` (counts only; the last line of a task counts,
and a line is added only when its counts changed) and is read from there once the database no longer has it.

Outage: a task with more than ``outage_llm_failed`` of its LLM calls failed. It is listed, and it counts only
for tasks_dead and llm_failed.

Build: the panel image running while the task ran. server_logs gives every panel start; the image of a start
comes from ``docker inspect`` of the running panel, remembered in ``build_starts.jsonl``, or from
``scorecard_builds.toml``. Two known images in one run is ``mixed``; a start of unknown image makes the task
``unattributed``. Neither is credited to a build.

Comparison: a build against the latest earlier build that has ``tasks_per_build`` tasks of the kind. A build
judged worse for a kind is no such baseline for that kind until every worse measure of it has a ``[[response]]``
with action ``accepted`` in ``scorecard_builds.toml``; with no earlier build left the look waits
(``no_eligible_baseline``). LOCI_SCORECARD_SKIP_WORSE_BASELINE=0 turns that skip off. The kind
comes from the task text the operator wrote, never from the goals, which the build under test writes. There
is one look per build and kind: when both sides have ``tasks_per_build`` attributed tasks, the first that
many of each are tested once and the result is kept in ``verdicts.jsonl``; later tasks never change it. A
measure with under ``min_samples`` in those tasks, or samples from only one task of a side, stays
``not_enough_data`` for that build and kind for good: waiting for more would be a second look.
tasks_dead and llm_failed are tested in a look of their own across all kinds. Each look may use ``alpha`` /
``looks``, Holm-corrected across its measures, and a build gets no more than ``looks`` of them, so ``alpha``
bounds the chance of any false verdict per new build. The test is a permutation over whole tasks. In a
simulation of equal builds with tasks of very unequal size it gave a false verdict for 3 to 4% of new builds.

A verdict is an association, not a cause: it covers everything that differed between the two groups of tasks:
the panel image, the worker image, the prompts and models in the ARTEX database, and the work itself.

Loop (JSON ``loop``): per build, the measures its ``[[change]]`` entries in ``scorecard_builds.toml`` expect
to move, what the looks showed, and what is still over its threshold. An expectation alone proves nothing: with
no look the answer is ``not_enough_data``, and one registered after the look was filled is not credited.

Loci (``--write``): at most one open finding per measure. The value is pooled over the last ``window_tasks``
finished tasks that hold a sample of the measure. It opens above the threshold, is superseded only when the
window holds different tasks and the value moved by ``material_change``, and is resolved ``fixed`` once the last ``resolve_after`` windows are
each at or under the threshold. A measure without samples stays open, with one exception: the finding of a
single tool is closed when nobody calls that tool any more, judged only on tasks that did work (not dead, at
least one tool result). tokens_per_proven_goal closes only when each window also holds ``window_min_tasks`` tasks
that are not dead: a run that dies early costs little and proves nothing. A measure a person closed
(wontfix, intentional, or superseded by something that is not this command's own replacement) or retracted is
never stored again. A dry run, the default, writes nothing: no history, no start, no verdict, no Loci.

A worse verdict that no ``[[response]]`` (any action) answers is listed in ``unanswered_worse`` and, with
``--write``, holds one open gap in investigation ``loci-loop-gaps``, tag ``metric-artex-unanswered-worse``; the
response resolves it. A gap a person closed as wontfix, intentional or superseded, or retracted, is not stored
again. The scheduled pass alerts on a verdict unanswered for over 48 h.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .config import CONFIG_DIR, _load
from .errors import ArtexDistillError
from .extract_artex import fetch, psql_argv
from .ingest import INCONCLUSIVE, _int
from .loci_write import LociClient, LociError, _meta, fold
from .rewrites import Links, Rewrite, load as load_rewrites

INVESTIGATION = "artex-purple-team-2026-12"
SOURCE = "artex-scorecard-v1"
TAG = "scorecard-v1"
SCHEMA = "artex-scorecard/v2"          # bump when a measure changes meaning: old history rows are then ignored
TABLES = ("scorecard_tasks", "scorecard_nodes", "exploration_edges", "scorecard_tools", "scorecard_starts")
MEASURES = ("tasks_dead", "goals_not_met", "goals_weak_proof", "facts_unrecorded", "intents_repeat",
            "tool_errors", "prove_goal_refused", "planning_wait_refused", "llm_failed", "tokens_per_proven_goal",
            "guard_denied")
ACROSS = ("tasks_dead", "llm_failed")           # tested over all kinds together, outage tasks included
COST = "tokens_per_proven_goal"                 # the one measure whose first number can grow without the second
ALL_KINDS = "all"
NO_DATA, NO_DIFF = "not_enough_data", "no_difference_shown"
BETTER, WORSE = "better_with_new_build", "worse_with_new_build"
VERDICTS = (NO_DATA, NO_DIFF, BETTER, WORSE)
STRONG = ("verified", "negative")
REFUSING = {"prove_goal": "prove_goal_refused", "report_planning_wait": "planning_wait_refused"}
CLOSED = ("wontfix", "intentional")
NOTE = f"{TAG}: "
ACTIONS = ("reverted", "fixed_forward", "accepted")     # of a [[response]]; only "accepted" makes a baseline again
SKIP_ENV = "LOCI_SCORECARD_SKIP_WORSE_BASELINE"
GAPS_INVESTIGATION = "loci-loop-gaps"
GAPS_TITLE = "Loci loop gaps: what a loop found and nobody has answered"
GAP_TAG = "metric-artex-unanswered-worse"
KIND_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}:(?:binary|source|varied|free):(?:coverage|plain)")
START_BEFORE_S, START_AFTER_S = 5.0, 120.0      # container start -> "listening" line
SAME_START_S = 2.0                              # one start, recorded to the second and to the fraction
MAX_SPLITS = 20000
IMAGE_CHARS = len("sha256:") + 12

# Ordered: the first match names the class. These are ARTEX's own refusal sentences.
REFUSALS = (
    ("evidence_from_own_input", "also appears in the input of an earlier tool call"),
    ("evidence_not_quoted", "evidence does not quote any line"),
    ("evidence_missing", "evidence is missing or too short"),
    ("evidence_mixed", "a line of the evidence is not in the recorded tool_result"),
    ("target_sourced", "its content comes from the target"),
    ("unverified_fact", "an unverified fact cannot justify waiting"),
    ("not_a_prerequisite", "is not a scheduled, paused, or evidenced blocked prerequisite"),
    ("not_in_task", "must be a fact/finding node of this task"),
    ("invalid_input", "invalid tool input"),
)
_HYPHENS = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2212"})
REDO = re.compile(r"(?i)\bre-?(?:read|verif|quot|record|run|check|dispatch|audit|execut|captur|confirm|attempt|"
                  r"observ|establish|extract|issu|prov(?:e|ing)\b|collect)\w*")
SOURCE_FILE = re.compile(r"(?i)([\w-][\w.-]*\.(?:cpp|cc|c|h|py|sv|vhd|v|md|qsf|sdc|sh|toml|json|ya?ml|"
                         r"dtsi?|tcl|go|js|ts|txt))(?![\w-])")
BINARY = re.compile(r"(?i)\.(?:ldr|bin|img|elf|tar|fsr)\b|vmlinux|mtd\d|ghidra|readelf|disassembl|p-?code|"
                    r"\bFUN_|\b0x[0-9a-f]{6,}")
SERVES = re.compile(r"(?i)\bgoals?\s+((?:#\d+(?:\s*\([^)]*\))?[\s,/&]*(?:and\s+(?:goals?\s+)?)?)+)")
TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


# ------------------------------------------------------------------ config

def _num(d: Mapping, key: str, where: str, lo: float, hi: float = math.inf, whole: bool = False):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not lo <= v <= hi:
        raise ArtexDistillError(f"{where}: {key} must be a{' whole' if whole else ''} number from {lo} to {hi}")
    return v


def load_config(path: Path) -> dict:
    d, _ = _load(Path(path))
    w = Path(path).name
    c = {"settle_seconds": _num(d, "settle_seconds", w, 0), "statuses": d.get("finished_statuses")}
    if not isinstance(c["statuses"], list) or not c["statuses"]:
        raise ArtexDistillError(f"{w}: finished_statuses must be a non-empty list")
    comp, loci = d.get("compare") or {}, d.get("loci") or {}
    c["tasks_per_build"] = _num(comp, "tasks_per_build", f"{w} [compare]", 2, whole=True)
    c["looks"] = _num(comp, "looks", f"{w} [compare]", 1, whole=True)
    c["alpha"] = _num(comp, "alpha", f"{w} [compare]", 0, 1)
    c["outage"] = _num(comp, "outage_llm_failed", f"{w} [compare]", 0, 1)
    c["window_tasks"] = _num(loci, "window_tasks", f"{w} [loci]", 1, whole=True)
    c["window_min_tasks"] = _num(loci, "window_min_tasks", f"{w} [loci]", 1, c["window_tasks"], whole=True)
    c["resolve_after"] = _num(loci, "resolve_after", f"{w} [loci]", 1, whole=True)
    c["material_change"] = _num(loci, "material_change", f"{w} [loci]", 0)
    c["measures"] = {}
    got = d.get("measure") or {}
    want = [*MEASURES, "tool_errors_one_tool"]
    if set(got) != set(want):
        raise ArtexDistillError(f"{w}: [measure.*] must be exactly {want}")
    for name, m in got.items():
        where = f"{w} [measure.{name}]"
        if not isinstance(m.get("reason"), str) or not m["reason"].strip():
            raise ArtexDistillError(f"{where}: reason is required")
        c["measures"][name] = {"threshold": _num(m, "threshold", where, 0), "reason": m["reason"].strip(),
                               "min_samples": _num(m, "min_samples", where, 1, whole=True)}
    return c


def _image(v, where: str) -> str:
    if not isinstance(v, str) or not re.fullmatch(r"sha256:[0-9a-f]{12,64}", v):
        raise ArtexDistillError(f"{where}: image must be sha256:<12 or more hex>")
    return v[:IMAGE_CHARS]


def load_builds(path: Path) -> tuple[list[tuple[float, str]], dict[str, str]]:
    """([(start epoch, image)], {image: short name})."""
    d, _ = _load(Path(path))
    w, starts = Path(path).name, []
    for n, s in enumerate(d.get("start") or [], start=1):
        at = s.get("at")
        if not isinstance(at, datetime) or at.tzinfo is None or not s.get("evidence"):
            raise ArtexDistillError(f"{w} start {n}: at (a time with an offset) and evidence are required")
        starts.append((at.timestamp(), _image(s.get("image"), f"{w} start {n}")))
    return starts, {_image(k, f"{w} [images]"): str(v) for k, v in (d.get("images") or {}).items()}


def load_changes(path: Path) -> list[dict]:
    """The [[change]] table: which measure a build is expected to move, which way, and who said so when."""
    d, _ = _load(Path(path))
    images = {str(v): _image(k, "[images]") for k, v in (d.get("images") or {}).items()}
    out = []
    for n, c in enumerate(d.get("change") or [], start=1):
        where, at = f"{Path(path).name} change {n}", c.get("registered")
        if c.get("build") not in images:
            raise ArtexDistillError(f"{where}: build must be a name from [images]")
        if c.get("measure") not in MEASURES or c.get("expect") not in ("lower", "higher"):
            raise ArtexDistillError(f"{where}: measure must be a scorecard measure and expect lower or higher")
        if not isinstance(at, datetime) or at.tzinfo is None or not c.get("source"):
            raise ArtexDistillError(f"{where}: registered (a time with an offset) and source are required")
        out.append({"build": images[c["build"]], "measure": c["measure"], "expect": c["expect"],
                    "source": str(c["source"]), "registered": at.timestamp()})
    return out


def load_responses(path: Path) -> list[dict]:
    """The [[response]] table: what a person did about a worse verdict of (build, measure, kind)."""
    d, _ = _load(Path(path))
    images = {str(v): _image(k, "[images]") for k, v in (d.get("images") or {}).items()}
    out = []
    for n, r in enumerate(d.get("response") or [], start=1):
        where, at = f"{Path(path).name} response {n}", r.get("at")
        build, measure, kind = r.get("build"), r.get("measure"), r.get("kind")
        if build not in images:
            raise ArtexDistillError(f"{where}: build must be a name from [images]")
        if measure not in MEASURES or r.get("action") not in ACTIONS:
            raise ArtexDistillError(f"{where}: measure must be a scorecard measure and action one of {ACTIONS}")
        if measure in ACROSS:
            if kind != ALL_KINDS:
                raise ArtexDistillError(f'{where}: kind of {measure} is "{ALL_KINDS}"')
        elif not isinstance(kind, str) or not KIND_NAME.fullmatch(kind):
            raise ArtexDistillError(f"{where}: kind of {measure} must be a task kind, mode:about:coverage|plain")
        if not isinstance(at, datetime) or at.tzinfo is None or not r.get("ref") or not r.get("why"):
            raise ArtexDistillError(f"{where}: ref, why and at (a time with an offset) are required")
        out.append({"build": images[build], "measure": measure, "kind": kind, "action": r["action"],
                    "ref": str(r["ref"]), "why": str(r["why"]), "at": at.timestamp()})
    return out


# ------------------------------------------------------------------ builds

def inspect_panel(runner: Callable, distro: str, container: str, timeout_s: float) -> tuple[float, str] | None:
    """(start epoch, image) of the running panel, or None. Read-only."""
    try:
        r = runner(["wsl", "-d", distro, "-e", "docker", "inspect", "--format",
                    "{{.State.StartedAt}} {{.Image}}", container], b"", timeout_s)
        if r.returncode != 0:
            return None
        at, image = r.stdout.decode("utf-8").split()
        return datetime.fromisoformat(at).timestamp(), _image(image, "docker inspect")
    except (ArtexDistillError, ValueError):
        return None


def inspect_worker(runner: Callable, distro: str, image: str, timeout_s: float) -> str | None:
    """The image the worker tag points at now, or None. Read-only."""
    try:
        r = runner(["wsl", "-d", distro, "-e", "docker", "image", "inspect", "--format", "{{.Id}}", image],
                   b"", timeout_s)
        return _image(r.stdout.decode("utf-8").strip(), "docker image inspect") if r.returncode == 0 else None
    except (ArtexDistillError, ValueError):
        return None


def timeline(log_starts: Sequence[float], labels: Sequence[tuple[float, str]]) -> list[tuple[float, str | None]]:
    """Every panel start with its image, or None.

    A log line belongs to the last container start before it: an image that never came up can be undone within
    seconds. A labelled start with no log line stays a start of its own, so a build that logs a different line
    is not taken for its predecessor. Two images for one start leave it unknown.
    """
    images: dict[float, set] = {}
    for at, image in sorted(labels):
        same = next((s for s in images if abs(s - at) <= SAME_START_S), at)
        images.setdefault(same, set()).add(image)
    out = {}
    for line in sorted(log_starts):
        mine = max((s for s in images if -START_BEFORE_S <= line - s <= START_AFTER_S), default=None)
        out[line] = images.pop(mine) if mine is not None else set()
    out.update(images)
    return [(s, next(iter(i)) if len(i) == 1 else None) for s, i in sorted(out.items())]


def attribute(begin: float, end: float, starts: Sequence[tuple[float, str | None]],
              log_since: float | None) -> tuple[str, str | None]:
    """(attributed | mixed | unattributed, image)."""
    before = [i for s, i in starts if s <= begin]
    images = {before[-1] if before else None} | {i for s, i in starts if begin < s <= end}
    if log_since is None or begin < log_since:
        images.add(None)
    known = images - {None}
    if len(known) > 1:
        return "mixed", None
    return ("unattributed", None) if None in images else ("attributed", next(iter(known)))


# ------------------------------------------------------------------ per-task measures

def refusal_class(text: str | None) -> str:
    return next((name for name, s in REFUSALS if s in (text or "")), "other")


def goals_named(text: str | None, goals: set[int]) -> set[int]:
    """The task's goals an intent says it serves."""
    return {int(g) for m in SERVES.finditer(text or "") for g in re.findall(r"#(\d+)", m.group(1))} & goals


def source_files(text: str | None) -> set[str]:
    return {f.lower() for f in SOURCE_FILE.findall(text or "")}


def repeats(intents: Sequence[Mapping], goals: set[int], yielded: set[int]) -> set[int]:
    """Ids of the intents that repeat an earlier one; the rule is in the module docstring."""
    out, seen = set(), []
    for n in sorted(intents, key=lambda n: _int(n["id"])):
        text = str(n.get("title") or "").translate(_HYPHENS)
        mine, files, redo = goals_named(text, goals), source_files(text), bool(REDO.search(text))
        for done, theirs, their_files in seen:
            if done <= n["created_epoch"] and mine & theirs and (redo or (files and files <= their_files)):
                out.add(_int(n["id"]))
                break
        if n.get("completed_epoch") is not None and _int(n["id"]) in yielded:
            seen.append((n["completed_epoch"], mine, files))
    return out


def task_kind(task: Mapping) -> str:
    """mode, what the operator's task text names (binary images, source files, neither), coverage run or not.

    Lines are counted, and one stray file name in a long text does not decide it: under a fifth is ``free``.
    """
    lines = [ln for ln in str(task.get("goal") or "").splitlines() if ln.strip()]
    c = Counter("binary" if BINARY.search(ln) else "source" if SOURCE_FILE.search(ln) else "free" for ln in lines)
    top = max(c["binary"], c["source"])
    about = "free" if not top or top * 5 < len(lines) else "varied" if c["binary"] == c["source"] else \
        "binary" if c["binary"] == top else "source"
    mode = str(task.get("task_mode") or "")
    return ":".join([mode if TOOL_NAME.fullmatch(mode) else "other", about,
                     "coverage" if task.get("coverage_enabled") is True else "plain"])


def proven_goals(tables: Mapping[str, list[Mapping]]) -> set[int]:
    """Goals with a proving fact of outcome verified or negative, met or not."""
    nodes = {_int(n["id"]): n for n in tables["scorecard_nodes"]}
    return {_int(e["dst_id"]) for e in tables["exploration_edges"]
            if e["rel"] == "proves" and nodes.get(_int(e["dst_id"]), {}).get("kind") == "goal"
            and nodes.get(_int(e["src_id"]), {}).get("kind") == "fact"
            and nodes[_int(e["src_id"])].get("outcome") in STRONG}


def rewritten(tables: Mapping[str, list[Mapping]], rewrites: Sequence[Rewrite], lane_of=None,
              staged: Mapping | None = None, links: Links | None = None) -> dict:
    """What became of the narrow goals: per rewrite its best result so far, and the originals whose every rewrite is
    proven. A rewrite next-slate would return is counted as returned, never as asked (rewrites.problems). Counts only."""
    links = links or Links(list(rewrites), lane_of, dict(staged or {}))
    strong = proven_goals(tables)
    rank = ("not_asked", "not_met", "inconclusive", "weak_proof", "proven")
    best = {(r.original, r.claim_key): "not_asked" for r in rewrites if links.taken(r)}
    for n in tables["scorecard_nodes"]:
        row = links.of(_int(n["id"]), n.get("title")) if n["kind"] == "goal" else None
        if row:
            got = {"met": "proven" if _int(n["id"]) in strong else "weak_proof",
                   INCONCLUSIVE: "inconclusive"}.get(n["state"], "not_met")
            best[row.original, row.claim_key] = max(best[row.original, row.claim_key], got, key=rank.index)
    parts: dict[int, list] = {}
    for r in rewrites:
        parts.setdefault(r.original, []).append(best.get((r.original, r.claim_key), "returned"))
    c = Counter(best.values())
    return {"rewrites": len(rewrites), "returned": len(rewrites) - len(best), **{k: c[k] for k in rank},
            "originals": len(parts), "originals_proven": sum(set(p) == {"proven"} for p in parts.values())}


def _shared_links(rewrites, tables, inputs: Path) -> Links:
    from .next_slate import shared_links                      # next_slate imports recall, not this module
    return shared_links(rewrites, tables["scorecard_nodes"], tables["scorecard_tasks"], inputs)


def _task_lanes() -> dict:
    """task id -> lane, from the shipped next-slate config: rewrites link only within a lane."""
    from .next_slate import load_policy                      # next_slate imports recall, not this module
    return dict(load_policy(CONFIG_DIR / "next_slate.toml").lane_of)


def compute(tables: Mapping[str, list[Mapping]], cfg: Mapping, starts: Sequence[tuple[float, str | None]],
            log_since: float | None) -> tuple[list[dict], Counter]:
    """(one row per finished task, how many tasks are in each state). Counts only, no ARTEX text."""
    nodes: dict[int, list[Mapping]] = {}
    for n in tables["scorecard_nodes"]:
        nodes.setdefault(_int(n["exploration_id"]), []).append(n)
    kind_of = {_int(n["id"]): n["kind"] for n in tables["scorecard_nodes"]}
    outcome = {_int(n["id"]): n.get("outcome") for n in tables["scorecard_nodes"] if n["kind"] == "fact"}
    proven, yielded = proven_goals(tables), set()
    for e in tables["exploration_edges"]:
        s, d = _int(e["src_id"]), _int(e["dst_id"])
        if e["rel"] == "yields" and kind_of.get(s) == "intent" and d in outcome:
            yielded.add(s)
    tools: dict[int, list[Mapping]] = {}
    for r in tables["scorecard_tools"]:
        tools.setdefault(_int(r["exploration_id"]), []).append(r)

    rows, states = [], Counter()
    for t in tables["scorecard_tasks"]:
        stillborn = t.get("first_epoch") is None and t["status"] == "failed"
        if t.get("first_epoch") is None and not stillborn:
            states["never_ran"] += 1
            continue
        if t["status"] not in cfg["statuses"]:
            states["not_finished"] += 1
            continue
        closed_at = t.get("completed_epoch")
        begin = (closed_at or t["created_epoch"]) if stillborn else t["first_epoch"]
        end = begin if stillborn else max(t["last_epoch"], closed_at or 0)
        if t["now_epoch"] - end < cfg["settle_seconds"]:
            states["settling"] += 1
            continue
        states["finished"] += 1
        mine = nodes.get(_int(t["exploration_id"]), [])
        goals = [n for n in mine if n["kind"] == "goal"]
        intents = [n for n in mine if n["kind"] == "intent"]
        facts = [n for n in mine if n["kind"] == "fact"]
        met = {_int(g["id"]) for g in goals if g["state"] == "met"}
        undecided = sum(g["state"] == INCONCLUSIVE for g in goals)
        by_tool: dict[str, list[int]] = {}
        refused: dict[str, Counter] = {tool: Counter() for tool in REFUSING}
        for r in tools.get(_int(t["exploration_id"]), []):
            tool = r.get("tool") or ""
            c = by_tool.setdefault(tool if TOOL_NAME.fullmatch(tool) else "other", [0, 0])
            c[0] += r["n"] if r["is_error"] else 0
            c[1] += r["n"]
            if r["is_error"] and tool in refused:
                refused[tool][refusal_class(r.get("refusal"))] += r["n"]
        calls = sum(n for _, n in by_tool.values())
        m = {"tasks_dead": [int(t["status"] == "failed" or not goals), 1],
             "goals_not_met": [len(goals) - len(met) - undecided, len(goals) - undecided],
             "goals_weak_proof": [len(met - proven), len(met)],
             "facts_unrecorded": [sum(f.get("provenance") != "recorded_activity" for f in facts), len(facts)],
             "intents_repeat": [len(repeats(intents, {_int(g["id"]) for g in goals}, yielded)), len(intents)],
             "tool_errors": [sum(e for e, _ in by_tool.values()), calls],
             **{name: list(by_tool.get(tool, [0, 0])) for tool, name in REFUSING.items()},
             "llm_failed": [_int(t["llm_failed"]), _int(t["llm_calls"])],
             "tokens_per_proven_goal": [_int(t["tokens"]), len(met & proven)],
             "guard_denied": [_int(t["denied"]), calls]}
        build_state, image = \
            ("unattributed", None) if stillborn and closed_at is None else attribute(begin, end, starts, log_since)
        rows.append({"schema": SCHEMA, "task": _int(t["id"]), "created": _int(t["created_epoch"]),
                     "finished": round(end, 3), "status": t["status"],
                     "kind": task_kind(t),
                     "build_state": build_state, "build": image,
                     "restarts": sum(begin < s <= end for s, _ in starts), "m": m,
                     **({"goals_inconclusive": undecided} if undecided else {}),
                     "tools": dict(sorted(by_tool.items())),
                     "refused": {tool: dict(sorted(c.items())) for tool, c in refused.items() if c}})
    return rows, states


# ------------------------------------------------------------------ files

def _is_pair(p) -> bool:
    return isinstance(p, list) and len(p) == 2 and all(type(n) is int and n >= 0 for n in p)


def _is_number(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def _good_row(h: Mapping) -> bool:
    m, tools, refused = h.get("m"), h.get("tools"), h.get("refused")
    return (type(h.get("task")) is int and type(h.get("created")) is int and isinstance(h.get("status"), str) and _is_number(h.get("finished"))
            and isinstance(h.get("kind"), str) and h.get("build_state") in ("attributed", "mixed", "unattributed")
            and isinstance(h.get("build"), str) == (h["build_state"] == "attributed")
            and type(h.get("goals_inconclusive", 1)) is int and h.get("goals_inconclusive", 1) > 0
            and isinstance(m, dict) and set(m) == set(MEASURES) and all(map(_is_pair, m.values()))
            and isinstance(tools, dict) and all(map(_is_pair, tools.values()))
            and isinstance(refused, dict) and set(refused) <= set(REFUSING)
            and all(isinstance(c, dict) and all(type(n) is int for n in c.values()) for c in refused.values()))


def _good_start(s: Mapping) -> bool:
    try:
        return _is_number(s.get("at")) and _image(s.get("image"), "") == s["image"] and (
            s.get("worker") is None or _image(s["worker"], "") == s["worker"])
    except ArtexDistillError:
        return False


def _good_verdict(v: Mapping) -> bool:
    ms = v.get("measures")
    return (all(isinstance(v.get(k), str) for k in ("old", "new", "kind")) and _is_number(v.get("filled"))
            and isinstance(ms, dict) and set(ms) <= set(MEASURES)
            and all(isinstance(r, dict) and r.get("verdict") in VERDICTS for r in ms.values()))


def _read_jsonl(path: Path, good: Callable[[Mapping], bool]) -> tuple[list[dict], int]:
    """(usable lines of this schema, how many lines are damaged). A line of another schema is neither."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    except FileNotFoundError:
        return [], 0
    out, bad = [], 0
    for ln in lines:
        if ln.strip():
            try:
                row = json.loads(ln)
            except (ValueError, RecursionError):
                row = None
            if not isinstance(row, dict) or "schema" not in row or (row["schema"] == SCHEMA and not good(row)):
                bad += 1
            elif row["schema"] == SCHEMA:
                out.append(row)
    return out, bad


def _append_jsonl(path: Path, rows: Sequence[Mapping]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = path.exists() and path.read_bytes()[-1:] not in (b"", b"\n")      # a write cut short by a crash
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if torn else "") + "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _key(row: Mapping) -> tuple:
    return row.get("task"), row.get("created")


def _empty(row: Mapping) -> bool:
    """A failed task without activity: no count at all."""
    return row["status"] == "failed" and "goals_inconclusive" not in row and not any(any(p) for m, p in row["m"].items() if m != "tasks_dead")


def merge(rows: Sequence[dict], tasks: Sequence[Mapping], history: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """(every finished task in finish order, rows to append to the history).

    The database wins while it holds the task. The history is used for a task that is gone or whose activity
    was purged (archived or deleted, or it now seems to end earlier), and for a build whose start left the log.
    """
    old = {_key(h): h for h in history}                         # the last line of a task counts
    live = {(_int(t["id"]), _int(t["created_epoch"])): t for t in tasks}
    now = {_key(r): r for r in rows}

    def kept(k: tuple, h: Mapping) -> bool:
        if k not in live:
            return True
        if k not in now:                                        # purged, or running again
            return live[k].get("removed") is True
        idle = live[k].get("status") == "failed" and live[k].get("first_epoch") is None      # it may still list goals
        if (idle or _empty(now[k])) and not _empty(h):          # whatever its close time: its activity is gone
            return True
        lost = h["finished"] - now[k]["finished"]
        return lost > 0 or (lost == 0 and live[k].get("removed") is True)
    held = {k: h for k, h in old.items() if kept(k, h)}
    pool, fresh = list(held.values()), []
    for k, r in now.items():
        if k not in held:
            h = old.get(k)
            if h and r["build_state"] == "unattributed" != h["build_state"]:
                r = dict(r, build_state=h["build_state"], build=h["build"])
            pool.append(r)
            if r != h:
                fresh.append(r)
    return sorted(pool, key=lambda r: (r["finished"], r["task"])), fresh


# ------------------------------------------------------------------ aggregates and comparison

def samples(row: Mapping, measure: str) -> list[int]:
    if measure.startswith("tool_errors."):
        return row["tools"].get(measure.split(".", 1)[1], [0, 0])
    return row["m"][measure]


def pooled(pairs: Sequence[Sequence[int]]) -> tuple[int, int, float | None]:
    bad, of = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return bad, of, (round(bad / of, 4) if of else None)


def outage(row: Mapping, cfg: Mapping) -> bool:
    failed, calls = row["m"]["llm_failed"]
    return failed > cfg["outage"] * calls


def usable(rows: Sequence[Mapping], measure: str, cfg: Mapping) -> list[Mapping]:
    """The tasks a measure is read from: an outage says nothing about the other measures."""
    return [r for r in rows if measure in ACROSS or not outage(r, cfg)]


def worked(row: Mapping) -> bool:
    """Not dead, and at least one tool result: only such a task can show that a tool is no longer called."""
    return not row["m"]["tasks_dead"][0] and row["m"]["tool_errors"][1] > 0


def _ratio(bad: int, of: int) -> float:
    return bad / of if of else math.inf if bad else 0.0


def aggregate(rows: Sequence[Mapping]) -> dict:
    out = {"tasks": len(rows), "goals_inconclusive": sum(r.get("goals_inconclusive", 0) for r in rows), "measures": {}}
    for m in MEASURES:
        bad, of, v = pooled([samples(r, m) for r in rows])
        out["measures"][m] = {"bad": bad, "of": of, "value": v}
    return out


def permutation_p(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> float:
    """Two-sided p for a different pooled ratio when whole tasks swap builds. Exact when small.

    Each task becomes its excess, bad - (overall ratio) * of, so a task with tokens and no proven goal counts in
    full. The statistic is the summed excess of one side (the other side has the same with the other sign). With
    the difference of the two ratios instead, builds whose tasks are merely three times larger were called
    changed 13% of the time, with this one 3%. The price: the more the sizes differ, the less a change shows.
    """
    everyone, k = [*a, *b], len(a)
    overall = sum(p[0] for p in everyone) / sum(p[1] for p in everyone)
    excess = [p[0] - overall * p[1] for p in everyone]
    margin = 1e-9 * sum(map(abs, excess))       # a split equal to the real one must count despite rounding
    seen = abs(sum(excess[:k])) - margin
    if math.comb(len(everyone), k) <= MAX_SPLITS:
        hits = [abs(sum(c)) >= seen for c in itertools.combinations(excess, k)]
        return sum(hits) / len(hits)
    rng = random.Random(0)
    return (1 + sum(abs(sum(rng.sample(excess, k))) >= seen for _ in range(MAX_SPLITS))) / (1 + MAX_SPLITS)


def judge(sides: Sequence[Sequence[Mapping]], kind: str, cfg: Mapping, test: bool) -> dict[str, dict]:
    """{measure: verdict and counts} for the old and the new tasks. Without ``test``: the counts only.

    A measure short of samples is NO_DATA. After the one look that is final for this build and kind.
    """
    res, ps = {}, {}
    for m in ACROSS if kind == ALL_KINDS else [m for m in MEASURES if m not in ACROSS]:
        a, b = ([p for p in (samples(r, m) for r in s) if p[0] or p[1]] for s in sides)
        (_, na, va), (_, nb, vb) = pooled(a), pooled(b)
        res[m] = {"verdict": NO_DATA, "tasks": [len(a), len(b)], "samples": [na, nb]}
        # a build that proves no goal at all has no sample of the cost, and must still be judged
        if test and min(len(a), len(b)) > 1 and (max if m == COST else min)(na, nb) >= cfg["measures"][m]["min_samples"]:
            ps[m] = permutation_p(a, b)
            res[m].update(old=va, new=vb, p=round(ps[m], 6), verdict=NO_DIFF)
    for rank, m in enumerate(sorted(ps, key=ps.get)):           # Holm: stop at the first miss
        if ps[m] > cfg["alpha"] / cfg["looks"] / (len(ps) - rank):
            break
        old, new = (_ratio(*pooled([samples(r, m) for r in s])[:2]) for s in sides)
        res[m]["verdict"] = BETTER if new < old else WORSE
    return res


def worse_verdicts(looks: Sequence[Mapping]) -> list[tuple[str, str, str, Mapping]]:
    """(build, kind, measure, its look) of every worse verdict taken."""
    return [(c["new"], c["kind"], m, c) for c in looks if c["state"] == "judged"
            for m, v in c["measures"].items() if v["verdict"] == WORSE]


def compare(rows: Sequence[Mapping], cfg: Mapping, order: Sequence[str], records: Sequence[Mapping] = (),
            responses: Sequence[Mapping] = (), skip_worse: bool = True) -> list[dict]:
    """The looks of every build, oldest build first. ``order``: images by first start; ``records``: looks
    already taken, which are repeated as they are. state: judged, waiting (too few tasks, or with ``reason``
    no_eligible_baseline and ``old`` None), no_look_left. ``skip_worse``: a build with a worse verdict for a
    kind, recorded or taken in this pass, is no baseline for that kind unless ``responses`` accept it."""
    ok, n = [r for r in rows if r["build_state"] == "attributed"], cfg["tasks_per_build"]
    seen: dict[str, float] = {}
    for r in ok:
        seen.setdefault(r["build"], r["finished"])
    builds = sorted(seen, key=lambda b: (1, order.index(b)) if b in order else (0, seen[b]))
    done: dict[tuple, Mapping] = {}
    for v in records:
        done.setdefault((v["new"], v["kind"]), v)
    out = [dict(v, state="judged", recorded=True) for v in done.values()]
    accepted = {(r["build"], r["kind"], r["measure"]) for r in responses if r["action"] == "accepted"}

    def barred(looks: Sequence[Mapping]) -> set[tuple[str, str]]:
        return {(b, k) for b, k, m, _ in worse_verdicts(looks) if skip_worse and (b, k, m) not in accepted}

    skip = barred(out)                                  # (build, kind) that is no baseline
    for i, new in enumerate(builds[1:], start=1):
        filled = []
        for kind in [ALL_KINDS, *sorted({r["kind"] for r in ok if r["build"] in (builds[i - 1], new)})]:
            if (new, kind) in done:
                continue
            by = {b: [r for r in ok if r["build"] == b and (
                kind == ALL_KINDS or (r["kind"] == kind and not outage(r, cfg)))] for b in builds[:i + 1]}
            eligible = [b for b in builds[:i] if (b, kind) not in skip]
            old = next((b for b in reversed(eligible) if len(by[b]) >= n), eligible[-1] if eligible else None)
            look = {"schema": SCHEMA, "kind": kind, "old": old, "new": new, "recorded": False}
            if old and min(len(by[old]), len(by[new])) >= n:
                sides = [by[old][:n], by[new][:n]]
                filled.append((sides[1][-1]["finished"], look, sides))
            else:
                sides = [by[old] if old else [], by[new]]
                out.append(dict(look, state="waiting", tasks=[[r["task"] for r in s] for s in sides],
                                measures=judge(sides, kind, cfg, False),
                                **({} if old else {"reason": "no_eligible_baseline"})))
        left = cfg["looks"] - 1 - sum(b == new and k != ALL_KINDS for b, k in done)
        for at, look, sides in sorted(filled, key=lambda f: (f[0], f[1]["kind"])):
            may = look["kind"] == ALL_KINDS or left > 0
            left -= look["kind"] != ALL_KINDS
            out.append(dict(look, state="judged" if may else "no_look_left", filled=at,
                            alpha=cfg["alpha"] / cfg["looks"], tasks=[[r["task"] for r in s] for s in sides],
                            measures=judge(sides, look["kind"], cfg, may)))
            skip |= barred(out[-1:])                    # a later build of this pass must not compare with it
    rank = {b: i for i, b in enumerate(builds)}
    return sorted(out, key=lambda c: (rank.get(c["new"], -1), c["new"], c["kind"] != ALL_KINDS, c["kind"]))


def loop(rows: Sequence[Mapping], cfg: Mapping, looks: Sequence[Mapping], changes: Sequence[Mapping],
         order: Sequence[str]) -> list[dict]:
    """Per build that replaced another or carries a [[change]]: expected to move, moved, still over."""
    ok = [r for r in rows if r["build_state"] == "attributed"]
    planned = {c["build"] for c in changes}
    builds = [b for b in dict.fromkeys([*order, *(r["build"] for r in ok), *(c["build"] for c in changes)])
              if b in planned or (b not in order[:1] and any(r["build"] == b for r in ok))]
    out = []
    for b in builds:
        mine = [r for r in ok if r["build"] == b]
        judged = [k for k in looks if k["new"] == b and k["state"] == "judged"]
        expected, named = [], set()
        for c in (c for c in changes if c["build"] == b):
            m, by_kind = c["measure"], {}
            named.add(m)
            want, against = (BETTER, WORSE) if c["expect"] == "lower" else (WORSE, BETTER)
            for k in (k for k in judged if m in k["measures"]):
                v = k["measures"][m]["verdict"]
                by_kind[k["kind"]] = {want: "as_expected", against: "opposite"}.get(v, v) \
                    if c["registered"] < k["filled"] else "registered_too_late"
            moved = next((v for v in ("opposite", "as_expected", NO_DIFF, "registered_too_late")
                          if v in by_kind.values()), NO_DATA)
            expected.append({"measure": m, "expect": c["expect"], "source": c["source"], "moved": moved,
                             "by_kind": by_kind, "tasks_finished_before_registration": sum(
                                 r["finished"] <= c["registered"] for r in mine)})
        over, unknown = {}, []
        for m, rule in rules(mine, cfg).items():
            w = windows(mine, m, cfg, rule)
            if not w or w[-1]["value"] is None:
                unknown.append(m)
            elif w[-1]["value"] > rule["threshold"]:
                over[m] = {"value": w[-1]["value"], "threshold": rule["threshold"]}
        out.append({"build": b, "tasks": len(mine), "expected": expected, "still_over": over, NO_DATA: unknown,
                    "moved_unexpectedly": [
                        {"measure": m, "kind": k["kind"], "verdict": v["verdict"]} for k in judged
                        for m, v in k["measures"].items() if m not in named and v["verdict"] in (BETTER, WORSE)]})
    return out


# ------------------------------------------------------------------ Loci

def windows(rows: Sequence[Mapping], measure: str, cfg: Mapping, rule: Mapping) -> list[dict]:
    """The last ``resolve_after`` windows of ``window_tasks`` finished tasks, newest last. A task without a sample
    takes no place, except that one which did work without a tool counts for that tool.
    value None: not enough data. Tokens with no goal proven count as one."""
    have = usable(rows, measure, cfg)
    if measure.startswith("tool_errors."):
        have = [r for r in have if worked(r) or samples(r, measure)[1]]
    else:
        have = [r for r in have if any(samples(r, measure))]
    out = []
    for end in range(max(1, len(have) - cfg["resolve_after"] + 1), len(have) + 1):
        w = have[max(0, end - cfg["window_tasks"]):end]
        bad, of, v = pooled([samples(r, measure) for r in w])
        # too few goals proven to average, yet over the threshold even if that many had been proven
        costly = measure == COST and bad > rule["threshold"] * rule["min_samples"]
        if len(w) < cfg["window_min_tasks"] or (of < rule["min_samples"] and not costly):
            v = None
        elif not of:
            v = float(bad)
        out.append({"value": v, "bad": bad, "of": of, "tasks": [r["task"] for r in w],
                    "builds": dict(sorted(Counter(r["build"] or r["build_state"] for r in w).items()))})
    return out


def rules(rows: Sequence[Mapping], cfg: Mapping) -> dict[str, Mapping]:
    """Every measure with its rule; one more per tool, except the two that have a refusal measure."""
    named = sorted({t for r in rows for t in r["tools"]} - {"other", *REFUSING})
    return {**{m: cfg["measures"][m] for m in MEASURES},
            **{f"tool_errors.{t}": cfg["measures"]["tool_errors_one_tool"] for t in named}}


def _epoch(ts) -> float | None:
    try:
        d = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def _ours(bundle: Mapping) -> list[dict]:
    """The findings this command stored, oldest first. A hand-written one may carry the tag, or odd fields."""
    return sorted((f for f in bundle.get("findings") or [] if isinstance(f, dict) and f.get("id")
                   and f.get("source") == SOURCE and isinstance(f.get("tags"), list) and TAG in f["tags"]
                   and isinstance(_meta(f).get("measure"), str)), key=lambda f: str(f.get("ts") or ""))


def plan(rows: Sequence[Mapping], cfg: Mapping, bundle: Mapping) -> tuple[list[dict], dict[str, str]]:
    """(actions, what happens to each measure that is over its threshold or has an open finding)."""
    mine = _ours(bundle)
    folded, measure_of = fold(dict(bundle, findings=mine)), {str(f["id"]): _meta(f)["measure"] for f in mine}
    ours: dict[str, list[dict]] = {}
    for f in mine:
        ours.setdefault(_meta(f)["measure"], []).append(f)
    last_update = {str(u.get("finding_id")): u for u in bundle.get("finding_updates") or []
                   if isinstance(u, dict) and u.get("record_type") == "resolution"}

    def closed(fid: str) -> bool:
        """By a person: retracted, wontfix, intentional, or superseded by anything but our own replacement."""
        res = folded.resolution.get(fid)                        # fold() drops retracted findings
        return res is None or res in CLOSED or (res == "superseded" and measure_of.get(
            str((last_update.get(fid) or {}).get("note"))) != measure_of[fid])

    acts, state, known = [], {}, rules(rows, cfg)
    for m in sorted({*known, *ours}):
        found = [str(f["id"]) for f in ours.get(m, [])]
        live = [f for f in found if folded.is_open(f)]
        for f in live[:-1]:                     # a supersede cut short, or two runs at once
            acts.append({"do": "reconcile", "measure": m, "old": f, "new": live[-1]})
        rule = known.get(m) or (cfg["measures"]["tool_errors_one_tool"] if m.startswith("tool_errors.") else None)
        if rule is None:
            if live:
                state[m] = "no_longer_measured"
            continue
        removed, use = any(map(closed, found)), rows
        if found and not live and not removed and folded.resolution[found[-1]] == "fixed":
            u = last_update.get(found[-1]) or {}
            at = _epoch(u.get("ts"))
            if at is not None and not str(u.get("note") or "").startswith(NOTE):
                use = [r for r in rows if r["finished"] > at]       # a person fixed it: judge later tasks only
        ws = windows(use, m, cfg, rule)
        now = ws[-1] if ws else {"value": None}
        over = now["value"] is not None and now["value"] > rule["threshold"]
        if not live:
            if over:
                state[m] = "closed_by_a_person" if removed else "open"
                if not removed:
                    acts.append({"do": "open", "measure": m, "rule": rule, "now": now, "old": None})
            continue
        was = _meta(folded.findings[live[-1]])
        before = was["value"] if _is_number(was.get("value")) else math.inf        # odd: never "moved"
        unused = [m.startswith("tool_errors.") and not w["of"] and len(w["tasks"]) >= cfg["window_tasks"] for w in ws]
        dead = {r["task"] for r in use if r["m"]["tasks_dead"][0]}
        alive = m != COST or all(len(set(w["tasks"]) - dead) >= cfg["window_min_tasks"] for w in ws)
        if alive and len(ws) == cfg["resolve_after"] and all(
                u or (w["value"] is not None and w["value"] <= rule["threshold"]) for u, w in zip(unused, ws)):
            state[m] = "resolve"
            acts.append({"do": "resolve", "measure": m, "rule": rule, "now": now, "old": live[-1],
                         "unused": unused[-1]})
        elif removed:
            state[m] = "closed_by_a_person"
        elif over and now["tasks"] != was.get("tasks") and \
                before < math.inf and abs(now["value"] - before) >= cfg["material_change"] * before:
            state[m] = "supersede"
            acts.append({"do": "supersede", "measure": m, "rule": rule, "now": now, "old": live[-1]})
        else:
            state[m] = "keep"
    return acts, state


def store_args(a: Mapping, inv: str, names: Mapping[str, str]) -> dict:
    now, rule = a["now"], a["rule"]
    builds = ", ".join(f"{names.get(b, b)} {n}" for b, n in now["builds"].items())
    text = (f"[ARTEX scorecard] {a['measure']} is {now['value']}, over its threshold {rule['threshold']} "
            f"({now['bad']} of {now['of']}, lower is better) in the last {len(now['tasks'])} finished tasks "
            f"({', '.join(f't{t}' for t in now['tasks'])}; builds: {builds}). Why this threshold: {rule['reason']}")
    args = {"investigation_id": inv, "finding_type": "observed", "text": text, "source": SOURCE,
            "confidence": "high", "tags": ",".join(["artex", TAG, f"measure-{a['measure']}"]), "code_refs": [],
            # The server takes deterministic_derived only with derived_from naming stored findings; these
            # counts come from the ARTEX database, which has none.
            "evidence_provenance_tier": "model_asserted",
            "metadata": {"kind": "scorecard", "schema": SCHEMA, "measure": a["measure"],
                         "threshold": rule["threshold"], **now}}
    if a["old"]:            # not derived_from: retracting the old one would then taint the new one
        args["metadata"]["replaces"] = a["old"]
    return args


def write(client: LociClient, acts: Sequence[Mapping], cfg: Mapping, inv: str, names: Mapping[str, str]) -> dict:
    """Carry out the plan. One failed call does not block the other measures; the next run retries it."""
    done: Counter = Counter()
    for a in acts:
        try:
            if a["do"] == "reconcile":
                client.resolve(inv, a["old"], "superseded", a["new"])
            elif a["do"] == "resolve":
                why = f"no use in the last {len(a['now']['tasks'])} finished tasks that did work" if a["unused"] else \
                    f"{a['now']['value']}, at or under {a['rule']['threshold']} for the last " \
                    f"{cfg['resolve_after']} finished tasks"
                client.resolve(inv, a["old"], "fixed", NOTE + why)
            else:
                fid = client.store(**store_args(a, inv, names))
                if a["old"]:
                    client.resolve(inv, a["old"], "superseded", fid)
            done[a["do"]] += 1
        except LociError:
            done["failed"] += 1
    return {k: done[k] for k in ("open", "supersede", "resolve", "reconcile", "failed")}


def unanswered_worse(looks: Sequence[Mapping], responses: Sequence[Mapping], names: Mapping[str, str]) -> list[dict]:
    """Every worse verdict no [[response]] answers, oldest first. ``filled``: when its last task finished."""
    answered = {(r["build"], r["kind"], r["measure"]) for r in responses}
    out = [{"build": names.get(b, b), "kind": k, "measure": m, "against": names.get(c["old"], c["old"]),
            "filled": c["filled"]} for b, k, m, c in worse_verdicts(looks) if (b, k, m) not in answered]
    return sorted(out, key=lambda w: (w["filled"], w["build"], w["kind"], w["measure"]))


def gap_args(build: str, kind: str, measure: str, look: Mapping, inv: str, names: Mapping[str, str]) -> dict:
    """The gap of one unanswered worse verdict: build names and counts only."""
    v, old = look["measures"][measure], look["old"]
    text = (f"[ARTEX scorecard] {names.get(build, build)} is worse than {names.get(old, old)} in {measure} for "
            f"{kind} tasks ({v.get('old')} -> {v.get('new')}, p {v.get('p')}) and no [[response]] in "
            "scorecard_builds.toml answers it. Add one with build, measure, kind, action (reverted, fixed_forward "
            "or accepted), ref, why and at.")
    return {"investigation_id": inv, "finding_type": "gap", "text": text, "source": SOURCE, "confidence": "high",
            "tags": f"artex,{GAP_TAG}", "code_refs": [], "evidence_provenance_tier": "model_asserted",
            "metadata": {"kind": "unanswered_worse", "schema": SCHEMA, "gap_key": f"{build}|{kind}|{measure}",
                         "build": build, "against": old, "task_kind": kind, "measure": measure,
                         "filled": look["filled"]}}


def hold_gaps(client: LociClient, looks: Sequence[Mapping], responses: Sequence[Mapping], names: Mapping[str, str],
              inv: str = GAPS_INVESTIGATION) -> dict:
    """One open gap per unanswered worse verdict; the gap of an answered one is resolved. Counts of what was done."""
    done: Counter = Counter()
    answered = {(r["build"], r["kind"], r["measure"]): r for r in responses}
    try:
        client.start(inv, GAPS_TITLE)                           # idempotent: a store needs the investigation
        bundle = client.export(inv)
    except LociError as ex:
        sys.stderr.write(f"artex_distill: {ex}; no gap was held\n")
        return {"open": 0, "resolve": 0, "failed": 1}
    mine = [f for f in bundle.get("findings") or [] if isinstance(f, dict) and f.get("id")
            and f.get("source") == SOURCE and isinstance(f.get("tags"), list) and GAP_TAG in f["tags"]]
    folded = fold(dict(bundle, findings=mine))
    for build, kind, measure, look in worse_verdicts(looks):
        have = [str(f["id"]) for f in mine if _meta(f).get("gap_key") == f"{build}|{kind}|{measure}"]
        live = [f for f in have if folded.is_open(f)]
        response = answered.get((build, kind, measure))
        try:
            if response:
                for fid in live:
                    client.resolve(inv, fid, "fixed", f"{NOTE}{response['action']}: {response['ref']}")
                    done["resolve"] += 1
            # None: retracted. A gap resolved "fixed" with no response is held again.
            elif not live and not any(folded.resolution.get(f) in (None, "superseded", *CLOSED) for f in have):
                client.store(**gap_args(build, kind, measure, look, inv, names))
                done["open"] += 1
        except LociError:
            done["failed"] += 1
    return {k: done[k] for k in ("open", "resolve", "failed")}


# ------------------------------------------------------------------ command

def add_parser(sub) -> None:
    p = sub.add_parser("scorecard", help="measure finished ARTEX tasks and compare builds (dry run by default)")
    p.add_argument("--data-dir", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print aggregates and the plan; write nothing (default)")
    mode.add_argument("--write", action="store_true", help="append the history and maintain the Loci findings")
    p.add_argument("--config", type=Path, default=CONFIG_DIR / "scorecard.toml")
    p.add_argument("--builds", type=Path, default=CONFIG_DIR / "scorecard_builds.toml")
    p.add_argument("--investigation", default=INVESTIGATION)
    p.add_argument("--distro", default="Debian")
    p.add_argument("--container", default="artex-postgres-1")
    p.add_argument("--panel-container", default="artex-artex-1", help="its image and start time are read each run")
    p.add_argument("--worker-image", default="artex-worker:local", help="its image id is reported and remembered")
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")


def _order(starts: Sequence[tuple[float, str | None]]) -> list[str]:
    """Images by first start."""
    return list(dict.fromkeys(i for _, i in starts if i))


def report(pool: Sequence[Mapping], cfg: Mapping, starts: Sequence[tuple[float, str | None]],
           names: Mapping[str, str], looks: Sequence[Mapping], changes: Sequence[Mapping]) -> dict:
    """The aggregates that go to stdout: counts, rates, task ids, tool names and build names."""
    def name(b):
        return names.get(b, b)
    refused: dict[str, Counter] = {tool: Counter() for tool in REFUSING}
    for r in pool:
        for tool, c in r["refused"].items():
            refused[tool].update(c)
    latest = {}
    for m, rule in rules(pool, cfg).items():
        w = windows(pool, m, cfg, rule)
        if w and w[-1]["value"] is not None:
            latest[m] = {"value": w[-1]["value"], "threshold": rule["threshold"],
                         "over": w[-1]["value"] > rule["threshold"], "tasks": w[-1]["tasks"]}
    per_tool = {t: pooled([r["tools"].get(t, [0, 0]) for r in pool])
                for t in sorted({t for r in pool for t in r["tools"]})}
    groups: dict[str, list] = {}
    for r in pool:
        groups.setdefault(name(r["build"]) if r["build"] else r["build_state"], []).append(r)
    kinds: dict[str, list] = {}
    for r in pool:
        kinds.setdefault(r["kind"], []).append(r["task"])
    order = _order(starts)
    return {"all": aggregate(pool), "kinds": dict(sorted(kinds.items())),
            "by_build": {b: dict(aggregate(rs), task_ids=[r["task"] for r in rs]) for b, rs in sorted(groups.items())},
            "tool_errors": {t: {"bad": b, "of": n, "value": v} for t, (b, n, v) in per_tool.items()},
            "refused": {tool: dict(sorted(c.items())) for tool, c in refused.items()}, "latest": latest,
            "outage_tasks": [r["task"] for r in pool if outage(r, cfg)],
            "loop": [dict(b, build=name(b["build"])) for b in loop(pool, cfg, looks, changes, order)],
            "compare": {"tasks_per_build": cfg["tasks_per_build"], "alpha": cfg["alpha"], "looks": cfg["looks"],
                        "means": "an association with everything that differed between the two groups of tasks",
                        "results": [dict(c, old=name(c["old"]), new=name(c["new"])) for c in looks]}}


def run(a: argparse.Namespace, runner: Callable, make_client: Callable[[], LociClient]) -> int:
    cfg = load_config(a.config)
    labels, names = load_builds(a.builds)
    changes = load_changes(a.builds)
    responses = load_responses(a.builds)
    psql = psql_argv(a.distro, a.container)
    tables = {t: fetch(runner, psql, a.timeout, t)[0] for t in TABLES}
    folder, bad = Path(a.data_dir) / "scorecard", {}
    seen, bad["build_starts.jsonl"] = _read_jsonl(folder / "build_starts.jsonl", _good_start)
    history, bad["history.jsonl"] = _read_jsonl(folder / "history.jsonl", _good_row)
    records, bad["verdicts.jsonl"] = _read_jsonl(folder / "verdicts.jsonl", _good_verdict)
    warnings = [f"{n} damaged line(s) skipped in {name}" for name, n in bad.items() if n]
    panel = inspect_panel(runner, a.distro, a.panel_container, a.timeout)
    worker = inspect_worker(runner, a.distro, a.worker_image, a.timeout)
    if panel is None:
        warnings.append(f"panel container {a.panel_container} cannot be read: tasks of a new build get no build")
    if worker is None:
        warnings.append(f"worker image {a.worker_image} cannot be read")
    starts = timeline([s["at"] for s in tables["scorecard_starts"] if s["kind"] == "start"],
                      [*labels, *((s["at"], s["image"]) for s in seen), *([panel] if panel else [])])
    since = next((s["at"] for s in tables["scorecard_starts"] if s["kind"] == "since"), None)
    rows, states = compute(tables, cfg, starts, since)
    pool, fresh = merge(rows, tables["scorecard_tasks"], history)
    looks = compare(pool, cfg, _order(starts), records, responses, os.environ.get(SKIP_ENV) != "0")
    rewrites, bad_rewrites = load_rewrites(Path(a.data_dir) / "inputs" / "rewrites")
    new_looks = [{k: v for k, v in c.items() if k not in ("state", "recorded")}
                 for c in looks if c["state"] == "judged" and not c["recorded"]]
    here = {"schema": SCHEMA, "at": round(panel[0], 3), "image": panel[1], "worker": worker} if panel else None
    workers: dict[str, set] = {}
    for s in [*seen, *([here] if here else [])]:
        workers.setdefault(names.get(s["image"], s["image"]), set()).add(s.get("worker") or "unknown")
    out = {"schema": SCHEMA, "mode": "write" if a.write else "dry_run", "investigation": a.investigation,
           "tasks": dict(sorted(states.items())), "warnings": warnings,
           "builds": {"starts": len(starts), "starts_without_image": sum(i is None for _, i in starts),
                      "panel_now": names.get(panel[1], panel[1]) if panel else None, "worker_now": worker,
                      "workers_seen": {b: sorted(w) for b, w in sorted(workers.items())}},
           **report(pool, cfg, starts, names, looks, changes),
           "rewrites": dict(rewritten(tables, rewrites, links=_shared_links(rewrites, tables, Path(a.data_dir) / "inputs")),
                            bad_lines=bad_rewrites),
           "history": {"rows": len(history), "append": len(fresh)},
           "verdicts": {"rows": len(records), "append": len(new_looks)},
           "unanswered_worse": unanswered_worse(looks, responses, names)}
    for w in warnings:
        sys.stderr.write(f"artex_distill: warning: {w}\n")
    if a.write:
        if here and here not in seen:
            _append_jsonl(folder / "build_starts.jsonl", [here])
        _append_jsonl(folder / "history.jsonl", fresh)
        _append_jsonl(folder / "verdicts.jsonl", new_looks)
    client, failed = make_client(), 0
    try:
        acts, state = plan(pool, cfg, client.export(a.investigation))
    except LociError as ex:
        sys.stderr.write(f"artex_distill: {ex}; no finding was planned or written\n")
        out["loci"], failed = "unreachable", 1
    else:
        c = Counter(x["do"] for x in acts)
        out["loci"] = {"plan": {k: c[k] for k in ("open", "supersede", "resolve", "reconcile")}, "measures": state}
        if a.write:
            out["loci"]["write"] = write(client, acts, cfg, a.investigation, names)
            failed = out["loci"]["write"]["failed"]
    if a.write and worse_verdicts(looks):
        out["worse_gaps"] = hold_gaps(client, looks, responses, names)
        failed += out["worse_gaps"]["failed"]
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 2 if a.write and failed else 0
