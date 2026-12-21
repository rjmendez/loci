"""Scorecard: did a change to ARTEX help or hurt? Counts from the ARTEX database, zero LLM.

Every measure is a ratio where lower is better, kept per finished task as (bad, of). A group of tasks is
always pooled (sum of bad / sum of of), never averaged.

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

Repeat work. An intent repeats an earlier one when, in the same task, that earlier intent serves a goal in
common, had finished before this one was created, produced a confirmed fact, and either
  (a) every source file this intent names was named by that earlier intent, or
  (b) this intent says so (re-read, re-verify, re-run ...).
(a) does not depend on wording: a planner told to stop writing "re-verify" would beat a word match without
doing less work, and many repeats never use such a word. (b) covers intents that name no source file, such
as work on one binary image. A retry of an intent that produced nothing is not a repeat.

Finished task: a finished status and no activity for ``settle_seconds``. ARTEX can delete a task, so each
finished one is appended once to ``<data-dir>/scorecard/history.jsonl`` (counts only) and is read from there
once the database no longer has it.

Build: the panel image running while the task ran. server_logs gives every panel start; the image of a start
comes from ``docker inspect`` of the running panel, remembered in ``build_starts.jsonl``, or from
``scorecard_builds.toml``. Two known images in one run is ``mixed``; a start of unknown image makes the task
``unattributed``. Neither is credited to a build.

Comparison: each build against the one before it, on attributed tasks of one kind. Under ``min_tasks`` tasks
or ``min_samples`` on either side the verdict is ``not_enough_data``. Otherwise a permutation test over whole
tasks, Holm-corrected across the measures, must reach ``alpha``; the rest is ``no_difference_shown``.

Loci (``--write``): at most one open finding per measure. The value is pooled over the last ``window_tasks``
finished tasks. It opens above the threshold, is superseded only when the window holds different tasks and
the value moved by ``material_change``, and is resolved ``fixed`` once the last ``resolve_after`` windows are
all at or under the threshold. A measure a person closed (wontfix, intentional) or retracted is never stored
again. A dry run, the default, writes nothing: no history, no remembered start, no Loci.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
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
from .ingest import _int
from .loci_write import LociClient, LociError, _meta, fold

INVESTIGATION = "artex-results"
SOURCE = "artex-scorecard-v1"
TAG = "scorecard-v1"
SCHEMA = "artex-scorecard/v1"          # bump when a measure changes meaning: old history rows are then ignored
TABLES = ("scorecard_tasks", "scorecard_nodes", "exploration_edges", "scorecard_tools", "scorecard_starts")
MEASURES = ("goals_not_met", "goals_weak_proof", "facts_unrecorded", "intents_repeat", "tool_errors",
            "prove_goal_refused", "planning_wait_refused", "llm_failed", "tokens_per_proven_goal", "guard_denied")
STRONG = ("verified", "negative")
REFUSING = {"prove_goal": "prove_goal_refused", "report_planning_wait": "planning_wait_refused"}
CLOSED = ("wontfix", "intentional")
NOTE = f"{TAG}: "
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
    c["min_tasks"] = _num(comp, "min_tasks", f"{w} [compare]", 2, whole=True)
    c["alpha"] = _num(comp, "alpha", f"{w} [compare]", 0, 1)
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


def task_kind(task: Mapping, goal_texts: Sequence[str]) -> str:
    """mode, what the most goals name (a binary image, a source file, neither), coverage run or not."""
    c = Counter("binary" if BINARY.search(t) else "source" if SOURCE_FILE.search(t) else "free" for t in goal_texts)
    top = c.most_common(2)
    about = "no-goals" if not top else top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "varied"
    mode = str(task.get("task_mode") or "")
    return ":".join([mode if TOOL_NAME.fullmatch(mode) else "other", about,
                     "coverage" if task.get("coverage_enabled") is True else "plain"])


def compute(tables: Mapping[str, list[Mapping]], cfg: Mapping, starts: Sequence[tuple[float, str | None]],
            log_since: float | None) -> tuple[list[dict], Counter]:
    """(one row per finished task, how many tasks are in each state). Counts only, no ARTEX text."""
    nodes: dict[int, list[Mapping]] = {}
    for n in tables["scorecard_nodes"]:
        nodes.setdefault(_int(n["exploration_id"]), []).append(n)
    kind_of = {_int(n["id"]): n["kind"] for n in tables["scorecard_nodes"]}
    outcome = {_int(n["id"]): n.get("outcome") for n in tables["scorecard_nodes"] if n["kind"] == "fact"}
    proven, yielded = set(), set()
    for e in tables["exploration_edges"]:
        s, d = _int(e["src_id"]), _int(e["dst_id"])
        if e["rel"] == "proves" and kind_of.get(d) == "goal" and outcome.get(s) in STRONG:
            proven.add(d)
        elif e["rel"] == "yields" and kind_of.get(s) == "intent" and d in outcome:
            yielded.add(s)
    tools: dict[int, list[Mapping]] = {}
    for r in tables["scorecard_tools"]:
        tools.setdefault(_int(r["exploration_id"]), []).append(r)

    rows, states = [], Counter()
    for t in tables["scorecard_tasks"]:
        if t.get("first_epoch") is None:
            states["never_ran"] += 1
            continue
        if t["status"] not in cfg["statuses"]:
            states["not_finished"] += 1
            continue
        end = max(t["last_epoch"], t.get("completed_epoch") or 0)
        if t["now_epoch"] - end < cfg["settle_seconds"]:
            states["settling"] += 1
            continue
        states["finished"] += 1
        mine = nodes.get(_int(t["exploration_id"]), [])
        goals = [n for n in mine if n["kind"] == "goal"]
        intents = [n for n in mine if n["kind"] == "intent"]
        facts = [n for n in mine if n["kind"] == "fact"]
        met = {_int(g["id"]) for g in goals if g["state"] == "met"}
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
        m = {"goals_not_met": [len(goals) - len(met), len(goals)],
             "goals_weak_proof": [len(met - proven), len(met)],
             "facts_unrecorded": [sum(f.get("provenance") != "recorded_activity" for f in facts), len(facts)],
             "intents_repeat": [len(repeats(intents, {_int(g["id"]) for g in goals}, yielded)), len(intents)],
             "tool_errors": [sum(e for e, _ in by_tool.values()), calls],
             **{name: list(by_tool.get(tool, [0, 0])) for tool, name in REFUSING.items()},
             "llm_failed": [_int(t["llm_failed"]), _int(t["llm_calls"])],
             "tokens_per_proven_goal": [_int(t["tokens"]), len(met & proven)],
             "guard_denied": [_int(t["denied"]), calls]}
        build_state, image = attribute(t["first_epoch"], end, starts, log_since)
        rows.append({"schema": SCHEMA, "task": _int(t["id"]), "created": _int(t["created_epoch"]),
                     "finished": round(end, 3), "status": t["status"],
                     "kind": task_kind(t, [g.get("title") or "" for g in goals]),
                     "build_state": build_state, "build": image,
                     "restarts": sum(t["first_epoch"] < s <= end for s, _ in starts), "m": m,
                     "tools": dict(sorted(by_tool.items())),
                     "refused": {tool: dict(sorted(c.items())) for tool, c in refused.items() if c}})
    return rows, states


# ------------------------------------------------------------------ files

def _read_jsonl(path: Path) -> tuple[list[dict], int]:
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except FileNotFoundError:
        return [], 0
    out, bad = [], 0
    for ln in lines:
        if ln.strip():
            try:
                row = json.loads(ln)
            except ValueError:
                row = None
            if isinstance(row, dict):
                out.append(row)
            else:
                bad += 1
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


def merge(rows: Sequence[dict], tasks: Sequence[Mapping], history: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """(every finished task in finish order, rows the history lacks).

    The database wins while it holds the task. The history is used for a task that is gone, archived or
    deleted (its activity may be purged), and for the build when its start is no longer known.
    """
    old: dict[tuple, dict] = {}
    for h in history:
        if h.get("schema") == SCHEMA:
            old.setdefault(_key(h), h)
    live = {(_int(t["id"]), _int(t["created_epoch"])): t for t in tasks}
    pool = [h for k, h in old.items() if k not in live or live[k].get("removed") is True]
    held = {_key(h) for h in pool}
    for r in rows:
        if _key(r) not in held:
            h = old.get(_key(r))
            if h and r["build_state"] == "unattributed" != h["build_state"]:
                r = dict(r, build_state=h["build_state"], build=h["build"])
            pool.append(r)
    return sorted(pool, key=lambda r: (r["finished"], r["task"])), [r for r in rows if _key(r) not in old]


# ------------------------------------------------------------------ aggregates and comparison

def samples(row: Mapping, measure: str) -> list[int]:
    if measure.startswith("tool_errors."):
        return row["tools"].get(measure.split(".", 1)[1], [0, 0])
    return row["m"][measure]


def pooled(pairs: Sequence[Sequence[int]]) -> tuple[int, int, float | None]:
    bad, of = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return bad, of, (round(bad / of, 4) if of else None)


def aggregate(rows: Sequence[Mapping]) -> dict:
    out = {"tasks": len(rows), "measures": {}}
    for m in MEASURES:
        bad, of, v = pooled([samples(r, m) for r in rows])
        out["measures"][m] = {"bad": bad, "of": of, "value": v}
    return out


def permutation_p(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> float:
    """Two-sided p for the difference of pooled ratios when whole tasks swap builds. Exact when small."""
    everyone, k = [*a, *b], len(a)
    bad, of = sum(p[0] for p in everyone), sum(p[1] for p in everyone)

    def gap(idx) -> float:
        x, n = sum(everyone[i][0] for i in idx), sum(everyone[i][1] for i in idx)
        return abs((bad - x) / (of - n) - x / n)
    seen = gap(range(k)) * (1 - 1e-9)           # a split equal to the real one must count despite rounding
    if math.comb(len(everyone), k) <= MAX_SPLITS:
        hits = [gap(c) >= seen for c in itertools.combinations(range(len(everyone)), k)]
        return sum(hits) / len(hits)
    rng = random.Random(0)
    return (1 + sum(gap(rng.sample(range(len(everyone)), k)) >= seen for _ in range(MAX_SPLITS))) / (1 + MAX_SPLITS)


def compare(rows: Sequence[Mapping], cfg: Mapping, order: Sequence[str]) -> list[dict]:
    """Each build against the previous one, per task kind. ``order``: images by first start."""
    ok = [r for r in rows if r["build_state"] == "attributed"]
    builds = [b for b in order if any(r["build"] == b for r in ok)]
    builds = sorted({r["build"] for r in ok} - set(builds)) + builds       # known from the history only: oldest
    out = []
    for old, new in zip(builds, builds[1:]):
        for kind in sorted({r["kind"] for r in ok if r["build"] in (old, new)}):
            side = [[r for r in ok if (r["build"], r["kind"]) == (b, kind)] for b in (old, new)]
            res, tested = {}, []
            for m in MEASURES:
                a, b = ([p for p in (samples(r, m) for r in s) if p[1]] for s in side)
                (_, na, va), (_, nb, vb) = pooled(a), pooled(b)
                res[m] = {"verdict": "not_enough_data", "tasks": [len(a), len(b)], "samples": [na, nb]}
                if min(len(a), len(b)) >= cfg["min_tasks"] and \
                        min(na, nb) >= cfg["measures"][m]["min_samples"]:
                    res[m].update(old=va, new=vb, p=round(permutation_p(a, b), 5), verdict="no_difference_shown")
                    tested.append(m)
            for rank, m in enumerate(sorted(tested, key=lambda m: res[m]["p"])):      # Holm: stop at the first miss
                if res[m]["p"] > cfg["alpha"] / (len(tested) - rank):
                    break
                res[m]["verdict"] = "helped" if res[m]["new"] < res[m]["old"] else "hurt"
            out.append({"kind": kind, "old": old, "new": new, "tasks": [len(s) for s in side], "measures": res})
    return out


# ------------------------------------------------------------------ Loci

def windows(rows: Sequence[Mapping], measure: str, cfg: Mapping, rule: Mapping) -> list[dict]:
    """The last ``resolve_after`` trailing windows, newest last. value None: not enough data."""
    have = [r for r in rows if samples(r, measure)[1]]
    out = []
    for end in range(max(1, len(have) - cfg["resolve_after"] + 1), len(have) + 1):
        w = have[max(0, end - cfg["window_tasks"]):end]
        bad, of, v = pooled([samples(r, measure) for r in w])
        if len(w) < cfg["window_min_tasks"] or of < rule["min_samples"]:
            v = None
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


def plan(rows: Sequence[Mapping], cfg: Mapping, bundle: Mapping) -> tuple[list[dict], dict[str, str]]:
    """(actions, what happens to each measure that is over its threshold or has an open finding)."""
    folded = fold(bundle)
    ours: dict[str, list[dict]] = {}
    for f in sorted(bundle.get("findings") or [], key=lambda f: str(f.get("ts") or "")):
        if TAG in (f.get("tags") or []) and _meta(f).get("measure"):
            ours.setdefault(_meta(f)["measure"], []).append(f)
    last_update = {str(u.get("finding_id")): u for u in bundle.get("finding_updates") or []
                   if u.get("record_type") == "resolution"}

    acts, state, known = [], {}, rules(rows, cfg)
    for m in sorted({*known, *ours}):
        found = [str(f["id"]) for f in ours.get(m, [])]
        live = [f for f in found if folded.is_open(f)]
        for f in live[:-1]:                     # a supersede cut short, or two runs at once
            acts.append({"do": "reconcile", "measure": m, "old": f, "new": live[-1]})
        if m not in known:
            if live:
                state[m] = "no_longer_measured"
            continue
        # fold() drops retracted findings
        removed = any(f not in folded.findings or folded.resolution[f] in CLOSED for f in found)
        rule, use = known[m], rows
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
        if len(ws) == cfg["resolve_after"] and all(
                w["value"] is not None and w["value"] <= rule["threshold"] for w in ws):
            state[m] = "resolve"
            acts.append({"do": "resolve", "measure": m, "rule": rule, "now": now, "old": live[-1]})
        elif removed:
            state[m] = "closed_by_a_person"
        elif over and now["tasks"] != was.get("tasks") and \
                abs(now["value"] - was["value"]) >= cfg["material_change"] * was["value"]:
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
    if a["old"]:
        args["derived_from"] = [a["old"]]
    return args


def write(client: LociClient, acts: Sequence[Mapping], cfg: Mapping, inv: str, names: Mapping[str, str]) -> dict:
    """Carry out the plan. One failed call does not block the other measures; the next run retries it."""
    done: Counter = Counter()
    for a in acts:
        try:
            if a["do"] == "reconcile":
                client.resolve(inv, a["old"], "superseded", a["new"])
            elif a["do"] == "resolve":
                client.resolve(inv, a["old"], "fixed", f"{NOTE}{a['now']['value']}, at or under "
                               f"{a['rule']['threshold']} for the last {cfg['resolve_after']} finished tasks")
            else:
                fid = client.store(**store_args(a, inv, names))
                if a["old"]:
                    client.resolve(inv, a["old"], "superseded", fid)
            done[a["do"]] += 1
        except LociError:
            done["failed"] += 1
    return {k: done[k] for k in ("open", "supersede", "resolve", "reconcile", "failed")}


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
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")


def report(pool: Sequence[Mapping], cfg: Mapping, starts: Sequence[tuple[float, str | None]],
           names: Mapping[str, str]) -> dict:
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
    order = list(dict.fromkeys(i for _, i in starts if i))
    return {"all": aggregate(pool), "kinds": dict(sorted(kinds.items())),
            "by_build": {b: dict(aggregate(rs), task_ids=[r["task"] for r in rs]) for b, rs in sorted(groups.items())},
            "tool_errors": {t: {"bad": b, "of": n, "value": v} for t, (b, n, v) in per_tool.items()},
            "refused": {tool: dict(sorted(c.items())) for tool, c in refused.items()}, "latest": latest,
            "compare": {"min_tasks": cfg["min_tasks"], "alpha": cfg["alpha"],
                        "results": [dict(c, old=name(c["old"]), new=name(c["new"]))
                                    for c in compare(pool, cfg, order)]}}


def run(a: argparse.Namespace, runner: Callable, make_client: Callable[[], LociClient]) -> int:
    cfg = load_config(a.config)
    labels, names = load_builds(a.builds)
    psql = psql_argv(a.distro, a.container)
    tables = {t: fetch(runner, psql, a.timeout, t)[0] for t in TABLES}
    folder = Path(a.data_dir) / "scorecard"
    seen, bad_starts = _read_jsonl(folder / "build_starts.jsonl")
    seen = [(float(s["at"]), _image(s["image"], "build_starts.jsonl")) for s in seen]
    panel = inspect_panel(runner, a.distro, a.panel_container, a.timeout)
    starts = timeline([s["at"] for s in tables["scorecard_starts"] if s["kind"] == "start"],
                      [*labels, *seen, *([panel] if panel else [])])
    since = next((s["at"] for s in tables["scorecard_starts"] if s["kind"] == "since"), None)
    rows, states = compute(tables, cfg, starts, since)
    history, bad_rows = _read_jsonl(folder / "history.jsonl")
    pool, fresh = merge(rows, tables["scorecard_tasks"], history)
    out = {"schema": SCHEMA, "mode": "write" if a.write else "dry_run", "investigation": a.investigation,
           "tasks": dict(sorted(states.items())),
           "builds": {"starts": len(starts), "starts_without_image": sum(i is None for _, i in starts),
                      "panel_now": names.get(panel[1], panel[1]) if panel else None},
           **report(pool, cfg, starts, names),
           "history": {"rows": len(history), "append": len(fresh), "bad_lines": bad_rows + bad_starts}}
    if a.write:
        if panel and not any(abs(at - panel[0]) < 1 and image == panel[1] for at, image in seen):
            _append_jsonl(folder / "build_starts.jsonl", [{"at": round(panel[0], 3), "image": panel[1]}])
        _append_jsonl(folder / "history.jsonl", fresh)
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
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 2 if a.write and failed else 0
