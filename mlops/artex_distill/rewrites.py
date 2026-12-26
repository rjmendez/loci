"""Narrow goals a person or a Claude session wrote for a goal that was not ready. Read from ``<data-dir>/inputs/rewrites``.

One JSON object per line of any ``*.jsonl`` file there:

  {"original": 851, "question": "...", "path": "file:symbol", "acceptance": "... Negative: ...", "note": "..."}

``original`` is the ARTEX goal node id of the goal it replaces a part of; ``note`` is free text for the reader. The claim
key of the question (the ``[ck:...]`` of its slate line) is the link: a later ARTEX goal that carries the key, or asks the
same sentence, is this rewrite, so recall, next-slate and the scorecard can tell what it came from. That needs one
question per rewrite: a question written twice links to neither and is returned.

A proposal is a rewrite that nobody has accepted: ``<data-dir>/proposed/rewrites/<draft>.jsonl``, at most
``MAX_PROPOSED`` lines, each with ``proposed_by``, answering the requests of next-slate draft ``<draft>``. Nothing
reads it but ``check_proposed`` and ``accept``; ``accept`` copies the lines a person names, and only those that pass,
to ``<data-dir>/inputs/rewrites/<draft>.jsonl`` with ``accepted_by``.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .errors import ArtexDistillError
from .gate import load_gate

# the goal numbers the slates used; any other "XYZ3:" is a subject ("DSP3: ...") and stays in the question
# "G3: ..." as ARTEX wrote goals, "G3 | ..." as a slate line reads
LABEL = re.compile(r"^(?:\[ck:[0-9a-fA-F]+\]\s*)?(?:([GFMBCV]\d{1,3}[a-z]?)(?::\s+|\s*\|\s*))?(?:\[ck:[0-9a-fA-F]+\]\s*)?")
MARK = re.compile(r"\s*(?:\|\s*)?\b(Path|Source|Acceptance):\s*")
DRAFT_NAME = re.compile(r"\d{8}_[0-9a-f]{8}(?:-\d+)?")        # a folder next-slate wrote
MAX_PROPOSED = 10


@dataclass(frozen=True)
class Rewrite:
    original: int
    question: str
    path: str
    acceptance: str
    duplicate: bool = False

    @property
    def claim_key(self) -> str:
        return claim_key(self.question)


def claim_key(question: str) -> str:
    return hashlib.sha256(load_gate().normalize_claim(question).encode("utf-8")).hexdigest()[:8]


def _row(line: str) -> Rewrite | None:
    try:
        r = json.loads(line)
        ok = type(r["original"]) is int and all(isinstance(r.get(k, ""), str) for k in ("path", "acceptance")) \
            and isinstance(r["question"], str) and r["question"].strip()
        return Rewrite(r["original"], *(" ".join(r.get(k, "").split()) for k in ("question", "path", "acceptance"))) \
            if ok else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def load(folder: Path | None) -> tuple[list[Rewrite], int]:
    """(rewrites in file and line order, lines that are none). A bad line is counted, never a reason to stop: the
    same folder is read by the unattended pass."""
    rows, bad = [], 0
    for p in sorted(Path(folder).glob("*.jsonl")) if folder else ():
        try:
            lines = p.read_text(encoding="utf-8").split("\n")
        except (OSError, UnicodeDecodeError):
            bad += 1
            continue
        got = [_row(ln) for ln in lines if ln.strip()]
        bad += got.count(None)
        rows += [r for r in got if r]
    rows = list(dict.fromkeys(rows))                            # one line copied into two files is one rewrite
    twice = Counter(r.claim_key for r in rows)
    return [Rewrite(r.original, r.question, r.path, r.acceptance, twice[r.claim_key] > 1) for r in rows], bad


def problems(row: Rewrite, staged=None) -> list[tuple[str, str]]:
    """Why a rewrite cannot be taken, [(code, why)]; empty when it can. The one rule next-slate, recall and the
    scorecard all use: the readiness check on exactly what would be rendered, one question per rewrite, plain text."""
    from . import readiness
    from .next_slate import ACCEPTANCE_CHARS, ANCHOR_CHARS, QUESTION_CHARS, clean, split_goal     # no import cycle
    q, path, acc = (clean(x, 10 ** 6) for x in (row.question, row.path, row.acceptance))
    said = split_goal(f"{q} Path: {path} Acceptance: {acc}")
    out = readiness.assess(said["question"], said["anchor"], said["acceptance"], staged)
    if row.duplicate:
        out.append(("duplicate_question", "two rewrites ask this question: name the file or the symbol in it"))
    if (said["label"], said["question"], said["place"], said["acceptance"]) != \
            ("", row.question, row.path.rstrip(" ."), row.acceptance) or \
            max(len(q) - QUESTION_CHARS, len(path) - ANCHOR_CHARS, len(acc) - ACCEPTANCE_CHARS) > 0:
        out.append(("not_plain_text", "it holds a marker, a secret, an invisible character or too much text"))
    return out


CONFLICT = "\0several places"
AMBIGUOUS = "\0two authored lines differ"
# a claim marker counts only where a slate line puts it: before or right after the goal label, never in the prose
STRUCTURAL_CK = re.compile(r"^(?:\[ck:([0-9a-fA-F]{6,})\]\s*)?(?:[GFMBCV]\d{1,3}[a-z]?(?::\s+|\s*\|\s*))?"
                           r"(?:\[ck:([0-9a-fA-F]{6,})\])?")


def fields(text: str) -> list[tuple[str, str]]:
    """[(Path|Source|Acceptance, value)] as next-slate's ``split_goal`` reads them: Acceptance is the last field,
    so a "Source:" inside it is its own text."""
    t = " ".join(text.split())
    marks = []
    for m in MARK.finditer(t):
        marks.append(m)
        if m.group(1) == "Acceptance":
            break
    return [(m.group(1), t[m.end():nxt.start() if nxt else len(t)].strip())
            for m, nxt in zip(marks, marks[1:] + [None])]


def stated_place(text: str) -> str:
    """The one place the ``Path:`` and ``Source:`` fields of a goal text name; '' when none, CONFLICT when they
    name more than one."""
    places = {value.rstrip(" .") for name, value in fields(text) if name in ("Path", "Source")} - {""}
    return "" if not places else places.pop() if len(places) == 1 else CONFLICT


def structural_key(text: str) -> str | None:
    """The claim key at the label position; CONFLICT when the two places there hold different keys."""
    m = STRUCTURAL_CK.match(" ".join(text.split()))
    keys = {k.lower() for k in (m.group(1), m.group(2)) if k}
    return None if not keys else keys.pop() if len(keys) == 1 else CONFLICT


def load_staged(folder: Path | None) -> dict[str, frozenset]:
    """lane -> the files its staging manifest lists, from ``<folder>/<lane>.jsonl``. next-slate, recall and the
    scorecard all read ``<data-dir>/inputs/staging``, so a rewrite is taken or returned alike in all three."""
    from . import staging
    if not folder or not Path(folder).is_dir():
        return {}
    return {p.stem: frozenset(staging.load(p)) for p in sorted(Path(folder).glob("*.jsonl"))}


# ------------------------------------------------------------------ proposals

@dataclass(frozen=True)
class Checked:
    """One line of a proposal file."""
    line: int                  # its number in the file, from 1
    row: Rewrite | None        # None: the line is no rewrite
    raw: dict
    lane: str
    codes: tuple               # why it is refused; empty when it may be accepted


def draft_dir(data_dir: Path, draft: str) -> Path:
    folder = Path(data_dir) / "next_slate" / draft
    if not DRAFT_NAME.fullmatch(draft) or not (folder / "manifest.json").is_file():
        raise ArtexDistillError("no such next-slate draft: give the folder name under <data-dir>/next_slate")
    return folder


def proposal_path(data_dir: Path, draft: str) -> Path:
    return Path(data_dir) / "proposed" / "rewrites" / f"{draft}.jsonl"


def proposal_lines(data_dir: Path, draft: str) -> list[tuple[int, str]]:
    """[(line number, text)] of the non-blank lines; [] when there is no proposal file."""
    path = proposal_path(data_dir, draft)
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise ArtexDistillError(f"proposals {path.name}: cannot read ({type(e).__name__})") from e
    got = [(n, ln) for n, ln in enumerate(lines, start=1) if ln.strip()]
    if len(got) > MAX_PROPOSED:
        raise ArtexDistillError(f"proposals {path.name}: {len(got)} lines, at most {MAX_PROPOSED}")
    return got


def _requested(folder: Path) -> dict[int, str]:
    """goal node id -> lane, for every goal a request of the draft asks to have rewritten."""
    out: dict[int, str] = {}
    try:
        for line in (folder / "rewrite.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                for i in (r["original"], *r["attempts"], *(x["original"] for x in r["returned"])):
                    out[i] = r["lane"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ArtexDistillError(f"draft {folder.name}: cannot read rewrite.jsonl ({type(e).__name__})") from e
    return out


def _said(r: Rewrite) -> tuple:
    return r.original, r.question, r.path, r.acceptance


def check_proposed(data_dir: Path, draft: str) -> list[Checked]:
    """Every proposed line with the reasons it is refused: the checks an accepted rewrite meets later
    (``problems`` and ``readiness.assess`` against its lane's staging manifest), and a lane with no manifest is
    refused outright."""
    from . import readiness
    lanes = _requested(draft_dir(data_dir, draft))
    lines = [(n, _row(text), text) for n, text in proposal_lines(data_dir, draft)]
    staged = load_staged(Path(data_dir) / "inputs" / "staging")
    taken = load(Path(data_dir) / "inputs" / "rewrites")[0]
    # one question per rewrite, over the accepted ones and the proposed ones; a copy of a line is that line
    asked = Counter(claim_key(q) for _, q, _, _ in {_said(r) for r in [*taken, *(r for _, r, _ in lines if r)]})
    out = []
    for n, row, text in lines:
        if row is None:
            out.append(Checked(n, None, {}, "", ("bad_line",)))
            continue
        raw = json.loads(text)
        lane, codes = lanes.get(row.original), []
        by = raw.get("proposed_by")
        if not (isinstance(by, str) and by.strip()):
            codes.append("no_proposed_by")
        if lane is None:
            codes.append("not_requested")
        else:
            files = staged.get(lane)
            if files is None:
                codes.append("no_staging_manifest")
            codes += [c for c, _ in problems(replace(row, duplicate=asked[row.claim_key] > 1), files)]
            codes += [c for c, _ in readiness.assess(row.question, row.path, row.acceptance, files)]
        out.append(Checked(n, row, raw, lane or "", tuple(dict.fromkeys(codes))))
    return out


def accept(data_dir: Path, draft: str, numbers, by: str) -> list[dict]:
    """Check again, then copy the named lines that pass to ``inputs/rewrites/<draft>.jsonl``. One result per line
    named. A line already there is not written twice; a refused one is never written."""
    from .next_slate import clean                              # no import cycle
    from .scorecard import _append_jsonl
    by = clean(by, 100)
    if not by:
        raise ArtexDistillError("rewrites accept: --by NAME says who accepted")
    checked = {c.line: c for c in check_proposed(data_dir, draft)}
    if not checked:
        raise ArtexDistillError(f"rewrites accept: draft {draft} has no proposals")
    target = Path(data_dir) / "inputs" / "rewrites" / f"{draft}.jsonl"
    have = {_said(r) for r in map(_row, target.read_text(encoding="utf-8").split("\n") if target.is_file() else ()) if r}
    new, out = [], []
    for n in dict.fromkeys(numbers):
        c = checked.get(n)
        codes = ("no_such_line",) if c is None else c.codes
        out.append({"line": n, "accepted": not codes, "problems": list(codes)})
        if codes or _said(c.row) in have:
            continue
        have.add(_said(c.row))
        note = c.raw.get("note")
        new.append({"original": c.row.original, "question": c.row.question, "path": c.row.path,
                    "acceptance": c.row.acceptance, "proposed_by": clean(c.raw["proposed_by"], 100), "accepted_by": by,
                    **({"note": clean(note, 1000)} if isinstance(note, str) else {})})
    _append_jsonl(target, new)
    return out


class Links:
    """ARTEX goal -> the rewrite it is. A goal links only when every one of these holds; anything else is no link,
    and next-slate lists a goal with the same question for a person (CHECK FIRST):

    - the rewrite can be taken (``problems``, with its lane's staging manifest);
    - the original and the goal are both known, in the same lane, and the goal was created after the original;
    - the goal's claim marker sits where a slate line puts it, or its question is the rewrite's;
    - the goal names no place but the rewrite's (its ``Path:``, its ``Source:`` and its authored anchor), and its
      authored anchor is not ambiguous.

    next-slate, recall and the scorecard build it alike (``next_slate.shared_links``)."""

    def __init__(self, rows: list[Rewrite], lane_of=None, staged: dict | None = None, authored=None):
        """``lane_of``: goal node id -> lane, or None when it is no known goal. ``staged``: lane -> staged files.
        ``authored``: (lane, goal text) -> the place its authored slate line gives, '' for none, AMBIGUOUS."""
        self.by_key = {r.claim_key: r for r in rows if not r.duplicate}
        self.lane_of = lane_of or (lambda node: None)
        self.staged = staged or {}
        self.authored = authored or (lambda lane, text: "")
        self._taken: dict[int, bool] = {}

    def taken(self, r: Rewrite) -> bool:
        if id(r) not in self._taken:
            lane = self.lane_of(r.original)
            self._taken[id(r)] = lane is not None and self.by_key.get(r.claim_key) is r and \
                not problems(r, self.staged.get(lane))
        return self._taken[id(r)]

    def of(self, node: int, text: str | None) -> Rewrite | None:
        text = " ".join((text or "").split())
        k = structural_key(text)
        if k == CONFLICT:
            return None
        r = self.by_key.get(k) if k else None
        r = r or self.by_key.get(claim_key(MARK.split(LABEL.sub("", text, count=1), 1)[0]))
        if not r or node <= r.original or not self.taken(r):
            return None
        lane = self.lane_of(node)
        if lane is None or lane != self.lane_of(r.original):
            return None
        place = self.authored(lane, text)         # AMBIGUOUS is a place no rewrite has: refused below
        named = {stated_place(text), stated_place(f"Path: {place}")} - {""}
        return r if named <= {stated_place(f"Path: {r.path}")} else None


def lanes_by_node(nodes, tasks, task_lane) -> dict:
    """goal node id -> lane, the way next-slate assigns them: a task in no lane is a lane of its own. Only goals: an
    intent or a fact is never the original of a rewrite."""
    task_of = {t["exploration_id"]: t["id"] for t in tasks}
    return {n["id"]: task_lane.get(task_of[n["exploration_id"]], f"task-{task_of[n['exploration_id']]}")
            for n in nodes if n.get("exploration_id") in task_of and n.get("kind") == "goal"}
