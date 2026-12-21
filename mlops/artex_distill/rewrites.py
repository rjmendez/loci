"""Narrow goals a person or a Claude session wrote for a goal that was not ready. Read from ``<data-dir>/inputs/rewrites``.

One JSON object per line of any ``*.jsonl`` file there:

  {"original": 851, "question": "...", "path": "file:symbol", "acceptance": "... Negative: ...", "note": "..."}

``original`` is the ARTEX goal node id of the goal it replaces a part of; ``note`` is free text for the reader. The claim
key of the question (the ``[ck:...]`` of its slate line) is the link: a later ARTEX goal that carries the key, or asks the
same sentence, is this rewrite, so recall, next-slate and the scorecard can tell what it came from. That needs one
question per rewrite: a question written twice links to neither and is returned.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .anchors import CK_MARKER
from .gate import load_gate

# the goal numbers the slates used; any other "XYZ3:" is a subject ("DSP3: ...") and stays in the question
# "G3: ..." as ARTEX wrote goals, "G3 | ..." as a slate line reads
LABEL = re.compile(r"^(?:\[ck:[0-9a-fA-F]+\]\s*)?(?:([GFMBCV]\d{1,3}[a-z]?)(?::\s+|\s*\|\s*))?(?:\[ck:[0-9a-fA-F]+\]\s*)?")
MARK = re.compile(r"\s*(?:\|\s*)?\b(Path|Source|Acceptance):\s*")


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


def stated_place(text: str) -> str:
    """The place the ``Path:`` (or ``Source:``) of a goal text names, or ''."""
    parts = MARK.split(" ".join(text.split()))
    for name, value in zip(parts[1::2], parts[2::2]):
        if name in ("Path", "Source"):
            return value.strip().rstrip(" .")
    return ""


class Links:
    """ARTEX goal -> the rewrite it is. Only a rewrite that can be taken (``problems``) links, and only to a goal
    created after its original, in the same lane, that names no other place. Anything else is no link: next-slate then
    compares the goals as it compares any two, and lists a likely match for a person."""

    def __init__(self, rows: list[Rewrite], lane_of=None):
        """``lane_of``: node id -> lane, or None when it is not known."""
        self.by_key = {r.claim_key: r for r in rows if not problems(r)}
        self.lane_of = lane_of or (lambda node: None)

    def of(self, node: int, text: str | None) -> Rewrite | None:
        text = " ".join((text or "").split())
        m = CK_MARKER.search(text)
        r = self.by_key.get(m.group(1).lower()) if m else None
        r = r or self.by_key.get(claim_key(MARK.split(LABEL.sub("", text, count=1), 1)[0]))
        if not r or node <= r.original:
            return None
        lanes = self.lane_of(node), self.lane_of(r.original)
        if None not in lanes and lanes[0] != lanes[1]:
            return None
        named = stated_place(text)
        return None if named and named != stated_place(f"Path: {r.path}") else r


def lanes_by_node(nodes, tasks, task_lane) -> dict:
    """node id -> lane, the way next-slate assigns them: a task in no lane is a lane of its own."""
    task_of = {t["exploration_id"]: t["id"] for t in tasks}
    return {n["id"]: task_lane.get(task_of[n["exploration_id"]], f"task-{task_of[n['exploration_id']]}")
            for n in nodes if n.get("exploration_id") in task_of}
