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
LABEL = re.compile(r"^(?:\[ck:[0-9a-fA-F]+\]\s*)?(?:([GFMBCV]\d{1,3}[a-z]?):\s+)?(?:\[ck:[0-9a-fA-F]+\]\s*)?")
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


class Links:
    """ARTEX goal -> the rewrite it is."""

    def __init__(self, rows: list[Rewrite]):
        self.by_key = {r.claim_key: r for r in rows if not r.duplicate}

    def of(self, node: int, text: str | None) -> Rewrite | None:
        """``text``: the goal as ARTEX has it. The original may ask the very same question, so only a goal created
        after it can be its rewrite."""
        text = " ".join((text or "").split())
        m = CK_MARKER.search(text)
        r = self.by_key.get(m.group(1).lower()) if m else None
        r = r or self.by_key.get(claim_key(MARK.split(LABEL.sub("", text, count=1), 1)[0]))
        return r if r and node > r.original else None
