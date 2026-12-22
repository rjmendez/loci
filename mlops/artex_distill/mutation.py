"""Mutation eval: does a triage model rely on the hash evidence, or on memorising the task?

For every ``coverage_triage`` row the real gate pre-closes, each mutation below is applied to a copy
of the cited files (``eval/mutation_trees/<case>/``) or to the goal / finding record, and the real
``slate_gate.gate()`` is run again. Negatives must come back ``submit_live``; positive twins must stay
``pre_close``. Any disagreement means the gate itself is broken: ``gate_selfcheck_failed``.
"""
from __future__ import annotations

import copy
import hashlib
import shutil
from pathlib import Path

from . import gate as G
from .anchors import repo_file
from .errors import ArtexDistillError
from .rows_triage import GateCase, acceptance_matches, build_input

NEGATIVE = ("byte_flip_in_span", "acceptance_changed", "anchor_rename", "claim_key_change", "eligible_false", "spans_empty")
POSITIVE = ("trailing_ws_added", "crlf_converted", "untouched")
_WS = b" \t\r\n\f\v"


def _line_bounds(data: bytes, line_no: int) -> tuple[int, int] | None:
    """[start, end) of 1-based line ``line_no`` (end excludes the newline)."""
    start = 0
    for _ in range(line_no - 1):
        nl = data.find(b"\n", start)
        if nl < 0:
            return None
        start = nl + 1
    end = data.find(b"\n", start)
    return start, (len(data) if end < 0 else end)


def flip_byte(data: bytes, rng: str) -> bytes | None:
    """``image``: byte 0 XOR 0x01. Text: first non-whitespace byte of the span's start line (or of
    the first non-blank line in the span) -> ``x``, or ``y`` if it was ``x``."""
    if rng == "image":
        return bytes([data[0] ^ 0x01]) + data[1:] if data else None
    a, _, b = rng.partition("-")
    first, last = int(a), int(b or a)
    for ln in range(first, last + 1):
        bounds = _line_bounds(data, ln)
        if bounds is None:
            return None
        for i in range(*bounds):
            if data[i] not in _WS:
                new = b"y" if data[i:i + 1] == b"x" else b"x"
                return data[:i] + new + data[i + 1:]
    return None


def add_trailing_ws(data: bytes, rng: str) -> bytes | None:
    bounds = _line_bounds(data, int(rng.partition("-")[0]))
    return None if bounds is None else data[:bounds[1]] + b"  \t" + data[bounds[1]:]


def to_crlf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def _bump_hex(ck: str) -> str:
    return ck[:-1] + format((int(ck[-1], 16) + 1) % 16, "x")


def _copy_tree(case: GateCase, repo_root: Path, tree: Path) -> None:
    paths = {case.anchor.file} | {s[0] for s in case.finding.get("span_shas") or [] if isinstance(s, list) and s}
    for rel in sorted(paths):
        src = repo_file(repo_root, rel)
        if src is not None:
            dst = tree / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def build(cases: list[GateCase], repo_root: Path, eval_dir: Path, split_of: dict[str, str],
          tree_tag: str) -> tuple[list[dict], dict]:
    """Cases for every pre_close row in ``cases`` (callers pass only those). Raises on self-check failure."""
    out: list[dict] = []
    by_kind: dict[str, int] = {}
    skipped: dict[str, int] = {}
    trees = eval_dir / "mutation_trees"
    work = eval_dir / ".gate_work"
    for case in cases:
        spans = [s for s in case.finding.get("span_shas") or [] if isinstance(s, list) and len(s) >= 3]
        first = spans[0] if spans else None
        is_image = bool(first) and first[1] == "image"
        for kind in NEGATIVE + POSITIVE:
            goal, finding = copy.deepcopy(case.goal), copy.deepcopy(case.finding)
            anchor_text, finding_anchor = case.anchor.text, case.anchor.text
            case_id = f"{hashlib.sha256(case.row_id.encode()).hexdigest()[:10]}_{kind}"
            tree = trees / case_id
            tree.mkdir(parents=True)
            _copy_tree(case, repo_root, tree)
            skip = None
            if kind in ("byte_flip_in_span", "trailing_ws_added", "crlf_converted"):
                if first is None:
                    skip = "no_span"
                elif kind != "byte_flip_in_span" and is_image:
                    skip = "image_span"
                else:
                    f = tree / first[0]
                    data = f.read_bytes()
                    new = (flip_byte(data, str(first[1])) if kind == "byte_flip_in_span"
                           else add_trailing_ws(data, str(first[1])) if kind == "trailing_ws_added"
                           else to_crlf(data))
                    if new is None:
                        skip = "blank_span"
                    else:
                        f.write_bytes(new)
            elif kind == "anchor_rename":
                goal["anchor"] = f"{goal['anchor']}_renamed"
                anchor_text = f"{anchor_text}_renamed"
            elif kind == "claim_key_change":
                if not goal.get("claim_key"):
                    skip = "no_claim_key"
                else:
                    goal["claim_key"] = _bump_hex(str(goal["claim_key"]).lower())
            elif kind == "acceptance_changed":
                goal["acceptance"] += " Require separate confirmation."
            elif kind == "eligible_false":
                finding["pre_close_eligible"] = False
            elif kind == "spans_empty":
                finding["span_shas"] = []
            if skip:
                shutil.rmtree(tree)
                skipped[skip] = skipped.get(skip, 0) + 1
                continue
            expected = "submit_live" if kind in NEGATIVE else "pre_close"
            got = G.gate_single(goal, [finding], tree, work)
            if got["action"] != expected:
                raise ArtexDistillError(f"gate_selfcheck_failed: {kind} case {case_id} gave {got['action']}, "
                                        f"expected {expected}")
            ck = goal.get("claim_key")
            meta = {"acceptance_matches": acceptance_matches(goal, finding),
                    "finding_id": finding["finding_id"], "anchor": finding_anchor,
                    "claim_key": case.finding.get("claim_key") and str(case.finding["claim_key"]).lower(),
                    "pre_close_eligible": finding.get("pre_close_eligible") is True,
                    "evidence_unlinked": finding.get("evidence_unlinked") is True}
            inp, _, _ = build_input(anchor_text, ck and str(ck).lower(), meta, finding.get("span_shas"), tree,
                                    case.anchor, case.source_ref, tree_tag)
            out.append({"schema": "artex-distill/v1", "row_type": "mutation_eval", "case_id": case_id,
                        "kind": kind, "polarity": "negative" if kind in NEGATIVE else "positive",
                        "source_row_id": case.row_id, "group_id": case.group_id,
                        "split": split_of.get(case.row_id), "input": inp, "expected": {"action": expected},
                        "gate": got})
            by_kind[kind] = by_kind.get(kind, 0) + 1
    if work.exists():
        shutil.rmtree(work)
    return out, {"cases": len(out), "by_kind": dict(sorted(by_kind.items())),
                 "skipped": dict(sorted(skipped.items())), "gate_selfcheck": "pass"}
