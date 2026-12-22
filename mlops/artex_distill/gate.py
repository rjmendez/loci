"""The vendored slate gate, pinned by sha256, and a single-goal wrapper around its real ``gate()``.

``gate_vendor/slate_gate.py`` is a byte-exact copy of the coordinator's zero-LLM slate gate
(``tmp/reflect/slate_gate.py``, the only copy before this). Labels come from its ``gate()``; spans are
hashed with its ``normalize_span`` / ``normalize_image``. The pin keeps a drifted copy from labelling
rows silently.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType

from .errors import ArtexDistillError

GATE_PATH = Path(__file__).resolve().parent / "gate_vendor" / "slate_gate.py"
SLATE_GATE_SHA256 = "cada3a0d70a1b37a59b0e047a80cd7f0a0a09dbce3d87b922e7320a330611cf6"
_MOD_NAME = "_artex_distill_slate_gate"


def gate_sha256() -> str:
    return hashlib.sha256(GATE_PATH.read_bytes()).hexdigest()


def load_gate() -> ModuleType:
    if _MOD_NAME in sys.modules:
        return sys.modules[_MOD_NAME]
    got = gate_sha256()
    if got != SLATE_GATE_SHA256:
        raise ArtexDistillError(f"vendored slate_gate.py sha256 {got[:12]} != pinned {SLATE_GATE_SHA256[:12]}")
    spec = importlib.util.spec_from_file_location(_MOD_NAME, GATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MOD_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def rule_id() -> str:
    return f"slate_gate@{SLATE_GATE_SHA256[:8]}"


def _slate_line(goal: dict) -> str:
    q = " ".join(str(goal.get("question") or "").split()).replace(" | Path:", " Path:")
    ck = goal.get("claim_key")
    head = f"[ck:{ck}] " if ck else ""
    criterion = goal.get("acceptance")
    if not load_gate().acceptance_id(criterion):
        criterion = "-"
    return f"G1 | {head}{q} | Path: {goal.get('anchor') or ''} | Acceptance: {criterion}\n"


def gate_single(goal: dict, findings: list[dict], repo_root: Path, work_parent: Path) -> dict:
    """Run the real ``gate()`` on a one-goal slate against ``findings``.

    Returns ``{"action": "pre_close", "finding_id": ...}`` or
    ``{"action": "submit_live", "reason": "no_anchor|no_eligible_match|acceptance_missing_or_changed|span_changed_or_unverifiable"}``.
    The slate and coverage files are temporary and removed on return.
    """
    g = load_gate()
    Path(work_parent).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_parent) as td:
        slate, cov = Path(td) / "slate.txt", Path(td) / "coverage.jsonl"
        slate.write_text(_slate_line(goal), encoding="utf-8", newline="\n")
        cov.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in findings),
                       encoding="utf-8", newline="\n")
        res = g.gate(slate, cov, repo_root)
    if len(res["covered"]) + len(res["live"]) != 1:
        raise ArtexDistillError(f"slate_gate returned {len(res['covered'])} covered + {len(res['live'])} live "
                                "for a one-goal slate")
    if res["covered"]:
        return {"action": "pre_close", "finding_id": res["covered"][0]["finding_id"]}
    return {"action": "submit_live", "reason": res["live"][0]["reason"]}


def observed_sha(repo_root: Path, path: str, rng: str) -> str | None:
    g = load_gate()
    if rng == "image":
        return g.normalize_image(Path(repo_root), path)
    return g.normalize_span(Path(repo_root), path, rng)
