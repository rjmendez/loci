"""Loci export bundle -> ``coverage.jsonl`` (slate_gate's coverage record contract).

Source: ``LociClient.export("bma360-firmware-coverage")``, never a local cache. Kept: findings with
``metadata.ingest_key`` that are not retracted and whose folded resolution is ``open``. Records with no
stamped claim (``claim_key`` / ``anchor`` null) and ``divergence`` gap records are not coverage claims
and are counted, not emitted. One line per (registry, claim_key, anchor, acceptance_id): eligible first, then newest.

``pre_close_eligible`` is forced false when the criterion ID is missing or invalid, span_shas is empty, the anchor was unverified, the join
was not unique, or the evidence was over-linked -- whatever the stored record says.

Output: ``<data-dir>/inputs/coverage.jsonl`` (LF, ``ensure_ascii=False``) and a hash-suffixed copy
``coverage_<sha8>.jsonl`` beside it, for presubmit and stage_inject staging.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Mapping

from .loci_write import _meta, fold

FIELDS = ("finding_id", "acceptance_id", "anchor", "claim", "claim_key", "pre_close_eligible", "span_shas", "commit", "repo",
          "subsystem", "artex_task", "artex_goal", "evidence_unlinked", "verdict")


def _acceptance_id(m: Mapping) -> str | None:
    value = m.get("acceptance_id")
    return value if isinstance(value, str) and re.fullmatch(r"v1:[0-9a-f]{64}", value) else None


def eligible(m: Mapping) -> bool:
    return (m.get("pre_close_eligible") is True and bool(m.get("span_shas"))
            and _acceptance_id(m) is not None
            and "anchor_unverified" not in (m.get("ineligible_reasons") or [])
            and m.get("join") == "unique" and not m.get("over_linked"))


def select(bundle: Mapping) -> tuple[list[dict], dict]:
    folded = fold(bundle)
    live = [f for f in folded.live() if _meta(f).get("ingest_key")]
    counts = {"findings": len(bundle.get("findings") or []), "ingest_live": len(live), "unstamped": 0,
              "divergence": 0}
    best: dict[tuple, tuple] = {}
    for f in live:
        m = _meta(f)
        if m.get("verdict_kind") == "divergence":
            counts["divergence"] += 1
            continue
        if not m.get("claim_key") or not m.get("anchor"):
            counts["unstamped"] += 1
            continue
        k = (m.get("registry"), m.get("claim_key"), m.get("anchor"), _acceptance_id(m))
        rank = (eligible(m), str(f.get("ts") or ""))
        if k not in best or rank > best[k][0]:
            best[k] = (rank, f)
    lines = []
    for (rank, f) in best.values():
        m = _meta(f)
        lines.append({"finding_id": str(f["id"]), "acceptance_id": _acceptance_id(m),
                      "anchor": m["anchor"], "claim": m.get("claim"),
                      "claim_key": m["claim_key"], "pre_close_eligible": rank[0],
                      "span_shas": m.get("span_shas") or [], "commit": m.get("commit"), "repo": m.get("repo"),
                      "subsystem": m.get("subsystem"), "artex_task": m.get("artex_task"),
                      "artex_goal": m.get("artex_goal"),
                      "evidence_unlinked": m.get("verdict_kind") == "evidence_unlinked",
                      "verdict": m.get("verdict") or ""})
    lines.sort(key=lambda r: (str(r["anchor"]), str(r["claim_key"]), r["finding_id"]))
    counts.update(emitted=len(lines), eligible=sum(r["pre_close_eligible"] for r in lines),
                  same_claim_dropped=len(live) - counts["unstamped"] - counts["divergence"] - len(lines))
    return lines, counts


def write(lines: list[dict], out: Path) -> tuple[str, Path]:
    """Write ``out`` and ``coverage_<sha8>.jsonl`` beside it; (sha256, copy path)."""
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines).encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    copy = out.parent / f"coverage_{sha[:8]}.jsonl"
    copy.write_bytes(data)
    return sha, copy
