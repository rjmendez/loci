"""Local Loci-side sources: slate registries, the coverage investigation export, the PM ledger
export and slate files. Files only -- no MCP, no network, no model.

Contracts (one JSON object per line):

* registry ``<name>-registry.jsonl``: ``{gid, claim_key, anchor, question, pre_close_eligible,
  span_shas:[[path, range, sha256]], commit, repo}`` (the coordinator's slate registry).
* coverage export (investigation ``bma360-firmware-coverage``): slate_gate's coverage record --
  ``{finding_id, anchor, claim, claim_key?, pre_close_eligible, span_shas, commit, repo,
  evidence_unlinked?, verdict?}``.
* ledger export (``bma360-coordination`` ledger): ``{ledger_id, author, decision_text, lane_kind?,
  action_class?, task_ids?, prior_decision_ids?, situation_text?, situation_author?, question?}``.
  ``author`` / ``situation_author`` are resolved through origin_map ``[authors]``.

Every file is copied into ``raw/`` and hashed. A line that is not a JSON object is counted (it is
a candidate excluded as ``coverage_bad_json`` / ``ledger_bad_json``) -- slate_gate.load_coverage
would drop it without a trace.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ArtexDistillError


@dataclass
class JsonlSource:
    name: str
    path: Path
    rows: list[dict] = field(default_factory=list)
    bad_lines: int = 0
    lines: int = 0
    sha256: str = ""


def read_jsonl_counted(path: Path, name: str) -> JsonlSource:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise ArtexDistillError(f"{name}: cannot read ({e.strerror or e})") from e
    src = JsonlSource(name=name, path=path, sha256=hashlib.sha256(raw).hexdigest())
    for line in raw.decode("utf-8", "replace").replace("\r\n", "\n").split("\n"):  # LF only, not U+2028
        if not line.strip():
            continue
        src.lines += 1
        try:
            obj = json.loads(line)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            src.rows.append(obj)
        else:
            src.bad_lines += 1
    return src


def registry_name(path: Path) -> str:
    stem = Path(path).stem
    return stem[: -len("-registry")] if stem.endswith("-registry") else stem


@dataclass
class LociSources:
    registries: list[JsonlSource] = field(default_factory=list)
    coverage: JsonlSource | None = None
    ledger: JsonlSource | None = None
    slates: list[tuple[str, Path, str]] = field(default_factory=list)   # (name, raw copy, sha256)


def load_sources(raw_dir: Path, registries: list[Path], coverage: Path | None, ledger: Path | None,
                 slates: list[Path]) -> LociSources:
    raw_dir = Path(raw_dir)
    (raw_dir / "registries").mkdir(parents=True, exist_ok=True)
    out = LociSources()
    for p in sorted(registries, key=lambda p: Path(p).name):
        dst = raw_dir / "registries" / Path(p).name
        shutil.copyfile(p, dst)
        out.registries.append(read_jsonl_counted(dst, registry_name(p)))
    if coverage is not None:
        dst = raw_dir / "loci_bma360-firmware-coverage.jsonl"
        shutil.copyfile(coverage, dst)
        out.coverage = read_jsonl_counted(dst, "bma360-firmware-coverage")
    if ledger is not None:
        dst = raw_dir / "loci_bma360-coordination.ledger.jsonl"
        shutil.copyfile(ledger, dst)
        out.ledger = read_jsonl_counted(dst, "bma360-coordination.ledger")
    if slates:
        (raw_dir / "slates").mkdir(exist_ok=True)
    for p in sorted(slates, key=lambda p: Path(p).name):
        dst = raw_dir / "slates" / Path(p).name
        shutil.copyfile(p, dst)
        out.slates.append((Path(p).name, dst, hashlib.sha256(dst.read_bytes()).hexdigest()))
    return out
