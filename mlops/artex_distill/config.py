"""Load and hash the pipeline's TOML config.

Every decision that names a model, a worker, an enum value or a group lives here as data, never as a
code constant. A value may be written as the exact string or as ``sha256:<hex>`` of it, so a config
can name an ARTEX identifier without the identifier itself entering the repository.
"""
from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ArtexDistillError

CONFIG_DIR = Path(__file__).resolve().parent / "config"
CONFIG_NAMES = ("model_registry", "worker_map", "origin_map", "state_map", "decision_map",
                "slate_task_map", "splits")
MODEL_CLASSES = ("local_open_weight", "provider", "router_mixed")
ORIGIN_CLASSES = ("human", "provider", "unknown", "tool")
DECISIONS = ("approve", "deny", "pin", "revoke")
ROW_TYPES = ("goal_next_action", "coverage_triage", "operator_decision.intercept",
             "operator_decision.ledger")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def key_sha(k: str, where: str) -> str:
    """``sha256:<hex>`` -> hex; any other string -> sha256 of the string."""
    if not isinstance(k, str) or not k:
        raise ArtexDistillError(f"{where}: key must be a non-empty string, got {k!r}")
    if k.startswith("sha256:"):
        h = k[7:].lower()
        if not _HEX64.fullmatch(h):
            raise ArtexDistillError(f"{where}: {k[:20]}... is not sha256:<64 hex>")
        return h
    return sha256_hex(k)


@dataclass
class Config:
    models: dict[str, dict] = field(default_factory=dict)        # model sha256 -> entry
    workers: dict[str, str] = field(default_factory=dict)        # activity worker sha -> usage worker sha
    offset_min_s: float = 0.0          # step.ts - call.ts must lie in [offset_min_s, offset_max_s]
    offset_max_s: float = 1.0
    ok_statuses: tuple[str, ...] = ("ok",)
    origins: dict[str, str] = field(default_factory=dict)        # task_constraints.origin sha -> class
    authors: dict[str, str] = field(default_factory=dict)        # ledger author sha -> class
    state_met: frozenset = frozenset()
    state_not_met: frozenset = frozenset()
    intercept_status: dict[str, str] = field(default_factory=dict)
    pin_status: dict[str, str] = field(default_factory=dict)
    decision_source: dict[str, str] = field(default_factory=dict)   # sha -> "human" | other label
    pin_decided_from: dict[str, str] = field(default_factory=dict)
    registry_groups: dict[str, str] = field(default_factory=dict)
    seed: int = 0
    validation_frac: float = 0.15
    test_frac: float = 0.15
    force_test: tuple[str, ...] = ()
    min_test_rows: dict[str, int] = field(default_factory=dict)
    criteria: dict[str, Any] = field(default_factory=dict)
    sha256: dict[str, str] = field(default_factory=dict)


def _load(path: Path) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise ArtexDistillError(f"config {path.name}: cannot read ({e.strerror or e})") from e
    try:
        return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ArtexDistillError(f"config {path.name}: invalid TOML ({e})") from e


def _table(d: dict, key: str, where: str) -> dict:
    v = d.get(key, {})
    if not isinstance(v, dict):
        raise ArtexDistillError(f"{where}: [{key}] must be a table")
    return v


def _enum_map(d: dict, key: str, where: str, allowed: tuple[str, ...] | None) -> dict[str, str]:
    out = {}
    for k, v in _table(d, key, where).items():
        if not isinstance(v, str) or (allowed is not None and v not in allowed):
            raise ArtexDistillError(f"{where}: [{key}] value for {k!r} must be one of {allowed}, got {v!r}")
        out[key_sha(k, f"{where} [{key}]")] = v
    return out


def load_config(config_dir: Path = CONFIG_DIR) -> Config:
    config_dir = Path(config_dir)
    data, shas = {}, {}
    for name in CONFIG_NAMES:
        data[name], shas[name] = _load(config_dir / f"{name}.toml")
    c = Config(sha256=shas)

    reg = data["model_registry"].get("model", [])
    if not isinstance(reg, list):
        raise ArtexDistillError("model_registry.toml: [[model]] must be an array of tables")
    for n, e in enumerate(reg, start=1):
        where = f"model_registry.toml entry {n}"
        if not isinstance(e, dict) or ("model" in e) == ("model_sha256" in e):
            raise ArtexDistillError(f"{where}: give exactly one of model / model_sha256")
        h = key_sha(e["model"], where) if "model" in e else key_sha("sha256:" + str(e["model_sha256"]), where)
        if e.get("class") not in MODEL_CLASSES:
            raise ArtexDistillError(f"{where}: class must be one of {MODEL_CLASSES}, got {e.get('class')!r}")
        if not isinstance(e.get("evidence"), dict) or not e.get("attested_by"):
            raise ArtexDistillError(f"{where}: evidence (table) and attested_by are required")
        if h in c.models:
            raise ArtexDistillError(f"{where}: duplicate model entry")
        c.models[h] = {"class": e["class"], "evidence": e["evidence"], "attested_by": e["attested_by"]}

    wm = data["worker_map"]
    for k, v in _table(wm, "workers", "worker_map.toml").items():
        c.workers[key_sha(k, "worker_map.toml [workers]")] = key_sha(v, "worker_map.toml [workers]")
    att = _table(wm, "attribution", "worker_map.toml")
    c.offset_min_s = float(att.get("offset_min_seconds", 0.0))
    c.offset_max_s = float(att.get("offset_max_seconds", 1.0))
    c.ok_statuses = tuple(att.get("ok_statuses", ["ok"]))
    if not -60 <= c.offset_min_s < c.offset_max_s <= 60:
        raise ArtexDistillError("worker_map.toml: need -60 <= offset_min_seconds < offset_max_seconds <= 60")

    om = data["origin_map"]
    c.origins = _enum_map(om, "origins", "origin_map.toml", ORIGIN_CLASSES)
    c.authors = _enum_map(om, "authors", "origin_map.toml", ORIGIN_CLASSES)

    sm = data["state_map"]
    c.state_met = frozenset(sm.get("met", []))
    c.state_not_met = frozenset(sm.get("not_met", []))
    if c.state_met & c.state_not_met:
        raise ArtexDistillError("state_map.toml: a state is both met and not_met")

    dm = data["decision_map"]
    c.intercept_status = _enum_map(dm, "intercept_status", "decision_map.toml", DECISIONS)
    c.pin_status = _enum_map(dm, "pin_status", "decision_map.toml", DECISIONS)
    c.decision_source = _enum_map(dm, "decision_source", "decision_map.toml", None)
    c.pin_decided_from = _enum_map(dm, "pin_decided_from", "decision_map.toml", None)

    for k, v in _table(data["slate_task_map"], "registries", "slate_task_map.toml").items():
        if not isinstance(v, str) or not re.fullmatch(r"(task|ledger):\S+", v):
            raise ArtexDistillError(f"slate_task_map.toml: {k!r} must map to 'task:<id>', got {v!r}")
        c.registry_groups[k] = v

    sp = data["splits"]
    try:
        c.seed = int(sp["seed"])
        c.validation_frac = float(sp.get("validation", 0.15))
        c.test_frac = float(sp.get("test", 0.15))
    except (KeyError, TypeError, ValueError) as e:
        raise ArtexDistillError(f"splits.toml: seed (int), validation, test (float) required ({e})") from e
    c.force_test = tuple(sp.get("force_test", []))
    c.min_test_rows = {k: int(v) for k, v in _table(sp, "min_test_rows", "splits.toml").items()}
    unknown = sorted(set(c.min_test_rows) - set(ROW_TYPES))
    if unknown:
        raise ArtexDistillError(f"splits.toml: [min_test_rows] names unknown row types {unknown}")
    c.criteria = dict(_table(sp, "criteria", "splits.toml"))
    return c
