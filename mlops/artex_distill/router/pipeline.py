"""The router run: sources -> dataset -> split -> policy -> snapshot -> OPE -> report -> manifest.

Writes only under ``<data-dir>/runs/<run>/router/``. The manifest holds counts, sha256 values and
exclusion reasons; never row content.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from ..config import CONFIG_DIR, load_config
from ..errors import ArtexDistillError
from ..extract_artex import Runner
from ..provenance import parse_ts
from ..rows_common import dumps
from . import dataset as DS
from . import ope, policy, report
from . import sources as SRC
from .sources import Connector, load_sources, raw_hashes, spendlogs, spendlogs_crosscheck

_RUN_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")
N_BOOT = 1000


@dataclass
class RouterInputs:
    ledger: Path
    shadows: list[Path] = field(default_factory=list)
    governor: Path | None = None
    coverage: Path | None = None
    pinned: Path | None = None
    caps_json: Path | None = None
    ledger_max_rotations: int = 5


def _write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def run_router(data_dir: Path, run_id: str | None, inputs: RouterInputs, runner: Runner, *,
               config_dir: Path = CONFIG_DIR, psql: Sequence[str] | None = None, timeout_s: float = 120.0,
               split_at: str | None = None, holdout_frac: float = 0.3, replay: bool = False,
               spendlogs_env: str | None = None, connector: Connector | None = None,
               collapse_workers: bool = False, n_boot: int = N_BOOT, now: datetime | None = None
               ) -> tuple[dict, Path]:
    cfg = load_config(config_dir)
    caps = policy.load_caps(inputs.caps_json)
    if not 0.0 < holdout_frac < 1.0:
        raise ArtexDistillError("--holdout-frac must lie in (0, 1)")
    split_ts = parse_ts(split_at) if split_at else None
    runs = Path(data_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    if run_id is not None and not _RUN_ID.fullmatch(run_id):
        raise ArtexDistillError("run id must match [A-Za-z0-9_.-]{1,80}")
    base = runs / (run_id if run_id is not None else f".staging-router-{stamp}-{os.getpid()}")
    out = base / "router"
    if out.exists():
        raise ArtexDistillError(f"run dir already exists: runs/{base.name}/router")
    out.mkdir(parents=True)
    raw = out / "raw"

    src = load_sources(raw, runner, psql, timeout_s, ledger=inputs.ledger, shadows=inputs.shadows,
                       governor=inputs.governor, coverage=inputs.coverage,
                       ledger_max_rotations=inputs.ledger_max_rotations)
    pinned = Path(inputs.pinned) if inputs.pinned and Path(inputs.pinned).is_dir() else None
    ds = DS.build(src, cfg, pinned, collapse_workers=collapse_workers)
    (out / "dataset.jsonl").write_bytes("".join(dumps(r) + "\n" for r in ds.rows).encode("utf-8"))
    _write_json(out / "join_report.json", ds.report)

    train, ev, split_used = ope.temporal_split(ds.rows, split_ts, holdout_frac)
    pol = policy.fit(train, ev, ds.universe)
    snap = policy.freeze(caps, pol.mapping)
    snap_name = f"policy_snapshot_{snap['sha256'][:8]}.json"
    snap_path = out / snap_name
    body = json.dumps(snap, indent=2, sort_keys=True) + "\n"
    if snap_path.exists() and snap_path.read_text(encoding="utf-8") != body:
        raise ArtexDistillError(f"{snap_name} exists with other content; never overwritten")
    snap_path.write_text(body, encoding="utf-8", newline="\n")
    policy.verify_snapshot(json.loads(snap_path.read_text(encoding="utf-8")), caps)
    _write_json(out / "policy_table.json", pol.table())

    ev_report = report.evaluate(pol, train, ev, cfg.seed, n_boot)
    t2, e2 = ope.task_split(ds.rows, cfg.seed, holdout_frac)
    pol2 = policy.fit(t2, e2, ds.universe)
    rep2 = report.evaluate(pol2, t2, e2, cfg.seed, 0)
    ev_report.update({
        "schema": "artex-router-eval/v1",
        "join": {k: ds.report[k] for k in ("candidates", "context", "ledger", "governor", "steps", "goal_link")},
        "accounting": ds.report["accounting"],
        "split": {"kind": "temporal", "split_at": split_used, "holdout_frac": holdout_frac,
                  "train": len(train), "eval": len(ev)},
        "secondary_split": {"kind": "group_by_task", "train": len(t2), "eval": len(e2),
                            "claims": sorted(c["cell"] for c in rep2["claims"]),
                            "unsupported": sorted(u["cell"] for u in rep2["unsupported"]),
                            "mapping_agrees": sorted(k for k in pol.mapping if pol2.mapping.get(k) == pol.mapping[k]),
                            "mapping_differs": sorted(k for k in set(pol.mapping) | set(pol2.mapping)
                                                      if pol2.mapping.get(k) != pol.mapping.get(k))},
        "goal_tables": report.goal_tables(ds.rows),
        "bootstrap": {"resamples": n_boot, "seed": cfg.seed},
        "snapshot_sha256": snap["sha256"],
    })
    _write_json(out / "eval_report.json", ev_report)
    (out / "deploy_note.md").write_text(report.deploy_note(snap_name, snap, ev_report, ds.report, collapse_workers),
                                        encoding="utf-8", newline="\n")
    if replay:
        plan = report.replay_plan(pol, ev, ev_report, cfg.seed)
        (out / "replay_plan.jsonl").write_bytes("".join(dumps(p) + "\n" for p in plan).encode("utf-8"))

    sl_status, sl_rows = spendlogs(spendlogs_env, connector or SRC.psql_connector, timeout_s)
    cross = spendlogs_crosscheck([r for r in src.ledger_rows()
                                  if r.get("key_alias") == SRC.SPENDLOGS_KEY_ALIAS], sl_rows) if sl_rows else None

    run_dir = base
    hashes = raw_hashes(raw)
    if run_id is None:
        sha8 = hashlib.sha256(dumps(hashes).encode("utf-8")).hexdigest()[:8]
        run_dir = runs / f"{stamp}_{sha8}"
        if run_dir.exists():
            raise ArtexDistillError(f"run dir already exists: runs/{run_dir.name}")
        base.rename(run_dir)
        out = run_dir / "router"
    acct = ds.report["accounting"]
    manifest = {
        "schema": "artex-router/v1", "run_id": run_dir.name,
        "config_sha256": dict(sorted(cfg.sha256.items())),
        "sources": src.manifest(), "raw_sha256": hashes,
        "join": {"context": ds.report["context"], "ledger": ds.report["ledger"],
                 "shadow_rows_with_decision": ds.report["shadow"]["rows_with_decision"],
                 "arm_universe_size": len(ds.universe), "governor": ds.report["governor"],
                 "steps": ds.report["steps"], "goal_link": ds.report["goal_link"]},
        "accounting": {"candidates": acct["candidates"], "emitted_train": acct["emitted"],
                       "excluded": acct["excluded"], "by_source": acct["by_source"],
                       "invariant": "candidates == emitted_train + sum(excluded): ok"},
        "split": ev_report["split"],
        "snapshot": {"file": snap_name, "sha256": snap["sha256"], "mapping_cells": len(snap["mapping"]),
                     "caps_default": caps == policy.DEFAULT_CAPS, "verified": True},
        "eval": {"claims": len(ev_report["claims"]), "unsupported": len(ev_report["unsupported"]),
                 "unsupported_reasons": sorted({u["reason"] for u in ev_report["unsupported"]}),
                 "no_deploy_path_cells": len(ev_report["no_deploy_path"]),
                 "supported_share": ev_report["supported_share"]},
        "spendlogs": sl_status, "spendlogs_crosscheck": cross,
        "replay_plan": bool(replay),
    }
    manifest["files"] = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size,
                                                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    _write_json(out / "manifest.json", manifest)
    return manifest, out
