"""CLI. stdout carries the manifest (aggregates: counts, sha256, exclusion reasons) and nothing else.

    python -m mlops.artex_distill export --data-dir D:/artex_distill [--run-id ID] [sources...]
    python -m mlops.artex_distill --check        # the whole pipeline on synthetic fixtures
    python -m mlops.artex_distill router --data-dir D:/artex_distill [--run-id ID] [--ledger PATH]
        [--shadow PATH ...] [--governor-audit PATH] [--coverage PATH] [--caps-json PATH]
        [--split-at ISO | --holdout-frac 0.3] [--replay-plan] [--timeout 120] [--spendlogs-env VAR]

Exit: 0 exported and the promotion gate is satisfied; 1 exported but the gate holds (too few test
rows, no split possible); 2 input, extract, config, accounting or gate self-check error.

Sources default to ``<data-dir>/inputs/``: ``registries/*-registry.jsonl``, ``coverage.jsonl``,
``ledger.jsonl``, ``slates/*``, ``pinned/`` (the staged tree at the pinned commit).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Sequence

from .config import CONFIG_DIR
from .errors import ArtexDistillError
from .export import ExportInputs, run_export
from .extract_artex import psql_argv, subprocess_runner

DEFAULT_LEDGER = Path.home() / ".loci" / "litellm_cost_ledger.jsonl"
DEFAULT_SHADOWS = (Path("F:/services/litellm/router/shadow_rows.jsonl.1"),
                   Path("F:/services/litellm/router/shadow_rows.jsonl"))
DEFAULT_GOVERNOR_AUDIT = Path("F:/services/litellm/governor/audit/audit.jsonl")


def _inputs(a: argparse.Namespace) -> ExportInputs:
    base = Path(a.data_dir) / "inputs"
    regs = a.registry if a.registry else sorted((base / "registries").glob("*-registry.jsonl"))
    cov = a.coverage if a.coverage else (base / "coverage.jsonl" if (base / "coverage.jsonl").is_file() else None)
    led = a.ledger if a.ledger else (base / "ledger.jsonl" if (base / "ledger.jsonl").is_file() else None)
    slates = a.slate if a.slate else sorted(p for p in (base / "slates").glob("*") if p.is_file())
    pinned = a.pinned_repo if a.pinned_repo else (base / "pinned" if (base / "pinned").is_dir() else None)
    return ExportInputs(registries=list(regs), coverage=cov, ledger=led, slates=list(slates), pinned_repo=pinned)


def _print(manifest: dict) -> None:
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def run_check() -> int:
    """Run the full export on synthetic fixtures and verify what the manifest claims."""
    from .fixtures import MARKER, build_fixture
    with tempfile.TemporaryDirectory(prefix="artex_distill_check_") as td:
        fx = build_fixture(Path(td))
        manifest, run_dir = run_export(fx.data_dir, "check", fx.inputs, fx.runner, config_dir=fx.config_dir,
                                       loci_commit="check")
        import hashlib
        bad = [p for p, v in manifest["files"].items()
               if hashlib.sha256((run_dir / p).read_bytes()).hexdigest() != v["sha256"]]
        text = json.dumps(manifest)
        problems = []
        if bad:
            problems.append(f"{len(bad)} file hashes differ from the manifest")
        if MARKER in text:
            problems.append("fixture text reached the manifest")
        if manifest["mutation"]["gate_selfcheck"] != "pass" or manifest["mutation"]["cases"] == 0:
            problems.append("mutation self-check did not run")
        if sum(manifest["emitted"].values()) == 0:
            problems.append("no rows emitted")
        _print({"check": "fail" if problems else "pass", "problems": problems,
                "emitted": manifest["emitted"], "excluded": manifest["excluded"],
                "mutation": manifest["mutation"], "files": len(manifest["files"])})
        return 2 if problems else 0


def _router(a: argparse.Namespace) -> dict:
    from .router.pipeline import RouterInputs, run_router
    base = Path(a.data_dir) / "inputs"
    pinned = a.pinned_repo if a.pinned_repo else (base / "pinned" if (base / "pinned").is_dir() else None)
    inputs = RouterInputs(ledger=a.ledger or DEFAULT_LEDGER, shadows=list(a.shadow or DEFAULT_SHADOWS),
                          governor=a.governor_audit or DEFAULT_GOVERNOR_AUDIT,
                          coverage=a.coverage or base / "coverage.jsonl", pinned=pinned, caps_json=a.caps_json)
    manifest, _ = run_router(a.data_dir, a.run_id, inputs, subprocess_runner, config_dir=a.config_dir,
                             psql=psql_argv(a.distro, a.container), timeout_s=a.timeout, split_at=a.split_at,
                             holdout_frac=a.holdout_frac, replay=a.replay_plan, spendlogs_env=a.spendlogs_env,
                             collapse_workers=a.collapse_workers)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops.artex_distill", description="ARTEX distillation export")
    ap.add_argument("--check", action="store_true", help="self-test on synthetic fixtures")
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("export", help="extract, attribute, split, write a new run dir and its manifest")
    e.add_argument("--data-dir", required=True, type=Path)
    e.add_argument("--run-id", help="run dir name under <data-dir>/runs (default <UTCstamp>_<sha8>)")
    e.add_argument("--registry", action="append", type=Path, default=[])
    e.add_argument("--coverage", type=Path)
    e.add_argument("--ledger", type=Path)
    e.add_argument("--slate", action="append", type=Path, default=[])
    e.add_argument("--pinned-repo", type=Path)
    e.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    e.add_argument("--distro", default="Debian")
    e.add_argument("--container", default="artex-postgres-1")
    e.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")
    r = sub.add_parser("router", help="router dataset, per-cell policy snapshot and off-policy eval (no deploy)")
    r.add_argument("--data-dir", required=True, type=Path)
    r.add_argument("--run-id", help="writes runs/<ID>/router (default runs/<UTCstamp>_<sha8>/router)")
    r.add_argument("--ledger", type=Path, help=f"default {DEFAULT_LEDGER}")
    r.add_argument("--shadow", action="append", type=Path, help="colony shadow rows, read in the order given")
    r.add_argument("--governor-audit", type=Path, help=f"default {DEFAULT_GOVERNOR_AUDIT}")
    r.add_argument("--coverage", type=Path, help="default <data-dir>/inputs/coverage.jsonl")
    r.add_argument("--pinned-repo", type=Path, help="default <data-dir>/inputs/pinned (goal subsystem only)")
    r.add_argument("--caps-json", type=Path, help="colony caps as decimal strings (default Caps())")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--split-at", help="ISO timestamp: calls at or after it are the eval split")
    g.add_argument("--holdout-frac", type=float, default=0.3)
    r.add_argument("--replay-plan", action="store_true", help="write replay_plan.jsonl (ids only; runs nothing)")
    r.add_argument("--spendlogs-env", help="env var holding a read-only LiteLLM DSN (value never printed)")
    r.add_argument("--collapse-workers", action="store_true", help="one cell artex|- instead of one per worker")
    r.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    r.add_argument("--distro", default="Debian")
    r.add_argument("--container", default="artex-postgres-1")
    r.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args(argv)
    try:
        if a.check:
            return run_check()
        if a.cmd == "router":
            _print(_router(a))
            return 0
        if a.cmd != "export":
            ap.error("give --check, the export command or the router command")
        manifest, _ = run_export(a.data_dir, a.run_id, _inputs(a), subprocess_runner, config_dir=a.config_dir,
                                 psql=psql_argv(a.distro, a.container), timeout_s=a.timeout)
    except ArtexDistillError as ex:
        sys.stderr.write(f"artex_distill: {ex}\n")
        return 2
    except Exception as ex:  # noqa: BLE001 -- a traceback message can quote row content: never print it
        tb = traceback.extract_tb(ex.__traceback__)
        where = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "?"
        sys.stderr.write(f"artex_distill: internal error {type(ex).__name__} at {where} (message withheld)\n")
        return 2
    _print(manifest)
    return 0 if manifest["gate"]["ready"] else 1
