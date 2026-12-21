"""CLI. stdout carries the manifest (aggregates: counts, sha256, exclusion reasons) and nothing else.

    python -m mlops.artex_distill export --data-dir D:/artex_distill [--run-id ID] [sources...]
    python -m mlops.artex_distill --check        # the whole pipeline on synthetic fixtures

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
    a = ap.parse_args(argv)
    try:
        if a.check:
            return run_check()
        if a.cmd != "export":
            ap.error("give --check or the export command")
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
