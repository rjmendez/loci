"""Shared synthetic-fixture helpers for the artex_distill tests."""
from __future__ import annotations

from pathlib import Path

from mlops.artex_distill.config import load_config
from mlops.artex_distill.extract_loci import JsonlSource
from mlops.artex_distill.fixtures import write_config, write_pinned


def cfg(tmp_path: Path, **overrides: str):
    """Fixture config; ``overrides`` replace whole files, e.g. ``state_map='met = ["met"]'``."""
    return load_config(write_config(tmp_path / "config", {f"{k}.toml": v for k, v in overrides.items()}))


def pinned(tmp_path: Path) -> Path:
    return write_pinned(tmp_path / "pinned")


def source(name: str, rows: list[dict], bad: int = 0, path: Path | None = None) -> JsonlSource:
    return JsonlSource(name=name, path=path or Path(f"{name}-registry.jsonl"), rows=list(rows), bad_lines=bad,
                       lines=len(rows) + bad, sha256="ab" * 32)
