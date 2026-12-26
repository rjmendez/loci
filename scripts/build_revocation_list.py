#!/usr/bin/env python3
"""Rebuild the recall revocation list from the investigation logs.

    build_revocation_list.py --memory-dir <memory-sessions dir> [--check-fold]

Writes ``<memory dir>/../instrumentation/revoked.json``. Exit 2, leaving the previous
file, when the memory dir cannot be listed. See ``mcp/revocation_list.py``.

``--check-fold`` also watches the nightly memory use fold, which cannot report its own
absence: when its newest row is older than 48 h, or there is none, gap ``metric-fold-stale``
is stored in ``loci-loop-gaps``. Exit 1 when that gap could not be stored.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
# Appended, not prepended: mcp/fcntl.py is a Windows shim and must not shadow the real one.
sys.path.append(str(_SCRIPTS.parent / "mcp"))

from revocation_list import main as build_list  # noqa: E402


def check_fold(memory_dir) -> int:
    # Imported here so a fault in the fold's imports cannot stop the list being built.
    if str(_SCRIPTS) not in sys.path:
        sys.path.append(str(_SCRIPTS))
    try:
        import memory_use_fold

        result = memory_use_fold.check_fold(memory_dir)
    except Exception as exc:  # noqa: BLE001 — reported by class: a message can quote a URL
        print(f"build_revocation_list: fold staleness not checked: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1
    if result["fold_stale"]:
        stored = "gap stored" if result["gap_opened"] else "gap already open"
        print(f"build_revocation_list: the memory use fold is stale ({stored})", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write <memory dir>/../instrumentation/revoked.json.")
    parser.add_argument("--memory-dir", required=True,
                        help="the server's investigation store (memory-sessions)")
    parser.add_argument("--check-fold", action="store_true",
                        help="store a gap when the newest memory use fold row is older than 48 h")
    args = parser.parse_args(argv)
    built = build_list(["--memory-dir", args.memory_dir])
    checked = check_fold(args.memory_dir) if args.check_fold else 0
    return built or checked


if __name__ == "__main__":
    sys.exit(main())
