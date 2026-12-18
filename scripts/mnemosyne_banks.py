#!/usr/bin/env python3
"""The Mnemosyne banks Loci's memory jobs act on: one list, shared.

Read by ``mnemosyne_activity_check.py`` (the 20-minute gate),
``mnemosyne_sleep_all.sh`` (the 30-minute CLI sleep, via ``--paths``) and the
tests that check the bank names in ``cron/jobs.json`` prompts.

Each entry is ``(name, path relative to the data root)``. The data root is
``$MNEMOSYNE_DATA_ROOT`` or ``~/.hermes/mnemosyne/data``. ``default`` is the
bank every host has; the others are optional and skipped where their DB does
not exist.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

BANKS: tuple[tuple[str, str], ...] = (
    ("default", "."),
    ("dama-gotchi", "banks/dama-gotchi"),
    ("deep_think", "banks/deep_think"),
)

REQUIRED = frozenset({"default"})


def data_root() -> Path:
    raw = os.environ.get("MNEMOSYNE_DATA_ROOT") or "~/.hermes/mnemosyne/data"
    return Path(raw).expanduser()


def bank_dir(name: str) -> Path:
    rel = dict(BANKS)[name]
    root = data_root()
    return root if rel == "." else root.joinpath(*rel.split("/"))


def bank_db(name: str) -> Path:
    return bank_dir(name) / "mnemosyne.db"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", action="store_true",
                        help="print '<name>\\t<bank dir>' per bank, in order")
    args = parser.parse_args(argv)
    if args.paths:
        for name, _ in BANKS:
            print(f"{name}\t{bank_dir(name)}")
    else:
        for name, _ in BANKS:
            print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
