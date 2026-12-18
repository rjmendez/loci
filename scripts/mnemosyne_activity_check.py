#!/usr/bin/env python3
"""Mnemosyne activity gate for one cron job — multi-bank.

Prints a line when working_memory grew in any bank since this job's previous
run, a WARNING when a bank that should be readable is not, and nothing when
idle (the cron agent reads silence as "nothing to do" and spends no tokens).

* Every observed count is stored, not only a growth. The 30-minute
  ``mnemosyne-sleep-cli`` job drains working memory; a high-water mark kept
  above the drained count silenced the gate for good.
* State is per job (``<state dir>/<job>/<bank>.count``). Two jobs sharing one
  file meant the first consumed the growth and the second never fired.
* Banks come from ``mnemosyne_banks.py``, the list the sleep script uses.

A probe that could not run says so instead of reporting 0: 0 is a real count.
An optional bank whose DB never existed on this host is silent; one that was
seen before and is now gone warns (the bank moved, it is not empty).

Usage: mnemosyne_activity_check.py --job <name>
Env:   MNEMOSYNE_DATA_ROOT, MNEMOSYNE_GATE_STATE_DIR (default
       ~/.hermes/mnemosyne/gate).
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mnemosyne_banks as banks  # noqa: E402

_JOB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class GateError(ValueError):
    pass


def state_dir(job: str) -> Path:
    if not _JOB_RE.match(job) or job in (".", ".."):
        raise GateError(f"invalid job name: {job!r}")
    raw = os.environ.get("MNEMOSYNE_GATE_STATE_DIR") or "~/.hermes/mnemosyne/gate"
    return Path(raw).expanduser() / job


def _read_state(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _write_state(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(str(count))
    os.replace(tmp, path)


def wm_count(name: str) -> "tuple[int | None, str | None]":
    """working_memory row count for a bank, or (None, reason)."""
    db = banks.bank_db(name)
    if not db.exists():
        return None, f"bank DB not found: {db}"
    try:
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=10)
        try:
            count = conn.execute("SELECT COUNT(*) FROM working_memory").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return None, f"{db} query failed: {exc!r}"
    return int(count), None


def check(job: str) -> str:
    sdir = state_dir(job)
    grew, grew_names, blind = [], [], []
    for name, _ in banks.BANKS:
        state_file = sdir / f"{name}.count"
        last = _read_state(state_file)
        current, err = wm_count(name)
        if current is None:
            seen = last is not None
            if name in banks.REQUIRED or seen or not err.startswith("bank DB not found"):
                blind.append(f"{name} ({err})")
            continue
        _write_state(state_file, current)
        base = last or 0
        if current > base:
            grew.append(f"{name}: {base}->{current} (+{current - base})")
            grew_names.append(name)

    lines = []
    if grew:
        lines.append(f"working_memory grew: {', '.join(grew)}. "
                     f"Run mnemosyne_sleep now for bank(s): {', '.join(grew_names)}.")
    if blind:
        lines.append("WARNING: working_memory could not be read for " + ", ".join(blind)
                     + ". This is NOT idle -- that bank is unmonitored until the probe is fixed.")
    return "".join(line + "\n" for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="cron job name (state key)")
    args = parser.parse_args(argv)
    sys.stdout.write(check(args.job))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
