#!/usr/bin/env python3
"""Mnemosyne activity gate for one cron job — multi-bank.

Prints a line when a bank has work for this job, a WARNING when a bank that
should be readable is not, and nothing when idle (the cron agent reads silence
as "nothing to do").

Two counters (``--count``; the job name picks the default):

* ``eligible`` (``mnemosyne-consolidation``): the rows a Mnemosyne sleep pass
  would consolidate -- ``consolidated_at IS NULL``, not pinned, not superseded,
  timestamp placeable and older than the sleep cutoff (now -
  WORKING_MEMORY_TTL_HOURS // 2), using the library's own SQL fragments when
  mnemosyne is importable. Sleep never deletes working memory (it stamps
  ``consolidated_at``), so this count drops when a sleep ran. It fires on a
  rise, and again while the count stays at or above
  ``MNEMOSYNE_GATE_REFIRE_MIN`` (default 1) without a rise for
  ``MNEMOSYNE_GATE_REFIRE_HOURS`` (default 6) since the last fire: a sleep that
  was skipped or failed is asked for again, at most once per cooldown.
* ``new`` (``mnemosyne-session-summarizer``): every working_memory row, any age,
  consolidated or not. Rows only accumulate, so a rise is exactly the rows
  written since the last look. Counting ``eligible`` here made the summarizer
  wait until rows were ~84 h old.

Both exclude rows with source ``session-summary`` (what the summarizer writes
itself), so the jobs do not re-fire on their own output.

* Every observed count is stored, so a drop resets the baseline instead of
  silencing the gate.
* State is per job (``<state dir>/<job>/<bank>.count``, and ``<bank>.fired``
  with the last fire time). Two jobs sharing one file meant the first consumed
  the growth and the second never fired.
* Banks come from ``mnemosyne_banks.py``, the list the sleep script uses.

A probe that could not run says so instead of reporting 0: 0 is a real count.
An optional bank whose DB never existed on this host is silent; one that was
seen before and is now gone warns (the bank moved, it is not empty).

Usage: mnemosyne_activity_check.py --job <name> [--count eligible|new]
Env:   MNEMOSYNE_DATA_ROOT, MNEMOSYNE_GATE_STATE_DIR (default
       ~/.hermes/mnemosyne/gate), MNEMOSYNE_WM_TTL_HOURS (fallback only),
       MNEMOSYNE_GATE_REFIRE_MIN, MNEMOSYNE_GATE_REFIRE_HOURS.
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mnemosyne_banks as banks  # noqa: E402

_JOB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

SELF_SOURCES = ("session-summary",)

COUNTERS = ("eligible", "new")
JOB_COUNTERS = {"mnemosyne-session-summarizer": "new"}
_TS_FMT = "%Y-%m-%d %H:%M:%S"

# Copies of mnemosyne-memory 4.0.0 core/beam.py fragments, used only when the
# library is not importable (e.g. the stdlib-only CI job). A test compares them
# with the installed library whenever it is present.
FALLBACK_SQL_PLACEABLE_TS = (
    "(lower(trim(timestamp)) IN ('now', 'subsec') "
    "OR (datetime(trim(timestamp)) IS NOT NULL "
    "AND date(substr(trim(timestamp), 1, 10)) = substr(trim(timestamp), 1, 10)))"
)
FALLBACK_SQL_CHRONO_TS = (
    "CASE WHEN lower(trim(timestamp)) IN ('now', 'subsec') "
    "OR datetime(trim(timestamp)) IS NULL "
    "THEN '1970-01-01 00:00:00' ELSE datetime(trim(timestamp)) END"
)


class GateError(ValueError):
    pass


def sleep_rules() -> dict:
    """The library's eligibility fragments and TTL, or the fallback copies."""
    try:
        from mnemosyne.core import beam  # type: ignore
        return {"chrono": beam._SQL_CHRONO_TS, "placeable": beam._SQL_PLACEABLE_TS,
                "ttl_hours": int(beam.WORKING_MEMORY_TTL_HOURS), "source": "mnemosyne"}
    except Exception:
        return {"chrono": FALLBACK_SQL_CHRONO_TS, "placeable": FALLBACK_SQL_PLACEABLE_TS,
                "ttl_hours": int(os.environ.get("MNEMOSYNE_WM_TTL_HOURS", "168")),
                "source": "fallback"}


def sleep_cutoff(now: datetime, ttl_hours: int) -> str:
    """Naive-UTC 'YYYY-MM-DD HH:MM:SS', the shape the library compares against."""
    dt = (now.astimezone(timezone.utc) - timedelta(hours=ttl_hours // 2)).replace(tzinfo=None)
    return dt.strftime(_TS_FMT)


def _utc_naive(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(tzinfo=None)


def _refire_rules() -> "tuple[int, timedelta]":
    return (int(os.environ.get("MNEMOSYNE_GATE_REFIRE_MIN") or "1"),
            timedelta(hours=float(os.environ.get("MNEMOSYNE_GATE_REFIRE_HOURS") or "6")))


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


def _read_fired(path: Path) -> "datetime | None":
    try:
        return datetime.strptime(path.read_text().strip(), _TS_FMT)
    except (OSError, ValueError):
        return None


def _write_state(path: Path, value: "int | str") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(str(value))
    os.replace(tmp, path)


def _ro_uri(db: Path) -> str:
    return f"file:{quote(db.as_posix(), safe='/:')}?mode=ro"


def _count(name: str, where: str, params: tuple) -> "tuple[int | None, str | None]":
    db = banks.bank_db(name)
    if not db.exists():
        return None, f"bank DB not found: {db}"
    marks = ",".join("?" * len(SELF_SOURCES))
    sql = (f"SELECT COUNT(*) FROM working_memory WHERE {where}"
           f"COALESCE(source, '') NOT IN ({marks})")
    try:
        conn = sqlite3.connect(_ro_uri(db), uri=True, timeout=10)
        try:
            count = conn.execute(sql, (*params, *SELF_SOURCES)).fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return None, f"{db} query failed: {exc!r}"
    return int(count), None


def eligible_count(name: str, now: datetime | None = None,
                   rules: dict | None = None) -> "tuple[int | None, str | None]":
    """Consolidatable working_memory rows in a bank, or (None, reason)."""
    rules = rules or sleep_rules()
    cutoff = sleep_cutoff(now or datetime.now(timezone.utc), rules["ttl_hours"])
    return _count(name,
                  f"{rules['chrono']} < ? AND {rules['placeable']} "
                  f"AND consolidated_at IS NULL AND (pinned IS NULL OR pinned = 0) "
                  f"AND superseded_by IS NULL AND ", (cutoff,))


def new_count(name: str) -> "tuple[int | None, str | None]":
    """All working_memory rows not written by the summarizer, or (None, reason)."""
    return _count(name, "", ())


def evaluate(job: str, now: datetime | None = None, counter: str | None = None) -> dict:
    """One gate pass: {"grew": [(bank, last, current)],
    "pending": [(bank, current, last fire or None)], "blind": [(bank, reason)]}."""
    sdir = state_dir(job)
    counter = counter or JOB_COUNTERS.get(job, "eligible")
    if counter not in COUNTERS:
        raise GateError(f"unknown counter: {counter!r}")
    now = now or datetime.now(timezone.utc)
    stamp = _utc_naive(now)
    rules = sleep_rules()
    refire_min, cooldown = _refire_rules()
    grew, pending, blind = [], [], []
    for name, _ in banks.BANKS:
        state_file = sdir / f"{name}.count"
        fired_file = sdir / f"{name}.fired"
        last = _read_state(state_file)
        if counter == "new":
            current, err = new_count(name)
        else:
            current, err = eligible_count(name, now, rules)
        if current is None:
            seen = last is not None
            if name in banks.REQUIRED or seen or not err.startswith("bank DB not found"):
                blind.append((name, err))
            continue
        _write_state(state_file, current)
        base = last or 0
        if current > base:
            grew.append((name, base, current))
            _write_state(fired_file, stamp.strftime(_TS_FMT))
        elif counter == "eligible" and current >= refire_min:
            fired = _read_fired(fired_file)
            if fired is None or stamp - fired >= cooldown:
                pending.append((name, current, fired))
                _write_state(fired_file, stamp.strftime(_TS_FMT))
    return {"grew": grew, "pending": pending, "blind": blind, "counter": counter}


def check(job: str, now: datetime | None = None, counter: str | None = None) -> str:
    result = evaluate(job, now, counter)
    lines = []
    if result["grew"]:
        detail = ", ".join(f"{n}: {b}->{c} (+{c - b})" for n, b, c in result["grew"])
        names = ", ".join(n for n, _, _ in result["grew"])
        head = ("working_memory grew (new rows since last fire)" if result["counter"] == "new"
                else "consolidatable working_memory grew")
        lines.append(f"{head}: {detail}. Run mnemosyne_sleep now for bank(s): {names}.")
    if result["pending"]:
        detail = ", ".join(f"{n}: {c} eligible" for n, c, _ in result["pending"])
        fired = ", ".join(f.strftime(_TS_FMT) if f else "never" for _, _, f in result["pending"])
        names = ", ".join(n for n, _, _ in result["pending"])
        lines.append(f"consolidatable working_memory still pending: {detail}; no drop since "
                     f"the last fire at {fired}. Run mnemosyne_sleep now for bank(s): {names}.")
    if result["blind"]:
        lines.append("WARNING: working_memory could not be read for "
                     + ", ".join(f"{n} ({e})" for n, e in result["blind"])
                     + ". This is NOT idle -- that bank is unmonitored until the probe is fixed.")
    return "".join(line + "\n" for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="cron job name (state key)")
    parser.add_argument("--count", choices=COUNTERS, default=None,
                        help="eligible (what a sleep would take) or new (rows since the "
                             "last look); default from the job name, else eligible")
    args = parser.parse_args(argv)
    sys.stdout.write(check(args.job, counter=args.count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
