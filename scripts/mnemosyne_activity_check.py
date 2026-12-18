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
* ``new`` (``mnemosyne-session-summarizer``): a ``MAX(rowid)`` watermark
  (``<bank>.rowid``). It fires when rows not written by the summarizer appear
  above the watermark, any age, consolidated or not, and reports how many.
  A ``COUNT(*)`` let trim deletes or a dedup that rewrites a row's source mask
  new rows; counting ``eligible`` made the summarizer wait until rows were
  ~84 h old. First run after upgrading from the count-based state (a
  ``<bank>.count`` and no ``<bank>.rowid``): the watermark starts at the
  current maximum without firing, so the upgrade is not one huge jump. If the
  maximum falls below the watermark (rows deleted at the top) it is reset
  there without firing. SQLite reuses the top rowid once that row is deleted,
  so ``<bank>.topid`` keeps the ``id`` of the row at the watermark (written
  before ``.rowid``): when the row there now has another id and the stored id
  is gone, the rowid was reused and rows from the watermark up are counted.
  A stored id that still exists (a torn write left ``.topid`` ahead of
  ``.rowid``) is not a reuse, so the retry does not count the old top row.
  A top row whose id is NULL or "" cannot be recognised: no ``.topid`` is kept
  for it (a stale one is removed) and that run's reuse check is skipped.
  Limitation: only a single reused top rowid is detected. When several top
  rows are deleted and rewritten, rows that land below the watermark are not
  counted (watermark 6, rows 5-6 deleted, 3 written: +2, not +3), and fewer
  writes than deletions leave the maximum below the watermark, which resets
  it silently.

Both exclude rows with source ``session-summary`` (what the summarizer writes
itself), so the jobs do not re-fire on their own output.

* Every observed count is stored, so a drop resets the baseline instead of
  silencing the gate.
* A state file that cannot be written is reported on its own WARNING line
  ("gate state could not be written") and leaves no ``.tmp`` behind; the other
  banks are still reported. On growth ``.fired`` is written before ``.count``,
  so a failed write never consumes growth that was not reported: the next run
  sees the same growth again. On a pending re-fire ``.count`` is written first,
  so a failed write leaves ``.fired`` as it was and the next run asks again.
* Bad ``MNEMOSYNE_GATE_REFIRE_MIN`` (integer >= 1) or ``..._HOURS`` (> 0) fall
  back to the defaults with a note on stderr (stdout is what the agent reads).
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


DEFAULT_REFIRE_MIN = 1
DEFAULT_REFIRE_HOURS = 6.0


def _refire_rules() -> "tuple[int, timedelta]":
    raw_min = os.environ.get("MNEMOSYNE_GATE_REFIRE_MIN") or ""
    raw_hours = os.environ.get("MNEMOSYNE_GATE_REFIRE_HOURS") or ""
    refire_min, hours = DEFAULT_REFIRE_MIN, DEFAULT_REFIRE_HOURS
    if raw_min.strip():
        try:
            refire_min = int(raw_min)
            if refire_min < 1:
                raise ValueError
        except ValueError:
            refire_min = DEFAULT_REFIRE_MIN
            sys.stderr.write(f"note: MNEMOSYNE_GATE_REFIRE_MIN={raw_min!r} is not an integer "
                             f">= 1; using {DEFAULT_REFIRE_MIN}\n")
    if raw_hours.strip():
        try:
            hours = float(raw_hours)
            if not hours > 0 or hours == float("inf"):
                raise ValueError
        except ValueError:
            hours = DEFAULT_REFIRE_HOURS
            sys.stderr.write(f"note: MNEMOSYNE_GATE_REFIRE_HOURS={raw_hours!r} is not a number "
                             f"> 0; using {DEFAULT_REFIRE_HOURS:g}\n")
    return refire_min, timedelta(hours=hours)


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
    """Atomic write; on failure the ``.tmp`` is removed and the OSError raised."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(str(value))
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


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


def _row_id(conn, rowid: int) -> "str | None":
    """The row's id as text, or None when the row is missing or its id is NULL/""."""
    row = conn.execute("SELECT id FROM working_memory WHERE rowid = ?", (rowid,)).fetchone()
    return None if row is None or row[0] is None or str(row[0]) == "" else str(row[0])


def new_rows_since(name: str, watermark: int, top_id: "str | None" = None
                   ) -> "tuple[tuple[int, int, str | None] | None, str | None]":
    """(MAX(rowid) over all rows, rows above ``watermark`` not written by the
    summarizer, id of the row at MAX(rowid) or None), or (None, reason).

    ``top_id`` is the id stored for the row at ``watermark``. When that row now
    has another id and ``top_id`` is gone, the rowid was reused: the row at the
    watermark is new too."""
    db = banks.bank_db(name)
    if not db.exists():
        return None, f"bank DB not found: {db}"
    marks = ",".join("?" * len(SELF_SOURCES))
    try:
        conn = sqlite3.connect(_ro_uri(db), uri=True, timeout=10)
        try:
            top = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM working_memory").fetchone()[0]
            reused = (bool(top_id) and _row_id(conn, watermark) != top_id
                      and conn.execute("SELECT 1 FROM working_memory WHERE id = ? LIMIT 1",
                                       (top_id,)).fetchone() is None)
            new = conn.execute(
                f"SELECT COUNT(*) FROM working_memory WHERE rowid {'>=' if reused else '>'} ? "
                f"AND COALESCE(source, '') NOT IN ({marks})", (watermark, *SELF_SOURCES)).fetchone()[0]
            new_top_id = _row_id(conn, top)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return None, f"{db} query failed: {exc!r}"
    return (int(top), int(new), new_top_id), None


def _state_error(path: Path, exc: OSError) -> str:
    return f"{path} ({type(exc).__name__})"


def evaluate(job: str, now: datetime | None = None, counter: str | None = None) -> dict:
    """One gate pass: {"grew": [(bank, last, current)] ("new": (bank, watermark,
    max rowid, new rows)), "pending": [(bank, current, last fire or None)],
    "blind": [(bank, reason)] (could not read), "unwritable": [(bank, reason)]
    (could not store the gate state)}."""
    sdir = state_dir(job)
    counter = counter or JOB_COUNTERS.get(job, "eligible")
    if counter not in COUNTERS:
        raise GateError(f"unknown counter: {counter!r}")
    now = now or datetime.now(timezone.utc)
    stamp = _utc_naive(now)
    rules = sleep_rules()
    refire_min, cooldown = _refire_rules()
    grew, pending, blind, unwritable = [], [], [], []
    for name, _ in banks.BANKS:
        try:
            if counter == "new":
                _evaluate_new(sdir, name, grew, blind)
            else:
                _evaluate_eligible(sdir, name, now, stamp, rules, refire_min, cooldown,
                                   grew, pending, blind)
        except _StateWriteError as exc:
            unwritable.append((name, str(exc)))
    return {"grew": grew, "pending": pending, "blind": blind, "unwritable": unwritable,
            "counter": counter}


class _StateWriteError(Exception):
    pass


def _write(path: Path, value: "int | str") -> None:
    try:
        _write_state(path, value)
    except OSError as exc:
        raise _StateWriteError(_state_error(path, exc)) from exc


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise _StateWriteError(_state_error(path, exc)) from exc


def _missing_is_silent(name: str, seen: bool, err: str) -> bool:
    return not (name in banks.REQUIRED or seen or not err.startswith("bank DB not found"))


def _evaluate_eligible(sdir, name, now, stamp, rules, refire_min, cooldown,
                       grew, pending, blind) -> None:
    state_file = sdir / f"{name}.count"
    fired_file = sdir / f"{name}.fired"
    last = _read_state(state_file)
    current, err = eligible_count(name, now, rules)
    if current is None:
        if not _missing_is_silent(name, last is not None, err):
            blind.append((name, err))
        return
    base = last or 0
    if current > base:
        _write(fired_file, stamp.strftime(_TS_FMT))     # before the count: see docstring
        _write(state_file, current)
        grew.append((name, base, current))
        return
    if current >= refire_min:
        fired = _read_fired(fired_file)
        if fired is None or stamp - fired >= cooldown:
            _write(state_file, current)                  # before .fired: see docstring
            _write(fired_file, stamp.strftime(_TS_FMT))
            pending.append((name, current, fired))
            return
    _write(state_file, current)


def _evaluate_new(sdir, name, grew, blind) -> None:
    mark_file = sdir / f"{name}.rowid"
    topid_file = sdir / f"{name}.topid"
    mark = _read_state(mark_file)
    legacy = mark is None and _read_state(sdir / f"{name}.count") is not None
    top_id = None
    if mark is not None:
        try:
            top_id = topid_file.read_text()
        except OSError:
            top_id = None               # watermark from before .topid: no reuse check
    got, err = new_rows_since(name, mark or 0, top_id)
    if got is None:
        if not _missing_is_silent(name, mark is not None or legacy, err):
            blind.append((name, err))
        return
    top, new, new_top_id = got
    # Always move to the current maximum: past the summarizer's own rows, and
    # back down when rows were deleted at the top (nothing above it is new).
    if new_top_id is None:              # nothing to recognise the top row by
        _remove(topid_file)
    else:
        _write(topid_file, new_top_id)  # before .rowid: see the module docstring
    _write(mark_file, top)
    if legacy:                          # upgrade from .count: baseline, no fire
        return
    if new > 0:
        grew.append((name, mark or 0, top, new))


def check(job: str, now: datetime | None = None, counter: str | None = None) -> str:
    result = evaluate(job, now, counter)
    lines = []
    if result["grew"]:
        if result["counter"] == "new":
            detail = ", ".join(f"{g[0]}: +{g[3]} (rowid {g[1]}->{g[2]})" for g in result["grew"])
            head = "working_memory grew (new rows since last fire)"
        else:
            detail = ", ".join(f"{g[0]}: {g[1]}->{g[2]} (+{g[2] - g[1]})" for g in result["grew"])
            head = "consolidatable working_memory grew"
        names = ", ".join(g[0] for g in result["grew"])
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
    if result["unwritable"]:
        lines.append("WARNING: gate state could not be written for "
                     + ", ".join(f"{n} ({e})" for n, e in result["unwritable"])
                     + ". Its growth is reported again once the state is writable.")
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
