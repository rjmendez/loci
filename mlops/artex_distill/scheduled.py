"""One unattended pass of ARTEX -> Loci, for a scheduled task that runs every 15 minutes. Zero LLM.

    python <checkout>/mlops/artex_distill/scheduled.py [--data-dir D] [--limit N]

It runs the code of the checkout it is started from, so start it from a pinned worktree, never from a branch
someone edits. Steps, each run even when an earlier one failed:
  recall --write      every ARTEX task -> investigation artex-results
  ingest --write      slate-stamped goals -> investigation bma360-firmware-coverage
  coverage-export     live coverage -> <data-dir>/inputs/coverage.jsonl
  scorecard --write   finished tasks -> <data-dir>/scorecard/ and one finding per measure over its threshold
  next-slate          open and weakly proven goals -> a draft in <data-dir>/next_slate/; submits nothing.
                      Skipped when a draft of today (local date) is there. Drafts are never deleted.
The step limits add up to 52 minutes: the scheduled task ends a pass after an hour. A step writes to files, not
pipes, because a wsl.exe left behind by a killed step would keep a pipe open and the pass waiting.
A second pass started while one runs exits 0 and does nothing. State: ~/.loci/artex_ingest_health.json. After
ALERT_AFTER failed passes in a row one Windows Application warning is logged (source LociOpsLogs, id 903; that
source is already registered, and registering a new one needs elevation). A warning that could not be logged is
recorded as ``"alert": "failed"`` and tried again on the next failed pass. The state is saved as ``"pending"``
before the warning is sent, so a state file that cannot be written stops the pass, not its memory of a warning.
The same warning is used for a worse scorecard verdict unanswered for over 48 h (the scorecard step's
``unanswered_worse``): once per verdict, kept in ``worse_alerted``; one that could not be logged is recorded as
``"worse_alert": "failed"`` and tried again on the next pass. It does not fail the pass.
Exit codes: 0 every step passed or another pass is running, 1 a step failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = Path.home() / ".loci"
ALERT_AFTER = 3
WORSE_ALERT_AFTER_S = 48 * 3600
REPLACE_TRIES, REPLACE_WAIT = 10, 0.5
Steps = Sequence[tuple[str, list[str], int]]


def default_steps(data_dir: str, limit: int) -> Steps:
    base = [sys.executable, "-m", "mlops.artex_distill"]
    return (("recall", [*base, "recall", "--write", "--limit", str(limit),
                        "--rewrites", f"{data_dir}/inputs/rewrites"], 1500),
            ("ingest", [*base, "ingest", "--data-dir", data_dir, "--write"], 480),
            ("coverage-export", [*base, "coverage-export", "--data-dir", data_dir], 120),
            ("scorecard", [*base, "scorecard", "--data-dir", data_dir, "--write"], 600),
            ("next-slate", [*base, "next-slate", "--data-dir", data_dir], 420))


def _lock(path: Path):
    """The open lock file, or None when another pass holds it. The OS drops the lock when the process ends."""
    f = open(path, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def _result(out: dict):
    """What the health file keeps of a step's output: counts only."""
    if "dispositions" in out:                                   # next-slate
        return {k: out.get(k) for k in ("written", "dir", "dispositions")}
    loci, worse = out.get("loci"), out.get("unanswered_worse")
    if isinstance(loci, dict) or worse:                         # scorecard; worse verdicts count with Loci down too
        return {"write": loci.get("write") if isinstance(loci, dict) else None, "warnings": out.get("warnings"),
                **({"unanswered_worse": worse} if worse else {})}
    return out.get("write") or out.get("counts")


def _today() -> dt.date:
    return dt.date.today()


def drafted_today(data_dir: Path) -> bool:
    """next-slate finished a draft today: it writes the manifest last. Any other folder is no draft."""
    return any(m.is_file() for m in (data_dir / "next_slate").glob(f"{_today():%Y%m%d}_*/manifest.json"))


def run_step(cmd: list[str], timeout: float) -> dict:
    try:
        return _run_step(cmd, timeout)
    except OSError as e:                                        # no temporary file, or no process
        return {"exit": -1, "error": f"{type(e).__name__}: {e}"[-400:]}


def _run_step(cmd: list[str], timeout: float) -> dict:
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            code = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=err, timeout=timeout, stdin=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        except subprocess.TimeoutExpired:
            return {"exit": -1, "error": f"timed out after {timeout:g}s"}
        said, failed = (f.seek(0) or f.read().decode("utf-8", "replace") for f in (out, err))
    r: dict = {"exit": code}
    try:
        r["result"] = _result(json.loads(said))
    except (ValueError, AttributeError, TypeError):
        pass
    if code:
        r["error"] = failed.strip()[-400:]
    return r


def warn(message: str) -> bool:
    """True when the warning is in the Windows Application log."""
    try:
        return subprocess.run(["eventcreate", "/T", "WARNING", "/ID", "903", "/L", "APPLICATION", "/SO",
                               "LociOpsLogs", "/D", message], capture_output=True, timeout=30,
                              check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _previous(health: Path) -> tuple[int, str | None, str | None]:
    """(failures in a row, last good pass, alert state) of the last pass; a missing or odd file counts as none."""
    try:
        h = json.loads(health.read_text(encoding="utf-8"))
        return int(h.get("failures_in_a_row") or 0), h.get("last_ok"), h.get("alert")
    except (OSError, ValueError, TypeError, AttributeError, OverflowError):
        return 0, None, None


def _told(health: Path) -> list[str]:
    """The worse verdicts an earlier pass has warned about; a missing or odd file counts as none."""
    try:
        told = json.loads(health.read_text(encoding="utf-8")).get("worse_alerted")
    except (OSError, ValueError, AttributeError):
        return []
    return [k for k in told if isinstance(k, str)] if isinstance(told, list) else []


def _worse(done: dict, told: list[str], now: float) -> tuple[list[str], dict[str, str], list[str]]:
    """(warned keys still unanswered, {key: line} of every overdue verdict, overdue keys not yet warned about).

    A pass whose scorecard step gave no result says nothing about what is answered: ``told`` is kept."""
    result = done.get("scorecard", {}).get("result")
    if not isinstance(result, dict):
        return told, {}, []
    listed, overdue = set(), {}
    for w in result.get("unanswered_worse") or []:
        key = f"{w['build']}|{w['kind']}|{w['measure']}"
        listed.add(key)
        if now - w["filled"] > WORSE_ALERT_AFTER_S:
            overdue[key] = f"{w['build']} {w['measure']} ({w['kind']})"
    return [k for k in told if k in listed], overdue, [k for k in overdue if k not in told]


def _save(health: Path, state: dict) -> None:
    """Replace the file; on Windows that fails while a reader has it open, so try for about five seconds."""
    tmp = health.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    for left in range(REPLACE_TRIES - 1, -1, -1):
        try:
            os.replace(tmp, health)
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(REPLACE_WAIT)


def run_pass(steps: Steps, state_dir: Path, alert: Callable[[str], bool] = warn,
             skip: Callable[[str], str | None] = lambda name: None, clock: Callable[[], float] = time.time) -> int:
    """``skip`` is asked just before each step; its answer is the reason not to run it."""
    lock = _lock(state_dir / "artex_ingest.lock")
    if lock is None:
        print("another pass is running")
        return 0
    with lock:
        health = state_dir / "artex_ingest_health.json"
        fails, last_ok, alerted = _previous(health)
        told = _told(health)
        started = dt.datetime.now().isoformat(timespec="seconds")
        done = {}
        for name, cmd, timeout in steps:
            why = skip(name)
            done[name] = {"exit": 0, "skipped": why} if why else run_step(cmd, timeout)
        bad = [name for name, r in done.items() if r["exit"] != 0]
        fails, last_ok, alerted = (fails + 1, last_ok, alerted) if bad else (0, started, None)
        due = fails >= ALERT_AFTER and alerted != "logged"
        now = {"ok": not bad, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
               "last_ok": last_ok, "failures_in_a_row": fails, "alert": "pending" if due else alerted, "steps": done}
        told, overdue, new = _worse(done, told, clock())
        if told:
            now["worse_alerted"] = told
        _save(health, now)
        if due:
            said = alert(f"ARTEX to Loci ingest failed {fails} passes in a row ({', '.join(bad)}); last ok {last_ok}")
            now["alert"] = "logged" if said else "failed"
            _save(health, now)
        if new:
            if alert(f"ARTEX scorecard: {len(overdue)} worse verdict(s) unanswered for over 48 h: "
                     f"{'; '.join(overdue.values())}"):
                now["worse_alerted"] = sorted([*told, *new])
            else:
                now["worse_alert"] = "failed"
            _save(health, now)
        print(json.dumps(now))
        return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One unattended pass of ARTEX -> Loci.")
    ap.add_argument("--data-dir", default="D:/artex_distill")
    ap.add_argument("--limit", type=int, default=500, help="most recall records one pass stores")
    a = ap.parse_args(argv)

    def skip(name: str) -> str | None:
        return "drafted today" if name == "next-slate" and drafted_today(Path(a.data_dir)) else None
    return run_pass(default_steps(a.data_dir, a.limit), STATE_DIR, skip=skip)


if __name__ == "__main__":
    sys.exit(main())
