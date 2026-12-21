"""One unattended pass of ARTEX -> Loci, for a scheduled task that runs every 15 minutes. Zero LLM.

    python <checkout>/mlops/artex_distill/scheduled.py [--data-dir D] [--limit N]

It runs the code of the checkout it is started from, so start it from a pinned worktree, never from a branch
someone edits. Steps, each run even when an earlier one failed:
  recall --write      every ARTEX task -> investigation artex-results
  ingest --write      slate-stamped goals -> investigation bma360-firmware-coverage
  coverage-export     live coverage -> <data-dir>/inputs/coverage.jsonl
A second pass started while one runs exits 0 and does nothing. State: ~/.loci/artex_ingest_health.json. After
ALERT_AFTER failed passes in a row one Windows Application warning is logged (source LociOpsLogs, id 903; that
source is already registered, and registering a new one needs elevation). A warning that could not be logged is
recorded as ``"alert": "failed"`` and tried again on the next failed pass.
Exit codes: 0 every step passed or another pass is running, 1 a step failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = Path.home() / ".loci"
ALERT_AFTER = 3
REPLACE_TRIES, REPLACE_WAIT = 10, 0.5
Steps = Sequence[tuple[str, list[str], int]]


def default_steps(data_dir: str, limit: int) -> Steps:
    base = [sys.executable, "-m", "mlops.artex_distill"]
    return (("recall", [*base, "recall", "--write", "--limit", str(limit)], 1800),
            ("ingest", [*base, "ingest", "--data-dir", data_dir, "--write"], 600),
            ("coverage-export", [*base, "coverage-export", "--data-dir", data_dir], 120))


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


def run_step(cmd: list[str], timeout: float) -> dict:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return {"exit": -1, "error": f"timed out after {timeout:g}s"}
    r: dict = {"exit": p.returncode}
    try:
        out = json.loads(p.stdout)
        r["result"] = out.get("write") or out.get("counts")
    except (ValueError, AttributeError):
        pass
    if p.returncode:
        r["error"] = p.stderr.strip()[-400:]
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
    except (OSError, ValueError, TypeError, AttributeError):
        return 0, None, None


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


def run_pass(steps: Steps, state_dir: Path, alert: Callable[[str], bool] = warn) -> int:
    lock = _lock(state_dir / "artex_ingest.lock")
    if lock is None:
        print("another pass is running")
        return 0
    with lock:
        health = state_dir / "artex_ingest_health.json"
        fails, last_ok, alerted = _previous(health)
        started = dt.datetime.now().isoformat(timespec="seconds")
        done = {name: run_step(cmd, timeout) for name, cmd, timeout in steps}
        bad = [name for name, r in done.items() if r["exit"] != 0]
        fails, last_ok, alerted = (fails + 1, last_ok, alerted) if bad else (0, started, None)
        if fails >= ALERT_AFTER and alerted != "logged":
            said = alert(f"ARTEX to Loci ingest failed {fails} passes in a row ({', '.join(bad)}); last ok {last_ok}")
            alerted = "logged" if said else "failed"
        now = {"ok": not bad, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
               "last_ok": last_ok, "failures_in_a_row": fails, "alert": alerted, "steps": done}
        _save(health, now)
        print(json.dumps(now))
        return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One unattended pass of ARTEX -> Loci.")
    ap.add_argument("--data-dir", default="D:/artex_distill")
    ap.add_argument("--limit", type=int, default=500, help="most recall records one pass stores")
    a = ap.parse_args(argv)
    return run_pass(default_steps(a.data_dir, a.limit), STATE_DIR)


if __name__ == "__main__":
    sys.exit(main())
