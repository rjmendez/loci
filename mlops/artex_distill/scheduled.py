"""One unattended pass of ARTEX -> Loci, for a scheduled task that runs every 15 minutes. Zero LLM.

    python <checkout>/mlops/artex_distill/scheduled.py [--data-dir D] [--limit N]

It runs the code of the checkout it is started from, so start it from a pinned worktree, never from a branch
someone edits. Steps, each run even when an earlier one failed:
  recall --write      every ARTEX task -> investigation artex-results
  ingest --write      slate-stamped goals -> investigation bma360-firmware-coverage
  coverage-export     live coverage -> <data-dir>/inputs/coverage.jsonl
A second pass started while one runs exits 0 and does nothing. State: ~/.loci/artex_ingest_health.json. After
ALERT_AFTER failed passes in a row a Windows Application warning (source LociArtexIngest, id 902) is logged once.
Exit codes: 0 every step passed or another pass is running, 1 a step failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = Path.home() / ".loci"
ALERT_AFTER = 3
Steps = Sequence[tuple[str, list[str], int]]


def default_steps(data_dir: str, limit: int) -> Steps:
    base = [sys.executable, "-m", "mlops.artex_distill"]
    return (("recall", [*base, "recall", "--write", "--limit", str(limit)], 2700),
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


def warn(message: str) -> None:
    if sys.platform == "win32":
        subprocess.run(["eventcreate", "/T", "WARNING", "/ID", "902", "/L", "APPLICATION", "/SO", "LociArtexIngest",
                        "/D", message], capture_output=True, timeout=30, check=False)


def run_pass(steps: Steps, state_dir: Path, alert: Callable[[str], None] = warn) -> int:
    lock = _lock(state_dir / "artex_ingest.lock")
    if lock is None:
        print("another pass is running")
        return 0
    with lock:
        health = state_dir / "artex_ingest_health.json"
        try:
            prev = json.loads(health.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prev = {}
        started = dt.datetime.now().isoformat(timespec="seconds")
        done = {name: run_step(cmd, timeout) for name, cmd, timeout in steps}
        bad = [name for name, r in done.items() if r["exit"] != 0]
        fails = int(prev.get("failures_in_a_row") or 0) + 1 if bad else 0
        now = {"ok": not bad, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
               "last_ok": prev.get("last_ok") if bad else started, "failures_in_a_row": fails, "steps": done}
        tmp = health.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.replace(tmp, health)
        print(json.dumps(now))
        if fails == ALERT_AFTER:
            alert(f"ARTEX to Loci ingest failed {fails} passes in a row ({', '.join(bad)}); last ok {now['last_ok']}")
        return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One unattended pass of ARTEX -> Loci.")
    ap.add_argument("--data-dir", default="D:/artex_distill")
    ap.add_argument("--limit", type=int, default=500, help="most recall records one pass stores")
    a = ap.parse_args(argv)
    return run_pass(default_steps(a.data_dir, a.limit), STATE_DIR)


if __name__ == "__main__":
    sys.exit(main())
