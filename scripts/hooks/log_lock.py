"""One writer at a time on a log that several hook processes append to.

O_APPEND alone loses rows: Windows Python and WSL on a Windows drive both seek and then
write, so two writers use the same offset.

The lock is a file created exclusively, not flock or msvcrt: exclusive create is honoured
between Windows and WSL processes on a Windows drive (9p). A lock is stale when the same
file has been seen for LOG_LOCK_STALE_S; its mtime is never compared with this clock,
which can drift between WSL and Windows.

run_hook_windows.py is installed alone and carries a copy of this.
"""
from __future__ import annotations

import contextlib
import os
import random
import time

LOG_LOCK_WAIT_S = 2.0    # longest wait for the lock, then the caller writes without it
LOG_LOCK_STALE_S = 1.0   # a lock file that stays the same this long was left by a dead process


def _lock_log(lock: str) -> bool:
    """Create ``lock`` exclusively; False if that failed for LOG_LOCK_WAIT_S."""
    deadline = time.monotonic() + LOG_LOCK_WAIT_S
    seen, since = None, 0.0
    while True:
        try:
            os.close(os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return True
        except OSError:
            pass    # held, or just released: PermissionError on Windows, ENOENT on 9p
        now = time.monotonic()
        if now >= deadline:
            return False
        try:
            stat = os.stat(lock)
            holder = (stat.st_ino, stat.st_mtime_ns)
            if holder != seen:
                seen, since = holder, now
            elif now - since >= LOG_LOCK_STALE_S:
                os.unlink(lock)
        except OSError:
            seen = None
        time.sleep(random.uniform(0.001, 0.005))


def _unlock_log(lock: str) -> None:
    for _ in range(50):
        try:
            os.unlink(lock)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.002)    # Windows: a waiter has it open this instant


@contextlib.contextmanager
def held(log):
    """Hold ``<log>.excl`` while the body appends to, or rotates, ``log``.

    After LOG_LOCK_WAIT_S without it the body runs anyway: a late row beats a lost one.
    """
    lock = f"{log}.excl"
    locked = _lock_log(lock)
    try:
        yield
    finally:
        if locked:
            _unlock_log(lock)
