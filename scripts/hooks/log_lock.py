"""One writer at a time on a log that several hook processes append to.

O_APPEND alone loses rows: Windows Python and WSL on a Windows drive both seek and then
write, so two writers use the same offset.

Two locks, taken in this order:
* ``<log>.lock``, an OS lock (msvcrt or flock). The kernel releases it if the holder dies,
  and writers of the same OS queue on it. Windows and WSL do not see each other's.
* ``<log>.excl``, a file created exclusively, which Windows and WSL processes on a Windows
  drive (9p) both honour. It is stale when the same file has been seen for
  LOG_LOCK_STALE_S. Its mtime is never compared with this clock, which can drift between
  WSL and Windows. Only the holder of the OS lock waits here, so writers of one OS never
  break a stale file at the same time, or a live one of their own.

run_hook_windows.py is installed alone and carries a copy of this.
"""
from __future__ import annotations

import contextlib
import os
import random
import time

LOG_LOCK_WAIT_S = 2.0    # longest wait for the lock, then the caller writes without it
LOG_LOCK_STALE_S = 1.0   # a lock file that stays the same this long was left by a dead process


def _os_lock(fd: int) -> None:
    """Lock the first byte of ``fd``; OSError if another holds it."""
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_os(path: str, deadline: float):
    """The open, locked file at ``path``, or None if it was not had by ``deadline``."""
    fd = None
    while True:
        try:
            if fd is None:    # a refused open can be momentary on Windows: retry it too
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
            _os_lock(fd)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                if fd is not None:
                    os.close(fd)
                return None
            time.sleep(random.uniform(0.001, 0.005))


def _lock_log(lock: str, deadline: float) -> bool:
    """Create ``lock`` exclusively; False if that had not worked by ``deadline``."""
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
    """Hold both locks while the body appends to, or rotates, ``log``.

    After LOG_LOCK_WAIT_S without them the body runs anyway: a late row beats a lost one.
    """
    deadline = time.monotonic() + LOG_LOCK_WAIT_S
    fd = _lock_os(f"{log}.lock", deadline)
    lock = f"{log}.excl"
    locked = fd is not None and _lock_log(lock, deadline)
    try:
        yield
    finally:
        if locked:
            _unlock_log(lock)
        if fd is not None:
            os.close(fd)    # releases the OS lock
