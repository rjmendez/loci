"""Wall-clock budget for memcheck passes that call slow backends (embeddings, LLM judge).

A ``Deadline`` is a point on an injected monotonic clock. ``bounded_call`` runs one
backend call and gives up when the deadline passes, so a call that hangs cannot hold
the caller past its budget; the abandoned call finishes (or times out) on a daemon
thread and its result is discarded.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

__all__ = ["BudgetExhausted", "Deadline", "bounded_call"]


class BudgetExhausted(Exception):
    """The deadline passed before a stage finished. ``done``/``total`` count its units."""

    def __init__(self, stage: str, done: int = 0, total: int = 0):
        self.stage = stage
        self.done = done
        self.total = total
        super().__init__(f"budget exhausted during {stage}: {done} of {total}")


class Deadline:
    def __init__(self, budget_s: float, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.budget_s = float(budget_s)
        self.start = clock()
        self.at = self.start + self.budget_s

    def remaining(self) -> float:
        return self.at - self.clock()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def elapsed(self) -> float:
        return self.clock() - self.start


def bounded_call(fn: Callable, arg, deadline: Optional[Deadline], stage: str,
                 done: int = 0, total: int = 0):
    """``fn(arg)``, or raise ``BudgetExhausted`` if the deadline passes first."""
    if deadline is None:
        return fn(arg)
    remaining = deadline.remaining()
    if remaining <= 0:
        raise BudgetExhausted(stage, done, total)
    box: dict = {}

    def _run() -> None:
        try:
            box["value"] = fn(arg)
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller below
            box["error"] = exc

    t = threading.Thread(target=_run, name=f"memcheck-{stage}", daemon=True)
    t.start()
    t.join(remaining)
    if t.is_alive():
        raise BudgetExhausted(stage, done, total)
    if "error" in box:
        raise box["error"]
    return box.get("value")
