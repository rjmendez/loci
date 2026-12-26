"""Build ``revoked.json``, the canonical list of findings recall must not hand back.

The list comes from the append-only logs (``retractions.jsonl``, ``findings.jsonl`` and
``finding_updates.jsonl``) through :func:`recall_filter.build_recall_filter`, so it does
not depend on any index payload being right. The grounding hook reads it each turn
(``scripts/hooks/revocation.py``, which repeats :func:`norm` and :func:`text_hash`; both
test suites pin the same golden vector).

Read-only over the memory dir. The one file written is
``<memory dir>/../instrumentation/revoked.json``, replaced atomically.

The server calls :func:`request_rebuild` after a retract, restore or resolve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from inv_store import _read_jsonl
from recall_filter import build_recall_filter

logger = logging.getLogger("loci-mcp.revocation_list")

SCHEMA = 1
TEXT_HASH_CHARS = 200
REBUILD_DEBOUNCE_S = 5.0


class MemoryDirUnreadable(Exception):
    """The memory dir could not be listed, so no list can be built from it."""


def norm(s: str) -> str:
    """Lowercase, stripped, whitespace collapsed."""
    return " ".join(s.lower().split())


def text_hash(s: str) -> str:
    return hashlib.sha256(norm(s[:TEXT_HASH_CHARS]).encode("utf-8", "replace")).hexdigest()[:16]


def list_path(memory_dir) -> Path:
    return Path(memory_dir).parent / "instrumentation" / "revoked.json"


def build(memory_dir, now: Optional[datetime] = None) -> dict:
    """The list for every investigation under ``memory_dir``.

    ``ids`` maps a finding id to ``r`` (retracted, which wins) or ``s`` (superseded).
    ``counts`` are per state, so a finding that is both is counted in each.
    An investigation that could not be read is named in ``skipped``.
    """
    root = Path(memory_dir)
    try:
        next(root.iterdir(), None)
    except OSError as exc:
        raise MemoryDirUnreadable(f"cannot list memory dir {root}: {exc}") from exc

    rf = build_recall_filter(root, None, with_texts=True, with_superseded=True)
    skipped = list(rf.skipped)
    if any(s.get("investigation_id") == "*" for s in skipped):
        raise MemoryDirUnreadable(skipped[0]["reason"])

    texts: set[str] = set()
    for found in rf.retracted_texts.values():
        texts |= found
    # retracted_texts covers retractions only: superseded texts come from the log.
    for inv, ids in rf.superseded.items():
        try:
            for f in _read_jsonl(root / inv / "findings.jsonl"):
                if isinstance(f, dict) and str(f.get("id", "")) in ids:
                    texts.add(str(f.get("text", "") or ""))
        except Exception as exc:  # noqa: BLE001 — one bad dir must not lose the rest
            skipped.append({"investigation_id": inv, "reason": repr(exc)})

    superseded = {fid for ids in rf.superseded.values() for fid in ids}
    retracted = rf.all_retracted
    listed = {**{fid: "s" for fid in superseded}, **{fid: "r" for fid in retracted}}
    return {
        "schema": SCHEMA,
        "built_ts": (now or datetime.now(timezone.utc)).isoformat(),
        "ids": dict(sorted(listed.items())),
        "text_hashes": sorted({text_hash(t.strip()) for t in texts if t.strip()}),
        "counts": {"retracted": len(retracted), "superseded": len(superseded)},
        "skipped": skipped,
    }


def write(memory_dir, now: Optional[datetime] = None) -> tuple[Path, dict]:
    """Build and atomically replace ``revoked.json``. On any failure the old file stays."""
    data = build(memory_dir, now)
    out = list_path(Path(memory_dir).resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out.parent), prefix=out.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out, data


def _spawn_daemon(target: Callable[[], None]) -> None:
    threading.Thread(target=target, name="revocation-list-rebuild", daemon=True).start()


class DebouncedRebuild:
    """Rebuild the list off the caller's thread, once per burst of requests.

    The first request after a quiet period schedules a build ``delay_s`` later and
    requests until then join it, so a steady stream cannot postpone it for ever. A
    request that arrives while a build is running gets a build of its own. A build
    still pending at process exit is lost; the periodic builder covers it.
    """

    def __init__(self, delay_s: float = REBUILD_DEBOUNCE_S, *, clock=time.monotonic,
                 sleep=time.sleep, spawn=_spawn_daemon) -> None:
        self._delay_s = delay_s
        self._clock = clock
        self._sleep = sleep
        self._spawn = spawn
        self._lock = threading.Lock()
        self._due: dict[str, float] = {}      # memory dir -> when to build it
        self._running = False

    def request(self, memory_dir) -> None:
        """Ask for a rebuild. Never raises and never builds on the calling thread."""
        with self._lock:
            self._due.setdefault(str(memory_dir), self._clock() + self._delay_s)
            if self._running:
                return
            self._running = True
        try:
            self._spawn(self._drain)
        except Exception as exc:  # noqa: BLE001 — a tool call must not fail over this
            logger.warning("revocation list: rebuild thread not started: %r", exc)
            with self._lock:
                self._running = False

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._due:
                    self._running = False
                    return
                memory_dir, due = min(self._due.items(), key=lambda item: item[1])
                wait = due - self._clock()
                if wait <= 0:
                    del self._due[memory_dir]     # a request from here on builds again
            if wait > 0:
                self._sleep(wait)
                continue
            try:
                write(memory_dir)
            except Exception as exc:  # noqa: BLE001 — the old list stays
                logger.warning("revocation list: rebuild failed, the old list stays: %r", exc)


_rebuilder = DebouncedRebuild()


def request_rebuild(memory_dir) -> None:
    _rebuilder.request(memory_dir)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write <memory dir>/../instrumentation/revoked.json.")
    parser.add_argument("--memory-dir", required=True,
                        help="the server's investigation store (memory-sessions)")
    args = parser.parse_args(argv)
    try:
        out, data = write(args.memory_dir)
    except MemoryDirUnreadable as exc:
        print(f"build_revocation_list: {exc}; the existing list is unchanged", file=sys.stderr)
        return 2
    print(json.dumps({"path": str(out), **data["counts"],
                      "text_hashes": len(data["text_hashes"]),
                      "skipped": len(data["skipped"])}))
    return 0
