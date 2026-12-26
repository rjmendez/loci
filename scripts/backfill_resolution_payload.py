#!/usr/bin/env python3
"""Put the logs' revocation state back onto index points that lack it.

    backfill_resolution_payload.py --memory-dir DIR                        # dry run
    backfill_resolution_payload.py --memory-dir DIR --apply --journal FILE
    backfill_resolution_payload.py --undo FILE

A superseded finding's point gets ``resolution``; a retracted one gets ``retracted`` and
``retracted_at``. Only ``set_payload`` is used (and ``delete_payload`` by ``--undo``): no
point is added, re-embedded or deleted. The client is opened here: the server's
``_get_qdrant()`` reconfigures the collection and runs the retention purge on first use.

Exit 0 done, 1 a write failed, 2 nothing could be read or connected to.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

# Appended, not prepended: mcp/fcntl.py is a Windows shim and must not shadow the real one.
sys.path.append(str(Path(__file__).resolve().parent.parent / "mcp"))

from inv_store import _retraction_events  # noqa: E402
from recall_filter import build_recall_filter  # noqa: E402

BATCH = 256
PAYLOAD_KEYS = ["retracted", "retracted_at", "resolution"]
_STATES = ("retracted", "superseded")


class Unusable(Exception):
    """The logs could not be read or there is no index to talk to."""


def _point_id(finding_id: str) -> Optional[str]:
    """The id as Qdrant reports it, or None when it is not a UUID and so names no point."""
    try:
        return str(uuid.UUID(finding_id))
    except ValueError:
        return None


def canonical_state(memory_dir) -> tuple[dict[str, str], set[str], list[dict]]:
    """``({point id: retraction ts}, {superseded point ids}, skipped investigations)``."""
    root = Path(memory_dir)
    try:
        next(root.iterdir(), None)
    except OSError as exc:
        raise Unusable(f"cannot list memory dir {root}: {exc}") from exc
    rf = build_recall_filter(root, None, with_texts=False, with_superseded=True)
    if any(s.get("investigation_id") == "*" for s in rf.skipped):
        raise Unusable(rf.skipped[0]["reason"])
    retracted: dict[str, str] = {}
    for inv, ids in rf.retracted.items():
        events = _retraction_events(root / inv / "retractions.jsonl")
        for fid in ids:
            point = _point_id(fid)
            if point:
                retracted[point] = events[fid][-1][0]
    superseded = {point for ids in rf.superseded.values() for fid in ids if (point := _point_id(fid))}
    return retracted, superseded, list(rf.skipped)


def _payloads(client, collection: str, ids: list[str]) -> dict[str, dict]:
    """``{point id: payload}`` for the ids that have a point."""
    found: dict[str, dict] = {}
    for start in range(0, len(ids), BATCH):
        try:
            points = client.retrieve(collection_name=collection, ids=ids[start:start + BATCH],
                                     with_payload=PAYLOAD_KEYS, with_vectors=False)
        except Exception as exc:  # noqa: BLE001
            raise Unusable(f"cannot read points from {collection!r}: {exc}") from exc
        for point in points:
            found[str(point.id)] = dict(point.payload or {})
    return found


def _missing_keys(point: str, payload: dict, retracted: dict[str, str], superseded: set[str]) -> dict:
    """What this point lacks. A retracted or superseded point that says so gets nothing."""
    want: dict = {}
    if point in retracted and payload.get("retracted") is not True:
        want["retracted"] = True
        want["retracted_at"] = retracted[point]
    if point in superseded and payload.get("resolution") != "superseded":
        want["resolution"] = "superseded"
    return want


def survey(client, collection: str, retracted: dict[str, str], superseded: set[str]) -> tuple[dict, dict]:
    """``(counts, payloads)``: per state, how many are listed, indexed, flagged and stale."""
    payloads = _payloads(client, collection, sorted(set(retracted) | superseded))
    counts = {}
    for name, ids, key, value in (("retracted", set(retracted), "retracted", True),
                                  ("superseded", superseded, "resolution", "superseded")):
        present = [i for i in ids if i in payloads]
        flagged = sum(1 for i in present if payloads[i].get(key) == value)
        counts[name] = {"listed": len(ids), "present": len(present),
                        "flagged": flagged, "stale": len(present) - flagged}
    return counts, payloads


def backfill(client, collection: str, memory_dir, journal: Optional[Path]) -> dict:
    """Dry run when ``journal`` is None. Each change is journalled before it is written,
    so an interrupted run can still be undone."""
    retracted, superseded, skipped = canonical_state(memory_dir)
    before, payloads = survey(client, collection, retracted, superseded)
    todo = []
    for point in sorted(payloads):
        want = _missing_keys(point, payloads[point], retracted, superseded)
        if want:
            todo.append((point, want))
    report = {"mode": "dry_run" if journal is None else "apply", "collection": collection,
              "before": before, "stale_points": len(todo), "skipped_investigations": skipped}
    if journal is None:
        return report

    changed, failed = 0, 0
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a", encoding="utf-8") as out:
        for point, want in todo:
            previous = {k: payloads[point][k] for k in want if k in payloads[point]}
            out.write(json.dumps({"id": point, "collection": collection,
                                  "set": want, "previous": previous}) + "\n")
            out.flush()
            os.fsync(out.fileno())
            try:
                client.set_payload(collection_name=collection, payload=want, points=[point], wait=True)
            except Exception as exc:  # noqa: BLE001 — stop: the rest would fail the same way
                print(f"backfill: write failed for {point}, stopping: {exc}", file=sys.stderr)
                failed = 1
                break
            changed += 1
    try:
        after, _ = survey(client, collection, retracted, superseded)
    except Unusable as exc:  # still report what was written
        print(f"backfill: {exc}", file=sys.stderr)
        after = None
    return {**report, "after": after, "changed": changed, "failed": failed}


def undo(client, journal: Path) -> dict:
    """Remove the keys the journal says were added (restoring any value one replaced).

    A point that no longer holds what was written has been changed since and is left alone.
    """
    try:
        records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise Unusable(f"cannot read journal {journal}: {exc}") from exc
    report = {"mode": "undo", "records": len(records), "undone": 0, "changed_since": 0, "missing": 0}
    for record in reversed(records):
        point, col, wrote = record["id"], record["collection"], record["set"]
        current = _payloads(client, col, [point])
        if point not in current:
            report["missing"] += 1
            continue
        if any(current[point].get(k) != v for k, v in wrote.items()):
            report["changed_since"] += 1
            continue
        added = sorted(k for k in wrote if k not in record["previous"])
        if added:
            client.delete_payload(collection_name=col, keys=added, points=[point], wait=True)
        if record["previous"]:
            client.set_payload(collection_name=col, payload=record["previous"], points=[point], wait=True)
        report["undone"] += 1
    return report


def _open_client(url: Optional[str]):
    import backends
    backends.load_env()
    url = url or os.environ.get("QDRANT_URL", "")
    if not url:
        raise Unusable("no Qdrant URL: pass --qdrant-url or configure QDRANT_URL")
    from qdrant_client import QdrantClient
    return QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY") or None, timeout=60)


def main(argv: Optional[list[str]] = None, *, client=None) -> int:
    parser = argparse.ArgumentParser(description="Backfill retracted/superseded flags onto index points.")
    parser.add_argument("--memory-dir", help="the server's investigation store (memory-sessions)")
    parser.add_argument("--apply", action="store_true", help="write; without it nothing is changed")
    parser.add_argument("--journal", type=Path, help="with --apply: where the changed ids are recorded")
    parser.add_argument("--undo", type=Path, metavar="JOURNAL", help="remove what an apply added")
    parser.add_argument("--qdrant-url")
    parser.add_argument("--collection", help="default: QDRANT_COLLECTION_PREFIX, else loci_memory")
    args = parser.parse_args(argv)
    if args.undo and (args.apply or args.journal):
        parser.error("--undo takes neither --apply nor --journal")
    if not args.undo and not args.memory_dir:
        parser.error("--memory-dir is required")
    if args.apply != bool(args.journal):
        parser.error("--apply and --journal go together")
    try:
        client = client or _open_client(args.qdrant_url)
        if args.undo:
            report = undo(client, args.undo)
        else:
            collection = args.collection or os.environ.get("QDRANT_COLLECTION_PREFIX", "loci_memory")
            report = backfill(client, collection, args.memory_dir, args.journal)
    except Unusable as exc:
        print(f"backfill: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report))
    return 1 if report.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
