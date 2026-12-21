#!/usr/bin/env python3
"""Passive grooming for the Loci corpus; meant for unattended cron runs.

Per-pass rules:
  IDEMPOTENT   rerunning unchanged input proposes nothing new
  FAIL-OPEN    dead backends degrade to a report; they do not raise or leave the corpus half-written
  SHADOW-FIRST model-derived output goes to `_groom/proposals.jsonl` with provenance
               (`pass`, `model`, `score`) and never into `findings.jsonl`; proposals
               must stay distinguishable from author-written fields

`--apply` promotes only passes that declare `applyable`: `index`, whose write is
a re-upsert of the record already on disk, so it can restore but cannot invent,
and `audit_retention`, which drops expired, uncited audit rows.

Usage:
    loci_groom.py index
    loci_groom.py index --apply
    loci_groom.py tags --limit 200
    loci_groom.py all --json
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

_REPO = Path(os.path.dirname(os.path.abspath(__file__))).parent
sys.path.insert(0, str(_REPO / "mcp"))


def load_env() -> dict:
    """Resolve backend config the way the server does, then via config files.

    Cron does not inherit the MCP launcher's environment, and the running
    server's `QDRANT_URL` may exist only in that server process. Without this,
    scheduled passes can report `qdrant unreachable` forever.
    Precedence: existing env -> repo `.env` files -> `~/.loci/backends.toml`.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv(_REPO / ".env")
        load_dotenv(_REPO / "mcp" / ".env", override=True)
    except Exception as exc:
        logger.warning("load_env: .env unreadable (%r) — env-file settings, including "
                       "LOCI_QDRANT_RETENTION_DAYS, will NOT be applied", exc)

    resolved = {}
    if not os.environ.get("QDRANT_URL"):
        try:
            import backends
            url, key = backends.qdrant()
            if url:
                os.environ["QDRANT_URL"] = url
                resolved["QDRANT_URL"] = url
                if key and not os.environ.get("QDRANT_API_KEY"):
                    os.environ["QDRANT_API_KEY"] = key
        except Exception as exc:
            logger.warning("load_env: could not resolve Qdrant from backends: %r", exc)
    if not os.environ.get("OLLAMA_BASE_URL"):
        try:
            import backends
            url = backends.ollama_url()
            if url:
                os.environ["OLLAMA_BASE_URL"] = url
                resolved["OLLAMA_BASE_URL"] = url
        except Exception as exc:
            logger.warning("load_env: could not resolve Ollama from backends: %r", exc)

    # backends.toml uses stdlib tomllib, so this safety setting needs no extra import.
    if not os.environ.get("LOCI_QDRANT_RETENTION_DAYS"):
        try:
            import backends
            days = backends._cfg("qdrant", "retention_days", None)
            if days is not None:
                os.environ["LOCI_QDRANT_RETENTION_DAYS"] = str(days)
                resolved["LOCI_QDRANT_RETENTION_DAYS"] = str(days)
        except Exception as exc:
            logger.warning("load_env: could not resolve retention from backends: %r", exc)
    return resolved


logger = logging.getLogger("loci-groom")

# The server's own rule (LOCI_MEMORY_DIR, else ~/.loci/memory-sessions, else the legacy ~/.hermes one). A private
# default here once pointed the pass at an empty store, so it reported coverage 1.0 over zero findings.
import legacy_env  # noqa: E402

MEMORY_DIR = Path(legacy_env.memory_dir())
GROOM_DIR = MEMORY_DIR / "_groom"

# Unset on purpose: each backend names the same model differently.
GROOM_MODEL = os.environ.get("LOCI_GROOM_MODEL") or None
GROOM_BATCH = int(os.environ.get("LOCI_GROOM_BATCH", "16"))
# Per-run ceilings bound a nightly job, not an interactive operator.
VERIFY_MAX_PER_RUN = int(os.environ.get("LOCI_GROOM_VERIFY_INVESTIGATIONS", "5"))
# `index --apply` embeds at most this many missing findings per run unless --limit says
# otherwise. On 2026-12-17 the live backlog was 43,711 findings (40,965 of them one
# bulk-ingested dataset never embedded at store time); uncapped, one scheduled run
# would have embedded all of them at once. Newest findings go first.
INDEX_MAX_PER_RUN = int(os.environ.get("LOCI_GROOM_INDEX_MAX", "2000"))
# `unindexable_ids` lists at most this many ids; `unindexable` is the full count.
UNINDEXABLE_LIST_MAX = 20
VERIFY_PER_INVESTIGATION = int(os.environ.get("LOCI_GROOM_VERIFY_FINDINGS", "10"))
SUMMARY_MAX_PER_RUN = int(os.environ.get("LOCI_GROOM_SUMMARY_INVESTIGATIONS", "12"))
REFLECT_MAX_ITEMS = int(os.environ.get("LOCI_GROOM_REFLECT_ITEMS", "3"))


# --- corpus access ----------------------------------------------------------

def _iter_located(root: Path) -> Iterable[tuple]:
    """Yield `(findings.jsonl path, row)` for every on-disk finding row."""
    for path in sorted(root.glob("*/findings.jsonl")):
        yield from _iter_located_file(path)


def _iter_located_file(path: Path) -> Iterable[tuple]:
    try:
        with open(path, errors="ignore") as fh:
            lines = fh.readlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        # Legacy access rows are bookkeeping, not findings.
        if isinstance(rec, dict) and (rec.get("record_type") or rec.get("type") or "") != "access":
            yield path, rec


def iter_findings(memory_dir: Optional[Path] = None) -> Iterable[dict]:
    """Yield every on-disk finding. The JSONL files are the system of record."""
    for _path, rec in _iter_located(memory_dir or MEMORY_DIR):
        yield rec


def _proposal(pass_name: str, subject_id: str, kind: str, value, **extra) -> dict:
    return {
        "id": f"{pass_name}:{kind}:{subject_id}",
        "pass": pass_name,
        "subject_id": subject_id,
        "kind": kind,
        "value": value,
        "proposed_by": f"loci_groom/{pass_name}",
        "model": extra.pop("model", None),
        "score": extra.pop("score", None),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        **extra,
    }


def write_proposals(rows: list[dict], groom_dir: Optional[Path] = None) -> int:
    """Append proposals, skip ids already on file, and return the number written."""
    if not rows:
        return 0
    root = groom_dir or GROOM_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / "proposals.jsonl"

    seen = set()
    if path.exists():
        with open(path, errors="ignore") as fh:
            for line in fh:
                try:
                    seen.add(json.loads(line).get("id"))
                except ValueError:
                    continue

    fresh = [r for r in rows if r.get("id") not in seen]
    if not fresh:
        return 0
    with open(path, "a") as fh:
        for r in fresh:
            fh.write(json.dumps(r) + "\n")
    return len(fresh)


# --- pass: index ------------------------------------------------------------

def connect(*, write: bool):
    """Return `(client, collection, refusal)`; the only Qdrant entrypoint here.

    `write=False` connects through `qdrant_ops._qdrant_client_readonly()`, which
    never reconfigures the collection, builds payload indexes or purges. Every
    pass that only reads (a dry `index`, `recall`, `knn_tags`) uses it.

    `write=True` is the mutating connection: `qdrant_ops._get_qdrant()`, which on
    first use in a process runs `update_collection`, `create_payload_index` and
    `_purge_old_records` — so it is refused unless retention resolves to 0, or an
    `index --apply` would re-index findings the next connect deletes again.

    When connecting is unsafe, return a refusal dict in the third slot.
    """
    try:
        import qdrant_ops
    except Exception as exc:
        return None, None, {"status": "degraded", "detail": f"qdrant_ops unavailable: {exc!r}"}

    if not write:
        try:
            client, col = qdrant_ops._qdrant_client_readonly()
        except Exception as exc:
            return None, None, {"status": "degraded", "detail": f"qdrant_ops unavailable: {exc!r}"}
        if client is None:
            return None, None, {"status": "degraded", "detail": "qdrant unreachable"}
        return client, col, None

    retention = qdrant_ops._retention_days()
    if retention != 0:
        return None, None, {
            "status": "refused",
            "detail": (f"LOCI_QDRANT_RETENTION_DAYS resolves to {retention}, not 0 — connecting "
                       f"would run the startup purge and delete findings older than {retention} "
                       f"days. Set it in the environment, the repo .env, or [qdrant].retention_days "
                       f"in ~/.loci/backends.toml before running this pass."),
        }
    try:
        client, col = qdrant_ops._get_qdrant()
    except Exception as exc:
        return None, None, {"status": "degraded", "detail": f"qdrant_ops unavailable: {exc!r}"}
    if client is None:
        return None, None, {"status": "degraded", "detail": "qdrant unreachable"}
    return client, col, None


def indexed_ids(client, col: str) -> set:
    """Every point id in the collection, paged."""
    out: set = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=col, limit=1024, offset=offset,
            with_payload=False, with_vectors=False,
        )
        out.update(str(p.id) for p in points)
        if offset is None:
            return out


# A batch job may wait longer for an investigation lock than a store call does.
_INDEX_LOCK_TIMEOUT_S = 10.0


def _parse_findings_file(path: Path) -> dict:
    """`{id: row}` for one findings.jsonl; the last row for an id wins."""
    rows: dict = {}
    for _p, rec in _iter_located_file(path):
        fid = rec.get("id")
        if fid:
            rows[str(fid)] = rec
    return rows


def _parse_retractions_file(path: Path) -> dict:
    """`{finding_id: (active, ts)}` for one retractions.jsonl; the last entry wins.

    Same fold as `inv_store._fold_retracted_ids`, read without its mtime-keyed
    cache. A missing log is empty; any other OSError propagates.
    """
    out: dict = {}
    try:
        raw = path.read_bytes().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return out
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("finding_id"):
            out[str(rec["finding_id"])] = (bool(rec.get("active", True)), str(rec.get("ts") or ""))
    return out


def _file_key(path: Path):
    """What identifies a version of a file: inode (an atomic rewrite makes a new
    file), mtime_ns and size (an append inside one mtime tick still grows it)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


# A file whose mtime is this close to the moment it was stat'ed is "racy" (as in
# git's racily-clean index): a same-size write in the same timestamp tick would
# leave (inode, mtime_ns, size) unchanged, so such an entry is never reused.
# 2 s covers the coarsest common filesystem clocks.
_RACY_WINDOW_NS = 2_000_000_000


class _StateCache:
    """Parsed findings/retraction logs per investigation, re-parsed only on change.

    A large investigation's findings.jsonl takes ~0.5 s to parse. The pass
    refreshes outside the investigation lock; `state` runs under it and costs
    two stats when nothing changed since the refresh. A log written within
    `_RACY_WINDOW_NS` of its parse is re-parsed on every lookup, under the lock
    too, until it settles: its key cannot prove it unchanged.
    """

    def __init__(self):
        self._files: dict = {}

    def _get(self, path: Path, parse):
        now_ns = time.time_ns()
        key = _file_key(path)
        hit = self._files.get(path)
        if hit is not None and hit[0] == key and not hit[2]:
            return hit[1]
        # Stat before parse: the content is at least as new as the key, so a
        # change in between only costs one more parse later.
        value = parse(path) if key is not None else {}
        racy = key is not None and key[1] >= now_ns - _RACY_WINDOW_NS
        self._files[path] = (key, value, racy)
        return value

    def pending_ns(self, inv_dir: Path) -> int:
        """Nanoseconds until this investigation's cached logs leave the racy window; 0 if settled.

        Never more than `_RACY_WINDOW_NS` + 1. A log whose mtime is ahead of the
        clock is not waitable: it stays racy (re-parsed on every lookup) until the
        clock passes it, which waiting here would not usefully bring about.
        Reads only the cache, so it costs no stat and no parse.
        """
        now_ns = time.time_ns()
        out = 0
        for name in ("findings.jsonl", "retractions.jsonl"):
            hit = self._files.get(inv_dir / name)
            if hit is not None and hit[2] and hit[0] is not None and hit[0][1] <= now_ns:
                # +1: `_get` counts mtime == now - window as still racy.
                out = max(out, hit[0][1] + _RACY_WINDOW_NS - now_ns + 1)
        return out

    def findings(self, inv_dir: Path) -> dict:
        return self._get(inv_dir / "findings.jsonl", _parse_findings_file)

    def retractions(self, inv_dir: Path) -> dict:
        return self._get(inv_dir / "retractions.jsonl", _parse_retractions_file)

    def state(self, inv_dir: Path, finding_id: str):
        """`(state, row, retracted_ts)`; state is gone, cold, retracted or indexable.

        A row without a tier is a legacy finding and reads as warm, as
        `_change_finding_tier` treats it. Findings are never hard-deleted, so a
        vanished row is only reported, never indexed.
        """
        row = self.findings(inv_dir).get(finding_id)
        if row is None:
            return "gone", None, None
        if (row.get("tier") or "warm") == "cold":
            return "cold", row, None
        active, ts = self.retractions(inv_dir).get(finding_id, (False, ""))
        if active:
            return "retracted", row, ts
        return "indexable", row, None


def _investigation_lock(inv_dir: Path):
    """The lock `_change_finding_tier` and `memory_retract` write under: `<investigation>/.lock`."""
    import inv_store
    return inv_store._locked_file(inv_dir / ".lock", "a+", exclusive=True,
                                  timeout_s=_INDEX_LOCK_TIMEOUT_S)


# A finding whose investigation is racy at its locked check goes to the back of the
# batch this many times before the pass waits the window out instead.
_MAX_DEFERS = 3
# Wait-then-refresh rounds before a locked check proceeds on a log still being written.
_SETTLE_ROUNDS = 3


def _settle(cache: "_StateCache", inv_dir: Path, waited: set) -> None:
    """Refresh the investigation's logs unlocked until they are out of the racy window.

    A racy log is re-parsed on every lookup, including the one under the lock, and
    store calls give up on that lock after 1.5 s. Waiting the window out here keeps
    the locked lookup to two stats; only a write landing between this refresh and
    the lock costs a parse under it (one per changed log).

    Bounded per pass: an investigation in `waited` (the pass's set) has had its
    wait, so it is only refreshed and a racy re-parse under the lock is accepted.
    Otherwise it waits at most `_SETTLE_ROUNDS` rounds of at most the window each,
    and is added to `waited` once it sleeps. A log written continuously therefore
    costs one bounded wait per investigation per pass, not one per finding.
    """
    if inv_dir not in waited:
        for _ in range(_SETTLE_ROUNDS):
            cache.findings(inv_dir)
            cache.retractions(inv_dir)
            wait = cache.pending_ns(inv_dir)
            if wait <= 0:
                return
            waited.add(inv_dir)
            time.sleep(wait / 1e9)
    cache.findings(inv_dir)
    cache.retractions(inv_dir)


def _canonical_id(fid: str) -> str:
    """The form Qdrant returns a UUID point id in (lower-case, hyphenated); other ids unchanged."""
    import uuid
    try:
        return str(uuid.UUID(fid))
    except (ValueError, TypeError, AttributeError):
        return fid


def _created_ts(raw) -> float:
    """A finding's `created_at_ts` as a number; rows carry it as int or string. 0 when absent."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def pass_index(apply: bool = False, limit: Optional[int] = None, **_) -> dict:
    """Reconcile the JSONL corpus against the Qdrant index.

    Findings reach Qdrant only via `_qdrant_upsert` at store time, while the
    startup TTL purge deletes by `created_at_ts`. Records past retention stay on
    disk but disappear from search. Cold findings are intentionally JSONL-only;
    coverage and missing counts concern only index-eligible findings. Retracted
    findings are not eligible either: `memory_retract` keeps an indexed point and
    flags its payload `retracted`, but a re-upsert here would write a point
    without that flag.

    memory_demote can run while this pass does: it rewrites the tier to cold
    under the investigation lock, then deletes the point. The snapshot below can
    be older than that, so each write re-reads the tier (and retraction) under
    that lock first (`skipped_now_*`) and upserts the row it read then, and
    re-reads again after the upsert: a finding that turned cold while it was
    being embedded has the point just written deleted (`rolled_back_now_cold`);
    one retracted meanwhile has it flagged the way memory_retract flags an
    indexed finding (`flagged_now_retracted`). The embedding runs unlocked, and
    the locked spans are two stats when the logs did not change (`_StateCache`):
    store calls give up on that lock after 1.5 s.
    """
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be a positive integer, got {limit}")
    cache = _StateCache()
    on_disk = {}
    where = {}
    for path in sorted(MEMORY_DIR.glob("*/findings.jsonl")):
        for fid, f in cache.findings(path.parent).items():
            on_disk[fid] = f
            where[fid] = path.parent

    # Retraction is per investigation: an id is retracted in the log beside its row.
    retracted = set()
    unreadable = []
    for inv_dir in sorted({d for d in where.values()}):
        try:
            log = cache.retractions(inv_dir)
        except OSError as exc:
            # Its findings stay eligible here; the per-finding re-check fails them.
            unreadable.append(inv_dir.name)
            logger.warning("index: retraction log unreadable in %s: %r", inv_dir.name, exc)
            continue
        retracted |= {fid for fid, (active, _ts) in log.items() if active and where.get(fid) == inv_dir}
    cold = {fid for fid, f in on_disk.items() if f.get("tier") == "cold"}
    eligible = {fid: f for fid, f in on_disk.items() if fid not in cold and fid not in retracted}
    report = {
        "pass": "index",
        "on_disk": len(on_disk),
        "eligible": len(eligible),
        "cold": len(cold),
        "retracted": len(retracted - cold),
        "indexed": 0,
        "missing": 0,
        "applied": 0,
        "failed": 0,
        "status": "ok",
    }
    if unreadable:
        report["retractions_unreadable"] = unreadable

    # A dry run only scrolls; only --apply takes the mutating connection.
    client, col, refusal = connect(write=apply)
    if refusal:
        report.update(**refusal)
        return report
    import qdrant_ops
    import inv_store

    try:
        indexed = indexed_ids(client, col)
    except Exception as exc:
        report.update(status="degraded", detail=f"scroll failed: {exc!r}")
        return report

    # `_qdrant_upsert` stores the finding id verbatim as the point id. An id Qdrant
    # cannot take (not a UUID or unsigned int) can never be indexed: it is listed as
    # `unindexable` and skipped, not retried and failed on every run.
    # Scroll returns a UUID id canonical; an upper-case, braced or urn id on disk
    # names the same point.
    missing, unindexable = [], []
    for fid, f in eligible.items():
        if _canonical_id(fid) in indexed:
            continue
        (missing if qdrant_ops._valid_point_id(fid) else unindexable).append(f)
    report["unindexable"] = len(unindexable)
    report["unindexable_ids"] = [str(f["id"]) for f in unindexable[:UNINDEXABLE_LIST_MAX]]

    # `indexed` counts every point; the collection is shared with other hosts'
    # investigations, so `indexed_eligible` and `foreign_points` split it.
    report["indexed"] = len(indexed)
    indexable = len(eligible) - len(unindexable)
    report["indexed_eligible"] = indexable - len(missing)
    report["foreign_points"] = len(indexed - {_canonical_id(fid) for fid in on_disk})
    report["missing"] = len(missing)
    report["coverage"] = round(1.0 - len(missing) / max(indexable, 1), 4)

    # Newest first: a capped run restores what was lost recently before old backlog.
    # The sort is stable, so findings without a timestamp keep their file order. A
    # dry run samples in the same order, so it shows what --apply would do first.
    missing.sort(key=lambda f: -_created_ts(f.get("created_at_ts")))
    cap = limit or INDEX_MAX_PER_RUN
    report["cap"] = cap
    if not apply:
        report["would_apply"] = min(cap, len(missing))
        report["sample_missing"] = [f.get("id") for f in missing[:5]]
        return report

    batch = missing[:cap]
    report["backlog"] = len(missing) - len(batch)
    if report["backlog"]:
        logger.warning("index: %d missing, applying %d this run (cap %d, LOCI_GROOM_INDEX_MAX); "
                       "%d left for later runs", len(missing), len(batch), cap, report["backlog"])
    for state in ("cold", "retracted", "gone"):
        report[f"skipped_now_{state}"] = 0
    report["rolled_back_now_cold"] = 0
    report["rolled_back_now_gone"] = 0
    report["flagged_now_retracted"] = 0

    waited: set = set()  # investigations that have had their settle wait this pass

    def check(inv_dir, fid):
        _settle(cache, inv_dir, waited)            # any re-parse happens here, unlocked
        with _investigation_lock(inv_dir):
            # Two stats when nothing changed since the line above.
            return cache.state(inv_dir, fid)

    # Newest-first concentrates the batch on investigations still being written.
    # One whose logs are racy goes to the back (no parse spent on it) so settled
    # ones proceed; after _MAX_DEFERS, or when nothing else is left, _settle waits.
    queue = collections.deque((f, 0) for f in batch)
    while queue:
        finding, defers = queue.popleft()
        fid = str(finding["id"])
        inv_dir = where[fid]
        if defers < _MAX_DEFERS and queue and cache.pending_ns(inv_dir) > 0:
            queue.append((finding, defers + 1))
            continue
        try:
            state, row, _ts = check(inv_dir, fid)
        except (inv_store.StoreBusyError, OSError) as exc:
            report["failed"] += 1
            logger.warning("index: could not check %s before upsert: %r", fid, exc)
            continue
        if state != "indexable":
            report[f"skipped_now_{state}"] += 1
            continue
        # The current row, not the snapshot: a promote since then changed its payload.
        text = str(row.get("text") or "")
        if not text:
            report["failed"] += 1
            continue
        try:
            ok = qdrant_ops._qdrant_upsert(fid, text, row) is True
        except Exception:
            ok = False
        if not ok:
            # Nothing was written, so there is nothing to roll back.
            report["failed"] += 1
            continue
        try:
            _settle(cache, inv_dir, waited)
            with _investigation_lock(inv_dir):
                state, _row, ts = cache.state(inv_dir, fid)
                if state == "retracted":
                    # What memory_retract does to an indexed finding: flag, keep the point.
                    client.set_payload(collection_name=col,
                                       payload={"retracted": True, "retracted_at": ts},
                                       points=[fid], wait=True)
                    report["flagged_now_retracted"] += 1
                    continue
                if state != "indexable":
                    # A plain id list: no qdrant_client import needed here.
                    client.delete(collection_name=col, points_selector=[fid], wait=True)
                    report[f"rolled_back_now_{state}"] += 1
                    continue
        except Exception as exc:
            # The point may now index a cold or retracted finding: say so, the
            # next pass cannot see it as missing.
            report["failed"] += 1
            report.setdefault("unverified", []).append(fid)
            logger.warning("index: could not re-check %s after upsert: %r", fid, exc)
            continue
        report["applied"] += 1
    if report["failed"]:
        report.update(status="degraded", detail="Some missing findings could not be indexed.")
    return report


# --- pass: tags -------------------------------------------------------------

_TAG_PROMPT = (
    "You are labelling an engineering finding with tags from a fixed vocabulary.\n\n"
    "VOCABULARY (the only permitted values):\n{vocab}\n\n"
    "FINDING:\n{text}\n\n"
    "Pick the 1-4 vocabulary terms that genuinely describe this finding. If none fit, "
    "return an empty list. Do not invent terms. Do not explain.\n"
    'Output exactly one JSON object of the form {{"tags": ["term", "term"]}} and nothing else.\n'
    'Example output: {{"tags": ["mqtt", "wiring-gap"]}}'
)


def _parse_tags(raw: str) -> Optional[list]:
    """Pull a tag list out of a small model's JSON; `None` means unparseable.

    A 3B model asked for `{"tags": [...]}` may answer with a bare list or put
    the list under another key. Accept those shapes, but still run every term
    through the downstream vocabulary filter.
    """
    try:
        obj = json.loads(raw or "")
    except ValueError:
        return None
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("tags"), list):
            return obj["tags"]
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
    return None


def build_vocabulary(findings: Iterable[dict], min_uses: int = 5, top_n: int = 60) -> list[str]:
    """Return the tags that carry signal: tags reused across the corpus.

    On this corpus, 4,267 distinct tags exist and 2,809 are single-use, so the
    raw tag set behaves more like free text than a vocabulary. Repeated terms are
    the ones a reader can actually filter on.
    """
    counts: collections.Counter = collections.Counter()
    for f in findings:
        for t in (f.get("tags") or []):
            t = str(t).strip().lower()
            # `dt_*` are per-run provenance stamps, not subject tags.
            if t and not t.startswith("dt_"):
                counts[t] += 1
    return [t for t, n in counts.most_common(top_n) if n >= min_uses]


def pass_tags(limit: Optional[int] = None, gen_fn: Optional[Callable] = None,
              memory_dir: Optional[Path] = None, groom_dir: Optional[Path] = None,
              calibrate: bool = False, seed: int = 0, **_) -> dict:
    """Propose vocabulary tags for untagged findings.

    Proposals only: author tags are evidence of intent, and a 3B model's guess
    must stay distinguishable from them.
    """
    findings = list(iter_findings(memory_dir))
    vocab = build_vocabulary(findings)
    report = {
        "pass": "tags", "corpus": len(findings), "vocabulary": len(vocab),
        "candidates": 0, "proposed": 0, "status": "ok",
    }
    if not vocab:
        report.update(status="degraded", detail="no vocabulary could be derived")
        return report

    if calibrate:
        # Same holdout protocol as `knn_tags --calibrate`, so methods share a scale.
        candidates = [f for f in findings
                      if f.get("text") and set(_tags_of(f)) & set(vocab)]
        random.Random(seed).shuffle(candidates)
    else:
        candidates = [f for f in findings if not (f.get("tags") or []) and f.get("text")]
    report["candidates"] = len(candidates)
    if limit:
        candidates = candidates[:limit]
    if not candidates:
        return report

    if gen_fn is None:
        try:
            import batched_gen
            gen_fn = lambda prompts: batched_gen.generate_batch(  # noqa: E731
                prompts, model=GROOM_MODEL, max_tokens=96, fmt="json")
        except Exception as exc:
            report.update(status="degraded", detail=f"no generation tier: {exc!r}")
            return report

    vocab_block = ", ".join(vocab)
    vocab_set = set(vocab)
    proposals = []
    # Count per cause: generation errors and declined answers are different zeros.
    rej = collections.Counter()
    scored: list = []

    for i in range(0, len(candidates), GROOM_BATCH):
        chunk = candidates[i:i + GROOM_BATCH]
        prompts = [
            _TAG_PROMPT.format(vocab=vocab_block, text=str(f.get("text"))[:1200])
            for f in chunk
        ]
        try:
            results = gen_fn(prompts)
        except Exception:
            rej["generation_error"] += len(chunk)
            continue
        for finding, res in zip(chunk, results or []):
            if not (res or {}).get("ok"):
                rej["generation_failed"] += 1
                continue
            tags = _parse_tags(res.get("text") or "")
            if tags is None:
                rej["unparseable"] += 1
                continue
            # Drop out-of-vocabulary terms; do not widen the supplied vocabulary.
            if not tags:
                rej["declined"] += 1        # the model saw no fitting term — a real answer
                continue
            kept = [t for t in (str(x).strip().lower() for x in tags) if t in vocab_set][:4]
            if not kept:
                rej["out_of_vocabulary"] += 1
                continue
            if calibrate:
                truth = set(_tags_of(finding)) & vocab_set
                scored.append(len(set(kept) & truth) / max(len(kept), 1))
                continue
            proposals.append(_proposal(
                "tags", str(finding["id"]), "tags", kept,
                model=GROOM_MODEL,
                investigation_id=finding.get("investigation_id"),
            ))

    report["rejected"] = dict(rej)
    if calibrate:
        report["checked"] = len(scored)
        report["mean_precision"] = round(sum(scored) / max(len(scored), 1), 4)
        report["any_correct_rate"] = round(
            sum(1 for x in scored if x > 0) / max(len(scored), 1), 4)
        return report
    report["generated"] = len(proposals)
    report["proposed"] = write_proposals(proposals, groom_dir)
    return report


# --- pass: recall -----------------------------------------------------------

_QUESTION_PROMPT = (
    "Below is a finding from an engineering investigation. Write ONE short question "
    "that this finding answers — the question someone would type if they wanted this "
    "finding back. Use the finding's own vocabulary. No preamble, no quotes.\n\n"
    "FINDING:\n{text}\n\nQUESTION:"
)


def _rank_of(finding_id: str, results: list) -> Optional[int]:
    for i, row in enumerate(results, start=1):
        if str(row.get("id") or "") == finding_id:
            return i
    return None


def _score(ranks: list, k: int, attempted: int) -> dict:
    hits1 = sum(1 for r in ranks if r == 1)
    hitsk = sum(1 for r in ranks if r is not None and r <= k)
    mrr = sum(1.0 / r for r in ranks if r) / max(attempted, 1)
    return {
        "attempted": attempted,
        "recall_at_1": round(hits1 / max(attempted, 1), 4),
        f"recall_at_{k}": round(hitsk / max(attempted, 1), 4),
        "mrr": round(mrr, 4),
    }


def pass_recall(sample: int = 40, k: int = 5, paraphrase: bool = True,
                gen_fn: Optional[Callable] = None, memory_dir: Optional[Path] = None,
                groom_dir: Optional[Path] = None, search_fn: Optional[Callable] = None,
                seed: int = 0, limit: Optional[int] = None, rerank: bool = True,
                **_) -> dict:
    """Ask the retriever for findings it already holds and measure the return path.

    Keep two probes separate because they fail for different reasons:
      identity   the query is the finding text itself. A miss here is wiring:
                 wrong embedder, wrong width, or an unqueryable collection.
                 No model is involved.
      paraphrase the query is a model-written question derived from the finding.
                 A miss here with identity intact is semantic reach, not breakage.

    Sample only findings that are actually indexed; otherwise this just measures
    the index gap that `index` already reports.
    """
    sample = limit or sample          # --limit is the CLI's name for the sample size
    report = {"pass": "recall", "k": k, "sample": sample, "rerank": rerank, "status": "ok"}

    client, col, refusal = connect(write=False)
    if refusal:
        report.update(**refusal)
        return report
    import qdrant_ops

    by_id = {}
    for f in iter_findings(memory_dir):
        fid = f.get("id")
        if fid and (f.get("text") or "").strip():
            by_id[str(fid)] = f
    try:
        live = sorted(indexed_ids(client, col) & set(by_id))
    except Exception as exc:
        report.update(status="degraded", detail=f"scroll failed: {exc!r}")
        return report

    report["indexed_with_text"] = len(live)
    if not live:
        report.update(status="degraded", detail="nothing indexed to probe")
        return report

    rnd = random.Random(seed)
    chosen = rnd.sample(live, min(sample, len(live)))
    search = search_fn or (
        lambda q: qdrant_ops._qdrant_similarity_search(q, limit=k, rerank=rerank,
                                                       conn=(client, col)))

    ident_ranks, errors = [], 0
    for fid in chosen:
        try:
            res = search(str(by_id[fid]["text"])[:1000])
        except Exception:
            errors += 1
            continue
        if not (res or {}).get("ok"):
            errors += 1
            continue
        ident_ranks.append(_rank_of(fid, res.get("results") or []))
    report["search_errors"] = errors
    report["identity"] = _score(ident_ranks, k, len(ident_ranks))
    if not ident_ranks:
        # If every probe raised, `recall_at_1=0.0` would misreport a dead GPU as retrieval collapse.
        report.update(status="degraded",
                      detail=f"all {errors} probe search(es) failed — no measurement taken")
        return report

    if not paraphrase:
        _append_recall(report, groom_dir)
        return report

    if gen_fn is None:
        try:
            import batched_gen
            gen_fn = lambda prompts: batched_gen.generate_batch(  # noqa: E731
                prompts, model=GROOM_MODEL, max_tokens=64)
        except Exception as exc:
            report["paraphrase"] = {"status": "degraded", "detail": f"no generation tier: {exc!r}"}
            _append_recall(report, groom_dir)
            return report

    para_ranks, unusable = [], 0
    for i in range(0, len(chosen), GROOM_BATCH):
        chunk = chosen[i:i + GROOM_BATCH]
        prompts = [_QUESTION_PROMPT.format(text=str(by_id[f]["text"])[:1000]) for f in chunk]
        try:
            gen = gen_fn(prompts)
        except Exception:
            unusable += len(chunk)
            continue
        for fid, g in zip(chunk, gen or []):
            question = (g or {}).get("text", "").strip()
            if not (g or {}).get("ok") or len(question) < 8:
                unusable += 1
                continue
            try:
                res = search(question)
            except Exception:
                unusable += 1
                continue
            if not (res or {}).get("ok"):
                unusable += 1
                continue
            para_ranks.append(_rank_of(fid, res.get("results") or []))
    report["paraphrase"] = {**_score(para_ranks, k, len(para_ranks)), "unusable": unusable}

    _append_recall(report, groom_dir)
    return report


def _append_recall(report: dict, groom_dir: Optional[Path] = None) -> None:
    """Append one row per run; the trend matters more than any single value."""
    root = groom_dir or GROOM_DIR
    try:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "recall.jsonl", "a") as fh:
            fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                                 **report}) + "\n")
    except OSError:
        pass


# --- pass: knn_tags ---------------------------------------------------------

def _tags_of(row: dict) -> list:
    """Normalized payload tags. Some writers store them as a comma-joined string."""
    raw = row.get("tags")
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, list):
        return []
    return [t for t in (str(x).strip().lower() for x in raw) if t and not t.startswith("dt_")]


def _knn_vote(neighbours: list, self_id: str, vocab: set, min_weight: float) -> list:
    """Run a similarity-weighted tag vote over retrieved neighbours.

    Weight by score, not count, so one very close neighbour can carry a tag that
    several weak neighbours cannot. That is the point of using embeddings here.
    """
    weights: dict = {}
    for row in neighbours:
        if str(row.get("id") or "") == self_id:
            continue
        score = float(row.get("score") or 0.0)
        if score <= 0:
            continue
        for tag in _tags_of(row):
            if vocab and tag not in vocab:
                continue
            weights[tag] = weights.get(tag, 0.0) + score
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    return [(t, round(w, 4)) for t, w in ranked if w >= min_weight]


def pass_knn_tags(limit: Optional[int] = None, k: int = 8, min_weight: float = 1.0,
                  max_tags: int = 3, calibrate: bool = False, seed: int = 0,
                  memory_dir: Optional[Path] = None, groom_dir: Optional[Path] = None,
                  search_fn: Optional[Callable] = None, **_) -> dict:
    """Transfer tags from a finding's nearest tagged neighbours.

    No generation is involved. Embeddings are already in the index, author tags
    are the labels, and the method is deterministic, so unlike a model guess it
    can be scored against held-out truth before promotion. `calibrate=True`
    hides existing tags, re-derives them from neighbours, and reports agreement.
    """
    report = {"pass": "knn_tags", "k": k, "min_weight": min_weight,
              "calibrate": calibrate, "status": "ok"}

    findings = list(iter_findings(memory_dir))
    vocab = set(build_vocabulary(findings))
    report["vocabulary"] = len(vocab)
    if not vocab:
        report.update(status="degraded", detail="no vocabulary could be derived")
        return report

    if search_fn is None:
        client, col, refusal = connect(write=False)
        if refusal:
            report.update(**refusal)
            return report
        import qdrant_ops
        search_fn = lambda q: qdrant_ops._qdrant_similarity_search(  # noqa: E731
            q, limit=k + 1, rerank=False, conn=(client, col))

    if calibrate:
        subjects = [f for f in findings
                    if f.get("text") and set(_tags_of(f)) & vocab]
        rnd = random.Random(seed)
        rnd.shuffle(subjects)
    else:
        subjects = [f for f in findings if f.get("text") and not _tags_of(f)]
    report["candidates"] = len(subjects)
    if limit:
        subjects = subjects[:limit]

    proposals, agree, checked = [], [], 0
    for f in subjects:
        try:
            res = search_fn(str(f["text"])[:1000])
        except Exception:
            continue
        if not (res or {}).get("ok"):
            continue
        voted = _knn_vote(res.get("results") or [], str(f.get("id") or ""), vocab, min_weight)
        picked = [t for t, _w in voted[:max_tags]]

        if calibrate:
            truth = set(_tags_of(f)) & vocab
            if not truth:
                continue
            checked += 1
            agree.append(len(set(picked) & truth) / max(len(picked), 1) if picked else 0.0)
            continue

        if picked:
            proposals.append(_proposal(
                "knn_tags", str(f["id"]), "tags", picked,
                model=None, score=voted[0][1],
                method=f"knn/{k}", investigation_id=f.get("investigation_id"),
            ))

    if calibrate:
        report["checked"] = checked
        report["mean_precision"] = round(sum(agree) / max(checked, 1), 4)
        report["exact_or_partial_hit_rate"] = round(
            sum(1 for a in agree if a > 0) / max(checked, 1), 4)
        return report

    report["generated"] = len(proposals)
    report["proposed"] = write_proposals(proposals, groom_dir)
    return report


# --- pass: codelink ---------------------------------------------------------

# Identifier-shaped tokens: snake_case, CamelCase, dotted paths, File.ext.
_IDENT_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]{3,}\b")

# Words that look like identifiers to a regex and like noise to a reader.
_IDENT_STOP = frozenset({
    "which", "there", "these", "those", "where", "while", "would", "could",
    "should", "because", "before", "after", "every", "never", "always", "still",
    "value", "values", "return", "returns", "error", "errors", "false", "true",
    "none", "null", "class", "function", "method", "module", "import", "input",
    "output", "result", "results", "state", "check", "checks", "count", "counts",
    "under", "above", "below", "about", "against", "without", "within", "into",
    "test", "tests", "code", "path", "paths", "file", "files", "line", "lines",
    "data", "type", "types", "name", "names", "call", "calls", "read", "write",
})


def _is_distinctive(tok: str) -> bool:
    """Decide whether `tok` looks like a real symbol, not just a word.

    This is measured, not guessed: live calibration linked plain words like
    `device`, `roll`, `train`, `report`, `baseline`, and `confirmed` to real
    symbols somewhere in an 11k-symbol, three-language graph. Bare lowercase
    words are weak evidence; structure matters: underscore, internal case
    change, or enough length. This matches `code_memory_relink`'s conservative
    idea of "distinctive".
    """
    if "_" in tok:
        return True
    if any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok):
        return True
    return len(tok) >= 12


def _candidate_symbols(text: str, index: dict) -> tuple:
    """Return `(unique_hits, ambiguous_hits)` for identifier-shaped tokens.

    A token naming exactly one symbol is evidence. A token naming several is a
    question, so send it to the model instead of guessing. That asymmetry is the
    design.
    """
    unique, ambiguous = {}, {}
    for raw in set(_IDENT_RE.findall(text or "")):
        tok = raw.split(".")[-1]
        if len(tok) < 4 or tok.lower() in _IDENT_STOP or not _is_distinctive(tok):
            continue
        hits = index.get(tok) or []
        if len(hits) == 1:
            unique[tok] = hits[0]
        elif 1 < len(hits) <= 8:
            ambiguous[tok] = hits
    return unique, ambiguous


_DISAMBIGUATE_PROMPT = (
    "A finding mentions the symbol `{token}`. Several symbols share that name.\n\n"
    "FINDING:\n{text}\n\nCANDIDATES:\n{options}\n\n"
    "Which candidate does the finding mean? Answer with the number alone, or 0 if "
    "the finding is not about any of them."
)


def pass_codelink(limit: Optional[int] = None, calibrate: bool = False,
                  gen_fn: Optional[Callable] = None, symbols_fn: Optional[Callable] = None,
                  linked_fn: Optional[Callable] = None, memory_dir: Optional[Path] = None,
                  groom_dir: Optional[Path] = None, **_) -> dict:
    """Propose `Finding -> CodeSymbol` links the strict lexical linker skips.

    `code_memory_relink` is precision-first and reaches 180 of 2,634 findings.
    This pass adds the two things it avoids: treating uniquely resolved tokens as
    evidence even when they are not "distinctive" by its rules, and sending
    genuinely ambiguous tokens to the local model with candidate file paths.
    Proposals only: a wrong code link is worse than none because it survives as
    provenance.
    """
    report = {"pass": "codelink", "calibrate": calibrate, "status": "ok"}

    if symbols_fn is None or linked_fn is None:
        try:
            from graph.ladybug_store import LadybugStore
            ks = LadybugStore(str((memory_dir or MEMORY_DIR) / "graph.ladybug"))
            if not ks.readable_probe():
                report.update(status="degraded", detail="graph store unreadable")
                return report
            symbols_fn = symbols_fn or (lambda: ks._rows(
                "MATCH (s:CodeSymbol) RETURN s.name, s.id, s.file"))
            linked_fn = linked_fn or (lambda: ks._rows(
                "MATCH (f:Finding)-[:REFERENCES]->(s:CodeSymbol) RETURN f.id, s.id"))
        except Exception as exc:
            report.update(status="degraded", detail=f"graph unavailable: {exc!r}")
            return report

    index: dict = {}
    where: dict = {}
    try:
        for name, sid, sfile in symbols_fn():
            index.setdefault(str(name), []).append(str(sid))
            where[str(sid)] = str(sfile or "")
    except Exception as exc:
        report.update(status="degraded", detail=f"symbol read failed: {exc!r}")
        return report
    report["symbols"] = len(where)

    already: dict = {}
    try:
        for fid, sid in linked_fn():
            already.setdefault(str(fid), set()).add(str(sid))
    except Exception as exc:
        report.update(status="degraded", detail=f"link read failed: {exc!r}")
        return report
    report["already_linked"] = len(already)

    findings = [f for f in iter_findings(memory_dir) if f.get("text") and f.get("id")]
    if calibrate:
        subjects = [f for f in findings if str(f["id"]) in already]
    else:
        subjects = [f for f in findings if str(f["id"]) not in already]
    report["candidates"] = len(subjects)
    if limit:
        subjects = subjects[:limit]

    proposals, hits, checked, ambiguous_total = [], [], 0, 0
    for f in subjects:
        unique, ambiguous = _candidate_symbols(str(f["text"]), index)
        ambiguous_total += len(ambiguous)
        picked = dict(unique)

        if ambiguous and gen_fn is not None:
            toks = list(ambiguous)[:4]
            prompts = []
            for tok in toks:
                opts = "\n".join(
                    f"{i}. {where.get(sid, '?')}" for i, sid in enumerate(ambiguous[tok], 1))
                prompts.append(_DISAMBIGUATE_PROMPT.format(
                    token=tok, text=str(f["text"])[:600], options=opts))
            try:
                answers = gen_fn(prompts)
            except Exception:
                answers = []
            for tok, ans in zip(toks, answers or []):
                if not (ans or {}).get("ok"):
                    continue
                digits = "".join(ch for ch in (ans.get("text") or "") if ch.isdigit())
                if not digits:
                    continue
                choice = int(digits[:2])
                if 1 <= choice <= len(ambiguous[tok]):
                    picked[tok] = ambiguous[tok][choice - 1]

        if calibrate:
            truth = already.get(str(f["id"]), set())
            if not truth:
                continue
            checked += 1
            got = set(picked.values())
            hits.append(len(got & truth) / max(len(got), 1) if got else 0.0)
            continue

        if picked:
            proposals.append(_proposal(
                "codelink", str(f["id"]), "code_refs",
                [{"token": t, "symbol_id": sid, "file": where.get(sid, "")}
                 for t, sid in picked.items()],
                model=GROOM_MODEL if ambiguous and gen_fn else None,
                investigation_id=f.get("investigation_id"),
            ))

    report["ambiguous_tokens"] = ambiguous_total
    if calibrate:
        report["checked"] = checked
        report["mean_precision"] = round(sum(hits) / max(checked, 1), 4)
        report["any_correct_rate"] = round(
            sum(1 for h in hits if h > 0) / max(checked, 1), 4)
        return report

    report["generated"] = len(proposals)
    report["proposed"] = write_proposals(proposals, groom_dir)
    return report


def pass_verify(limit: Optional[int] = None, memory_dir: Optional[Path] = None,
                verify_fn: Optional[Callable] = None,
                gen_probe: Optional[Callable] = None, **_) -> dict:
    """Batch adversarial-verify open findings, one investigation at a time.

    investigation_verify_all is a correct, exposed tool that had never been
    invoked: finding_verifications.jsonl held 0 records across 131
    investigations (#194). Nothing was broken — nothing had ever called it.

    Safe unattended because it is append-only to a SEPARATE file and explicitly
    not a lifecycle change: a verdict is recorded as a verification note and does
    not overwrite a finding's resolution. Bounded per run so a nightly pass
    cannot turn into an unbounded model spend.
    """
    report = {"pass": "verify", "status": "ok"}
    budget = int(limit or VERIFY_MAX_PER_RUN)

    # verify_finding is fail-open: with the model down every finding lands uncertain/0.0 on disk.
    if gen_probe is None:
        def gen_probe():
            sys.path.insert(0, str(_REPO / "mcp"))
            from llm_local import generate
            return bool(generate("Reply with OK.", max_tokens=8).get("ok"))
    try:
        if not gen_probe():
            report.update(status="degraded",
                          detail="generation backend is not answering; skipping rather "
                                 "than writing uncertain/0.0 verdicts for every finding")
            return report
    except Exception as exc:
        report.update(status="degraded", detail=f"generation probe failed: {exc!r}")
        return report

    if verify_fn is None:
        try:
            sys.path.insert(0, str(_REPO / "mcp"))
            import server as _server
            verify_fn = _server.investigation_verify_all
        except Exception as exc:
            report.update(status="degraded",
                          detail=f"cannot import the verifier: {exc!r}")
            return report

    root = memory_dir or MEMORY_DIR
    checked = verified = 0
    errors = 0
    for inv_dir in sorted(root.glob("*/findings.jsonl")):
        if checked >= budget:
            break
        inv = inv_dir.parent.name
        # Skip investigations already carrying verdicts so repeated runs advance the corpus.
        if (inv_dir.parent / "finding_verifications.jsonl").exists():
            continue
        try:
            raw = verify_fn(investigation_id=inv, limit=VERIFY_PER_INVESTIGATION)
            payload = json.loads(raw) if isinstance(raw, str) else (raw or {})
            n = len(payload.get("results") or payload.get("verifications") or [])
            verified += n
            checked += 1
        except Exception as exc:
            errors += 1
            logger.debug("verify: %s failed: %r", inv, exc)
    report.update(investigations_checked=checked, findings_verified=verified,
                  errors=errors, budget=budget)
    if errors and not checked:
        report.update(status="degraded", detail=f"every attempt failed ({errors})")
    return report


def pass_reflect(limit: Optional[int] = None, seed_fn: Optional[Callable] = None,
                 tick_fn: Optional[Callable] = None, **_) -> dict:
    """Seed and tick the bounded self-reflection queue.

    The loop had never ticked (#194) and no state file existed, so its queue was
    never seeded — not because it lacks input: this host carries 25 copilot
    session-state files, 3 process logs and 15 Claude Code project logs.

    Safe unattended for two reasons that are worth stating, because a cron job
    that manufactures findings is otherwise exactly what this project spent a
    session learning not to build. Findings land in ONE dedicated investigation
    ("Copilot self-reflection loop"), not scattered through the corpus. And the
    tick is deterministic parsing with no model call, bounded by max_items and
    max_lines_per_file.
    """
    report = {"pass": "reflect", "status": "ok"}
    if seed_fn is None or tick_fn is None:
        try:
            sys.path.insert(0, str(_REPO / "mcp"))
            import server as _server
            seed_fn = seed_fn or _server.reflection_loop_seed
            tick_fn = tick_fn or _server.reflection_loop_tick
        except Exception as exc:
            report.update(status="degraded",
                          detail=f"cannot import the reflection loop: {exc!r}")
            return report
    try:
        seeded = json.loads(seed_fn())
        report["queued"] = seeded.get("queued", seeded.get("queue_size"))
    except Exception as exc:
        report.update(status="degraded", detail=f"seed failed: {exc!r}")
        return report
    try:
        ticked = json.loads(tick_fn(max_items=int(limit or REFLECT_MAX_ITEMS)))
        report["processed_items"] = ticked.get("processed_items", 0)
        report["findings_written"] = ticked.get("findings_written", 0)
        # remaining_queue, NOT queue_size: tick emits queue_size only on the empty-queue return.
        if "remaining_queue" in ticked:
            report["remaining_queue"] = ticked["remaining_queue"]
    except Exception as exc:
        report.update(status="degraded", detail=f"tick failed: {exc!r}")
    return report


def _summarisable(inv_dir: Path) -> bool:
    """True if the investigation holds at least one record worth summarising.

    findings.jsonl also carries text-less access rows, so a file that is not
    empty is not the same as an investigation with findings.
    """
    fj = inv_dir / "findings.jsonl"
    if not fj.exists():
        return False
    # investigation_reflect drops retracted findings, so counting them asks for a summary of nothing.
    retracted = set()
    rj = inv_dir / "retractions.jsonl"
    if rj.exists():
        try:
            with rj.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and rec.get("active") and rec.get("finding_id"):
                        retracted.add(str(rec["finding_id"]))
        except OSError:
            pass
    try:
        with fj.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if (rec.get("record_type") or rec.get("type") or "") == "access":
                    continue
                if str(rec.get("id", "")) in retracted:
                    continue
                if str(rec.get("text", "")).strip():
                    return True
    except OSError:
        return False
    return False


def _has_llm_summary(manifest: dict) -> bool:
    """True only for a MODEL-authored summary.

    investigation_reflect always persists something: when the model is
    unavailable it falls back to a deterministic stub built from the last few
    findings. Treating that stub as "done" would let one run with the backend
    down permanently mark every investigation as summarised, which is the shape
    of failure this tier exists to catch. The stub's paragraph is recognisable.
    """
    if not manifest.get("summary_l1"):
        return False
    l2 = str(manifest.get("summary_l2") or "").strip()
    if not l2 or re.match(r"^Investigation with \d+ finding", l2):
        return False
    return True


def pass_summaries(limit: Optional[int] = None, memory_dir: Optional[Path] = None,
                   reflect_fn: Optional[Callable] = None,
                   gen_probe: Optional[Callable] = None, **_) -> dict:
    """Fill in the per-investigation summaries that investigation_load asks for.

    The summary ladder lives inside investigation_reflect, and that tool had
    never been called: 6 of 142 manifests carried a summary while 7 of 15 real
    investigation_load calls asked for fidelity=summary or brief. The generator
    exists and works; nothing drove it.

    Safe unattended: it writes only summary_l1/summary_l2 on the manifest, never
    findings, and it is bounded per run. Investigations that already carry a
    model-authored summary are skipped, so repeated runs advance the backlog
    instead of re-spending on the same ones.
    """
    report = {"pass": "summaries", "status": "ok"}
    budget = int(limit or SUMMARY_MAX_PER_RUN)

    # Same guard as pass_verify: with the backend down the ladder writes its deterministic stub.
    if gen_probe is None:
        def gen_probe():
            sys.path.insert(0, str(_REPO / "mcp"))
            from llm_local import generate
            return bool(generate("Reply with OK.", max_tokens=8).get("ok"))
    try:
        if not gen_probe():
            report.update(status="degraded",
                          detail="generation backend is not answering; skipping rather "
                                 "than stamping a deterministic stub on every manifest")
            return report
    except Exception as exc:
        report.update(status="degraded", detail=f"generation probe failed: {exc!r}")
        return report

    if reflect_fn is None:
        try:
            sys.path.insert(0, str(_REPO / "mcp"))
            import server as _server
            reflect_fn = _server.investigation_reflect
        except Exception as exc:
            report.update(status="degraded",
                          detail=f"cannot import investigation_reflect: {exc!r}")
            return report

    root = Path(memory_dir or MEMORY_DIR)
    done = skipped = errors = empty = 0
    for man_path in sorted(root.glob("*/manifest.json")):
        if done >= budget:
            break
        try:
            manifest = json.loads(man_path.read_text())
        except Exception:
            errors += 1
            continue
        if _has_llm_summary(manifest):
            skipped += 1
            continue
        # Nothing to summarise is not a failure; a permanently degraded pass is one nobody reads.
        if not _summarisable(man_path.parent):
            empty += 1
            continue
        inv = manifest.get("investigation_id") or man_path.parent.name
        try:
            reflect_fn(investigation_id=inv)
        except Exception:
            errors += 1
            continue
        # Confirm the model actually authored one; a stub means it did not.
        try:
            if _has_llm_summary(json.loads(man_path.read_text())):
                done += 1
            else:
                errors += 1
        except Exception:
            errors += 1
    report.update(summarised=done, already_had=skipped, nothing_to_say=empty,
                  errors=errors, budget=budget)
    if errors and not done:
        report.update(status="degraded",
                      detail=f"{errors} investigations errored and none were summarised")
    return report


# --- audit_retention ----------------------------------------------------------

AUDIT_DISPATCH_RETENTION_DAYS = 14
AUDIT_LONG_RETENTION_DAYS = 90


def _audit_days(env: str, key: str, default: int) -> int:
    raw = os.environ.get(env, "").strip()
    if not raw:
        try:
            import backends
            raw = str(backends._cfg("audit", key, "") or "").strip()
        except Exception as exc:
            logger.debug("audit_retention: [audit].%s unreadable: %r", key, exc)
            raw = ""
    try:
        return max(1, int(raw)) if raw else default
    except ValueError:
        return default


# How long the retention pass waits for a findings.jsonl held by an in-flight append before giving up on it.
_AUDIT_FINDINGS_LOCK_TIMEOUT_S = 10.0


def _receipt_ids_in(rec) -> set:
    meta = rec.get("metadata") if isinstance(rec, dict) else None
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = None
    ids = meta.get("receipt_ids") if isinstance(meta, dict) else None
    return {str(rid).strip() for rid in ([ids] if isinstance(ids, str) else ids if isinstance(ids, (list, tuple))
                                         else []) if str(rid).strip()}


class _Citations:
    """Receipt ids cited by findings, re-read per findings.jsonl when that file changes.

    Each file is read under the store's lock (shared on POSIX), waiting up to _AUDIT_FINDINGS_LOCK_TIMEOUT_S for an
    in-flight append. A file that still cannot be read is listed in ``unreadable``: its citations are unknown, so
    the caller must not drop anything on their account. The silent-skip reader this replaces let --apply delete a
    cited receipt whenever findings.jsonl was locked (msvcrt locks are mandatory on Windows).
    """

    def __init__(self, root: Path):
        self.root = root
        self._by_file: dict = {}       # path -> (stamp, ids)
        self.unreadable: list = []

    def refresh(self) -> set:
        import inv_store

        unreadable = []
        seen = set()
        for path in sorted(self.root.glob("*/findings.jsonl")):
            seen.add(path)
            try:
                st = path.stat()
                stamp = (st.st_mtime_ns, st.st_size)
                if self._by_file.get(path, (None,))[0] == stamp:
                    continue
                with inv_store._locked_file(path, "r", exclusive=False,
                                            timeout_s=_AUDIT_FINDINGS_LOCK_TIMEOUT_S) as fh:
                    lines = fh.read().splitlines()
            except (OSError, inv_store.StoreBusyError) as exc:
                logger.warning("audit_retention: findings unreadable, citations unknown: %s: %r", path, exc)
                unreadable.append(str(path))
                self._by_file.pop(path, None)
                continue
            ids: set = set()
            for line in lines:
                try:
                    ids |= _receipt_ids_in(json.loads(line)) if line.strip() else set()
                except ValueError:
                    continue
            self._by_file[path] = (stamp, ids)
        for gone in set(self._by_file) - seen:
            self._by_file.pop(gone, None)
        self.unreadable = unreadable
        return self.ids()

    def ids(self) -> set:
        out: set = set()
        for _stamp, ids in self._by_file.values():
            out |= ids
        return out


def _row_epoch(row: dict) -> Optional[float]:
    ts = row.get("created_at_ts")
    if isinstance(ts, (int, float)):
        return float(ts)
    raw = row.get("ts")
    if isinstance(raw, str) and raw:
        try:
            from datetime import datetime, timezone
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None
    return None


def pass_audit_retention(apply: bool = False, memory_dir: Optional[Path] = None,
                         now: Optional[float] = None, **_) -> dict:
    """Drop expired audit rows from the global daily logs and each investigation's audit.jsonl.

    Dispatch receipts (source "tool_dispatch", one per tool call) are kept
    LOCI_AUDIT_RETENTION_DAYS / [audit].retention_days (default 14); every other
    row -- hand-written audit_log receipts, route traces -- is kept
    LOCI_AUDIT_LONG_RETENTION_DAYS / [audit].long_retention_days (default 90).
    A row whose receipt_id any finding cites in metadata.receipt_ids is never
    dropped, and a row without a readable timestamp is kept.

    Dry run unless ``apply``: files are only read, and nothing connects to Qdrant.
    With ``apply`` each file is re-read and rewritten in place under the same
    exclusive lock the server's appends take, so a concurrent append is not lost,
    and the citations are re-read under that lock just before the rewrite, so a
    finding stored during the pass still protects the receipt it cites.

    Findings are read under the store's lock. If any findings.jsonl stays
    unreadable (an append holding it past _AUDIT_FINDINGS_LOCK_TIMEOUT_S), its
    citations are unknown: --apply stops rewriting (status "aborted", the files are
    in ``unreadable_findings``); a dry run reports "degraded".
    """
    root = Path(memory_dir or MEMORY_DIR)
    clock = time.time() if now is None else float(now)
    dispatch_days = _audit_days("LOCI_AUDIT_RETENTION_DAYS", "retention_days", AUDIT_DISPATCH_RETENTION_DAYS)
    long_days = _audit_days("LOCI_AUDIT_LONG_RETENTION_DAYS", "long_retention_days", AUDIT_LONG_RETENTION_DAYS)
    citations = _Citations(root)
    cited = citations.refresh()
    counts = {"dropped_dispatch": 0, "dropped_other": 0, "kept_cited": 0, "kept": 0}

    def _keep(row) -> bool:
        if not isinstance(row, dict):
            counts["kept"] += 1
            return True
        if row.get("receipt_id") in cited:
            counts["kept_cited"] += 1
            return True
        epoch = _row_epoch(row)
        if epoch is not None:
            dispatch = row.get("source") == "tool_dispatch"
            limit = dispatch_days if dispatch else long_days
            if clock - epoch > limit * 86400:
                counts["dropped_dispatch" if dispatch else "dropped_other"] += 1
                return False
        counts["kept"] += 1
        return True

    def _filter(lines: list) -> list:
        out = []
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                out.append(line)      # never drop what we cannot read
                continue
            if _keep(row):
                out.append(line)
        return out

    files = sorted((root.parent / "audit").glob("*.jsonl")) + sorted(root.glob("*/audit.jsonl"))
    errors = 0
    rewritten = 0
    aborted = bool(apply and citations.unreadable)
    if aborted:
        logger.warning("audit_retention: --apply aborted, findings unreadable: %s", citations.unreadable)
    for path in files if not aborted else ():
        try:
            if not apply:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    _filter(fh.read().splitlines(keepends=True))
                continue
            from inv_store import _jsonl_cache_invalidate, _locked_file
            with _locked_file(path, "r+", exclusive=True) as fh:
                # Re-read the citations now, under this file's lock: a finding stored since the pass started may
                # cite a receipt in this file. Stop rewriting if a findings file has become unreadable.
                cited = citations.refresh()
                if citations.unreadable:
                    aborted = True
                    logger.warning("audit_retention: --apply aborted at %s, findings unreadable: %s",
                                   path, citations.unreadable)
                    break
                lines = fh.read().splitlines(keepends=True)
                kept = _filter(lines)
                if len(kept) != len([ln for ln in lines if ln.strip()]):
                    fh.seek(0)
                    fh.write("".join(ln if ln.endswith("\n") else ln + "\n" for ln in kept))
                    fh.truncate()
                    rewritten += 1
            _jsonl_cache_invalidate(str(path))
        except Exception as exc:
            errors += 1
            logger.warning("audit_retention: %s: %r", path, exc)
    report = {"pass": "audit_retention", "status": "ok", "applied": bool(apply) and not aborted,
              "files": len(files), "files_rewritten": rewritten, "dispatch_days": dispatch_days, "long_days": long_days,
              "cited_receipts": len(cited), "unreadable_findings": list(citations.unreadable),
              "errors": errors, **counts}
    if aborted:
        report.update(status="aborted",
                      detail=f"findings unreadable, citations unknown; nothing more rewritten: {citations.unreadable}")
    elif citations.unreadable:
        report.update(status="degraded", detail=f"findings unreadable, citations unknown: {citations.unreadable}")
    elif errors and errors == len(files):
        report.update(status="degraded", detail=f"every audit file failed ({errors})")
    return report


PASSES = {
    "index": {"fn": pass_index, "applyable": True},
    "tags": {"fn": pass_tags, "applyable": False},
    "recall": {"fn": pass_recall, "applyable": False},
    "knn_tags": {"fn": pass_knn_tags, "applyable": False},
    "codelink": {"fn": pass_codelink, "applyable": False},
    "verify": {"fn": pass_verify, "applyable": False},
    "reflect": {"fn": pass_reflect, "applyable": False},
    "summaries": {"fn": pass_summaries, "applyable": False},
    "audit_retention": {"fn": pass_audit_retention, "applyable": True},
}


def _positive_int(raw: str) -> int:
    """argparse type for --limit: 0 or a negative would bypass or zero every per-run cap."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--limit must be a positive integer, got {raw!r}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"--limit must be a positive integer, got {value}")
    return value


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("passes", nargs="*", default=["all"],
                    help=f"one or more of: {', '.join(PASSES)}, all")
    ap.add_argument("--apply", action="store_true",
                    help="promote results for passes that allow it (index, audit_retention)")
    ap.add_argument("--limit", type=_positive_int, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-rerank", action="store_true",
                    help="recall: probe the bi-encoder stage alone, without the cross-encoder")
    args = ap.parse_args(argv)
    load_env()

    names = list(PASSES) if (not args.passes or "all" in args.passes) else args.passes
    unknown = [n for n in names if n not in PASSES]
    if unknown:
        print(f"unknown pass(es): {', '.join(unknown)}", file=sys.stderr)
        return 2

    reports = []
    for name in names:
        spec = PASSES[name]
        apply = args.apply and spec["applyable"]
        if args.apply and not spec["applyable"]:
            print(f"[groom] {name}: --apply ignored (proposals only)", file=sys.stderr)
        try:
            reports.append(spec["fn"](apply=apply, limit=args.limit,
                                      rerank=not args.no_rerank))
        except Exception as exc:      # a pass must never take the cron job down
            import traceback
            logger.error("pass %s raised:\n%s", name, traceback.format_exc())
            reports.append({"pass": name, "status": "error", "detail": repr(exc),
                            "traceback": traceback.format_exc()})

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            head = f"[groom] {r['pass']}: {r.get('status')}"
            rest = " ".join(f"{k}={v}" for k, v in r.items()
                            if k not in ("pass", "status") and not isinstance(v, (list, dict)))
            print(f"{head} {rest}".rstrip())
    # Three-way: a scheduler only sees the exit code, and refused/degraded must not read as success.
    if any(r.get("status") == "error" for r in reports):
        return 1
    if any(r.get("status") in ("refused", "degraded") for r in reports):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
