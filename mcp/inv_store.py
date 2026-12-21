"""On-disk investigation storage, split from server.py.

This module owns per-investigation directory layout, JSONL append/read helpers,
manifest load/save with a write-through cache, and small pure helpers shared by
read paths.

The memory root is injected, not imported: server.py passes a lambda closing
over its own global so tests that rebind that root still steer every write.
This module keeps no default root because one missed reference would silently
hit the operator's real store while fail-open behavior hid the mistake.
Everything goes through ``_root()``.
"""
from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

# orjson is 3-5x faster than stdlib json for JSONL hot paths.  Fall back to
# stdlib transparently so the module works without the optional dependency.

# Characters that Python's str.splitlines() treats as line endings but that
# neither orjson nor json.dumps(ensure_ascii=False) escapes automatically:
#   U+0085 NEXT LINE (C1 control code)
#   U+2028 LINE SEPARATOR
#   U+2029 PARAGRAPH SEPARATOR
# Leaving these literal in a JSONL record corrupts the file: splitlines()
# splits the line, and subsequent readers parse the tail as a separate (broken)
# JSON object.  Escape them in both serialisation paths.
_SPLITLINES_ESCAPES = {
    "\x85":   "\\u0085",
    "\u2028": "\\u2028",
    "\u2029": "\\u2029",
}


def _escape_splitlines(s: str) -> str:
    for ch, esc in _SPLITLINES_ESCAPES.items():
        s = s.replace(ch, esc)
    return s


# Stdlib fallback with orjson's accept/reject set: json.loads accepts NaN,
# Infinity, -Infinity, floats or integer literals past DBL_MAX, and lone
# surrogates; orjson rejects them all. Without this a row was a record on an
# install without orjson (CI, which installs `.[test]` and not the `perf`
# extra) and corrupt on one with it. scripts/hooks/session_end_sync.py carries
# the same parser (it runs standalone); mcp/tests/test_wiring_obligation_parity.py
# pins the two together.
_SURROGATE = re.compile("[\ud800-\udfff]")
_ESCAPED_SURROGATE = re.compile(r"\\u[dD][89a-fA-F]")
_SAFE_INT_DIGITS = 308  # every integer of up to 308 digits is below DBL_MAX


def _reject_constant(name):
    raise ValueError(f"non-finite number {name}")


def _finite_float(text):
    value = float(text)
    if math.isinf(value):
        raise ValueError(f"non-finite number {text}")
    return value


def _finite_int(text):
    value = int(text)
    if len(text) > _SAFE_INT_DIGITS:
        try:
            float(value)
        except OverflowError:
            raise ValueError(f"non-finite number {text[:20]}...") from None
    return value


def _may_hold_surrogate(text: str) -> bool:
    if _ESCAPED_SURROGATE.search(text):
        return True
    if text.isascii():
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _has_lone_surrogate(obj) -> bool:
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


_STRICT_DECODER = json.JSONDecoder(parse_constant=_reject_constant, parse_float=_finite_float,
                                   parse_int=_finite_int)


def _finite_or_none(obj):
    """A copy of *obj* with every NaN/Infinity float replaced by None, as orjson
    writes them (null). Dicts, lists and tuples are walked; the input is untouched."""
    if isinstance(obj, float):
        return None if math.isinf(obj) or math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: _finite_or_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_or_none(v) for v in obj]
    return obj


def _dumps_finite(obj, **kw) -> str:
    """json.dumps that writes non-finite floats as null, as orjson does. The
    plain dump runs first; only one that hits a non-finite float pays for the
    _finite_or_none copy. Any other error (a circular reference, say) raises."""
    try:
        return json.dumps(obj, allow_nan=False, **kw)
    except ValueError as e:
        if "Out of range float values" not in str(e):
            raise
    return json.dumps(_finite_or_none(obj), allow_nan=False, **kw)


def _strict_json_loads(text):
    """Stdlib parse with orjson's accept/reject set, used when orjson is absent.

    One known difference stays: an integer literal past 64 bits is kept exact
    here, where orjson returns a float (e.g. 18446744073709551616 ->
    1.8446744073709552e19). Only past DBL_MAX do both reject it. No count or
    filter in this store depends on the type of such a value.
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        text = bytes(text).decode("utf-8")
    obj = _STRICT_DECODER.decode(text)
    if _may_hold_surrogate(text) and _has_lone_surrogate(obj):
        raise ValueError("lone surrogate in string")
    return obj


try:
    import orjson as _orjson

    def _json_loads(b):  # type: ignore[misc]
        return _orjson.loads(b)

    def _json_dumps(obj) -> str:  # type: ignore[misc]
        return _escape_splitlines(_orjson.dumps(obj).decode("utf-8"))

except ImportError:
    _json_loads = _strict_json_loads  # type: ignore[assignment]

    def _json_dumps(obj) -> str:  # type: ignore[misc]
        # orjson writes non-finite floats as null; json.dumps would write NaN,
        # which _strict_json_loads (and orjson) then reject as a corrupt row.
        return _escape_splitlines(_dumps_finite(obj, ensure_ascii=False))

import caller_identity

logger = logging.getLogger("loci-mcp")

_get_memory_dir = None  # injected by register(); returns the memory root Path


def _parse_lock_timeout() -> float:
    raw = str(os.environ.get("LOCI_STORE_LOCK_TIMEOUT_S", "1.5") or "").strip()
    try:
        value = float(raw)
        if value > 0:
            return value
    except (TypeError, ValueError):
        pass
    return 1.5


_STORE_LOCK_TIMEOUT_S = _parse_lock_timeout()
_STORE_LOCK_INITIAL_BACKOFF_S = 0.01
_STORE_LOCK_MAX_BACKOFF_S = 0.1


class StoreBusyError(TimeoutError):
    """Bounded advisory-lock acquisition timed out; caller should retry."""

    def __init__(self, path: Path, *, timeout_s: float, operation: str):
        self.path = Path(path)
        self.timeout_s = float(timeout_s)
        self.operation = str(operation)
        super().__init__(
            f"{self.operation} lock busy for {self.path.name}; retry "
            f"(waited {self.timeout_s:.2f}s)"
        )


_MAX_INVESTIGATION_ID_BYTES = 255


def _root() -> Path:
    """The investigation memory root, resolved through the injected accessor."""
    return _get_memory_dir()


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# Confidence tier ranking — used by investigation_search and _qdrant_similarity_search.
# Defined once here to avoid the same dict appearing inline in multiple functions.
_CONFIDENCE_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2}

# The numeric weight each confidence label carries into a derived_from chain product.
# Lives here, not in server.py, because investigation_tools reads the same chain and
# must not import server.
_CONFIDENCE_TO_NUMERIC: dict[str, float] = {"high": 0.9, "medium": 0.6, "low": 0.3}
_NEUTRAL_NUMERIC_CONFIDENCE = 0.6


def _node_numeric_confidence(node: dict) -> float:
    """The confidence a stored finding contributes to a derived_from chain product.

    Absence is not certainty. Missing ``numeric_confidence`` must not become
    ``1.0``, or the record reads as perfect certainty and stops constraining the
    chain product. Fall back to the record's confidence label, then to the same
    neutral ``0.6`` ``_store_numeric_confidence`` uses when no label exists.
    """
    nc = node.get("numeric_confidence")
    if nc is not None:
        try:
            return max(0.0, min(1.0, float(nc)))
        except (TypeError, ValueError):
            pass
    label = str(node.get("confidence") or "").strip().lower()
    return _CONFIDENCE_TO_NUMERIC.get(label, _NEUTRAL_NUMERIC_CONFIDENCE)


# Finding lifecycle/resolution states. "open" is the default and the implied value for
# any finding record stored before this field existed (absent -> "open"). The three
# resolved states are what exclusion-aware grounding treats as "handled — do not re-report".
_RESOLUTION_STATES: frozenset = frozenset({"open", "fixed", "intentional", "wontfix", "superseded"})


def _summarise_finding(f: dict, *, include_tags: bool = True) -> dict:
    """Compact finding summary for entity-lookup results."""
    out = {
        "finding_id": f.get("id"),
        "investigation_id": f.get("investigation_id"),
        "ts": f.get("ts"),
        "record_type": f.get("record_type") or f.get("type"),
        "confidence": f.get("confidence"),
        "source": f.get("source"),
        "text": str(f.get("text", ""))[:300],
    }
    if include_tags:
        out["tags"] = f.get("tags", [])
    return out


def _distinctive_entity_set(entities: dict | None) -> set[str]:
    """Flatten the server's typed-entity dict to a set of distinctive entity tokens."""
    out: set[str] = set()
    if not isinstance(entities, dict):
        return out
    for bucket in ("ips", "hashes", "cves", "emails", "hostnames"):
        for v in entities.get(bucket, []) or []:
            s = str(v).strip().lower()
            if s:
                out.add(s)
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_INVALID_INVESTIGATION_ID_SENTINELS = frozenset({"undefined", "null", "none"})

# Most filesystems (ext4, APFS, NTFS) cap a single path component at 255 bytes;
# an id at or beyond that raises an OS-level ENAMETOOLONG from Path.mkdir()
# instead of our own clean ValueError. Reject it up front so every caller sees
# the same validation error regardless of the underlying filesystem.
_MAX_INVESTIGATION_ID_BYTES = 255


def _validated_investigation_id(investigation_id: str) -> str:
    if not isinstance(investigation_id, str):
        raise ValueError(f"Invalid investigation_id: {investigation_id!r}")
    trimmed = investigation_id.strip()
    if not trimmed:
        raise ValueError("Invalid investigation_id: empty string")
    if trimmed.lower() in _INVALID_INVESTIGATION_ID_SENTINELS:
        raise ValueError(
            f"Invalid investigation_id: {investigation_id!r} is a missing-value sentinel"
        )
    if not re.match(r'^[A-Za-z0-9_\-]+$', trimmed):
        raise ValueError(f'Invalid investigation_id: {investigation_id!r}')
    if len(os.fsencode(trimmed)) > _MAX_INVESTIGATION_ID_BYTES:
        raise ValueError(f"Invalid investigation_id: {investigation_id!r} exceeds {_MAX_INVESTIGATION_ID_BYTES} bytes")
    return trimmed


def _inv_dir(investigation_id: str) -> Path:
    investigation_id = _validated_investigation_id(investigation_id)
    root = _root().resolve()
    candidate = (root / investigation_id).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError('Path escape detected in investigation_id')
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


# manifest.json path -> raw JSON string (write-through). Keyed by the resolved
# PATH, not the bare investigation_id: the memory root is injected (register())
# and can change within one process, and an id-keyed entry from the old root made
# _load_manifest report a manifest that does not exist under the new one --
# investigation_start then "resumed" a case with no manifest on disk, and
# investigation_store returned stored=True while _store_commit (which re-reads
# the manifest fresh) silently dropped the finding.
_manifest_cache: dict[str, str] = {}
_MANIFEST_CACHE_MAXSIZE = 256


def _manifest_cache_key(investigation_id: str) -> str:
    return str(_root() / investigation_id / "manifest.json")


def _manifest_loads(raw: str) -> dict:
    """Parse a manifest. A legacy manifest written by the stdlib fallback before
    it nulled non-finite floats can hold NaN/Infinity, which the strict parser
    (and orjson) reject; parse that one leniently and null those values rather
    than fail every read of the investigation. Broken JSON still raises.
    Finding rows keep the strict parse (parity with the session-end hook)."""
    try:
        return _json_loads(raw)
    except ValueError:
        return _finite_or_none(json.loads(raw))


def _load_manifest(investigation_id: str) -> dict | None:
    investigation_id = _validated_investigation_id(investigation_id)
    key = _manifest_cache_key(investigation_id)
    raw = _manifest_cache.get(key)
    if raw is None:
        p = Path(key)
        if not p.exists():
            return None
        raw = p.read_text(encoding="utf-8")
        if len(_manifest_cache) >= _MANIFEST_CACHE_MAXSIZE:
            _manifest_cache.pop(next(iter(_manifest_cache)))
        _manifest_cache[key] = raw
    manifest = _manifest_loads(raw)
    # Backward compat: initialize ACL fields if missing (old investigations)
    if "owner" not in manifest:
        manifest["owner"] = ""
    if "acl" not in manifest:
        manifest["acl"] = []
    return manifest


def _load_manifest_fresh(investigation_id: str) -> dict | None:
    """Load the manifest from disk without consulting the write-through cache."""
    investigation_id = _validated_investigation_id(investigation_id)
    p = _root() / investigation_id / "manifest.json"
    if not p.exists():
        return None
    raw = p.read_text(encoding="utf-8")
    manifest = _manifest_loads(raw)
    if "owner" not in manifest:
        manifest["owner"] = ""
    if "acl" not in manifest:
        manifest["acl"] = []
    return manifest


def _atomic_write_text(path: Path, data: str) -> None:
    """Write ``data`` to ``path`` atomically via a same-directory temp file.

    On failure, remove the temp file and re-raise so no partial or stray file is
    left behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception as exc:
            logger.debug("_atomic_write_text: fail-open swallow: %r", exc)
        raise


def _save_manifest(manifest: dict) -> None:
    manifest["updated_at"] = _now()
    p = _inv_dir(manifest["id"]) / "manifest.json"
    # Not _json_dumps (the file is indented), but the same rule on both installs:
    # a non-finite float is written as null, never NaN, so it reads back.
    data = _dumps_finite(manifest, indent=2)
    _atomic_write_text(p, data)
    if len(_manifest_cache) >= _MANIFEST_CACHE_MAXSIZE:
        _manifest_cache.pop(next(iter(_manifest_cache)))
    _manifest_cache[_manifest_cache_key(manifest["id"])] = data  # keep cache in sync with what we wrote


def _acquire_file_lock(fd: int, path: Path, *, exclusive: bool, timeout_s: float | None = None) -> None:
    """Bounded advisory lock with short exponential backoff.

    Raises ``StoreBusyError`` when contention outlives the timeout so callers
    can return a retryable ``"busy"`` result instead of hanging until the
    transport dies.
    """
    timeout = _STORE_LOCK_TIMEOUT_S if timeout_s is None else float(timeout_s)
    deadline = time.monotonic() + timeout
    wait_s = _STORE_LOCK_INITIAL_BACKOFF_S
    mode = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
    while True:
        try:
            fcntl.flock(fd, mode)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise StoreBusyError(
                    path,
                    timeout_s=timeout,
                    operation="exclusive" if exclusive else "shared",
                ) from None
            time.sleep(wait_s)
            wait_s = min(wait_s * 2, _STORE_LOCK_MAX_BACKOFF_S)


@contextmanager
def _locked_file(path: Path, mode: str, *, exclusive: bool = True, timeout_s: float | None = None):
    """Open ``path`` and hold a bounded advisory lock for the caller's critical section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding=None if "b" in mode else "utf-8") as fh:
        _acquire_file_lock(fh.fileno(), path, exclusive=exclusive, timeout_s=timeout_s)
        try:
            yield fh
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception as exc:
                logger.debug("_locked_file: fail-open swallow: %r", exc)


# ---------------------------------------------------------------------------
# JSONL mtime cache — avoids O(n) full-file scans on every read call.
# Keyed by absolute path string; value is (parsed_rows, mtime_float).
# The lock ensures thread-safe updates; dict insertion order gives cheap LRU eviction.
# ---------------------------------------------------------------------------

_JSONL_CACHE: dict[str, Tuple[list, float]] = {}
_JSONL_CACHE_LOCK = threading.Lock()
_JSONL_CACHE_MAX = 64  # max files cached simultaneously


def _jsonl_cache_get(path_str: str, mtime: float) -> list | None:
    """Return a copy of the cached rows if mtime matches, else None."""
    with _JSONL_CACHE_LOCK:
        entry = _JSONL_CACHE.get(path_str)
        if entry is not None and entry[1] == mtime:
            return list(entry[0])
        return None


def _jsonl_cache_set(path_str: str, content: list, mtime: float) -> None:
    """Store parsed rows in the cache. Evicts the oldest entry when at capacity."""
    with _JSONL_CACHE_LOCK:
        if path_str not in _JSONL_CACHE and len(_JSONL_CACHE) >= _JSONL_CACHE_MAX:
            oldest = next(iter(_JSONL_CACHE))
            del _JSONL_CACHE[oldest]
        _JSONL_CACHE[path_str] = (content, mtime)


def _jsonl_cache_invalidate(path_str: str) -> None:
    """Remove a cache entry immediately after a write, before the next stat."""
    with _JSONL_CACHE_LOCK:
        _JSONL_CACHE.pop(path_str, None)


def _append_jsonl(path: Path, entry: dict) -> None:
    # Exclusive advisory lock around the append so concurrent writers (e.g. parallel
    # workflow agents recording to the same investigation) can't interleave a >PIPE_BUF
    # line and corrupt the file. Bound the wait so a contended writer returns a
    # retryable busy signal before the MCP transport times out and drops the response.
    line = _json_dumps(entry) + "\n"
    with _locked_file(path, "a", exclusive=True) as f:
        f.write(line)
        f.flush()
    _jsonl_cache_invalidate(str(path))


# rag_context_search access bookkeeping lives in its own per-investigation log.
# Older builds appended it to findings.jsonl under the finding's own id, so any
# reader where the last row wins saw a text-less access row instead of the finding.
FINDINGS_LOG_NAME = "findings.jsonl"
ACCESS_LOG_NAME = "access.jsonl"
_ACCESS_RECORD_TYPES = frozenset({"access"})


def _is_access_row(rec) -> bool:
    """True for an access-bookkeeping row. Such a row is not a finding."""
    return (isinstance(rec, dict)
            and (rec.get("record_type") or rec.get("type") or "") in _ACCESS_RECORD_TYPES)


def _read_jsonl(path: Path) -> list[dict]:
    """Parse a JSONL log with mtime-keyed cache. O(1) on warm hit.

    Legacy access rows are dropped from findings.jsonl.
    """
    path_str = str(path)
    try:
        mtime = os.stat(path_str).st_mtime
    except FileNotFoundError:
        return []
    cached = _jsonl_cache_get(path_str, mtime)
    if cached is not None:
        return cached
    # Cold read — parse every line individually so one corrupt append can't
    # void the whole log (critical for retractions.jsonl tombstones).
    # FileNotFoundError (race: deleted between stat and read) → empty.
    # All other OSError (PermissionError, lock violation, …) propagates so
    # callers that handle contention (e.g. wiring_obligation_resolve's
    # except PermissionError handler) still see it.
    out = []
    bad = 0
    drop_access = path.name == FINDINGS_LOG_NAME
    try:
        raw = path.read_bytes().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            try:
                rec = _json_loads(line)
            except Exception:
                bad += 1
                continue
            if drop_access and _is_access_row(rec):
                continue
            out.append(rec)
    if bad:
        logger.debug("_read_jsonl: skipped %d unparseable line(s) in %s", bad, path)
    _jsonl_cache_set(path_str, out, mtime)
    return list(out)


def _rewrite_jsonl_preserving(path: Path, update) -> int:
    """Atomically rewrite a JSONL log, changing only the rows ``update`` replaces.

    ``update(rec)`` receives each parsed dict row and returns either a
    replacement dict or None to keep the row as it is. All other lines are
    written back byte-for-byte. That includes lines that do not parse and legacy
    findings.jsonl access rows, because a rewrite must never be what deletes a
    record. Returns the number of rows replaced.
    """
    skip_access = path.name == FINDINGS_LOG_NAME
    new_lines = []
    replaced = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        rec = None
        if stripped:
            try:
                rec = _json_loads(stripped)
            except Exception:
                rec = None
        if isinstance(rec, dict) and not (skip_access and _is_access_row(rec)):
            new = update(rec)
            if new is not None:
                new_lines.append(_json_dumps(new))
                replaced += 1
                continue
        new_lines.append(line)
    _atomic_write_text(path, "\n".join(new_lines) + ("\n" if new_lines else ""))
    _jsonl_cache_invalidate(str(path))
    return replaced


def _finding_updates_path(investigation_id: str) -> Path:
    """Resolution overrides log — scanned by every read path (load/search), so it
    stays SMALL: only finding_resolve appends here (last-write-wins resolutions)."""
    return _inv_dir(investigation_id) / "finding_updates.jsonl"


#: Append-only provenance-tier assertions for findings stored without one, written
#: by scripts/backfill_provenance_tiers.py. Kept out of finding_updates.jsonl,
#: which every load/search scans and must stay small.
PROVENANCE_UPDATES_NAME = "provenance_updates.jsonl"


def _load_provenance_overrides(investigation_id: str) -> dict[str, dict]:
    """``{finding_id: record}`` from provenance_updates.jsonl, last-write-wins.

    Only ``record_type == "provenance_tier"`` records naming a known tier count.
    Fail-open to ``{}``: a finding with no usable record keeps its stored (or
    defaulted) tier, which is the conservative reading.
    """
    from provenance_firewall import PROVENANCE_TIERS

    out: dict[str, dict] = {}
    try:
        for rec in _read_jsonl(_inv_dir(investigation_id) / PROVENANCE_UPDATES_NAME):
            if not isinstance(rec, dict) or rec.get("record_type") != "provenance_tier":
                continue
            fid = str(rec.get("finding_id") or "")
            tier = str(rec.get("evidence_provenance_tier") or "")
            if fid and tier in PROVENANCE_TIERS:
                out[fid] = rec
    except Exception as exc:  # noqa: BLE001 — never block a read on the overrides log
        logger.debug("provenance overrides load failed (fail-open): %r", exc)
    return out


def _apply_provenance_override(finding: dict, rec: dict) -> dict:
    """A copy of ``finding`` carrying the backfilled tier, if it has no explicit one.

    An explicit tier the writer asserted always wins over a backfill record.
    """
    from provenance_firewall import provenance_fields

    if not provenance_fields(finding)["provenance_defaulted"]:
        return finding
    out = {**finding,
           "evidence_provenance_tier": rec["evidence_provenance_tier"],
           "provenance_defaulted": False,
           "provenance_source": f"backfill:{rec.get('rule') or 'unknown'}"}
    meta = finding.get("metadata")
    if isinstance(meta, dict) and meta.get("provenance_defaulted") is True:
        out["metadata"] = {**meta, "provenance_defaulted": False}
    return out


def _fold_provenance_overrides(findings: list, investigation_id: str) -> list:
    """Return ``findings`` with backfilled tiers overlaid on untagged rows (copies)."""
    overrides = _load_provenance_overrides(investigation_id)
    if not overrides:
        return findings
    return [
        _apply_provenance_override(f, overrides[str(f.get("id") or "")])
        if isinstance(f, dict) and str(f.get("id") or "") in overrides else f
        for f in findings
    ]


def _load_resolution_overrides(investigation_id: str) -> dict[str, str]:
    """Return {finding_id: resolution} from finding_updates.jsonl, last-write-wins.

    Only 'resolution' update records with a valid state participate; any other
    record type is skipped cheaply. Verification verdicts live in a separate log
    (finding_verifications.jsonl) so they never bloat this scan. Fail-open: any
    read/parse error yields {} so the read path falls back to stored/default values.
    """
    overrides: dict[str, str] = {}
    try:
        for rec in _read_jsonl(_finding_updates_path(investigation_id)):
            if not isinstance(rec, dict) or rec.get("record_type") != "resolution":
                continue
            fid = str(rec.get("finding_id") or "")
            res = str(rec.get("resolution") or "").lower()
            if fid and res in _RESOLUTION_STATES:
                overrides[fid] = res  # later line wins
    except Exception as exc:  # noqa: BLE001 — never block a read on the overrides log
        logger.debug("resolution overrides load failed (fail-open): %r", exc)
    return overrides


def _load_retracted_ids(investigation_id: str) -> set[str]:
    """Fold ``retractions.jsonl`` into the set of currently-retracted finding ids.

    A finding is retracted iff its id has an ``active:true`` retraction with no
    later ``active:false`` (restore) entry. The log is append-only, so we replay
    it in order and the last entry per finding id wins. Fail-safe: a missing or
    malformed log yields an empty set, never raises.
    """
    return _fold_retracted_ids(_inv_dir(investigation_id) / "retractions.jsonl")


def _retraction_events(path: Path) -> dict[str, list[tuple[str, bool]]]:
    """Replay ``retractions.jsonl`` into ``{finding_id: [(ts, active), ...]}`` in log order.

    Path-level so read-only callers can fold a directory whose name fails
    today's id validation (e.g. a legacy ``undefined`` dir) instead of
    skipping its retractions. Never raises on a missing or malformed log.
    """
    events: dict[str, list[tuple[str, bool]]] = {}
    for entry in _read_jsonl(path):
        if not isinstance(entry, dict):
            continue
        fid = entry.get("finding_id")
        if not fid:
            continue
        events.setdefault(str(fid), []).append(
            (str(entry.get("ts") or ""), bool(entry.get("active", True)))
        )
    return events


def _fold_retracted_ids(path: Path) -> set[str]:
    """Currently-retracted ids for one log path: the last entry per id wins."""
    return {fid for fid, evs in _retraction_events(path).items() if evs[-1][1]}


# Corroboration evidence carried alongside a dense-similarity score. Every lane
# builds its refs through _make_ref, so the passthrough lives here rather than at
# the one call site that needs it; lexical records simply carry none of these.
_REF_EVIDENCE_KEYS = (
    "lexical_overlap",
    "pool_median",
    "pool_size",
    "margin",
    "evidence_provenance_tier",
    "provenance_defaulted",
)


def _make_ref(record: dict, match_type: str, score: float | None = None) -> dict:
    ref = {
        "evidence_id": record.get("evidence_id"),
        "record_type": record.get("record_type"),
        "source": record.get("source"),
        "ts": record.get("ts"),
        "origin": record.get("origin"),
        "snippet": record.get("snippet", ""),
        "match_type": match_type,
    }
    if score is not None:
        ref["score"] = round(score, 4)
    for key in _REF_EVIDENCE_KEYS:
        if record.get(key) is not None:
            ref[key] = record[key]
    if "margin" not in ref and ref.get("score") is not None and record.get("pool_median") is not None:
        try:
            ref["margin"] = round(ref["score"] - float(record["pool_median"]), 4)
        except (TypeError, ValueError):
            pass
    return ref


def _tag_finding_ids(findings: list[dict], investigation_id: str) -> list[dict]:
    """Return shallow copies of findings each carrying a stable ``id``.

    Reuses an existing id field when present, else derives
    ``f"{investigation_id}:{index}"``. Findings on disk are never mutated — this
    only annotates the in-memory copies the checks operate on.
    """
    tagged: list[dict] = []
    for index, f in enumerate(findings or []):
        if not isinstance(f, dict):
            continue
        fid = f.get("id") or f.get("finding_id") or f"{investigation_id}:{index}"
        tagged.append({**f, "id": str(fid)})
    return tagged


def acl_denied_json(investigation_id: str, requesting_agent_id=None, *, open_when_acl_empty: bool = True):
    """The JSON ``permission_denied`` payload when this caller may not use the investigation, else None.

    One place for the check the tools share (investigation_load, search and export already did it inline).
    An investigation with no readable manifest has no ACL, so there is nothing to deny; one with neither an owner
    nor an ACL is open, exactly as ``_acl_access_denied`` decides."""
    try:
        manifest = _load_manifest(investigation_id) if investigation_id else None
    except Exception:  # noqa: BLE001 - an unreadable or invalid id has no ACL to enforce
        manifest = None
    if not isinstance(manifest, dict):
        return None
    why = _acl_access_denied(manifest, requesting_agent_id, open_when_acl_empty=open_when_acl_empty)
    return json.dumps({"error": "permission_denied", "detail": why}) if why else None


def acl_drop_denied(rows, requesting_agent_id=None) -> list:
    """Drop rows from investigations the caller may not read. Checked once per investigation; rows that carry
    no investigation id are kept (there is no ACL to apply to them)."""
    verdict: dict = {}
    out = []
    for r in rows or []:
        inv = str(r.get("investigation_id") or "") if isinstance(r, dict) else ""
        if inv not in verdict:
            verdict[inv] = bool(inv and acl_denied_json(inv, requesting_agent_id))
        if not verdict[inv]:
            out.append(r)
    return out


def _acl_access_denied(manifest: dict, requesting_agent_id=None, *, open_when_acl_empty: bool = True):
    """Return why the caller may not access this investigation, or None.

    A non-empty ACL restricts access to the owner and the ACL members.

    The identity checked first is the one the transport vouches for
    (``caller_identity.bound_agent_id()``: a per-agent MCP bearer token, or the
    A2A session's sender). It must be the owner or an ACL member. Where the
    transport binds no identity (stdio, a shared token, unauthenticated
    loopback) the caller is this process (``HERMES_AGENT_ID``), held to the
    owner rule memory_retract uses: refused only when a different owner is set
    and the local agent is not a member.

    ``requesting_agent_id`` is caller-supplied, so it can only narrow: when it
    names a different agent, that agent must *also* be the owner or a member.
    Naming a member never admits a caller that is not one.

    ``open_when_acl_empty=False`` applies the same test to an investigation with
    an empty ACL (used for ACL changes, so a stranger cannot claim an owned
    investigation by sharing it with itself). An investigation with neither an
    owner nor an ACL is open to everyone, ACL changes included.
    """
    raw_acl = manifest.get("acl") if isinstance(manifest, dict) else None
    acl = {str(a) for a in raw_acl if a} if isinstance(raw_acl, list) else set()
    if open_when_acl_empty and not acl:
        return None
    owner = str((manifest or {}).get("owner") or "")
    inv = (manifest or {}).get("id")

    def _allowed(who: str) -> bool:
        return who == owner or who in acl or (not owner and not acl)

    bound = caller_identity.bound_agent_id()
    if bound:
        if not _allowed(bound):
            return (f"authenticated agent {bound!r} is neither the owner nor in the ACL "
                    f"of investigation {inv!r}")
        base = bound
    else:
        local = caller_identity.process_agent_id()
        if owner and owner != local and not (local and local in acl):
            return f"investigation {inv!r} is owned by {owner!r} and the local agent is not in its ACL"
        base = local
    if requesting_agent_id and str(requesting_agent_id) != base:
        who = str(requesting_agent_id)
        if not _allowed(who):
            return f"agent {who!r} is neither the owner nor in the ACL of investigation {inv!r}"
    return None


def _acl_filter_rows(rows, requesting_agent_id=None) -> tuple[list, int]:
    """Drop rows from investigations the caller may not read.

    Rows carry ``investigation_id``; rows without one (static corpora, code
    chunks) are not investigation data and pass. Returns ``(kept, excluded)``.
    A manifest that cannot be read fails closed for that investigation.
    """
    kept: list = []
    excluded = 0
    verdicts: dict[str, bool] = {}
    for row in rows or []:
        inv = str(row.get("investigation_id") or "") if isinstance(row, dict) else ""
        if not inv:
            kept.append(row)
            continue
        if inv not in verdicts:
            try:
                _validated_investigation_id(inv)
            except ValueError:
                # Not a valid investigation id, so no manifest (and no ACL) can exist for it.
                verdicts[inv] = True
                kept.append(row)
                continue
            try:
                manifest = _load_manifest(inv)
            except Exception as exc:  # unreadable/corrupt manifest: fail closed
                logger.debug("_acl_filter_rows: manifest for %r unreadable: %r", inv, exc)
                verdicts[inv] = False
            else:
                # No manifest on disk: not an investigation this store governs.
                verdicts[inv] = (not manifest) or not _acl_access_denied(manifest, requesting_agent_id)
        if verdicts[inv]:
            kept.append(row)
        else:
            excluded += 1
    return kept, excluded


def register(get_memory_dir):
    """Inject the memory-root accessor. Must be called before any store call."""
    global _get_memory_dir
    _get_memory_dir = get_memory_dir
