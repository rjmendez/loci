"""Mnemosyne memory-bank helpers (extracted from server.py).

Fail-open wrappers around the optional `mnemosyne` package. Every consumer of
these helpers still lives in server.py and resolves them through server's
globals (they are re-exported there), so tests that rebind e.g.
`server._mnemo_recall` keep working unchanged.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import inv_store
import recall_filter
from inv_store import _safe_float
from provenance_firewall import MODEL_ASSERTED, provenance_fields
from quarantine import names_quarantine

logger = logging.getLogger("loci-mcp")

_mnemo_remember_fn = None
_mnemo_recall_fn = None


def _mnemo_bank() -> str:
    return os.environ.get("LOCI_MNEMO_BANK", "default")


def _get_mnemo_funcs() -> tuple[Any | None, Any | None]:
    global _mnemo_remember_fn, _mnemo_recall_fn
    if _mnemo_remember_fn is None or _mnemo_recall_fn is None:
        try:
            import mnemosyne as _mnemo
            _mnemo_remember_fn = getattr(_mnemo, "remember", False)
            _mnemo_recall_fn = getattr(_mnemo, "recall", False)
        except Exception as exc:
            # WARNING, not INFO: the loci->mnemo mirror then goes silently inert (remember/recall return
            # False/[] with no caller-visible alarm), so this must be loud and actionable in the log. The
            # 2026-10-30 incident (mnemosyne-memory missing from the server's Python) sat undetected behind
            # one INFO line for a whole session. memory_health probe 5 surfaces it on demand; this is the
            # passive signal an operator sees without probing.
            logger.warning(
                "Mnemosyne unavailable — the loci->mnemo mirror is INERT (episodic remember/recall disabled, "
                "Qdrant-only). Fix: pip install mnemosyne-memory sqlite-vec into the server's Python. Cause: %s",
                exc,
            )
            _mnemo_remember_fn = False
            _mnemo_recall_fn = False
    remember = _mnemo_remember_fn if _mnemo_remember_fn is not False else None
    recall = _mnemo_recall_fn if _mnemo_recall_fn is not False else None
    return remember, recall


def _mnemo_remember(content: str, *, importance: float = 0.6, metadata: Optional[dict] = None) -> bool:
    if names_quarantine(metadata):   # quarantine data is never fanned out, whichever tool sends it
        return False
    remember, _ = _get_mnemo_funcs()
    if remember is None or not content.strip():
        return False
    try:
        remember(
            content=content,
            source="loci-mcp",
            importance=float(max(0.0, min(importance, 1.0))),
            metadata=metadata or {},
            # Disable entity/fact extraction — Qdrant handles embedding/search.
            # These flags trigger fastembed model downloads and block for 30-60s
            # on first call in the venv, causing MCP timeouts.
            extract_entities=False,
            extract=False,
            bank=_mnemo_bank(),
        )
        return True
    except TypeError:
        # Older Mnemosyne signatures may not support bank/extract flags.
        try:
            remember(content=content, source="loci-mcp", importance=importance, metadata=metadata or {})
            return True
        except Exception as exc:
            logger.debug("Mnemo remember fallback failed: %s", exc)
            return False
    except Exception as exc:
        logger.debug("Mnemo remember failed: %s", exc)
        return False


def _coerce_mnemo_results(raw: Any) -> list[dict]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return [{"content": raw}]
    if isinstance(raw, dict):
        for key in ("results", "memories", "items", "data"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            out.append({"content": item})
        elif isinstance(item, dict):
            out.append(item)
    return out


# --- hydration ----------------------------------------------------------------
#
# mnemosyne recall() rows carry ``id`` and ``tier`` ('working' | 'episodic') but
# no metadata, so the finding id and provenance Loci stored with a memory are
# read back from working_memory by row id. A row that cannot be tied to a stored
# finding has unknown provenance: lowest tier, not usable as evidence.

def _mnemo_hydrate_enabled() -> bool:
    """Off with LOCI_MNEMO_HYDRATE=0, and for a non-default bank: _mnemo_db_path() names the default one only."""
    return os.environ.get("LOCI_MNEMO_HYDRATE", "1") != "0" and _mnemo_bank() == "default"


def _working_metadata(ids: list[str]) -> dict[str, dict]:
    """``{row id: metadata}`` from working_memory, over a read-only connection. Fail-open to ``{}``."""
    if not ids:
        return {}
    import sqlite3

    marks = ",".join("?" for _ in ids)
    out: dict[str, dict] = {}
    try:
        uri = Path(_mnemo_db_path()).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            rows = conn.execute(f"SELECT id, metadata_json FROM working_memory WHERE id IN ({marks})", ids).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning("Mnemosyne hydration failed; recall rows read as unknown provenance: %r", exc)
        return {}
    for row_id, raw in rows:
        try:
            metadata = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(metadata, dict):
            out[str(row_id)] = metadata
    return out


def _canonical_findings(investigation_id: str) -> dict[str, dict]:
    """``{finding_id: finding}`` as the investigation log holds it, backfilled tiers folded in.

    Creates no directory. Fail-open to ``{}``, which reads as unknown provenance.
    """
    try:
        path = recall_filter._safe_child(inv_store._root(), investigation_id)
        if path is None:
            return {}
        findings = inv_store._fold_provenance_overrides(
            inv_store._read_jsonl(path / "findings.jsonl"), investigation_id)
        return {str(f["id"]): f for f in findings if isinstance(f, dict) and f.get("id")}
    except Exception as exc:  # noqa: BLE001 - recall must not fail on one unreadable log
        logger.warning("canonical findings unreadable for %r: %r", investigation_id, exc)
        return {}


def _mnemo_recall(query: str, *, top_k: int = 10, investigation_id: Optional[str] = None) -> list[dict]:
    _, recall = _get_mnemo_funcs()
    if recall is None or not query.strip():
        return []
    try:
        result = recall(query=query, top_k=max(1, min(top_k, 100)), bank=_mnemo_bank())
    except TypeError:
        try:
            result = recall(query=query, top_k=max(1, min(top_k, 100)))
        except Exception as exc:
            logger.debug("Mnemo recall fallback failed: %s", exc)
            return []
    except Exception as exc:
        logger.debug("Mnemo recall failed: %s", exc)
        return []

    items = _coerce_mnemo_results(result)
    hydrate = _mnemo_hydrate_enabled()
    stored = _working_metadata(
        [str(i["id"]) for i in items
         if i.get("tier") == "working" and i.get("id") and not isinstance(i.get("metadata"), dict)]
    ) if hydrate else {}
    canon: dict[str, dict[str, dict]] = {}

    rows = []
    for item in items:
        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            metadata = stored.get(str(item.get("id"))) if item.get("tier") == "working" else None
            metadata = metadata or {}
        inv_from_meta = metadata.get("investigation_id") or metadata.get("investigation")
        if investigation_id and str(inv_from_meta or "") != investigation_id:
            continue
        finding = None
        finding_id = str(metadata.get("finding_id") or "")
        if hydrate and finding_id and inv_from_meta and item.get("tier") != "episodic":
            inv = str(inv_from_meta)
            if inv not in canon:
                canon[inv] = _canonical_findings(inv)
            finding = canon[inv].get(finding_id)
        text = str((finding or {}).get("text")
                   or item.get("content") or item.get("text") or item.get("memory") or "")
        if not text:
            continue
        if finding is not None:
            provenance = provenance_fields(finding)
        else:
            provenance = {"evidence_provenance_tier": MODEL_ASSERTED, "provenance_defaulted": True,
                          "provenance_unknown": True, "evidence_usable": False}
        score = _safe_float(item.get("score", item.get("similarity", 0.0)), default=0.0)
        row = {
            "score": round(score, 4),
            "investigation_id": str(inv_from_meta or investigation_id or metadata.get("investigation_id") or ""),
            "record_type": str(metadata.get("record_type") or metadata.get("type") or "memory"),
            "source": str(metadata.get("source") or item.get("source") or "mnemosyne"),
            "ts": item.get("ts") or item.get("created_at"),
            "text": text,
            "origin": "mnemosyne",
            # The canonical finding's tier, or unknown: an absent field here would
            # let a model-asserted finding read back as the legacy tool_verified default.
            **provenance,
        }
        # _store_index stores the finding id; without it, resolution and
        # retraction lookups fall back to "open" and exact-text matching.
        if finding_id:
            row["finding_id"] = finding_id
        claim_scope = metadata.get("claim_scope")
        if isinstance(claim_scope, dict):
            row["claim_scope"] = dict(claim_scope)
        flybrain_provenance = metadata.get("flybrain_provenance")
        if isinstance(flybrain_provenance, dict):
            row["flybrain_provenance"] = dict(flybrain_provenance)
        rows.append(row)
    rows.sort(key=lambda r: bool(r.get("provenance_unknown")))  # stable: unknown provenance last
    return rows


# --- retraction propagation --------------------------------------------------
#
# Mnemosyne's own lifecycle mark is ``valid_until`` on working_memory and
# episodic_memory (its invalidate() sets it to now, and its recall skips rows
# whose valid_until has passed). It has no public "un-invalidate", and Loci does
# not keep Mnemosyne's memory ids, so this writes the column directly, matching
# rows by the ``finding_id`` Loci stored in their metadata. Soft and reversible:
# restore clears only the exact stamp this module wrote, so an invalidation
# Mnemosyne made on its own is never undone. The legacy ``memories`` table has
# no lifecycle column; its rows are counted and reported, never modified.

_MNEMO_LIFECYCLE_TABLES = ("working_memory", "episodic_memory")


def _mnemo_db_path() -> str:
    data_dir = os.path.expanduser(os.environ.get("MNEMOSYNE_DATA_DIR", "~/.hermes/mnemosyne/data"))
    return os.path.join(data_dir, "mnemosyne.db")


def _mnemo_set_retracted(finding_ids: list[str], *, retracted: bool, stamps: Optional[list[str]] = None) -> dict:
    """Mark (or unmark) Mnemosyne rows for ``finding_ids`` as expired.

    ``retracted=True`` stamps ``valid_until`` with a fresh timestamp on rows
    that have none, and returns it as ``stamp`` so the caller can record it.
    ``retracted=False`` clears ``valid_until`` only where it equals one of
    ``stamps``. Never creates the database and never deletes a row.

    Returns ``{status, updated, legacy_unflagged, stamp?, error?}`` where status
    is ``ok``, ``unavailable`` (no database) or ``failed``.
    """
    import sqlite3
    from datetime import datetime

    ids = sorted({str(f) for f in finding_ids or [] if f})
    path = _mnemo_db_path()
    if not ids:
        return {"status": "ok", "updated": 0, "legacy_unflagged": 0}
    if not os.path.exists(path):
        return {"status": "unavailable", "updated": 0, "legacy_unflagged": 0,
                "reason": "no Mnemosyne database at MNEMOSYNE_DATA_DIR"}
    # Mnemosyne compares valid_until against datetime.now().isoformat() (naive
    # local time); stamping the same form makes the row expire immediately.
    stamp = datetime.now().isoformat()
    updated = 0
    legacy = 0
    marks = ",".join("?" for _ in ids)
    # CASE guards json_extract: SQLite does not promise AND short-circuits.
    match = ("CASE WHEN json_valid(metadata_json) THEN json_extract(metadata_json, '$.finding_id') END "
             f"IN ({marks})")
    try:
        conn = sqlite3.connect(f"file:{path}?mode=rw", uri=True, timeout=2.0)
    except sqlite3.Error as exc:
        return {"status": "failed", "updated": 0, "legacy_unflagged": 0, "error": str(exc)[:200]}
    try:
        with conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in _MNEMO_LIFECYCLE_TABLES:
                if table not in tables:
                    continue
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if not {"metadata_json", "valid_until"} <= cols:
                    continue
                if retracted:
                    cur = conn.execute(
                        f"UPDATE {table} SET valid_until = ? WHERE valid_until IS NULL AND {match}",
                        [stamp, *ids],
                    )
                    updated += max(cur.rowcount, 0)
                else:
                    for old in sorted({s for s in stamps or [] if s}):
                        cur = conn.execute(
                            f"UPDATE {table} SET valid_until = NULL WHERE valid_until = ? AND {match}",
                            [old, *ids],
                        )
                        updated += max(cur.rowcount, 0)
            if "memories" in tables:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
                if "metadata_json" in cols:
                    legacy = conn.execute(
                        f"SELECT COUNT(*) FROM memories WHERE {match}",
                        ids,
                    ).fetchone()[0]
    except sqlite3.Error as exc:
        logger.warning("Mnemosyne retraction propagation failed: %r", exc)
        return {"status": "failed", "updated": 0, "legacy_unflagged": 0, "error": str(exc)[:200]}
    finally:
        conn.close()
    out = {"status": "ok", "updated": updated, "legacy_unflagged": int(legacy)}
    if retracted:
        out["stamp"] = stamp
    return out
