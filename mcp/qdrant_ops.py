"""Embedding + Qdrant vector-store helpers (extracted from server.py).

Every ``from qdrant_client ...`` / ``import requests`` import in here is kept
FUNCTION-LOCAL on purpose: that laziness is what makes the whole cluster
fail-open when Qdrant / fastembed / the embedding endpoint are unavailable.

The singletons below (`_qdrant_client`, `_sparse_model`, `_embed_cache`,
`_embed_sparse_cache`) live here and only here — server.py re-exports the
functions, not the state, so there is exactly one latch per process.
"""
from __future__ import annotations

import collections
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import inv_store
import legacy_env
import llm_gateway
import recall_filter
from inv_store import _CONFIDENCE_RANK
from retry_latch import RetryLatch
from quarantine import names_quarantine

logger = logging.getLogger("loci-mcp")


# --- Configuration (public: re-exported by server.py) ---
QDRANT_COLLECTION_PREFIX = os.environ.get("QDRANT_COLLECTION_PREFIX", "loci_memory")
VECTOR_DIM = int(os.environ.get("MNEMOSYNE_EMBEDDING_DIM", 768))


# --- Lazy singletons / fail-open latches ---
_sparse_model = None
_sparse_model_lock = threading.Lock()          # guards _sparse_model lazy-init (#106)
# None = not yet tried, False = the last load failed (_sparse_latch decides when to retry), else the model.
_sparse_latch = RetryLatch("sparse_embedder", base_s=60.0, cap_s=600.0)
_qdrant_client: tuple | None = None    # (QdrantClient, collection_name) singleton
_qdrant_failed_at: float | None = None  # monotonic timestamp of last connection failure
_QDRANT_RETRY_SECONDS = 60             # backoff before retrying after a transient failure


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except Exception:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except Exception:
        return default


# Transport hardening (retry + bounded backoff + brownout circuit breaker).
_EMBED_RETRY_ATTEMPTS = max(1, _int_env("LOCI_EMBED_RETRY_ATTEMPTS", 2))
# Per-request embed timeout. 10 s was shorter than a cold nomic-embed-text load (~12 s on this host),
# so each cold call timed out and tripped the brownout breaker. 60 s covers a cold load; warm calls are ~25 ms.
_EMBED_TIMEOUT_S = max(1.0, _float_env("LOCI_EMBED_TIMEOUT_S", 60.0))
_QDRANT_QUERY_RETRY_ATTEMPTS = max(1, _int_env("LOCI_QDRANT_QUERY_RETRY_ATTEMPTS", 3))
_TRANSPORT_BACKOFF_BASE_S = max(0.01, _float_env("LOCI_TRANSPORT_BACKOFF_BASE_S", 0.2))
_TRANSPORT_BACKOFF_CAP_S = max(_TRANSPORT_BACKOFF_BASE_S, _float_env("LOCI_TRANSPORT_BACKOFF_CAP_S", 1.5))
_TRANSPORT_BROWNOUT_THRESHOLD = max(2, _int_env("LOCI_TRANSPORT_BROWNOUT_THRESHOLD", 4))
_TRANSPORT_BROWNOUT_SECONDS = max(1.0, _float_env("LOCI_TRANSPORT_BROWNOUT_SECONDS", 20.0))
_TRANSPORT_READY_TIMEOUT_S = max(0.05, _float_env("LOCI_TRANSPORT_READY_TIMEOUT_S", 0.5))
# One budget for a retried call. A hung backend (accepts the connection, never answers) costs a full
# client timeout per attempt; without a budget 3 attempts x LOCI_QDRANT_TIMEOUT blocks a worker for minutes.
_TRANSPORT_DEADLINE_S = max(1.0, _float_env("LOCI_TRANSPORT_DEADLINE_S", 30.0))
_TRANSPORT_READY_CACHE_SECONDS = max(0.2, _float_env("LOCI_TRANSPORT_READY_CACHE_SECONDS", 3.0))

_transport_lock = threading.Lock()
_transport_breakers = {
    "embed": {"timeouts": 0, "opened_until": 0.0},
    "qdrant_query": {"timeouts": 0, "opened_until": 0.0},
}

# Rolling success/failure record for the two operations whose silent failure looked healthy in loci_health:
# embedding (every search and every index write needs one) and the index write itself (investigation_store
# returns stored=true with qdrant_stored=false and nothing read that field). In-process only; read by loci_health.
_HEALTH_WINDOW_S = 900.0
_health_events = {
    "embed": collections.deque(maxlen=200),
    "index_write": collections.deque(maxlen=200),
    "sparse": collections.deque(maxlen=200),
}


def _health_note(kind: str, ok: bool) -> None:
    with _transport_lock:
        _health_events[kind].append((time.monotonic(), bool(ok)))


def transport_health(window_s: float = _HEALTH_WINDOW_S) -> dict:
    """Recent embed / index-write outcomes: counts in the window, the current run of consecutive failures,
    and how long ago the last success and failure were (None = never seen in this process)."""
    now = time.monotonic()
    out: dict = {}
    with _transport_lock:
        for kind, events in _health_events.items():
            evs = list(events)
            recent = [(t, ok) for t, ok in evs if now - t <= window_s]
            consecutive = 0
            for t, ok in reversed(evs):
                if ok or now - t > window_s:
                    break
                consecutive += 1
            last_ok = max((t for t, ok in evs if ok), default=None)
            last_fail = max((t for t, ok in evs if not ok), default=None)
            out[kind] = {
                "window_s": int(window_s),
                "ok": sum(1 for _, ok in recent if ok),
                "failed": sum(1 for _, ok in recent if not ok),
                "consecutive_failures": consecutive,
                "last_ok_age_s": None if last_ok is None else round(now - last_ok, 1),
                "last_failure_age_s": None if last_fail is None else round(now - last_fail, 1),
            }
    open_now, remaining = _breaker_is_open("embed")
    out["embed"]["breaker_open_s"] = round(remaining, 1) if open_now else 0.0
    return out


def collection_names_with_aliases(client) -> tuple:
    """(names, aliases): every name that resolves to a collection, and the alias -> collection map.

    ``GET /collections`` does not list aliases, so an existence check built on it reports an aliased
    collection as missing (loci_memory is an alias of hermes_memory on this deployment), and a restore
    or create trusting it can overwrite the real collection."""
    names = {c.name for c in client.get_collections().collections}
    aliases: dict = {}
    try:
        aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    except Exception as exc:
        logger.debug("collection_names_with_aliases: alias lookup failed: %r", exc)
    return names | set(aliases), aliases
_endpoint_ready_cache: dict[str, tuple[float, bool]] = {}


def _taxonomy(exc: Exception) -> str:
    low = str(exc).lower()
    name = type(exc).__name__.lower()
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timeout" in low or "timed out" in low or "timeout" in name:
        return "timeout"
    if ("connection" in name) or ("connection" in low) or ("refused" in low) or ("reset" in low):
        return "connection"
    # qdrant-client raises UnexpectedResponse / ResponseHandlingException (no "http" in the name) for 4xx/5xx.
    if "http" in name or "status" in low or "response" in name or isinstance(getattr(exc, "status_code", None), int):
        return "http"
    return "other"


def _backoff_sleep(attempt_index: int) -> float:
    delay = min(_TRANSPORT_BACKOFF_CAP_S, _TRANSPORT_BACKOFF_BASE_S * (2 ** max(0, attempt_index)))
    time.sleep(delay)
    return delay


def _endpoint_ready(url: str) -> bool:
    if not url:
        return False
    now = time.monotonic()
    cached = _endpoint_ready_cache.get(url)
    if cached and (now - cached[0]) < _TRANSPORT_READY_CACHE_SECONDS:
        return bool(cached[1])
    ready = False
    try:
        u = urlparse(url)
        host = u.hostname
        port = u.port or (443 if u.scheme == "https" else 80)
        if host:
            with socket.create_connection((host, port), timeout=_TRANSPORT_READY_TIMEOUT_S):
                ready = True
    except Exception:
        ready = False
    _endpoint_ready_cache[url] = (now, ready)
    return ready


def _breaker_is_open(op: str) -> tuple[bool, float]:
    now = time.monotonic()
    with _transport_lock:
        state = _transport_breakers.setdefault(op, {"timeouts": 0, "opened_until": 0.0})
        remaining = max(0.0, float(state.get("opened_until", 0.0)) - now)
        return (remaining > 0.0), remaining


def _breaker_success(op: str) -> None:
    with _transport_lock:
        state = _transport_breakers.setdefault(op, {"timeouts": 0, "opened_until": 0.0})
        state["timeouts"] = 0
        state["opened_until"] = 0.0


def _breaker_failure(op: str, taxonomy: str) -> None:
    with _transport_lock:
        state = _transport_breakers.setdefault(op, {"timeouts": 0, "opened_until": 0.0})
        if taxonomy == "timeout":
            state["timeouts"] = int(state.get("timeouts", 0)) + 1
            if state["timeouts"] >= _TRANSPORT_BROWNOUT_THRESHOLD:
                state["opened_until"] = time.monotonic() + _TRANSPORT_BROWNOUT_SECONDS
                logger.warning(
                    "transport brownout opened op=%s threshold=%d hold_s=%.1f",
                    op, _TRANSPORT_BROWNOUT_THRESHOLD, _TRANSPORT_BROWNOUT_SECONDS,
                )
        else:
            state["timeouts"] = 0


def _query_points_with_retry(call, *, attempts: int, op: str = "qdrant_query"):
    if attempts < 1:
        attempts = 1
    open_now, remaining = _breaker_is_open(op)
    if open_now:
        raise RuntimeError(f"{op}_brownout:{remaining:.2f}s")
    last_exc = None
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        attempt_started = time.monotonic()
        try:
            result = call()
            _breaker_success(op)
            if attempt > 1:
                logger.info("transport recovered op=%s attempt=%d/%d", op, attempt, attempts)
            return result
        except Exception as exc:
            last_exc = exc
            kind = _taxonomy(exc)
            _breaker_failure(op, kind)
            retryable = kind in {"timeout", "connection"}
            logger.warning(
                "transport failure op=%s taxonomy=%s attempt=%d/%d retryable=%s error=%s",
                op, kind, attempt, attempts, retryable and (attempt < attempts), str(exc)[:180],
            )
            if retryable and attempt < attempts:
                # Retry only if another attempt of the same cost still fits the budget. Fast failures
                # (connection refused) keep every retry; a slow timeout stops after the first.
                spent = time.monotonic() - started
                last_cost = time.monotonic() - attempt_started
                if spent + _TRANSPORT_BACKOFF_CAP_S + last_cost > _TRANSPORT_DEADLINE_S:
                    logger.warning(
                        "transport deadline op=%s spent_s=%.1f budget_s=%.1f; not retrying",
                        op, spent, _TRANSPORT_DEADLINE_S,
                    )
                    raise RuntimeError(f"{op}_deadline") from exc
                waited = _backoff_sleep(attempt - 1)
                logger.info("transport retry op=%s next_attempt=%d backoff_s=%.2f", op, attempt + 1, waited)
                continue
            # Keep the cause in the message: callers surface str(exc) (rag_context_search puts it in
            # collection_errors), and "<op>_other" alone says nothing about what actually failed.
            raise RuntimeError(f"{op}_{kind}: {type(exc).__name__}: {' '.join(str(exc).split())[:200]}") from exc
    raise RuntimeError(f"{op}_failed") from last_exc


def _get_sparse_embedder():
    """The BM25 sparse embedder, or None while unavailable.

    A load failure is NOT latched for the life of the process: a transient one (HF Hub blip during the
    model download, a cache-dir permission error) retries after an exponential backoff (60 s, 120 s ...
    capped at 10 min), like _get_qdrant. Only ImportError (fastembed absent) is permanent. Each failure
    is a WARNING and counted in _health_note('sparse'); sparse_health() exposes the state to loci_health.
    """
    global _sparse_model
    model = _sparse_model
    if model is not None and model is not False:
        return model
    with _sparse_model_lock:
        if _sparse_model is not None and _sparse_model is not False:
            return _sparse_model
        if not _sparse_latch.allow():
            return None
        try:
            from fastembed import SparseTextEmbedding
            _sparse_model = SparseTextEmbedding("Qdrant/bm25", language="english", avg_len=200, disable_stemmer=True)
        except Exception as exc:
            _sparse_model = False
            _sparse_latch.failure(exc)
            return None
        _sparse_latch.success()
        return _sparse_model


def sparse_health() -> dict:
    """Sparse-embedder state for loci_health: the retry latch plus whether a model is loaded. Never loads it."""
    out = _sparse_latch.state()
    out["loaded"] = _sparse_model is not None and _sparse_model is not False
    return out


def _get_cross_encoder():
    """The two-stage reranker's CrossEncoder, or None when unavailable (fail-open).

    Delegates to reranker.get_model() so the backend is env-pluggable via RERANK_MODEL (and the
    backends config): default 'BAAI/bge-reranker-v2-m3' (flipped in on judge-eval evidence,
    +14% nDCG@10); pin the lighter 'cross-encoder/ms-marco-MiniLM-L-6-v2' back on constrained
    hosts. Lazy-init, globally cached, loaded on GPU (cuda:0) when available. Call sites keep
    calling `.predict(pairs)` unchanged.

    NOTE: changing RERANK_MODEL is a retrieval-QUALITY change — A/B it on a held-out query set
    first (scripts/judge_eval.py is the judge-based harness that gated the bge flip).
    """
    try:
        import reranker
        return reranker.get_model()
    except Exception as exc:
        logger.warning("Reranker unavailable — reranking disabled: %s", exc)
        return None


def _embed_sparse(text: str):
    """Returns a SparseVector or None. None means this call has no sparse vector: it is counted in
    _health_note('sparse') and logged at WARNING (rate-limited), never silently."""
    cached = _embed_sparse_cache.get(text)
    if cached is not None:
        try:
            from qdrant_client.models import SparseVector
            return SparseVector(indices=list(cached[0]), values=list(cached[1]))
        except Exception as exc:
            logger.debug("_embed_sparse: fail-open swallow: %r", exc)
    model = _get_sparse_embedder()
    if model is None:
        _health_note("sparse", False)
        _sparse_latch.warn("unavailable", "sparse embedder unavailable: hybrid search is dense-only and "
                           "points are written without a sparse vector (%s)",
                           _sparse_latch.state()["last_error"] or "not loaded")
        return None
    try:
        from qdrant_client.models import SparseVector
        result = list(model.embed([text]))[0]
        indices = result.indices.tolist()
        values = result.values.tolist()
        with _embed_sparse_cache_lock:
            if len(_embed_sparse_cache) >= _EMBED_CACHE_MAXSIZE:
                _embed_sparse_cache.pop(next(iter(_embed_sparse_cache)))
            _embed_sparse_cache[text] = (tuple(indices), tuple(values))
        _health_note("sparse", True)
        return SparseVector(indices=indices, values=values)
    except Exception as exc:
        _health_note("sparse", False)
        _sparse_latch.warn("embed", "sparse embed failed (%s: %s); this call is dense-only",
                           type(exc).__name__, str(exc)[:200])
        return None


def _create_payload_indexes(client, col: str) -> None:
    """Create payload indexes for filtered search. Idempotent."""
    from qdrant_client.models import (
        KeywordIndexParams, KeywordIndexType,
        IntegerIndexParams, IntegerIndexType,
    )
    indexes = [
        # Core investigation fields
        ("investigation_id", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, is_tenant=True, on_disk=False)),
        ("record_type", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("server", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("tool", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("created_at_ts", IntegerIndexParams(
            type=IntegerIndexType.INTEGER, lookup=False, range=True, on_disk=False)),
        # Evidence quality fields — enable confidence-filtered retrieval
        ("confidence", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("tags", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        # Multi-tenancy fields — is_tenant=True gives HNSW partition hints.
        ("agent_id",    KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, is_tenant=True, on_disk=False)),
        ("operator_id", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, is_tenant=True, on_disk=False)),
        ("namespace",   KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("promoted_at_ts", IntegerIndexParams(
            type=IntegerIndexType.INTEGER, lookup=False, range=True, on_disk=False)),
        ("promoted_from", KeywordIndexParams(
            type=KeywordIndexType.KEYWORD, on_disk=False)),
        # Entity fields — nested-array dot-notation indexing is undocumented qdrant-client 1.17.x behaviour; re-verify on upgrade.
        ("entities.ips",       KeywordIndexParams(type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("entities.emails",    KeywordIndexParams(type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("entities.hostnames", KeywordIndexParams(type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("entities.hashes",    KeywordIndexParams(type=KeywordIndexType.KEYWORD, on_disk=False)),
        ("entities.cves",      KeywordIndexParams(type=KeywordIndexType.KEYWORD, on_disk=False)),
    ]
    for field_name, schema in indexes:
        try:
            client.create_payload_index(col, field_name=field_name,
                                        field_schema=schema, wait=False)
        except Exception as exc:
            logger.debug("payload index %r creation skipped: %s", field_name, exc)


def _retention_days() -> int:
    """Startup purge window, in days. 0 (the default) disables the purge entirely.

    The default is 0 because this window DELETES FINDINGS and the deletion is
    silent. It used to default to 30, which meant a process that simply forgot to
    export LOCI_QDRANT_RETENTION_DAYS destroyed every indexed finding older than a
    month on its next start. Measured on the live store before this change: the
    index held 912 findings and the corpus held 2,831, and the split was exact —
    all 912 findings younger than 30 days were indexed, and zero of the 1,919
    older ones were. The index boundary WAS the retention window. Re-indexing
    restored coverage and the next server start removed it again.

    Purging is a real option, but it has to be one somebody chose. Nothing in this
    repo opts in.

    Resolution order: environment, then ~/.loci/backends.toml, then 0. The
    backends floor exists because the env var only reaches a process whose
    launcher remembers to set it — and the four live MCP servers did not. A
    setting that protects the corpus must not depend on being remembered.

    Read at call time, not import time, so a test or a caller can set it."""
    raw = os.environ.get("LOCI_QDRANT_RETENTION_DAYS", "").strip()
    if not raw:
        try:
            import backends
            days = backends._cfg("qdrant", "retention_days", None)
            if days is not None:
                raw = str(days).strip()
        except Exception as exc:
            logger.debug("retention: backends.toml unreadable (%r); using the safe default", exc)
    if not raw:
        return 0
    try:
        days = int(raw)
    except ValueError:
        # Falls back to DISABLED, not to a window: a guessed number guesses how much corpus to delete.
        logger.warning("LOCI_QDRANT_RETENTION_DAYS=%r is not an integer; "
                       "disabling the purge rather than guessing a window", raw)
        return 0
    return max(0, days)


def _purge_old_records(client, col: str, retention_days: Optional[int] = None) -> None:
    """Delete records older than retention_days. Requires created_at_ts payload index.

    This DESTROYS data: findings carry created_at_ts (server._store_finding), so
    anything past the window goes on the next process start. Set
    LOCI_QDRANT_RETENTION_DAYS=0 to keep the store durable.
    """
    if retention_days is None:
        retention_days = _retention_days()
    if retention_days <= 0:
        logger.info("Qdrant TTL purge disabled for %r (retention=0) — no findings deleted", col)
        return

    from qdrant_client.models import Filter, FieldCondition, Range, FilterSelector

    cutoff = int(time.time()) - (retention_days * 86400)
    stale = Filter(must=[FieldCondition(key="created_at_ts", range=Range(lt=cutoff))])
    try:
        # Count first: the delete is wait=False, so the log otherwise cannot say what it removed.
        try:
            doomed = int(client.count(collection_name=col, count_filter=stale, exact=True).count)
        except Exception as exc:
            logger.debug("Qdrant TTL purge: count failed: %s", exc)
            doomed = -1

        if doomed == 0:
            logger.debug("Qdrant TTL purge: nothing older than %d days", retention_days)
            return

        client.delete(
            collection_name=col,
            points_selector=FilterSelector(filter=stale),
            wait=False,
        )
        logger.warning(
            "Qdrant TTL purge: deleting %s point(s) older than %d days from %r "
            "(set LOCI_QDRANT_RETENTION_DAYS=0 to disable)",
            doomed if doomed >= 0 else "an unknown number of", retention_days, col,
        )
    except Exception as exc:
        logger.debug("Qdrant TTL purge failed (non-fatal): %s", exc)


def _get_qdrant():
    """Return (QdrantClient, collection_name) or (None, None) if unavailable.
    All findings share one collection; investigation_id is a payload field.
    Reads QDRANT_URL lazily so the env var is picked up even if set after import.

    Connection failures are cached for _QDRANT_RETRY_SECONDS so a transient
    startup race (container not yet ready) doesn't permanently disable Qdrant
    for the process lifetime.
    """
    import time as _time
    global _qdrant_client, _qdrant_failed_at
    qdrant_url = os.environ.get("QDRANT_URL", "")
    if not qdrant_url:
        return None, None
    # Return cached failure if still within the backoff window
    if _qdrant_client == (None, None) and _qdrant_failed_at is not None:
        if _time.monotonic() - _qdrant_failed_at < _QDRANT_RETRY_SECONDS:
            return None, None
        _qdrant_client = None
        _qdrant_failed_at = None
    if _qdrant_client is None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import (
                Distance, VectorParams, SparseVectorParams,
                SparseIndexParams, Modifier,
                HnswConfigDiff,
                ScalarQuantization, ScalarQuantizationConfig, ScalarType,
            )

            qdrant_api_key = os.environ.get("QDRANT_API_KEY", "") or None
            client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key,
                                  timeout=_QDRANT_TIMEOUT)
            col = QDRANT_COLLECTION_PREFIX
            existing = {c.name for c in client.get_collections().collections}
            # An alias is an addressable name: creating a collection over one
            # fails with 400, so a name that resolves must count as existing.
            # The rename migration points loci_* at the old collections this way.
            try:
                existing |= {a.alias_name for a in client.get_aliases().aliases}
            except Exception:  # older server, or aliases unsupported — ignore
                pass

            _hnsw   = HnswConfigDiff(m=32, ef_construct=200, on_disk=False)
            _quant  = ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            )

            if col not in existing:
                client.create_collection(
                    col,
                    vectors_config={"dense": VectorParams(size=VECTOR_DIM, distance=Distance.COSINE)},
                    sparse_vectors_config={
                        "sparse": SparseVectorParams(
                            index=SparseIndexParams(on_disk=False),
                            modifier=Modifier.IDF,
                        )
                    },
                    # m=32 doubles recall at high similarity thresholds; ef_construct=200 buys index quality at build time.
                    hnsw_config=_hnsw,
                    # INT8: ~4x less memory for <1% recall; always_ram keeps them hot, originals rescored on search.
                    quantization_config=_quant,
                )
                logger.info(
                    "Created Qdrant collection '%s' (named-vector + sparse + INT8 quant)", col
                )
            else:
                # update_collection is idempotent; the optimizer applies changes in the background.
                try:
                    client.update_collection(
                        col,
                        hnsw_config=_hnsw,
                        quantization_config=_quant,
                    )
                    logger.debug("Applied INT8 quant + HNSW config to existing collection '%s'", col)
                except Exception as upd_exc:
                    logger.debug("Collection config update skipped: %s", upd_exc)

            _create_payload_indexes(client, col)

            # No literal window here: pinning one at the call site is what made the default unreachable.
            _purge_old_records(client, col)

            _qdrant_client = (client, col)
        except Exception as exc:
            logger.warning("Qdrant connection failed — using Mnemo/keyword fallback: %s", exc)
            _qdrant_client = (None, None)
            _qdrant_failed_at = _time.monotonic()
    return _qdrant_client


def _qdrant_client_readonly():
    """(client, main_collection) for health probes, or (None, None) if QDRANT_URL is unset.

    Unlike ``_get_qdrant`` this never creates or reconfigures a collection, builds
    payload indexes or purges old records: a health check that recreates a lost
    collection empty hides the loss. It reuses the cached client when there is one;
    it makes no request itself, so callers must issue their own live call (e.g.
    ``get_collections``) to learn whether Qdrant is actually answering.
    """
    qdrant_url = os.environ.get("QDRANT_URL", "")
    if not qdrant_url:
        return None, None
    cached = _qdrant_client
    if isinstance(cached, tuple) and cached[0] is not None:
        return cached
    from qdrant_client import QdrantClient
    client = QdrantClient(url=qdrant_url, api_key=os.environ.get("QDRANT_API_KEY", "") or None,
                          timeout=_QDRANT_TIMEOUT)
    return client, QDRANT_COLLECTION_PREFIX


_OLLAMA_BASE          = os.environ.get("OLLAMA_BASE_URL")
_EMBED_MODEL          = os.environ.get("EMBED_MODEL", "nomic-embed-text")
_EMBED_API_KEY        = os.environ.get("EMBED_API_KEY", "")
_EMBED_API_KEY_HEADER = os.environ.get("EMBED_API_KEY_HEADER", "Authorization")
_EMBED_CACHE_MAXSIZE = 512
_embed_cache: dict[str, list[float]] = {}         # text → dense vector (bounded, FIFO eviction)
_embed_sparse_cache: dict[str, tuple] = {}        # text → (indices_tuple, values_tuple)
_embed_cache_lock = threading.Lock()              # guards _embed_cache check-evict-insert (#86)
_embed_sparse_cache_lock = threading.Lock()       # guards _embed_sparse_cache check-evict-insert (#86)

# Degraded mode (keyword-only) rather than refusing to start.
if not os.environ.get("QDRANT_URL"):
    logger.warning(
        "QDRANT_URL is not set — Qdrant semantic search disabled. "
        "Set QDRANT_URL in your .env to enable vector search."
    )
if not _OLLAMA_BASE and not _EMBED_API_KEY and not llm_gateway.proxy_url():
    logger.warning(
        "OLLAMA_BASE_URL and EMBED_API_KEY are both unset — embedding disabled. "
        "Set OLLAMA_BASE_URL for local Ollama or EMBED_API_KEY for a cloud provider."
    )


def _embed_auth_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if _EMBED_API_KEY:
        if _EMBED_API_KEY_HEADER.lower() == "authorization":
            h["Authorization"] = f"Bearer {_EMBED_API_KEY}"
        else:
            h[_EMBED_API_KEY_HEADER] = _EMBED_API_KEY
    return h


def _embed(text: str, use_cache: bool = True) -> list[float] | None:
    """Single-text embed through llm_gateway: the proxy, else OLLAMA_BASE_URL's /v1
    (Ollama with EMBED_API_KEY unset, or a cloud provider with it set).

    ``use_cache=False`` neither reads nor fills the in-process cache, so the result
    reflects the embedder right now (health probes; see ``_embed_uncached``)."""
    cached = _embed_cache.get(text) if use_cache else None
    if cached is not None:
        return cached
    target = llm_gateway.embed_target(_OLLAMA_BASE, _EMBED_MODEL, _embed_auth_headers())
    if not target.base:
        return None
    open_now, remaining = _breaker_is_open("embed")
    if open_now:
        logger.warning("embed brownout active; skipping request for %.2fs", remaining)
        _health_note("embed", False)
        return None
    if not _endpoint_ready(target.base):
        alt = llm_gateway.fallback_target(target, "readiness probe failed")
        if alt is not None and _endpoint_ready(alt.base):
            target = alt
    if not _endpoint_ready(target.base):
        logger.warning("embed readiness gate blocked request: endpoint unreachable (%s)", target.base)
        _health_note("embed", False)
        return None

    def _one_attempt():
        return llm_gateway.embed(target, [text], timeout=_EMBED_TIMEOUT_S)[0]

    try:
        result = _query_points_with_retry(_one_attempt, attempts=_EMBED_RETRY_ATTEMPTS, op="embed")
    except Exception as exc:
        logger.warning("embed failed: %s", exc)
        _health_note("embed", False)
        return None
    _health_note("embed", result is not None)
    if result is not None and use_cache:
        with _embed_cache_lock:
            if len(_embed_cache) >= _EMBED_CACHE_MAXSIZE:
                _embed_cache.pop(next(iter(_embed_cache)))
            _embed_cache[text] = result
    return result


def _embed_uncached(text: str) -> list[float] | None:
    """Live embed for health probes. A probe that embeds a fixed string through the
    cache contacts the embedder once per process and then reports 'ok' from memory
    for the rest of an outage."""
    return _embed(text, use_cache=False)


# 32 hex digits, or 8-4-4-4-12 bare, braced or as a urn. `uuid.UUID` is looser: it
# drops every hyphen (and "urn:"/"uuid:" anywhere) before parsing, so it takes
# "12345678-1234-1234-1234-1234-56789abc", which Qdrant rejects.
_UUID_HYPHENATED = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_POINT_ID_UUID_RE = re.compile(
    rf"[0-9a-fA-F]{{32}}|{_UUID_HYPHENATED}|\{{{_UUID_HYPHENATED}\}}|urn:uuid:{_UUID_HYPHENATED}")


def _valid_point_id(point_id) -> bool:
    """True if Qdrant takes ``point_id`` as a point id: an int in [0, 2**64) or a UUID.

    A str must be a UUID in a form Qdrant parses (simple, hyphenated 8-4-4-4-12,
    braced or urn): ``_qdrant_upsert`` sends str ids, and Qdrant rejects a digit
    string such as "123" as a point id. Anything else is rejected on upsert, so a
    finding carrying such an id can never be indexed under it.
    """
    if isinstance(point_id, bool):
        return False
    if isinstance(point_id, int):
        return 0 <= point_id < 2**64
    if not isinstance(point_id, str):
        return False
    return _POINT_ID_UUID_RE.fullmatch(point_id) is not None


def _overlay_revocation(point_id: str, payload: dict) -> dict:
    """``payload`` with the canonical logs' retraction and resolution state laid over it.

    An upsert replaces the whole payload, so re-indexing a finding from its
    ``findings.jsonl`` row would drop the ``retracted`` / ``resolution`` flags that
    index-side filters read. A finding the logs say nothing about is unchanged.
    Read-only (never creates an investigation directory) and fail-open.
    ``LOCI_UPSERT_OVERLAY=0`` disables.
    """
    inv = str(payload.get("investigation_id") or "")
    if not inv or os.environ.get("LOCI_UPSERT_OVERLAY", "1").strip() == "0":
        return payload
    try:
        # A script that never called inv_store.register() still has a store on disk.
        root = Path(inv_store._root() if inv_store._get_memory_dir else legacy_env.memory_dir())
        inv_path = recall_filter._safe_child(root, inv)
        if inv_path is None:
            return payload
        fid = str(point_id)
        out = dict(payload)
        # The fold behind inv_store._load_retracted_ids, kept as events for the timestamp.
        events = inv_store._retraction_events(inv_path / "retractions.jsonl").get(fid)
        if events:
            ts, active = events[-1]
            if active:
                out["retracted"], out["retracted_at"] = True, ts
            else:
                out.pop("retracted", None)
                out.pop("retracted_at", None)
        resolution = recall_filter._final_resolutions(inv_path).get(fid)
        # "open" only overwrites a value already there: an open finding gains no key.
        if resolution and (resolution != "open" or "resolution" in out):
            out["resolution"] = resolution
        return out
    except Exception as exc:
        logger.warning("Qdrant upsert: retraction/resolution overlay failed for %s in %r: %r",
                       point_id, inv, exc)
        return payload


def _qdrant_upsert(point_id: str, text: str, payload: dict) -> bool:
    """Store a point with dense + sparse vectors. Fails silently.

    Returns True only once the upsert call succeeded, so a caller that counts
    indexed points can tell a written point from a swallowed failure. A payload
    naming a quarantine investigation is never indexed, whichever tool sends it.
    """
    if names_quarantine(payload):
        return False
    client, col = _get_qdrant()
    if client is None:
        return False
    dense_vec = _embed(text)
    if dense_vec is None:
        _health_note("index_write", False)
        return False
    sparse_vec = _embed_sparse(text)
    if sparse_vec is None and "sparse" not in payload:
        # Permanent gap in the store: mark the point so it can be found and re-embedded later.
        payload = {**payload, "sparse": False}
    # Stamp multi-tenancy fields if not already set by the caller.
    _agent_id  = os.environ.get("HERMES_AGENT_ID", "")
    _namespace = os.environ.get("LOCI_NAMESPACE", "")
    if _agent_id and "agent_id" not in payload:
        payload = {**payload, "agent_id": _agent_id}
    if _namespace and "namespace" not in payload:
        payload = {**payload, "namespace": _namespace}
    payload = _overlay_revocation(point_id, payload)  # last: the embed calls above can take seconds
    try:
        from qdrant_client.models import PointStruct
        vector_dict: dict = {"dense": dense_vec}
        if sparse_vec is not None:
            vector_dict["sparse"] = sparse_vec
        client.upsert(
            col,
            points=[PointStruct(id=point_id, vector=vector_dict, payload=payload)],
        )
    except Exception as exc:
        logger.warning("Qdrant upsert failed — finding stored in JSONL but not indexed: %s", exc)
        _health_note("index_write", False)
        return False
    _health_note("index_write", True)
    return True


def _qdrant_degraded_mode(enabled: bool, available: bool, errors, query_success: bool) -> tuple[bool, str | None]:
    """Classify Qdrant degraded mode for the ``degraded_mode`` tool payload.

    Returns ``(active, reason)``.  ``errors`` is only tested for truthiness, so any
    container (or None) is accepted.
    """
    degraded_active = (not enabled) or (not available) or bool(errors) or (enabled and available and not query_success)
    degraded_reason = None
    if not enabled:
        degraded_reason = "qdrant_disabled"
    elif not available:
        degraded_reason = "qdrant_unavailable"
    elif errors:
        degraded_reason = "qdrant_semantic_error"
    elif not query_success:
        degraded_reason = "qdrant_semantic_not_executed"
    return degraded_active, degraded_reason


# Passage chars the cross-encoder sees: 1024 swept against identity recall over three seeds; 512 scored worse than no CE at all.
RERANK_MAX_CHARS = int(os.environ.get("LOCI_RERANK_MAX_CHARS", "1024"))
# Client-wide, not per-collection: sized for the slowest collection searched (5s timed out agent_core_chunks entirely).
_QDRANT_TIMEOUT = float(os.environ.get("LOCI_QDRANT_TIMEOUT", "20"))

# rescore=True recovers the ~0.5-1% recall INT8 costs, oversampling=2.0 feeds it 2x candidates; lazy because qdrant_client is optional.
_QUANT_SEARCH_PARAMS = None


def _quant_search_params():
    """Shared SearchParams. Was hand-built at each call site, and the site that
    forgot it (retrieval_selftest) was then diagnosing a different search path
    from the one production runs."""
    global _QUANT_SEARCH_PARAMS
    if _QUANT_SEARCH_PARAMS is None:
        from qdrant_client.models import SearchParams, QuantizationSearchParams
        _QUANT_SEARCH_PARAMS = SearchParams(
            quantization=QuantizationSearchParams(rescore=True, oversampling=2.0)
        )
    return _QUANT_SEARCH_PARAMS



def _ce_rerank(query: str, rows: list[dict], top_k: int) -> tuple[list[dict], bool]:
    """Cross-encoder rerank of ``rows`` against ``query``, truncated to ``top_k``.

    Returns ``(rows, True)`` when the cross-encoder scored the rows and the sort
    completed.  Returns ``(rows, False)`` — original bi-encoder order, still
    truncated to ``top_k`` — when the cross-encoder is unavailable, scoring raised,
    or the search's rerank budget (``reranker.RerankBudget``: LOCI_RERANK_BUDGET_S,
    LOCI_RERANK_MAX_PAIRS) was already spent, so the return count is consistent
    whether CE is installed or not.

    When the budget runs out part-way the rows scored so far are sorted by ``ce_score``
    and the unscored remainder follows in its original bi-encoder order (still
    ``True``; the shared budget records the search as degraded).
    """
    ce = _get_cross_encoder()
    if ce is not None and rows:
        import reranker
        with reranker.search_budget() as budget:
            try:
                pairs = [(query, str(r.get("text", ""))[:RERANK_MAX_CHARS]) for r in rows]
                scores = reranker.score_pairs(ce, pairs, budget)
            except Exception as exc:
                logger.debug("Cross-encoder reranking failed, using bi-encoder order: %s", exc)
                reranker.mark_error(budget, exc)
                return rows[:top_k], False
        scored = [(row, sc) for row, sc in zip(rows, scores) if sc is not None]
        if scored:
            for row, sc in scored:
                row["ce_score"] = round(sc, 4)
            unscored = [row for row, sc in zip(rows, scores) if sc is None]
            ranked = sorted((row for row, _ in scored), key=lambda r: r.get("ce_score", 0.0), reverse=True)
            return (ranked + unscored)[:top_k], True
    return rows[:top_k], False


def _qdrant_similarity_search(
    query: str,
    *,
    investigation_id: Optional[str] = None,
    limit: int = 10,
    rerank: bool = True,
    min_confidence: Optional[str] = None,
    rerank_top_k: Optional[int] = None,
    conn: Optional[tuple] = None,
    exclude_sources: Optional[list] = None,
) -> dict:
    """Hybrid dense + sparse retrieval with optional cross-encoder reranking.

    ``conn`` is a ``(client, collection)`` pair to search through instead of
    ``_get_qdrant()``; a read-only caller passes ``_qdrant_client_readonly()``
    so searching never reconfigures the collection or runs the startup purge.

    ``exclude_sources`` drops points whose ``source`` is listed, inside Qdrant.

    Two-stage pipeline (per arXiv production recommendations):
    Stage 1 — bi-encoder: retrieve ``limit * 5`` candidates fast via RRF fusion.
    Stage 2 — cross-encoder: if sentence-transformers is available, rerank the
    candidates by full query-passage cross-attention and return the top ``limit``.

    The cross-encoder dramatically improves precision on noisy finding sets (10-40%
    accuracy improvement in the literature) by evaluating query and passage jointly
    instead of as independent vectors. Falls back to bi-encoder scores if the
    cross-encoder is unavailable.
    """
    client, col = conn if conn is not None else _get_qdrant()
    if client is None:
        return {"ok": False, "reason": "qdrant_unavailable", "results": []}
    qdrant_url = os.environ.get("QDRANT_URL", "")
    if qdrant_url and not _endpoint_ready(qdrant_url):
        logger.warning("qdrant readiness gate blocked query: endpoint unreachable (%s)", qdrant_url)
        return {"ok": False, "reason": "qdrant_not_ready", "results": []}

    from qdrant_client.models import (
        Filter, FieldCondition, MatchValue,
        Prefetch, FusionQuery, Fusion,
    )

    # Normalise confidence floor; callers may pass mixed-case ("High", "MEDIUM").
    if min_confidence:
        min_confidence = min_confidence.lower()
    must_conditions = []
    if investigation_id:
        must_conditions.append(FieldCondition(key="investigation_id", match=MatchValue(value=investigation_id)))
    if min_confidence and min_confidence in _CONFIDENCE_RANK:
        from qdrant_client.models import MatchAny
        allowed = [c for c, rank in _CONFIDENCE_RANK.items() if rank >= _CONFIDENCE_RANK[min_confidence]]
        must_conditions.append(FieldCondition(key="confidence", match=MatchAny(any=allowed)))
    must_not_conditions = []
    if exclude_sources:
        from qdrant_client.models import MatchAny
        must_not_conditions.append(FieldCondition(key="source", match=MatchAny(any=list(exclude_sources))))
    search_filter = (Filter(must=must_conditions or None, must_not=must_not_conditions or None)
                     if must_conditions or must_not_conditions else None)

    dense_vec = _embed(query)
    if dense_vec is None:
        return {"ok": False, "reason": "embedding_unavailable", "results": []}

    # rerank_top_k caps the CE batch: investigation_search inflates limit for dedup, which would otherwise mean limit*15 CE pairs.
    output_k = min(rerank_top_k, limit) if rerank_top_k is not None else limit
    fetch_limit = output_k * 5 if rerank else limit * 4

    _search_params = _quant_search_params()

    sparse_vec = _embed_sparse(query)
    if sparse_vec is not None:
        try:
            result = _query_points_with_retry(
                lambda: client.query_points(
                    collection_name=col,
                    prefetch=[
                        Prefetch(query=dense_vec, using="dense", limit=fetch_limit * 2, filter=search_filter),
                        Prefetch(query=sparse_vec, using="sparse", limit=fetch_limit * 2, filter=search_filter),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=fetch_limit,
                    with_payload=True,
                    search_params=_search_params,
                ),
                attempts=_QDRANT_QUERY_RETRY_ATTEMPTS,
                op="qdrant_query",
            )
        except Exception as exc:
            return {"ok": False, "reason": str(exc), "results": []}
        mode = "hybrid"
    else:
        try:
            result = _query_points_with_retry(
                lambda: client.query_points(
                    collection_name=col,
                    query=dense_vec,
                    using="dense",
                    query_filter=search_filter,
                    limit=fetch_limit,
                    with_payload=True,
                    search_params=_search_params,
                ),
                attempts=_QDRANT_QUERY_RETRY_ATTEMPTS,
                op="qdrant_query",
            )
        except Exception as exc:
            return {"ok": False, "reason": str(exc), "results": []}
        mode = "semantic"

    rows = []
    for p in result.points:
        payload = dict(p.payload or {})
        rows.append({"score": round(float(p.score), 4), **payload, "origin": payload.get("origin", "qdrant")})

    if rerank:
        rows, reranked = _ce_rerank(query, rows, output_k)
        if reranked:
            mode = mode + "+reranked"
    else:
        # Honour output_k so the return count matches whether or not CE ran; mnemosyne still feeds the dedup loop.
        rows = rows[:output_k]

    return {"ok": True, "reason": mode, "results": rows}


# Vector layout is fixed under a running process; the alternative is a get_collection per query.
_dense_name_cache: dict = {}


def _dense_vector_name(client, collection: str) -> Optional[str]:
    """Name of the dense vector on ``collection``, or None when it is unnamed.

    ``_qdrant_search_collection`` and ``probe_collection`` take a collection name
    from the caller, so they run against collections this server did not create and
    whose vector is not necessarily called ``dense``. Asking for a name that is not
    there returns ``400 Not existing vector name error`` — which the retrieval path
    catches per-collection and reports as "no results", indistinguishable from a
    collection that genuinely had no match.

    Cheap insurance rather than a live fault: every collection currently in the
    store either uses ``dense`` or is unnamed. Where we create the collection
    ourselves the name is ours and the call sites keep passing it directly.

    When a collection carries several dense vectors, prefer one whose width matches
    this server's embedder; a vector we cannot produce is not a candidate.
    """
    if collection in _dense_name_cache:
        return _dense_name_cache[collection]
    name = None
    try:
        vectors = client.get_collection(collection).config.params.vectors
        if isinstance(vectors, dict) and vectors:
            if "dense" in vectors:
                name = "dense"
            else:
                same_width = [k for k, v in vectors.items()
                              if getattr(v, "size", None) == VECTOR_DIM]
                name = same_width[0] if same_width else sorted(vectors)[0]
    except Exception as exc:
        # Do not cache a failed lookup: a cached None made one transient timeout
        # break every later query on a named-vector collection until restart.
        logger.debug("_dense_vector_name(%s): %r", collection, exc)
        return None
    _dense_name_cache[collection] = name
    return name


def _collection_shape(client, name: str) -> dict:
    """Vector layout of one collection: dense width(s), sparse presence, points.

    Returns {"points", "dense_dims", "named", "sparse"} — dense_dims is a list
    because a named-vector collection can carry several dense vectors.
    """
    info = client.get_collection(name)
    params = info.config.params
    vectors = params.vectors
    named = isinstance(vectors, dict)
    if named:
        dims = sorted({int(v.size) for k, v in vectors.items() if getattr(v, "size", None)})
    elif vectors is not None:
        dims = [int(vectors.size)]
    else:
        dims = []
    sparse = bool(getattr(params, "sparse_vectors", None))
    points = int(getattr(info, "points_count", 0) or 0)
    return {"points": points, "dense_dims": dims, "named": named, "sparse": sparse}


def probe_collection(query_vec, client, name: str, limit: int = 3) -> dict:
    """Can this collection be retrieved from at all? Never raises.

    Deliberately NOT _qdrant_search_collection: that path cross-encodes and
    applies a relevance floor, so a collection of terse rows legitimately
    returns nothing and would look identical to a broken one. This asks about
    wiring, not relevance.

    status is one of:
      ok             rows came back
      empty          the collection holds no points — not a fault
      width_mismatch this server's embedder is the wrong width for it, so every
                     query it makes against this collection will fail
      no_results     queryable, nothing matched
      error          the probe raised
    """
    out = {"collection": name, "hits": 0, "status": "error", "detail": ""}
    try:
        shape = _collection_shape(client, name)
    except Exception as exc:
        out["detail"] = f"get_collection failed: {exc}"
        return out

    out.update({
        "points": shape["points"],
        "dense_dims": shape["dense_dims"],
        "sparse": shape["sparse"],
    })

    if shape["points"] == 0:
        out["status"] = "empty"
        out["detail"] = "no points stored"
        return out

    our_dim = len(query_vec) if query_vec is not None else None
    if our_dim is None:
        out["status"] = "error"
        out["detail"] = "no embedder — dense vector unavailable"
        if _OLLAMA_BASE or _EMBED_API_KEY or llm_gateway.proxy_url():
            out["remediation"] = (
                "The embedder (OLLAMA_BASE_URL / EMBED_API_KEY) is configured but returned "
                "no vector: it is down, timing out, or the embed brownout breaker is open. "
                "Check the embed endpoint and the server log.")
        else:
            out["remediation"] = "Set OLLAMA_BASE_URL or EMBED_API_KEY so the server can embed."
        return out

    if shape["dense_dims"] and our_dim not in shape["dense_dims"]:
        out["status"] = "width_mismatch"
        out["detail"] = (
            f"collection is {'/'.join(str(d) for d in shape['dense_dims'])}-dim, "
            f"this server embeds at {our_dim}"
        )
        out["remediation"] = (
            f"Nothing this server asks can match a {shape['dense_dims'][0]}-dim collection "
            f"while it embeds at {our_dim}. Re-embed the collection, or query it with an "
            f"embedder of its own width."
        )
        return out

    # search_params: without it the probe queries a different path from production, so green would mean nothing.
    kwargs = {"collection_name": name, "query": query_vec, "limit": limit,
              "with_payload": False, "search_params": _quant_search_params()}
    try:
        dense_name = _dense_vector_name(client, name) if shape["named"] else None
        if dense_name:
            points = client.query_points(using=dense_name, **kwargs).points
        else:
            points = client.query_points(**kwargs).points
    except Exception as exc:
        out["status"] = "error"
        out["detail"] = f"query failed: {exc}"
        return out

    out["hits"] = len(points)
    out["status"] = "ok" if points else "no_results"
    out["detail"] = f"{len(points)} row(s)" if points else "queryable, nothing matched"
    return out


def _qdrant_search_collection(
    query: str,
    collection_name: str,
    limit: int = 10,
    query_filter=None,
) -> list[dict]:
    """
    Hybrid search against any named Qdrant collection: dense + sparse prefetch,
    re-scored by dense cosine so ``score`` keeps one scale across collections.
    Falls back to dense-only when sparse vectors are unavailable.
    Returns a flat list of payload dicts with an added 'score' key.
    Raises on Qdrant errors so callers can catch per-collection failures.
    """
    client, _default_col = _get_qdrant()
    if client is None:
        raise RuntimeError("qdrant_unavailable")
    qdrant_url = os.environ.get("QDRANT_URL", "")
    if qdrant_url and not _endpoint_ready(qdrant_url):
        raise RuntimeError("qdrant_not_ready")

    dense_vec = _embed(query)
    if dense_vec is None:
        raise RuntimeError("embedding_unavailable")

    fetch_limit = limit * 5
    sparse_vec = _embed_sparse(query)

    from qdrant_client.models import Prefetch

    # Detect whether this collection uses named vectors (dense/sparse) or a flat vector.
    try:
        col_info = client.get_collection(collection_name)
        vectors_config = col_info.config.params.vectors
        has_named_vectors = isinstance(vectors_config, dict)
        # Sparse vectors are declared in params.sparse_vectors, never in the dense map
        # (params.vectors) -- reading the latter made the hybrid branch unreachable.
        sparse_config = getattr(col_info.config.params, "sparse_vectors", None) or {}
        has_sparse_index = has_named_vectors and "sparse" in sparse_config
    except Exception:
        has_named_vectors = False
        has_sparse_index = False

    # The dense vector is not always called "dense" — see _dense_vector_name.
    dense_name = _dense_vector_name(client, collection_name) if has_named_vectors else None
    if has_named_vectors and dense_name is None:
        has_named_vectors = False        # nothing nameable to query; fall through to flat

    _qsp = _quant_search_params()

    if has_named_vectors and has_sparse_index and sparse_vec is not None:
        # Hybrid candidate pool (dense + sparse prefetch), scored by dense cosine.
        # Callers compare ``score`` against cosine-scale thresholds (memory_surface's
        # 0.25 floor) and merge it with dense-only collections, so an RRF rank score
        # (~0.03) here would silently drop every hit; sparse contributes recall only.
        result = _query_points_with_retry(
            lambda: client.query_points(
                collection_name=collection_name,
                prefetch=[
                    Prefetch(query=dense_vec, using=dense_name, limit=fetch_limit * 2,
                             filter=query_filter),
                    Prefetch(query=sparse_vec, using="sparse", limit=fetch_limit * 2,
                             filter=query_filter),
                ],
                query=dense_vec,
                using=dense_name,
                limit=fetch_limit,
                with_payload=True,
                query_filter=query_filter,
                search_params=_qsp,
            ),
            attempts=_QDRANT_QUERY_RETRY_ATTEMPTS,
            op="qdrant_query",
        )
    elif has_named_vectors:
        result = _query_points_with_retry(
            lambda: client.query_points(
                collection_name=collection_name,
                query=dense_vec,
                using=dense_name,
                limit=fetch_limit,
                with_payload=True,
                query_filter=query_filter,
                search_params=_qsp,
            ),
            attempts=_QDRANT_QUERY_RETRY_ATTEMPTS,
            op="qdrant_query",
        )
    else:
        # Flat/unnamed vector collection (agent_core_chunks, gl_decision_library, etc.)
        result = _query_points_with_retry(
            lambda: client.query_points(
                collection_name=collection_name,
                query=dense_vec,
                limit=fetch_limit,
                with_payload=True,
                query_filter=query_filter,
                search_params=_qsp,
            ),
            attempts=_QDRANT_QUERY_RETRY_ATTEMPTS,
            op="qdrant_query",
        )

    rows = []
    for p in result.points:
        payload = dict(p.payload or {})
        rows.append({
            "score": round(float(p.score), 4),
            # Before the payload spread so a payload's own id wins; callers dedup on (origin, id).
            "id": str(p.id),
            **payload,
            "origin": collection_name,
        })

    rows, _ = _ce_rerank(query, rows, limit)

    return rows
