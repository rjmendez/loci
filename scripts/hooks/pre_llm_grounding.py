#!/usr/bin/env python3
"""
pre_llm_call hook — multi-collection Qdrant grounding (v3)

Architecture:
  1. Extract intent from user message
  2. Embed via nomic-embed-text on Ollama (70ms warm)
  3. Fan-out parallel Qdrant searches across all 768-dim collections (~30ms)
  4. Merge + rank by score * importance, deduplicate, truncate
  5. Inject MEMORY MATCH block into context

Collections searched per turn:
  mnemosyne         (198 pts)   — personal facts, preferences, project notes
  loci_sessions   (126 pts)   — past conversation history
  loci_memory     (89 pts)    — investigation notes, research findings
  ecc_skills        (262 pts)   — skill library knowledge
  agent_core_chunks (3.09M pts) — great-library KB (DAMA, infra, code, telemetry)
  dama_gotchi_code  (24.9k pts) — DAMA codebase search
  prometheus_dama_code (2,605 pts) — prometheus DAMA codebase

Benchmarks (vs v2 BeamMemory):
  v2 (BeamMemory / SQLite):  ~1500ms per turn
  v3 (this hook):            ~100ms per turn (70ms embed + 30ms parallel Qdrant)

v3 changes vs v2:
  - Removes BeamMemory / SQLite dependency entirely — pure Qdrant path
  - Embeds via Ollama directly (nomic-embed-text, same model used everywhere)
  - Fan-out to all 768-dim collections in a single parallel sweep
  - Score fusion: Qdrant cosine score * importance weight (where available)
  - FTS fallback: if Ollama is down, falls back to BeamMemory (v2 path)
  - Rules index injection preserved from v2
  - Subagent skip, min-length guard preserved from v2

Revocation (see revocation.py): retracted and superseded rows are filtered out of the
Qdrant searches, then checked against the canonical list built by
scripts/build_revocation_list.py.

Injection log: each Claude Code turn appends a turn_start and a turn_end row to
<LOCI_MEMORY_DIR>/../instrumentation/memory_use_hook.jsonl -- ids, text hashes,
scores and counts, never prompt or memory text. HOOK_USE_LOG=0 turns it off.

Tags: HOOK_BLOCK_TAGS=1 (off by default) adds ``f:<first 8 of the finding id>`` to each
line that has a finding id and asks the model to name the tag of an item it relied on;
session_end_sync.py logs those mentions.

Ranker A/B: HOOK_AB_VARIANT=v3+phero or v3+use_prior (empty by default) puts half of the
sessions, by hash of the session id, on the variant. The arm is logged, and
scripts/memory_use_fold.py takes the one verdict. Nothing here changes the default.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple, Optional

# Accept the legacy HERMES_* spelling. Deployed copies sit in ~/.claude/hooks
# next to legacy_env.py and revocation.py; the repo copy finds them as siblings too.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from legacy_env import apply as _apply_legacy_env
    _apply_legacy_env()
except Exception:
    pass

# Not guarded: a hook deployed without its revocation rules must not search unfiltered.
import revocation
import log_lock

# Spreading activation enrichment (SA-RAG, arxiv 2512.15922).
_SA_MODULE = None
try:
    import importlib.util as _ilu
    _sa_path = os.path.join(os.path.dirname(__file__), "..", "spreading_activation.py")
    _sa_path = os.path.normpath(_sa_path)
    if os.path.exists(_sa_path):
        _spec = _ilu.spec_from_file_location("spreading_activation", _sa_path)
        _SA_MODULE = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_SA_MODULE)
except Exception:
    pass


def _env_num(name: str, default, positive: bool = False):
    """A numeric setting of ``default``'s type. Unset or unusable (not a number, not
    finite, or not above zero where ``positive``) gives the default: a typo in an env
    file must not end the hook."""
    try:
        value = type(default)(os.environ.get(name, default))
        usable = math.isfinite(value) and (value > 0 or not positive)
    except (ValueError, OverflowError):
        return default
    return value if usable else default


SA_ENABLED    = os.environ.get("HOOK_SA_ENABLED", "true").lower() not in ("false", "0", "no")
SA_TIMEOUT_MS = _env_num("HOOK_SA_TIMEOUT_MS", 25.0)  # skip if SA takes > 25ms

# ── env ──────────────────────────────────────────────────────────────────────
_HERMES_HOME    = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
_HERMES_PROFILE = os.environ.get("HERMES_PROFILE", "")
_PROFILE_DIR    = (os.path.join(_HERMES_HOME, "profiles", _HERMES_PROFILE)
                   if _HERMES_PROFILE else _HERMES_HOME)


def _load_env_file(path: str) -> None:
    """Fill unset variables from a KEY=VALUE file. An unreadable file or a line the
    environment rejects (a NUL byte) is skipped; the hook runs on what is left."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except (OSError, ValueError):
        return
    for line in lines:
        key, sep, value = line.strip().partition("=")
        key = key.strip()
        if not key or not sep or key.startswith("#"):
            continue
        try:
            os.environ.setdefault(key, value.strip().strip("\"'"))
        except (OSError, ValueError):
            continue


# An exported embedding endpoint outranks every file. The two names for it are
# compared only within a tier, so note here which one the caller exported.
_OLLAMA_EXPORTED_ALONE = (bool(os.environ.get("OLLAMA_BASE_URL"))
                          and not os.environ.get("MNEMOSYNE_EMBEDDING_API_URL"))

_load_env_file(os.path.join(_PROFILE_DIR, ".env"))
# Copilot CLI runs outside the Hermes profile and has only the Loci env file.
_load_env_file(os.environ.get("LOCI_ENV_FILE",
                              os.path.join(os.path.expanduser("~"), ".loci", ".env")))

# Endpoints still unset come from the chain the MCP server uses (repo .env files, then
# backends.toml). LOCI_CONFIG="" means unset, as in mcp/backends.py. A copy of this hook
# deployed without the repo has no mcp/ beside it and keeps what it has.
_LOCI_CONFIG = (os.environ.get("LOCI_CONFIG")
                or os.path.join(os.path.expanduser("~"), ".loci", "backends.toml"))
try:
    if os.path.exists(_LOCI_CONFIG):
        _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        _MCP_DIR = os.path.join(_REPO_ROOT, "mcp")
        if _MCP_DIR not in sys.path:
            sys.path.insert(0, _MCP_DIR)
        import backends as _backends
        # load_env probes localhost:11434 before it reads [ollama].url, up to 1 s on every
        # prompt. OLLAMA_URL answers it without the probe, and still ranks below an
        # OLLAMA_BASE_URL from the repo .env files.
        _configured = _backends._cfg("ollama", "url", "")
        _lend = bool(_configured) and not (os.environ.get("OLLAMA_BASE_URL")
                                           or os.environ.get("OLLAMA_URL"))
        if _lend:
            os.environ["OLLAMA_URL"] = _configured
        try:
            _backends.load_env(_REPO_ROOT)
        finally:
            if _lend:
                os.environ.pop("OLLAMA_URL", None)
except Exception:
    pass

if _OLLAMA_EXPORTED_ALONE:
    os.environ.pop("MNEMOSYNE_EMBEDDING_API_URL", None)

# ── constants ─────────────────────────────────────────────────────────────────
QDRANT_URL   = os.environ.get("QDRANT_URL")
QDRANT_KEY   = os.environ.get("QDRANT_API_KEY", "")
def _embed_base_url() -> Optional[str]:
    """OpenAI-compatible embeddings base. OLLAMA_BASE_URL is a bare host and needs
    /v1; MNEMOSYNE_EMBEDDING_API_URL is already a full /v1 endpoint and wins when both
    are present. session_end_sync._embeddings_url must keep the same order: it writes
    the vectors this hook searches."""
    api = os.environ.get("MNEMOSYNE_EMBEDDING_API_URL")
    if api:
        return api.rstrip("/")
    base = os.environ.get("OLLAMA_BASE_URL")
    return f"{base.rstrip('/')}/v1" if base else None


OLLAMA_URL   = _embed_base_url()
EMBED_MODEL  = os.environ.get("MNEMOSYNE_EMBEDDING_MODEL",   "nomic-embed-text")
_EMBED_API_KEY        = os.environ.get("EMBED_API_KEY", "")
_EMBED_API_KEY_HEADER = os.environ.get("EMBED_API_KEY_HEADER", "Authorization")

RULES_DIR    = os.environ.get("HOOK_RULES_DIR",
                              os.path.join(_PROFILE_DIR, "rules"))

RECALL_TOP_K      = _env_num("HOOK_RECALL_TOP_K", 3)
MIN_IMPORTANCE    = _env_num("HOOK_RECALL_MIN_IMPORTANCE", 0.2)
MIN_SCORE         = _env_num("HOOK_RECALL_MIN_SCORE", 0.55)
# Every named collection on this instance uses "dense"; overridable if that changes.
VECTOR_NAME       = os.environ.get("HOOK_RECALL_VECTOR_NAME",    "dense")
MAX_CONTENT_CHARS = _env_num("HOOK_RECALL_MAX_CHARS", 200)
RULES_MAX_CHARS   = _env_num("HOOK_RULES_MAX_CHARS", 1200)
EMBED_TIMEOUT     = _env_num("HOOK_EMBED_TIMEOUT", 3.0)
QDRANT_TIMEOUT    = _env_num("HOOK_QDRANT_TIMEOUT", 2.0)
WORKERS           = _env_num("HOOK_QDRANT_WORKERS", 8, positive=True)
# Worst case = EMBED_TIMEOUT + QDRANT_TIMEOUT + FALLBACK_TIMEOUT + startup. The host hook timeout
# (settings.json) must stay above that, or the host kills us and discards the visible WARNING.
FALLBACK_TIMEOUT  = _env_num("HOOK_FALLBACK_TIMEOUT", 3.0)
# A hit already injected into this session is not repeated for this long. 0 turns that off.
RECENT_TTL_S      = _env_num("HOOK_RECENT_TTL_S", 1800.0)
# "off": no search and no memory lines. Anything else: advisory lines, the default.
INJECT_MODE       = os.environ.get("HOOK_INJECT_MODE", "advisory").strip().lower()

# Revocation. HOOK_REVOCATION_FILTER=0 turns off both the Qdrant filter and the list.
# A source variable set to the empty string excludes no source.
REVOCATION_FILTER = os.environ.get("HOOK_REVOCATION_FILTER", "1").strip() != "0"
EXCLUDE_SOURCES = revocation.parse_sources(
    os.environ.get("HOOK_EXCLUDE_SOURCES", revocation.DEFAULT_EXCLUDE_SOURCES))
EXCLUDE_SOURCES_MNEMOSYNE = revocation.parse_sources(
    os.environ.get("HOOK_EXCLUDE_SOURCES_MNEMOSYNE",
                   revocation.DEFAULT_EXCLUDE_SOURCES_MNEMOSYNE))
# Never derived from "~": under the Windows wrapper that is the WSL home, which the
# server does not write to.
_MEMORY_DIR = os.environ.get("LOCI_MEMORY_DIR", "")
REVOCATION_LIST_PATH = revocation.list_path(_MEMORY_DIR) if _MEMORY_DIR else None

# Injection log, beside the server's memory_use.jsonl. Like the list above it is
# never derived from "~".
USE_LOG_ENABLED = os.environ.get("HOOK_USE_LOG", "1").strip() != "0"
USE_LOG_PATH = (Path(_MEMORY_DIR).parent / "instrumentation" / "memory_use_hook.jsonl"
                if _MEMORY_DIR else None)
USE_LOG_MAX_BYTES = 8 * 1024 * 1024
USE_LOG_KEEP = 4                # rotated files kept beside the live one
USE_LOG_MAX_CANDIDATES = 16

# Finding tags in the block; off unless exactly 1. Rows then carry block_format 2.
BLOCK_TAGS = os.environ.get("HOOK_BLOCK_TAGS", "0").strip() == "1"
_TAG_FOOTER = " If a recalled item changes your answer, name its tag."

# Must sum to 1.0.
RANKER_W_RELEVANCE = _env_num("HOOK_RANKER_W_RELEVANCE", 0.50)
RANKER_W_RECENCY   = _env_num("HOOK_RANKER_W_RECENCY", 0.20)
RANKER_W_TRUST     = _env_num("HOOK_RANKER_W_TRUST", 0.15)
RANKER_W_TYPE      = _env_num("HOOK_RANKER_W_TYPE", 0.15)
# Half-life for recency decay (days). 7 = a week-old finding scores 0.5 on recency.
RECENCY_HALFLIFE_DAYS = _env_num("HOOK_RECENCY_HALFLIFE_DAYS", 7.0, positive=True)
# MMR lambda: 1.0 = pure relevance, 0.0 = pure diversity.
MMR_LAMBDA = _env_num("HOOK_MMR_LAMBDA", 0.75)

# Stigmergic recall: retrieval deposits pheromone, timestamp decay prevents monoculture lock-in.
# Off by default: exposure reinforcing itself has no measured benefit. Turn it on with
# HOOK_PHERO_BETA=0.08 and HOOK_PHERO_DEPOSIT=1.0.
PHERO_BETA         = _env_num("HOOK_PHERO_BETA", 0.0)  # score boost coefficient
PHERO_HALFLIFE_H   = _env_num("HOOK_PHERO_HALFLIFE_H", 24.0, positive=True)    # pheromone half-life in hours
PHERO_DEPOSIT      = _env_num("HOOK_PHERO_DEPOSIT", 0.0)   # per retrieval; <= 0 writes nothing
PHERO_EPSILON      = _env_num("HOOK_PHERO_EPSILON", 0.05)  # ε-exploration probability

# Ranker A/B. Arm A is the ranker above. v3+phero turns pheromone on in arm B and holds
# it off in arm A, so the two differ whatever the settings above say. v3+use_prior scales
# arm B's relevance by how often a finding was used when injected, as the fold fitted it.
AB_VARIANTS = ("v3+phero", "v3+use_prior")
AB_VARIANT = os.environ.get("HOOK_AB_VARIANT", "").strip()
if AB_VARIANT and AB_VARIANT not in AB_VARIANTS:
    print("pre_llm_grounding: unknown HOOK_AB_VARIANT, every session stays in arm A",
          file=sys.stderr)
    AB_VARIANT = ""
AB_PHERO_BETA = 0.08
AB_PHERO_DEPOSIT = 1.0
USE_PRIOR_PATH = USE_LOG_PATH.parent / "use_prior.json" if USE_LOG_PATH else None
USE_PRIOR_MAX_AGE_S = 14 * 86400

# Project-specific collections are added via GROUNDING_EXTRA_COLLECTIONS=name1,name2.
_EXTRA_FIELD_MAP: dict[str, tuple] = {
    "ecc_skills":        ("content_preview", None, True),
    "agent_core_chunks": ("text",            None, False),
    "dama_gotchi_code":  ("text",            None, True),
}
_DEFAULT_EXTRA_FIELDS = ("text", None, True)

# fmt: (collection, content_field, importance_field_or_None, use_named_vector)
_BASE_COLLECTIONS = [
    ("mnemosyne",       "content",         "importance", True),
    ("loci_sessions", "content_preview", None,         True),
    # numeric_confidence, not confidence: the producer writes BOTH — a float
    # here and the 'high'/'medium'/'low' label that _multi_signal_score reads.
    # float()ing the label raised, losing this lane on every prompt.
    ("loci_memory",   "text",            "numeric_confidence", True),
]
_extra_names = [
    c.strip() for c in os.environ.get("GROUNDING_EXTRA_COLLECTIONS", "").split(",")
    if c.strip()
]
COLLECTIONS = _BASE_COLLECTIONS + [
    (name,) + _EXTRA_FIELD_MAP.get(name, _DEFAULT_EXTRA_FIELDS)
    for name in _extra_names
]

GROUNDING_DIRECTIVE = os.environ.get("GROUNDING_DIRECTIVE") or (
    "[GROUNDING DIRECTIVE — active every turn]\n"
    "Before answering from parametric knowledge:\n"
    "1. RECALL from memory: use the mnemosyne recall tool for the topic\n"
    "2. SEARCH: use available code search and artifact tools\n"
    "3. WEB SEARCH: for current events, versions, external documentation\n"
    "4. SESSION SEARCH: for 'what did we do about X' questions\n"
    "Skip recall only when the answer comes directly from tool output in this turn."
)

# Navigation only; every other slash command is grounded because it may touch code.
NAVIGATION_SLASH_COMMANDS: frozenset[str] = frozenset({
    "/help", "/clear", "/compact", "/cost", "/status",
    "/history", "/ide", "/doctor", "/login", "/logout",
})


# ── embedding ─────────────────────────────────────────────────────────────────

def _embed_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if _EMBED_API_KEY:
        h["Authorization" if _EMBED_API_KEY_HEADER.lower() == "authorization"
          else _EMBED_API_KEY_HEADER] = (
            f"Bearer {_EMBED_API_KEY}"
            if _EMBED_API_KEY_HEADER.lower() == "authorization"
            else _EMBED_API_KEY
        )
    return h


def _embed(text: str) -> Optional[list[float]]:
    """Get embedding vector via OpenAI-compat /v1/embeddings endpoint.
    Works with Ollama (no auth) and cloud providers (set EMBED_API_KEY)."""
    if not OLLAMA_URL:
        return None
    url = f"{OLLAMA_URL.rstrip('/')}/embeddings"
    body = json.dumps({"model": EMBED_MODEL, "input": [text]}).encode()
    req = urllib.request.Request(url, data=body, headers=_embed_headers(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
            d = json.loads(resp.read())
        return d["data"][0]["embedding"]
    except Exception:
        return None


# ── Qdrant search ─────────────────────────────────────────────────────────────

class _SearchFailed(Exception):
    """One collection's search did not complete. Raised so the fan-out can tell
    'nothing matched' apart from 'every request failed' — the wrong named-vector
    request shape returned an empty list from all three base collections for
    months, and an empty list is what a genuinely unmatched query looks like."""


def _search_filter(collection: str) -> Optional[dict]:
    """The revocation filter for one collection; None where none applies."""
    if not REVOCATION_FILTER:
        return None
    if collection == "loci_memory":
        return revocation.loci_memory_filter(EXCLUDE_SOURCES)
    if collection == "mnemosyne":
        return revocation.mnemosyne_filter(EXCLUDE_SOURCES_MNEMOSYNE)
    return None


def _search_collection(
    collection: str,
    vector: list[float],
    content_field: str,
    importance_field: Optional[str],
    named_vec: bool,
    top_k: int = 5,
) -> list[dict]:
    """Search one Qdrant collection, return normalised hit dicts."""
    url = f"{QDRANT_URL}/collections/{collection}/points/search"
    vec_payload = {"name": VECTOR_NAME, "vector": vector} if named_vec else vector
    request = {
        "vector": vec_payload,
        "limit": top_k,
        "with_payload": True,
        "with_vector": False,
    }
    query_filter = _search_filter(collection)
    if query_filter:
        # A rejected filter fails this collection. It is never retried without it.
        request["filter"] = query_filter
    body = json.dumps(request).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={
            "Content-Type": "application/json",
            "api-key": QDRANT_KEY,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=QDRANT_TIMEOUT) as resp:
            d = json.loads(resp.read())
    except Exception:
        raise _SearchFailed(collection)

    hits = []
    for pt in d.get("result") or []:   # error envelopes carry "result": null
        score = pt.get("score", 0.0)
        if score < MIN_SCORE:
            continue
        payload = pt.get("payload") or {}
        content = payload.get(content_field, "")
        if not content:
            for f in ("text", "content", "content_preview", "description"):
                content = payload.get(f, "")
                if content:
                    break
        if not content:
            continue
        importance = float(payload.get(importance_field, 0.5) or 0.5) \
            if importance_field else 0.5
        hits.append({
            "collection": collection,
            "point_id": pt.get("id"),   # needed for pheromone deposit
            "score": score,
            "importance": importance,
            "fused": score * importance,
            "content": str(content),
            "payload": payload,
        })
    return hits


def search_filtered(vector: list[float], collections: Optional[list] = None,
                    top_k: Optional[int] = None) -> tuple[list[dict], int]:
    """Search ``collections`` (default: all configured) with the revocation filter.

    Returns ``(hits, failed)``: ``failed`` counts the collections whose search did not
    complete.
    """
    cols = COLLECTIONS if collections is None else collections
    limit = RECALL_TOP_K if top_k is None else top_k
    hits: list[dict] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(_search_collection, col, vector, cf, impf, named, limit)
                   for col, cf, impf, named in cols]
        for f in as_completed(futures):
            try:
                hits.extend(f.result())
            except Exception:
                failed += 1
    return hits, failed


# ── revocation list ───────────────────────────────────────────────────────────

# Hits from these carry no finding id, so only their text can be matched.
_IDLESS_COLLECTIONS = ("mnemosyne", "mnemosyne_sa", "mnemosyne_beam")


def drop_revoked(hits: list[dict],
                 revocation_list: Optional[tuple] = None,
                 dropped: Optional[dict] = None) -> tuple[list[dict], str]:
    """Drop the hits the canonical list revokes. Returns ``(kept, list status)``.

    Status is ``ok``, ``stale``, ``missing`` or ``off``. Unless it is ``ok``, a kept
    id-less hit is marked ``retraction_unknown``. Text hashes are never applied to a
    hit that has an id: a live finding may repeat a retracted one's words.

    ``dropped``, when given, has its ``retracted``, ``superseded`` and ``text_match``
    counts raised for the hits removed here.
    """
    if not REVOCATION_FILTER:
        return list(hits), "off"
    data, status = revocation_list or revocation.load_list(REVOCATION_LIST_PATH)
    kept = []
    for h in hits:
        payload = h.get("payload") or {}
        finding_ids = [str(v) for v in (payload.get("id"), payload.get("finding_id")) if v]
        point_id = str(h.get("point_id") or "")
        listed = next((i for i in finding_ids + [point_id] if i in data["ids"]), None)
        if listed is not None:
            if dropped is not None:
                dropped["superseded" if data["ids"][listed] == "s" else "retracted"] += 1
            continue
        if not finding_ids and (h.get("collection") in _IDLESS_COLLECTIONS or not point_id):
            text = str(h.get("content") or "").strip()
            if revocation.text_hash(text) in data["text_hashes"]:
                if dropped is not None:
                    dropped["text_match"] += 1
                continue
            if status != "ok":
                h = {**h, "retraction_unknown": True}
        kept.append(h)
    return kept, status


# ── BeamMemory fallback ───────────────────────────────────────────────────────

def _beam_fallback_unbounded(query: str) -> list[dict]:
    """v2 BeamMemory path — used only when embedding or every Qdrant search failed."""
    MNEMOSYNE_ROOT = os.path.expanduser("~/.hermes/mnemosyne")
    HERMES_VENV_SITE = os.path.expanduser(
        "~/.hermes/hermes-agent/venv/lib/python3.11/site-packages"
    )
    for p in (HERMES_VENV_SITE, MNEMOSYNE_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from mnemosyne.core.beam import BeamMemory  # type: ignore
    except ImportError:
        return []
    try:
        beam = BeamMemory(session_id=os.environ.get("HERMES_AGENT_ID", "hermes"))
        results = beam.recall(
            query, top_k=RECALL_TOP_K,
            vec_weight=0.5, fts_weight=0.3, importance_weight=0.2,
        )
        return [
            {
                "collection": "mnemosyne_beam",
                "score": r.get("score", 0.5),
                "importance": r.get("importance", 0.5),
                "fused": r.get("score", 0.5) * r.get("importance", 0.5),
                "content": r.get("content", ""),
            }
            for r in results
            if r.get("importance", 0) >= MIN_IMPORTANCE
        ]
    except Exception:
        return []


_fallback_abandoned = False


def _beam_fallback(query: str) -> list[dict]:
    """BeamMemory recall bounded by FALLBACK_TIMEOUT.

    The import and recall read a slow share and have no timeout of their own. Unbounded, a
    dark embedding backend pushes the hook past the host timeout and the host discards its
    output. On timeout return [] so the caller emits its visible WARNING. The worker is a
    daemon thread; the entry point then leaves with os._exit so nothing it started can hold
    the interpreter open.
    """
    global _fallback_abandoned
    box: list = []

    def _run() -> None:
        box.append(_beam_fallback_unbounded(query))

    t = threading.Thread(target=_run, name="beam-fallback", daemon=True)
    t.start()
    t.join(FALLBACK_TIMEOUT)
    if t.is_alive():
        _fallback_abandoned = True
        return []
    return box[0] if box else []


# ── recently injected ─────────────────────────────────────────────────────────

def _drop_recent(hits: list[dict], session_id: str) -> list[dict]:
    """Drop hits this session was given in the last RECENT_TTL_S seconds: the same few
    memories otherwise return every turn. Without a session id nothing is dropped, since
    one session's history must not hide rows from another. Fails open.
    """
    if not session_id or RECENT_TTL_S <= 0:
        return hits
    try:
        path = Path(tempfile.gettempdir()) / "claude_hook_recent.json"
        now = time.time()
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
        if not isinstance(stored, dict):
            stored = {}
        seen = {k: t for k, t in stored.items()
                if isinstance(t, (int, float)) and now - t < RECENT_TTL_S}
        session = hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()[:16]
        kept = []
        for h in hits:
            text = str(h.get("content") or h.get("point_id")).strip()[:160]
            key = session + ":" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
            if key in seen:
                continue
            seen[key] = now
            kept.append(h)
    except Exception:
        return hits
    _write_atomic(path, json.dumps(seen))
    return kept


def _write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` in one step so a concurrent reader never sees half a file.
    Best-effort."""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


# ── ranker arm ────────────────────────────────────────────────────────────────

class _Ranker(NamedTuple):
    arm: str
    name: str
    beta: float                 # pheromone boost
    deposit: float              # pheromone per retrieval
    priors: Optional[dict]      # finding id -> (uses, injections); None: no multiplier
    variant: str                # "" for a turn that is in no experiment
    prior_status: str           # ok, stale or missing under v3+use_prior, else ""


def _current_ranker() -> _Ranker:
    return _Ranker("A", "v3", PHERO_BETA, PHERO_DEPOSIT, None, "", "")


def _load_use_prior() -> tuple[Optional[dict], str]:
    """``(priors, status)``. A file fitted more than USE_PRIOR_MAX_AGE_S ago is not used."""
    try:
        data = json.loads(USE_PRIOR_PATH.read_text(encoding="utf-8"))
        fitted = datetime.fromisoformat(data["fitted_ts"].replace("Z", "+00:00"))
        if fitted.tzinfo is None:
            fitted = fitted.replace(tzinfo=timezone.utc)
        priors = {str(k): (int(v["uses"]), int(v["injections"])) for k, v in data["ids"].items()}
        if any(min(counts) < 0 for counts in priors.values()):
            raise ValueError("negative count")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None, "missing"
    if time.time() - fitted.timestamp() > USE_PRIOR_MAX_AGE_S:
        return None, "stale"
    return priors, "ok"


def _ranker_for(session_id: str, logged: bool) -> _Ranker:
    """The session's arm. A turn that is not logged cannot be measured, and one without a
    session id cannot be assigned: both keep the current ranker."""
    current = _current_ranker()
    if not (AB_VARIANT and session_id and logged):
        return current
    arm_b = int(hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()[:8], 16) % 2
    if AB_VARIANT == "v3+phero":
        if arm_b:
            return _Ranker("B", AB_VARIANT, AB_PHERO_BETA, AB_PHERO_DEPOSIT, None, AB_VARIANT, "")
        return _Ranker("A", "v3", 0.0, 0.0, None, AB_VARIANT, "")
    priors, status = _load_use_prior()
    if arm_b:
        return current._replace(arm="B", name=AB_VARIANT, priors=priors, variant=AB_VARIANT,
                                prior_status=status)
    return current._replace(variant=AB_VARIANT, prior_status=status)


def _use_prior(priors: dict, finding_id: str) -> float:
    """Smoothed use rate of a finding; one never injected reads 1/5."""
    uses, injections = priors.get(finding_id, (0, 0))
    return (uses + 1) / (injections + 5)


def _prior_multiplier(prior: float) -> float:
    return min(1.15, max(0.85, 0.85 + 0.6 * prior))


# ── injection log ─────────────────────────────────────────────────────────────
# Read by the memory-use fold. Nothing here may raise into main() or change the block.

def _rotate_log(path: Path) -> None:
    """``name`` -> ``name.1`` -> ... -> ``name.<USE_LOG_KEEP>``; the oldest is replaced."""
    for n in range(USE_LOG_KEEP - 1, 0, -1):
        older = path.with_name(f"{path.name}.{n}")
        if older.exists():
            os.replace(older, path.with_name(f"{path.name}.{n + 1}"))
    os.replace(path, path.with_name(f"{path.name}.1"))


def _append_log_row(path: Path, row: dict) -> None:
    """Append one row, one writer at a time (log_lock.py says why). Nothing is raised."""
    try:
        line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        with log_lock.held(path):
            try:
                size = path.stat().st_size
                if size and size + len(line) > USE_LOG_MAX_BYTES:
                    _rotate_log(path)
            except OSError:
                pass    # no file yet, or a reader holds one open: append anyway
            flags = (os.O_WRONLY | os.O_APPEND | os.O_CREAT
                     | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
            fd = os.open(path, flags, 0o666)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
    except Exception as error:
        try:    # stderr may be on the same full disk
            print(f"pre_llm_grounding: injection log row not written ({type(error).__name__})",
                  file=sys.stderr)
        except Exception:
            pass


def _log_number(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(number, 4) if math.isfinite(number) else None


def _finding_id(hit: dict) -> str:
    """The finding a hit came from, or "". A loci_memory point id is the finding id;
    other collections have their own ids."""
    if str(hit.get("collection") or "") == "loci_memory":
        return str(hit.get("point_id") or "")
    return str((hit.get("payload") or {}).get("finding_id") or "")


def _log_candidate(hit: dict, rank: Optional[int], now_ts: float, beta: float) -> dict:
    """One candidate as ids, a text hash and numbers. ``rank`` is its line in the
    block, None when it was not injected. ``ph`` is the pheromone share of ``ms``."""
    payload = hit.get("payload") or {}
    collection = str(hit.get("collection") or "")
    return {
        "c": collection,
        "id": _finding_id(hit),
        "inv": str(payload.get("investigation_id") or ""),
        "src": str(payload.get("source") or ""),
        "tier": str(payload.get("evidence_provenance_tier") or ""),
        "th": revocation.text_hash(str(hit.get("content") or "").strip()),
        "s": _log_number(hit.get("score")),
        "ms": _log_number(hit.get("_ms_score")),
        "ph": _log_number(beta * math.log1p(_effective_pheromone(payload, now_ts))),
        "sel": rank is not None,
        "rank": rank,
        "explored": bool(hit.get("_explored")),
    }


class _TurnLog:
    """The two rows of one turn. main() fills the fields as it goes."""

    def __init__(self, host_event: str, session_id: str, subagent: bool):
        # Only the Claude Code events are in the row schema; a Hermes turn is not logged.
        logged = USE_LOG_ENABLED and host_event in _CLAUDE_CONTEXT_EVENTS
        self.path = USE_LOG_PATH if logged else None
        if logged and self.path is None:
            print("pre_llm_grounding: LOCI_MEMORY_DIR is not set, injection log off",
                  file=sys.stderr)
        self.host_event = host_event
        self.event_id = os.urandom(8).hex()
        self.session = (hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()[:16]
                        if session_id else "")
        # A subagent has no use observer: its rows are never in a use denominator.
        self.observer = host_event == "UserPromptSubmit" and not subagent
        self.list_status = ""       # stays "" on a turn that never consulted the list
        # "source" stays empty: rows the Qdrant filter excludes never reach the hook.
        self.dropped: dict = {"retracted": 0, "superseded": 0, "text_match": 0, "source": {}}
        self.fallback = False
        self.ranker = _ranker_for(session_id, self.path is not None)
        self.epsilon = 0.0          # exploration probability of this turn's selection
        self.pool: list[dict] = []  # the hits selection chose from
        self.rendered: list[dict] = []  # the hits that became lines, in line order

    def _row(self, event: str) -> dict:
        return {
            "schema": 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "event_id": self.event_id,
            "session": self.session,
            "host_event": self.host_event,
        }

    def _candidates(self) -> list[dict]:
        """At most USE_LOG_MAX_CANDIDATES of the pool, in pool order: the injected
        ones first claim a place, then an explored one, then the best ranked."""
        ranks = {id(h): n for n, h in enumerate(self.rendered)}
        claim = sorted(range(len(self.pool)), key=lambda i: (
            id(self.pool[i]) not in ranks, not self.pool[i].get("_explored"), i))
        now_ts = time.time()
        return [_log_candidate(self.pool[i], ranks.get(id(self.pool[i])), now_ts, self.ranker.beta)
                for i in sorted(claim[:USE_LOG_MAX_CANDIDATES])]

    def start(self) -> None:
        if self.path is not None:
            _append_log_row(self.path, self._row("turn_start"))

    def end(self, outcome: str, reason: str = "") -> None:
        if self.path is None:
            return
        try:
            try:
                hook_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
            except OSError:
                hook_sha = ""
            row = {
                **self._row("turn_end"),
                "observer": self.observer,
                "hook_sha": hook_sha,
                "arm": self.ranker.arm,
                "ranker": self.ranker.name,
                "block_format": 2 if BLOCK_TAGS else 1,
                "outcome": outcome,
                "reason": reason,
                "revocation": {"list": self.list_status, "dropped": self.dropped},
                "fallback": self.fallback,
                "epsilon": self.epsilon,
                "pool_size": len(self.pool),
                "candidates": self._candidates(),
            }
            if self.ranker.variant:
                row.update(variant=self.ranker.variant, arm_p=0.5)
                if self.ranker.prior_status:
                    row["prior"] = self.ranker.prior_status
        except Exception:
            return
        _append_log_row(self.path, row)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_rules_summary() -> str:
    rules_dir = Path(RULES_DIR)
    if not rules_dir.exists():
        return ""
    parts, total = [], 0
    for f in sorted(rules_dir.glob("*.md")):
        content = f.read_text(encoding="utf-8", errors="replace")
        headers = [ln.lstrip("# ").strip() for ln in content.splitlines()
                   if ln.startswith("## ")]
        if headers:
            entry = f"[rules/{f.name}]: {', '.join(headers)}"
            if total + len(entry) < RULES_MAX_CHARS:
                parts.append(entry)
                total += len(entry)
    return ("ACTIVE RULES FILES:\n" + "\n".join(parts)) if parts else ""


def _keyword_rerank(hits, query):
    query_tokens = set(re.sub(r"[^a-z0-9]", " ", query.lower()).split())
    if len(query_tokens) < 2: return hits
    for h in hits:
        content_lower = (h.get("content","") or "").lower()
        overlap = sum(1 for t in query_tokens if len(t) > 3 and t in content_lower)
        h["fused"] = h.get("fused", 0.0) + min(0.25, overlap * 0.05)
    return sorted(hits, key=lambda h: h["fused"], reverse=True)


_CONF_TRUST  = {"high": 1.0, "medium": 0.7, "low": 0.4}
_TYPE_WEIGHT = {"observed": 1.0, "inferred": 0.8, "assumed": 0.6, "gap": 0.4}
_LN2 = math.log(2)


def _multi_signal_score(hit: dict, now_ts: float, ranker: Optional[_Ranker] = None) -> float:
    """Score a hit on four axes plus stigmergic pheromone boost, under ``ranker``
    (default: the current one)."""
    ranker = ranker or _current_ranker()
    payload = hit.get("payload") or {}

    relevance = (hit["fused"] if "fused" in hit
                 else hit["score"] * hit.get("importance", 0.5))
    if ranker.priors is not None:
        relevance *= _prior_multiplier(_use_prior(ranker.priors, _finding_id(hit)))

    created = payload.get("created_at_ts") or payload.get("ts_epoch")
    if created:
        age_days = max(0.0, (now_ts - float(created)) / 86400.0)
        recency = math.exp(-_LN2 * age_days / RECENCY_HALFLIFE_DAYS)
    else:
        recency = 0.5  # unknown age → neutral

    conf  = str(payload.get("confidence", "") or "").lower()
    trust = _CONF_TRUST.get(conf, 0.6)

    rtype  = str(payload.get("record_type") or payload.get("type", "") or "").lower()
    type_w = _TYPE_WEIGHT.get(rtype, 0.7)

    base = (RANKER_W_RELEVANCE * relevance
            + RANKER_W_RECENCY * recency
            + RANKER_W_TRUST   * trust
            + RANKER_W_TYPE    * type_w)

    # Prior use is a mild advantage; evaporation keeps cold paths from permanent suppression.
    phero = _effective_pheromone(payload, now_ts)
    return base + ranker.beta * math.log1p(phero)


def _mmr_select(hits: list[dict], top_k: int) -> list[dict]:
    """Maximal Marginal Relevance selection with ε-exploration.

    Uses token-overlap as a cheap text-similarity proxy (no re-embedding).
    ε-exploration: with probability PHERO_EPSILON, the final slot is filled
    with a random non-selected hit rather than the MMR winner — prevents
    pheromone-reinforced recall from locking into the same top-K forever.
    """
    import random as _random

    if len(hits) <= top_k:
        return hits

    def _tok_sim(a: dict, b: dict) -> float:
        ta = set((a.get("content") or "").lower().split())
        tb = set((b.get("content") or "").lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(len(ta), len(tb))

    selected: list[dict] = []
    remaining = list(hits)
    while remaining and len(selected) < top_k:
        # ε-exploration on the last slot: occasionally surface a cold hit.
        if (len(selected) == top_k - 1
                and len(remaining) > 1
                and _random.random() < PHERO_EPSILON):
            best = _random.choice(remaining)
            best["_explored"] = True
        elif not selected:
            best = max(remaining, key=lambda h: h["_ms_score"])
        else:
            def _mmr(h):
                rel = h["_ms_score"]
                max_sim = max(_tok_sim(h, s) for s in selected)
                return MMR_LAMBDA * rel - (1.0 - MMR_LAMBDA) * max_sim
            best = max(remaining, key=_mmr)
        selected.append(best)
        remaining.remove(best)
    return selected


def _effective_pheromone(payload: dict, now_ts: float) -> float:
    """Pheromone after exponential evaporation since last reinforcement."""
    stored = float(payload.get("pheromone", 0.0) or 0.0)
    if stored <= 0.0:
        return 0.0
    reinforced = payload.get("pheromone_reinforced_ts")
    if not reinforced:
        return stored
    age_h = max(0.0, (now_ts - float(reinforced)) / 3600.0)
    return stored * math.exp(-_LN2 * age_h / PHERO_HALFLIFE_H)


def _pheromone_deposit(collection: str, point_id, current_phero: float, now_ts: float,
                       deposit: Optional[float] = None) -> None:
    """Bump pheromone on a retrieved point via Qdrant set_payload. Fire-and-forget."""
    deposit = PHERO_DEPOSIT if deposit is None else deposit
    if not point_id or deposit <= 0:
        return
    new_phero = current_phero + deposit
    url = f"{QDRANT_URL}/collections/{collection}/points/payload"
    body = json.dumps({
        "points": [point_id],
        "payload": {
            "pheromone": new_phero,
            "pheromone_reinforced_ts": now_ts,
        },
    }).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "api-key": QDRANT_KEY},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=0.5).close()
    except Exception:
        pass  # pheromone deposit is always best-effort


def _extract_intent(prompt: str) -> str:
    meta = re.compile(
        r"^(can you|please|help me|could you|I need you to|I want you to"
        r"|I'd like you to|would you)\s+",
        re.IGNORECASE,
    )
    return meta.sub("", prompt.strip())[:200].strip()


def _clean_content(content: str) -> str:
    stripped = content.strip()
    if not (stripped.startswith("[{") or stripped.startswith('["')):
        return stripped
    try:
        obj = json.loads(stripped)
        if isinstance(obj, list):
            if not any(isinstance(msg, dict) and "role" in msg for msg in obj):
                return stripped     # structured content, not a chat transcript
            parts = []
            for msg in obj:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role", "")
                c = msg.get("content") or ""
                if role == "user" and isinstance(c, str) and c.strip():
                    parts.append(f"user: {c.strip()[:150]}")
                elif role == "assistant" and isinstance(c, str) and c.strip():
                    parts.append(f"assistant: {c.strip()[:150]}")
            return " | ".join(parts[:2]) if parts else ""
    except (json.JSONDecodeError, TypeError):
        pass
    if '"role"' not in stripped:
        return stripped             # broken JSON that is not a transcript either
    m = re.search(r'"role"\s*:\s*"user"[^}]*"content"\s*:\s*"([^"]{10,})"', stripped)
    return f"user: {m.group(1)[:200]}" if m else ""


def _format_results(hits: list[dict], query: str, used_fallback: bool,
                    unreachable: int = 0, searched: int | None = None,
                    rendered: Optional[list] = None) -> str:
    """Render the recall block. ``unreachable`` is the number of collections whose
    search failed this turn; the header states real coverage, because the model is
    asked to trust it as "this is what memory holds". ``searched`` overrides
    len(COLLECTIONS) for a caller that queries a subset — the subagent path below
    searches loci_memory only, and claiming all of COLLECTIONS answered is the same
    kind of over-statement as hiding an outage. ``rendered``, when given, receives
    the hits that became lines."""
    lines = []
    seen = set()
    for h in hits:
        content = _clean_content(h["content"])
        if not content:
            continue
        key = content[:80]
        if key in seen:
            continue
        seen.add(key)
        if len(content) > MAX_CONTENT_CHARS:
            content = content[:MAX_CONTENT_CHARS].rstrip() + "..."
        col = h["collection"].replace("_", "-")
        score = h["score"]
        unknown = "|retraction status unknown" if h.get("retraction_unknown") else ""
        finding_id = _finding_id(h) if BLOCK_TAGS else ""
        tag = f"|f:{finding_id[:8]}" if finding_id else ""
        lines.append(f"[{col}|{score:.2f}{unknown}{tag}] {content}")
        if rendered is not None:
            rendered.append(h)
        if len(lines) >= RECALL_TOP_K:
            break

    if not lines:
        return GROUNDING_DIRECTIVE

    total = len(COLLECTIONS) if searched is None else searched
    if used_fallback:
        src = "BeamMemory fallback"
    elif unreachable:
        reached = max(total - unreachable, 0)
        src = (f"{reached} of {total} Qdrant collections "
               f"({unreachable} unreachable)")
    else:
        src = f"{total} Qdrant collection" + ("" if total == 1 else "s")
    header = f'MEMORY MATCH ({len(lines)} results from {src}) for "{query}":'
    body = "\n".join(lines)
    footer = (
        "Use mcp_mnemosyne_mnemosyne_recall for full content if relevant. "
        "Disclose recalled context to the user if it changes your answer."
    ) + (_TAG_FOOTER if BLOCK_TAGS else "")
    return f"{header}\n{body}\n{footer}"


# ── main ──────────────────────────────────────────────────────────────────────

# The host that called the hook decides the wire format. Claude Code reads only
# hookSpecificOutput.additionalContext for UserPromptSubmit and SubagentStart (a top-level "context"
# is ignored, and plain stdout does not inject for these events; max 10,000 chars per string).
# Hermes ("pre_llm_call") reads the legacy {"context": ...}.
_HOST_EVENT = ""
_CLAUDE_CONTEXT_EVENTS = ("UserPromptSubmit", "SubagentStart")
_CLAUDE_CONTEXT_MAX = 9500

# Envelopes the host or a peer session sends as a "prompt". They carry no question to ground.
_AUTOMATED_PREFIXES = ("<cross-session-message", "<agent-message", "<task-notification", "<system-reminder",
                       "[SYSTEM NOTIFICATION", "Another Claude session sent a message")
_AUTOMATED_RE = re.compile("^(?:" + "|".join(re.escape(p) for p in _AUTOMATED_PREFIXES) + ")")


def _emit_context(context: str) -> None:
    """Print the context block in the format of the host that invoked this hook."""
    if _HOST_EVENT in _CLAUDE_CONTEXT_EVENTS:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": _HOST_EVENT,
            "additionalContext": context[:_CLAUDE_CONTEXT_MAX],
        }}))
    else:
        print(json.dumps({"context": context}))


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw)
    except (json.JSONDecodeError, OSError):
        sys.exit(0)
    if not isinstance(payload, dict):
        sys.exit(0)

    event_name = payload.get("hook_event_name", "")
    # Copilot CLI's hook payload can be prompt-only. It still uses Claude-style
    # additionalContext output, unlike the legacy Hermes pre_llm_call shape.
    if not event_name and payload.get("prompt"):
        event_name = "UserPromptSubmit"

    if event_name not in (
        "pre_llm_call", "PreLlmCall",       # legacy Hermes names
        "UserPromptSubmit", "SubagentStart", # Claude Code native names
    ):
        sys.exit(0)
    global _HOST_EVENT
    _HOST_EVENT = event_name

    extra = payload.get("extra")
    if not isinstance(extra, dict):
        extra = {}

    # Lightweight path, NOT a skip: exiting here leaves every workflow subagent ungrounded.
    task_id = extra.get("task_id") or payload.get("session_id") or ""
    is_subagent = "subagent" in str(task_id).lower() or bool(os.environ.get("HERMES_SUBAGENT"))

    # Claude Code puts the text at the top level; Hermes nested it under extra.user_message.
    user_message = payload.get("prompt") or extra.get("user_message") or ""
    if not isinstance(user_message, str):
        user_message = ""
    msg_stripped = user_message.strip()

    log = _TurnLog(event_name, str(payload.get("session_id") or extra.get("task_id") or ""),
                   is_subagent)
    log.start()

    if not msg_stripped:
        log.end("skipped", "no_prompt")
        sys.exit(0)

    # Set HOOK_GROUND_AUTOMATED=1 to ground these too.
    if _AUTOMATED_RE.match(msg_stripped) and not os.environ.get("HOOK_GROUND_AUTOMATED"):
        log.end("skipped", "automated")
        sys.exit(0)

    if msg_stripped.startswith("/"):
        cmd = msg_stripped.split()[0].lower()
        if cmd in NAVIGATION_SLASH_COMMANDS:
            log.end("skipped", "navigation")
            sys.exit(0)

    # No length guard: "fix the bug" is 13 chars and still needs grounding.
    intent = _extract_intent(msg_stripped)

    if INJECT_MODE == "off":
        rules_summary = _load_rules_summary()
        _emit_context((GROUNDING_DIRECTIVE + "\n\n" + rules_summary)
                      if rules_summary else GROUNDING_DIRECTIVE)
        log.end("skipped", "inject_off")
        return

    # ── Lightweight subagent path ─────────────────────────────────────────────
    # loci_memory only: the collection most relevant to code generation mid-investigation.
    if is_subagent:
        sub_hits: list[dict] = []
        sub_used_fallback = False
        if QDRANT_URL:
            sub_vec = _embed(intent)
            if sub_vec is not None:
                try:
                    sub_hits = _search_collection(
                        "loci_memory", sub_vec, "text", "numeric_confidence", True,
                        top_k=min(RECALL_TOP_K, 2),
                    )
                except _SearchFailed:
                    sub_hits = _beam_fallback(intent)
                    sub_used_fallback = True
                sub_hits = [h for h in sub_hits if h["importance"] >= MIN_IMPORTANCE]
                sub_hits, log.list_status = drop_revoked(sub_hits, dropped=log.dropped)
                _sub_ts = time.time()
                for h in sub_hits:
                    h["_ms_score"] = _multi_signal_score(h, _sub_ts, log.ranker)
                log.pool = sorted(sub_hits, key=lambda h: h["_ms_score"], reverse=True)
                sub_hits = log.pool[:2]
            else:
                sub_hits, log.list_status = drop_revoked(_beam_fallback(intent),
                                                         dropped=log.dropped)
                log.pool = sub_hits
                sub_used_fallback = True

        if sub_hits:
            recall_block = _format_results(sub_hits, intent, sub_used_fallback,
                                           searched=1, rendered=log.rendered)
        elif QDRANT_URL and not sub_used_fallback:
            # The search answered and nothing matched: a genuine miss, not an outage.
            recall_block = GROUNDING_DIRECTIVE
        else:
            recall_block = (
                "[WARNING: memory grounding unavailable in subagent context — "
                "Qdrant unreachable. Verify cross-file references by reading "
                "the actual files before using any name, field, or import path.]\n\n"
                + GROUNDING_DIRECTIVE
            )
        rules_summary = _load_rules_summary()
        context = (recall_block + "\n\n" + rules_summary) if rules_summary else recall_block
        _emit_context(context)
        log.fallback = sub_used_fallback
        if log.rendered:
            log.end("injected")
        elif sub_hits or (QDRANT_URL and not sub_used_fallback):
            log.end("no_match")
        else:
            log.end("unavailable")
        return

    # ── v3: embed → parallel Qdrant fan-out (main session) ───────────────────
    vector = _embed(intent)
    used_fallback = False
    failed = 0

    if vector is None:
        hits, log.list_status = drop_revoked(_beam_fallback(intent), dropped=log.dropped)
        log.pool = hits
        used_fallback = True
        if not hits:
            # Memory is dark this turn: warn visibly rather than proceeding ungrounded.
            warning = (
                "[WARNING: memory grounding UNAVAILABLE this turn — Ollama unreachable "
                "and BeamMemory fallback also failed. Do NOT rely on parametric memory "
                "for cross-file references, API names, field names, or import paths. "
                "Read the relevant files before using any name.]\n\n"
                + GROUNDING_DIRECTIVE
            )
            rules_summary = _load_rules_summary()
            context = (warning + "\n\n" + rules_summary) if rules_summary else warning
            _emit_context(context)
            log.fallback = True
            log.end("unavailable")
            return
    else:
        all_hits, failed = search_filtered(vector)
        if COLLECTIONS and failed == len(COLLECTIONS):
            used_fallback = True
            all_hits = _beam_fallback(intent)

        hits = _keyword_rerank(all_hits, intent)
        hits = [h for h in hits if h["importance"] >= MIN_IMPORTANCE]
        _now_ts = time.time()
        for h in hits:
            h["_ms_score"] = _multi_signal_score(h, _now_ts, log.ranker)
        hits = sorted(hits, key=lambda h: h["_ms_score"], reverse=True)

        # ── Optional spreading activation enrichment ──────────────────────
        # SA discovers associatively-linked memories that vector search missed.
        # Its hits join the candidate pool BEFORE the top-K selection below;
        # appended after it, _format_results cut them off whenever the vector
        # search had already filled RECALL_TOP_K slots.
        if SA_ENABLED and _SA_MODULE is not None:
            try:
                import time as _time
                _sa_t0 = _time.monotonic()
                _sa_seeds = {}
                for _h in hits:
                    _mid = (_h.get("payload") or {}).get("mnemosyne_id")
                    if _mid and _h["collection"] == "mnemosyne":
                        _sa_seeds[str(_mid)] = _h["score"]
                if _sa_seeds:
                    _db = os.environ.get("MNEMOSYNE_DB",
                                         os.path.expanduser("~/.hermes/mnemosyne/data/mnemosyne.db"))
                    _sa_results = _SA_MODULE.run_spreading_activation(
                        db_path=_db,
                        seed_ids=list(_sa_seeds.keys()),
                        seed_scores=_sa_seeds,
                        max_results=2,
                    )
                    _sa_ms = (_time.monotonic() - _sa_t0) * 1000
                    if _sa_ms <= SA_TIMEOUT_MS:
                        _sa_hits = []
                        for _r in _sa_results:
                            if _r.get("content"):
                                _sa_hit = {
                                    "collection": "mnemosyne_sa",
                                    "score": _r["activation"],
                                    "importance": _r.get("importance", 0.5),
                                    "fused": _r["activation"] * _r.get("importance", 0.5),
                                    "content": _r["content"],
                                    "payload": {},
                                }
                                _sa_hit["_ms_score"] = _multi_signal_score(_sa_hit, _now_ts,
                                                                            log.ranker)
                                _sa_hits.append(_sa_hit)
                        if _sa_hits:
                            hits = sorted(hits + _sa_hits,
                                          key=lambda h: h["_ms_score"], reverse=True)
            except Exception:
                pass

        # Before selection, so a revoked hit does not take a slot.
        hits, log.list_status = drop_revoked(hits, dropped=log.dropped)
        log.pool, log.epsilon = hits, PHERO_EPSILON
        hits = _mmr_select(hits, RECALL_TOP_K)
        hits = _drop_recent(hits, str(payload.get("session_id") or extra.get("task_id") or ""))

        # Only loci_memory points have mutable payloads we own; fire-and-forget.
        # An experiment turn deposits its arm's amount, any other the configured one.
        _amount = (log.ranker.deposit,) if log.ranker.variant else ()
        for _h in hits:
            if _h.get("collection") in ("loci_memory",) and _h.get("point_id"):
                _phero_now = _now_ts
                _current   = _effective_pheromone(_h.get("payload") or {}, _phero_now)
                _pheromone_deposit(_h["collection"], _h["point_id"], _current, _phero_now,
                                   *_amount)

    outcome = "no_match"
    if hits:
        recall_block = _format_results(hits, intent, used_fallback, failed,
                                       rendered=log.rendered)
    elif failed:
        outcome = "incomplete"
        # Nothing came back AND part of memory was dark: an empty result is what a
        # genuine miss looks like too, so say which one this was.
        recall_block = (
            f"[WARNING: memory grounding INCOMPLETE this turn — {failed} of "
            f"{len(COLLECTIONS)} Qdrant collections were unreachable and no result "
            "came back. Treat this as 'memory was not searched', not as 'memory "
            "holds nothing'. Read the relevant files before using any name.]\n\n"
            + GROUNDING_DIRECTIVE
        )
    else:
        recall_block = GROUNDING_DIRECTIVE

    rules_summary = _load_rules_summary()
    context = (recall_block + "\n\n" + rules_summary) if rules_summary else recall_block

    _emit_context(context)
    log.fallback = used_fallback
    log.end("injected" if log.rendered else outcome)


if __name__ == "__main__":
    main()
    if _fallback_abandoned:
        # The abandoned worker may still be importing; do not let shutdown wait on it.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
