#!/usr/bin/env python3
"""
on_session_end hook — live-sync the current session into Qdrant loci_sessions.

Fires at the end of every turn. Reads session_id and transcript_path from stdin
JSON, takes the session's messages from state.db or, for a Claude Code session
id that never resolves there, from the transcript, embeds via Ollama
(nomic-embed-text 768d), and upserts a single point into loci_sessions.

Fast path: if the session has no new messages since the last upsert (checked
via a lightweight mtime file), exit 0 immediately.

Target latency budget: <500ms (Ollama ~70ms warm + Qdrant ~15ms + overhead).
"""
import json, sys, os, math, re, sqlite3, hashlib, datetime, time
import urllib.request, urllib.error

# Accept the legacy HERMES_* spelling. Deployed copies sit in ~/.claude/hooks
# next to legacy_env.py; the repo copy finds it as a sibling too.
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from legacy_env import apply as _apply_legacy_env
    _apply_legacy_env()
except Exception:
    pass
try:
    from legacy_env import memory_dir as _legacy_memory_dir
except Exception:
    _legacy_memory_dir = None


_SURROGATE = re.compile("[\ud800-\udfff]")
_ESCAPED_SURROGATE = re.compile(r"\\u[dD][89a-fA-F]")
# Every integer of up to 308 digits is below DBL_MAX (~1.8e308).
_SAFE_INT_DIGITS = 308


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
        # orjson reads an integer past 64 bits as a double; past DBL_MAX it is inf.
        try:
            float(value)
        except OverflowError:
            raise ValueError(f"non-finite number {text[:20]}...") from None
    return value


def _may_hold_surrogate(text) -> bool:
    """Cheap pre-screen for the tree walk: only text with an escaped surrogate,
    or a raw one (never from findings.jsonl, which is decoded with
    errors="replace"), can parse to a lone surrogate."""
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


# One decoder, built once: json.loads(text, parse_...=) builds a new one per call.
_STRICT_DECODER = json.JSONDecoder(parse_constant=_reject_constant, parse_float=_finite_float,
                                   parse_int=_finite_int)


def _strict_json_loads(text):
    """json.loads that rejects what orjson rejects and stdlib accepts: NaN,
    Infinity, -Infinity, floats or integer literals that overflow a double, and
    lone surrogates (a valid escaped pair decodes to one character and is kept).
    The surrogate walk runs only on a line whose text could hold one."""
    obj = _STRICT_DECODER.decode(text)
    if _may_hold_surrogate(text) and _has_lone_surrogate(obj):
        raise ValueError("lone surrogate in string")
    return obj


# The server parses findings.jsonl with orjson (mcp/inv_store.py); use it here
# too when importable, else the strict stdlib parser, so a row counts on both
# sides or on neither.
try:
    import orjson as _orjson
    _findings_loads = _orjson.loads
except ImportError:
    _findings_loads = _strict_json_loads

# ── Config ─────────────────────────────────────────────────────────────────
STATE_DB    = os.path.expanduser(os.environ.get("LOCI_STATE_DB", "~/.hermes/state.db"))
QDRANT      = os.environ.get("QDRANT_URL")
QDRANT_KEY  = os.environ.get("QDRANT_API_KEY", "")
def _embeddings_url() -> "str | None":
    """OLLAMA_BASE_URL is a bare host; MNEMOSYNE_EMBEDDING_API_URL (what the
    Hermes profile sets) is already a full /v1 endpoint and wins when both are
    set, as in pre_llm_grounding._embed_base_url, which searches these vectors."""
    api = os.environ.get("MNEMOSYNE_EMBEDDING_API_URL")
    if api:
        return f"{api.rstrip('/')}/embeddings"
    base = os.environ.get("OLLAMA_BASE_URL")
    return f"{base.rstrip('/')}/v1/embeddings" if base else None


OLLAMA      = _embeddings_url()
EMBED_MODEL           = os.environ.get("MNEMOSYNE_EMBEDDING_MODEL", "nomic-embed-text")
_EMBED_API_KEY        = os.environ.get("EMBED_API_KEY", "")
_EMBED_API_KEY_HEADER = os.environ.get("EMBED_API_KEY_HEADER", "Authorization")
COLLECTION  = "loci_sessions"
EMBED_DIM   = int(os.environ.get("MNEMOSYNE_EMBEDDING_DIM", "768"))
MAX_CHARS   = 4000   # chars of session content to embed
CACHE_DIR   = os.path.expanduser(os.environ.get("LOCI_SYNC_CACHE", "~/.hermes/.session_sync_cache"))
AGENT_ID    = os.environ.get("HERMES_AGENT_ID", "")
PROFILE     = os.environ.get("HERMES_PROFILE", "")
ACTIVE_INV  = os.environ.get("LOCI_ACTIVE_INVESTIGATION", "").strip()
# ───────────────────────────────────────────────────────────────────────────

def ensure_collection():
    """Create loci_sessions with quantization + HNSW if it doesn't exist.

    Uses the raw REST API (no qdrant-client dep) so the hook stays zero-dep.
    Non-fatal: any error here is logged but does not abort the sync.
    """
    if not QDRANT:
        return
    url = f"{QDRANT}/collections/{COLLECTION}"
    headers = {"Content-Type": "application/json", "api-key": QDRANT_KEY}

    exists = False
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=5):
            exists = True
    except urllib.error.HTTPError as e:
        exists = e.code != 404
    except Exception:
        return  # Qdrant unreachable — let upsert fail with its own error

    _hnsw = {"m": 32, "ef_construct": 200, "on_disk": False}
    _quant = {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}}

    if not exists:
        body = json.dumps({
            "vectors": {"dense": {"size": EMBED_DIM, "distance": "Cosine"}},
            "hnsw_config": _hnsw,
            "quantization_config": _quant,
        }).encode()
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="PUT")
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception as e:
            print(f"[session_end_sync] create collection failed: {e}", file=sys.stderr)
    else:
        # Idempotent: Qdrant applies these on the next optimizer pass, without pausing writes.
        body = json.dumps({
            "hnsw_config": {"m": 32, "ef_construct": 200},
            "quantization_config": _quant,
        }).encode()
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="PATCH")
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception:
            pass  # Non-fatal — older Qdrant may not support all PATCH fields


def stable_id(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)

def read_stdin_payload() -> dict:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def read_stdin_session_id() -> str:
    # session_id is top-level in both the Hermes and Claude Code payloads.
    sid = read_stdin_payload().get("session_id")
    return sid if isinstance(sid, str) else ""

def get_session_content(session_id: str):
    """Return (title, started_at, source, model, content_text, msg_count)."""
    if not os.path.exists(STATE_DB):
        return None
    try:
        conn = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True,
                               timeout=3.0)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT title, started_at, source, model FROM sessions WHERE id=?",
            (session_id,)
        ).fetchone()
        if not row:
            conn.close()
            return None
        msgs = conn.execute(
            """SELECT role, content FROM messages
               WHERE session_id=? AND role IN ('user','assistant')
                 AND content IS NOT NULL AND length(content) > 20
               ORDER BY timestamp ASC""",
            (session_id,)
        ).fetchall()
        msg_count = len(msgs)
        conn.close()
        if not msgs:
            return None

        # Taken from the end so recent context drives the embedding.
        lines = [f"{m['role'].upper()}: {(m['content'] or '').strip()}" for m in msgs]
        sep = "\n\n"
        buf = []
        total = 0
        for line in reversed(lines):
            joiner = len(sep) if buf else 0     # the separators count against the budget too
            if total + joiner + len(line) > MAX_CHARS:
                room = MAX_CHARS - total - joiner
                if room > 0:                    # never join in an empty line
                    buf.append(line[:room])
                break
            buf.append(line)
            total += joiner + len(line)
        content = sep.join(reversed(buf))

        try:
            dt = datetime.datetime.fromtimestamp(float(row["started_at"]), tz=datetime.timezone.utc).isoformat()
        except Exception:
            dt = str(row["started_at"])

        return {
            "title":      row["title"] or "",
            "started_at": dt,
            "source":     row["source"] or "cli",
            "model":      row["model"] or "",
            "content":    content,
            "msg_count":  msg_count,
        }
    except Exception:
        return None


def _transcript_text(message) -> str:
    """A user message carries a plain string; an assistant message carries a
    list of content blocks. Only the text blocks are of interest."""
    content = (message or {}).get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content
                 if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(x for x in parts if x).strip()
    return ""


def transcript_session_content(transcript_path: str, session_id: str):
    """Same shape as get_session_content, built from a Claude Code transcript.

    STATE_DB is Hermes' session store and holds Hermes-format ids only, so a
    Claude Code session id never resolves there and the sync did nothing at all.
    The Stop payload carries transcript_path, which is the record that exists.

    Streams the file: transcripts reach tens of megabytes and only the last
    MAX_CHARS of text is ever embedded.
    """
    if not transcript_path or not os.path.exists(transcript_path):
        return None
    title = model = ""
    started_at = ""
    msg_count = 0
    tail: list[str] = []
    tail_chars = 0
    try:
        with open(transcript_path, "r", errors="replace") as fh:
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
                kind = rec.get("type")
                if kind == "ai-title" and not title:
                    title = str(rec.get("aiTitle") or "")
                    continue
                if kind not in ("user", "assistant"):
                    continue
                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue
                if kind == "assistant" and not model:
                    model = str(msg.get("model") or "")
                if not started_at and rec.get("timestamp"):
                    started_at = str(rec["timestamp"])
                text = _transcript_text(msg)
                if len(text) <= 20:
                    continue
                msg_count += 1
                entry = f"{kind.upper()}: {text}"
                tail.append(entry)
                tail_chars += len(entry)
                # Keep a bounded tail so recent context drives the embedding.
                while tail_chars > MAX_CHARS * 2 and len(tail) > 1:
                    tail_chars -= len(tail.pop(0))
    except OSError:
        return None

    if not msg_count:
        return None

    buf: list[str] = []
    total = 0
    for entry in reversed(tail):
        if total + len(entry) > MAX_CHARS:
            buf.append(entry[:MAX_CHARS - total])
            break
        buf.append(entry)
        total += len(entry)

    return {
        "title":      title,
        "started_at": started_at,
        "source":     "claude-code",
        "model":      model,
        "content":    "\n\n".join(reversed(buf)),
        "msg_count":  msg_count,
    }

# One file per session id: without a TTL the directory grows with every session ever run.
CACHE_TTL_DAYS = int(os.environ.get("LOCI_SYNC_CACHE_TTL_DAYS", "7"))


def prune_cache(now: float | None = None) -> int:
    """Delete cache entries older than CACHE_TTL_DAYS. Returns how many went.

    Fail-open per file: an unreadable or already-deleted entry is skipped rather
    than aborting a hook that runs at the end of every session.
    """
    if CACHE_TTL_DAYS <= 0:
        return 0
    cutoff = (now if now is not None else time.time()) - CACHE_TTL_DAYS * 86400
    removed = 0
    try:
        entries = os.listdir(CACHE_DIR)
    except OSError:
        return 0
    for name in entries:
        fp = os.path.join(CACHE_DIR, name)
        try:
            if os.path.isfile(fp) and os.path.getmtime(fp) < cutoff:
                os.unlink(fp)
                removed += 1
        except OSError:
            continue
    return removed


def cache_path(session_id: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, hashlib.md5(session_id.encode()).hexdigest()[:12])

def cached_msg_count(session_id: str) -> int:
    try:
        # inside the try: an unusable cache dir only costs the fast path
        p = cache_path(session_id)
        with open(p) as f:
            return int(f.read().strip())
    except Exception:
        return -1

def write_cache(session_id: str, count: int):
    try:
        with open(cache_path(session_id), "w") as f:
            f.write(str(count))
    except Exception:
        pass

def _embed_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if _EMBED_API_KEY:
        if _EMBED_API_KEY_HEADER.lower() == "authorization":
            h["Authorization"] = f"Bearer {_EMBED_API_KEY}"
        else:
            h[_EMBED_API_KEY_HEADER] = _EMBED_API_KEY
    return h


def embed(text: str) -> list:
    if not OLLAMA:
        raise RuntimeError("no embeddings endpoint configured "
                           "(set OLLAMA_BASE_URL or MNEMOSYNE_EMBEDDING_API_URL)")
    body = json.dumps({"model": EMBED_MODEL, "input": text}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers=_embed_headers(), method="POST")
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read())
    return data["data"][0]["embedding"]

def qdrant_upsert(point_id: int, vector: list, payload: dict):
    body = json.dumps({
        "points": [{
            "id": point_id,
            "vector": {"dense": vector},
            "payload": payload,
        }]
    }).encode()
    req = urllib.request.Request(
        f"{QDRANT}/collections/{COLLECTION}/points",
        data=body,
        headers={
            "Content-Type": "application/json",
            "api-key": QDRANT_KEY,
        },
        method="PUT"
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        result = json.loads(resp.read())
    return result.get("status") == "ok"

_INVALID_ID_SENTINELS = frozenset({"undefined", "null", "none"})


def _valid_investigation_id(investigation_id) -> "str | None":
    """The stripped id, or None if inv_store._validated_investigation_id would reject it."""
    import re

    if not isinstance(investigation_id, str):
        return None
    trimmed = investigation_id.strip()
    if (not trimmed or trimmed.lower() in _INVALID_ID_SENTINELS
            or not re.match(r"^[A-Za-z0-9_\-]+$", trimmed)
            or len(os.fsencode(trimmed)) > 255):
        return None
    return trimmed


def _investigations_dir() -> str:
    """Where the Loci server keeps investigations, resolved per call.

    The server stores them under its MEMORY_DIR: legacy_env.memory_dir(), i.e.
    LOCI_MEMORY_DIR (or HERMES_MEMORY_DIR), else ~/.loci/memory-sessions if it
    exists, else an existing ~/.hermes/memory-sessions, else the new path. No
    hook-only variable: one would let the hook and the server read different
    dirs. The server also loads the repo .env and mcp/.env (override) before
    resolving; the deployed hook does not see those files, so a LOCI_MEMORY_DIR
    set only there must also be in the hook's environment (run_hook.py).
    On Windows, run_hook.py also remaps USERPROFILE to the WSL home, so "~"
    here is not the server's home: there run_hook.py must set LOCI_MEMORY_DIR
    to the Windows memory-sessions dir, or the hook reads the WSL one.
    """
    if _legacy_memory_dir is not None:
        return str(_legacy_memory_dir())
    explicit = os.environ.get("LOCI_MEMORY_DIR") or os.environ.get("HERMES_MEMORY_DIR")
    if explicit:
        return os.path.expanduser(explicit)
    new = os.path.expanduser(os.path.join("~", ".loci", "memory-sessions"))
    legacy = os.path.expanduser(os.path.join("~", ".hermes", "memory-sessions"))
    if os.path.isdir(new) or not os.path.isdir(legacy):
        return new
    return legacy


def _check_wiring_obligations(investigation_id: str, payload: dict) -> "str | None":
    """Query Loci for unresolved wiring obligations and append to upsert payload.

    Uses the MCP HTTP API if QDRANT-side Loci is available; otherwise reads
    the investigation findings.jsonl directly for the wiring_obligation tag.
    Non-fatal. Returns "" when the check ran and found nothing outstanding
    (including a started investigation with no findings yet), and None when the
    check could not run (invalid id, no such investigation) — a
    health report whose failure mode is a clean line is worse than no report.
    """
    inv = _valid_investigation_id(investigation_id)
    if inv is None:
        print(f"[session_end_sync] wiring-obligation check: invalid investigation id "
              f"{investigation_id!r}", file=sys.stderr)
        return None
    inv_dir = os.path.join(_investigations_dir(), inv)
    findings_file = os.path.join(inv_dir, "findings.jsonl")
    if not os.path.exists(findings_file):
        # investigation_start writes only manifest.json: started, nothing stored yet.
        if os.path.isfile(os.path.join(inv_dir, "manifest.json")):
            return ""
        print(f"[session_end_sync] wiring-obligation check: no findings file at {findings_file}",
              file=sys.stderr)
        return None

    unresolved = []
    seen_ids: set = set()
    try:
        # Read exactly as the server's inv_store._read_jsonl does: bytes decoded
        # as UTF-8 with replacement (never the locale code page), str.splitlines.
        with open(findings_file, "rb") as f:
            text = f.read().decode("utf-8", errors="replace")
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                rec = _findings_loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            # A legacy access row reuses the finding's id; it must not shadow it.
            if (rec.get("record_type") or rec.get("type") or "") == "access":
                continue
            fid = rec.get("id", "")
            # Only a real id can be deduplicated; id-less records are distinct.
            if fid:
                if fid in seen_ids:
                    continue
                seen_ids.add(fid)
            # Same reading as the wiring_obligation_list tool (pinned by
            # mcp/tests/test_wiring_obligation_parity.py): access rows and
            # non-dict rows skipped, id-less records each counted, comma-string
            # tags split into whole tags, record_type falling back to type.
            tags = rec.get("tags") or []
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]
            kind = rec.get("record_type", rec.get("type", ""))
            if "wiring_obligation" in tags and kind == "gap":
                unresolved.append(str(rec.get("text") or fid)[:120])
    except Exception as e:
        print(f"[session_end_sync] wiring-obligation check failed: {e}", file=sys.stderr)
        return None

    count = len(unresolved)
    if count == 0:
        return ""

    payload["unresolved_wiring_obligations"] = count
    payload["unresolved_wiring_obligation_samples"] = unresolved[:3]
    return f" | ⚠ UNRESOLVED WIRING OBLIGATIONS: {count}"


def main():
    t0 = time.monotonic()
    payload = read_stdin_payload()
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        sys.exit(0)

    # This hook is the only writer of the cache, so it is the only place that can retire it.
    try:
        gone = prune_cache()
        if gone:
            print(f"[session_end_sync] pruned {gone} cache entr"
                  f"{'y' if gone == 1 else 'ies'} older than {CACHE_TTL_DAYS}d",
                  file=sys.stderr)
    except Exception as e:
        print(f"[session_end_sync] cache prune skipped: {e}", file=sys.stderr)

    sess = get_session_content(session_id) or transcript_session_content(
        payload.get("transcript_path") or "", session_id)
    if not sess:
        sys.exit(0)

    prev_count = cached_msg_count(session_id)
    if sess["msg_count"] == prev_count:
        sys.exit(0)     # the fast path: nothing changed, so no Qdrant round-trip at all

    ensure_collection()

    try:
        vector = embed(sess["content"])
    except Exception as e:
        print(f"[session_end_sync] embed error: {e}", file=sys.stderr)
        sys.exit(0)   # non-fatal — cron catches it later

    if len(vector) != EMBED_DIM:
        print(f"[session_end_sync] unexpected vector dim {len(vector)}, expected {EMBED_DIM}", file=sys.stderr)
        sys.exit(0)

    point_id = stable_id(session_id)
    payload = {
        "session_id":      session_id,
        "title":           sess["title"],
        "started_at":      sess["started_at"],
        "source":          sess["source"],
        "model":           sess["model"],
        "msg_count":       sess["msg_count"],
        "content_preview": sess["content"][:500],
        "last_synced":     datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "agent_id":        AGENT_ID,
        "profile":         PROFILE,
    }

    # Before the upsert: the check adds its fields to `payload`, and they only
    # persist if they are there when the point is serialised.
    unresolved_note = ""
    if ACTIVE_INV:
        try:
            unresolved_note = _check_wiring_obligations(ACTIVE_INV, payload)
        except Exception as e:
            print(f"[session_end_sync] wiring-obligation check failed: {e}", file=sys.stderr)
            unresolved_note = None
        if unresolved_note is None:
            unresolved_note = " | wiring-obligation check FAILED"

    try:
        ok = qdrant_upsert(point_id, vector, payload)
    except Exception as e:
        print(f"[session_end_sync] upsert error: {e}", file=sys.stderr)
        sys.exit(0)

    if ok:
        write_cache(session_id, sess["msg_count"])
        elapsed = time.monotonic() - t0

        # Windows gives a piped stdout the locale code page (cp1252), which cannot
        # encode the warning sign in the note; write UTF-8 rather than die here.
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):
            pass
        print(f"[session_end_sync] synced {session_id[:20]} ({sess['msg_count']} msgs) in {elapsed:.2f}s{unresolved_note}")

if __name__ == "__main__":
    main()
