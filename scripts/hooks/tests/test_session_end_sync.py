"""Characterization tests for scripts/hooks/session_end_sync.py.

This hook fires at the end of every turn and pushes a single Qdrant point
describing the current session.  Its whole design is "fail open": every
outbound dependency (sqlite state.db, Ollama, Qdrant, the Loci findings
file) is allowed to be missing or broken, and the hook must still exit 0
without a traceback.

These tests pin the hook's behaviour. They once also pinned several bugs
as-is (`BUG:` comments); those tests now assert the correct behaviour and the
bugs are fixed. Do not pin a known bug here again: see AGENTS.md rule 8.

Nothing here touches the network.  urllib.request.urlopen is patched, or
the module-level helper that calls it is patched.  The module reads ~10
constants from the environment at *import* time, so every test loads a
fresh copy of the module through `load_hook()` under a controlled
environment.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import pathlib
import sqlite3
import sys
import threading
import types
import time
import urllib.error
from unittest import mock

import pytest

HOOK_PATH = pathlib.Path(__file__).resolve().parent.parent / "session_end_sync.py"

# HOME points somewhere nonexistent so ~ defaults never touch the real dotfiles.
BASE_ENV = {
    "HOME": "/nonexistent-home-for-session-end-sync-tests",
    "QDRANT_URL": "http://qdrant.invalid:6333",
    "QDRANT_API_KEY": "test-key",
    "OLLAMA_BASE_URL": "http://ollama.invalid:11434",
    "MNEMOSYNE_EMBEDDING_DIM": "4",
    "HERMES_AGENT_ID": "agent-7",
    "HERMES_PROFILE": "prof-x",
}


def load_hook(env: dict | None = None):
    """Exec a fresh copy of the hook under a fully controlled environment."""
    e = {k: v for k, v in {**BASE_ENV, **(env or {})}.items() if v is not None}
    with mock.patch.dict(os.environ, e, clear=True):
        spec = importlib.util.spec_from_file_location("_session_end_sync_uut", HOOK_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def paths(tmp_path):
    return {
        "db": str(tmp_path / "state.db"),
        "cache": str(tmp_path / "synccache"),
        "loci": str(tmp_path / "investigations"),
    }


@pytest.fixture
def hook(paths):
    """Fresh module wired to tmp paths; tests mutate its globals freely."""
    return load_hook({
        "LOCI_STATE_DB": paths["db"],
        "LOCI_SYNC_CACHE": paths["cache"],
        "LOCI_MEMORY_DIR": paths["loci"],
    })


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_db(path, session=None, messages=()):
    """Build a state.db with just the columns the hook's SQL selects."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, "
        "started_at, source TEXT, model TEXT)"
    )
    conn.execute(
        "CREATE TABLE messages (session_id TEXT, role TEXT, content TEXT, timestamp)"
    )
    if session is not None:
        conn.execute(
            "INSERT INTO sessions (id, title, started_at, source, model) "
            "VALUES (?,?,?,?,?)",
            (session.get("id", "s1"), session.get("title"),
             session.get("started_at", 1700000000.0),
             session.get("source"), session.get("model")),
        )
    for m in messages:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
            (m.get("session_id", "s1"), m["role"], m["content"], m.get("ts", 0)),
        )
    conn.commit()
    conn.close()
    return path


class Resp:
    """Minimal stand-in for what urlopen returns (used as a context manager)."""

    def __init__(self, obj=None, raw=None):
        self._raw = raw if raw is not None else json.dumps(obj).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def patch_urlopen(hook, responder):
    """Record every urlopen call; `responder` may return a Resp or an Exception."""
    calls = []

    def _open(req, timeout=None):
        calls.append({
            "url": req.full_url,
            "method": req.get_method(),
            "timeout": timeout,
            "body": json.loads(req.data.decode()) if req.data else None,
            "headers": dict(req.header_items()),
        })
        out = responder(req) if callable(responder) else responder
        if isinstance(out, Exception):
            raise out
        return out

    p = mock.patch.object(hook.urllib.request, "urlopen", _open)
    p.start()
    return calls, p


def run_main(hook, payload):
    """Drive main() with `payload` on stdin. Returns the SystemExit code or None."""
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    with mock.patch.object(hook.sys, "stdin", io.StringIO(raw)):
        try:
            hook.main()
        except SystemExit as e:
            return e.code
    return None


# ---------------------------------------------------------------------------
# import-time configuration
# ---------------------------------------------------------------------------

def test_ollama_url_is_none_when_base_unset():
    """OLLAMA is None -- not "" -- when OLLAMA_BASE_URL is absent or empty."""
    h = load_hook({"OLLAMA_BASE_URL": None})
    assert h.OLLAMA is None
    h2 = load_hook({"OLLAMA_BASE_URL": ""})
    assert h2.OLLAMA is None


def test_ollama_url_appends_openai_style_path():
    h = load_hook({"OLLAMA_BASE_URL": "http://x:11434"})
    assert h.OLLAMA == "http://x:11434/v1/embeddings"


def test_qdrant_is_none_when_unset_but_key_defaults_to_empty_string():
    h = load_hook({"QDRANT_URL": None, "QDRANT_API_KEY": None})
    assert h.QDRANT is None
    assert h.QDRANT_KEY == ""


def test_fixed_constants():
    h = load_hook()
    assert h.COLLECTION == "loci_sessions"
    assert h.MAX_CHARS == 4000
    assert h.EMBED_DIM == 4          # from MNEMOSYNE_EMBEDDING_DIM in BASE_ENV
    assert load_hook({"MNEMOSYNE_EMBEDDING_DIM": None}).EMBED_DIM == 768
    assert load_hook({"MNEMOSYNE_EMBEDDING_MODEL": None}).EMBED_MODEL == "nomic-embed-text"


def test_state_db_and_cache_are_user_expanded():
    h = load_hook({"LOCI_STATE_DB": None, "LOCI_SYNC_CACHE": None})
    assert h.STATE_DB == "/nonexistent-home-for-session-end-sync-tests/.hermes/state.db"
    assert h.CACHE_DIR == (
        "/nonexistent-home-for-session-end-sync-tests/.hermes/.session_sync_cache"
    )


def test_agent_identity_constants_default_to_empty():
    h = load_hook({"HERMES_AGENT_ID": None, "HERMES_PROFILE": None,
                   "LOCI_ACTIVE_INVESTIGATION": None})
    assert (h.AGENT_ID, h.PROFILE, h.ACTIVE_INV) == ("", "", "")


# ---------------------------------------------------------------------------
# stable_id
# ---------------------------------------------------------------------------

def test_stable_id_is_first_15_hex_of_sha256(hook):
    s = "session-abc"
    expected = int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)
    assert hook.stable_id(s) == expected
    # 15 hex nibbles == 60 bits, so it always fits in Qdrant's u64 id space.
    assert 0 <= hook.stable_id(s) < 2 ** 60


def test_stable_id_is_deterministic_and_input_sensitive(hook):
    assert hook.stable_id("a") == hook.stable_id("a")
    assert hook.stable_id("a") != hook.stable_id("b")
    assert hook.stable_id("") == int(
        hashlib.sha256(b"").hexdigest()[:15], 16)


# ---------------------------------------------------------------------------
# read_stdin_session_id
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ('{"session_id": "abc"}', "abc"),
    ('{"session_id": "abc", "other": 1}', "abc"),
    ("", ""),                       # empty stdin
    ("   \n\t ", ""),               # whitespace only
    ("not json", ""),               # unparseable
    ('{"session_id": null}', ""),   # explicit null
    ('{"session_id": ""}', ""),     # empty string is falsy -> ""
    ("{}", ""),                     # key missing
    ('["session_id"]', ""),         # list has no .get -> swallowed
    ('"session_id"', ""),           # bare string has no .get -> swallowed
    ("null", ""),                   # None has no .get -> swallowed
])
def test_read_stdin_session_id(hook, raw, expected):
    with mock.patch.object(hook.sys, "stdin", io.StringIO(raw)):
        assert hook.read_stdin_session_id() == expected


def test_read_stdin_session_id_rejects_non_strings(hook):
    """A numeric session_id used to be passed through as an int and then used in
    a SQL lookup and a path join."""
    with mock.patch.object(hook.sys, "stdin", io.StringIO('{"session_id": 123}')):
        assert hook.read_stdin_session_id() == ""


def test_read_stdin_payload_returns_whole_object(hook):
    raw = '{"session_id": "s1", "transcript_path": "/tmp/t.jsonl"}'
    with mock.patch.object(hook.sys, "stdin", io.StringIO(raw)):
        got = hook.read_stdin_payload()
    assert got == {"session_id": "s1", "transcript_path": "/tmp/t.jsonl"}


@pytest.mark.parametrize("raw", ["", "   ", "not json", "[1,2]", '"a string"'])
def test_read_stdin_payload_returns_empty_dict_on_junk(hook, raw):
    with mock.patch.object(hook.sys, "stdin", io.StringIO(raw)):
        assert hook.read_stdin_payload() == {}


# ---------------------------------------------------------------------------
# get_session_content
# ---------------------------------------------------------------------------

LONG = "x" * 40  # comfortably over the length(content) > 20 filter


def test_get_session_content_missing_db_returns_none(hook):
    assert not os.path.exists(hook.STATE_DB)
    assert hook.get_session_content("s1") is None


def test_get_session_content_unknown_session_returns_none(hook):
    make_db(hook.STATE_DB, session={"id": "other"}, messages=[])
    assert hook.get_session_content("s1") is None


def test_get_session_content_session_without_messages_returns_none(hook):
    """A real session row with zero qualifying messages is indistinguishable
    from a missing session: both are None."""
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[])
    assert hook.get_session_content("s1") is None


def test_get_session_content_happy_path_shape(hook):
    make_db(hook.STATE_DB,
            session={"id": "s1", "title": "T", "started_at": 1700000000.0,
                     "source": "web", "model": "opus"},
            messages=[{"role": "user", "content": LONG, "ts": 1},
                      {"role": "assistant", "content": LONG, "ts": 2}])
    got = hook.get_session_content("s1")
    assert set(got) == {"title", "started_at", "source", "model",
                        "content", "msg_count"}
    assert got["title"] == "T"
    assert got["source"] == "web"
    assert got["model"] == "opus"
    assert got["msg_count"] == 2
    assert got["started_at"] == "2023-11-14T22:13:20+00:00"
    assert got["content"] == f"USER: {LONG}\n\nASSISTANT: {LONG}"


def test_get_session_content_orders_by_timestamp_not_insertion(hook):
    make_db(hook.STATE_DB, session={"id": "s1"},
            messages=[{"role": "user", "content": "B" * 40, "ts": 9},
                      {"role": "assistant", "content": "A" * 40, "ts": 1}])
    content = hook.get_session_content("s1")["content"]
    assert content.startswith("ASSISTANT: AAA")
    assert content.endswith("B" * 40)


@pytest.mark.parametrize("content,kept", [
    ("y" * 20, False),   # length 20 is NOT > 20 -> dropped
    ("y" * 21, True),    # 21 is the first kept length
])
def test_get_session_content_length_filter_boundary(hook, content, kept):
    make_db(hook.STATE_DB, session={"id": "s1"},
            messages=[{"role": "user", "content": content, "ts": 1}])
    got = hook.get_session_content("s1")
    if kept:
        assert got["msg_count"] == 1
    else:
        assert got is None


def test_get_session_content_filters_roles_and_nulls(hook):
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[
        {"role": "system", "content": LONG, "ts": 1},
        {"role": "tool", "content": LONG, "ts": 2},
        {"role": "user", "content": None, "ts": 3},
        {"role": "user", "content": "short", "ts": 4},
        {"role": "assistant", "content": LONG, "ts": 5},
    ])
    got = hook.get_session_content("s1")
    # msg_count reflects the *filtered* set, not the true message total.
    assert got["msg_count"] == 1
    assert got["content"] == f"ASSISTANT: {LONG}"


def test_get_session_content_ignores_other_sessions_messages(hook):
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[
        {"session_id": "s2", "role": "user", "content": LONG, "ts": 1},
        {"session_id": "s1", "role": "user", "content": "z" * 30, "ts": 2},
    ])
    got = hook.get_session_content("s1")
    assert got["msg_count"] == 1
    assert got["content"] == "USER: " + "z" * 30


def test_get_session_content_strips_message_whitespace_and_uppercases_role(hook):
    make_db(hook.STATE_DB, session={"id": "s1"},
            messages=[{"role": "user", "content": "  \n" + LONG + "  \n", "ts": 1}])
    assert hook.get_session_content("s1")["content"] == f"USER: {LONG}"


def test_get_session_content_null_columns_get_defaults(hook):
    make_db(hook.STATE_DB,
            session={"id": "s1", "title": None, "source": None, "model": None},
            messages=[{"role": "user", "content": LONG, "ts": 1}])
    got = hook.get_session_content("s1")
    assert got["title"] == ""
    assert got["model"] == ""
    assert got["source"] == "cli"          # source is the only one with a default


def test_get_session_content_empty_source_also_becomes_cli(hook):
    make_db(hook.STATE_DB, session={"id": "s1", "source": ""},
            messages=[{"role": "user", "content": LONG, "ts": 1}])
    assert hook.get_session_content("s1")["source"] == "cli"


@pytest.mark.parametrize("raw,expected", [
    (1700000000.0, "2023-11-14T22:13:20+00:00"),
    ("1700000000", "2023-11-14T22:13:20+00:00"),   # numeric strings coerce
    ("2023-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),  # non-numeric passes through
    (None, "None"),                                # str(None) -- not empty!
])
def test_get_session_content_started_at_coercion(hook, raw, expected):
    make_db(hook.STATE_DB, session={"id": "s1", "started_at": raw},
            messages=[{"role": "user", "content": LONG, "ts": 1}])
    assert hook.get_session_content("s1")["started_at"] == expected


def test_get_session_content_swallows_broken_db(hook):
    """A file that is not a database (or lacks the tables) yields None, not a raise."""
    pathlib.Path(hook.STATE_DB).write_text("this is not sqlite")
    assert hook.get_session_content("s1") is None


def test_get_session_content_swallows_missing_tables(hook):
    conn = sqlite3.connect(hook.STATE_DB)
    conn.execute("CREATE TABLE unrelated (x)")
    conn.commit()
    conn.close()
    assert hook.get_session_content("s1") is None


# ---- the rolling MAX_CHARS window --------------------------------------------

def test_content_window_keeps_the_tail_and_truncates_the_oldest_line(hook):
    """Window is built from the newest message backwards; the oldest surviving
    line is head-truncated to whatever budget is left."""
    hook.MAX_CHARS = 80
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[
        {"role": "user", "content": "A" * 24, "ts": 1},
        {"role": "user", "content": "B" * 24, "ts": 2},
        {"role": "user", "content": "C" * 24, "ts": 3},
    ])
    got = hook.get_session_content("s1")
    l1, l2, l3 = ("USER: " + c * 24 for c in "ABC")
    # 80 - 30 - 30 - two 2-char separators = 16 chars left for the oldest line
    assert got["content"] == "\n\n".join([l1[:16], l2, l3])
    assert len(got["content"]) == 80
    # msg_count still counts every qualifying message, even the truncated one.
    assert got["msg_count"] == 3


@pytest.mark.parametrize("budget, expected_len", [
    (40, 40), (61, 61), (62, 62),
    (63, 62), (64, 62),          # no room for a separator plus a char: nothing more is joined
    (65, 65), (80, 80), (93, 93), (94, 94), (200, 94),
])
def test_content_window_never_exceeds_max_chars(hook, budget, expected_len):
    """The "\\n\\n" joiners count against MAX_CHARS (they used to be free, so the
    embedded text ran up to 2*(n-1) chars over the stated budget)."""
    hook.MAX_CHARS = budget
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[
        {"role": "user", "content": c * 24, "ts": i}
        for i, c in enumerate("ABC")
    ])
    content = hook.get_session_content("s1")["content"]
    full = "\n\n".join("USER: " + c * 24 for c in "ABC")    # 94 chars
    assert len(content) == expected_len <= budget
    assert full.endswith(content[-30:])                       # the newest line is always whole
    assert not content.startswith("\n")


def test_content_window_has_no_empty_line_on_an_exact_fit(hook):
    """Exactly two lines plus their separator fit: the third is dropped, not joined
    in as an empty line (which used to make the content start with "\\n\\n")."""
    hook.MAX_CHARS = 62          # 30 + 2 + 30
    make_db(hook.STATE_DB, session={"id": "s1"}, messages=[
        {"role": "user", "content": c * 24, "ts": i}
        for i, c in enumerate("ABC")
    ])
    content = hook.get_session_content("s1")["content"]
    assert content == "USER: " + "B" * 24 + "\n\n" + "USER: " + "C" * 24


def test_single_oversized_message_is_head_truncated_to_max_chars(hook):
    hook.MAX_CHARS = 50
    make_db(hook.STATE_DB, session={"id": "s1"},
            messages=[{"role": "user", "content": "Q" * 500, "ts": 1}])
    content = hook.get_session_content("s1")["content"]
    assert content == ("USER: " + "Q" * 500)[:50]
    assert len(content) == 50


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------

def test_cache_path_is_md5_prefix_under_cache_dir(hook):
    p = hook.cache_path("sess-1")
    assert os.path.dirname(p) == hook.CACHE_DIR
    assert os.path.basename(p) == hashlib.md5(b"sess-1").hexdigest()[:12]
    assert len(os.path.basename(p)) == 12


def test_cache_path_creates_the_directory_as_a_side_effect(hook):
    assert not os.path.isdir(hook.CACHE_DIR)
    hook.cache_path("sess-1")
    assert os.path.isdir(hook.CACHE_DIR)


def test_cached_msg_count_missing_is_minus_one_and_still_makes_the_dir(hook):
    assert hook.cached_msg_count("nope") == -1
    assert os.path.isdir(hook.CACHE_DIR)


def test_cache_roundtrip(hook):
    hook.write_cache("s1", 12)
    assert hook.cached_msg_count("s1") == 12
    hook.write_cache("s1", 13)
    assert hook.cached_msg_count("s1") == 13


def test_cached_msg_count_tolerates_surrounding_whitespace(hook):
    pathlib.Path(hook.cache_path("s1")).write_text("  7\n")
    assert hook.cached_msg_count("s1") == 7


@pytest.mark.parametrize("junk", ["", "abc", "1.5", "1 2"])
def test_cached_msg_count_garbage_is_minus_one(hook, junk):
    pathlib.Path(hook.cache_path("s1")).write_text(junk)
    assert hook.cached_msg_count("s1") == -1


def test_write_cache_swallows_an_unusable_cache_dir(hook, tmp_path):
    """write_cache() calls cache_path() *inside* its try, so it is fail-open."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("i am a file")
    hook.CACHE_DIR = str(blocker)
    hook.write_cache("s1", 5)          # must not raise
    assert blocker.read_text() == "i am a file"


def test_cached_msg_count_is_minus_one_when_the_cache_dir_cannot_be_created(hook, tmp_path):
    """The "return -1 on anything" contract covers an unusable LOCI_SYNC_CACHE
    too: cache_path()'s makedirs error must not escape."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("i am a file")
    hook.CACHE_DIR = str(blocker)
    assert hook.cached_msg_count("s1") == -1
    assert blocker.read_text() == "i am a file"


def test_cached_msg_count_is_minus_one_on_a_missing_parent_directory(hook):
    hook.CACHE_DIR = "/proc/no-such-parent/cache"
    assert hook.cached_msg_count("s1") == -1


def test_cache_keys_are_per_session(hook):
    hook.write_cache("a", 1)
    hook.write_cache("b", 2)
    assert (hook.cached_msg_count("a"), hook.cached_msg_count("b")) == (1, 2)


# ---------------------------------------------------------------------------
# _embed_headers
# ---------------------------------------------------------------------------

def test_embed_headers_default_is_json_only():
    h = load_hook({"EMBED_API_KEY": None})
    assert h._embed_headers() == {"Content-Type": "application/json"}


def test_embed_headers_default_header_is_bearer_authorization():
    h = load_hook({"EMBED_API_KEY": "sk-1"})
    assert h._embed_headers() == {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-1",
    }


def test_embed_headers_authorization_match_is_case_insensitive_and_normalises():
    """Any casing of "authorization" matches, and the emitted key is always the
    canonical "Authorization" -- the configured spelling is discarded."""
    h = load_hook({"EMBED_API_KEY": "sk-1", "EMBED_API_KEY_HEADER": "AUTHORIZATION"})
    assert h._embed_headers() == {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-1",
    }


def test_embed_headers_custom_header_gets_the_raw_key():
    h = load_hook({"EMBED_API_KEY": "sk-1", "EMBED_API_KEY_HEADER": "X-Api-Key"})
    assert h._embed_headers()["X-Api-Key"] == "sk-1"   # no "Bearer " prefix


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------

def test_embed_posts_openai_shape_and_returns_first_embedding(hook):
    calls, p = patch_urlopen(hook, Resp({"data": [{"embedding": [1.0, 2.0, 3.0, 4.0]}]}))
    try:
        assert hook.embed("hello") == [1.0, 2.0, 3.0, 4.0]
    finally:
        p.stop()
    assert len(calls) == 1
    c = calls[0]
    assert c["url"] == "http://ollama.invalid:11434/v1/embeddings"
    assert c["method"] == "POST"
    assert c["timeout"] == 8
    assert c["body"] == {"model": "nomic-embed-text", "input": "hello"}


def test_embed_propagates_transport_errors(hook):
    _, p = patch_urlopen(hook, OSError("connection refused"))
    try:
        with pytest.raises(OSError, match="connection refused"):
            hook.embed("hi")
    finally:
        p.stop()


def test_embed_propagates_malformed_response(hook):
    _, p = patch_urlopen(hook, Resp({"data": []}))
    try:
        with pytest.raises(IndexError, match="list index out of range"):
            hook.embed("hi")
    finally:
        p.stop()


def test_embed_raises_a_clear_error_when_no_endpoint_is_configured(paths):
    """No endpoint configured: a RuntimeError naming the missing settings, with
    no request attempted -- main() logs it and exits 0."""
    h = load_hook({"OLLAMA_BASE_URL": None, "LOCI_STATE_DB": paths["db"]})
    calls, p = patch_urlopen(h, AssertionError("must not be called"))
    try:
        with pytest.raises(RuntimeError,
                           match="OLLAMA_BASE_URL or MNEMOSYNE_EMBEDDING_API_URL"):
            h.embed("hi")
    finally:
        p.stop()
    assert calls == []


def test_main_without_an_embeddings_endpoint_logs_and_exits_zero(paths, capsys):
    h = load_hook({"OLLAMA_BASE_URL": None, "LOCI_STATE_DB": paths["db"],
                   "LOCI_SYNC_CACHE": paths["cache"]})
    upserts = []
    h.ensure_collection = lambda: None
    h.qdrant_upsert = lambda *a: upserts.append(a) or True
    seed_session(h)
    assert run_main(h, {"session_id": "s1"}) == 0
    assert capsys.readouterr().err.strip() == (
        "[session_end_sync] embed error: no embeddings endpoint configured "
        "(set OLLAMA_BASE_URL or MNEMOSYNE_EMBEDDING_API_URL)")
    assert upserts == []


# ---------------------------------------------------------------------------
# qdrant_upsert
# ---------------------------------------------------------------------------

def test_qdrant_upsert_request_shape(hook):
    calls, p = patch_urlopen(hook, Resp({"status": "ok", "result": {}}))
    try:
        assert hook.qdrant_upsert(42, [0.1, 0.2], {"a": 1}) is True
    finally:
        p.stop()
    c = calls[0]
    assert c["url"] == "http://qdrant.invalid:6333/collections/loci_sessions/points"
    assert c["method"] == "PUT"
    assert c["timeout"] == 5
    assert c["body"] == {"points": [
        {"id": 42, "vector": {"dense": [0.1, 0.2]}, "payload": {"a": 1}}
    ]}
    # header_items() title-cases names
    assert c["headers"]["Api-key"] == "test-key"
    assert c["headers"]["Content-type"] == "application/json"


@pytest.mark.parametrize("status,expected", [
    ("ok", True),
    ("acknowledged", False),
    (None, False),
])
def test_qdrant_upsert_only_ok_counts_as_success(hook, status, expected):
    body = {"status": status} if status is not None else {"result": {}}
    _, p = patch_urlopen(hook, Resp(body))
    try:
        assert hook.qdrant_upsert(1, [0.0], {}) is expected
    finally:
        p.stop()


def test_qdrant_upsert_propagates_transport_errors(hook):
    _, p = patch_urlopen(hook, urllib.error.URLError("down"))
    try:
        with pytest.raises(urllib.error.URLError):
            hook.qdrant_upsert(1, [0.0], {})
    finally:
        p.stop()


# ---------------------------------------------------------------------------
# ensure_collection
# ---------------------------------------------------------------------------

def http_error(code):
    return urllib.error.HTTPError("u", code, "msg", {}, None)


def test_ensure_collection_noop_without_qdrant_url(paths):
    h = load_hook({"QDRANT_URL": None, "LOCI_STATE_DB": paths["db"]})
    calls, p = patch_urlopen(h, Resp({}))
    try:
        assert h.ensure_collection() is None
    finally:
        p.stop()
    assert calls == []


def test_ensure_collection_creates_on_404(hook):
    def responder(req):
        return http_error(404) if req.get_method() == "GET" else Resp({})

    calls, p = patch_urlopen(hook, responder)
    try:
        hook.ensure_collection()
    finally:
        p.stop()
    assert [c["method"] for c in calls] == ["GET", "PUT"]
    assert calls[0]["url"] == "http://qdrant.invalid:6333/collections/loci_sessions"
    assert calls[0]["timeout"] == 5
    assert calls[1]["timeout"] == 10
    assert calls[1]["body"] == {
        "vectors": {"dense": {"size": 4, "distance": "Cosine"}},
        "hnsw_config": {"m": 32, "ef_construct": 200, "on_disk": False},
        "quantization_config": {
            "scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}
        },
    }


def test_ensure_collection_patches_when_it_already_exists(hook):
    calls, p = patch_urlopen(hook, Resp({}))
    try:
        hook.ensure_collection()
    finally:
        p.stop()
    assert [c["method"] for c in calls] == ["GET", "PATCH"]
    # the PATCH body drops on_disk and never mentions vectors
    assert calls[1]["body"] == {
        "hnsw_config": {"m": 32, "ef_construct": 200},
        "quantization_config": {
            "scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}
        },
    }


def test_ensure_collection_treats_any_non_404_http_error_as_existing(hook):
    def responder(req):
        return http_error(500) if req.get_method() == "GET" else Resp({})

    calls, p = patch_urlopen(hook, responder)
    try:
        hook.ensure_collection()
    finally:
        p.stop()
    assert [c["method"] for c in calls] == ["GET", "PATCH"]


def test_ensure_collection_bails_out_when_qdrant_is_unreachable(hook):
    calls, p = patch_urlopen(hook, urllib.error.URLError("no route"))
    try:
        assert hook.ensure_collection() is None
    finally:
        p.stop()
    assert [c["method"] for c in calls] == ["GET"]   # no create, no patch


def test_ensure_collection_create_failure_is_logged_not_raised(hook, capsys):
    def responder(req):
        if req.get_method() == "GET":
            return http_error(404)
        raise OSError("boom")

    _, p = patch_urlopen(hook, responder)
    try:
        hook.ensure_collection()
    finally:
        p.stop()
    err = capsys.readouterr().err
    assert "[session_end_sync] create collection failed: boom" in err


def test_ensure_collection_patch_failure_is_completely_silent(hook, capsys):
    def responder(req):
        if req.get_method() == "GET":
            return Resp({})
        raise OSError("boom")

    _, p = patch_urlopen(hook, responder)
    try:
        hook.ensure_collection()
    finally:
        p.stop()
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""


# ---------------------------------------------------------------------------
# _check_wiring_obligations
# ---------------------------------------------------------------------------

def write_findings(hook, inv, records):
    d = pathlib.Path(hook.os.environ["LOCI_MEMORY_DIR"]) / inv
    d.mkdir(parents=True, exist_ok=True)
    f = d / "findings.jsonl"
    f.write_text("\n".join(
        r if isinstance(r, str) else json.dumps(r) for r in records
    ) + "\n")
    return f


@pytest.fixture
def inv_env(hook, paths, monkeypatch):
    monkeypatch.setenv("LOCI_MEMORY_DIR", paths["loci"])
    return hook


def gap(fid, text="t", tags=("wiring_obligation",), rt="gap"):
    return {"id": fid, "text": text, "tags": list(tags), "record_type": rt}


def test_wiring_missing_findings_file_is_reported_not_read_as_clean(inv_env, capsys):
    """A findings file that is not there means the check looked in the wrong
    place (or the investigation does not exist): it could not run. Reading that
    as "nothing outstanding" is how this check reported all clear for months."""
    payload = {"a": 1}
    assert inv_env._check_wiring_obligations("nope", payload) is None
    assert payload == {"a": 1}
    err = capsys.readouterr().err
    expected = os.path.join(inv_env.os.environ["LOCI_MEMORY_DIR"], "nope", "findings.jsonl")
    assert f"wiring-obligation check: no findings file at {expected}" in err


def test_wiring_started_investigation_without_findings_is_clean(inv_env, capsys):
    """investigation_start writes only manifest.json; until the first finding
    there is no findings.jsonl. That is checked-and-empty, not a failure."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "newinv"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"investigation_id": "newinv"}))
    payload = {"a": 1}
    assert inv_env._check_wiring_obligations("newinv", payload) == ""
    assert payload == {"a": 1}
    assert capsys.readouterr().err == ""


def test_wiring_dir_without_manifest_or_findings_cannot_run(inv_env, capsys):
    """Twin of the manifest-only case: an empty dir is not a started investigation."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "newinv"
    d.mkdir(parents=True)
    assert inv_env._check_wiring_obligations("newinv", {}) is None
    expected = os.path.join(inv_env.os.environ["LOCI_MEMORY_DIR"], "newinv", "findings.jsonl")
    assert f"wiring-obligation check: no findings file at {expected}" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["", "   ", "undefined", "Null", "../escape", "a/b", "x" * 256])
def test_wiring_invalid_investigation_id_cannot_run(inv_env, capsys, bad):
    """Validated like inv_store._validated_investigation_id; a bad id is reported,
    never joined into a path."""
    assert inv_env._check_wiring_obligations(bad, {}) is None
    assert "wiring-obligation check: invalid investigation id" in capsys.readouterr().err


def test_wiring_investigation_id_is_stripped(inv_env):
    """Twin: a padded valid id is stripped and checked like the server would."""
    write_findings(inv_env, "inv1", [gap("f1", "padded")])
    payload = {}
    assert inv_env._check_wiring_obligations("  inv1\n", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["padded"]


def test_active_investigation_env_is_stripped(paths):
    h = load_hook({"LOCI_ACTIVE_INVESTIGATION": "  inv1 \n"})
    assert h.ACTIVE_INV == "inv1"


def test_wiring_present_findings_file_without_obligations_is_clean(inv_env, capsys):
    """Positive twin of the missing-file test: same call, file present, "" not None."""
    write_findings(inv_env, "nope", [gap("f1", tags=["other"])])
    payload = {"a": 1}
    assert inv_env._check_wiring_obligations("nope", payload) == ""
    assert payload == {"a": 1}
    assert capsys.readouterr().err == ""


def _seed_memory_dir(root: pathlib.Path, inv: str, text: str) -> None:
    (root / inv).mkdir(parents=True, exist_ok=True)
    (root / inv / "findings.jsonl").write_text(json.dumps(gap("f1", text)) + "\n")


def test_wiring_reads_the_servers_memory_dir_by_default(hook, tmp_path, monkeypatch):
    """The server keeps investigations under LOCI_MEMORY_DIR (legacy_env.memory_dir()),
    not ~/.loci/investigations. Without an explicit override the hook reads there."""
    mem = tmp_path / "memory-sessions"
    _seed_memory_dir(mem, "inv1", "from memory dir")
    monkeypatch.delenv("HERMES_MEMORY_DIR", raising=False)
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(mem))
    payload = {}
    assert hook._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["from memory dir"]


def test_wiring_reads_the_legacy_hermes_memory_dir_spelling(hook, tmp_path, monkeypatch):
    mem = tmp_path / "hermes-mem"
    _seed_memory_dir(mem, "inv1", "hermes spelling")
    monkeypatch.delenv("LOCI_MEMORY_DIR", raising=False)
    monkeypatch.setenv("HERMES_MEMORY_DIR", str(mem))
    payload = {}
    assert hook._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["hermes spelling"]


@pytest.mark.parametrize("without_legacy_env", [False, True],
                         ids=["legacy_env", "inline-fallback"])
@pytest.mark.parametrize("dirs, expected", [
    ((".loci/memory-sessions", ".hermes/memory-sessions"), ".loci/memory-sessions"),
    ((".hermes/memory-sessions",), ".hermes/memory-sessions"),
    ((), ".loci/memory-sessions"),
])
def test_wiring_dir_matches_the_servers_resolution_with_no_env(hook, tmp_path, monkeypatch,
                                                              dirs, expected,
                                                              without_legacy_env):
    """With no env override the hook picks the same home-relative dir the server
    does: ~/.loci/memory-sessions if present, else an existing legacy
    ~/.hermes/memory-sessions, else the new path. A deployed copy without a
    sibling legacy_env.py falls back to the same rule inline."""
    if without_legacy_env:
        monkeypatch.setattr(hook, "_legacy_memory_dir", None)
    home = tmp_path / "home"
    home.mkdir()
    for d in dirs:
        (home / d).mkdir(parents=True)
    for var in ("LOCI_MEMORY_DIR", "HERMES_MEMORY_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    assert pathlib.Path(hook._investigations_dir()) == home / expected


def test_wiring_ignores_a_hook_only_investigations_dir(hook, tmp_path, monkeypatch):
    """The server never reads LOCI_INVESTIGATIONS_DIR, so the hook must not either:
    one variable set only for the hook would make the two read different dirs."""
    mem = tmp_path / "memory-sessions"
    _seed_memory_dir(mem, "inv1", "memory dir copy")
    other = tmp_path / "override"
    _seed_memory_dir(other, "inv1", "override copy")
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(mem))
    monkeypatch.setenv("LOCI_INVESTIGATIONS_DIR", str(other))
    payload = {}
    assert hook._check_wiring_obligations("inv1", payload).endswith(": 1")
    assert payload["unresolved_wiring_obligation_samples"] == ["memory dir copy"]


def test_wiring_reads_utf8_whatever_the_locale(inv_env):
    """findings.jsonl is UTF-8 (the server decodes it so); a cp1252 default
    decoding raised on bytes like 0x81 (U+0101 is c4 81) and reported FAILED."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    d.mkdir(parents=True)
    rows = [gap("f1", "\u0101 wire \u2190 \u274c \u010d \u0416")]
    (d / "findings.jsonl").write_bytes(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8"))
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["\u0101 wire \u2190 \u274c \u010d \u0416"]


def test_wiring_undecodable_bytes_are_replaced_not_fatal(inv_env):
    """Twin: invalid UTF-8 is decoded with replacement, as the server does."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    d.mkdir(parents=True)
    (d / "findings.jsonl").write_bytes(
        b'{"id": "f1", "text": "bad \xff byte", "record_type": "gap", "tags": ["wiring_obligation"]}\n')
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["bad \ufffd byte"]


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085", "\r", "\x0b"])
def test_wiring_splits_lines_like_str_splitlines(inv_env, sep):
    """The server splits with str.splitlines; records separated only by one of
    its other line breaks are two records on both sides."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    d.mkdir(parents=True)
    text = sep.join(json.dumps(r) for r in [gap("f1", "one"), gap("f2", "two")]) + "\n"
    (d / "findings.jsonl").write_bytes(text.encode("utf-8"))
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 2"
    assert payload["unresolved_wiring_obligation_samples"] == ["two", "one"]


@pytest.mark.parametrize("row", ["[1, 2]", "3", '"text"', "null"])
def test_wiring_skips_a_non_dict_row(inv_env, row):
    write_findings(inv_env, "inv1", [gap("f1", "kept"), row])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["kept"]


def test_wiring_counts_a_gap_that_only_carries_the_type_field(inv_env):
    """wiring_obligation_list treats record_type falling back to type as the kind;
    the hook must count the same records the tool lists as unresolved."""
    write_findings(inv_env, "inv1", [
        {"id": "f1", "text": "type only", "tags": ["wiring_obligation"], "type": "gap"},
        {"id": "f2", "text": "type observed", "tags": ["wiring_obligation"], "type": "observed"},
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["type only"]


def test_wiring_comma_string_tags_match_whole_tags_only(inv_env):
    """Tags stored as a comma string are split like wiring_obligation_list does:
    'wiring_obligation_resolved' alone is not 'wiring_obligation'."""
    write_findings(inv_env, "inv1", [
        {"id": "f1", "text": "string tag", "tags": "class:X, wiring_obligation", "record_type": "gap"},
        {"id": "f2", "text": "substring only", "tags": "wiring_obligation_resolved", "record_type": "gap"},
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["string tag"]


def test_wiring_a_resolved_obligation_is_not_counted_but_its_open_sibling_is(inv_env):
    """wiring_obligation_resolve appends an observed copy with the same id; the
    newest record wins, so the resolved one drops out and the open one stays."""
    write_findings(inv_env, "inv1", [
        gap("f1", "will be resolved"),
        gap("f2", "still open"),
        {"id": "f1", "text": "will be resolved | RESOLVED: x", "record_type": "observed",
         "type": "observed", "tags": ["wiring_obligation", "wiring_obligation_resolved"]},
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["still open"]


def test_wiring_counts_gaps_and_mutates_payload(inv_env):
    write_findings(inv_env, "inv1", [gap("f1", "alpha"), gap("f2", "beta")])
    payload = {}
    note = inv_env._check_wiring_obligations("inv1", payload)
    assert note == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 2"
    assert payload["unresolved_wiring_obligations"] == 2
    # samples are in reverse file order (newest first)
    assert payload["unresolved_wiring_obligation_samples"] == ["beta", "alpha"]


def test_wiring_requires_both_the_tag_and_record_type_gap(inv_env):
    write_findings(inv_env, "inv1", [
        gap("f1", tags=["other"]),                 # wrong tag
        gap("f2", rt="resolution"),                # wrong record_type
        gap("f3", tags=[]),                        # no tags
        {"id": "f4", "text": "x"},                 # no tags/record_type at all
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == ""
    assert payload == {}


def test_wiring_dedups_by_id_last_record_in_file_wins(inv_env):
    """Later lines override earlier ones: a gap that was later resolved drops out."""
    write_findings(inv_env, "inv1", [
        gap("f1", "still open"),
        gap("f1", "now resolved", rt="resolution"),
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == ""
    assert payload == {}


def test_wiring_dedup_keeps_only_one_entry_per_id(inv_env):
    write_findings(inv_env, "inv1", [gap("f1", "old"), gap("f1", "new")])
    payload = {}
    inv_env._check_wiring_obligations("inv1", payload)
    assert payload["unresolved_wiring_obligations"] == 1
    assert payload["unresolved_wiring_obligation_samples"] == ["new"]


def test_wiring_records_without_an_id_are_each_counted(inv_env):
    """An id-less finding has nothing to be deduplicated against: three of them
    are three obligations, not one."""
    write_findings(inv_env, "inv1", [
        {"text": "no-id one", "tags": ["wiring_obligation"], "record_type": "gap"},
        {"text": "no-id two", "tags": ["wiring_obligation"], "record_type": "gap"},
        {"id": "", "text": "empty-id three", "tags": ["wiring_obligation"],
         "record_type": "gap"},
    ])
    payload = {}
    note = inv_env._check_wiring_obligations("inv1", payload)
    assert note == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 3"
    assert payload["unresolved_wiring_obligations"] == 3
    assert payload["unresolved_wiring_obligation_samples"] == [
        "empty-id three", "no-id two", "no-id one"]


def test_wiring_id_less_records_do_not_disturb_id_dedup(inv_env):
    write_findings(inv_env, "inv1", [
        gap("f1", "old"),
        {"text": "anonymous", "tags": ["wiring_obligation"], "record_type": "gap"},
        gap("f1", "new"),
    ])
    payload = {}
    inv_env._check_wiring_obligations("inv1", payload)
    assert payload["unresolved_wiring_obligations"] == 2
    assert payload["unresolved_wiring_obligation_samples"] == ["new", "anonymous"]


def test_wiring_skips_unparseable_lines(inv_env):
    write_findings(inv_env, "inv1", ["{not json", "", gap("f1", "ok")])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload).endswith(": 1")
    assert payload["unresolved_wiring_obligation_samples"] == ["ok"]


def test_wiring_sample_text_is_truncated_to_120_chars(inv_env):
    write_findings(inv_env, "inv1", [gap("f1", "L" * 500)])
    payload = {}
    inv_env._check_wiring_obligations("inv1", payload)
    assert payload["unresolved_wiring_obligation_samples"] == ["L" * 120]


def test_wiring_falls_back_to_the_id_when_text_is_absent(inv_env):
    write_findings(inv_env, "inv1", [
        {"id": "finding-9", "tags": ["wiring_obligation"], "record_type": "gap"}
    ])
    payload = {}
    inv_env._check_wiring_obligations("inv1", payload)
    assert payload["unresolved_wiring_obligation_samples"] == ["finding-9"]


def test_wiring_samples_capped_at_three_but_count_is_total(inv_env):
    write_findings(inv_env, "inv1", [gap(f"f{i}", f"t{i}") for i in range(7)])
    payload = {}
    note = inv_env._check_wiring_obligations("inv1", payload)
    assert note.endswith(": 7")
    assert payload["unresolved_wiring_obligations"] == 7
    assert payload["unresolved_wiring_obligation_samples"] == ["t6", "t5", "t4"]


def test_wiring_explicit_null_text_is_counted_and_sampled_by_id(inv_env, capsys):
    """`"text": null` used to raise TypeError on slicing and discard *every*
    obligation in the file. It is one obligation, sampled by its id."""
    write_findings(inv_env, "inv1", [
        gap("f1", "real obligation"),
        {"id": "f2", "text": None, "tags": ["wiring_obligation"], "record_type": "gap"},
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 2"
    assert payload["unresolved_wiring_obligation_samples"] == ["f2", "real obligation"]
    assert capsys.readouterr().err == ""


def test_wiring_a_legacy_access_row_does_not_shadow_its_finding(inv_env):
    """Access rows reuse the finding's id and sit AFTER it in the file; reading
    newest-first they must be skipped, not taken as the finding's latest state."""
    write_findings(inv_env, "inv1", [
        gap("f1", "still open"),
        {"id": "f1", "record_type": "access", "ts": "2026-09-01T00:00:00Z"},
        {"id": "f1", "type": "access", "ts": "2026-09-02T00:00:00Z"},
    ])
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | ⚠ UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["still open"]


def test_wiring_unreadable_findings_file_is_reported_not_read_as_zero(inv_env, capsys):
    """A health report whose failure mode is "healthy" is worse than no report:
    "" means checked-and-clean, None means the check could not run."""
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    (d / "findings.jsonl").mkdir(parents=True)      # exists, but open() blows up
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) is None
    assert payload == {}
    assert "wiring-obligation check failed" in capsys.readouterr().err


def test_wiring_returns_empty_string_when_it_checked_and_found_nothing(inv_env):
    write_findings(inv_env, "inv1", [gap("f1", tags=["other"])])
    assert inv_env._check_wiring_obligations("inv1", {}) == ""


def test_wiring_reads_the_investigations_dir_at_call_time(hook, tmp_path, monkeypatch):
    """Unlike the module's other config, LOCI_MEMORY_DIR is resolved per call
    for this check, so it can be changed after import."""
    other = tmp_path / "elsewhere"
    (other / "inv1").mkdir(parents=True)
    (other / "inv1" / "findings.jsonl").write_text(json.dumps(gap("f1", "here")) + "\n")
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(other))
    payload = {}
    assert hook._check_wiring_obligations("inv1", payload).endswith(": 1")


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

@pytest.fixture
def wired(hook):
    """main() with every outbound call replaced by a recorder."""
    rec = {"ensure": 0, "embed": [], "upsert": [], "embed_result": [0.1] * 4,
           "upsert_result": True}

    def _ensure():
        rec["ensure"] += 1

    def _embed(text):
        rec["embed"].append(text)
        r = rec["embed_result"]
        if isinstance(r, Exception):
            raise r
        return r

    def _upsert(pid, vec, payload):
        rec["upsert"].append({"id": pid, "vector": vec, "payload": payload})
        r = rec["upsert_result"]
        if isinstance(r, Exception):
            raise r
        return r

    hook.ensure_collection = _ensure
    hook.embed = _embed
    hook.qdrant_upsert = _upsert
    hook._rec = rec
    return hook


def seed_session(hook, n=2, **session):
    make_db(hook.STATE_DB, session={"id": "s1", "title": "T", "source": "web",
                                    "model": "opus", **session},
            messages=[{"role": "user", "content": f"{i}" + "m" * 40, "ts": i}
                      for i in range(n)])


def test_main_exits_zero_without_a_session_id(wired, capsys):
    assert run_main(wired, {}) == 0
    assert wired._rec["ensure"] == 0
    assert capsys.readouterr().out == ""


def test_main_exits_zero_when_the_session_is_not_in_the_db(wired):
    seed_session(wired)
    assert run_main(wired, {"session_id": "unknown"}) == 0
    assert wired._rec["ensure"] == 0          # bails before touching Qdrant


def test_main_happy_path(wired, capsys):
    seed_session(wired, n=2)
    assert run_main(wired, {"session_id": "s1"}) is None   # no SystemExit on success
    assert wired._rec["ensure"] == 1
    assert wired._rec["embed"] == ["USER: 0" + "m" * 40 + "\n\nUSER: 1" + "m" * 40]

    up = wired._rec["upsert"][0]
    assert up["id"] == wired.stable_id("s1")
    assert up["vector"] == [0.1] * 4
    assert list(up["payload"]) == [
        "session_id", "title", "started_at", "source", "model",
        "msg_count", "content_preview", "last_synced", "agent_id", "profile",
    ]
    assert up["payload"]["session_id"] == "s1"
    assert up["payload"]["msg_count"] == 2
    assert up["payload"]["agent_id"] == "agent-7"
    assert up["payload"]["profile"] == "prof-x"
    assert up["payload"]["content_preview"] == wired._rec["embed"][0][:500]
    assert up["payload"]["last_synced"].endswith("+00:00")
    # success is recorded in the cache and announced on stdout
    assert wired.cached_msg_count("s1") == 2
    out = capsys.readouterr().out
    assert out.startswith("[session_end_sync] synced s1 (2 msgs) in ")
    assert out.rstrip().endswith("s")


def test_main_content_preview_is_capped_at_500_chars(wired):
    make_db(wired.STATE_DB, session={"id": "s1"},
            messages=[{"role": "user", "content": "z" * 2000, "ts": 1}])
    run_main(wired, {"session_id": "s1"})
    payload = wired._rec["upsert"][0]["payload"]
    assert len(payload["content_preview"]) == 500
    assert len(wired._rec["embed"][0]) == 2006   # the full 4000-budget content


def test_main_session_id_is_truncated_to_20_chars_in_the_log_line(wired, capsys):
    sid = "s" * 60
    make_db(wired.STATE_DB, session={"id": sid},
            messages=[{"session_id": sid, "role": "user", "content": LONG, "ts": 1}])
    run_main(wired, {"session_id": sid})
    assert "synced " + "s" * 20 + " (1 msgs)" in capsys.readouterr().out


def test_main_fast_path_skips_embed_when_msg_count_is_unchanged(wired, capsys):
    seed_session(wired, n=2)
    wired.write_cache("s1", 2)
    assert run_main(wired, {"session_id": "s1"}) == 0
    assert wired._rec["embed"] == []
    assert wired._rec["upsert"] == []
    assert capsys.readouterr().out == ""


def test_fast_path_exits_before_touching_qdrant(wired):
    """Nothing changed: the hook exits without ensure_collection()'s one or two
    Qdrant round-trips (they used to run before the cache comparison)."""
    seed_session(wired, n=2)
    wired.write_cache("s1", 2)
    run_main(wired, {"session_id": "s1"})
    assert wired._rec["ensure"] == 0
    # positive twin: a changed session still ensures the collection before upserting
    wired.write_cache("s1", 1)
    run_main(wired, {"session_id": "s1"})
    assert wired._rec["ensure"] == 1
    assert len(wired._rec["upsert"]) == 1


def test_main_still_syncs_when_the_cache_dir_is_unusable(wired, tmp_path, capsys):
    """Fail-open: an unusable LOCI_SYNC_CACHE only costs the fast path. With no
    readable count the session is treated as changed and synced as normal."""
    seed_session(wired)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    wired.CACHE_DIR = str(blocker)
    assert run_main(wired, {"session_id": "s1"}) is None
    assert len(wired._rec["embed"]) == 1
    assert [u["payload"]["msg_count"] for u in wired._rec["upsert"]] == [2]
    assert capsys.readouterr().out.startswith("[session_end_sync] synced s1 (2 msgs) in ")
    assert blocker.read_text() == "x"


def test_main_resyncs_when_the_message_count_changed(wired):
    seed_session(wired, n=2)
    wired.write_cache("s1", 1)
    run_main(wired, {"session_id": "s1"})
    assert len(wired._rec["upsert"]) == 1
    assert wired.cached_msg_count("s1") == 2


def test_main_resyncs_when_the_count_went_down(wired):
    """The guard is equality, not "greater than" -- a shrunken session re-syncs."""
    seed_session(wired, n=2)
    wired.write_cache("s1", 99)
    run_main(wired, {"session_id": "s1"})
    assert len(wired._rec["upsert"]) == 1


def test_main_embed_failure_is_non_fatal(wired, capsys):
    seed_session(wired)
    wired._rec["embed_result"] = RuntimeError("ollama down")
    assert run_main(wired, {"session_id": "s1"}) == 0
    cap = capsys.readouterr()
    assert cap.err.strip() == "[session_end_sync] embed error: ollama down"
    assert cap.out == ""
    assert wired._rec["upsert"] == []
    assert wired.cached_msg_count("s1") == -1     # cache untouched -> retried later


def test_main_rejects_a_wrong_length_vector(wired, capsys):
    seed_session(wired)
    wired._rec["embed_result"] = [0.1, 0.2]       # EMBED_DIM is 4 here
    assert run_main(wired, {"session_id": "s1"}) == 0
    assert "unexpected vector dim 2, expected 4" in capsys.readouterr().err
    assert wired._rec["upsert"] == []


def test_main_upsert_exception_is_non_fatal(wired, capsys):
    seed_session(wired)
    wired._rec["upsert_result"] = urllib.error.URLError("qdrant down")
    assert run_main(wired, {"session_id": "s1"}) == 0
    cap = capsys.readouterr()
    assert "[session_end_sync] upsert error:" in cap.err
    assert cap.out == ""
    assert wired.cached_msg_count("s1") == -1


def test_main_upsert_returning_false_is_silent(wired, capsys):
    """A non-"ok" Qdrant status produces no log line at all and leaves the
    cache alone; the only observable difference from success is the silence."""
    seed_session(wired)
    wired._rec["upsert_result"] = False
    assert run_main(wired, {"session_id": "s1"}) is None
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""
    assert wired.cached_msg_count("s1") == -1


def test_main_appends_the_wiring_note_when_an_investigation_is_active(wired, paths,
                                                                     capsys):
    wired.ACTIVE_INV = "inv1"
    d = pathlib.Path(paths["loci"]) / "inv1"
    d.mkdir(parents=True)
    (d / "findings.jsonl").write_text(json.dumps(gap("f1", "wire me")) + "\n")
    seed_session(wired)
    with mock.patch.dict(os.environ, {"LOCI_MEMORY_DIR": paths["loci"]}):
        run_main(wired, {"session_id": "s1"})
    assert "| ⚠ UNRESOLVED WIRING OBLIGATIONS: 1" in capsys.readouterr().out


def test_wiring_payload_fields_reach_qdrant(wired, paths, capsys):
    """The unresolved-obligation fields are part of the point that is sent, not a
    mutation applied to the dict after qdrant_upsert() has serialised it."""
    wired.ACTIVE_INV = "inv1"
    d = pathlib.Path(paths["loci"]) / "inv1"
    d.mkdir(parents=True)
    (d / "findings.jsonl").write_text(json.dumps(gap("f1", "wire me")) + "\n")
    seed_session(wired)

    sent = []
    orig = wired.qdrant_upsert

    def spy(pid, vec, payload):
        sent.append(json.loads(json.dumps(payload)))   # snapshot at send time
        return orig(pid, vec, payload)

    wired.qdrant_upsert = spy
    with mock.patch.dict(os.environ, {"LOCI_MEMORY_DIR": paths["loci"]}):
        assert run_main(wired, {"session_id": "s1"}) is None

    assert len(sent) == 1
    assert sent[0]["unresolved_wiring_obligations"] == 1
    assert sent[0]["unresolved_wiring_obligation_samples"] == ["wire me"]
    assert sent[0]["session_id"] == "s1"
    assert "| ⚠ UNRESOLVED WIRING OBLIGATIONS: 1" in capsys.readouterr().out


@pytest.mark.parametrize("note_count, expected_tail", [
    (1, " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 1"),
    (0, ""),
])
def test_wiring_note_survives_a_cp1252_stdout(wired, paths, note_count, expected_tail):
    """Windows runs the hook with stdout on a pipe in the locale code page
    (cp1252), which cannot encode the warning sign; the sync line must still be
    written whole (as UTF-8), not die with UnicodeEncodeError after the upsert.
    The 0 case is the twin: the plain sync line is unchanged."""
    wired.ACTIVE_INV = "inv1"
    d = pathlib.Path(paths["loci"]) / "inv1"
    d.mkdir(parents=True)
    tags = ["wiring_obligation"] if note_count else ["other"]
    (d / "findings.jsonl").write_text(json.dumps(gap("f1", "wire me", tags=tags)) + "\n")
    seed_session(wired)
    raw = io.BytesIO()
    pipe = io.TextIOWrapper(raw, encoding="cp1252", write_through=True)
    with mock.patch.object(wired.sys, "stdout", pipe), \
         mock.patch.dict(os.environ, {"LOCI_MEMORY_DIR": paths["loci"]}):
        assert run_main(wired, {"session_id": "s1"}) is None
        pipe.flush()
    line = raw.getvalue().decode("utf-8").strip()
    assert line.startswith("[session_end_sync] synced s1 (2 msgs) in ")
    assert line.endswith("s" + expected_tail)
    assert wired.cached_msg_count("s1") == 2


def test_wiring_note_is_not_printed_when_the_upsert_fails(wired, paths, capsys):
    wired.ACTIVE_INV = "inv1"
    d = pathlib.Path(paths["loci"]) / "inv1"
    d.mkdir(parents=True)
    (d / "findings.jsonl").write_text(json.dumps(gap("f1", "wire me")) + "\n")
    seed_session(wired)
    wired._rec["upsert_result"] = False
    with mock.patch.dict(os.environ, {"LOCI_MEMORY_DIR": paths["loci"]}):
        run_main(wired, {"session_id": "s1"})
    assert capsys.readouterr().out == ""
    assert wired.cached_msg_count("s1") == -1


def test_main_skips_the_wiring_check_without_an_active_investigation(wired, capsys):
    assert wired.ACTIVE_INV == ""
    seed_session(wired)
    run_main(wired, {"session_id": "s1"})
    out = capsys.readouterr().out
    assert "UNRESOLVED" not in out
    assert "unresolved_wiring_obligations" not in wired._rec["upsert"][0]["payload"]


def test_main_wiring_check_failure_is_non_fatal_but_visible(wired, capsys):
    wired.ACTIVE_INV = "inv1"
    wired._check_wiring_obligations = mock.Mock(side_effect=RuntimeError("nope"))
    seed_session(wired)
    assert run_main(wired, {"session_id": "s1"}) is None
    cap = capsys.readouterr()
    assert "[session_end_sync] synced s1 (2 msgs)" in cap.out
    assert "| wiring-obligation check FAILED" in cap.out
    assert "nope" in cap.err


def test_main_reports_a_check_that_could_not_run(wired, capsys):
    """The unreadable-file path: the sync line must not read as a clean bill."""
    wired.ACTIVE_INV = "inv1"
    wired._check_wiring_obligations = mock.Mock(return_value=None)
    seed_session(wired)
    run_main(wired, {"session_id": "s1"})
    assert "| wiring-obligation check FAILED" in capsys.readouterr().out


def test_main_end_to_end_over_a_patched_urlopen(hook, capsys):
    """No function-level stubs: exercise ensure_collection + embed + upsert
    through the real request-building code."""
    seed_session(hook, n=1)

    def responder(req):
        url, method = req.full_url, req.get_method()
        if url.endswith("/v1/embeddings"):
            return Resp({"data": [{"embedding": [0.0, 1.0, 2.0, 3.0]}]})
        if url.endswith("/collections/loci_sessions") and method == "GET":
            raise http_error(404)
        if url.endswith("/collections/loci_sessions") and method == "PUT":
            return Resp({"result": True, "status": "ok"})
        if url.endswith("/points"):
            return Resp({"result": {}, "status": "ok"})
        raise AssertionError(f"unexpected {method} {url}")

    calls, p = patch_urlopen(hook, responder)
    try:
        assert run_main(hook, {"session_id": "s1"}) is None
    finally:
        p.stop()

    urls = [(c["method"], c["url"]) for c in calls]
    assert urls == [
        ("GET", "http://qdrant.invalid:6333/collections/loci_sessions"),
        ("PUT", "http://qdrant.invalid:6333/collections/loci_sessions"),
        ("POST", "http://ollama.invalid:11434/v1/embeddings"),
        ("PUT", "http://qdrant.invalid:6333/collections/loci_sessions/points"),
    ]
    assert calls[-1]["body"]["points"][0]["id"] == hook.stable_id("s1")
    assert calls[-1]["body"]["points"][0]["vector"] == {"dense": [0.0, 1.0, 2.0, 3.0]}
    assert hook.cached_msg_count("s1") == 1
    assert "[session_end_sync] synced s1 (1 msgs)" in capsys.readouterr().out


def test_main_survives_a_missing_state_db_entirely(wired, capsys):
    assert not os.path.exists(wired.STATE_DB)
    assert run_main(wired, {"session_id": "s1"}) == 0
    assert capsys.readouterr().out == ""


def test_main_ignores_extra_stdin_keys_and_bad_json(wired):
    assert run_main(wired, "garbage not json") == 0
    assert run_main(wired, {"sessionId": "s1"}) == 0     # camelCase is not read


# ---------------------------------------------------------------------------
# _embeddings_url
# The Hermes profile sets MNEMOSYNE_EMBEDDING_API_URL, not OLLAMA_BASE_URL.
# ---------------------------------------------------------------------------

def test_embeddings_url_from_bare_ollama_host():
    mod = load_hook({"OLLAMA_BASE_URL": "http://h:11434"})
    assert mod.OLLAMA == "http://h:11434/v1/embeddings"


def test_embeddings_url_falls_back_to_mnemosyne_var():
    mod = load_hook({"OLLAMA_BASE_URL": None,
                     "MNEMOSYNE_EMBEDDING_API_URL": "http://h:11434/v1"})
    assert mod.OLLAMA == "http://h:11434/v1/embeddings"


@pytest.mark.parametrize("env,expected", [
    ({"OLLAMA_BASE_URL": "http://a:1/",
      "MNEMOSYNE_EMBEDDING_API_URL": "http://b:2/v1/"}, "http://b:2/v1/embeddings"),
    ({"OLLAMA_BASE_URL": "http://a:1/"}, "http://a:1/v1/embeddings"),
    ({"OLLAMA_BASE_URL": None,
      "MNEMOSYNE_EMBEDDING_API_URL": "http://b:2/v1"}, "http://b:2/v1/embeddings"),
])
def test_sync_embeds_on_the_server_the_grounding_hook_searches_with(env, expected):
    """Vectors written here are searched with vectors from pre_llm_grounding.py."""
    sync = load_hook(env)
    with mock.patch.object(sys.modules[__name__], "HOOK_PATH",
                           HOOK_PATH.with_name("pre_llm_grounding.py")):
        grounding = load_hook(env)
    assert sync.OLLAMA == expected
    assert grounding.OLLAMA_URL + "/embeddings" == expected


def test_embeddings_url_none_when_neither_set():
    mod = load_hook({"OLLAMA_BASE_URL": None})
    assert mod.OLLAMA is None


# ---------------------------------------------------------------------------
# transcript_session_content
# A Claude Code session id never resolves in Hermes' STATE_DB; transcript_path does.
# ---------------------------------------------------------------------------

def _write_transcript(tmp_path, records):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return str(p)


def _msg(kind, text, ts="2026-08-26T12:00:00Z", model=None):
    if kind == "user":
        body = {"role": "user", "content": text}
    else:
        body = {"role": "assistant", "content": [{"type": "text", "text": text}]}
        if model:
            body["model"] = model
    return {"type": kind, "timestamp": ts, "message": body}


def test_transcript_content_builds_a_session(hook, tmp_path):
    path = _write_transcript(tmp_path, [
        {"type": "ai-title", "aiTitle": "Public Loci code"},
        _msg("user", "a" * 40, ts="2026-08-24T17:40:37.466Z"),
        _msg("assistant", "b" * 40, model="claude-opus-5"),
    ])
    got = hook.transcript_session_content(path, "sess-uuid")
    assert got["title"] == "Public Loci code"
    assert got["model"] == "claude-opus-5"
    assert got["source"] == "claude-code"
    assert got["started_at"] == "2026-08-24T17:40:37.466Z"
    assert got["msg_count"] == 2
    assert "USER: " + "a" * 40 in got["content"]
    assert "ASSISTANT: " + "b" * 40 in got["content"]


def test_transcript_content_extracts_only_text_blocks(hook, tmp_path):
    rec = {"type": "assistant", "timestamp": "t", "message": {
        "role": "assistant", "model": "m", "content": [
            {"type": "thinking", "thinking": "hidden reasoning here padded out"},
            {"type": "text", "text": "visible answer padded out to pass length"},
            {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
        ]}}
    got = hook.transcript_session_content(_write_transcript(tmp_path, [rec]), "s")
    assert "visible answer" in got["content"]
    assert "hidden reasoning" not in got["content"]
    assert "tool_use" not in got["content"]


def test_transcript_content_skips_unparseable_lines(hook, tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("{not json\n" + json.dumps(_msg("user", "c" * 40)) + "\n\n")
    got = hook.transcript_session_content(str(p), "s")
    assert got["msg_count"] == 1


def test_transcript_content_caps_at_max_chars(hook, tmp_path):
    hook.MAX_CHARS = 200
    records = [_msg("user", str(i) * 120) for i in range(40)]
    got = hook.transcript_session_content(_write_transcript(tmp_path, records), "s")
    assert got["msg_count"] == 40
    assert len(got["content"]) <= 200
    # The tail is what gets embedded, so the newest message must be present.
    assert "39" in got["content"]


def test_transcript_content_none_for_missing_or_empty(hook, tmp_path):
    assert hook.transcript_session_content("", "s") is None
    assert hook.transcript_session_content(str(tmp_path / "nope.jsonl"), "s") is None
    assert hook.transcript_session_content(_write_transcript(tmp_path, []), "s") is None
    # Records with no usable text are not a session.
    short = _write_transcript(tmp_path, [_msg("user", "hi")])
    assert hook.transcript_session_content(short, "s") is None


# ---------------------------------------------------------------------------
# main() over a Claude Code Stop payload
# The session id is a Claude Code uuid that state.db has never heard of; the
# transcript is the only record, and it is what must be synced.
# ---------------------------------------------------------------------------

def test_main_syncs_a_claude_code_session_from_its_transcript(wired, tmp_path, capsys):
    make_db(wired.STATE_DB, session={"id": "some-hermes-session"},
            messages=[{"session_id": "some-hermes-session", "role": "user",
                       "content": "hermes-only message " + "h" * 30, "ts": 1}])
    sid = "2f0c7c3e-cc-uuid-session"
    path = _write_transcript(tmp_path, [
        {"type": "ai-title", "aiTitle": "Fix the hooks"},
        _msg("user", "please look at the hooks " + "u" * 30, ts="2026-09-24T10:00:00Z"),
        _msg("assistant", "the hooks were reviewed " + "a" * 30, model="claude-opus-5-5"),
        _msg("user", "ok"),     # too short to count
    ])
    assert run_main(wired, {"session_id": sid, "transcript_path": path}) is None

    assert wired._rec["embed"] == [
        "USER: please look at the hooks " + "u" * 30
        + "\n\nASSISTANT: the hooks were reviewed " + "a" * 30]
    (up,) = wired._rec["upsert"]
    assert up["id"] == wired.stable_id(sid)
    p = up["payload"]
    assert (p["session_id"], p["title"], p["source"], p["model"], p["msg_count"],
            p["started_at"]) == (sid, "Fix the hooks", "claude-code", "claude-opus-5-5", 2,
                                 "2026-09-24T10:00:00Z")
    assert "hermes-only" not in p["content_preview"]
    assert wired.cached_msg_count(sid) == 2
    assert capsys.readouterr().out.startswith(
        f"[session_end_sync] synced {sid[:20]} (2 msgs) in ")


def test_main_prefers_state_db_over_the_transcript(wired, tmp_path):
    seed_session(wired, n=1)
    path = _write_transcript(tmp_path, [_msg("user", "transcript text " + "t" * 30)])
    run_main(wired, {"session_id": "s1", "transcript_path": path})
    (up,) = wired._rec["upsert"]
    assert up["payload"]["source"] == "web"
    assert "transcript text" not in wired._rec["embed"][0]


def test_main_exits_zero_when_neither_state_db_nor_transcript_has_the_session(wired, tmp_path):
    make_db(wired.STATE_DB)
    assert run_main(wired, {"session_id": "cc-uuid",
                            "transcript_path": str(tmp_path / "missing.jsonl")}) == 0
    assert wired._rec["embed"] == [] and wired._rec["upsert"] == []
    assert wired._rec["ensure"] == 0


# ---------------------------------------------------------------------------
# review 3: decode rows the way the deployed server does (orjson)
# ---------------------------------------------------------------------------

# Rows orjson rejects and stdlib json.loads accepts. The server parses with
# orjson, so none of them is an obligation; the hook must agree with or
# without orjson installed (WSL's python3 has none).
ORJSON_REJECTS = {
    "nan": '{"id": "x", "text": "nan", "record_type": "gap", "tags": ["wiring_obligation"], "v": NaN}',
    "infinity": '{"id": "x", "text": "inf", "record_type": "gap", "tags": ["wiring_obligation"], "v": Infinity}',
    "minus_infinity": '{"id": "x", "text": "-inf", "record_type": "gap", "tags": ["wiring_obligation"], "v": -Infinity}',
    "float_overflow": '{"id": "x", "text": "big", "record_type": "gap", "tags": ["wiring_obligation"], "v": 1e400}',
    "minus_float_overflow": '{"id": "x", "text": "-big", "record_type": "gap", "tags": ["wiring_obligation"], "v": -1e400}',
    # orjson reads an integer literal past 64 bits as a double: 2e308 is inf.
    "int_overflow": '{"id": "x", "text": "int", "record_type": "gap", "tags": ["wiring_obligation"], "v": 2' + "0" * 308 + '}',
    "minus_int_overflow": '{"id": "x", "text": "-int", "record_type": "gap", "tags": ["wiring_obligation"], "v": -2' + "0" * 308 + '}',
    "lone_surrogate_upper_escape": '{"id": "x", "text": "upper \\uD800", "record_type": "gap", "tags": ["wiring_obligation"]}',
    "lone_surrogate_value": '{"id": "x", "text": "lone \\ud800", "record_type": "gap", "tags": ["wiring_obligation"]}',
    "lone_surrogate_key": '{"id": "x", "text": "key", "record_type": "gap", "tags": ["wiring_obligation"], "\\udc00": 1}',
    "lone_surrogate_in_list": '{"id": "x", "text": "tag", "record_type": "gap", "tags": ["wiring_obligation", "\\ud83d"]}',
}


@pytest.mark.parametrize("name", sorted(ORJSON_REJECTS))
def test_strict_json_loads_rejects_what_orjson_rejects(hook, name):
    why = "lone surrogate" if "surrogate" in name else "non-finite number"
    with pytest.raises(ValueError, match=why):
        hook._strict_json_loads(ORJSON_REJECTS[name])


@pytest.mark.parametrize("text, expected", [
    ('{"v": 1.5e300}', {"v": 1.5e300}),
    ('{"v": -0.0, "n": 0}', {"v": -0.0, "n": 0}),
    ('{"t": "pair \\ud83d\\ude00"}', {"t": "pair \U0001F600"}),
    ('{"\\u00e9": ["\\u2028", "ok"]}', {"\u00e9": ["\u2028", "ok"]}),
    ('[1, "two", null]', [1, "two", None]),
    ('{"v": 17976931348623157' + "0" * 292 + '}', {"v": 17976931348623157 * 10 ** 292}),
    ('{"v": -1' + "0" * 308 + '}', {"v": -(10 ** 308)}),
    ('{"t": "\\uDBFF\\uDFFF"}', {"t": "\U0010ffff"}),
])
def test_strict_json_loads_accepts_finite_numbers_and_paired_surrogates(hook, text, expected):
    """Twin: finite floats, a valid surrogate pair and nested strings parse."""
    assert hook._strict_json_loads(text) == expected


def test_strict_json_loads_rejects_a_raw_lone_surrogate(hook):
    """A str holding an unescaped surrogate (only possible in a caller's str,
    not in a file decoded with errors="replace") is rejected as orjson does."""
    with pytest.raises(ValueError, match="lone surrogate"):
        hook._strict_json_loads('{"t": "raw \ud800", "u": "\u00e9"}')


def test_strict_json_loads_accepts_raw_non_bmp_text(hook):
    """Twin: raw non-ASCII and non-BMP characters parse."""
    assert hook._strict_json_loads('{"t": "raw \U0001F600", "u": "\u00e9"}') == {
        "t": "raw \U0001F600", "u": "\u00e9"}


@pytest.mark.parametrize("loader", ["default", "stdlib"])
@pytest.mark.parametrize("name", sorted(ORJSON_REJECTS))
def test_wiring_skips_a_row_orjson_cannot_parse(inv_env, monkeypatch, name, loader):
    if loader == "stdlib":
        monkeypatch.setattr(inv_env, "_findings_loads", inv_env._strict_json_loads)
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    d.mkdir(parents=True)
    rows = [json.dumps(gap("ok", "kept")), ORJSON_REJECTS[name]]
    (d / "findings.jsonl").write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 1"
    assert payload["unresolved_wiring_obligation_samples"] == ["kept"]


@pytest.mark.parametrize("loader", ["default", "stdlib"])
def test_wiring_counts_a_row_with_finite_numbers_and_a_surrogate_pair(inv_env, monkeypatch, loader):
    """Twin: the same rows made valid are both counted."""
    if loader == "stdlib":
        monkeypatch.setattr(inv_env, "_findings_loads", inv_env._strict_json_loads)
    d = pathlib.Path(inv_env.os.environ["LOCI_MEMORY_DIR"]) / "inv1"
    d.mkdir(parents=True)
    rows = [json.dumps(gap("ok", "kept")),
            '{"id": "y", "text": "pair \\ud83d\\ude00", "record_type": "gap", '
            '"tags": ["wiring_obligation"], "v": 1e300}']
    (d / "findings.jsonl").write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    payload = {}
    assert inv_env._check_wiring_obligations("inv1", payload) == " | \u26a0 UNRESOLVED WIRING OBLIGATIONS: 2"
    assert payload["unresolved_wiring_obligation_samples"] == ["pair \U0001F600", "kept"]


def test_findings_loads_is_orjson_when_importable(hook):
    try:
        import orjson
    except ImportError:
        assert hook._findings_loads is hook._strict_json_loads
    else:
        assert hook._findings_loads is orjson.loads


# ---------------------------------------------------------------------------
# finding tags the assistant named (HOOK_BLOCK_TAGS)
# ---------------------------------------------------------------------------

SESSION = "s-1"
SESSION_HASH = "6a840baf5d8c3ff2"  # sha256(b"s-1")[:16]
FINDING = "5c9cdbd5-1111-4222-8333-444455556666"
OTHER_FINDING = "a1b2c3d4-9999-4888-8777-666655554444"
T0 = "2026-12-26T10:00:00+00:00"
GROUNDING_PATH = HOOK_PATH.parent / "pre_llm_grounding.py"


@pytest.fixture
def tagged(tmp_path):
    """The hook with tags on, its memory dir beside a fresh instrumentation dir."""
    env = {"HOOK_BLOCK_TAGS": "1", "LOCI_MEMORY_DIR": str(tmp_path / "memory-sessions"),
           "LOCI_STATE_DB": str(tmp_path / "state.db"),
           "LOCI_SYNC_CACHE": str(tmp_path / "synccache")}
    (tmp_path / "instrumentation").mkdir()
    return load_hook(env), tmp_path, env


def _injection(event_id, ids, ts=T0, session=SESSION_HASH, **over):
    row = {"schema": 1, "ts": ts, "event": "turn_end", "event_id": event_id, "session": session,
           "observer": True, "block_format": 2,
           "candidates": [{"c": "loci_memory", "id": i, "sel": True} for i in ids]}
    row.update(over)
    return row


def _write_jsonl(path, rows, mode="a"):
    with open(path, mode, encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


def _says(text, ts="2026-12-26T10:00:05Z", **over):
    return {"type": "assistant", "timestamp": ts,
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}, **over}


def _calls_tool(tool_input, ts="2026-12-26T10:00:05Z"):
    return {"type": "assistant", "timestamp": ts, "message": {"role": "assistant", "content": [
        {"type": "tool_use", "name": "Bash", "input": tool_input}]}}


def _log(tmp_path):
    return tmp_path / "instrumentation" / "memory_use_hook.jsonl"


def _referenced(tmp_path):
    rows = [json.loads(ln) for ln in _log(tmp_path).read_text("utf-8").splitlines()]
    return [r for r in rows if r["event"] == "referenced"]


def _brief(rows):
    return [(r["session"], r["id"], r["event_id"], r["where"]) for r in rows]


@pytest.mark.parametrize("record,where", [
    (_says("Per f:5c9cdbd5 the loader reads two files."), "assistant_text"),
    (_calls_tool({"command": "grep f:5c9cdbd5 notes"}), "tool_input"),
    (_calls_tool({"claims": [{"text": "see (f:5c9cdbd5)"}]}), "tool_input"),
    ({"type": "assistant", "message": {"content": "f:5c9cdbd5\nholds"}}, "assistant_text"),
    ({"type": "user", "timestamp": T0, "message": {"role": "user", "content": "f:5c9cdbd5?"}},
     None),
    ({"type": "user", "message": {"content": [
        {"type": "tool_result", "content": "[loci-memory|0.90|f:5c9cdbd5] x"}]}}, None),
    (_says("f:5c9cdbd5", isSidechain=True), None),
    (_says("ref:5c9cdbd5 and f:5c9cdbd5ab and if:5c9cdbd5"), None),
    ({"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "f:5c9cdbd5"}]}}, None),
])
def test_only_assistant_text_and_tool_inputs_count(tagged, record, where):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING, OTHER_FINDING])])
    _write_jsonl(transcript, [record])
    assert mod.record_references(SESSION, str(transcript)) == (0 if where is None else 1)
    assert _brief(_referenced(tmp_path)) == (
        [] if where is None else [(SESSION_HASH, FINDING, "e1", where)])


def test_the_row_has_exactly_these_fields(tagged):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    mod.record_references(SESSION, str(transcript))
    [row] = _referenced(tmp_path)
    ts = row.pop("ts")
    assert ts.endswith("+00:00") and len(ts) == 32
    assert row == {"event": "referenced", "session": SESSION_HASH, "id": FINDING,
                   "event_id": "e1", "where": "assistant_text"}


def test_a_second_stop_adds_nothing_and_new_bytes_are_scanned_once(tagged):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING, OTHER_FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    assert mod.record_references(SESSION, str(transcript)) == 1
    offset_file = tmp_path / "instrumentation" / "stop_offsets" / SESSION_HASH
    assert json.loads(offset_file.read_text("utf-8")) == {
        "offset": transcript.stat().st_size, "seen": [f"{FINDING} e1"]}
    assert mod.record_references(SESSION, str(transcript)) == 0

    # The same tag again is the same (session, id, event_id); the other one is new.
    _write_jsonl(transcript, [_says("f:5c9cdbd5 again, and f:a1b2c3d4")])
    assert mod.record_references(SESSION, str(transcript)) == 1
    assert [(r["id"], r["event_id"]) for r in _referenced(tmp_path)] == [
        (FINDING, "e1"), (OTHER_FINDING, "e1")]

    # A later injection of the first one is a new key.
    _write_jsonl(_log(tmp_path), [_injection("e2", [FINDING], ts="2026-12-26T11:00:00+00:00")])
    _write_jsonl(transcript, [_says("f:5c9cdbd5", ts="2026-12-26T11:00:09Z")])
    assert mod.record_references(SESSION, str(transcript)) == 1
    assert _referenced(tmp_path)[-1]["event_id"] == "e2"


def test_the_referenced_row_waits_for_the_log_lock(tagged, monkeypatch):
    mod, tmp_path, _ = tagged
    monkeypatch.setattr(mod.log_lock, "LOG_LOCK_WAIT_S", 30.0)
    monkeypatch.setattr(mod.log_lock, "LOG_LOCK_STALE_S", 30.0)
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    lock = _log(tmp_path).with_name("memory_use_hook.jsonl.excl")
    lock.touch()
    waiting = threading.Event()     # set once the writer has found the lock held

    def sleep(seconds):
        waiting.set()
        time.sleep(seconds)

    monkeypatch.setattr(mod.log_lock, "time",
                        types.SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    added = []
    writer = threading.Thread(
        target=lambda: added.append(mod.record_references(SESSION, str(transcript))))
    writer.start()
    assert waiting.wait(10)
    assert _referenced(tmp_path) == []
    lock.unlink()
    writer.join(10)
    assert added == [1]
    assert _brief(_referenced(tmp_path)) == [(SESSION_HASH, FINDING, "e1", "assistant_text")]
    assert not lock.exists()


def test_already_scanned_bytes_are_not_read_again(tagged):
    """An injection logged after a mention was scanned does not revive that mention."""
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(transcript, [_says("f:5c9cdbd5", ts=None)])
    _log(tmp_path).write_text("", encoding="utf-8")
    assert mod.record_references(SESSION, str(transcript)) == 0
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    assert mod.record_references(SESSION, str(transcript)) == 0
    _write_jsonl(transcript, [_says("f:5c9cdbd5", ts=None)])
    assert mod.record_references(SESSION, str(transcript)) == 1


def test_a_line_still_being_written_waits_for_the_next_stop(tagged):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    line = json.dumps(_says("f:5c9cdbd5")) + "\n"
    transcript.write_bytes(line[:40].encode())
    assert mod.record_references(SESSION, str(transcript)) == 0
    transcript.write_bytes(line.encode())
    assert mod.record_references(SESSION, str(transcript)) == 1


def test_a_tag_credits_the_latest_injection_before_the_message(tagged):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [
        _injection("e-old", [FINDING], ts="2026-12-26T09:00:00+00:00"),
        _injection("e-mid", [FINDING], ts="2026-12-26T10:00:00+00:00"),
        _injection("e-later", [FINDING], ts="2026-12-26T12:00:00+00:00")])
    _write_jsonl(transcript, [_says("f:5c9cdbd5", ts="2026-12-26T10:30:00Z")])
    mod.record_references(SESSION, str(transcript))
    assert [r["event_id"] for r in _referenced(tmp_path)] == ["e-mid"]


@pytest.mark.parametrize("over", [
    {"session": "0" * 16}, {"observer": False}, {"block_format": 1},
    {"candidates": [{"c": "loci_memory", "id": FINDING, "sel": False}]},
])
def test_only_tagged_lines_this_session_was_shown_can_be_named(tagged, over):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING], **over)])
    assert mod.record_references(SESSION, str(transcript)) == 0
    # Twin: the same transcript bytes against a row that does qualify.
    (tmp_path / "instrumentation" / "stop_offsets" / SESSION_HASH).unlink()
    _write_jsonl(_log(tmp_path), [_injection("e2", [FINDING])])
    assert mod.record_references(SESSION, str(transcript)) == 1


def test_rotated_logs_are_read_too(tagged):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path).with_name("memory_use_hook.jsonl.2"), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    assert mod.record_references(SESSION, str(transcript)) == 1


@pytest.mark.parametrize("env,recorded", [
    ({}, 1), ({"HOOK_BLOCK_TAGS": "0"}, 0), ({"HOOK_USE_LOG": "0"}, 0),
    ({"LOCI_MEMORY_DIR": ""}, 0),
])
def test_references_need_tags_the_log_and_the_memory_dir(tagged, env, recorded):
    _, tmp_path, base = tagged
    mod = load_hook({**base, **env})
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    assert mod.record_references(SESSION, str(transcript)) == recorded
    assert (tmp_path / "instrumentation" / "stop_offsets").exists() is bool(recorded)


def test_a_failed_write_keeps_the_offset_so_the_next_stop_retries(tagged, monkeypatch):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("f:5c9cdbd5")])
    attempts = []

    def full_disk(fd, data):
        attempts.append(data)
        raise OSError("no space")

    with monkeypatch.context() as patch:
        patch.setattr(mod.os, "write", full_disk)
        with pytest.raises(OSError, match="no space"):
            mod.record_references(SESSION, str(transcript))
    assert len(attempts) == 1
    assert not (tmp_path / "instrumentation" / "stop_offsets" / SESSION_HASH).exists()
    assert mod.record_references(SESSION, str(transcript)) == 1


def test_main_records_the_tag_before_the_unchanged_session_exit(tagged):
    """A turn that names the tag only in a tool call adds no message, so it must be
    scanned before the msg_count fast path leaves."""
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(_log(tmp_path), [_injection("e1", [FINDING])])
    _write_jsonl(transcript, [_says("a long enough earlier answer without any tag"),
                              _calls_tool({"command": "show f:5c9cdbd5"})])
    mod.write_cache(SESSION, 1)
    calls, patcher = patch_urlopen(mod, OSError("must not be reached"))
    try:
        code = run_main(mod, {"session_id": SESSION, "transcript_path": str(transcript)})
    finally:
        patcher.stop()
    assert (code, calls) == (0, [])
    assert _brief(_referenced(tmp_path)) == [(SESSION_HASH, FINDING, "e1", "tool_input")]


def test_a_broken_reference_scan_still_syncs_the_session(tagged, capsys):
    mod, tmp_path, _ = tagged
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(transcript, [_says("an answer long enough to be synced, f:5c9cdbd5")])
    (tmp_path / "instrumentation" / "stop_offsets").write_text("not a directory")
    calls, patcher = patch_urlopen(mod, lambda req: Resp(
        {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}], "status": "ok"}))
    try:
        run_main(mod, {"session_id": SESSION, "transcript_path": str(transcript)})
    finally:
        patcher.stop()
    assert [c["method"] for c in calls if c["url"].endswith("/points")] == ["PUT"]
    assert "[session_end_sync] tag references skipped: FileExistsError" in capsys.readouterr().err


def test_the_grounding_hooks_own_rows_are_what_the_scan_reads(tagged):
    """End to end over the two real hooks: inject a tagged line, then name it."""
    mod, tmp_path, env = tagged
    spec = importlib.util.spec_from_file_location("_grounding_for_tags", GROUNDING_PATH)
    grounding = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, {**BASE_ENV, **env}, clear=True), \
            mock.patch("tempfile.tempdir", str(tmp_path)):
        spec.loader.exec_module(grounding)
        grounding._embed = lambda text: [0.1]
        grounding._load_rules_summary = lambda: ""
        point = {"id": FINDING, "score": 0.9,
                 "payload": {"text": "the loader reads two files", "numeric_confidence": 0.9}}

        def respond(req, timeout=None):
            memory = req.full_url.split("/")[-3] == "loci_memory"
            return Resp({"result": [point] if memory else []})

        out = io.StringIO()
        stdin = io.StringIO(json.dumps({"hook_event_name": "UserPromptSubmit",
                                        "prompt": "loader", "session_id": SESSION}))
        with mock.patch.object(grounding.urllib.request, "urlopen", respond), \
                mock.patch.object(grounding.sys, "stdin", stdin), \
                mock.patch.object(grounding.sys, "stdout", out):
            grounding.main()
    assert "[loci-memory|0.90|f:5c9cdbd5] the loader reads two files" in out.getvalue()
    injected = json.loads(_log(tmp_path).read_text("utf-8").splitlines()[-1])
    transcript = tmp_path / "t.jsonl"
    _write_jsonl(transcript, [_says("Going by f:5c9cdbd5, yes.", ts="2099-01-01T00:00:00Z")])
    assert mod.record_references(SESSION, str(transcript)) == 1
    assert _brief(_referenced(tmp_path)) == [
        (SESSION_HASH, FINDING, injected["event_id"], "assistant_text")]
