"""Characterization tests for scripts/hooks/pre_llm_grounding.py.

This hook runs before *every* LLM call in a Claude Code session, so its
contract is mostly about what it emits on stdout and when it silently
gets out of the way. These tests pin that behaviour so a refactor can be
checked against them. They once also pinned bugs as-is; those now assert
the correct behaviour (AGENTS.md rule 8: never pin a known bug).

No network, no Qdrant, no Ollama: every outbound call goes through
urllib.request.urlopen, which is patched, or through a module-level
function that is patched.

The module does a lot of work at import time (reads ~/.hermes/.env,
derives ~20 constants from the environment, side-loads
scripts/spreading_activation.py). So tests load a *fresh* copy of the
module under a fully controlled environment via the `hook` fixture, and
tests that care about constant derivation call load_hook() themselves.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import pathlib
import builtins
import hashlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import time
import types
from datetime import datetime, timedelta, timezone
from unittest import mock

import pytest

HOOK_PATH = pathlib.Path(__file__).resolve().parent.parent / "pre_llm_grounding.py"

# HOME points at a nonexistent directory so .env loading and ~/.hermes defaults stay inert.
BASE_ENV = {
    "HOME": "/nonexistent-home-for-pre-llm-grounding-tests",
    "HERMES_HOME": "/nonexistent-home-for-pre-llm-grounding-tests/.hermes",
    "QDRANT_URL": "http://qdrant.invalid:6333",
    "QDRANT_API_KEY": "test-key",
    "OLLAMA_BASE_URL": "http://ollama.invalid:11434",
}


def load_hook(env: dict | None = None):
    """Exec a fresh copy of the hook under a controlled environment."""
    e = dict(BASE_ENV)
    e.update(env or {})
    with mock.patch.dict(os.environ, e, clear=True):
        spec = importlib.util.spec_from_file_location("_pre_llm_grounding_uut", HOOK_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def hook():
    """Fresh module per test -- tests mutate module globals freely."""
    return load_hook()


@pytest.fixture(autouse=True)
def own_temp_dir(monkeypatch, tmp_path):
    """The hook keeps its recently-injected cache in the temp dir: one per test."""
    d = tmp_path / "tmpdir"
    d.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(d))
    return d


def write_list(tmp_path, ids=None, texts=(), age_h=1.0):
    """A revoked.json built ``age_h`` hours ago; returns the memory dir that leads to it."""
    hook_mod = load_hook()
    memory = tmp_path / "loci" / "memory-sessions"
    out = tmp_path / "loci" / "instrumentation" / "revoked.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    memory.mkdir(parents=True, exist_ok=True)
    built = datetime.now(timezone.utc) - timedelta(hours=age_h)
    out.write_text(json.dumps({
        "schema": 1, "built_ts": built.isoformat(), "ids": ids or {},
        "text_hashes": [hook_mod.revocation.text_hash(t) for t in texts],
        "counts": {"retracted": 0, "superseded": 0}, "skipped": []}), encoding="utf-8")
    return memory


def use_fresh_list(hook, tmp_path):
    """An empty, current revocation list, so id-less hits render normally."""
    hook.REVOCATION_LIST_PATH = hook.revocation.list_path(str(write_list(tmp_path)))


class Resp:
    """Minimal stand-in for the object urlopen returns."""

    def __init__(self, obj=None, raw=None):
        self._raw = raw if raw is not None else json.dumps(obj).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass


class _Calls(list):
    """A list that also knows how to stop the patcher that fills it."""

    stop = staticmethod(lambda: None)


def fake_urlopen(hook, responder):
    """Patch urllib's urlopen; returns a call recorder with a .stop()."""
    calls = _Calls()

    def _open(req, timeout=None):
        calls.append({"req": req, "timeout": timeout,
                      "url": req.full_url,
                      "body": json.loads(req.data.decode()) if req.data else None,
                      "headers": dict(req.header_items())})
        out = responder(req) if callable(responder) else responder
        if isinstance(out, Exception):
            raise out
        return out

    patcher = mock.patch.object(hook.urllib.request, "urlopen", _open)
    patcher.start()
    calls.stop = patcher.stop
    return calls


def run_main(hook, payload, env=None):
    """Drive main() with a JSON payload on stdin. Returns (exit_code|None, stdout)."""
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    out = io.StringIO()
    code = None
    with mock.patch.object(hook.sys, "stdin", io.StringIO(raw)), \
            mock.patch.object(hook.sys, "stdout", out), \
            mock.patch.dict(os.environ, env or {}):
        try:
            hook.main()
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


def context_of(stdout: str) -> str:
    """main() emits exactly one JSON object: Claude Code's hookSpecificOutput.additionalContext for a Claude
    Code event (UserPromptSubmit, SubagentStart), or the legacy Hermes {"context": ...} for pre_llm_call."""
    obj = json.loads(stdout)
    if "hookSpecificOutput" in obj:
        assert list(obj) == ["hookSpecificOutput"]
        hso = obj["hookSpecificOutput"]
        assert set(hso) == {"hookEventName", "additionalContext"}
        return hso["additionalContext"]
    assert list(obj) == ["context"]
    return obj["context"]


# ---------------------------------------------------------------------------
# import-time environment handling
# ---------------------------------------------------------------------------

def test_constants_default_when_env_absent():
    h = load_hook({"OLLAMA_BASE_URL": "", "QDRANT_URL": ""})
    assert h.QDRANT_URL == ""
    # OLLAMA_URL is None (not "") when the base is unset/empty -- _embed keys off it.
    assert h.OLLAMA_URL is None
    assert h.EMBED_MODEL == "nomic-embed-text"
    assert (h.RECALL_TOP_K, h.MIN_IMPORTANCE, h.MIN_SCORE) == (3, 0.2, 0.55)
    assert (h.MAX_CONTENT_CHARS, h.RULES_MAX_CHARS) == (200, 1200)
    assert (h.EMBED_TIMEOUT, h.QDRANT_TIMEOUT, h.WORKERS) == (3.0, 2.0, 8)
    assert (h.RANKER_W_RELEVANCE, h.RANKER_W_RECENCY,
            h.RANKER_W_TRUST, h.RANKER_W_TYPE) == (0.50, 0.20, 0.15, 0.15)
    assert h.RECENCY_HALFLIFE_DAYS == 7 and h.MMR_LAMBDA == 0.75
    assert (h.PHERO_BETA, h.PHERO_HALFLIFE_H,
            h.PHERO_DEPOSIT, h.PHERO_EPSILON) == (0.0, 24.0, 0.0, 0.05)
    assert (h.FALLBACK_TIMEOUT, h.RECENT_TTL_S, h.INJECT_MODE) == (3.0, 1800.0, "advisory")
    assert h.REVOCATION_FILTER is True
    assert h.EXCLUDE_SOURCES == ["reflection_loop_tick", "litellm"]
    assert h.EXCLUDE_SOURCES_MNEMOSYNE == ["loci-mcp"]
    assert h.REVOCATION_LIST_PATH is None
    assert h.SA_ENABLED is True and h.SA_TIMEOUT_MS == 25.0


def test_ollama_url_gets_v1_suffix():
    h = load_hook({"OLLAMA_BASE_URL": "http://o:11434"})
    assert h.OLLAMA_URL == "http://o:11434/v1"


def test_mnemosyne_embedding_api_url_wins_over_ollama_base():
    h = load_hook({
        "OLLAMA_BASE_URL": "http://wrong:11434",
        "MNEMOSYNE_EMBEDDING_API_URL": "http://right:11440/v1",
    })
    assert h.OLLAMA_URL == "http://right:11440/v1"


def test_sa_enabled_false_words():
    for word in ("false", "FALSE", "0", "no"):
        assert load_hook({"HOOK_SA_ENABLED": word}).SA_ENABLED is False
    # anything else is truthy, including "off"
    assert load_hook({"HOOK_SA_ENABLED": "off"}).SA_ENABLED is True


def test_collections_base_set_and_field_mapping():
    h = load_hook({"GROUNDING_EXTRA_COLLECTIONS": ""})
    assert h.COLLECTIONS == [
        ("mnemosyne", "content", "importance", True),
        ("loci_sessions", "content_preview", None, True),
        ("loci_memory", "text", "numeric_confidence", True),
    ]


def test_collections_extra_names_are_stripped_and_mapped():
    h = load_hook({"GROUNDING_EXTRA_COLLECTIONS":
                   " ecc_skills , agent_core_chunks ,, brand_new_col "})
    assert h.COLLECTIONS[3:] == [
        ("ecc_skills", "content_preview", None, True),
        ("agent_core_chunks", "text", None, False),   # note: unnamed vector
        ("brand_new_col", "text", None, True),        # unknown -> default fields
    ]


def test_grounding_extra_collections_does_not_inherit_extra_rag_collections():
    """.env.example claimed a fallback that does not exist."""
    h = load_hook({"EXTRA_RAG_COLLECTIONS": "my_codebase,my_docs"})
    assert [c[0] for c in h.COLLECTIONS] == ["mnemosyne", "loci_sessions", "loci_memory"]


def test_env_file_is_loaded_with_setdefault_semantics(tmp_path):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    (home / ".hermes" / ".env").write_text(
        "# a comment\n"
        "\n"
        "no_equals_here\n"
        "QDRANT_URL=http://from-file:6333\n"
        "  MNEMOSYNE_EMBEDDING_MODEL = spaced-model  \n"
        "HOOK_RECALL_TOP_K=9\n"
    )
    h = load_hook({"HOME": str(home), "HERMES_HOME": str(home / ".hermes"),
                   "QDRANT_URL": "http://from-real-env:6333"})
    # real env wins (setdefault), file fills the gaps, whitespace is stripped
    assert h.QDRANT_URL == "http://from-real-env:6333"
    assert h.EMBED_MODEL == "spaced-model"
    assert h.RECALL_TOP_K == 9


def test_hermes_profile_selects_a_profile_subdirectory(tmp_path):
    home = tmp_path / "home"
    prof = home / ".hermes" / "profiles" / "p1"
    prof.mkdir(parents=True)
    (prof / ".env").write_text("HOOK_RECALL_MIN_SCORE=0.91\n")
    h = load_hook({"HOME": str(home), "HERMES_HOME": str(home / ".hermes"),
                   "HERMES_PROFILE": "p1"})
    assert h.MIN_SCORE == 0.91
    # RULES_DIR defaults under the profile dir too
    assert h.RULES_DIR == str(prof / "rules")


# ---------------------------------------------------------------------------
# env files and backends.toml
#
# Resolution happens at import and goes through mcp/backends.py, which fixes its config
# path at its own import. Each case therefore runs the hook in a fresh interpreter, so
# it cannot see, or leave behind, another test's sys.modules, sys.path or environment.
# ---------------------------------------------------------------------------

_DRIVER = r'''
import importlib.util, json, os, socket, sys, types

connects, dotenv_calls = [], []

def refuse(address, *args, **kwargs):
    connects.append(list(address[:2]))
    raise ConnectionRefusedError("recorded by the test driver")

socket.create_connection = refuse

# Stands in for python-dotenv so the checkout's own .env files are never read.
repo_env = json.loads(sys.argv[2])

def load_dotenv(path, override=False):
    dotenv_calls.append(["/".join(path.parts[len(path.parts) - (2 if override else 1):]), override])
    for key, value in repo_env.items():
        if override or key not in os.environ:
            os.environ[key] = value

fake = types.ModuleType("dotenv")
fake.load_dotenv = load_dotenv
sys.modules["dotenv"] = fake

spec = importlib.util.spec_from_file_location("hook_uut", sys.argv[1])
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
print(json.dumps({
    "ollama": hook.OLLAMA_URL, "qdrant": hook.QDRANT_URL, "key": hook.QDRANT_KEY,
    "model": hook.EMBED_MODEL, "top_k": hook.RECALL_TOP_K, "min_score": hook.MIN_SCORE,
    "ollama_url_var": os.environ.get("OLLAMA_URL"),
    "connects": connects, "dotenv": dotenv_calls,
}))
'''

CONFIG = ('[ollama]\nurl = "http://cfg-ollama:11435"\n'
          '[qdrant]\nurl = "http://cfg-qdrant:6333"\napi_key = "cfg-key"\n')
UNRESOLVED = {"ollama": None, "qdrant": None, "key": "", "model": "nomic-embed-text",
              "top_k": 3, "min_score": 0.55, "ollama_url_var": None,
              "connects": [], "dotenv": []}
REPO_DOTENVS = [[".env", False], ["mcp/.env", True]]
FROM_CONFIG = {**UNRESOLVED, "ollama": "http://cfg-ollama:11435/v1",
               "qdrant": "http://cfg-qdrant:6333", "key": "cfg-key", "dotenv": REPO_DOTENVS}


class Box:
    """A throwaway home directory and one fresh-interpreter import of the hook in it."""

    def __init__(self, tmp_path):
        self.home = tmp_path / "home"
        self.loci_env = self.home / ".loci" / ".env"
        self.hermes_env = self.home / ".hermes" / ".env"
        self.config = self.home / ".loci" / "backends.toml"
        self.loci_env.parent.mkdir(parents=True)
        self.hermes_env.parent.mkdir()

    def resolve(self, env=None, repo_env=None, hook_path=HOOK_PATH):
        child = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
        child.update({"HOME": str(self.home), "USERPROFILE": str(self.home), **(env or {})})
        done = subprocess.run(
            [sys.executable, "-c", _DRIVER, str(hook_path), json.dumps(repo_env or {})],
            env=child, capture_output=True, text=True, timeout=25)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def test_no_files_and_no_exports_resolve_nothing(box):
    assert box.resolve() == UNRESOLVED


def test_unset_endpoints_come_from_backends_toml_without_probing_localhost(box):
    box.config.write_text(CONFIG)
    assert box.resolve() == FROM_CONFIG


def test_local_ollama_is_probed_when_backends_toml_names_none(box):
    """Twin of the no-probe test: the recorder does see a probe when there is one."""
    box.config.write_text('[qdrant]\nurl = "http://cfg-qdrant:6333"\n')
    assert box.resolve() == {**UNRESOLVED, "qdrant": "http://cfg-qdrant:6333",
                             "connects": [["localhost", 11434]], "dotenv": REPO_DOTENVS}


def test_loci_config_names_the_config_file(box, tmp_path):
    other = tmp_path / "other.toml"
    other.write_text('[ollama]\nurl = "http://other:1"\n')
    box.config.write_text(CONFIG)
    assert box.resolve({"LOCI_CONFIG": str(other)}) == {
        **UNRESOLVED, "ollama": "http://other:1/v1", "dotenv": REPO_DOTENVS}


def test_empty_loci_config_means_the_default_path(box):
    box.config.write_text(CONFIG)
    assert box.resolve({"LOCI_CONFIG": ""}) == FROM_CONFIG


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434",
                                 "http://exported:9"])
def test_exported_ollama_base_url_beats_backends_toml(box, url):
    box.config.write_text(CONFIG)
    assert box.resolve({"OLLAMA_BASE_URL": url}) == {**FROM_CONFIG, "ollama": url + "/v1"}


def test_exported_ollama_url_beats_backends_toml_and_is_kept(box):
    box.config.write_text(CONFIG)
    assert box.resolve({"OLLAMA_URL": "http://exported:9"}) == {
        **FROM_CONFIG, "ollama": "http://exported:9/v1", "ollama_url_var": "http://exported:9"}


def test_repo_dotenv_beats_backends_toml(box):
    box.config.write_text(CONFIG)
    assert box.resolve(repo_env={"OLLAMA_BASE_URL": "http://repo:9"}) == {
        **FROM_CONFIG, "ollama": "http://repo:9/v1"}


@pytest.mark.parametrize("exported,expected", [
    ({"OLLAMA_BASE_URL": "http://exported:9"}, "http://exported:9/v1"),
    ({"MNEMOSYNE_EMBEDDING_API_URL": "http://exported:8/v1"}, "http://exported:8/v1"),
    ({"OLLAMA_BASE_URL": "http://exported:9",
      "MNEMOSYNE_EMBEDDING_API_URL": "http://exported:8/v1"}, "http://exported:8/v1"),
    ({}, "http://file:7/v1"),
])
@pytest.mark.parametrize("source", ["hermes", "loci", "repo"])
def test_exported_embedding_endpoint_beats_one_found_in_a_file(box, source, exported, expected):
    box.config.write_text(CONFIG)
    repo_env = None
    if source == "repo":
        repo_env = {"MNEMOSYNE_EMBEDDING_API_URL": "http://file:7/v1"}
    else:
        path = box.hermes_env if source == "hermes" else box.loci_env
        path.write_text("MNEMOSYNE_EMBEDDING_API_URL=http://file:7/v1\n")
    assert box.resolve(exported, repo_env) == {**FROM_CONFIG, "ollama": expected}


def test_loci_env_file_fills_unset_variables_only(box):
    box.loci_env.write_text(
        "# QDRANT_API_KEY=commented\n"
        "\n"
        "no_equals_here\n"
        "=no key\n"
        "QDRANT_URL=http://file:6333\n"
        '  MNEMOSYNE_EMBEDDING_MODEL = "double-quoted"  \n'
        "QDRANT_API_KEY='single=quoted'\n"
        "HOOK_RECALL_TOP_K=9\n")
    assert box.resolve({"QDRANT_URL": "http://exported:6333"}) == {
        **UNRESOLVED, "qdrant": "http://exported:6333", "model": "double-quoted",
        "key": "single=quoted", "top_k": 9}


def test_loci_env_file_variable_replaces_the_default_path(box, tmp_path):
    box.loci_env.write_text("HOOK_RECALL_TOP_K=9\n")
    other = tmp_path / "other.env"
    other.write_text("HOOK_RECALL_TOP_K=7\n")
    assert box.resolve({"LOCI_ENV_FILE": str(other)}) == {**UNRESOLVED, "top_k": 7}
    assert box.resolve({"LOCI_ENV_FILE": str(tmp_path / "missing.env")}) == UNRESOLVED


@pytest.mark.parametrize("raw,model", [
    ("MNEMOSYNE_EMBEDDING_MODEL=a\u201cb\u201dc\n".encode(), "a\u201cb\u201dc"),
    (b"MNEMOSYNE_EMBEDDING_MODEL=a\xffb\n", "a\ufffdb"),
    (b"MNEMOSYNE_EMBEDDING_MODEL=a\x00b\n", "nomic-embed-text"),
], ids=["smart-quotes", "invalid-utf8", "nul"])
@pytest.mark.parametrize("source", ["hermes", "loci"])
def test_env_file_with_awkward_bytes_still_loads_its_other_lines(box, source, raw, model):
    path = box.hermes_env if source == "hermes" else box.loci_env
    path.write_bytes(raw + b"HOOK_RECALL_TOP_K=9\n")
    assert box.resolve() == {**UNRESOLVED, "model": model, "top_k": 9}


def test_env_file_paths_that_are_directories_are_skipped(box, tmp_path):
    box.hermes_env.mkdir()
    box.config.write_text(CONFIG)
    assert box.resolve({"LOCI_ENV_FILE": str(tmp_path)}) == FROM_CONFIG


def test_unusable_numbers_in_the_env_file_fall_back_to_the_defaults(box):
    box.loci_env.write_text("HOOK_RECALL_TOP_K=abc\nHOOK_RECALL_MIN_SCORE=0.9x\n")
    assert box.resolve() == UNRESOLVED
    box.loci_env.write_text("HOOK_RECALL_TOP_K=9\nHOOK_RECALL_MIN_SCORE=0.9\n")
    assert box.resolve() == {**UNRESOLVED, "top_k": 9, "min_score": 0.9}


@pytest.mark.parametrize("raw,default,positive,expected", [
    ("abc", 3, False, 3), ("", 3, False, 3), ("2.5", 3, False, 3), ("0", 3, False, 0),
    ("nan", 0.5, False, 0.5), ("inf", 0.5, False, 0.5), ("-1", 0.5, False, -1.0),
    ("0", 8, True, 8), ("-1", 8, True, 8), ("1", 8, True, 1),
])
def test_env_num(hook, raw, default, positive, expected):
    with mock.patch.dict(os.environ, {"HOOK_X": raw}):
        got = hook._env_num("HOOK_X", default, positive)
    assert (got, type(got)) == (expected, type(default))


def test_zero_workers_and_half_lives_fall_back_to_the_defaults():
    h = load_hook({"HOOK_QDRANT_WORKERS": "0", "HOOK_RECENCY_HALFLIFE_DAYS": "0",
                   "HOOK_PHERO_HALFLIFE_H": "0"})
    assert (h.WORKERS, h.RECENCY_HALFLIFE_DAYS, h.PHERO_HALFLIFE_H) == (8, 7.0, 24.0)


def test_error_while_resolving_backends_keeps_the_exported_endpoints(box):
    # [ollama] is a string, not a table: backends._cfg raises AttributeError.
    box.config.write_text('ollama = "http://cfg-ollama:11435"\n')
    exported = {"OLLAMA_BASE_URL": "http://exported:9", "QDRANT_URL": "http://exported:6333"}
    assert box.resolve(exported) == {
        **UNRESOLVED, "ollama": "http://exported:9/v1", "qdrant": "http://exported:6333"}


def test_hook_deployed_without_the_repo_keeps_the_exported_endpoints(box, tmp_path):
    deployed = tmp_path / "claude" / "hooks" / HOOK_PATH.name
    deployed.parent.mkdir(parents=True)
    deployed.write_bytes(HOOK_PATH.read_bytes())
    for sibling in ("revocation.py", "log_lock.py"):
        deployed.with_name(sibling).write_bytes(HOOK_PATH.with_name(sibling).read_bytes())
    box.config.write_text(CONFIG)
    assert box.resolve({"OLLAMA_BASE_URL": "http://exported:9"}, hook_path=deployed) == {
        **UNRESOLVED, "ollama": "http://exported:9/v1"}


# ---------------------------------------------------------------------------
# prompt-only payloads (Copilot CLI)
# ---------------------------------------------------------------------------

def _one_match(hook):
    """Ollama answers and loci_memory holds one hit; the other collections are empty."""
    hook._load_rules_summary = lambda: ""

    def respond(req):
        if req.full_url == "http://ollama.invalid:11434/v1/embeddings":
            return Resp({"data": [{"embedding": [0.1, 0.2, 0.3]}]})
        if req.full_url == "http://qdrant.invalid:6333/collections/loci_memory/points/search":
            return Resp({"result": [{"id": "p1", "score": 0.9, "payload": {
                "text": "the hook reads backends.toml", "numeric_confidence": 0.8}}]})
        return Resp({"result": []})

    return fake_urlopen(hook, respond)


def _match_context(collections):
    return (f'MEMORY MATCH (1 results from {collections}) for "Fix Loci grounding":\n'
            "[loci-memory|0.90] the hook reads backends.toml\n"
            "Use mcp_mnemosyne_mnemosyne_recall for full content if relevant. "
            "Disclose recalled context to the user if it changes your answer.")


@pytest.mark.parametrize("fields", [
    {},
    {"session_id": 123},
    {"session_id": ["s1"]},
    {"session_id": {"id": "s1"}},
    {"extra": "a string"},
    {"extra": ["a", "list"]},
    {"extra": {"task_id": 7}},
])
def test_prompt_only_payload_emits_user_prompt_submit_context(hook, fields):
    calls = _one_match(hook)
    try:
        code, out = run_main(hook, {"prompt": "Fix Loci grounding", **fields})
    finally:
        calls.stop()
    assert code is None
    assert json.loads(out) == {"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": _match_context("3 Qdrant collections")}}


def test_prompt_only_payload_from_a_subagent_session_searches_loci_memory_only(hook):
    calls = _one_match(hook)
    try:
        code, out = run_main(hook, {"prompt": "Fix Loci grounding", "session_id": "subagent-1"})
    finally:
        calls.stop()
    assert code is None
    assert json.loads(out) == {"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": _match_context("1 Qdrant collection")}}


@pytest.mark.parametrize("payload", [
    {"extra": {"user_message": "Fix Loci grounding"}},
    {"prompt": ""},
    {"prompt": "Fix Loci grounding", "hook_event_name": "Stop"},
])
def test_payload_without_event_and_prompt_or_with_another_event_is_ignored(hook, payload):
    calls = _one_match(hook)
    try:
        code, out = run_main(hook, payload)
    finally:
        calls.stop()
    assert (code, out, list(calls)) == (0, "", [])


# ---------------------------------------------------------------------------
# _embed_headers / _embed
# ---------------------------------------------------------------------------

def test_embed_headers_without_key():
    assert load_hook()._embed_headers() == {"Content-Type": "application/json"}


def test_embed_headers_authorization_is_bearer_prefixed():
    h = load_hook({"EMBED_API_KEY": "sk-123"})
    assert h._embed_headers() == {"Content-Type": "application/json",
                                  "Authorization": "Bearer sk-123"}


def test_embed_headers_custom_header_is_raw_key():
    h = load_hook({"EMBED_API_KEY": "sk-123", "EMBED_API_KEY_HEADER": "X-Api-Key"})
    assert h._embed_headers() == {"Content-Type": "application/json",
                                  "X-Api-Key": "sk-123"}


def test_embed_returns_none_without_ollama_url_and_makes_no_request():
    h = load_hook({"OLLAMA_BASE_URL": ""})
    calls = fake_urlopen(h, Resp({}))
    try:
        assert h._embed("anything") is None
        assert calls == []
    finally:
        calls.stop()


def test_embed_posts_openai_shaped_body_and_returns_vector(hook):
    calls = fake_urlopen(hook, Resp({"data": [{"embedding": [0.1, 0.2, 0.3]}]}))
    try:
        assert hook._embed("hello world") == [0.1, 0.2, 0.3]
    finally:
        calls.stop()
    c = calls[0]
    assert c["url"] == "http://ollama.invalid:11434/v1/embeddings"
    assert c["req"].get_method() == "POST"
    assert c["body"] == {"model": "nomic-embed-text", "input": ["hello world"]}
    assert c["timeout"] == 3.0


@pytest.mark.parametrize("resp", [
    OSError("connection refused"),
    Resp(raw=b"not json"),
    Resp({"data": []}),          # IndexError
    Resp({"error": "nope"}),     # KeyError
])
def test_embed_swallows_every_failure_and_returns_none(hook, resp):
    calls = fake_urlopen(hook, resp)
    try:
        assert hook._embed("q") is None
    finally:
        calls.stop()


# ---------------------------------------------------------------------------
# _search_collection
# ---------------------------------------------------------------------------

def _hit_response(points):
    return Resp({"result": points})


def test_search_collection_named_vector_request_shape(hook):
    calls = fake_urlopen(hook, _hit_response([]))
    try:
        hook._search_collection("mnemosyne", [1.0, 2.0], "content", "importance", True, top_k=4)
    finally:
        calls.stop()
    c = calls[0]
    assert c["url"] == "http://qdrant.invalid:6333/collections/mnemosyne/points/search"
    # A named vector is {"name": ..., "vector": ...}; {"dense": [...]} is a 400.
    assert c["body"] == {"vector": {"name": "dense", "vector": [1.0, 2.0]}, "limit": 4,
                         "with_payload": True, "with_vector": False,
                         "filter": {"must_not": [
                             {"key": "source", "match": {"any": ["loci-mcp"]}}]}}
    assert c["headers"]["Api-key"] == "test-key"
    assert c["timeout"] == 2.0


def test_search_collection_unnamed_vector_sends_bare_list(hook):
    calls = fake_urlopen(hook, _hit_response([]))
    try:
        hook._search_collection("agent_core_chunks", [1.0], "text", None, False)
    finally:
        calls.stop()
    assert calls[0]["body"]["vector"] == [1.0]
    assert calls[0]["body"]["limit"] == 5   # default top_k


def test_search_collection_normalises_hits(hook):
    pts = [{"id": "p1", "score": 0.9,
            "payload": {"content": "alpha", "importance": 0.8, "extra": 1}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        hits = hook._search_collection("mnemosyne", [1.0], "content", "importance", True)
    finally:
        calls.stop()
    assert hits == [{
        "collection": "mnemosyne",
        "point_id": "p1",
        "score": 0.9,
        "importance": 0.8,
        "fused": pytest.approx(0.72),
        "content": "alpha",
        "payload": {"content": "alpha", "importance": 0.8, "extra": 1},
    }]


def test_search_collection_min_score_is_inclusive_at_the_threshold(hook):
    pts = [{"id": "a", "score": 0.55, "payload": {"content": "keep"}},
           {"id": "b", "score": 0.5499, "payload": {"content": "drop"}},
           {"id": "c", "payload": {"content": "no score -> 0.0 -> drop"}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        hits = hook._search_collection("c1", [1.0], "content", None, True)
    finally:
        calls.stop()
    assert [h["content"] for h in hits] == ["keep"]


def test_search_collection_content_field_fallback_order(hook):
    pts = [{"id": "a", "score": 0.9,
            "payload": {"content": "from-content", "description": "from-desc"}},
           {"id": "b", "score": 0.9, "payload": {"description": "only-desc"}},
           {"id": "c", "score": 0.9, "payload": {"nothing": "usable"}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        hits = hook._search_collection("c1", [1.0], "missing_field", None, True)
    finally:
        calls.stop()
    # 'text' -> 'content' -> 'content_preview' -> 'description'; c has none -> dropped
    assert [h["content"] for h in hits] == ["from-content", "only-desc"]


def test_search_collection_importance_defaults_and_falsy_coercion(hook):
    pts = [{"id": "a", "score": 0.9, "payload": {"text": "x"}},              # field missing
           {"id": "b", "score": 0.9, "payload": {"text": "y", "conf": 0}},   # 0 -> 0.5 (or-clause)
           {"id": "c", "score": 0.9, "payload": {"text": "z", "conf": None}},
           {"id": "d", "score": 0.9, "payload": {"text": "w", "conf": "0.25"}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        hits = hook._search_collection("c1", [1.0], "text", "conf", True)
        no_field = hook._search_collection("c1", [1.0], "text", None, True)
    finally:
        calls.stop()
    assert [h["importance"] for h in hits] == [0.5, 0.5, 0.5, 0.25]
    assert all(h["importance"] == 0.5 for h in no_field)


def test_search_collection_non_numeric_importance_raises(hook):
    """The importance field must be numeric: float() on a label raises straight
    out of the search (the try/except only wraps the HTTP call). That is why
    loci_memory reads numeric_confidence -- see the tests below."""
    pts = [{"id": "a", "score": 0.9, "payload": {"text": "x", "confidence": "high"}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        with pytest.raises(ValueError):
            hook._search_collection("loci_memory", [1.0], "text", "confidence", True)
    finally:
        calls.stop()


def test_loci_memory_reads_the_numeric_confidence_the_producer_writes(hook):
    """A loci_memory finding carries BOTH fields: 'confidence' is the
    high/medium/low label _multi_signal_score reads, and 'numeric_confidence' is
    the float. Reading the label as importance made float() raise, so the lane
    contributed nothing on every prompt -- silently in the main session, and
    fatally in a subagent, where only _SearchFailed is caught."""
    pts = [{"id": "a", "score": 0.9,
            "payload": {"text": "x", "confidence": "high", "numeric_confidence": 0.9}}]
    calls = fake_urlopen(hook, _hit_response(pts))
    try:
        col, _, impf, named = hook.COLLECTIONS[2]
        assert col == "loci_memory"
        hits = hook._search_collection(col, [1.0], "text", impf, named)
    finally:
        calls.stop()
    assert [h["importance"] for h in hits] == [0.9]
    # and the label is still there for the ranker that wants a label
    assert hook._multi_signal_score(hits[0], time.time()) > 0


def test_search_collection_raises_on_transport_error(hook):
    # Returning [] would make a failed search indistinguishable from an empty one.
    calls = fake_urlopen(hook, OSError("down"))
    try:
        with pytest.raises(hook._SearchFailed):
            hook._search_collection("c1", [1.0], "text", None, True)
    finally:
        calls.stop()


def test_search_collection_raises_on_http_error(hook):
    calls = fake_urlopen(hook, urllib.error.HTTPError(
        "u", 400, "Bad Request", {}, io.BytesIO(b'{"status":{"error":"x"}}')))
    try:
        with pytest.raises(hook._SearchFailed):
            hook._search_collection("c1", [1.0], "text", None, True)
    finally:
        calls.stop()


def test_search_collection_null_result_is_an_empty_hit_list(hook):
    """Qdrant error envelopes carry {"result": null}. That must read as "no hits",
    not raise TypeError -- the subagent path calls this directly and only catches
    _SearchFailed, so a TypeError there killed the hook."""
    calls = fake_urlopen(hook, Resp({"status": {"error": "boom"}, "result": None}))
    try:
        assert hook._search_collection("c1", [1.0], "text", None, True) == []
    finally:
        calls.stop()
    assert len(calls) == 1


def test_subagent_survives_a_null_result_envelope(hook):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    calls = fake_urlopen(hook, Resp({"status": {"error": "boom"}, "result": None}))
    try:
        code, out = run_main(hook, _prompt(task_id="subagent-1"))
    finally:
        calls.stop()
    assert code is None
    assert context_of(out) == hook.GROUNDING_DIRECTIVE
    assert [c["url"] for c in calls] == [
        "http://qdrant.invalid:6333/collections/loci_memory/points/search"]


def test_search_collection_missing_result_key_is_empty(hook):
    calls = fake_urlopen(hook, Resp({"status": "ok"}))
    try:
        assert hook._search_collection("c1", [1.0], "text", None, True) == []
    finally:
        calls.stop()


# ---------------------------------------------------------------------------
# _beam_fallback
# ---------------------------------------------------------------------------

def test_beam_fallback_returns_empty_when_mnemosyne_missing(hook):
    # Clearing sys.modules is not enough: the import re-succeeds from disk.
    saved = list(sys.path)
    real_import = builtins.__import__

    def no_mnemosyne(name, *a, **kw):
        if name.startswith("mnemosyne"):
            raise ImportError(f"no module named {name}")
        return real_import(name, *a, **kw)

    blocked = {m: None for m in list(sys.modules) if m.startswith("mnemosyne")}
    try:
        with mock.patch.dict(sys.modules, blocked), \
                mock.patch.object(builtins, "__import__", no_mnemosyne):
            for m in blocked:
                del sys.modules[m]
            assert hook._beam_fallback("some query") == []
        # side effect: it prepends two hard-coded ~/.hermes paths to sys.path
        assert sys.path[0].endswith("/.hermes/mnemosyne")
        assert sys.path[1].endswith("site-packages")
    finally:
        sys.path[:] = saved


def _install_fake_beam(recall_result, raises=None):
    """Register a fake mnemosyne.core.beam so the fallback import succeeds."""
    pkg = types.ModuleType("mnemosyne")
    core = types.ModuleType("mnemosyne.core")
    beam = types.ModuleType("mnemosyne.core.beam")
    calls = []

    class BeamMemory:
        def __init__(self, session_id=None):
            calls.append({"session_id": session_id})

        def recall(self, query, **kw):
            calls.append({"query": query, **kw})
            if raises:
                raise raises
            return recall_result

    beam.BeamMemory = BeamMemory
    pkg.core = core
    core.beam = beam
    return {"mnemosyne": pkg, "mnemosyne.core": core, "mnemosyne.core.beam": beam}, calls


def test_beam_fallback_maps_and_filters_by_min_importance(hook):
    rows = [{"content": "kept", "score": 0.8, "importance": 0.5},
            {"content": "dropped", "score": 0.9, "importance": 0.1},
            {"content": "edge", "score": 0.6, "importance": 0.2}]
    mods, calls = _install_fake_beam(rows)
    saved = list(sys.path)
    with mock.patch.dict(sys.modules, mods), \
            mock.patch.dict(os.environ, {"HERMES_AGENT_ID": "agent-7"}):
        try:
            out = hook._beam_fallback("why is x broken")
        finally:
            sys.path[:] = saved
    assert out == [
        {"collection": "mnemosyne_beam", "score": 0.8, "importance": 0.5,
         "fused": pytest.approx(0.4), "content": "kept"},
        {"collection": "mnemosyne_beam", "score": 0.6, "importance": 0.2,
         "fused": pytest.approx(0.12), "content": "edge"},
    ]
    # beam hits carry no payload/point_id keys -- downstream must tolerate that
    assert "payload" not in out[0] and "point_id" not in out[0]
    assert calls[0] == {"session_id": "agent-7"}
    assert calls[1] == {"query": "why is x broken", "top_k": 3,
                        "vec_weight": 0.5, "fts_weight": 0.3, "importance_weight": 0.2}


def test_beam_fallback_swallows_recall_errors(hook):
    mods, _ = _install_fake_beam(None, raises=RuntimeError("db locked"))
    saved = list(sys.path)
    with mock.patch.dict(sys.modules, mods):
        try:
            assert hook._beam_fallback("q") == []
        finally:
            sys.path[:] = saved


# ---------------------------------------------------------------------------
# _load_rules_summary
# ---------------------------------------------------------------------------

def test_rules_summary_empty_when_dir_missing(hook, tmp_path):
    hook.RULES_DIR = str(tmp_path / "nope")
    assert hook._load_rules_summary() == ""


def test_rules_summary_only_h2_headers_sorted_by_filename(hook, tmp_path):
    (tmp_path / "b.md").write_text("# Title\n## Second\ntext\n### Third\n")
    (tmp_path / "a.md").write_text("##   Spaced Header  \n## Another\n")
    (tmp_path / "c.md").write_text("no headers at all\n")
    (tmp_path / "d.txt").write_text("## ignored non-md\n")
    hook.RULES_DIR = str(tmp_path)
    assert hook._load_rules_summary() == (
        "ACTIVE RULES FILES:\n"
        "[rules/a.md]: Spaced Header, Another\n"
        "[rules/b.md]: Second"
    )


def test_rules_summary_returns_empty_when_no_file_has_headers(hook, tmp_path):
    (tmp_path / "a.md").write_text("# only h1\nbody\n")
    hook.RULES_DIR = str(tmp_path)
    assert hook._load_rules_summary() == ""


def test_rules_budget_skips_oversized_entries_but_keeps_scanning(hook, tmp_path):
    (tmp_path / "a.md").write_text("## " + "x" * 200 + "\n")
    (tmp_path / "b.md").write_text("## small\n")
    hook.RULES_DIR = str(tmp_path)
    hook.RULES_MAX_CHARS = 60
    out = hook._load_rules_summary()
    assert "xxxx" not in out
    assert out == "ACTIVE RULES FILES:\n[rules/b.md]: small"


# ---------------------------------------------------------------------------
# _keyword_rerank
# ---------------------------------------------------------------------------

def test_keyword_rerank_noop_for_short_queries(hook):
    hits = [{"content": "database schema", "fused": 0.1}]
    out = hook._keyword_rerank(hits, "schema")
    assert out is hits            # same object, not even re-sorted
    assert hits[0]["fused"] == 0.1


def test_keyword_rerank_bonus_and_reordering(hook):
    hits = [{"content": "nothing relevant", "fused": 0.30},
            {"content": "the DATABASE schema migration plan", "fused": 0.25}]
    out = hook._keyword_rerank(hits, "database schema migration")
    # 3 tokens all >3 chars, all present -> +0.15 (case-insensitive match)
    assert out[0]["content"] == "the DATABASE schema migration plan"
    assert out[0]["fused"] == pytest.approx(0.40)
    assert out[1]["fused"] == pytest.approx(0.30)   # untouched, bonus 0


def test_keyword_rerank_ignores_tokens_of_four_chars_or_less(hook):
    hits = [{"content": "the bug is odd", "fused": 0.0}]
    hook._keyword_rerank(hits, "the bug odd")   # 3 tokens, none longer than 3
    assert hits[0]["fused"] == 0.0


def test_keyword_rerank_bonus_is_capped_at_quarter(hook):
    words = "alpha bravo charlie delta echo foxtrot golf"
    hits = [{"content": words, "fused": 0.0}]
    hook._keyword_rerank(hits, words)
    assert hits[0]["fused"] == pytest.approx(0.25)   # 7 * 0.05 clamped


def test_keyword_rerank_defaults_missing_fused_to_zero(hook):
    hits = [{"content": "alpha bravo"}]
    hook._keyword_rerank(hits, "alpha bravo")
    assert hits[0]["fused"] == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# _multi_signal_score / _effective_pheromone
# ---------------------------------------------------------------------------

def test_multi_signal_score_all_defaults(hook):
    now = 1_000_000.0
    hit = {"score": 0.8, "importance": 0.5, "fused": 0.4, "payload": {}}
    # 0.5*0.4 + 0.2*0.5 (unknown age) + 0.15*0.6 (unknown conf) + 0.15*0.7 (unknown type)
    assert hook._multi_signal_score(hit, now) == pytest.approx(0.495)


def test_multi_signal_score_recency_halflife(hook):
    now = 1_000_000.0
    seven_days = now - 7 * 86400
    hit = {"score": 1.0, "importance": 1.0, "fused": 0.0,
           "payload": {"created_at_ts": seven_days}}
    # recency == 0.5 exactly at one half-life
    assert hook._multi_signal_score(hit, now) == pytest.approx(0.2 * 0.5 + 0.15 * 0.6 + 0.15 * 0.7)


def test_multi_signal_score_future_timestamp_clamps_to_full_recency(hook):
    now = 1_000_000.0
    hit = {"score": 0.0, "importance": 0.0, "fused": 0.0,
           "payload": {"created_at_ts": now + 99999}}
    assert hook._multi_signal_score(hit, now) == pytest.approx(0.2 + 0.15 * 0.6 + 0.15 * 0.7)


def test_multi_signal_score_falls_back_to_ts_epoch(hook):
    now = 1_000_000.0
    a = {"score": 0.0, "importance": 0.0, "fused": 0.0,
         "payload": {"ts_epoch": now}}
    b = {"score": 0.0, "importance": 0.0, "fused": 0.0,
         "payload": {"created_at_ts": 0, "ts_epoch": now}}   # 0 is falsy -> ts_epoch
    assert hook._multi_signal_score(a, now) == pytest.approx(hook._multi_signal_score(b, now))
    assert hook._multi_signal_score(a, now) == pytest.approx(0.2 + 0.15 * 0.6 + 0.15 * 0.7)


@pytest.mark.parametrize("conf,trust", [("high", 1.0), ("HIGH", 1.0), ("medium", 0.7),
                                        ("low", 0.4), ("bogus", 0.6), ("", 0.6), (None, 0.6)])
def test_multi_signal_score_trust_tiers(hook, conf, trust):
    now = 1_000_000.0
    hit = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {"confidence": conf}}
    assert hook._multi_signal_score(hit, now) == pytest.approx(
        0.2 * 0.5 + 0.15 * trust + 0.15 * 0.7)


@pytest.mark.parametrize("rtype,w", [("observed", 1.0), ("inferred", 0.8), ("assumed", 0.6),
                                     ("gap", 0.4), ("weird", 0.7)])
def test_multi_signal_score_type_weights(hook, rtype, w):
    now = 1_000_000.0
    a = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {"record_type": rtype}}
    b = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {"type": rtype}}
    expect = 0.2 * 0.5 + 0.15 * 0.6 + 0.15 * w
    assert hook._multi_signal_score(a, now) == pytest.approx(expect)
    assert hook._multi_signal_score(b, now) == pytest.approx(expect)


def test_multi_signal_score_missing_payload_key_is_tolerated(hook):
    """Beam-fallback hits have no 'payload' key at all."""
    hit = {"score": 0.8, "importance": 0.5, "fused": 0.4}
    assert hook._multi_signal_score(hit, 1.0) == pytest.approx(0.495)


def test_multi_signal_score_uses_fused_without_needing_score(hook):
    """A hit that already carries 'fused' is ranked on it; a missing 'score'
    (never read in that case) must not raise KeyError."""
    got = hook._multi_signal_score({"fused": 0.9, "importance": 0.5, "payload": {}}, 1.0)
    assert got == pytest.approx(0.5 * 0.9 + 0.2 * 0.5 + 0.15 * 0.6 + 0.15 * 0.7)


def test_multi_signal_score_derives_relevance_when_fused_is_absent(hook):
    got = hook._multi_signal_score({"score": 0.8, "importance": 0.25, "payload": {}}, 1.0)
    assert got == pytest.approx(0.5 * 0.2 + 0.2 * 0.5 + 0.15 * 0.6 + 0.15 * 0.7)


def test_pheromone_boost_is_added_on_top(hook):
    hook.PHERO_BETA = 0.08
    now = 1_000_000.0
    plain = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {}}
    hot = {"score": 0.0, "importance": 0.0, "fused": 0.0,
           "payload": {"pheromone": 3.0}}   # no reinforced ts -> no evaporation
    assert (hook._multi_signal_score(hot, now) - hook._multi_signal_score(plain, now)
            == pytest.approx(0.08 * math.log1p(3.0)))


@pytest.mark.parametrize("payload,expect", [
    ({}, 0.0),
    ({"pheromone": 0.0}, 0.0),
    ({"pheromone": -5.0}, 0.0),
    ({"pheromone": None}, 0.0),
    ({"pheromone": 2.5}, 2.5),
    ({"pheromone": "3.0"}, 3.0),
])
def test_effective_pheromone_without_reinforcement(hook, payload, expect):
    assert hook._effective_pheromone(payload, 1_000_000.0) == pytest.approx(expect)


def test_effective_pheromone_evaporates_by_halflife(hook):
    now = 1_000_000.0
    p = {"pheromone": 8.0, "pheromone_reinforced_ts": now - 24 * 3600}
    assert hook._effective_pheromone(p, now) == pytest.approx(4.0)
    p2 = {"pheromone": 8.0, "pheromone_reinforced_ts": now - 48 * 3600}
    assert hook._effective_pheromone(p2, now) == pytest.approx(2.0)
    future = {"pheromone": 8.0, "pheromone_reinforced_ts": now + 9999}
    assert hook._effective_pheromone(future, now) == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# _pheromone_deposit
# ---------------------------------------------------------------------------

def test_pheromone_deposit_request_shape(hook):
    hook.PHERO_DEPOSIT = 1.0
    calls = fake_urlopen(hook, Resp({"result": True}))
    try:
        hook._pheromone_deposit("loci_memory", "pt-1", 2.0, 1_700_000_000.0)
    finally:
        calls.stop()
    c = calls[0]
    assert c["url"] == "http://qdrant.invalid:6333/collections/loci_memory/points/payload"
    assert c["body"] == {"points": ["pt-1"],
                         "payload": {"pheromone": 3.0,
                                     "pheromone_reinforced_ts": 1_700_000_000.0}}
    assert c["timeout"] == 0.5
    assert c["headers"]["Api-key"] == "test-key"


@pytest.mark.parametrize("pid", [None, "", 0])
def test_pheromone_deposit_skips_falsy_point_ids(hook, pid):
    """Note: point id 0 is a legal Qdrant id but is skipped here."""
    hook.PHERO_DEPOSIT = 1.0
    calls = fake_urlopen(hook, Resp({}))
    try:
        hook._pheromone_deposit("c", pid, 1.0, 1.0)
        assert calls == []
    finally:
        calls.stop()


def test_pheromone_deposit_is_fire_and_forget(hook):
    hook.PHERO_DEPOSIT = 1.0
    calls = fake_urlopen(hook, OSError("qdrant down"))
    try:
        assert hook._pheromone_deposit("c", "p", 1.0, 1.0) is None
        assert len(calls) == 1
    finally:
        calls.stop()


# ---------------------------------------------------------------------------
# _extract_intent / _clean_content
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expect", [
    ("  Can you fix the bug  ", "fix the bug"),
    ("PLEASE run the tests", "run the tests"),
    ("could you   check this", "check this"),
    ("I'd like you to refactor", "refactor"),
    ("I need you to look", "look"),
    ("would you mind", "mind"),
    ("help me debug", "debug"),
    ("I want you to stop", "stop"),
    ("fix the bug", "fix the bug"),
    ("we can you know just ship", "we can you know just ship"),  # only anchored at start
    ("please", "please"),                                        # needs trailing whitespace
    ("please please stop", "please stop"),                       # one substitution only
])
def test_extract_intent(hook, raw, expect):
    assert hook._extract_intent(raw) == expect


def test_extract_intent_truncates_to_200_chars(hook):
    out = hook._extract_intent("please " + "a" * 500)
    assert out == "a" * 200


@pytest.mark.parametrize("raw,expect", [
    ("  plain text  ", "plain text"),
    ("[not json but starts with bracket", "[not json but starts with bracket"),
    ("{\"a\": 1}", '{"a": 1}'),
])
def test_clean_content_passthrough(hook, raw, expect):
    assert hook._clean_content(raw) == expect


def test_clean_content_extracts_transcript_turns(hook):
    blob = json.dumps([
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "  what broke  "},
        {"role": "assistant", "content": "the parser"},
        {"role": "user", "content": "third turn is dropped"},
        "not a dict",
    ])
    assert hook._clean_content(blob) == "user: what broke | assistant: the parser"


def test_clean_content_truncates_each_turn_at_150(hook):
    blob = json.dumps([{"role": "user", "content": "z" * 400}])
    assert hook._clean_content(blob) == "user: " + "z" * 150


def test_clean_content_json_list_with_no_usable_turns_becomes_empty(hook):
    assert hook._clean_content(json.dumps([{"role": "system", "content": "x"}])) == ""
    assert hook._clean_content(json.dumps([{"role": "user", "content": "   "}])) == ""


def test_clean_content_keeps_non_transcript_json_arrays(hook):
    """Only a chat transcript (dicts with a "role") is condensed. Other structured
    content that happens to start with '[{' or '["' is kept as-is; it used to be
    erased, which in _format_results dropped the hit from the output entirely."""
    for blob in ('[{"file": "a.py", "lines": 12}]', '["alpha", "beta"]',
                 '["broken", "json",', '[{"file": "a.py", "lines":'):
        assert hook._clean_content(blob) == blob, blob
    # positive twin: a transcript is still condensed
    assert hook._clean_content('[{"role": "user", "content": "the pipeline is failing"}]') == \
        "user: the pipeline is failing"


def test_clean_content_regex_fallback_for_broken_json(hook):
    broken = '[{"role": "user", "content": "the pipeline is failing", }'
    assert hook._clean_content(broken) == "user: the pipeline is failing"
    # <10 chars of content -> no match -> empty
    assert hook._clean_content('[{"role": "user", "content": "short", }') == ""


# ---------------------------------------------------------------------------
# _mmr_select
# ---------------------------------------------------------------------------

def _h(content, ms):
    return {"content": content, "_ms_score": ms}


def test_mmr_select_returns_input_untouched_when_within_top_k(hook):
    hits = [_h("a", 0.1), _h("b", 0.9)]
    out = hook._mmr_select(hits, 3)
    assert out is hits            # same object, NOT sorted by score
    assert [x["content"] for x in out] == ["a", "b"]


def test_mmr_select_prefers_diversity_over_raw_score(hook):
    a = _h("alpha beta gamma delta", 0.90)
    b = _h("alpha beta gamma delta", 0.85)   # near-duplicate of a
    c = _h("zeta eta theta iota", 0.80)
    with mock.patch("random.random", return_value=1.0):    # disable ε-exploration
        out = hook._mmr_select([a, b, c], 2)
    assert [x["_ms_score"] for x in out] == [0.90, 0.80]


def test_mmr_select_epsilon_exploration_fills_last_slot_randomly(hook):
    a, b, c = _h("aaa", 0.9), _h("bbb", 0.8), _h("ccc", 0.1)
    with mock.patch("random.random", return_value=0.0), \
            mock.patch("random.choice", side_effect=lambda seq: seq[-1]):
        out = hook._mmr_select([a, b, c], 2)
    assert [x["content"] for x in out] == ["aaa", "ccc"]   # lowest score, chosen at random


def test_mmr_select_empty_content_similarity_is_zero(hook):
    a, b, c = _h("", 0.9), _h("", 0.8), _h("", 0.7)
    with mock.patch("random.random", return_value=1.0):
        out = hook._mmr_select([a, b, c], 2)
    assert [x["_ms_score"] for x in out] == [0.9, 0.8]


def test_mmr_select_requires_ms_score(hook, monkeypatch):
    # Pin epsilon to 0: the random slot never reads ms_score, so unseeded this is flaky.
    monkeypatch.setattr(hook, "PHERO_EPSILON", 0.0)
    with pytest.raises(KeyError):
        hook._mmr_select([{"content": "a"}, {"content": "b"}], 1)


def test_mmr_select_epsilon_branch_does_not_need_ms_score(hook, monkeypatch):
    """The other side of the same coin: with epsilon at 1.0 the random slot is
    always taken, and that path legitimately never touches ms_score."""
    monkeypatch.setattr(hook, "PHERO_EPSILON", 1.0)
    out = hook._mmr_select([{"content": "a"}, {"content": "b"}], 1)
    assert len(out) == 1


# ---------------------------------------------------------------------------
# _format_results
# ---------------------------------------------------------------------------

def test_format_results_line_shape_and_collection_dashes(hook):
    hits = [{"collection": "loci_memory", "score": 0.876, "content": "a finding"}]
    out = hook._format_results(hits, "why", False)
    assert out.splitlines()[0] == 'MEMORY MATCH (1 results from 3 Qdrant collections) for "why":'
    assert out.splitlines()[1] == "[loci-memory|0.88] a finding"
    assert out.splitlines()[2].startswith("Use mcp_mnemosyne_mnemosyne_recall")


def test_format_results_fallback_source_label(hook):
    hits = [{"collection": "mnemosyne_beam", "score": 0.5, "content": "x"}]
    assert "from BeamMemory fallback" in hook._format_results(hits, "q", True)


def test_format_results_source_label_defaults_to_every_configured_collection(hook):
    """With no `searched` override the label reports len(COLLECTIONS) -- correct
    for the main-session fan-out, which queries all of them."""
    hits = [{"collection": "loci_memory", "score": 0.5, "content": "x"}]
    hook.COLLECTIONS = hook.COLLECTIONS + [("extra", "text", None, True)]
    assert "from 4 Qdrant collections" in hook._format_results(hits, "q", False)


def test_format_results_searched_override_states_the_real_collection_count(hook):
    """A caller that queried a subset says so; the header is a coverage claim."""
    hits = [{"collection": "loci_memory", "score": 0.5, "content": "x"}]
    out = hook._format_results(hits, "q", False, searched=1)
    assert out.splitlines()[0] == (
        'MEMORY MATCH (1 results from 1 Qdrant collection) for "q":'
    )
    assert "3 Qdrant collections" not in out


def test_format_results_dedupes_on_first_80_chars(hook):
    a = "s" * 80 + " tail one"
    b = "s" * 80 + " tail two"
    hits = [{"collection": "c", "score": 0.9, "content": a},
            {"collection": "c", "score": 0.8, "content": b}]
    out = hook._format_results(hits, "q", False)
    assert out.count("[c|") == 1
    assert "(1 results" in out


def test_format_results_truncates_long_content_with_ellipsis(hook):
    hits = [{"collection": "c", "score": 0.9, "content": "y" * 250 + "   tail"}]
    line = hook._format_results(hits, "q", False).splitlines()[1]
    assert line == "[c|0.90] " + "y" * 200 + "..."


def test_format_results_caps_at_recall_top_k(hook):
    hits = [{"collection": "c", "score": 0.9, "content": f"item {i}"} for i in range(10)]
    out = hook._format_results(hits, "q", False)
    assert out.count("[c|") == 3
    assert "(3 results" in out


def test_format_results_skips_hits_cleaned_to_empty(hook):
    hits = [{"collection": "c", "score": 0.9, "content": '[{"role": "system", "content": "x"}]'},
            {"collection": "c", "score": 0.8, "content": "real content"}]
    out = hook._format_results(hits, "q", False)
    assert out.count("[c|") == 1 and "real content" in out


def test_format_results_header_states_real_coverage_on_a_partial_outage(hook):
    """The header is a coverage claim the model is asked to trust: on a partial
    outage it must not assert that all three collections answered."""
    hits = [{"collection": "loci_memory", "score": 0.5, "content": "x"}]
    out = hook._format_results(hits, "q", False, 2)
    assert out.splitlines()[0] == (
        'MEMORY MATCH (1 results from 1 of 3 Qdrant collections (2 unreachable)) for "q":'
    )


def test_format_results_returns_directive_when_nothing_survives(hook):
    assert hook._format_results([], "q", False) == hook.GROUNDING_DIRECTIVE
    only_empty = [{"collection": "c", "score": 0.9, "content": "   "}]
    assert hook._format_results(only_empty, "q", False) == hook.GROUNDING_DIRECTIVE


def test_grounding_directive_default_text_and_override():
    h = load_hook()
    assert h.GROUNDING_DIRECTIVE.startswith("[GROUNDING DIRECTIVE — active every turn]")
    assert "mnemosyne recall tool" in h.GROUNDING_DIRECTIVE
    assert load_hook({"GROUNDING_DIRECTIVE": "custom"}).GROUNDING_DIRECTIVE == "custom"


# ---------------------------------------------------------------------------
# main() -- early exits
# ---------------------------------------------------------------------------

def test_main_exits_quietly_on_unparseable_stdin(hook):
    code, out = run_main(hook, "not json at all")
    assert code == 0 and out == ""


@pytest.mark.parametrize("raw", ['"just a string"', "[1, 2]", "42", "null"])
def test_main_exits_quietly_on_non_object_json(hook, raw):
    """Valid JSON that is not an object is not a hook event: fail open, like
    unparseable stdin, instead of an AttributeError traceback."""
    code, out = run_main(hook, raw)
    assert code == 0 and out == ""


@pytest.mark.parametrize("event", ["", "PostToolUse", "Stop", "pre_tool_use", None])
def test_main_ignores_foreign_events(hook, event):
    payload = {"extra": {"user_message": "something meaty here"}}
    if event is not None:
        payload["hook_event_name"] = event
    code, out = run_main(hook, payload)
    assert code == 0 and out == ""


@pytest.mark.parametrize("event", ["pre_llm_call", "PreLlmCall", "UserPromptSubmit",
                                   "SubagentStart"])
def test_main_accepts_all_four_event_names(hook, event):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    code, out = run_main(hook, {"hook_event_name": event,
                                "extra": {"user_message": "real question here"}})
    assert code is None
    assert "WARNING: memory grounding UNAVAILABLE" in context_of(out)


@pytest.mark.parametrize("msg", ["", "   ", "\n\t ", None, 123, {"a": 1}])
def test_main_exits_on_empty_or_non_string_message(hook, msg):
    code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                "extra": {"user_message": msg}})
    assert code == 0 and out == ""


def test_main_exits_when_extra_missing_entirely(hook):
    code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit", "extra": None})
    assert code == 0 and out == ""


@pytest.mark.parametrize("cmd", ["/help", "/clear", "/compact", "/cost", "/status",
                                 "/history", "/ide", "/doctor", "/login", "/logout"])
def test_main_skips_navigation_slash_commands(hook, cmd):
    for variant in (cmd, cmd.upper(), cmd + " with trailing args"):
        code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                    "extra": {"user_message": variant}})
        assert (code, out) == (0, ""), variant


@pytest.mark.parametrize("cmd", ["/fix the thing", "/review", "/code-review",
                                 "/remember this", "/ultrareview", "/schedule",
                                 "/helper", "/statusline"])
def test_main_grounds_non_navigation_slash_commands(hook, cmd):
    """Prefix collisions matter: /helper and /statusline are NOT skipped."""
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                "extra": {"user_message": cmd}})
    assert code is None and out != ""


def test_main_grounds_very_short_messages(hook):
    """The v2 min-length guard is gone; MIN_PROMPT_LEN is now dead config."""
    seen = {}
    hook._embed = lambda t: seen.setdefault("q", t) and None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                "extra": {"user_message": "why?"}})
    assert code is None and seen["q"] == "why?"


# ---------------------------------------------------------------------------
# main() -- degraded / fail-open paths
# ---------------------------------------------------------------------------

def _prompt(msg="what happened to the loader", **extra):
    e = {"user_message": msg}
    e.update(extra)
    return {"hook_event_name": "UserPromptSubmit", "extra": e}


def test_main_dual_failure_emits_explicit_warning(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    code, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert code is None
    assert ctx.startswith("[WARNING: memory grounding UNAVAILABLE this turn")
    assert "Ollama unreachable" in ctx and "BeamMemory fallback also failed" in ctx
    assert ctx.endswith(hook.GROUNDING_DIRECTIVE)


def test_main_dual_failure_still_appends_rules(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: "ACTIVE RULES FILES:\n[rules/x.md]: A"
    _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert ctx.endswith("\n\nACTIVE RULES FILES:\n[rules/x.md]: A")


def test_main_beam_fallback_path_labels_source(hook, tmp_path):
    use_fresh_list(hook, tmp_path)
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: [{"collection": "mnemosyne_beam", "score": 0.7,
                                      "importance": 0.5, "fused": 0.35,
                                      "content": "beam recalled this"}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert "from BeamMemory fallback" in ctx
    assert "[mnemosyne-beam|0.70] beam recalled this" in ctx


def test_main_empty_search_results_emit_bare_directive(hook):
    hook._embed = lambda t: [0.1] * 4
    hook._search_collection = lambda *a, **k: []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


def test_main_intent_stripping_reaches_the_embedder_and_the_header(hook):
    seen = {}

    def _embed(t):
        seen["intent"] = t
        return [0.5]

    hook._embed = _embed
    hook._search_collection = lambda *a, **k: [
        {"collection": "mnemosyne", "point_id": "1", "score": 0.9, "importance": 0.9,
         "fused": 0.81, "content": "the loader was rewritten", "payload": {}}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt("Can you tell me about the loader"))
    assert seen["intent"] == "tell me about the loader"
    assert 'for "tell me about the loader":' in context_of(out)


# ---------------------------------------------------------------------------
# main() -- full fan-out path
# ---------------------------------------------------------------------------

def test_main_fans_out_over_every_configured_collection(hook):
    calls = []

    def _search(col, vec, cf, impf, named, top_k):
        calls.append((col, tuple(vec), cf, impf, named, top_k))
        return []

    hook._embed = lambda t: [0.25]
    hook._search_collection = _search
    hook._load_rules_summary = lambda: ""
    run_main(hook, _prompt())
    assert sorted(calls) == sorted([
        ("mnemosyne", (0.25,), "content", "importance", True, 3),
        ("loci_sessions", (0.25,), "content_preview", None, True, 3),
        ("loci_memory", (0.25,), "text", "numeric_confidence", True, 3),
    ])


def test_main_one_collection_blowing_up_does_not_sink_the_turn(hook):
    def _search(col, vec, cf, impf, named, top_k):
        if col == "mnemosyne":
            raise RuntimeError("collection on fire")
        return [{"collection": col, "point_id": None, "score": 0.9, "importance": 0.9,
                 "fused": 0.81, "content": f"from {col}", "payload": {}}]

    hook._embed = lambda t: [0.1]
    hook._search_collection = _search
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert "from loci_sessions" in ctx and "from loci_memory" in ctx
    assert "from mnemosyne" not in ctx
    assert "(2 results" in ctx
    assert "2 of 3 Qdrant collections (1 unreachable)" in ctx


def test_main_partial_outage_with_no_hits_warns_instead_of_a_bare_directive(hook):
    """An empty result is what a genuine miss looks like too. When part of memory
    was dark, say so -- the total-outage path already does."""
    def _search(col, vec, cf, impf, named, top_k):
        if col == "mnemosyne":
            raise RuntimeError("collection on fire")
        return []

    hook._embed = lambda t: [0.1]
    hook._search_collection = _search
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert ctx.startswith("[WARNING: memory grounding INCOMPLETE this turn")
    assert "1 of 3 Qdrant collections were unreachable" in ctx
    assert ctx.endswith(hook.GROUNDING_DIRECTIVE)


def test_main_healthy_empty_search_stays_a_bare_directive(hook):
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


def test_main_filters_hits_below_min_importance(hook):
    hits = [{"collection": "loci_memory", "point_id": None, "score": 0.9,
             "importance": 0.19, "fused": 0.17, "content": "too unimportant", "payload": {}},
            {"collection": "loci_memory", "point_id": None, "score": 0.9,
             "importance": 0.2, "fused": 0.18, "content": "exactly at the floor",
             "payload": {}}]
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda col, *a, **k: hits if col == "loci_memory" else []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert "exactly at the floor" in ctx and "too unimportant" not in ctx


def test_main_deposits_pheromone_only_on_loci_memory_hits(hook):
    deposits = []
    hook._embed = lambda t: [0.1]
    hook._pheromone_deposit = lambda *a: deposits.append(a)
    hook._load_rules_summary = lambda: ""

    def _search(col, *a, **k):
        if col == "loci_memory":
            return [{"collection": col, "point_id": "hm-1", "score": 0.9, "importance": 0.9,
                     "fused": 0.81, "content": "finding one",
                     "payload": {"pheromone": 4.0}},
                    {"collection": col, "point_id": None, "score": 0.9, "importance": 0.9,
                     "fused": 0.81, "content": "no id, no deposit", "payload": {}}]
        if col == "mnemosyne":
            return [{"collection": col, "point_id": "mn-1", "score": 0.9, "importance": 0.9,
                     "fused": 0.81, "content": "a memory", "payload": {}}]
        return []

    hook._search_collection = _search
    run_main(hook, _prompt())
    assert len(deposits) == 1
    col, pid, current, ts = deposits[0]
    assert (col, pid, current) == ("loci_memory", "hm-1", 4.0)
    assert abs(ts - time.time()) < 30


def test_main_orders_output_by_multi_signal_score_not_raw_score(hook):
    now = time.time()
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    hook._pheromone_deposit = lambda *a: None
    hook._search_collection = lambda col, *a, **k: ([
        # higher cosine, stale + low confidence
        {"collection": "loci_memory", "point_id": None, "score": 0.95, "importance": 0.9,
         "fused": 0.855, "content": "stale but similar",
         "payload": {"created_at_ts": now - 400 * 86400, "confidence": "low",
                     "record_type": "gap"}},
        # lower cosine, fresh + trusted + observed
        {"collection": "loci_memory", "point_id": None, "score": 0.70, "importance": 0.9,
         "fused": 0.63, "content": "fresh and trusted",
         "payload": {"created_at_ts": now, "confidence": "high",
                     "record_type": "observed"}},
    ] if col == "loci_memory" else [])
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    lines = [ln for ln in context_of(out).splitlines() if ln.startswith("[loci-memory")]
    assert lines[0].endswith("fresh and trusted")
    assert lines[1].endswith("stale but similar")


# ---------------------------------------------------------------------------
# main() -- spreading activation enrichment
# ---------------------------------------------------------------------------

def _sa_module(results, delay=0.0):
    calls = []

    def run_spreading_activation(db_path, seed_ids, seed_scores, max_results):
        calls.append({"db_path": db_path, "seed_ids": seed_ids,
                      "seed_scores": seed_scores, "max_results": max_results})
        if delay:
            time.sleep(delay)
        return results

    mod = types.SimpleNamespace(run_spreading_activation=run_spreading_activation)
    return mod, calls


def _sa_setup(hook, mnemosyne_hits, sa_results, delay=0.0):
    hook.SA_ENABLED = True
    hook._SA_MODULE, calls = _sa_module(sa_results, delay)
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    hook._pheromone_deposit = lambda *a: None
    hook._search_collection = lambda col, *a, **k: (
        mnemosyne_hits if col == "mnemosyne" else [])
    return calls


def _mn_hit(content, mid=None, score=0.9):
    p = {"mnemosyne_id": mid} if mid else {}
    return {"collection": "mnemosyne", "point_id": None, "score": score,
            "importance": 0.9, "fused": score * 0.9, "content": content, "payload": p}


def test_sa_seeds_come_only_from_mnemosyne_hits_with_ids(hook, tmp_path):
    use_fresh_list(hook, tmp_path)
    calls = _sa_setup(hook, [_mn_hit("seeded", mid="m-1", score=0.91),
                             _mn_hit("no id here")],
                      [{"content": "linked memory", "activation": 0.4, "importance": 0.6}])
    with mock.patch.dict(os.environ, {"MNEMOSYNE_DB": "/tmp/db.sqlite"}), \
            mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    assert calls[0]["seed_ids"] == ["m-1"]
    assert calls[0]["seed_scores"] == {"m-1": 0.91}
    assert calls[0]["max_results"] == 2
    assert calls[0]["db_path"] == "/tmp/db.sqlite"
    assert "[mnemosyne-sa|0.40] linked memory" in context_of(out)


def test_sa_skipped_when_no_seed_ids(hook):
    calls = _sa_setup(hook, [_mn_hit("no id")], [{"content": "x", "activation": 0.9}])
    with mock.patch("random.random", return_value=1.0):
        run_main(hook, _prompt())
    assert calls == []


def test_sa_disabled_by_flag(hook):
    calls = _sa_setup(hook, [_mn_hit("seeded", mid="m-1")],
                      [{"content": "x", "activation": 0.9}])
    hook.SA_ENABLED = False
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    assert calls == []
    assert "mnemosyne-sa" not in context_of(out)


def test_sa_results_discarded_when_it_overruns_the_budget(hook):
    """The budget is checked AFTER the call: slowness is paid for, then the
    work is thrown away. It bounds pollution, not latency."""
    _sa_setup(hook, [_mn_hit("seeded", mid="m-1")],
              [{"content": "linked memory", "activation": 0.4}], delay=0.06)
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    assert "linked memory" not in context_of(out)


def test_sa_exception_is_swallowed(hook):
    _sa_setup(hook, [_mn_hit("seeded", mid="m-1")], [])

    def boom(**kw):
        raise RuntimeError("sqlite gone")

    hook._SA_MODULE.run_spreading_activation = boom
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    assert "seeded" in context_of(out)


def test_sa_hits_compete_for_the_top_k_when_the_pool_is_full(hook, tmp_path):
    """SA results join the candidate pool BEFORE the RECALL_TOP_K selection. When
    the vector search already returned K usable hits -- the normal case -- a
    strongly activated SA memory must still be able to take a slot, instead of
    being appended after selection and cut off by _format_results."""
    use_fresh_list(hook, tmp_path)
    pool = [_mn_hit("first finding", mid="m-1", score=0.9),
            _mn_hit("second finding", score=0.89),
            _mn_hit("third finding", score=0.88)]
    calls = _sa_setup(hook, pool,
                      [{"content": "associatively linked memory", "activation": 0.99,
                        "importance": 0.9}])
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert len(calls) == 1
    assert calls[0]["seed_ids"] == ["m-1"]
    lines = ctx.splitlines()
    assert lines[0].startswith("MEMORY MATCH (3 results from ")
    # highest multi-signal score (fused 0.891) is selected first
    assert lines[1] == "[mnemosyne-sa|0.99] associatively linked memory"
    assert ctx.count("[mnemosyne|") == 2


def test_sa_hit_weaker_than_the_pool_loses_its_slot_on_merit(hook):
    """Merging before selection is competition, not a reserved slot."""
    pool = [_mn_hit("alpha one", mid="m-1", score=0.9),
            _mn_hit("bravo two", score=0.89),
            _mn_hit("charlie three", score=0.88)]
    _sa_setup(hook, pool, [{"content": "faint echo", "activation": 0.05,
                            "importance": 0.1}])
    with mock.patch("random.random", return_value=1.0):
        _, out = run_main(hook, _prompt())
    ctx = context_of(out)
    assert "faint echo" not in ctx
    assert ctx.count("[mnemosyne|") == 3


# ---------------------------------------------------------------------------
# main() -- subagent path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("payload_extra,session_id,env", [
    ({"task_id": "task-subagent-3"}, None, {}),
    ({"task_id": "TASK-SUBAGENT-3"}, None, {}),
    ({}, "sess-subagent-9", {}),
    ({}, "plain-session", {"HERMES_SUBAGENT": "1"}),
])
def test_subagent_detection_sources(hook, payload_extra, session_id, env):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    seen = []
    hook._search_collection = lambda *a, **k: seen.append((a, k)) or []
    p = _prompt(**payload_extra)
    if session_id:
        p["session_id"] = session_id
    _, out = run_main(hook, p, env=env)
    # lightweight path: exactly one collection, capped at 2 results
    assert len(seen) == 1
    assert seen[0][0][0] == "loci_memory"
    assert seen[0][0][2:] == ("text", "numeric_confidence", True)
    assert seen[0][1] == {"top_k": 2}
    # the search answered (with nothing): no outage is claimed
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


def test_main_session_path_when_task_id_is_not_a_subagent(hook):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    seen = []
    hook._search_collection = lambda col, *a, **k: seen.append(col) or []
    run_main(hook, {"hook_event_name": "UserPromptSubmit",
                    "session_id": "abc-123",
                    "extra": {"user_message": "what happened", "task_id": "task-1"}})
    assert sorted(seen) == ["loci_memory", "loci_sessions", "mnemosyne"]


def test_subagent_warning_when_qdrant_url_unset_skips_embedding(hook):
    hook.QDRANT_URL = ""
    called = []
    hook._embed = lambda t: called.append(t)
    hook._beam_fallback = lambda q: called.append(q)
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert called == []          # no embed, no beam fallback at all
    assert ctx.startswith("[WARNING: memory grounding unavailable in subagent context")
    assert "Qdrant unreachable" in ctx
    assert ctx.endswith(hook.GROUNDING_DIRECTIVE)


def test_subagent_healthy_empty_search_is_a_bare_directive(hook):
    """A search that answered with no match above MIN_SCORE is a genuine miss,
    not an outage: 'Qdrant unreachable' there is a false alarm."""
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: []
    hook._beam_fallback = lambda q: pytest.fail("beam fallback on a healthy search")
    hook._load_rules_summary = lambda: ""
    code, out = run_main(hook, _prompt(task_id="subagent-1"))
    assert code is None
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


def test_subagent_healthy_search_with_only_unimportant_hits_is_a_bare_directive(hook):
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: [
        {"collection": "loci_memory", "point_id": None, "score": 0.9,
         "importance": 0.05, "fused": 0.045, "content": "noise", "payload": {}}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


def test_subagent_search_failure_with_empty_beam_reports_unreachable(hook):
    """The degraded branch: the one search failed and the fallback has nothing."""
    beam_calls = []

    def _boom(*a, **k):
        raise hook._SearchFailed("loci_memory")

    hook._embed = lambda t: [0.1]
    hook._search_collection = _boom
    hook._beam_fallback = lambda q: beam_calls.append(q) or []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert beam_calls == ["what happened to the loader"]
    assert ctx.startswith("[WARNING: memory grounding unavailable in subagent context")
    assert "Qdrant unreachable" in ctx
    assert ctx.endswith(hook.GROUNDING_DIRECTIVE)


def test_subagent_embed_failure_with_empty_beam_reports_unavailable(hook):
    hook._embed = lambda t: None
    hook._search_collection = lambda *a, **k: pytest.fail("searched without a vector")
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    assert context_of(out).startswith(
        "[WARNING: memory grounding unavailable in subagent context")


def test_subagent_falls_back_to_beam_when_embedding_fails(hook, tmp_path):
    use_fresh_list(hook, tmp_path)
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: [{"collection": "mnemosyne_beam", "score": 0.6,
                                      "importance": 0.5, "fused": 0.3,
                                      "content": "beam says hi"}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert "[mnemosyne-beam|0.60] beam says hi" in ctx
    # These are BeamMemory rows: the header must not attribute them to Qdrant.
    assert "from BeamMemory fallback" in ctx
    assert "Qdrant collection" not in ctx


def test_subagent_search_failure_labels_the_beam_fallback_as_such(hook):
    """A _SearchFailed on the one collection this path queries must not still
    render as 'from N Qdrant collections' -- the header is a provenance claim the
    subagent is told to trust as 'this is what memory holds'."""
    def _boom(*a, **k):
        raise hook._SearchFailed("qdrant down")

    hook._embed = lambda t: [0.1]
    hook._search_collection = _boom
    hook._beam_fallback = lambda q: [{"collection": "mnemosyne_beam", "score": 0.6,
                                      "importance": 0.9, "fused": 0.5,
                                      "content": "beam says hi", "payload": {}}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert "beam says hi" in ctx
    assert "from BeamMemory fallback" in ctx
    assert "Qdrant collection" not in ctx


def test_subagent_healthy_header_counts_the_one_collection_it_searched(hook):
    """The subagent path searches loci_memory only; it must not report that all
    of COLLECTIONS answered."""
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: [
        {"collection": "loci_memory", "point_id": None, "score": 0.9,
         "importance": 0.9, "fused": 0.81, "content": "a finding", "payload": {}}]
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert ctx.splitlines()[0].startswith(
        "MEMORY MATCH (1 results from 1 Qdrant collection) for "
    )


def test_subagent_filters_importance_and_caps_at_two(hook):
    hits = [{"collection": "loci_memory", "point_id": None, "score": 0.9 - i / 100,
             "importance": 0.9, "fused": 0.8 - i / 100, "content": f"finding {i}",
             "payload": {}} for i in range(4)]
    hits.append({"collection": "loci_memory", "point_id": None, "score": 0.99,
                 "importance": 0.1, "fused": 0.099, "content": "unimportant",
                 "payload": {}})
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: hits
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    ctx = context_of(out)
    assert "unimportant" not in ctx
    assert ctx.count("[loci-memory|") == 2
    assert "finding 0" in ctx and "finding 1" in ctx


def test_subagent_appends_rules_summary(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: "ACTIVE RULES FILES:\n[rules/r.md]: H"
    _, out = run_main(hook, _prompt(task_id="subagent-1"))
    assert context_of(out).endswith("\n\nACTIVE RULES FILES:\n[rules/r.md]: H")


def test_subagent_does_not_deposit_pheromone_or_run_sa(hook):
    deposits, sa_calls = [], []
    hook._pheromone_deposit = lambda *a: deposits.append(a)
    hook.SA_ENABLED = True
    hook._SA_MODULE = types.SimpleNamespace(
        run_spreading_activation=lambda **kw: sa_calls.append(kw) or [])
    hook._embed = lambda t: [0.1]
    hook._search_collection = lambda *a, **k: [
        {"collection": "loci_memory", "point_id": "p1", "score": 0.9, "importance": 0.9,
         "fused": 0.81, "content": "x", "payload": {"mnemosyne_id": "m1"}}]
    hook._load_rules_summary = lambda: ""
    run_main(hook, _prompt(task_id="subagent-1"))
    assert deposits == [] and sa_calls == []


# ---------------------------------------------------------------------------
# output contract
# ---------------------------------------------------------------------------

def test_output_is_a_single_json_line_on_stdout(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    _, out = run_main(hook, _prompt())
    assert out.endswith("\n") and out.count("\n") == 1
    obj = json.loads(out)
    assert list(obj) == ["hookSpecificOutput"]          # _prompt() is a UserPromptSubmit event
    assert isinstance(obj["hookSpecificOutput"]["additionalContext"], str)


# ---------------------------------------------------------------------------
# Claude Code payload shape
# Claude Code sends a top-level "prompt"; Hermes nested it under extra.user_message.
# ---------------------------------------------------------------------------

def _dark_hook(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""


@pytest.mark.parametrize("event", ["UserPromptSubmit", "SubagentStart"])
def test_main_grounds_claude_code_top_level_prompt(hook, event):
    _dark_hook(hook)
    code, out = run_main(hook, {"hook_event_name": event,
                                "session_id": "s1",
                                "prompt": "why did retention delete the index"})
    assert code is None, "hook exited without emitting on a real Claude Code payload"
    assert "WARNING: memory grounding UNAVAILABLE" in context_of(out)


def test_main_still_grounds_legacy_hermes_shape(hook):
    _dark_hook(hook)
    code, out = run_main(hook, {"hook_event_name": "pre_llm_call",
                                "extra": {"user_message": "a real question"}})
    assert code is None
    assert "WARNING: memory grounding UNAVAILABLE" in context_of(out)


def test_main_prefers_top_level_prompt_over_extra(hook):
    seen = []
    hook._embed = lambda t: seen.append(t) or None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""
    run_main(hook, {"hook_event_name": "UserPromptSubmit",
                    "prompt": "the real prompt",
                    "extra": {"user_message": "stale hermes text"}})
    assert seen and "the real prompt" in seen[0]


def test_main_still_exits_when_no_text_anywhere(hook):
    _dark_hook(hook)
    code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit"})
    assert code == 0 and out == ""


# ---------------------------------------------------------------------------
# _embed_base_url
# ---------------------------------------------------------------------------

def test_embed_base_url_appends_v1_to_bare_ollama_host(hook):
    with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://h:11434"}, clear=True):
        assert hook._embed_base_url() == "http://h:11434/v1"


def test_embed_base_url_falls_back_to_mnemosyne_var(hook):
    # What the Hermes profile actually sets — already a full /v1 endpoint.
    with mock.patch.dict(os.environ,
                         {"MNEMOSYNE_EMBEDDING_API_URL": "http://h:11434/v1"},
                         clear=True):
        assert hook._embed_base_url() == "http://h:11434/v1"


def test_embed_base_url_none_when_unset(hook):
    with mock.patch.dict(os.environ, {}, clear=True):
        assert hook._embed_base_url() is None


# ---------------------------------------------------------------------------
# fan-out degradation
# Swallowed per-collection failures report a clean "no matches"; total failure must degrade to Beam.
# ---------------------------------------------------------------------------

def test_fanout_falls_back_to_beam_when_every_collection_fails(hook):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    hook._beam_fallback = lambda q: [{"collection": "mnemosyne_beam", "score": 0.9,
                                      "importance": 0.9, "fused": 0.81,
                                      "content": "beam recalled this"}]
    calls = fake_urlopen(hook, OSError("qdrant down"))
    try:
        code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                    "prompt": "a real question about the index"})
    finally:
        calls.stop()
    assert code is None
    assert "beam recalled this" in context_of(out)


def test_fanout_keeps_hits_when_only_some_collections_fail(hook):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    hook._beam_fallback = lambda q: [{"collection": "mnemosyne_beam", "score": 0.9,
                                      "importance": 0.9, "fused": 0.81,
                                      "content": "beam should NOT be used"}]
    good = {"collection": "loci_memory", "point_id": None, "score": 0.9,
            "importance": 0.9, "fused": 0.81, "content": "qdrant recalled this",
            "payload": {}}
    real = hook._search_collection
    hook._search_collection = (
        lambda col, *a, **k: [good] if col == "loci_memory" else _raise(hook, col))
    try:
        code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit",
                                    "prompt": "a real question about the index"})
    finally:
        hook._search_collection = real
    ctx = context_of(out)
    assert "qdrant recalled this" in ctx
    assert "beam should NOT be used" not in ctx


def _raise(hook, col):
    raise hook._SearchFailed(col)



# ---------------------------------------------------------------------------
# wire format per host (Claude Code reads only hookSpecificOutput.additionalContext)
# ---------------------------------------------------------------------------

def _stub(hook):
    hook._embed = lambda t: None
    hook._beam_fallback = lambda q: []
    hook._load_rules_summary = lambda: ""


@pytest.mark.parametrize("event", ["UserPromptSubmit", "SubagentStart"])
def test_claude_code_events_get_additional_context_not_a_top_level_context(hook, event):
    _stub(hook)
    payload = _prompt()
    payload["hook_event_name"] = event
    payload["prompt"] = "tell me about the grounding hook"
    _, out = run_main(hook, payload)
    obj = json.loads(out)
    assert "context" not in obj, "a top-level context key is ignored by Claude Code"
    assert obj["hookSpecificOutput"]["hookEventName"] == event
    assert isinstance(obj["hookSpecificOutput"]["additionalContext"], str)


def test_hermes_event_keeps_the_legacy_context_shape(hook):
    _stub(hook)
    payload = _prompt()
    payload["hook_event_name"] = "pre_llm_call"
    payload["extra"] = {"user_message": "tell me about the grounding hook"}
    _, out = run_main(hook, payload)
    obj = json.loads(out)
    assert list(obj) == ["context"] and "hookSpecificOutput" not in obj


def test_claude_context_is_clipped_to_the_documented_limit(hook, capsys):
    hook._HOST_EVENT = "UserPromptSubmit"
    try:
        hook._emit_context("x" * 20000)
    finally:
        hook._HOST_EVENT = ""
    obj = json.loads(capsys.readouterr().out)
    assert len(obj["hookSpecificOutput"]["additionalContext"]) <= 9500   # Claude Code caps a string at 10,000


# ---------------------------------------------------------------------------
# bounded BeamMemory fallback
# ---------------------------------------------------------------------------

def _beam_with_recall(recall):
    mods, _ = _install_fake_beam([])
    mods["mnemosyne.core.beam"].BeamMemory.recall = lambda self, query, **kw: recall()
    return mods


def test_slow_beam_fallback_returns_empty_at_the_deadline():
    h = load_hook({"HOOK_FALLBACK_TIMEOUT": "0.2"})
    release = threading.Event()

    def slow():
        release.wait(10)
        return [{"content": "too late", "score": 0.8, "importance": 0.5}]

    saved = list(sys.path)
    with mock.patch.dict(sys.modules, _beam_with_recall(slow)):
        try:
            started = time.monotonic()
            out = h._beam_fallback("q")
            elapsed = time.monotonic() - started
        finally:
            release.set()
            sys.path[:] = saved
    assert out == []
    assert elapsed < 2.0
    assert h._fallback_abandoned is True


def test_fast_beam_fallback_returns_its_row_within_the_same_deadline():
    h = load_hook({"HOOK_FALLBACK_TIMEOUT": "0.2"})
    saved = list(sys.path)
    with mock.patch.dict(sys.modules, _beam_with_recall(
            lambda: [{"content": "in time", "score": 0.8, "importance": 0.5}])):
        try:
            out = h._beam_fallback("q")
        finally:
            sys.path[:] = saved
    assert out == [{"collection": "mnemosyne_beam", "score": 0.8, "importance": 0.5,
                    "fused": pytest.approx(0.4), "content": "in time"}]
    assert h._fallback_abandoned is False


_BEAM_PACKAGE = """
import threading, time

class BeamMemory:
    def __init__(self, session_id=None):
        pass

    def recall(self, query, **kw):
        DELAY = {delay}
        if DELAY:
            # daemon=False: a thread started from a daemon thread would inherit it
            threading.Thread(target=time.sleep, args=(DELAY,), daemon=False).start()
            time.sleep(DELAY)
        return [{{"content": "beam row", "score": 0.8, "importance": 0.5}}]
"""


def _run_script_with_beam(tmp_path, delay):
    """The hook as the host runs it, with no embedding backend and a BeamMemory on disk."""
    home = tmp_path / "home"
    core = home / ".hermes" / "mnemosyne" / "mnemosyne" / "core"
    core.mkdir(parents=True)
    (core.parent / "__init__.py").write_text("")
    (core / "__init__.py").write_text("")
    (core / "beam.py").write_text(_BEAM_PACKAGE.format(delay=delay))
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    env.update({"HOME": str(home), "USERPROFILE": str(home), "TEMP": str(tmp_path),
                "TMP": str(tmp_path), "TMPDIR": str(tmp_path),
                "LOCI_CONFIG": str(tmp_path / "absent.toml"),
                "OLLAMA_BASE_URL": "", "HOOK_FALLBACK_TIMEOUT": "0.3"})
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, str(HOOK_PATH)],
        input=json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "fix the bug"}),
        env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return context_of(done.stdout), time.monotonic() - started


def test_script_exits_at_once_when_it_abandons_the_fallback(tmp_path):
    context, elapsed = _run_script_with_beam(tmp_path, delay=30)
    assert context.startswith("[WARNING: memory grounding UNAVAILABLE this turn")
    assert elapsed < 15.0     # without os._exit the 30 s thread is waited for


def test_script_prints_the_fallback_row_when_it_is_in_time(tmp_path):
    context, _ = _run_script_with_beam(tmp_path, delay=0)
    assert "[mnemosyne-beam|0.80|retraction status unknown] beam row" in context.splitlines()


# ---------------------------------------------------------------------------
# automated prompts
# ---------------------------------------------------------------------------

AUTOMATED = [
    '<cross-session-message from="a">status</cross-session-message>',
    "<agent-message from=\"b\">done</agent-message>",
    "<task-notification>finished</task-notification>",
    "<system-reminder>note</system-reminder>",
    "[SYSTEM NOTIFICATION - NOT USER INPUT] tick",
    "Another Claude session sent a message: hello",
]


def _search_urls(hook, prompt, env=None):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    calls = fake_urlopen(hook, _hit_response([]))
    try:
        code, out = run_main(hook, {"hook_event_name": "UserPromptSubmit", "prompt": prompt},
                             env=env)
    finally:
        calls.stop()
    return code, out, sorted(c["url"].split("/")[-3] for c in calls)


ALL_THREE = ["loci_memory", "loci_sessions", "mnemosyne"]


@pytest.mark.parametrize("prompt", AUTOMATED)
def test_automated_prompt_prints_nothing_and_searches_nothing(hook, prompt):
    assert _search_urls(hook, prompt) == (0, "", [])


@pytest.mark.parametrize("prompt", AUTOMATED)
def test_automated_prompt_is_grounded_on_request(hook, prompt):
    code, out, searched = _search_urls(hook, prompt, env={"HOOK_GROUND_AUTOMATED": "1"})
    assert (code, searched) == (None, ALL_THREE)
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


@pytest.mark.parametrize("prompt", ["fix the bug", "why did <task-notification> fire?"])
def test_a_typed_prompt_is_grounded(hook, prompt):
    code, out, searched = _search_urls(hook, prompt)
    assert (code, searched) == (None, ALL_THREE)
    assert context_of(out) == hook.GROUNDING_DIRECTIVE


# ---------------------------------------------------------------------------
# recently injected hits
# ---------------------------------------------------------------------------

def _memory_point(pid, text, payload=None, score=0.9):
    return {"id": pid, "score": score,
            "payload": {"text": text, "numeric_confidence": 0.9, **(payload or {})}}


def _turn(hook, points, session="s-1", prompt="loader question", **env_points):
    """One main-session turn against a fake Qdrant; returns (context, urlopen calls).

    ``points`` answer loci_memory; keyword arguments answer other collections.
    """
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""

    def respond(req):
        parts = req.full_url.split("/")
        if parts[-1] != "search":
            return Resp({"result": True})
        col = parts[-3]
        return _hit_response(points if col == "loci_memory" else env_points.get(col, []))

    calls = fake_urlopen(hook, respond)
    try:
        payload = {"hook_event_name": "UserPromptSubmit", "prompt": prompt}
        if session:
            payload["session_id"] = session
        _, out = run_main(hook, payload)
    finally:
        calls.stop()
    return context_of(out), calls


def _lines(context):
    return [ln for ln in context.splitlines() if ln.startswith("[")
            and not ln.startswith("[GROUNDING") and not ln.startswith("[WARNING")]


ROW = _memory_point("p-1", "the loader reads two files")
ROW_LINE = "[loci-memory|0.90] the loader reads two files"


def test_same_hit_is_injected_once_per_session(hook):
    assert _lines(_turn(hook, [ROW])[0]) == [ROW_LINE]
    second, _ = _turn(hook, [ROW])
    assert second == hook.GROUNDING_DIRECTIVE
    assert _lines(_turn(hook, [ROW], session="s-2")[0]) == [ROW_LINE]


def test_recent_hit_returns_after_the_ttl(hook, own_temp_dir):
    t0 = 1_800_000_000.0
    seen = []
    for offset in (0, 1799, 1801):
        with mock.patch.object(hook.time, "time", lambda: t0 + offset):
            seen.append(_lines(_turn(hook, [ROW])[0]))
    assert seen == [[ROW_LINE], [], [ROW_LINE]]
    assert [p.name for p in own_temp_dir.iterdir()] == ["claude_hook_recent.json"]


@pytest.mark.parametrize("ttl,second", [("0", [ROW_LINE]), ("60", [])])
def test_recent_ttl_is_configurable(ttl, second):
    h = load_hook({"HOOK_RECENT_TTL_S": ttl})
    _turn(h, [ROW])
    assert _lines(_turn(h, [ROW])[0]) == second


def test_without_a_session_id_nothing_is_held_back(hook, own_temp_dir):
    assert _lines(_turn(hook, [ROW], session="")[0]) == [ROW_LINE]
    assert _lines(_turn(hook, [ROW], session="")[0]) == [ROW_LINE]
    assert list(own_temp_dir.iterdir()) == []


@pytest.mark.parametrize("junk", ["not json", "[1, 2]", '{"k": "not a time"}'])
def test_damaged_recent_cache_is_replaced(hook, own_temp_dir, junk):
    cache = own_temp_dir / "claude_hook_recent.json"
    cache.write_text(junk)
    assert _lines(_turn(hook, [ROW])[0]) == [ROW_LINE]
    assert len(json.loads(cache.read_text())) == 1
    assert _lines(_turn(hook, [ROW])[0]) == []


def test_failed_cache_write_keeps_the_old_file_and_no_temp_file(hook, own_temp_dir):
    cache = own_temp_dir / "claude_hook_recent.json"
    cache.write_text("{}")
    with mock.patch.object(hook.os, "replace", side_effect=PermissionError("held open")):
        assert _lines(_turn(hook, [ROW])[0]) == [ROW_LINE]
    assert cache.read_text() == "{}"
    assert [p.name for p in own_temp_dir.iterdir()] == ["claude_hook_recent.json"]


def test_a_recent_hit_gets_no_deposit(hook):
    hook.PHERO_DEPOSIT = 1.0
    assert len(_deposits(_turn(hook, [ROW])[1])) == 1
    assert _deposits(_turn(hook, [ROW])[1]) == []


# ---------------------------------------------------------------------------
# layer 1: the Qdrant filter
# ---------------------------------------------------------------------------

RETRACTED = {"key": "retracted", "match": {"value": True}}
SUPERSEDED = {"key": "resolution", "match": {"value": "superseded"}}


def _source(*names):
    return {"key": "source", "match": {"any": list(names)}}


def _filters(calls):
    return {c["url"].split("/")[-3]: c["body"].get("filter")
            for c in calls if c["url"].endswith("/search")}


@pytest.mark.parametrize("env,memory,mnemosyne", [
    ({}, [RETRACTED, SUPERSEDED, _source("reflection_loop_tick", "litellm")],
     [_source("loci-mcp")]),
    ({"HOOK_EXCLUDE_SOURCES": "a, b ,", "HOOK_EXCLUDE_SOURCES_MNEMOSYNE": "c"},
     [RETRACTED, SUPERSEDED, _source("a", "b")], [_source("c")]),
    ({"HOOK_EXCLUDE_SOURCES": "", "HOOK_EXCLUDE_SOURCES_MNEMOSYNE": ""},
     [RETRACTED, SUPERSEDED], None),
])
def test_filter_body_per_collection(env, memory, mnemosyne):
    _, calls = _turn(load_hook(env), [])
    assert _filters(calls) == {
        "loci_memory": {"must_not": memory},
        "mnemosyne": None if mnemosyne is None else {"must_not": mnemosyne},
        "loci_sessions": None,
    }


def test_filter_off_sends_no_filter_at_all():
    _, calls = _turn(load_hook({"HOOK_REVOCATION_FILTER": "0"}), [])
    assert _filters(calls) == {"loci_memory": None, "mnemosyne": None, "loci_sessions": None}


def test_subagent_search_sends_the_same_filter(hook):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    calls = fake_urlopen(hook, _hit_response([]))
    try:
        run_main(hook, {"hook_event_name": "SubagentStart", "prompt": "loader question",
                        "session_id": "subagent-1"})
    finally:
        calls.stop()
    assert _filters(calls) == {"loci_memory": {"must_not": [
        RETRACTED, SUPERSEDED, _source("reflection_loop_tick", "litellm")]}}


def _rejecting(reject):
    def respond(req):
        col = req.full_url.split("/")[-3]
        if col in reject:
            return urllib.error.HTTPError(req.full_url, 400, "bad filter", {}, None)
        return _hit_response([])
    return respond


@pytest.mark.parametrize("reject,failed", [(set(ALL_THREE), 3), ({"loci_memory"}, 1)])
def test_rejected_filter_is_reported_and_never_retried(hook, reject, failed):
    hook._embed = lambda t: [0.1]
    hook._load_rules_summary = lambda: ""
    hook._beam_fallback = lambda q: []
    calls = fake_urlopen(hook, _rejecting(reject))
    try:
        _, out = run_main(hook, {"hook_event_name": "UserPromptSubmit", "prompt": "q"})
    finally:
        calls.stop()
    assert sorted(c["url"].split("/")[-3] for c in calls) == ALL_THREE
    assert context_of(out).startswith(
        f"[WARNING: memory grounding INCOMPLETE this turn \u2014 {failed} of 3 ")


def test_search_filtered_returns_hits_and_the_failure_count(hook):
    def respond(req):
        col = req.full_url.split("/")[-3]
        if col == "mnemosyne":
            return OSError("down")
        return _hit_response([ROW] if col == "loci_memory" else [])

    calls = fake_urlopen(hook, respond)
    try:
        hits, failed = hook.search_filtered([0.1])
    finally:
        calls.stop()
    assert [(h["collection"], h["point_id"]) for h in hits] == [("loci_memory", "p-1")]
    assert failed == 1


# ---------------------------------------------------------------------------
# layer 2: the canonical list
# ---------------------------------------------------------------------------

def test_golden_text_hash(hook):
    """Pinned also in mcp/tests/test_revocation_list.py: the builder must agree."""
    assert hook.revocation.norm("A  Retracted   Claim ") == "a retracted claim"
    assert hook.revocation.text_hash("A  Retracted   Claim ") == "7236fa33ed5be47b"


def test_text_hash_covers_the_first_200_characters(hook):
    h = hook.revocation.text_hash
    assert h("x" * 200 + "tail") == h("x" * 200)
    assert h("x" * 199 + "y") != h("x" * 200)


@pytest.mark.parametrize("payload", [{}, {"id": "f-9"}])
def test_listed_point_id_or_payload_id_is_dropped(tmp_path, payload):
    listed = payload.get("id", "p-1")
    points = [_memory_point("p-1", "revoked words", payload),
              _memory_point("p-2", "live words", score=0.8)]
    h = load_hook({"LOCI_MEMORY_DIR": str(write_list(tmp_path, ids={listed: "s"}))})
    assert _lines(_turn(h, points)[0]) == ["[loci-memory|0.80] live words"]


def test_unlisted_id_is_kept(tmp_path):
    h = load_hook({"LOCI_MEMORY_DIR": str(write_list(tmp_path, ids={"other": "r"}))})
    assert _lines(_turn(h, [ROW])[0]) == [ROW_LINE]


def test_listed_text_is_dropped_from_an_idless_hit_only(tmp_path):
    words = "the loader reads two files"
    copy = [{"id": "mn-uuid", "score": 0.95, "payload": {"content": words, "importance": 0.9}}]
    h = load_hook({"LOCI_MEMORY_DIR": str(write_list(tmp_path, texts=[words]))})
    context, _ = _turn(h, [ROW], mnemosyne=copy)
    assert _lines(context) == [ROW_LINE]


def test_unlisted_idless_text_is_kept(tmp_path):
    copy = [{"id": "mn-uuid", "score": 0.95,
             "payload": {"content": "another memory", "importance": 0.9}}]
    h = load_hook({"LOCI_MEMORY_DIR": str(write_list(tmp_path, texts=["something else"]))})
    context, _ = _turn(h, [], mnemosyne=copy)
    assert _lines(context) == ["[mnemosyne|0.95] another memory"]


@pytest.mark.parametrize("collection", ["mnemosyne", "mnemosyne_sa", "mnemosyne_beam"])
def test_drop_revoked_matches_text_for_every_idless_source(hook, collection):
    listed = {"ids": {}, "text_hashes": {hook.revocation.text_hash("old claim")}}, "ok"
    hits = [{"collection": collection, "content": "  Old   CLAIM"},
            {"collection": collection, "content": "new claim"}]
    kept, status = hook.drop_revoked(hits, listed)
    assert ([h["content"] for h in kept], status) == (["new claim"], "ok")


@pytest.mark.parametrize("age_h,expected", [
    (None, "[mnemosyne|0.95|retraction status unknown] a memory"),
    (49, "[mnemosyne|0.95|retraction status unknown] a memory"),
    (1, "[mnemosyne|0.95] a memory"),
])
def test_idless_line_says_when_the_list_cannot_vouch_for_it(tmp_path, age_h, expected):
    memory = (tmp_path / "none" / "memory-sessions" if age_h is None
              else write_list(tmp_path, age_h=age_h))
    copy = [{"id": "mn-uuid", "score": 0.95,
             "payload": {"content": "a memory", "importance": 0.9}}]
    context, _ = _turn(load_hook({"LOCI_MEMORY_DIR": str(memory)}), [ROW], mnemosyne=copy)
    # A hit with an id is never marked: layer 1 covers it.
    assert sorted(_lines(context)) == sorted([expected, ROW_LINE])


def test_a_stale_list_still_revokes(tmp_path):
    memory = write_list(tmp_path, ids={"p-1": "r"}, age_h=200)
    context, _ = _turn(load_hook({"LOCI_MEMORY_DIR": str(memory)}), [ROW])
    assert _lines(context) == []


def test_filter_off_ignores_the_list(tmp_path):
    memory = write_list(tmp_path, ids={"p-1": "r"})
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_REVOCATION_FILTER": "0"})
    assert _lines(_turn(h, [ROW])[0]) == [ROW_LINE]
    assert h.drop_revoked([{"collection": "mnemosyne", "content": "x"}]) == (
        [{"collection": "mnemosyne", "content": "x"}], "off")


def test_list_is_found_beside_the_memory_dir_not_under_home(tmp_path):
    h = load_hook({"LOCI_MEMORY_DIR": str(tmp_path / "data" / "memory-sessions"),
                   "HOME": str(tmp_path / "home")})
    assert h.REVOCATION_LIST_PATH == tmp_path / "data" / "instrumentation" / "revoked.json"


@pytest.mark.parametrize("text", [
    "not json", "[]", "{}", '{"schema": 2, "ids": {}, "text_hashes": []}',
    '{"schema": 1, "ids": [], "text_hashes": []}', '{"schema": 1, "ids": {}}',
])
def test_unrecognised_list_is_missing(hook, tmp_path, text):
    path = tmp_path / "revoked.json"
    path.write_text(text)
    assert hook.revocation.load_list(path) == ({"ids": {}, "text_hashes": set()}, "missing")


@pytest.mark.parametrize("built,status", [
    ("2026-01-03T00:00:00+00:00", "ok"), ("2026-01-03T00:00:00", "ok"),
    ("2026-01-01T00:00:00+00:00", "ok"), ("2025-12-31T23:59:59+00:00", "stale"),
    ("yesterday", "stale"),
])
def test_list_age_limit_is_48_hours(hook, tmp_path, built, status):
    path = tmp_path / "revoked.json"
    path.write_text(json.dumps({"schema": 1, "built_ts": built, "ids": {"a": "r"},
                                "text_hashes": ["h"]}))
    now = datetime(2026, 1, 3, tzinfo=timezone.utc).timestamp()
    assert hook.revocation.load_list(path, now=now) == (
        {"ids": {"a": "r"}, "text_hashes": {"h"}}, status)


def test_subagent_drops_a_listed_hit(tmp_path):
    memory = write_list(tmp_path, ids={"p-1": "r"})
    h = load_hook({"LOCI_MEMORY_DIR": str(memory)})
    h._embed = lambda t: [0.1]
    h._load_rules_summary = lambda: ""
    calls = fake_urlopen(h, _hit_response(
        [ROW, _memory_point("p-2", "live words", score=0.8)]))
    try:
        _, out = run_main(h, {"hook_event_name": "SubagentStart", "prompt": "q",
                              "session_id": "subagent-1"})
    finally:
        calls.stop()
    assert _lines(context_of(out)) == ["[loci-memory|0.80] live words"]


# ---------------------------------------------------------------------------
# inject mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("session", ["s-1", "subagent-1"])
def test_inject_mode_off_emits_no_memory_lines_and_searches_nothing(session):
    h = load_hook({"HOOK_INJECT_MODE": "off"})
    context, calls = _turn(h, [ROW], session=session)
    assert context == h.GROUNDING_DIRECTIVE
    assert calls == []


def test_inject_mode_advisory_emits_the_line():
    context, _ = _turn(load_hook({"HOOK_INJECT_MODE": "advisory"}), [ROW])
    assert _lines(context) == [ROW_LINE]


# ---------------------------------------------------------------------------
# pheromone is opt-in
# ---------------------------------------------------------------------------

def _deposits(calls):
    return [c["body"]["points"] for c in calls if c["url"].endswith("/points/payload")]


TWO_ROWS = [ROW, _memory_point("p-2", "a different subject entirely", score=0.8)]


def test_default_run_writes_no_payload(hook):
    context, calls = _turn(hook, TWO_ROWS)
    assert len(_lines(context)) == 2
    assert _deposits(calls) == []


def test_opted_in_deposit_writes_once_per_selected_hit():
    h = load_hook({"HOOK_PHERO_DEPOSIT": "1.0"})
    _, calls = _turn(h, TWO_ROWS)
    assert sorted(_deposits(calls)) == [["p-1"], ["p-2"]]


def test_default_score_ignores_stored_pheromone(hook):
    now = 1_000_000.0
    plain = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {}}
    hot = {"score": 0.0, "importance": 0.0, "fused": 0.0, "payload": {"pheromone": 3.0}}
    assert hook._multi_signal_score(hot, now) == hook._multi_signal_score(plain, now)


# ---------------------------------------------------------------------------
# deployment
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("bash") is None, reason="install.sh is a bash script")
def test_install_sh_deploys_a_hook_that_still_imports(box, tmp_path):
    dest = tmp_path / "installed"
    install = HOOK_PATH.with_name("install.sh")
    done = subprocess.run(
        [shutil.which("bash"), str(install)], capture_output=True, text=True, timeout=60,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path),
             "CLAUDE_HOOKS_DIR": str(dest),
             "CLAUDE_SETTINGS": str(tmp_path / "settings.json")})
    assert done.returncode == 0, done.stderr
    assert box.resolve(hook_path=dest / HOOK_PATH.name) == UNRESOLVED


# ---------------------------------------------------------------------------
# injection log
# ---------------------------------------------------------------------------

PROMPT = "tell zeppelin status"
ALPHA = "kestrel nests above the northern gate"
LANTERN = "harbour lantern burns whale oil"
VIOLIN = "quartz violin hums in winter"
TEAPOT = "copper teapot sits on the sill"
RETRACTED_TEXT = "retracted marmalade statement"
SUPERSEDED_TEXT = "superseded porcupine statement"
OLD_CLAIM = "An old   Mnemosyne claim"
SESSION_HASH = "6a840baf5d8c3ff2"  # sha256(b"s-1")[:16]
NO_DROPS = {"retracted": 0, "superseded": 0, "text_match": 0, "source": {}}


def _log_file(memory_dir):
    return pathlib.Path(memory_dir).parent / "instrumentation" / "memory_use_hook.jsonl"


def _rows(memory_dir):
    return [json.loads(ln) for ln in _log_file(memory_dir).read_text("utf-8").splitlines()]


def _strip_volatile(rows):
    """Check the per-run values' shape, then remove them."""
    assert rows[0]["event_id"] == rows[-1]["event_id"]
    for row in rows:
        assert re.fullmatch(r"[0-9a-f]{16}", row.pop("event_id"))
        assert datetime.fromisoformat(row.pop("ts")).utcoffset() == timedelta(0)
    return rows


def _script_sha():
    return hashlib.sha256(HOOK_PATH.read_bytes()).hexdigest()[:12]


def _candidate(c, pid, th, s, ms, rank, inv="", src="", tier="", explored=False):
    return {"c": c, "id": pid, "inv": inv, "src": src, "tier": tier, "th": th, "s": s, "ms": ms,
            "ph": 0.0, "sel": rank is not None, "rank": rank, "explored": explored}


def _start(event="UserPromptSubmit", session=SESSION_HASH):
    return {"schema": 1, "event": "turn_start", "session": session, "host_event": event}


def _end(outcome, event="UserPromptSubmit", session=SESSION_HASH, **over):
    row = {"schema": 1, "event": "turn_end", "session": session, "host_event": event,
           "observer": event == "UserPromptSubmit", "hook_sha": _script_sha(), "arm": "A",
           "ranker": "v3", "block_format": 1, "outcome": outcome, "reason": "",
           "revocation": {"list": "ok", "dropped": NO_DROPS}, "fallback": False,
           "epsilon": 0.05, "pool_size": 0, "candidates": []}
    row.update(over)
    return row


def _acceptance_turn(tmp_path, monkeypatch, env=None):
    """One turn with three listed ids, one listed id-less text and one hit too many."""
    monkeypatch.setattr(random, "random", lambda: 0.99)  # no exploration
    memory = write_list(tmp_path, ids={"f-ret": "r", "f-sup": "s", "f-sup2": "s"},
                        texts=["an old mnemosyne claim"])
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), **(env or {})})
    points = [
        _memory_point("f-a", ALPHA, {"investigation_id": "inv-alpha", "source": "investigation_store",
                                     "evidence_provenance_tier": "tool_verified"}),
        _memory_point("f-b", LANTERN, score=0.8),
        _memory_point("f-c", TEAPOT, score=0.6),
        _memory_point("f-ret", RETRACTED_TEXT, score=0.97),
        _memory_point("f-sup", SUPERSEDED_TEXT, score=0.96),
        _memory_point("f-sup2", SUPERSEDED_TEXT + " again", score=0.95),
    ]
    mnemosyne = [
        {"id": "mn-1", "score": 0.85, "payload": {"content": VIOLIN, "importance": 0.9,
                                                  "source": "note"}},
        {"id": "mn-2", "score": 0.95, "payload": {"content": OLD_CLAIM, "importance": 0.9}},
    ]
    context, _ = _turn(h, points, prompt=PROMPT, mnemosyne=mnemosyne)
    return memory, context


def test_one_turn_writes_exactly_these_two_rows(tmp_path, monkeypatch):
    memory, context = _acceptance_turn(tmp_path, monkeypatch)
    assert _lines(context) == [f"[loci-memory|0.90] {ALPHA}", f"[mnemosyne|0.85] {VIOLIN}",
                               f"[loci-memory|0.80] {LANTERN}"]
    assert _strip_volatile(_rows(memory)) == [
        _start(),
        _end("injected", pool_size=4,
             revocation={"list": "ok", "dropped": {"retracted": 1, "superseded": 2,
                                                   "text_match": 1, "source": {}}},
             candidates=[
                 _candidate("loci_memory", "f-a", "0cb1ab16215e000a", 0.9, 0.7, 0,
                            inv="inv-alpha", src="investigation_store", tier="tool_verified"),
                 _candidate("mnemosyne", "", "de26500750d73d09", 0.85, 0.6775, 1, src="note"),
                 _candidate("loci_memory", "f-b", "d9db105d1e2b5a4a", 0.8, 0.655, 2),
                 _candidate("loci_memory", "f-c", "8d650fa56bce3fd2", 0.6, 0.565, None),
             ]),
    ]


def test_no_prompt_or_candidate_text_reaches_the_log(tmp_path, monkeypatch):
    memory, context = _acceptance_turn(tmp_path, monkeypatch)
    assert ALPHA in context  # the text was there to be logged
    text = _log_file(memory).read_text("utf-8").lower()
    for secret in (ALPHA, LANTERN, VIOLIN, TEAPOT, RETRACTED_TEXT, SUPERSEDED_TEXT, OLD_CLAIM,
                   PROMPT, "kestrel", "zeppelin", "marmalade", "s-1\""):
        assert secret.lower() not in text
    assert text.count("\n") == 2


def _many_points(n):
    return [_memory_point(f"p-{i:02d}", f"word{i:02d}alpha", score=(99 - i) / 100) for i in range(n)]


@pytest.mark.parametrize("epsilon,injected,logged", [
    ("1", ["p-00", "p-01", "p-19"], [f"p-{i:02d}" for i in range(15)] + ["p-19"]),
    ("0", ["p-00", "p-01", "p-02"], [f"p-{i:02d}" for i in range(16)]),
])
def test_sixteen_candidates_keep_the_injected_and_explored_ones(tmp_path, monkeypatch, epsilon,
                                                                 injected, logged):
    monkeypatch.setattr(random, "random", lambda: 0.0)
    monkeypatch.setattr(random, "choice", lambda seq: seq[-1])
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_PHERO_EPSILON": epsilon})
    _turn(h, _many_points(20))
    end = _rows(memory)[-1]
    assert (end["epsilon"], end["pool_size"]) == (float(epsilon), 20)
    assert [c["id"] for c in end["candidates"]] == logged
    assert [c["id"] for c in sorted((c for c in end["candidates"] if c["sel"]),
                                    key=lambda c: c["rank"])] == injected
    assert [c["id"] for c in end["candidates"] if c["explored"]] == (
        ["p-19"] if epsilon == "1" else [])


def test_the_pheromone_share_of_the_score_is_logged(tmp_path):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_PHERO_BETA": "0.08"})
    _turn(h, [_memory_point("p-1", ALPHA, {"pheromone": 3.0})])
    [candidate] = _rows(memory)[-1]["candidates"]
    assert (candidate["ph"], candidate["ms"]) == (0.1109, 0.8109)  # 0.08 * ln(4), 0.7 + that


@pytest.mark.parametrize("event", ["SubagentStart", "UserPromptSubmit"])
def test_subagent_turn(tmp_path, event):
    """SubagentStart rows have no use observer; the twin payload event is the control."""
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory)})
    h._embed = lambda t: [0.1]
    h._load_rules_summary = lambda: ""
    calls = fake_urlopen(h, _hit_response([_memory_point("p-1", ALPHA),
                                           _memory_point("p-2", LANTERN, score=0.8),
                                           _memory_point("p-3", TEAPOT, score=0.6)]))
    try:
        run_main(h, {"hook_event_name": event, "prompt": PROMPT, "session_id": "s-1"},
                 env={"HERMES_SUBAGENT": "1"} if event == "SubagentStart" else {})
    finally:
        calls.stop()
    rows = _strip_volatile(_rows(memory))
    assert rows[0] == _start(event)
    assert (rows[1]["observer"], rows[1]["outcome"]) == (event == "UserPromptSubmit", "injected")
    if event == "SubagentStart":
        assert (rows[1]["epsilon"], rows[1]["pool_size"]) == (0.0, 3)
        assert [(c["id"], c["sel"], c["rank"]) for c in rows[1]["candidates"]] == [
            ("p-1", True, 0), ("p-2", True, 1), ("p-3", False, None)]


@pytest.mark.parametrize("payload,env,reason,printed", [
    ({"hook_event_name": "SubagentStart"}, {}, "no_prompt", False),
    ({"hook_event_name": "UserPromptSubmit", "prompt": "  "}, {}, "no_prompt", False),
    ({"hook_event_name": "UserPromptSubmit", "prompt": "<task-notification>x"}, {},
     "automated", False),
    ({"hook_event_name": "UserPromptSubmit", "prompt": "/help"}, {}, "navigation", False),
    ({"hook_event_name": "UserPromptSubmit", "prompt": "q"}, {"HOOK_INJECT_MODE": "off"},
     "inject_off", True),
])
def test_skipped_turns_say_why(tmp_path, payload, env, reason, printed):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), **env})
    h._load_rules_summary = lambda: ""
    _, out = run_main(h, {**payload, "session_id": "s-1"})
    assert bool(out) is printed
    event = payload["hook_event_name"]
    assert _strip_volatile(_rows(memory)) == [
        _start(event),
        _end("skipped", event, reason=reason, revocation={"list": "", "dropped": NO_DROPS},
             epsilon=0.0),
    ]


def _scenario(name, h):
    """Drive one outcome; returns the hook's stdout."""
    h._load_rules_summary = lambda: ""
    h._embed = lambda t: None if name in ("unavailable", "fallback", "sub_unavailable") else [0.1]
    h._beam_fallback = lambda q: (
        [{"collection": "mnemosyne_beam", "score": 0.8, "importance": 0.5, "fused": 0.4,
          "content": VIOLIN}] if name in ("fallback", "all_down") else [])

    def respond(req):
        col = req.full_url.split("/")[-3]
        if name == "all_down" or (name == "incomplete" and col == "loci_memory"):
            return OSError("down")
        hit = name in ("injected", "sub_injected") and col == "loci_memory"
        return _hit_response([_memory_point("p-1", ALPHA)] if hit else [])

    calls = fake_urlopen(h, respond)
    event = "SubagentStart" if name.startswith("sub_") else "UserPromptSubmit"
    try:
        _, out = run_main(h, {"hook_event_name": event, "prompt": PROMPT, "session_id": "s-1"})
    finally:
        calls.stop()
    return out


SCENARIOS = {  # name: (outcome, fallback, candidate ids)
    "injected": ("injected", False, ["p-1"]),
    "no_match": ("no_match", False, []),
    "incomplete": ("incomplete", False, []),
    "unavailable": ("unavailable", True, []),
    "fallback": ("injected", True, [""]),
    "all_down": ("injected", True, [""]),
    "sub_injected": ("injected", False, ["p-1"]),
    "sub_no_match": ("no_match", False, []),
    "sub_unavailable": ("unavailable", True, []),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_outcome_of_the_turn(tmp_path, name):
    memory = write_list(tmp_path)
    _scenario(name, load_hook({"LOCI_MEMORY_DIR": str(memory)}))
    start, end = _rows(memory)
    assert (start["event"], end["event"]) == ("turn_start", "turn_end")
    assert (end["outcome"], end["fallback"], [c["id"] for c in end["candidates"]]) == SCENARIOS[name]
    assert end["revocation"]["list"] == "ok"


def test_an_unscored_fallback_row_has_no_ranker_score(tmp_path):
    memory = write_list(tmp_path)
    _scenario("fallback", load_hook({"LOCI_MEMORY_DIR": str(memory)}))
    assert _rows(memory)[-1]["candidates"] == [
        _candidate("mnemosyne_beam", "", "de26500750d73d09", 0.8, None, 0)]


@pytest.mark.parametrize("name", SCENARIOS)
def test_logging_does_not_change_stdout(tmp_path, name):
    outputs = {}
    for flag in ("1", "0"):
        memory = write_list(tmp_path / flag)
        h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_USE_LOG": flag,
                       "HOOK_RECENT_TTL_S": "0"})
        outputs[flag] = _scenario(name, h).encode("utf-8")
        assert _log_file(memory).exists() is (flag == "1")
    assert outputs["1"] == outputs["0"]
    assert outputs["1"].startswith(b'{"hookSpecificOutput"')


def test_a_hit_held_back_as_recent_is_logged_as_not_injected(tmp_path):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory)})
    _turn(h, [ROW])
    _turn(h, [ROW])
    ends = [r for r in _rows(memory) if r["event"] == "turn_end"]
    assert [(e["outcome"], e["pool_size"], e["candidates"][0]["sel"], e["candidates"][0]["rank"])
            for e in ends] == [("injected", 1, True, 0), ("no_match", 1, False, None)]
    assert len({e["event_id"] for e in ends}) == 2


@pytest.mark.parametrize("age_h,env,status", [
    (None, {}, "missing"), (49, {}, "stale"), (1, {}, "ok"),
    (1, {"HOOK_REVOCATION_FILTER": "0"}, "off"),
])
def test_revocation_list_status_is_logged(tmp_path, age_h, env, status):
    memory = (tmp_path / "none" / "memory-sessions" if age_h is None
              else write_list(tmp_path, age_h=age_h))
    _turn(load_hook({"LOCI_MEMORY_DIR": str(memory), **env}), [ROW])
    assert _rows(memory)[-1]["revocation"] == {"list": status, "dropped": NO_DROPS}


def test_a_hermes_turn_is_not_logged(tmp_path, capsys):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory)})
    _stub(h)
    _, out = run_main(h, {"hook_event_name": "pre_llm_call", "extra": {"user_message": "q"}})
    assert list(json.loads(out)) == ["context"]
    assert not _log_file(memory).exists()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("flag,written", [("0", False), ("1", True)])
def test_hook_use_log_0_turns_the_log_off(tmp_path, capsys, flag, written):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_USE_LOG": flag})
    _turn(h, [ROW])
    assert _log_file(memory).exists() is written
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("configured", [False, True])
def test_the_log_needs_loci_memory_dir_and_never_uses_home(tmp_path, configured):
    home = tmp_path / "home"
    home.mkdir()
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    env.update({"HOME": str(home), "USERPROFILE": str(home), "TEMP": str(tmp_path),
                "TMP": str(tmp_path), "TMPDIR": str(tmp_path),
                "LOCI_CONFIG": str(tmp_path / "absent.toml"), "OLLAMA_BASE_URL": ""})
    if configured:
        env["LOCI_MEMORY_DIR"] = str(home / ".loci" / "memory-sessions")
    done = subprocess.run(
        [sys.executable, str(HOOK_PATH)], env=env, capture_output=True, text=True, timeout=60,
        input=json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "fix the bug"}))
    assert done.returncode == 0, done.stderr
    assert context_of(done.stdout).startswith("[WARNING: memory grounding UNAVAILABLE")
    written = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("memory_use_hook*")]
    if configured:
        assert sorted(written) == ["home/.loci/instrumentation/memory_use_hook.jsonl",
                                   "home/.loci/instrumentation/memory_use_hook.jsonl.lock"]
        assert done.stderr == ""
        rows = _rows(home / ".loci" / "memory-sessions")
        assert [r["event"] for r in rows] == ["turn_start", "turn_end"]
        assert (rows[1]["outcome"], rows[1]["hook_sha"]) == ("unavailable", _script_sha())
    else:
        assert written == []
        assert done.stderr.splitlines() == [
            "pre_llm_grounding: LOCI_MEMORY_DIR is not set, injection log off"]


@pytest.mark.parametrize("blocked", ["instrumentation/memory_use_hook.jsonl", "instrumentation"])
def test_an_unwritable_log_still_injects(tmp_path, blocked):
    memory = tmp_path / "loci" / "memory-sessions"
    target = tmp_path / "loci" / blocked
    target.parent.mkdir(parents=True)
    if blocked == "instrumentation":
        target.write_text("a file where the directory belongs")
    else:
        target.mkdir()
    h = load_hook({"LOCI_MEMORY_DIR": str(memory)})
    context, _ = _turn(h, [ROW])
    assert _lines(context) == [ROW_LINE]


def test_log_rotates_past_8_mib_and_keeps_4(tmp_path):
    h = load_hook()
    assert (h.USE_LOG_MAX_BYTES, h.USE_LOG_KEEP) == (8388608, 4)
    path = tmp_path / "instrumentation" / "memory_use_hook.jsonl"
    path.parent.mkdir()
    line = b'{"n":0}\n'
    path.write_bytes(b"x" * (8388608 - len(line)))
    h._append_log_row(path, {"n": 0})  # exactly at the limit: no rotation
    assert path.stat().st_size == 8388608
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "memory_use_hook.jsonl", "memory_use_hook.jsonl.lock"]
    h._append_log_row(path, {"n": 1})  # one row past it
    assert path.read_bytes() == b'{"n":1}\n'
    assert path.with_name(path.name + ".1").stat().st_size == 8388608

    h.USE_LOG_MAX_BYTES = len(line)    # every further row fills a file
    for n in range(2, 8):
        h._append_log_row(path, {"n": n})
    name = "memory_use_hook.jsonl"
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == {
        f"{name}.lock": b"",
        name: b'{"n":7}\n', f"{name}.1": b'{"n":6}\n', f"{name}.2": b'{"n":5}\n',
        f"{name}.3": b'{"n":4}\n', f"{name}.4": b'{"n":3}\n'}


# ---------------------------------------------------------------------------
# finding tags (HOOK_BLOCK_TAGS)
# ---------------------------------------------------------------------------

FINDING = "5c9cdbd5-1111-4222-8333-444455556666"
OTHER_FINDING = "a1b2c3d4-9999-4888-8777-666655554444"
FOOTER = ("Use mcp_mnemosyne_mnemosyne_recall for full content if relevant. "
          "Disclose recalled context to the user if it changes your answer.")
TAGGED_FOOTER = FOOTER + " If a recalled item changes your answer, name its tag."


def _tag_turn(tmp_path, env, mnemosyne=None):
    """One turn over two findings and one id-less note; returns (memory dir, context)."""
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_PHERO_EPSILON": "0", **env})
    note = [{"id": "mn-1", "score": 0.85,
             "payload": {"content": VIOLIN, "importance": 0.9}}]
    context, _ = _turn(h, [_memory_point(FINDING, ALPHA),
                           _memory_point(OTHER_FINDING, LANTERN, score=0.8)],
                       prompt=PROMPT, mnemosyne=note if mnemosyne is None else mnemosyne)
    return memory, context


def _block(lines, footer):
    return "\n".join([f'MEMORY MATCH (3 results from 3 Qdrant collections) for "{PROMPT}":',
                      *lines, footer])


@pytest.mark.parametrize("env", [{}, {"HOOK_BLOCK_TAGS": "0"}, {"HOOK_BLOCK_TAGS": ""},
                                 {"HOOK_BLOCK_TAGS": "true"}])
def test_tags_off_leaves_the_block_and_format_as_they_were(tmp_path, env):
    memory, context = _tag_turn(tmp_path, env)
    assert context == _block([f"[loci-memory|0.90] {ALPHA}", f"[mnemosyne|0.85] {VIOLIN}",
                              f"[loci-memory|0.80] {LANTERN}"], FOOTER)
    assert _rows(memory)[-1]["block_format"] == 1


def test_tags_on_marks_each_line_that_has_a_finding_id(tmp_path):
    memory, context = _tag_turn(tmp_path, {"HOOK_BLOCK_TAGS": "1"})
    assert context == _block([f"[loci-memory|0.90|f:5c9cdbd5] {ALPHA}",
                              f"[mnemosyne|0.85] {VIOLIN}",
                              f"[loci-memory|0.80|f:a1b2c3d4] {LANTERN}"], TAGGED_FOOTER)
    end = _rows(memory)[-1]
    assert end["block_format"] == 2
    assert [c["id"] for c in end["candidates"]] == [FINDING, "", OTHER_FINDING]


def test_a_mnemosyne_row_that_names_its_finding_is_tagged(tmp_path):
    note = [{"id": "mn-1", "score": 0.85, "payload": {
        "content": VIOLIN, "importance": 0.9, "finding_id": "0badcafe-0000"}}]
    _, context = _tag_turn(tmp_path, {"HOOK_BLOCK_TAGS": "1"}, mnemosyne=note)
    assert _lines(context)[1] == f"[mnemosyne|0.85|f:0badcafe] {VIOLIN}"


def test_the_tag_follows_the_retraction_unknown_mark(hook):
    hook.BLOCK_TAGS = True
    hit = {"collection": "mnemosyne", "score": 0.7, "content": VIOLIN,
           "payload": {"finding_id": FINDING}, "retraction_unknown": True}
    block = hook._format_results([hit], "q", False)
    assert block.splitlines()[1] == (
        f"[mnemosyne|0.70|retraction status unknown|f:5c9cdbd5] {VIOLIN}")


# ---------------------------------------------------------------------------
# ranker A/B (HOOK_AB_VARIANT)
# ---------------------------------------------------------------------------

ARM_B_SESSION = "s-1"  # sha256 starts 6a840baf, odd
ARM_A_SESSION = "s-3"  # sha256 starts 8252abfa, even


def _ab_turn(tmp_path, env, session, points):
    """One logged turn; returns (memory dir, context, urlopen calls, turn_end row)."""
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_PHERO_EPSILON": "0",
                   "HOOK_RECENT_TTL_S": "0", **env})
    context, calls = _turn(h, points, session=session)
    return memory, context, calls, _rows(memory)[-1]


def _deposit_bodies(calls):
    return [c["body"] for c in calls if c["url"].endswith("/points/payload")]


def _arm_fields(row):
    return {k: row[k] for k in ("arm", "ranker", "variant", "arm_p", "prior") if k in row}


def _write_prior(tmp_path, ids, age_days=0.0):
    path = tmp_path / "loci" / "instrumentation" / "use_prior.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    fitted = datetime.now(timezone.utc) - timedelta(days=age_days)
    path.write_text(json.dumps({"schema": 1, "fitted_ts": fitted.isoformat(), "ids": ids}),
                    encoding="utf-8")


PHERO_POINTS = [_memory_point("p-1", ALPHA, {"pheromone": 3.0})]


@pytest.mark.parametrize("session", [ARM_A_SESSION, ARM_B_SESSION])
def test_no_variant_keeps_every_session_on_the_current_ranker(tmp_path, session):
    _, _, calls, end = _ab_turn(tmp_path, {}, session, PHERO_POINTS)
    assert _arm_fields(end) == {"arm": "A", "ranker": "v3"}
    assert [(c["ms"], c["ph"]) for c in end["candidates"]] == [(0.7, 0.0)]
    assert _deposit_bodies(calls) == []


@pytest.mark.parametrize("session,fields,score,deposited", [
    (ARM_A_SESSION, {"arm": "A", "ranker": "v3", "variant": "v3+phero", "arm_p": 0.5},
     (0.7, 0.0), []),
    (ARM_B_SESSION, {"arm": "B", "ranker": "v3+phero", "variant": "v3+phero", "arm_p": 0.5},
     (0.8109, 0.1109), [4.0]),  # 0.08 * ln(4); 3.0 + 1.0
])
def test_phero_variant_boosts_and_deposits_only_in_arm_b(tmp_path, session, fields, score,
                                                         deposited):
    _, _, calls, end = _ab_turn(tmp_path, {"HOOK_AB_VARIANT": "v3+phero"}, session, PHERO_POINTS)
    assert _arm_fields(end) == fields
    assert [(c["ms"], c["ph"]) for c in end["candidates"]] == [score]
    assert [d["payload"]["pheromone"] for d in _deposit_bodies(calls)] == deposited


def test_phero_variant_holds_arm_a_off_even_when_the_settings_turn_pheromone_on(tmp_path):
    env = {"HOOK_AB_VARIANT": "v3+phero", "HOOK_PHERO_BETA": "0.08", "HOOK_PHERO_DEPOSIT": "1.0"}
    _, _, calls, end = _ab_turn(tmp_path, env, ARM_A_SESSION, PHERO_POINTS)
    assert [(c["ms"], c["ph"]) for c in end["candidates"]] == [(0.7, 0.0)]
    assert _deposit_bodies(calls) == []


PRIOR_POINTS = [_memory_point("f-often-unused", ALPHA),
                _memory_point("f-often-used", LANTERN, score=0.8)]
PRIOR_IDS = {"f-often-unused": {"uses": 0, "injections": 95},   # p 0.01 -> 0.856
             "f-often-used": {"uses": 3, "injections": 3}}      # p 0.5  -> 1.15
UNWEIGHTED = [f"[loci-memory|0.90] {ALPHA}", f"[loci-memory|0.80] {LANTERN}"]


@pytest.mark.parametrize("session,arm,ranker,lines,scores", [
    (ARM_A_SESSION, "A", "v3", UNWEIGHTED, [0.7, 0.655]),
    (ARM_B_SESSION, "B", "v3+use_prior", UNWEIGHTED[::-1], [0.709, 0.6417]),
])
def test_use_prior_variant_reweights_arm_b_only(tmp_path, session, arm, ranker, lines, scores):
    _write_prior(tmp_path, PRIOR_IDS)
    _, context, calls, end = _ab_turn(tmp_path, {"HOOK_AB_VARIANT": "v3+use_prior"}, session,
                                      PRIOR_POINTS)
    assert _lines(context) == lines
    assert _arm_fields(end) == {"arm": arm, "ranker": ranker, "variant": "v3+use_prior",
                                "arm_p": 0.5, "prior": "ok"}
    assert [c["ms"] for c in end["candidates"]] == scores
    assert _deposit_bodies(calls) == []


@pytest.mark.parametrize("age_days,status,lines", [
    (13.9, "ok", UNWEIGHTED[::-1]), (14.1, "stale", UNWEIGHTED), (None, "missing", UNWEIGHTED),
])
def test_a_stale_or_missing_prior_is_ignored(tmp_path, age_days, status, lines):
    if age_days is not None:
        _write_prior(tmp_path, PRIOR_IDS, age_days=age_days)
    _, context, _, end = _ab_turn(tmp_path, {"HOOK_AB_VARIANT": "v3+use_prior"}, ARM_B_SESSION,
                                  PRIOR_POINTS)
    assert (end["prior"], _lines(context)) == (status, lines)


@pytest.mark.parametrize("content", [
    "not json", "[]", '{"ids": {}}', '{"fitted_ts": "soon", "ids": {}}',
    '{"fitted_ts": "2099-01-01T00:00:00+00:00", "ids": {"a": {"uses": -5, "injections": -5}}}',
])
def test_an_unreadable_prior_file_reads_as_missing(tmp_path, content):
    path = tmp_path / "use_prior.json"
    h = load_hook({"LOCI_MEMORY_DIR": str(tmp_path / "memory-sessions")})
    h.USE_PRIOR_PATH = path
    path.write_text(content, encoding="utf-8")
    assert h._load_use_prior() == (None, "missing")
    path.write_text('{"fitted_ts": "2099-01-01T00:00:00Z", '
                    '"ids": {"a": {"uses": 1, "injections": 2}}}', encoding="utf-8")
    assert h._load_use_prior() == ({"a": (1, 2)}, "ok")


@pytest.mark.parametrize("prior,multiplier", [
    (0.2, 0.97), (0.3, 1.03), (0.5, 1.15), (1.0, 1.15), (0.0, 0.85), (-1.0, 0.85),
])
def test_prior_multiplier_and_its_clamps(hook, prior, multiplier):
    assert hook._prior_multiplier(prior) == pytest.approx(multiplier, abs=1e-12)


def test_use_prior_is_the_smoothed_rate(hook):
    assert hook._use_prior({"a": (2, 3)}, "a") == 3 / 8
    assert hook._use_prior({"a": (2, 3)}, "never-injected") == 0.2


@pytest.mark.parametrize("session,arm", [
    ("s-1", "B"), ("s-2", "A"), ("s-3", "A"), ("s-4", "A"), ("", "A"),
])
def test_a_session_maps_to_its_arm(session, arm):
    h = load_hook({"HOOK_AB_VARIANT": "v3+phero"})
    ranker = h._ranker_for(session, True)
    assert (ranker.arm, ranker.variant) == (arm, "v3+phero" if session else "")


def test_a_turn_that_is_not_logged_stays_on_the_current_ranker(tmp_path):
    memory = write_list(tmp_path)
    env = {"LOCI_MEMORY_DIR": str(memory), "HOOK_AB_VARIANT": "v3+phero", "HOOK_PHERO_EPSILON": "0"}
    deposits = {}
    for flag in ("0", "1"):
        h = load_hook({**env, "HOOK_USE_LOG": flag, "HOOK_RECENT_TTL_S": "0"})
        _, calls = _turn(h, PHERO_POINTS, session=ARM_B_SESSION)
        deposits[flag] = len(_deposit_bodies(calls))
    assert deposits == {"0": 0, "1": 1}


def test_a_subagent_turn_runs_its_sessions_arm(tmp_path):
    memory = write_list(tmp_path)
    h = load_hook({"LOCI_MEMORY_DIR": str(memory), "HOOK_AB_VARIANT": "v3+phero"})
    h._embed = lambda t: [0.1]
    h._load_rules_summary = lambda: ""
    calls = fake_urlopen(h, _hit_response(PHERO_POINTS))
    try:
        run_main(h, {"hook_event_name": "SubagentStart", "prompt": PROMPT,
                     "session_id": ARM_B_SESSION}, env={"HERMES_SUBAGENT": "1"})
    finally:
        calls.stop()
    end = _rows(memory)[-1]
    assert (end["arm"], end["observer"], [c["ms"] for c in end["candidates"]]) == (
        "B", False, [0.8109])


def test_an_unknown_variant_is_said_and_ignored(tmp_path, capsys):
    _, _, calls, end = _ab_turn(tmp_path, {"HOOK_AB_VARIANT": "v3-nophero"}, ARM_B_SESSION,
                                PHERO_POINTS)
    assert _arm_fields(end) == {"arm": "A", "ranker": "v3"}
    assert _deposit_bodies(calls) == []
    assert ("pre_llm_grounding: unknown HOOK_AB_VARIANT, every session stays in arm A"
            in capsys.readouterr().err)


# -- concurrent writers --------------------------------------------------------
# The hook and session_end_sync.py lock through log_lock.py. The Windows wrapper is
# installed alone and so carries its own copy.

WRAPPER_PATH = HOOK_PATH.with_name("run_hook_windows.py")


def _writer(which, monkeypatch):
    """(the module that owns the lock, write one row to ``log``)."""
    if which == "hook":
        hook = load_hook()
        owner = hook.log_lock
        write = lambda log: hook._append_log_row(log, {"event": "turn_end"})
    else:
        spec = importlib.util.spec_from_file_location("_run_hook_windows_uut", WRAPPER_PATH)
        owner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(owner)
        write = lambda log: owner.log_unreachable(
            {"LOCI_MEMORY_DIR": str(log.parent.parent / "memory-sessions")}, False)
    assert (owner.LOG_LOCK_WAIT_S, owner.LOG_LOCK_STALE_S) == (2.0, 1.0)

    return owner, write


def _limits(monkeypatch, owner, wait, stale):
    monkeypatch.setattr(owner, "LOG_LOCK_WAIT_S", wait)
    monkeypatch.setattr(owner, "LOG_LOCK_STALE_S", stale)


def _sleeps(monkeypatch, owner):
    """An Event set once ``owner`` has slept between tries: proof it found the lock held."""
    waiting = threading.Event()

    def sleep(seconds):
        waiting.set()
        time.sleep(seconds)

    monkeypatch.setattr(owner, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    return waiting


def _hold_os_lock(owner, log):
    fd = os.open(f"{log}.lock", os.O_RDWR | os.O_CREAT)
    owner._os_lock(fd)
    return fd


def _names(log):
    return sorted(p.name for p in log.parent.iterdir())


RELEASED = ["memory_use_hook.jsonl", "memory_use_hook.jsonl.lock"]


def _log_and_lock(tmp_path):
    log = tmp_path / "instrumentation" / "memory_use_hook.jsonl"
    log.parent.mkdir()
    return log, log.with_name("memory_use_hook.jsonl.excl")


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_writer_waits_for_the_other_os_holder(tmp_path, monkeypatch, which):
    owner, write = _writer(which, monkeypatch)
    _limits(monkeypatch, owner, 30.0, 30.0)
    waiting = _sleeps(monkeypatch, owner)
    log, lock = _log_and_lock(tmp_path)
    lock.touch()                # the other OS holds only this file
    writer = threading.Thread(target=write, args=(log,))
    writer.start()
    assert waiting.wait(10)
    assert not log.exists()
    lock.unlink()
    writer.join(10)
    assert not writer.is_alive()
    assert len(log.read_bytes().splitlines()) == 1
    assert _names(log) == RELEASED


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_live_holder_of_the_same_os_is_never_broken(tmp_path, monkeypatch, which):
    owner, write = _writer(which, monkeypatch)
    _limits(monkeypatch, owner, 30.0, 0.1)
    waiting = _sleeps(monkeypatch, owner)
    log, lock = _log_and_lock(tmp_path)
    fd = _hold_os_lock(owner, log)
    lock.touch()
    writer = threading.Thread(target=write, args=(log,))
    writer.start()
    try:
        assert waiting.wait(10)
        writer.join(0.6)        # six times the stale limit
        assert writer.is_alive()
        assert lock.exists()
        assert not log.exists()
        lock.unlink()
    finally:
        os.close(fd)
    writer.join(10)
    assert len(log.read_bytes().splitlines()) == 1
    assert _names(log) == RELEASED


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_lock_that_cannot_be_opened_is_retried(tmp_path, monkeypatch, which):
    owner, write = _writer(which, monkeypatch)
    _limits(monkeypatch, owner, 30.0, 30.0)
    waiting = _sleeps(monkeypatch, owner)
    log, _ = _log_and_lock(tmp_path)
    refused = log.with_name("memory_use_hook.jsonl.lock")
    refused.mkdir()             # opening it fails until it is gone
    writer = threading.Thread(target=write, args=(log,))
    writer.start()
    assert waiting.wait(10)
    assert not log.exists()
    refused.rmdir()
    writer.join(10)
    assert len(log.read_bytes().splitlines()) == 1
    assert _names(log) == RELEASED


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_lock_left_by_a_dead_writer_is_broken(tmp_path, monkeypatch, which):
    owner, write = _writer(which, monkeypatch)
    _limits(monkeypatch, owner, 30.0, 0.3)
    log, lock = _log_and_lock(tmp_path)
    lock.touch()
    os.utime(lock, (0, 0))      # its age on the clock is not what makes it stale
    began = time.monotonic()
    write(log)
    assert 0.3 <= time.monotonic() - began < 10
    assert len(log.read_bytes().splitlines()) == 1
    assert _names(log) == RELEASED


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_lock_never_released_delays_the_row_but_keeps_it(tmp_path, monkeypatch, which):
    owner, write = _writer(which, monkeypatch)
    _limits(monkeypatch, owner, 0.3, 30.0)
    log, lock = _log_and_lock(tmp_path)
    fd = _hold_os_lock(owner, log)
    lock.touch()
    try:
        began = time.monotonic()
        write(log)
        assert 0.3 <= time.monotonic() - began < 10
    finally:
        os.close(fd)
    assert len(log.read_bytes().splitlines()) == 1
    assert lock.exists()        # another writer's lock is not removed on giving up


@pytest.mark.parametrize("which,line", [
    ("hook", "pre_llm_grounding: injection log row not written ("),
    ("wrapper", "run_hook: injection log row not written ("),
])
def test_a_failed_append_is_reported_and_releases_the_lock(
        tmp_path, monkeypatch, capsys, which, line):
    _, write = _writer(which, monkeypatch)
    log, lock = _log_and_lock(tmp_path)
    log.mkdir()                 # opening it for writing fails
    write(log)
    error = "PermissionError" if os.name == "nt" else "IsADirectoryError"
    assert capsys.readouterr().err == f"{line}{error})\n"
    assert not lock.exists()


@pytest.mark.parametrize("which", ["hook", "wrapper"])
def test_a_report_that_cannot_be_printed_raises_nothing(tmp_path, monkeypatch, which):
    _, write = _writer(which, monkeypatch)
    log, _ = _log_and_lock(tmp_path)
    log.mkdir()
    tried = []

    class FullDisk:
        def write(self, text):
            tried.append(text)
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(sys, "stderr", FullDisk())
    assert write(log) is None
    assert len(tried) == 1


_STORM = """
import importlib.util, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("uut", sys.argv[1])
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
print("ready", flush=True)
sys.stdin.readline()
for n in range(25):
    hook._append_log_row(Path(sys.argv[2]), {"worker": int(sys.argv[3]), "n": n, "pad": "x" * 300})
"""


def test_hooks_appending_at_once_lose_no_row(tmp_path):
    """Red without the lock on Windows and on a 9p mount; O_APPEND alone is atomic on ext4."""
    log, _ = _log_and_lock(tmp_path)
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
    env.update(BASE_ENV, USERPROFILE=BASE_ENV["HOME"])
    workers = [subprocess.Popen(
        [sys.executable, "-I", "-c", _STORM, str(HOOK_PATH), str(log), str(w)], env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for w in range(12)]
    try:
        assert [w.stdout.readline() for w in workers] == ["ready\n"] * 12
        for worker in workers:
            worker.stdin.write("go\n")
            worker.stdin.flush()
        assert [w.wait(timeout=60) for w in workers] == [0] * 12
    finally:
        for worker in workers:
            worker.kill()
            worker.communicate()
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    assert sorted((r["worker"], r["n"]) for r in rows) == [
        (w, n) for w in range(12) for n in range(25)]
