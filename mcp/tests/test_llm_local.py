"""Tests for llm_local — the local (Ollama) generation primitive.

No live server: the HTTP transport is faked (_fake_openai). Covers the
happy path, HTTP-error fail-open, JSON-format validation, and that keep_alive + format
are actually placed in the posted payload.
"""
import pytest
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import llm_local as L  # noqa: E402
from _fake_openai import FakeOpenAI, chat_reply  # noqa: E402


def _ensure_base(monkeypatch):
    # generate() short-circuits when no base URL is configured; give it one.
    monkeypatch.setenv("LOCI_OLLAMA_GEN_URL", "http://fake-ollama:11434")


@pytest.fixture(autouse=True)
def _pin_gen_model(monkeypatch):
    """Keep these tests on the Ollama path and off the network."""
    # Pin the model: generate() otherwise resolves it from ~/.loci/backends.toml.
    import backends
    monkeypatch.setattr(backends, "ollama_gen_model", lambda: "qwen2.5:3b")


def test_happy_path_ok_true(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, chat_reply("hello world"))
    r = L.generate("say hi")
    assert r["ok"] is True
    assert r["text"] == "hello world"
    assert r["model"] == "qwen2.5:3b"


def test_http_error_fails_open(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, 500)
    r = L.generate("say hi")
    assert r["ok"] is False
    assert r["text"] == ""
    assert r["model"] == "qwen2.5:3b"
    assert "500: boom" in r["why"]


def test_exception_never_raises(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, TimeoutError("timed out"))
    r = L.generate("say hi")  # must not raise
    assert r["ok"] is False
    assert r["text"] == ""
    assert r["model"] == "qwen2.5:3b"
    # The failure must carry its reason; without one a misconfigured endpoint needs a live diagnosis.
    assert "timed out" in r["why"]


def test_json_fmt_invalid_body_not_ok(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, chat_reply("not-json {oops"))
    r = L.generate("give me json", fmt="json")
    assert r["ok"] is False          # body did not parse as JSON
    assert r["text"] == "not-json {oops"  # text preserved for debugging


def test_json_fmt_valid_body_ok(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, chat_reply('{"a": 1}'))
    r = L.generate("give me json", fmt="json")
    assert r["ok"] is True
    assert json.loads(r["text"]) == {"a": 1}


def test_payload_includes_keep_alive_and_format(monkeypatch):
    _ensure_base(monkeypatch)
    fake = FakeOpenAI(monkeypatch, chat_reply("{}"))
    L.generate("p", fmt="json", max_tokens=99, temperature=0.5, keep_alive="1h")
    body = fake.calls[0]["body"]
    assert body["keep_alive"] == "1h"          # critical: model stays resident
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 99
    assert body["temperature"] == 0.5
    assert fake.calls[0]["url"] == "http://fake-ollama:11434/v1/chat/completions"


def test_payload_omits_format_when_not_json(monkeypatch):
    _ensure_base(monkeypatch)
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    L.generate("p")
    assert "response_format" not in fake.calls[0]["body"]
    assert fake.calls[0]["body"]["keep_alive"] == "30m"  # default pin


def test_thinking_is_off_unless_asked_for(monkeypatch):
    """Production classify/compress/verify calls can all hit a thinking-capable model."""
    _ensure_base(monkeypatch)
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    L.generate("p")
    L.generate("p", think=True)
    assert fake.calls[0]["body"]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in fake.calls[1]["body"]


def test_falls_back_to_reasoning_field_when_content_empty(monkeypatch):
    """A thinking-capable model can route its JSON answer into reasoning even with thinking off."""
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, chat_reply("", reasoning='{"a": 1}'))
    r = L.generate("give me json", fmt="json")
    assert r["ok"] is True
    assert json.loads(r["text"]) == {"a": 1}


def test_prefers_content_over_reasoning_when_both_present(monkeypatch):
    _ensure_base(monkeypatch)
    FakeOpenAI(monkeypatch, chat_reply('{"a": 2}', reasoning="reasoning trace"))
    r = L.generate("give me json", fmt="json")
    assert json.loads(r["text"]) == {"a": 2}


def test_no_base_url_fails_open(monkeypatch):
    """No endpoint at all: no proxy and no Ollama URL."""
    import backends
    monkeypatch.setattr(backends, "ollama_gen_url", lambda: "")
    fake = FakeOpenAI(monkeypatch, chat_reply("never"))
    r = L.generate("say hi")
    assert r["ok"] is False and r["text"] == ""
    assert "no LLM endpoint" in r["why"]
    assert fake.calls == []


def test_a_failing_model_is_not_swapped_for_another(monkeypatch):
    _ensure_base(monkeypatch)
    import backends
    monkeypatch.setattr(backends, "ollama_gen_model", lambda: "bad-model:1")
    fake = FakeOpenAI(monkeypatch, 404, chat_reply("from a substitute"))
    r = L.generate("say hi")
    assert r["ok"] is False and r["model"] == "bad-model:1"
    assert [c["body"]["model"] for c in fake.calls] == ["bad-model:1"]


def test_tmux_offload_policy_prioritizes_expensive_role(monkeypatch):
    import backends
    monkeypatch.setattr(backends, "tmux_offload_enabled", lambda: True)
    monkeypatch.setattr(backends, "tmux_offload_role_sessions", lambda: {"reasoning": "loci-reason"})
    monkeypatch.setattr(backends, "tmux_offload_expensive_roles", lambda: {"reasoning", "synthesis", "redteam"})
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: False)
    monkeypatch.setattr(L, "_tmux_session_available", lambda session: session == "loci-reason")

    policy = L._tmux_offload_policy("reasoning")
    assert policy["enabled"] is True
    assert policy["session"] == "loci-reason"
    assert policy["available"] is True
    assert policy["priority"] == "expensive"


def test_tmux_offload_is_noop_when_disabled(monkeypatch):
    import backends
    monkeypatch.setattr(backends, "tmux_offload_enabled", lambda: False)
    monkeypatch.setattr(backends, "tmux_offload_role_sessions", lambda: {"redteam": "loci-redteam"})
    monkeypatch.setattr(backends, "tmux_offload_expensive_roles", lambda: {"redteam"})
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: True)
    assert L._tmux_offload_policy("redteam") == {
        "enabled": False,
        "role": "redteam",
        "priority": "normal",
        "session": None,
        "available": False,
        "require_mapped_session": False,
        "reason": "feature disabled",
    }


def test_tmux_offload_strict_mode_fails_closed_when_session_missing(monkeypatch):
    import backends
    monkeypatch.setattr(backends, "tmux_offload_enabled", lambda: True)
    monkeypatch.setattr(backends, "tmux_offload_role_sessions", lambda: {"synthesis": "loci-synth"})
    monkeypatch.setattr(backends, "tmux_offload_expensive_roles", lambda: {"synthesis"})
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: True)
    monkeypatch.setattr(L, "_tmux_session_available", lambda session: False)

    r = L.generate("synthesize the design doc", role="synthesis")
    assert r["ok"] is False
    assert r["tier"] == "tmux-offload-refused"
    assert r["tmux_session"] == "loci-synth"


def test_timeout_kwarg_default_and_override(monkeypatch):
    """generate() posts with _TIMEOUT unless the caller passes its own deadline."""
    _ensure_base(monkeypatch)
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    L.generate("say hi")
    L.generate("say hi", timeout=7)
    assert [c["timeout"] for c in fake.calls] == [L._TIMEOUT, 7.0]
