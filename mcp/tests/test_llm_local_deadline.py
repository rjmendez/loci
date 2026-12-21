"""llm_local.generate() is capped by one total deadline across every tier.

Before: 120s on the configured model + 120s on a discovered model + 45s supervisor
+ cloud, all while the MCP server was frozen (see test_tool_offload).
A fake clock advances by each request's timeout, so no test sleeps.
"""
from __future__ import annotations

import sys

from unittest import mock

import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from _fake_openai import FakeOpenAI, chat_reply  # noqa: E402
import llm_local


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def _timing_out(clock):
    """A server on which every request "times out" after its full timeout."""
    def reply(url, body):
        clock.now += fake.calls[-1]["timeout"]
        return TimeoutError("read timed out")
    fake = FakeOpenAI(clock.monkeypatch, reply)
    return fake


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    c.monkeypatch = monkeypatch
    monkeypatch.setattr(llm_local.time, "monotonic", c.monotonic)
    monkeypatch.setenv("LOCI_OLLAMA_GEN_URL", "http://ollama")
    monkeypatch.setattr(llm_local, "_TIMEOUT", 120.0)
    monkeypatch.delenv("LOCI_LLM_DEADLINE_S", raising=False)
    return c


def test_the_supervisor_gets_only_the_remaining_budget(clock):
    fake = _timing_out(clock)
    seen: dict = {}

    def supervisor(prompt, *, fmt, max_tokens, timeout=None):
        seen["supervisor_timeout"] = timeout
        clock.now += timeout
        return None

    with mock.patch.object(llm_local, "_supervisor_route", supervisor), \
         mock.patch.object(llm_local, "_try_cloud_tier", return_value={"ok": True}) as cloud:
        out = llm_local.generate("hello", max_tokens=8)

    assert [c["timeout"] for c in fake.calls] == [120.0]
    assert seen["supervisor_timeout"] == 30.0
    assert cloud.call_count == 0
    assert out["ok"] is False
    assert out["deadline_exceeded"] is True
    assert out["why"].startswith("LLM deadline 150s exhausted after 150.0s")


def test_budget_smaller_than_one_attempt_skips_fallbacks(clock, monkeypatch):
    monkeypatch.setenv("LOCI_LLM_DEADLINE_S", "60")
    fake = _timing_out(clock)
    calls: list[str] = []
    with mock.patch.object(llm_local, "_supervisor_route", lambda *a, **k: calls.append("supervisor")), \
         mock.patch.object(llm_local, "_try_cloud_tier", lambda *a, **k: calls.append("cloud")):
        out = llm_local.generate("hello", model="m", max_tokens=8)

    assert [c["timeout"] for c in fake.calls] == [60.0]
    assert calls == []
    assert out["deadline_exceeded"] is True


def test_fast_failure_still_reaches_fallbacks_with_bounded_supervisor(clock):
    def refused(url, body):
        clock.now += 1.0
        return ConnectionError("refused")

    FakeOpenAI(clock.monkeypatch, refused)
    seen: dict = {}

    def supervisor(prompt, *, fmt, max_tokens, timeout=None):
        seen["supervisor_timeout"] = timeout
        return {"role": "triage", "provider": "openrouter"}

    cloud_result = {"text": "ok", "ok": True, "model": "v", "tier": "cloud"}
    with mock.patch.object(llm_local, "_supervisor_route", supervisor), \
         mock.patch.object(llm_local, "_try_cloud_tier", return_value=cloud_result):
        out = llm_local.generate("hello", max_tokens=8)

    assert out == cloud_result
    assert seen["supervisor_timeout"] == 120.0


def test_success_path_uses_the_per_request_timeout_and_is_not_marked(clock):
    fake = FakeOpenAI(clock.monkeypatch, chat_reply("hi"))
    out = llm_local.generate("hello", model="m", max_tokens=8)

    assert out == {"text": "hi", "ok": True, "model": "m"}
    assert [c["timeout"] for c in fake.calls] == [120.0]


@pytest.mark.parametrize("raw, expected", [("", 150.0), ("30", 30.0), ("0", 150.0),
                                           ("-5", 150.0), ("soon", 150.0)])
def test_deadline_env_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("LOCI_LLM_DEADLINE_S", raw)
    assert llm_local._deadline_s() == expected
