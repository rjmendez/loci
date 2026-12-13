"""Timeout/retry hardening for qdrant_ops transport paths."""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from _fake_openai import FakeOpenAI, embed_reply  # noqa: E402
import qdrant_ops as Q  # noqa: E402




@pytest.fixture(autouse=True, scope="module")
def _module_globals_are_restored():
    # Direct assignment (Q._OLLAMA_BASE = ...) leaked embed.local into every
    # later test in the session. Tests must set module globals via monkeypatch.
    before = Q._OLLAMA_BASE
    yield
    assert Q._OLLAMA_BASE == before, "a test leaked qdrant_ops._OLLAMA_BASE"


@pytest.fixture(autouse=True)
def _reset_transport_state(monkeypatch):
    for op in ("embed", "qdrant_query"):
        Q._transport_breakers[op]["timeouts"] = 0
        Q._transport_breakers[op]["opened_until"] = 0.0
    Q._endpoint_ready_cache.clear()
    Q._embed_cache.clear()
    monkeypatch.setattr(Q, "_endpoint_ready", lambda _url: True)


def test_embed_retries_timeout_then_recovers(monkeypatch):
    monkeypatch.setattr(Q, "_OLLAMA_BASE", "http://embed.local:11434")
    monkeypatch.setattr(Q, "_EMBED_RETRY_ATTEMPTS", 2)
    monkeypatch.setattr(Q, "_TRANSPORT_BACKOFF_BASE_S", 0.01)
    monkeypatch.setattr(Q, "_TRANSPORT_BACKOFF_CAP_S", 0.02)
    sleep_calls = []
    monkeypatch.setattr(Q.time, "sleep", lambda s: sleep_calls.append(s))
    fake = FakeOpenAI(monkeypatch, TimeoutError("timed out"), embed_reply([[0.1, 0.2]]))

    out = Q._embed("hello")
    assert out == [0.1, 0.2]
    assert [c["url"] for c in fake.calls] == ["http://embed.local:11434/v1/embeddings"] * 2
    assert sleep_calls and sleep_calls[0] <= 0.02
    assert Q._transport_breakers["embed"]["timeouts"] == 0


def test_embed_brownout_opens_and_short_circuits(monkeypatch):
    monkeypatch.setattr(Q, "_OLLAMA_BASE", "http://embed.local:11434")
    monkeypatch.setattr(Q, "_EMBED_RETRY_ATTEMPTS", 1)
    monkeypatch.setattr(Q, "_TRANSPORT_BROWNOUT_THRESHOLD", 2)
    monkeypatch.setattr(Q, "_TRANSPORT_BROWNOUT_SECONDS", 60.0)
    fake = FakeOpenAI(monkeypatch, TimeoutError("timed out"))

    assert Q._embed("a") is None
    assert Q._embed("b") is None
    assert len(fake.calls) == 2
    # Brownout now open; this must not reach the server again.
    assert Q._embed("c") is None
    assert len(fake.calls) == 2


def test_embed_readiness_gate_blocks_high_cost_call(monkeypatch):
    monkeypatch.setattr(Q, "_OLLAMA_BASE", "http://embed.local:11434")
    ready = [False]
    monkeypatch.setattr(Q, "_endpoint_ready", lambda _url: ready[0])
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0]]))
    assert Q._embed("hello") is None
    assert fake.calls == []
    ready[0] = True
    assert Q._embed("hello") == [1.0]


def test_query_retry_helper_retries_then_returns(monkeypatch):
    monkeypatch.setattr(Q, "_QDRANT_QUERY_RETRY_ATTEMPTS", 2)
    monkeypatch.setattr(Q.time, "sleep", lambda _s: None)
    seq = [TimeoutError("timed out"), "ok"]

    def _call():
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    assert Q._query_points_with_retry(_call, attempts=2, op="qdrant_query") == "ok"


def test_query_retry_helper_reports_timeout_when_exhausted(monkeypatch):
    monkeypatch.setattr(Q.time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="qdrant_query_timeout"):
        Q._query_points_with_retry(lambda: (_ for _ in ()).throw(TimeoutError("timed out")), attempts=2, op="qdrant_query")


def test_slow_timeouts_stop_retrying_inside_the_deadline(monkeypatch):
    """Three 20 s timeouts used to cost 60 s; the budget lets only the first attempt run."""
    clock = {"t": 0.0}
    monkeypatch.setattr(Q.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(Q.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(Q, "_TRANSPORT_DEADLINE_S", 30.0)
    monkeypatch.setattr(Q, "_TRANSPORT_BACKOFF_CAP_S", 1.5)
    calls = []

    def hung():
        calls.append(clock["t"])
        clock["t"] += 20.0
        raise TimeoutError("timed out")

    with pytest.raises(RuntimeError, match="qdrant_query_deadline"):
        Q._query_points_with_retry(hung, attempts=3)
    assert len(calls) == 1
    assert clock["t"] == 20.0


def test_fast_connection_failures_still_use_every_retry(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(Q.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(Q.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(Q, "_TRANSPORT_DEADLINE_S", 30.0)
    calls = []

    def refused():
        calls.append(clock["t"])
        raise ConnectionError("connection refused")

    with pytest.raises(RuntimeError, match="qdrant_query_connection"):
        Q._query_points_with_retry(refused, attempts=3)
    assert len(calls) == 3


def test_failure_message_keeps_the_underlying_error(monkeypatch):
    """"qdrant_query_other" alone hid why a search failed (#421)."""
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)

    def boom():
        raise ValueError("Wrong input: Not existing vector name error: dense")

    with pytest.raises(RuntimeError, match="qdrant_query_other") as err:
        Q._query_points_with_retry(boom, attempts=2)
    msg = str(err.value)
    assert msg.startswith("qdrant_query_other")
    assert "ValueError" in msg and "Not existing vector name" in msg


def test_client_http_errors_are_classified_http_not_other():
    class UnexpectedResponse(Exception):
        pass

    class WithStatus(Exception):
        status_code = 400

    assert Q._taxonomy(UnexpectedResponse("Unexpected Response: 400 (Bad Request)")) == "http"
    assert Q._taxonomy(WithStatus("bad vector name")) == "http"
    assert Q._taxonomy(ValueError("boom")) == "other"
