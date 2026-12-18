"""Embed timeout must cover a cold nomic-embed-text load.

A cold load on this host took ~12 s. The old fixed 10 s timeout made every cold
embed time out, and four timeouts opened the embed brownout breaker. The
request timeout is now LOCI_EMBED_TIMEOUT_S (default 60 s).
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import qdrant_ops as Q  # noqa: E402

COLD_LOAD_S = 12.0


class _Resp:
    def raise_for_status(self):
        return None

    def json(self):
        return {"data": [{"embedding": [0.1, 0.2, 0.3]}]}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for op in ("embed", "qdrant_query"):
        Q._transport_breakers[op]["timeouts"] = 0
        Q._transport_breakers[op]["opened_until"] = 0.0
    Q._embed_cache.clear()
    monkeypatch.setattr(Q, "_OLLAMA_BASE", "http://embed.test:11434")
    monkeypatch.setattr(Q, "_endpoint_ready", lambda *a, **k: True, raising=False)
    monkeypatch.setattr(Q, "_endpoint_ready_cache", {}, raising=False)


def test_default_embed_timeout_covers_cold_load(monkeypatch):
    monkeypatch.delenv("LOCI_EMBED_TIMEOUT_S", raising=False)
    import importlib

    reloaded = importlib.reload(Q)
    try:
        assert reloaded._EMBED_TIMEOUT_S == 60.0
        assert reloaded._EMBED_TIMEOUT_S > COLD_LOAD_S
    finally:
        importlib.reload(Q)


def test_cold_embed_request_uses_configured_timeout_and_succeeds(monkeypatch):
    import requests

    seen = []

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.append(timeout)
        if timeout is not None and timeout < COLD_LOAD_S:
            raise requests.exceptions.ReadTimeout("cold load exceeded timeout")
        return _Resp()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(Q, "_EMBED_TIMEOUT_S", 60.0)

    vec = Q._embed("cold start probe", use_cache=False)

    assert seen == [60.0], f"embed must send the configured timeout, got {seen}"
    assert vec == [0.1, 0.2, 0.3]
    assert Q._transport_breakers["embed"]["timeouts"] == 0
    assert Q._transport_breakers["embed"]["opened_until"] == 0.0


def test_timeout_below_cold_load_trips_breaker(monkeypatch):
    # Negative twin on the same fixture: a too-short timeout must still be detected.
    import requests

    def fake_post(url, json=None, headers=None, timeout=None):
        if timeout is not None and timeout < COLD_LOAD_S:
            raise requests.exceptions.ReadTimeout("cold load exceeded timeout")
        return _Resp()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(Q, "_EMBED_TIMEOUT_S", 10.0)

    assert Q._embed("cold start probe", use_cache=False) is None
    assert Q._transport_breakers["embed"]["timeouts"] >= 1
