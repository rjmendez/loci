"""mcp/conflict_llm.py — Mnemosyne's LLM conflict validation, pointed at LiteLLM.

mnemosyne-memory 4.0.0 validates sleep-time conflict pairs with an
OpenAI-compatible call when MNEMOSYNE_LLM_CONFLICT_DETECTION is on, but
refuses to send a key over plain http (``conflict_endpoint_is_safe``). The
LiteLLM proxy is http://127.0.0.1:4000 with a master key, so the env vars
alone never call it. ``conflict_validation`` configures the detector module in
process, allows plain http only for loopback hosts, caps the calls per run and
counts calls, errors and confirmed conflicts.

The HTTP side is a real local server that records what it receives.
"""
from __future__ import annotations

import http.server
import json
import os
import sqlite3
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import conflict_llm as cl  # noqa: E402

det = pytest.importorskip("mnemosyne.core.llm_conflict_detector")
beam_mod = pytest.importorskip("mnemosyne.core.beam")

VERDICT_TRUE = {"is_conflict": True, "confidence": 0.9, "correct_fact": "new", "reason": "r"}
VERDICT_FALSE = {"is_conflict": False, "confidence": 0.8, "correct_fact": None, "reason": "r"}


class Stub:
    def __init__(self, status=200, verdict=VERDICT_TRUE):
        self.status = status
        self.verdict = verdict
        self.requests: list[dict] = []
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stub.requests.append({"path": self.path,
                                      "auth": self.headers.get("Authorization"),
                                      "json": json.loads(body or b"{}")})
                if stub.status != 200:
                    self.send_response(stub.status)
                    self.end_headers()
                    return
                out = json.dumps({"choices": [{"message": {"content": json.dumps(stub.verdict)}}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def _cfg(url, *, max_calls=20, enabled=True, key="test-key"):
    return cl.ConflictLLMConfig(enabled=enabled, base_url=url, api_key=key,
                                model="simple-tier", max_calls=max_calls)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    import time
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
    return slept


# ── endpoint, payload, counting ─────────────────────────────────────────────

def test_validation_goes_to_the_configured_endpoint_with_model_and_key(stub):
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod) as stats:
        assert det.LLM_CONFLICT_DETECTION_ENABLED is True
        verdict = det.validate_conflict_pair("event is May 29", "event is June 5", "default")
    assert verdict == (True, 0.9, "new")
    assert len(stub.requests) == 1
    req = stub.requests[0]
    assert req["path"] == "/chat/completions"
    assert req["auth"] == "Bearer test-key"
    assert req["json"]["model"] == "simple-tier"
    assert stats.as_dict() == {"enabled": True, "model": "simple-tier", "max_calls": 20,
                               "calls": 1, "errors": 0, "confirmed": 1, "skipped_cap": 0}


def test_a_no_conflict_verdict_counts_a_call_but_not_a_confirmation():
    s = Stub(verdict=VERDICT_FALSE)
    try:
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            assert det.validate_conflict_pair("a b c", "a b d", "default") == (False, 0.8, None)
    finally:
        s.close()
    assert (stats.calls, stats.confirmed, stats.errors) == (1, 0, 0)


def test_cap_is_respected_exactly(stub):
    with cl.conflict_validation(_cfg(stub.url, max_calls=3), det, beam_mod) as stats:
        results = [det.validate_conflict_pair(f"old {i}", f"new {i}", "default") for i in range(5)]
    assert len(stub.requests) == 3
    assert results == [(True, 0.9, "new")] * 3 + [(False, 0.0, None)] * 2
    assert (stats.calls, stats.skipped_cap, stats.confirmed) == (3, 2, 3)


def test_under_cap_every_pair_is_validated(stub):
    with cl.conflict_validation(_cfg(stub.url, max_calls=5), det, beam_mod) as stats:
        for i in range(5):
            det.validate_conflict_pair(f"old {i}", f"new {i}", "default")
    assert len(stub.requests) == 5
    assert (stats.calls, stats.skipped_cap) == (5, 0)


def test_library_pair_budget_follows_the_cap_and_is_restored(stub):
    before = beam_mod._CONFLICT_PAIR_BUDGET
    with cl.conflict_validation(_cfg(stub.url, max_calls=7), det, beam_mod):
        assert beam_mod._CONFLICT_PAIR_BUDGET == 7
    assert beam_mod._CONFLICT_PAIR_BUDGET == before


def test_endpoint_failure_fails_open_with_a_counted_error(_no_backoff):
    s = Stub(status=500)
    try:
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            verdict = det.validate_conflict_pair("x one two", "x one three", "default")
    finally:
        s.close()
    assert verdict == (False, 0.0, None)            # no invalidation
    assert len(s.requests) == 3                     # library: 1 try + 2 retries
    assert _no_backoff == [1.0, 2.0]
    assert (stats.calls, stats.errors, stats.confirmed) == (1, 1, 0)


# ── endpoint safety ─────────────────────────────────────────────────────────

def test_plain_http_with_a_key_is_allowed_for_loopback(stub):
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        assert det.conflict_endpoint_is_safe() is True


def test_plain_http_with_a_key_to_a_remote_host_stays_refused(stub):
    with cl.conflict_validation(_cfg("http://192.0.2.10:4000"), det, beam_mod) as stats:
        assert det.conflict_endpoint_is_safe() is False
        assert det.validate_conflict_pair("a b c", "a b d", "default") == (False, 0.0, None)
    assert stub.requests == []
    assert (stats.calls, stats.errors) == (1, 1)


def test_context_restores_the_detector_module(stub):
    saved = (det.LLM_CONFLICT_DETECTION_ENABLED, det.CONFLICT_LLM_BASE_URL, det.CONFLICT_LLM_API_KEY,
             det.CONFLICT_LLM_MODEL, det.validate_conflict_pair, det.conflict_endpoint_is_safe,
             det._call_conflict_llm_with_retry)
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        assert det.CONFLICT_LLM_BASE_URL == stub.url
    assert (det.LLM_CONFLICT_DETECTION_ENABLED, det.CONFLICT_LLM_BASE_URL, det.CONFLICT_LLM_API_KEY,
            det.CONFLICT_LLM_MODEL, det.validate_conflict_pair, det.conflict_endpoint_is_safe,
            det._call_conflict_llm_with_retry) == saved


def test_disabled_config_leaves_detection_off(stub):
    with cl.conflict_validation(_cfg(stub.url, enabled=False), det, beam_mod) as stats:
        assert det.LLM_CONFLICT_DETECTION_ENABLED is False
    assert stats.as_dict()["enabled"] is False
    assert stub.requests == []


# ── config ──────────────────────────────────────────────────────────────────

def test_config_defaults_come_from_the_loci_litellm_settings(tmp_path):
    env = {"LOCI_CONFLICT_LLM": "1", "LOCI_LITELLM_PROXY_URL": "http://127.0.0.1:4000/",
           "LOCI_LITELLM_API_KEY": "k1"}
    assert cl.config_from_env(env) == cl.ConflictLLMConfig(
        enabled=True, base_url="http://127.0.0.1:4000", api_key="k1",
        model="simple-tier", max_calls=20)


def test_config_is_off_unless_enabled():
    assert cl.config_from_env({"LOCI_LITELLM_API_KEY": "k1"}).enabled is False


def test_config_overrides_and_key_from_litellm_env_file(tmp_path):
    f = tmp_path / ".env"
    f.write_text('OTHER=1\nLITELLM_MASTER_KEY = "sk-from-file"\n')
    env = {"LOCI_CONFLICT_LLM": "true", "LOCI_CONFLICT_LLM_BASE_URL": "http://localhost:4100",
           "LOCI_CONFLICT_LLM_MODEL": "medium-tier", "LOCI_CONFLICT_LLM_MAX_PER_RUN": "4",
           "LOCI_LITELLM_ENV_FILE": str(f)}
    assert cl.config_from_env(env) == cl.ConflictLLMConfig(
        enabled=True, base_url="http://localhost:4100", api_key="sk-from-file",
        model="medium-tier", max_calls=4)


@pytest.mark.parametrize("raw", ["0", "-1", "many"])
def test_bad_max_calls_is_rejected(raw):
    with pytest.raises(cl.ConflictLLMConfigError, match="LOCI_CONFLICT_LLM_MAX_PER_RUN"):
        cl.config_from_env({"LOCI_CONFLICT_LLM": "1", "LOCI_CONFLICT_LLM_MAX_PER_RUN": raw})


def test_config_repr_never_shows_the_key():
    cfg = cl.ConflictLLMConfig(enabled=True, base_url="u", api_key="sk-SECRET", model="m", max_calls=1)
    assert "sk-SECRET" not in repr(cfg)
    assert "sk-SECRET" not in json.dumps(cfg.public())


# ── report-mode preview: validate planned chunks without writing ─────────────

class FakeBeam:
    """Dependency fake: a working_memory table plus the heuristic detector."""

    def __init__(self, pairs):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE working_memory (id TEXT, content TEXT, timestamp TEXT, "
                          "superseded_by TEXT)")
        self.conn.executemany("INSERT INTO working_memory VALUES (?,?,?,NULL)",
                              [(f"w{i}", f"content {i}", f"2026-12-1{i % 10}T00:00:00")
                               for i in range(10)])
        self.pairs = pairs
        self.detect_calls: list[list[str]] = []

    def _detect_conflicts(self, rows):
        ids = [r["id"] for r in rows]
        self.detect_calls.append(ids)
        return [p for p in self.pairs if p[0] in ids and p[1] in ids]


def test_preview_counts_capped_pairs_and_validates_up_to_the_cap(stub):
    fb = FakeBeam(pairs=[("w0", "w1"), ("w2", "w3"), ("w5", "w6"), ("w7", "w8")])
    planned = [{"source": "s", "item_count": 4, "ids": ["w0", "w1", "w2", "w3"]},
               {"source": "s", "item_count": 6, "ids": ["w4", "w5", "w6", "w7", "w8", "w9"]}]
    with cl.conflict_validation(_cfg(stub.url, max_calls=3), det, beam_mod) as stats:
        out = cl.preview_conflicts(fb, planned, det)
    assert fb.detect_calls == [["w0", "w1", "w2", "w3"], ["w4", "w5", "w6", "w7", "w8", "w9"]]
    assert out == {"pairs_detected": 4, "pairs_validated": 3, "would_invalidate": 3}
    assert len(stub.requests) == 3
    assert stats.skipped_cap == 1
    assert [r[0] for r in fb.conn.execute("SELECT superseded_by FROM working_memory")] == [None] * 10


def test_preview_without_validation_still_counts_pairs(stub):
    fb = FakeBeam(pairs=[("w0", "w1")])
    planned = [{"source": "s", "item_count": 2, "ids": ["w0", "w1"]}]
    with cl.conflict_validation(_cfg(stub.url, enabled=False), det, beam_mod):
        out = cl.preview_conflicts(fb, planned, det)
    assert out == {"pairs_detected": 1, "pairs_validated": 0, "would_invalidate": 0}
    assert stub.requests == []
