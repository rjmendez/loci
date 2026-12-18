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
    """``content`` (a raw string) overrides ``verdict`` as the reply content."""

    def __init__(self, status=200, verdict=VERDICT_TRUE, content=None):
        self.status = status
        self.verdict = verdict
        self.content = content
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
                content = stub.content if stub.content is not None else json.dumps(stub.verdict)
                out = json.dumps({"choices": [{"message": {"content": content}}],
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
                               "calls": 1, "validated": 1, "failed": 0, "transport_errors": 0,
                               "parse_errors": 0, "validate_errors": 0, "confirmed": 1,
                               "skipped_cap": 0}


def test_a_no_conflict_verdict_counts_a_call_but_not_a_confirmation():
    s = Stub(verdict=VERDICT_FALSE)
    try:
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            assert det.validate_conflict_pair("a b c", "a b d", "default") == (False, 0.8, None)
    finally:
        s.close()
    assert (stats.calls, stats.validated, stats.confirmed, stats.failed) == (1, 1, 0, 0)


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
    assert (stats.calls, stats.validated, stats.failed, stats.transport_errors,
            stats.parse_errors, stats.confirmed) == (1, 0, 1, 1, 0, 0)


# ── endpoint safety ─────────────────────────────────────────────────────────

def test_plain_http_with_a_key_is_allowed_for_loopback(stub):
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        assert det.conflict_endpoint_is_safe() is True


def test_plain_http_with_a_key_to_a_remote_host_stays_refused(stub):
    with cl.conflict_validation(_cfg("http://192.0.2.10:4000"), det, beam_mod) as stats:
        assert det.conflict_endpoint_is_safe() is False
        assert det.validate_conflict_pair("a b c", "a b d", "default") == (False, 0.0, None)
    assert stub.requests == []
    assert (stats.calls, stats.validated, stats.failed, stats.transport_errors) == (1, 0, 1, 1)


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
    assert out == {"pairs_detected": 4, "pairs_validated": 3, "pairs_failed": 0,
                   "would_invalidate": 3}
    assert len(stub.requests) == 3
    assert stats.skipped_cap == 1
    assert [r[0] for r in fb.conn.execute("SELECT superseded_by FROM working_memory")] == [None] * 10


def test_preview_without_validation_still_counts_pairs(stub):
    fb = FakeBeam(pairs=[("w0", "w1")])
    planned = [{"source": "s", "item_count": 2, "ids": ["w0", "w1"]}]
    with cl.conflict_validation(_cfg(stub.url, enabled=False), det, beam_mod):
        out = cl.preview_conflicts(fb, planned, det)
    assert out == {"pairs_detected": 1, "pairs_validated": 0, "pairs_failed": 0,
                   "would_invalidate": 0}
    assert stub.requests == []


# ── review fixes: lock, honest counts, shared budget, guards ─────────────────

import consolidation_cap as cc  # noqa: E402

DETECTOR_NAMES = ("LLM_CONFLICT_DETECTION_ENABLED", "CONFLICT_LLM_BASE_URL", "CONFLICT_LLM_API_KEY",
                  "CONFLICT_LLM_MODEL", "conflict_endpoint_is_safe",
                  "_call_conflict_llm_with_retry", "validate_conflict_pair")


def _detector_state():
    return tuple(getattr(det, n) for n in DETECTOR_NAMES) + (beam_mod._CONFLICT_PAIR_BUDGET,)


class SignallingLock:
    """The real re-entrant lock, with an event set when ``thread_name`` starts
    to acquire it (before it blocks)."""

    def __init__(self, thread_name):
        self._lock = threading.RLock()
        self.thread_name = thread_name
        self.waiting = threading.Event()

    def acquire(self, *a, **k):
        if threading.current_thread().name == self.thread_name:
            self.waiting.set()
        return self._lock.acquire(*a, **k)

    def release(self):
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()


def test_overlapping_runs_restore_the_original_detector(monkeypatch, stub):
    """A enters, B tries to enter while A is inside, A leaves, B leaves.
    Without the lock B saved A's patched values as originals and restored them:
    detection stayed on, with the key and a dead wrapper. With it, B waits."""
    lock = SignallingLock("run-B")
    monkeypatch.setattr(cc, "_LOCK", lock)
    original = _detector_state()
    a_inside, release_a, b_started = threading.Event(), threading.Event(), threading.Event()
    b_inside = threading.Event()
    seen_by_b = []

    def run_a():
        with cl.conflict_validation(_cfg(stub.url, key="key-A", max_calls=3), det, beam_mod):
            a_inside.set()
            release_a.wait(10)

    def run_b():
        b_started.set()
        with cl.conflict_validation(_cfg(stub.url, key="key-B", max_calls=4), det, beam_mod):
            b_inside.set()
            seen_by_b.append((det.CONFLICT_LLM_API_KEY, beam_mod._CONFLICT_PAIR_BUDGET))

    ta = threading.Thread(target=run_a, name="run-A")
    tb = threading.Thread(target=run_b, name="run-B")
    ta.start()
    assert a_inside.wait(10)
    tb.start()
    assert b_started.wait(10)
    assert lock.waiting.wait(10)            # B reached the lock ...
    b_entered_while_a_inside = b_inside.is_set()
    release_a.set()
    ta.join(10)
    tb.join(10)
    assert b_entered_while_a_inside is False    # ... and did not get past it
    assert seen_by_b == [("key-B", 4)]
    assert _detector_state() == original


def test_sequential_runs_each_restore_the_detector(stub):
    """Twin: the same two configs one after the other."""
    original = _detector_state()
    for key in ("key-A", "key-B"):
        with cl.conflict_validation(_cfg(stub.url, key=key), det, beam_mod):
            assert det.CONFLICT_LLM_API_KEY == key
    assert _detector_state() == original


def test_conflict_validation_holds_the_consolidation_lock(stub):
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        assert cc._LOCK._is_owned() is True
    assert cc._LOCK._is_owned() is False


def test_http_500_is_a_failed_pair_not_a_validated_one(_no_backoff):
    s = Stub(status=500)
    try:
        fb = FakeBeam(pairs=[("w0", "w1")])
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            out = cl.preview_conflicts(fb, [{"ids": ["w0", "w1"]}], det)
    finally:
        s.close()
    assert out == {"pairs_detected": 1, "pairs_validated": 0, "pairs_failed": 1,
                   "would_invalidate": 0}
    assert (stats.calls, stats.validated, stats.failed, stats.transport_errors,
            stats.parse_errors) == (1, 0, 1, 1, 0)


@pytest.mark.parametrize("content", [
    "I think these conflict.",                                       # not JSON
    json.dumps({"is_conflict": "yes", "confidence": 0.9}),           # wrong type
    json.dumps({"is_conflict": False, "confidence": 1.7}),           # out of range
    json.dumps(["is_conflict", True]),                               # not an object
    json.dumps({"is_conflict": True, "confidence": 0.9, "correct_fact": 5}),  # fact not str
])
def test_a_reply_that_is_not_a_verdict_is_a_parse_failure(content):
    """The library returns (False, 0.0, None) for these, the same tuple as a
    real "no conflict"; they used to read as a clean validation."""
    s = Stub(content=content)
    try:
        fb = FakeBeam(pairs=[("w0", "w1")])
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            out = cl.preview_conflicts(fb, [{"ids": ["w0", "w1"]}], det)
    finally:
        s.close()
    assert len(s.requests) == 1
    assert out == {"pairs_detected": 1, "pairs_validated": 0, "pairs_failed": 1,
                   "would_invalidate": 0}
    assert (stats.calls, stats.validated, stats.failed, stats.transport_errors,
            stats.parse_errors) == (1, 0, 1, 0, 1)


@pytest.mark.parametrize("content,would", [
    (json.dumps({"is_conflict": False, "confidence": 0.0, "correct_fact": None}), 0),
    ("```json\n" + json.dumps({"is_conflict": True, "confidence": 1, "correct_fact": "b"})
     + "\n```", 1),
    (json.dumps({"is_conflict": True, "confidence": 0.9, "correct_fact": "5"}), 1),  # str twin
])
def test_a_valid_verdict_counts_as_validated(content, would):
    """Twin: a real verdict, including (False, 0.0, None) as the model's own
    answer and a fenced reply, is validated."""
    s = Stub(content=content)
    try:
        fb = FakeBeam(pairs=[("w0", "w1")])
        with cl.conflict_validation(_cfg(s.url), det, beam_mod) as stats:
            out = cl.preview_conflicts(fb, [{"ids": ["w0", "w1"]}], det)
    finally:
        s.close()
    assert out == {"pairs_detected": 1, "pairs_validated": 1, "pairs_failed": 0,
                   "would_invalidate": would}
    assert (stats.calls, stats.validated, stats.failed, stats.confirmed) == (1, 1, 0, would)


def test_an_exception_from_the_validator_is_a_counted_failure(monkeypatch, stub):
    calls = []

    def boom(*a, **k):
        calls.append(a[:2])
        raise RuntimeError("validator broke")

    monkeypatch.setattr(det, "validate_conflict_pair", boom)
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod) as stats:
        verdict = det.validate_conflict_pair("a", "b", "default")
    assert verdict == (False, 0.0, None)
    assert calls == [("a", "b")]
    assert (stats.calls, stats.validated, stats.failed, stats.validate_errors) == (1, 0, 1, 1)


def test_a_shared_budget_caps_the_whole_run_not_each_bank(stub):
    """Two banks, one budget of 3: bank 1 spends 2, bank 2 gets 1 and skips 1,
    and the library's own pair budget is set to what is left."""
    budget = cl.CallBudget(3)
    with cl.conflict_validation(_cfg(stub.url, max_calls=3), det, beam_mod, budget) as s1:
        assert beam_mod._CONFLICT_PAIR_BUDGET == 3
        for i in range(2):
            det.validate_conflict_pair(f"old {i}", f"new {i}", "default")
    with cl.conflict_validation(_cfg(stub.url, max_calls=3), det, beam_mod, budget) as s2:
        assert beam_mod._CONFLICT_PAIR_BUDGET == 1
        for i in range(2):
            det.validate_conflict_pair(f"old b{i}", f"new b{i}", "default")
    assert len(stub.requests) == 3
    assert (s1.calls, s1.skipped_cap, s2.calls, s2.skipped_cap) == (2, 0, 1, 1)
    assert (budget.used, budget.remaining) == (3, 0)


def test_without_a_shared_budget_each_run_gets_the_full_cap(stub):
    """Twin: separate budgets, each context may spend its own 3."""
    for _ in range(2):
        with cl.conflict_validation(_cfg(stub.url, max_calls=3), det, beam_mod) as st:
            assert beam_mod._CONFLICT_PAIR_BUDGET == 3
            for i in range(2):
                det.validate_conflict_pair(f"old {i}", f"new {i}", "default")
        assert (st.calls, st.skipped_cap) == (2, 0)
    assert len(stub.requests) == 4


@pytest.mark.parametrize("url", ["http://user:pw@127.0.0.1:4000", "http://:pw@127.0.0.1:4000",
                                 "http://user@127.0.0.1:4000"])
def test_loopback_with_userinfo_stays_refused(url, stub):
    with cl.conflict_validation(_cfg(url), det, beam_mod) as stats:
        assert det.conflict_endpoint_is_safe() is False
        assert det.validate_conflict_pair("a b c", "a b d", "default") == (False, 0.0, None)
    assert stub.requests == []
    assert (stats.calls, stats.transport_errors) == (1, 1)


def test_preview_does_not_validate_when_only_the_library_env_enabled_detection(monkeypatch, stub):
    """Loci's validation off, but MNEMOSYNE_* env switched the detector on and
    points it at a keyless http endpoint: the preview must not spend calls it
    cannot account for."""
    monkeypatch.setattr(det, "LLM_CONFLICT_DETECTION_ENABLED", True)
    monkeypatch.setattr(det, "CONFLICT_LLM_BASE_URL", stub.url)
    monkeypatch.setattr(det, "CONFLICT_LLM_API_KEY", "")
    fb = FakeBeam(pairs=[("w0", "w1")])
    with cl.conflict_validation(_cfg(stub.url, enabled=False), det, beam_mod):
        out = cl.preview_conflicts(fb, [{"ids": ["w0", "w1"]}], det)
    assert out == {"pairs_detected": 1, "pairs_validated": 0, "pairs_failed": 0,
                   "would_invalidate": 0}
    assert stub.requests == []


def test_preview_validates_when_loci_enabled_it(monkeypatch, stub):
    """Twin: same fixture with Loci's validation on."""
    fb = FakeBeam(pairs=[("w0", "w1")])
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        out = cl.preview_conflicts(fb, [{"ids": ["w0", "w1"]}], det)
    assert out == {"pairs_detected": 1, "pairs_validated": 1, "pairs_failed": 0,
                   "would_invalidate": 1}
    assert len(stub.requests) == 1


def test_preview_cost_entries_go_to_the_given_db(tmp_path, stub):
    cost = tmp_path / "cost.db"
    fb = FakeBeam(pairs=[("w0", "w1"), ("w2", "w3")])
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
        cl.preview_conflicts(fb, [{"ids": ["w0", "w1", "w2", "w3"]}], det, cost)
    conn = sqlite3.connect(cost)
    try:
        rows = conn.execute("SELECT session_id, memory_count, token_count, model "
                            "FROM cost_entries").fetchall()
    finally:
        conn.close()
    assert rows == [("default", 2, 15, "simple-tier")] * 2


class ShortCircuitDetector:
    """Dependency fake: a validator that calls the transport for the first pair
    only and answers later ones without a call (as a library could, e.g. from a
    cache), returning the library's no-verdict tuple."""
    LLM_CONFLICT_DETECTION_ENABLED = False
    CONFLICT_LLM_BASE_URL = ""
    CONFLICT_LLM_API_KEY = ""
    CONFLICT_LLM_MODEL = "m"

    def __init__(self):
        self.transport_calls = 0
        me = self

        def safe():
            return True

        def call(prompt, **k):
            me.transport_calls += 1
            return json.dumps({"is_conflict": True, "confidence": 0.9, "correct_fact": "x"}), 1, 1

        def validate(older, newer, session_id, *a, **k):
            if me.transport_calls == 0:
                me._call_conflict_llm_with_retry("p")
                return True, 0.9, "x"
            return False, 0.0, None

        self.conflict_endpoint_is_safe = safe
        self._call_conflict_llm_with_retry = call
        self.validate_conflict_pair = validate


def test_a_validation_without_its_own_reply_is_not_counted_from_the_previous_one():
    """The second pair got no reply of its own; the first pair's reply must not
    be read as its verdict."""
    d = ShortCircuitDetector()
    with cl.conflict_validation(_cfg("http://127.0.0.1:1"), d, None) as stats:
        assert d.validate_conflict_pair("a", "b", "default") == (True, 0.9, "x")
        assert d.validate_conflict_pair("c", "d", "default") == (False, 0.0, None)
    assert d.transport_calls == 1
    assert (stats.calls, stats.validated, stats.confirmed, stats.failed,
            stats.transport_errors) == (2, 1, 1, 1, 1)


def test_each_validation_with_its_own_reply_is_validated(stub):
    """Twin: two pairs, two replies, two verdicts."""
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod) as stats:
        det.validate_conflict_pair("a b", "a c", "default")
        det.validate_conflict_pair("d e", "d f", "default")
    assert len(stub.requests) == 2
    assert (stats.calls, stats.validated, stats.failed) == (2, 2, 0)


def test_conflict_validation_reports_busy_while_another_run_holds_the_lock(monkeypatch, stub):
    monkeypatch.setenv("LOCI_CONSOLIDATE_LOCK_TIMEOUT_S", "0.05")
    held, release = threading.Event(), threading.Event()

    def hold():
        with cc.run_lock():
            held.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    assert held.wait(10)
    original = _detector_state()
    try:
        with pytest.raises(cc.ConsolidationBusy, match=r"holds the lock \(waited 0\.05 s\)"):
            with cl.conflict_validation(_cfg(stub.url), det, beam_mod):
                pass
        assert _detector_state() == original      # nothing patched
    finally:
        release.set()
        t.join(10)
    with cl.conflict_validation(_cfg(stub.url), det, beam_mod):   # twin: free again
        assert det.LLM_CONFLICT_DETECTION_ENABLED is True
