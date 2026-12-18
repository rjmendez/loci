"""memory_self_check: wall-clock budget, partial results, and the judge/embedding cache.

Live 2026-12-17: the LLM contradiction pass (MEMCHECK_LLM_CONTRADICTION=1 on the
live server) embedded every finding of every investigation and ran up to 40 serial
judge calls per investigation on every run, ~0.25 s per embedded text and 5-31 s
per judge call. 77 of 472 investigations took 508 s with the judge NOT called, so
the tool never answered inside the client's 240 s limit.

The fixes under test: a budget after which the tool returns what it has, labelled
partial with exact checked/unchecked counts and nothing recorded for unchecked
investigations; and a persistent cache so a re-run only pays for new findings.

Fakes stand in for the dependencies only (embeddings, the LLM, Qdrant recording,
the clock). The unit under test, memory_self_check, runs unmodified.
"""
import json
import pathlib
import sqlite3
import threading
import time

import openrouter
import pytest
import server
from memcheck import llm as mllm
from memcheck.cache import MemcheckCache

_REAL_CALL_LLM = mllm.call_llm

CONTRADICT = json.dumps({"contradict": True, "claim": "state"})
STEP_S = 30.0  # fake seconds each judge call takes


def _write_inv(root, inv, texts):
    d = root / inv
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"{inv}-f{i}", "record_type": "observed", "text": t} for i, t in enumerate(texts)]
    (d / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _texts(inv):
    return [
        f"{inv} gateway relay alpha is enabled on the north mast",
        f"{inv} gateway relay alpha is disabled on the north mast",
        f"{inv} gateway relay alpha was rebooted at noon on the north mast",
    ]


class Rig:
    """Clock, embedding and judge fakes. Each judge call advances the clock STEP_S."""

    def __init__(self, monkeypatch, tmp_path):
        self.now = 0.0
        self.judge_prompts = []
        self.embed_batches = []
        self.recorded = []
        self.root = tmp_path / "mem"
        self.root.mkdir()
        for inv in ("inv-a", "inv-b", "inv-c"):
            _write_inv(self.root, inv, _texts(inv))
        monkeypatch.setattr(server, "MEMORY_DIR", self.root)
        monkeypatch.setenv("LOCI_MEMORY_DIR", str(self.root))
        monkeypatch.delenv("LOCI_MEMCHECK_CACHE", raising=False)
        monkeypatch.delenv("LOCI_SELF_CHECK_BUDGET_S", raising=False)
        monkeypatch.delenv("MEMCHECK_LLM_CONTRADICTION", raising=False)
        # The judge chain is part of the cache key: pin it to local Ollama only.
        for var in ("ANTHROPIC_API_KEY", "GITHUB_COPILOT_OAUTH_TOKEN", "GITHUB_TOKEN",
                    "MEMCHECK_LLM_PROVIDER", "LOCI_MEMCHECK_NO_REMOTE",
                    "MEMCHECK_ANTHROPIC_MODEL", "MEMCHECK_COPILOT_MODEL"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(openrouter, "available", lambda: False)
        monkeypatch.setattr(server, "_self_check_clock", lambda: self.now)
        monkeypatch.setattr(mllm, "embed_texts", self.embed)
        monkeypatch.setattr(mllm, "call_llm", self.judge)
        monkeypatch.setattr(mllm, "_embed_model", lambda: "fake-embed")
        monkeypatch.setattr(mllm, "_llm_model", lambda: "fake-judge")
        monkeypatch.setattr(server, "_get_qdrant", lambda: (object(), "loci_memory"))
        monkeypatch.setattr(server, "_record_verdicts", self.record)

    def embed(self, texts, **kw):
        self.embed_batches.append(list(texts))
        return [[1.0, 0.0] for _ in texts]  # one subject: every pair clears the gate

    def judge(self, prompt, **kw):
        self.judge_prompts.append(prompt)
        self.now += STEP_S
        return CONTRADICT

    def record(self, verdicts):
        self.recorded.append(list(verdicts))
        return True

    def run(self, **kw):
        kw.setdefault("record", True)
        return json.loads(server.memory_self_check(llm_verify=True, **kw))


def _recorded(rig):
    """Sorted (investigation, verdict_type) of every verdict handed to the recorder."""
    return sorted((v.refs[0].rsplit("-f", 1)[0], v.verdict_type) for b in rig.recorded for v in b)


def _unchecked(out):
    return [(u["investigation_id"], u["reason"]) for u in out["unchecked_investigations"]]


UNSUP = "unsupported_observed"
CONTRA = "contradiction"


# --------------------------------------------------------------------------- #
# budget exhausted -> partial, labelled, exact counts, nothing recorded for unchecked
# --------------------------------------------------------------------------- #
def test_budget_exhausted_returns_labelled_partial(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=100)

    # LLM pass: inv-a 3 judge calls, t 0 -> 90; inv-b one call to 120, then out of time.
    assert len(rig.judge_prompts) == 4
    assert out["partial"] is True
    assert out["budget"] == {
        "budget_s": 100.0,
        "elapsed_s": 120.0,
        "investigations_total": 3,
        "investigations_checked": 1,
        "investigations_unchecked": 2,
    }
    # The offline checks still cover every investigation.
    assert out["investigation_ids"] == ["inv-a", "inv-b", "inv-c"]
    assert _unchecked(out) == [
        ("inv-b", "budget exhausted during llm_verify: judged 1 of 3 pairs"),
        ("inv-c", "budget exhausted before the llm pass started"),
    ]
    assert out["counts"] == {"unsupported_observed": 9, "contradiction": 3,
                             "hallucination_candidates": 3, "superseded": 0}
    by_inv = {e["investigation_id"]: (e["counts"]["contradiction"], e.get("unchecked")) for e in out["investigations"]}
    assert by_inv == {
        "inv-a": (3, None),
        "inv-b": (0, {"checks": ["contradiction", "hallucination_candidates"],
                      "reason": "budget exhausted during llm_verify: judged 1 of 3 pairs"}),
        "inv-c": (0, {"checks": ["contradiction", "hallucination_candidates"],
                      "reason": "budget exhausted before the llm pass started"}),
    }
    assert "PARTIAL" in out["advisory"]
    # Contradiction verdicts are recorded for the investigation whose check finished only.
    assert _recorded(rig) == sorted([("inv-a", CONTRA)] * 3 + [(i, UNSUP) for i in ("inv-a", "inv-b", "inv-c")] * 3)


def test_budget_not_exhausted_checks_everything(monkeypatch, tmp_path):
    """Positive twin on the same fixture: enough budget, nothing partial."""
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=1000)

    assert len(rig.judge_prompts) == 9
    assert out["partial"] is False
    assert out["budget"] == {
        "budget_s": 1000.0,
        "elapsed_s": 270.0,
        "investigations_total": 3,
        "investigations_checked": 3,
        "investigations_unchecked": 0,
    }
    assert out["investigation_ids"] == ["inv-a", "inv-b", "inv-c"]
    assert out["unchecked_investigations"] == []
    assert [e.get("unchecked") for e in out["investigations"]] == [None, None, None]
    assert "PARTIAL" not in out["advisory"]
    assert out["counts"] == {"unsupported_observed": 9, "contradiction": 9,
                             "hallucination_candidates": 9, "superseded": 0}
    assert _recorded(rig) == sorted([(i, t) for i in ("inv-a", "inv-b", "inv-c") for t in (CONTRA, UNSUP)] * 3)


def test_investigations_are_checked_in_name_order_whatever_the_filesystem_lists(monkeypatch, tmp_path):
    """ext4 lists a directory in hash order: the report must not depend on it."""
    rig = Rig(monkeypatch, tmp_path)
    real_iterdir = pathlib.Path.iterdir

    def reversed_iterdir(self):
        entries = list(real_iterdir(self))
        return iter(sorted(entries, reverse=True)) if self == rig.root else iter(entries)

    monkeypatch.setattr(pathlib.Path, "iterdir", reversed_iterdir)
    out = rig.run(budget_s=1000)

    assert [p.name for p in rig.root.iterdir() if p.is_dir()] == ["inv-c", "inv-b", "inv-a"]
    assert out["investigation_ids"] == ["inv-a", "inv-b", "inv-c"]


def test_zero_budget_means_unlimited(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=0)
    assert out["partial"] is False
    assert out["budget"]["budget_s"] is None
    assert out["budget"]["investigations_checked"] == 3
    assert len(rig.judge_prompts) == 9


def test_budget_default_comes_from_env(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_SELF_CHECK_BUDGET_S", "40")
    out = rig.run()
    # 40 s: inv-a judges at t=0 and t=30, then t=60 is past the deadline.
    assert out["budget"]["budget_s"] == 40.0
    assert out["partial"] is True
    assert _unchecked(out) == [
        ("inv-a", "budget exhausted during llm_verify: judged 2 of 3 pairs"),
        ("inv-b", "budget exhausted before the llm pass started"),
        ("inv-c", "budget exhausted before the llm pass started"),
    ]
    assert _recorded(rig) == sorted([(i, UNSUP) for i in ("inv-a", "inv-b", "inv-c")] * 3)


def test_budget_default_without_env_is_150(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run()
    # 150 s: inv-a (0-90), inv-b judges at 90 and 120, out of time at 150.
    assert out["budget"]["budget_s"] == 150.0
    assert out["budget"]["investigations_checked"] == 1
    assert _unchecked(out)[0] == ("inv-b", "budget exhausted during llm_verify: judged 2 of 3 pairs")


def test_llm_pass_runs_smallest_investigation_first(monkeypatch, tmp_path):
    """inv-0 sorts first by name but has more findings, so it goes last."""
    rig = Rig(monkeypatch, tmp_path)
    _write_inv(rig.root, "inv-0", _texts("inv-0") + ["inv-0 gateway relay alpha has a new antenna on the north mast"])
    out = rig.run(budget_s=100, record=False)
    assert _unchecked(out) == [
        ("inv-b", "budget exhausted during llm_verify: judged 1 of 3 pairs"),
        ("inv-c", "budget exhausted before the llm pass started"),
        ("inv-0", "budget exhausted before the llm pass started"),
    ]
    assert out["budget"]["investigations_checked"] == 1
    assert [e["investigation_id"] for e in out["investigations"] if "unchecked" not in e] == ["inv-a"]


def test_llm_pass_order_twin_all_finish(monkeypatch, tmp_path):
    """Twin: same fixture with enough budget, the larger investigation is checked too."""
    rig = Rig(monkeypatch, tmp_path)
    _write_inv(rig.root, "inv-0", _texts("inv-0") + ["inv-0 gateway relay alpha has a new antenna on the north mast"])
    out = rig.run(budget_s=0, record=False)
    assert out["unchecked_investigations"] == []
    assert len(rig.judge_prompts) == 15
    assert {e["investigation_id"]: e["counts"]["contradiction"] for e in out["investigations"]} == {
        "inv-0": 6, "inv-a": 3, "inv-b": 3, "inv-c": 3}


def test_single_investigation_budget_exhausted(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(investigation_id="inv-a", budget_s=50)
    assert out["partial"] is True
    assert sorted(v["verdict_type"] for v in out["verdicts"]) == [UNSUP] * 3
    assert out["counts"]["contradiction"] == 0
    assert out["counts"]["hallucination_candidates"] == 0
    assert _unchecked(out) == [("inv-a", "budget exhausted during llm_verify: judged 2 of 3 pairs")]
    assert _recorded(rig) == [("inv-a", UNSUP)] * 3


def test_single_investigation_within_budget(monkeypatch, tmp_path):
    """Twin of the above: same investigation, enough budget."""
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(investigation_id="inv-a", budget_s=100)
    assert out["partial"] is False
    assert out["unchecked_investigations"] == []
    assert sorted(v["verdict_type"] for v in out["verdicts"]) == [CONTRA] * 3 + [UNSUP] * 3
    assert _recorded(rig) == sorted([("inv-a", CONTRA)] * 3 + [("inv-a", UNSUP)] * 3)


def test_hung_judge_call_is_abandoned_at_the_deadline(monkeypatch, tmp_path):
    """A judge call that never returns must not hold the tool past its budget (real clock)."""
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setattr(server, "_self_check_clock", time.monotonic)
    release = threading.Event()
    calls = []

    def hung(prompt, **kw):
        calls.append(prompt)
        release.wait(30)
        return CONTRADICT

    monkeypatch.setattr(mllm, "call_llm", hung)
    try:
        t0 = time.monotonic()
        out = rig.run(investigation_id="inv-a", budget_s=0.5)
        took = time.monotonic() - t0
    finally:
        release.set()
    assert len(calls) == 1
    assert took < 10.0
    assert out["partial"] is True
    assert _unchecked(out) == [("inv-a", "budget exhausted during llm_verify: judged 0 of 3 pairs")]
    assert _recorded(rig) == [("inv-a", UNSUP)] * 3

# --------------------------------------------------------------------------- #
# cache: a re-run pays only for what changed
# --------------------------------------------------------------------------- #
def test_rerun_uses_cached_embeddings_and_judgements(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    first = rig.run(budget_s=0, record=False)
    assert len(rig.judge_prompts) == 9
    assert sum(len(b) for b in rig.embed_batches) == 9
    rig.judge_prompts.clear()
    rig.embed_batches.clear()

    second = rig.run(budget_s=0, record=False)
    assert rig.judge_prompts == []
    assert rig.embed_batches == []
    sig = lambda o: sorted((e["investigation_id"], v["verdict_type"], v["subject_signature"])  # noqa: E731
                           for e in o["investigations"] for v in e["verdicts"])
    assert sig(second) == sig(first)
    assert second["counts"] == first["counts"]


def test_rerun_without_cache_pays_again(monkeypatch, tmp_path):
    """Twin: cache switched off, the second run repeats every call."""
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_MEMCHECK_CACHE", "off")
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    rig.embed_batches.clear()
    rig.run(budget_s=0, record=False)
    assert len(rig.judge_prompts) == 9
    assert sum(len(b) for b in rig.embed_batches) == 9
    assert not (rig.root / "_memcheck_cache.sqlite").exists()


def test_changed_finding_rejudges_only_its_pairs(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    rig.embed_batches.clear()
    texts = _texts("inv-b")
    texts[2] = "inv-b gateway relay alpha lost power at dusk on the north mast"
    _write_inv(rig.root, "inv-b", texts)

    rig.run(budget_s=0, record=False)
    assert rig.embed_batches == [[texts[2]]]
    assert len(rig.judge_prompts) == 2
    assert all(texts[2] in p for p in rig.judge_prompts)


def test_partial_runs_converge_through_the_cache(monkeypatch, tmp_path):
    """Each budgeted run keeps its judgements, so repeated runs finish the corpus."""
    rig = Rig(monkeypatch, tmp_path)
    first = rig.run(budget_s=100, record=False)
    second = rig.run(budget_s=100, record=False)
    third = rig.run(budget_s=100, record=False)
    assert [r["budget"]["investigations_checked"] for r in (first, second, third)] == [1, 2, 3]
    assert _unchecked(second) == [("inv-c", "budget exhausted during llm_verify: judged 2 of 3 pairs")]
    assert third["partial"] is False
    assert third["counts"]["contradiction"] == 9
    assert len(rig.judge_prompts) == 9  # every pair judged exactly once across the three runs


def test_cache_disabled_by_default_for_lexical_only_runs(monkeypatch, tmp_path):
    """No LLM pass, no cache file: the cache belongs to llm_verify only."""
    rig = Rig(monkeypatch, tmp_path)
    out = json.loads(server.memory_self_check(record=False, budget_s=0))
    assert out["partial"] is False
    assert rig.judge_prompts == []
    assert not (rig.root / "_memcheck_cache.sqlite").exists()


def test_cache_file_written_for_llm_runs(monkeypatch, tmp_path):
    """Twin of the above: the LLM pass creates the cache next to the investigations."""
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    assert (rig.root / "_memcheck_cache.sqlite").is_file()


def test_bad_budget_value_is_rejected(monkeypatch, tmp_path):
    Rig(monkeypatch, tmp_path)
    out = json.loads(server.memory_self_check(record=False, budget_s=-5))
    assert out == {"error": "budget_s must be >= 0 (0 = no budget), got -5"}


# --------------------------------------------------------------------------- #
# judge failures: reported, and not retried on every run
# --------------------------------------------------------------------------- #
FLAKY = "inv-b gateway relay alpha was rebooted"


def _flaky_judge(rig):
    def judge(prompt, **kw):
        rig.judge_prompts.append(prompt)
        rig.now += STEP_S
        return None if FLAKY in prompt else CONTRADICT  # every provider failed
    return judge


def test_judge_failures_are_reported_not_read_as_clean(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setattr(mllm, "call_llm", _flaky_judge(rig))
    out = rig.run(budget_s=0, record=False)
    assert out["degraded"] is True
    assert out["degraded_checks"] == ["inv-b:llm_verify: incomplete: judge failed on 2 of 3 pairs"]
    assert out["llm_verify_applied"] is False
    # inv-b keeps the one pair the judge answered.
    by_inv = {e["investigation_id"]: e["counts"]["contradiction"] for e in out["investigations"]}
    assert by_inv == {"inv-a": 3, "inv-b": 1, "inv-c": 3}


def test_all_judged_is_not_degraded(monkeypatch, tmp_path):
    """Twin of the above: same fixture, a judge that always answers."""
    rig = Rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=0, record=False)
    assert out["degraded"] is False
    assert out["degraded_checks"] == []
    assert out["llm_verify_applied"] is True


def test_failed_pairs_not_retried_within_window(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setattr(mllm, "call_llm", _flaky_judge(rig))
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    out = rig.run(budget_s=0, record=False)
    assert rig.judge_prompts == []
    assert out["degraded_checks"] == ["inv-b:llm_verify: incomplete: judge failed on 2 of 3 pairs"]


def test_failed_pairs_retried_when_window_is_zero(monkeypatch, tmp_path):
    """Twin: LOCI_MEMCHECK_JUDGE_RETRY_S=0 retries the failed pairs on every run."""
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_MEMCHECK_JUDGE_RETRY_S", "0")
    monkeypatch.setattr(mllm, "call_llm", _flaky_judge(rig))
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    rig.run(budget_s=0, record=False)
    assert len(rig.judge_prompts) == 2
    assert all(FLAKY in p for p in rig.judge_prompts)


# --------------------------------------------------------------------------- #
# review fixes (PR #572): judge-chain cache key, contradiction gate, corrupt rows
# --------------------------------------------------------------------------- #
def _use_anthropic(monkeypatch, model):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("MEMCHECK_ANTHROPIC_MODEL", model)


def test_call_llm_reports_the_fallback_provider_that_answered(monkeypatch, tmp_path):
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    ollama_calls = []
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: ollama_calls.append(a) or None)
    monkeypatch.setattr(mllm, "_call_anthropic", lambda prompt, timeout, max_tokens: "from-anthropic")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == "from-anthropic"
    assert len(ollama_calls) == 1
    assert report == {"provider": "anthropic", "model": "claude-x"}


def test_call_llm_reports_ollama_when_it_answers(monkeypatch, tmp_path):
    """Twin: same config, Ollama answers first."""
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    anthropic_calls = []
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: "from-ollama")
    monkeypatch.setattr(mllm, "_call_anthropic",
                        lambda *a: anthropic_calls.append(a) or "from-anthropic")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == "from-ollama"
    assert anthropic_calls == []
    assert report == {"provider": "ollama", "model": "fake-judge"}


def _judge_rows(rig):
    db = sqlite3.connect(str(rig.root / "_memcheck_cache.sqlite"))
    try:
        return [json.loads(v) for (v,) in db.execute("SELECT v FROM judge")]
    finally:
        db.close()


def test_fallback_verdict_is_stored_with_the_provider_that_answered(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    monkeypatch.setattr(mllm, "call_llm", _REAL_CALL_LLM)
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: None)
    monkeypatch.setattr(mllm, "_call_anthropic", lambda *a: CONTRADICT)
    out = rig.run(budget_s=0, record=False)
    assert out["counts"]["contradiction"] == 9
    rows = _judge_rows(rig)
    assert len(rows) == 9
    assert [r["answered_by"] for r in rows] == [{"provider": "anthropic", "model": "claude-x"}] * 9


def test_ollama_verdict_is_stored_with_ollama(monkeypatch, tmp_path):
    """Twin: same fixture, Ollama answers; the rows name Ollama and its model."""
    rig = Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    monkeypatch.setattr(mllm, "call_llm", _REAL_CALL_LLM)
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: CONTRADICT)
    monkeypatch.setattr(mllm, "_call_anthropic", lambda *a: None)
    rig.run(budget_s=0, record=False)
    rows = _judge_rows(rig)
    assert [r["answered_by"] for r in rows] == [{"provider": "ollama", "model": "fake-judge"}] * 9


def test_changing_a_fallback_model_is_a_cache_miss(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    monkeypatch.setenv("MEMCHECK_ANTHROPIC_MODEL", "claude-y")
    rig.run(budget_s=0, record=False)
    assert len(rig.judge_prompts) == 9


def test_unchanged_judge_chain_is_a_cache_hit(monkeypatch, tmp_path):
    """Twin: same chain on the second run, every judgement served from the cache."""
    rig = Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    rig.run(budget_s=0, record=False)
    assert rig.judge_prompts == []


def test_no_remote_switch_is_a_cache_miss(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setattr(openrouter, "available", lambda: True)
    rig.run(budget_s=0, record=False)
    rig.judge_prompts.clear()
    monkeypatch.setenv("LOCI_MEMCHECK_NO_REMOTE", "1")
    rig.run(budget_s=0, record=False)
    assert len(rig.judge_prompts) == 9


def test_judge_chain_lists_each_usable_provider_and_model(monkeypatch, tmp_path):
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    monkeypatch.setattr(openrouter, "available", lambda: True)
    assert mllm.judge_chain() == [
        ("ollama", "fake-judge"),
        ("openrouter", ",".join(openrouter.DEFAULT_LADDER)),
        ("anthropic", "claude-x"),
    ]
    monkeypatch.setenv("LOCI_MEMCHECK_NO_REMOTE", "1")
    assert mllm.judge_chain() == [("ollama", "fake-judge"), ("anthropic", "claude-x")]


# --- the contradiction gate: a budget-cut investigation keeps no lexical verdicts ---
def _lexical_rig(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    texts = _texts("inv-c")
    texts[1] = "inv-c gateway relay alpha is not enabled on the north mast"
    _write_inv(rig.root, "inv-c", texts)
    return rig


def test_lexical_check_fires_on_the_gate_fixture(monkeypatch, tmp_path):
    """Precondition for the two gate tests: inv-c has lexical contradictions."""
    rig = _lexical_rig(monkeypatch, tmp_path)
    out = json.loads(server.memory_self_check(investigation_id="inv-c", record=False))
    assert out["counts"]["contradiction"] == 2
    assert rig.judge_prompts == []


def test_budget_cut_investigation_records_no_contradiction_verdicts(monkeypatch, tmp_path):
    rig = _lexical_rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=100)
    assert _unchecked(out)[-1] == ("inv-c", "budget exhausted before the llm pass started")
    inv_c = next(e for e in out["investigations"] if e["investigation_id"] == "inv-c")
    assert inv_c["counts"]["contradiction"] == 0
    assert [v["verdict_type"] for v in inv_c["verdicts"]] == [UNSUP] * 3
    assert [r for r in _recorded(rig) if r[0] == "inv-c"] == [("inv-c", UNSUP)] * 3


def test_checked_investigation_records_its_contradiction_verdicts(monkeypatch, tmp_path):
    """Twin: same fixture, enough budget, inv-c's LLM-verified verdicts are recorded."""
    rig = _lexical_rig(monkeypatch, tmp_path)
    out = rig.run(budget_s=0)
    assert out["unchecked_investigations"] == []
    inv_c = next(e for e in out["investigations"] if e["investigation_id"] == "inv-c")
    assert inv_c["counts"]["contradiction"] == 3
    assert [r for r in _recorded(rig) if r[0] == "inv-c"] == sorted([("inv-c", CONTRA)] * 3 + [("inv-c", UNSUP)] * 3)


# --- a corrupt cache row is a miss, and is deleted ---
def _corrupt(rig, judge_value, emb_value):
    db = sqlite3.connect(str(rig.root / "_memcheck_cache.sqlite"))
    try:
        db.execute("UPDATE judge SET v = ?", (judge_value,))
        if emb_value is not None:
            db.execute("UPDATE emb SET v = ?", (emb_value,))
        db.commit()
    finally:
        db.close()


def test_corrupt_cache_rows_are_misses_and_get_replaced(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    _corrupt(rig, "{not json", b"\x01\x02\x03")
    rig.judge_prompts.clear()
    rig.embed_batches.clear()

    out = rig.run(budget_s=0, record=False)
    assert out["degraded_checks"] == []
    assert out["llm_verify_applied"] is True
    assert out["counts"]["contradiction"] == 9
    assert len(rig.judge_prompts) == 9
    assert sum(len(b) for b in rig.embed_batches) == 9
    # The bad rows were replaced with good ones: the third run is free.
    rig.judge_prompts.clear()
    rig.embed_batches.clear()
    rig.run(budget_s=0, record=False)
    assert rig.judge_prompts == []
    assert rig.embed_batches == []


def test_non_object_judge_row_is_a_miss(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    _corrupt(rig, "[1, 2]", None)
    rig.judge_prompts.clear()
    out = rig.run(budget_s=0, record=False)
    assert out["degraded_checks"] == []
    assert len(rig.judge_prompts) == 9


def test_intact_cache_rows_are_hits(monkeypatch, tmp_path):
    """Twin of the corrupt-row tests: rows rewritten with their own values stay hits."""
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    db = sqlite3.connect(str(rig.root / "_memcheck_cache.sqlite"))
    try:
        judge_vals = {v for (v,) in db.execute("SELECT v FROM judge")}
        emb_vals = {bytes(v) for (v,) in db.execute("SELECT v FROM emb")}
    finally:
        db.close()
    assert len(judge_vals) == 1 and len(emb_vals) == 1
    _corrupt(rig, judge_vals.pop(), emb_vals.pop())
    rig.judge_prompts.clear()
    rig.embed_batches.clear()
    rig.run(budget_s=0, record=False)
    assert rig.judge_prompts == []
    assert rig.embed_batches == []


def test_cache_deletes_corrupt_rows(tmp_path):
    cache = MemcheckCache(tmp_path / "c.sqlite", embed_model="e", judge_model="j")
    cache.put_judgement("p", {"contradict": False})
    cache.put_vectors(["t"], [[1.0, 2.0]])
    assert cache.get_judgement("p") == {"contradict": False}
    assert cache.get_vectors(["t"]) == [[1.0, 2.0]]
    cache.close()
    db = sqlite3.connect(str(tmp_path / "c.sqlite"))
    db.execute("UPDATE judge SET v = '{'")
    db.execute("UPDATE emb SET v = ?", (b"\x01",))
    db.commit()
    db.close()
    assert cache.get_judgement("p") is None
    assert cache.get_vectors(["t"]) == [None]
    cache.close()
    db = sqlite3.connect(str(tmp_path / "c.sqlite"))
    try:
        assert db.execute("SELECT COUNT(*) FROM judge").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM emb").fetchone()[0] == 0
    finally:
        db.close()


# --- nits: cache closed on error, bad budget env, investigation_id must be a dir ---
class _RecordingCache:
    def __init__(self, real):
        self.real = real
        self.closes = 0

    def __getattr__(self, name):
        return getattr(self.real, name)

    def close(self):
        self.closes += 1
        self.real.close()


def _recording_cache(monkeypatch, rig):
    made = []
    real_factory = server._memcheck_cache

    def factory():
        c = _RecordingCache(real_factory())
        made.append(c)
        return c
    monkeypatch.setattr(server, "_memcheck_cache", factory)
    return made


def test_cache_closed_when_the_check_raises(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    made = _recording_cache(monkeypatch, rig)

    class StoreBroken(Exception):
        pass

    def broken(path):
        raise StoreBroken("findings store unreadable")
    monkeypatch.setattr(server, "_read_jsonl", broken)
    with pytest.raises(StoreBroken, match="findings store unreadable"):
        rig.run(investigation_id="inv-a", budget_s=0)
    assert [c.closes for c in made] == [1]


def test_cache_closed_once_on_success(monkeypatch, tmp_path):
    """Twin: the same run without the failure closes the cache exactly once."""
    rig = Rig(monkeypatch, tmp_path)
    made = _recording_cache(monkeypatch, rig)
    out = rig.run(investigation_id="inv-a", budget_s=0)
    assert out["counts"]["contradiction"] == 3
    assert [c.closes for c in made] == [1]


def test_non_numeric_budget_env_falls_back_to_default(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_SELF_CHECK_BUDGET_S", "fast")
    out = rig.run()
    assert "error" not in out
    assert out["budget"]["budget_s"] == 150.0
    assert out["degraded"] is True
    assert out["degraded_checks"] == [
        "budget: LOCI_SELF_CHECK_BUDGET_S='fast' is not a number; used the default 150 s"]


def test_numeric_budget_env_is_not_degraded(monkeypatch, tmp_path):
    """Twin: a numeric value is used and adds no degraded note."""
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_SELF_CHECK_BUDGET_S", "1000")
    out = rig.run()
    assert out["budget"]["budget_s"] == 1000.0
    assert out["degraded"] is False
    assert out["degraded_checks"] == []


def test_cache_file_is_not_an_investigation(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    assert (rig.root / "_memcheck_cache.sqlite").is_file()
    out = json.loads(server.memory_self_check(investigation_id="_memcheck_cache.sqlite", record=False))
    assert out == {"error": "Investigation '_memcheck_cache.sqlite' not found."}


def test_investigation_directory_is_found(monkeypatch, tmp_path):
    """Twin: a real investigation directory in the same root is checked."""
    rig = Rig(monkeypatch, tmp_path)
    rig.run(budget_s=0, record=False)
    out = json.loads(server.memory_self_check(investigation_id="inv-a", record=False))
    assert out["investigation_id"] == "inv-a"
    assert out["counts"]["unsupported_observed"] == 3


# --------------------------------------------------------------------------- #
# review fixes 2 (PR #572): proxy-alias fallback, forced provider, budget env, empty blob
# --------------------------------------------------------------------------- #
import urllib.error  # noqa: E402

import llm_gateway  # noqa: E402
from loci.litellm_client import LiteLLMResponse  # noqa: E402

PROXY = "http://proxy.invalid:4000"
OLLAMA = "http://ollama.invalid:11434"
FALLBACK_TAG = "gemma-local:4b"


def _proxy_alias(monkeypatch, rig, proxy_up, content=CONTRADICT, deployment=None):
    """The local tier is a proxy alias ("fake-judge") with a direct-Ollama fallback; only the transport is faked."""
    sends = []

    def target(model, ollama_base=None):
        return llm_gateway.Target(PROXY, model, "k", True,
                                  fallback=lambda: llm_gateway.Target(OLLAMA, FALLBACK_TAG))

    def send(model, messages, *, base_url=None, **kw):
        sends.append((base_url, model))
        if base_url == PROXY and not proxy_up:
            raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        rig.now += STEP_S
        answered = deployment if (deployment and base_url == PROXY) else model
        return LiteLLMResponse(model=answered, content=content, prompt_tokens=10, completion_tokens=5,
                               total_tokens=15, latency_ms=1.0, raw={"model": answered})
    monkeypatch.setattr(mllm, "call_llm", _REAL_CALL_LLM)
    monkeypatch.setattr(llm_gateway, "chat_target", target)
    monkeypatch.setattr(llm_gateway.litellm_client, "call_litellm_proxy", send)
    return sends


def test_proxy_down_fallback_reports_the_ollama_tag(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=False)
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == CONTRADICT
    assert sends == [(PROXY, "fake-judge"), (OLLAMA, FALLBACK_TAG)]
    assert report == {"provider": "ollama", "model": FALLBACK_TAG, "fallback": True}


def test_proxy_up_reports_the_alias(monkeypatch, tmp_path):
    """Twin: the proxy answers; the report names the alias and no fallback."""
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=True)
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == CONTRADICT
    assert sends == [(PROXY, "fake-judge")]
    assert report == {"provider": "ollama", "model": "fake-judge"}


def test_proxy_down_fallback_verdicts_are_not_cached(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=False)
    out = rig.run(budget_s=0, record=False)
    assert out["counts"]["contradiction"] == 9
    assert sends.count((OLLAMA, FALLBACK_TAG)) == 9
    assert _judge_rows(rig) == []
    sends.clear()
    rig.run(budget_s=0, record=False)
    assert sends.count((OLLAMA, FALLBACK_TAG)) == 9      # judged again: nothing was served from the cache


def test_proxy_up_verdicts_are_cached_with_the_alias(monkeypatch, tmp_path):
    """Twin: the proxy answers; the verdicts are cached, named by the alias, and the re-run is free."""
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=True)
    rig.run(budget_s=0, record=False)
    assert [r["answered_by"] for r in _judge_rows(rig)] == [{"provider": "ollama", "model": "fake-judge"}] * 9
    sends.clear()
    rig.run(budget_s=0, record=False)
    assert sends == []


def test_fallback_judge_reply_names_the_tag(monkeypatch, tmp_path):
    from memcheck.checks import contradiction_llm
    rig = Rig(monkeypatch, tmp_path)
    _proxy_alias(monkeypatch, rig, proxy_up=False)
    reply = contradiction_llm._default_judge("judge this")
    assert (str(reply), reply.answered_by) == (
        CONTRADICT, {"provider": "ollama", "model": FALLBACK_TAG, "fallback": True})


# --- MEMCHECK_LLM_PROVIDER forces the order ---
def test_forced_provider_goes_first(monkeypatch, tmp_path):
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    monkeypatch.setenv("MEMCHECK_LLM_PROVIDER", "anthropic")
    calls = []
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: calls.append("ollama") or "from-ollama")
    monkeypatch.setattr(mllm, "_call_anthropic", lambda *a: calls.append("anthropic") or "from-anthropic")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == "from-anthropic"
    assert calls == ["anthropic"]
    assert report == {"provider": "anthropic", "model": "claude-x"}
    assert mllm.judge_chain() == [("anthropic", "claude-x"), ("ollama", "fake-judge")]


def test_unforced_order_starts_with_ollama(monkeypatch, tmp_path):
    """Twin: same keys, no MEMCHECK_LLM_PROVIDER: Ollama is tried first."""
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    calls = []
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: calls.append("ollama") or "from-ollama")
    monkeypatch.setattr(mllm, "_call_anthropic", lambda *a: calls.append("anthropic") or "from-anthropic")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == "from-ollama"
    assert calls == ["ollama"]
    assert mllm.judge_chain() == [("ollama", "fake-judge"), ("anthropic", "claude-x")]


def test_forced_unknown_provider_maps_to_the_local_tier(monkeypatch, tmp_path):
    Rig(monkeypatch, tmp_path)
    _use_anthropic(monkeypatch, "claude-x")
    monkeypatch.setenv("MEMCHECK_LLM_PROVIDER", "LMStudio")
    calls = []
    monkeypatch.setattr(mllm, "_call_ollama", lambda *a, **k: calls.append("local") or "from-local")
    monkeypatch.setattr(mllm, "_call_anthropic", lambda *a: calls.append("anthropic") or "from-anthropic")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == "from-local"
    assert calls == ["local"]
    assert report == {"provider": "lmstudio", "model": "fake-judge"}
    assert mllm.judge_chain() == [("lmstudio", "fake-judge"), ("ollama", "fake-judge"),
                                  ("anthropic", "claude-x")]


# --- LOCI_SELF_CHECK_BUDGET_S: nan / inf / negative fall back to the default ---
@pytest.mark.parametrize("raw", ["nan", "inf", "-1"])
def test_unusable_budget_env_falls_back_to_default(monkeypatch, tmp_path, raw):
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_SELF_CHECK_BUDGET_S", raw)
    out = rig.run()
    assert "error" not in out
    assert out["budget"]["budget_s"] == 150.0
    assert out["degraded"] is True
    assert out["degraded_checks"] == [
        f"budget: LOCI_SELF_CHECK_BUDGET_S={raw!r} is not a finite number >= 0; used the default 150 s"]


@pytest.mark.parametrize("raw, used", [("0", None), ("7.5", 7.5)])
def test_usable_budget_env_is_used(monkeypatch, tmp_path, raw, used):
    """Twin: zero (no budget) and a finite positive value are taken as given, with no note."""
    rig = Rig(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCI_SELF_CHECK_BUDGET_S", raw)
    out = rig.run()
    assert out["budget"]["budget_s"] == used
    assert out["degraded_checks"] == []


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_budget_argument_is_rejected(monkeypatch, tmp_path, value):
    Rig(monkeypatch, tmp_path)
    out = json.loads(server.memory_self_check(record=False, budget_s=value))
    assert out == {"error": f"budget_s must be a finite number >= 0 (0 = no budget), got {value:g}"}


# --- an empty embedding blob is a miss and is deleted ---
def test_empty_embedding_blob_is_deleted(tmp_path):
    cache = MemcheckCache(tmp_path / "c.sqlite", embed_model="e", judge_model="j")
    cache.put_vectors(["t", "u"], [[1.0, 2.0], [3.0]])
    cache.close()
    db = sqlite3.connect(str(tmp_path / "c.sqlite"))
    db.execute("UPDATE emb SET v = ? WHERE v = ?", (b"", __import__("array").array("d", [1.0, 2.0]).tobytes()))
    db.commit()
    db.close()
    assert cache.get_vectors(["t", "u"]) == [None, [3.0]]
    cache.close()
    db = sqlite3.connect(str(tmp_path / "c.sqlite"))
    try:
        assert db.execute("SELECT COUNT(*) FROM emb").fetchone()[0] == 1
    finally:
        db.close()


# --------------------------------------------------------------------------- #
# review fixes 3 (PR #572): a failed fallback reply is not cached as the alias's failure
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", ["not json", ""], ids=["unparseable", "empty"])
def test_a_failed_fallback_reply_is_not_cached_so_the_proxy_is_asked_when_back(monkeypatch, tmp_path, bad):
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=False, content=bad)
    rig.run(budget_s=0, record=False)
    assert sends.count((OLLAMA, FALLBACK_TAG)) == 9
    assert _judge_rows(rig) == []
    sends = _proxy_alias(monkeypatch, rig, proxy_up=True)
    out = rig.run(budget_s=0, record=False)
    assert sends == [(PROXY, "fake-judge")] * 9
    assert out["counts"]["contradiction"] == 9


@pytest.mark.parametrize("bad", ["not json", ""], ids=["unparseable", "empty"])
def test_a_failed_proxy_reply_is_cached_and_not_asked_again(monkeypatch, tmp_path, bad):
    """Twin: the proxy itself (the alias's chain) failed the pairs; the failures are cached for judge_retry_s."""
    rig = Rig(monkeypatch, tmp_path)
    sends = _proxy_alias(monkeypatch, rig, proxy_up=True, content=bad)
    rig.run(budget_s=0, record=False)
    assert sends == [(PROXY, "fake-judge")] * 9
    assert [sorted(r) for r in _judge_rows(rig)] == [["at", "failed"]] * 9
    sends = _proxy_alias(monkeypatch, rig, proxy_up=True)
    rig.run(budget_s=0, record=False)
    assert sends == []


def test_an_empty_fallback_reply_reports_the_fallback(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _proxy_alias(monkeypatch, rig, proxy_up=False, content="")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) is None
    assert report == {"fallback": True}


def test_an_empty_proxy_reply_reports_no_fallback(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _proxy_alias(monkeypatch, rig, proxy_up=True, content="")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) is None
    assert report == {}


def test_the_deployment_model_the_proxy_names_is_reported(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _proxy_alias(monkeypatch, rig, proxy_up=True, deployment="ollama_chat/qwen3:8b")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == CONTRADICT
    assert report == {"provider": "ollama", "model": "fake-judge", "deployment_model": "ollama_chat/qwen3:8b"}


def test_a_proxy_naming_the_alias_adds_no_deployment_model(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    _proxy_alias(monkeypatch, rig, proxy_up=True, deployment="fake-judge")
    report: dict = {}
    assert _REAL_CALL_LLM("judge this", report=report) == CONTRADICT
    assert report == {"provider": "ollama", "model": "fake-judge"}
