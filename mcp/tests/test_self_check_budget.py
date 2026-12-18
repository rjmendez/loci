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
import threading
import time

import pytest

import server
from memcheck import llm as mllm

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
