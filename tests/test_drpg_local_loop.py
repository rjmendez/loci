"""DRPG policy evolution, end to end on this machine: litellm_call writes adherence, evolution reads it,
demotion persists, and the reader stops applying a demoted policy.

Before this change the loop was a no-op: the nightly GitHub workflow ran against empty /tmp dirs, nothing in
production wrote trajectory or adherence rows, evolve_policy wrote nothing on demote, and nothing read a
policy's (effective) constraints.

Mutation runs (each applied to the named file, confirmed red, reverted) are listed in the PR body.
"""
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from loci import drpg, policy as policy_mod
from loci.adherence import AdherenceStore, PolicyAdherenceRecord
from loci.drpg import MIN_STEPS_TO_DEMOTE, TrajectoryStore, adherence_steps, evolve_policy
from loci.policy import (
    Policy, PolicyBackend, PolicyTier, effective_constraints_for, probation_selected, probation_share,
)

REPO = Path(__file__).resolve().parents[1]
PROXY_MAP = {
    "nano": ["simple-tier"], "light": ["simple-tier"],
    "standard": ["medium-tier"], "medium": ["medium-tier"],
    "turbo": ["complex-tier"], "heavy": ["complex-tier"], "research": ["complex-tier"],
}
PROD = {"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok"}
# sha256(call id)[:8] / 2**32: call-15 -> 0.0833 (on probation at the default share 0.1), call-27 -> 0.1135 (not)
ON_PROBATION, NOT_ON_PROBATION = "call-15", "call-27"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "loci-home"
    monkeypatch.setenv("LOCI_HOME", str(root))
    monkeypatch.delenv("LOCI_ADHERENCE_DIR", raising=False)
    monkeypatch.delenv("LOCI_TRAJECTORY_DIR", raising=False)
    monkeypatch.delenv("LOCI_LEARNED_GENES", raising=False)
    monkeypatch.setenv("LOCI_LITELLM_TIER_MAP", json.dumps(PROXY_MAP))
    return root


def _policy(home, pid, tier=PolicyTier.STANDARD, discovery=False, status=None, config=None):
    cfg = {"discovery_mode": discovery}
    cfg.update(config or {})
    pol = Policy(policy_id=pid, title=f"policy {pid}", tier=tier, config=cfg)
    if status:
        pol.metadata.status = status
    PolicyBackend(home / "policies").store(pol)
    return pol


def _adh(home, pid, n, r_cor, context=PROD, start=0, ts=None):
    store = AdherenceStore(home / "adherence")
    for i in range(start, start + n):
        extra = {"timestamp": ts} if ts else {}
        store.record(PolicyAdherenceRecord(
            policy_id=pid, call_id=f"c{i}", tier_requested="standard", model_requested="m",
            model_used="m", was_downgraded=False, r_cor=r_cor, r_step=-0.01, context=dict(context), **extra))


def _zero_reward(r_cor, r_step):
    return {"r_ret": 0.0, "r_mem": 0.0, "r_ovp": 0.0, "r_bkp": 0.0, "r_ref": 0.0, "r_step": r_step, "r_cor": r_cor}


# ---------------------------------------------------------------------------
# the bridge: production adherence rows are reward steps
# ---------------------------------------------------------------------------

class TestAdherenceBridge:
    def test_production_rows_become_reward_steps(self, home):
        _adh(home, "pol-b", 1, 1.0)
        _adh(home, "pol-b", 1, 0.0, start=1)
        assert adherence_steps("pol-b", home / "adherence") == [
            {"step": 0, "action": "LLM_CALL", "policy_id": "pol-b", "source": "adherence", "call_id": "c0",
             "probation": False, "reward": _zero_reward(1.0, -0.01)},
            {"step": 1, "action": "LLM_CALL", "policy_id": "pol-b", "source": "adherence", "call_id": "c1",
             "probation": False, "reward": _zero_reward(0.0, -0.01)},
        ]

    def test_manual_and_not_applied_rows_are_not_steps(self, home):
        # the manual MCP tool writes no context; a demoted policy's call is recorded with policy_applied False
        _adh(home, "pol-b", 2, 1.0, context={})
        _adh(home, "pol-b", 2, 1.0, context={"source": "litellm_call", "policy_applied": False}, start=2)
        _adh(home, "pol-b", 1, 1.0, context={"source": "other-writer", "policy_applied": True}, start=4)
        assert adherence_steps("pol-b", home / "adherence") == []
        # twin: one production row on the same file is picked up, and only that one
        _adh(home, "pol-b", 1, 1.0, start=5)
        assert [s["call_id"] for s in adherence_steps("pol-b", home / "adherence")] == ["c5"]

    def test_out_of_range_rows_are_skipped(self, home):
        _adh(home, "pol-b", 1, 1.5)          # r_cor outside [-1, 1]: refused like a bad trajectory push
        _adh(home, "pol-b", 1, 0.5, start=1)
        assert [s["call_id"] for s in adherence_steps("pol-b", home / "adherence")] == ["c1"]

    def test_evolution_is_driven_by_adherence_alone(self, home):
        _policy(home, "pol-p")
        _adh(home, "pol-p", 5, 1.0)
        out = evolve_policy("pol-p", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence")
        # refinement weights: 1.0 * r_cor + (-0.1) * |r_step| = 1.0 - 0.001
        assert (out["action"], out["steps_analyzed"]) == ("promote", 5)
        assert out["score"] == pytest.approx(0.999, abs=1e-12)
        assert PolicyBackend(home / "policies").load("pol-p").metadata.version == 2

    def test_manual_rows_do_not_drive_evolution(self, home):
        _policy(home, "pol-p")
        _adh(home, "pol-p", 5, 1.0, context={})
        out = evolve_policy("pol-p", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence")
        assert (out["action"], out["steps_analyzed"], out["score"]) == ("keep", 0, 0.0)
        assert PolicyBackend(home / "policies").load("pol-p").metadata.version == 1

    def test_default_adherence_dir_is_loci_home(self, home):
        _policy(home, "pol-p")
        _adh(home, "pol-p", 5, 1.0)
        out = evolve_policy("pol-p", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"))
        assert (out["action"], out["steps_analyzed"]) == ("promote", 5)


# ---------------------------------------------------------------------------
# demotion persists; the reader skips demoted policies
# ---------------------------------------------------------------------------

class TestDemotePersists:
    def _evolve(self, home, pid):
        return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                             adherence_dir=home / "adherence")

    def test_demote_writes_status(self, home):
        _policy(home, "pol-d")
        _adh(home, "pol-d", MIN_STEPS_TO_DEMOTE, 0.0)
        out = self._evolve(home, "pol-d")
        assert out["action"] == "demote"
        assert out["score"] == pytest.approx(-0.001, abs=1e-12)
        reloaded = PolicyBackend(home / "policies").load("pol-d")
        assert (reloaded.metadata.status, reloaded.metadata.version, reloaded.metadata.source) == \
            ("demoted", 2, "drpg-demoted")

    def test_too_few_steps_do_not_demote(self, home):
        assert MIN_STEPS_TO_DEMOTE == 5
        _policy(home, "pol-d")
        _adh(home, "pol-d", MIN_STEPS_TO_DEMOTE - 1, 0.0)
        out = self._evolve(home, "pol-d")
        assert (out["action"], out["reason"]) == ("keep", "insufficient_data: 4 steps < 5 needed to demote")
        reloaded = PolicyBackend(home / "policies").load("pol-d")
        assert (reloaded.metadata.status, reloaded.metadata.version) == ("active", 1)

    def test_demoting_a_demoted_policy_does_not_rewrite_it(self, home):
        _policy(home, "pol-d")
        _adh(home, "pol-d", 5, 0.0)
        self._evolve(home, "pol-d")
        # the rows that demoted it are before status_since; bad probation rows after it demote again
        probation = {"source": "litellm_call", "policy_applied": True, "probation": True, "outcome": "empty"}
        _adh(home, "pol-d", 5, 0.0, context=probation, start=5, ts="2099-01-01T00:00:00+00:00")
        out = self._evolve(home, "pol-d")
        assert (out["action"], out["already_demoted"], out["steps_analyzed"]) == ("demote", True, 5)
        assert PolicyBackend(home / "policies").load("pol-d").metadata.version == 2

    def test_after_demotion_the_old_rows_no_longer_count(self, home):
        _policy(home, "pol-d")
        _adh(home, "pol-d", 5, 0.0)
        self._evolve(home, "pol-d")
        out = self._evolve(home, "pol-d")
        assert (out["action"], out["steps_analyzed"]) == ("keep", 0)

    def test_promote_reactivates_a_demoted_policy(self, home):
        _policy(home, "pol-d", status="demoted")
        _adh(home, "pol-d", 5, 1.0)
        assert self._evolve(home, "pol-d")["action"] == "promote"
        reloaded = PolicyBackend(home / "policies").load("pol-d")
        assert (reloaded.metadata.status, reloaded.metadata.source) == ("active", "drpg-evolved")

    def test_reader_applies_active_and_skips_demoted(self, home):
        active = _policy(home, "pol-a", tier=PolicyTier.LIGHT)
        demoted = _policy(home, "pol-x", tier=PolicyTier.LIGHT, status="demoted")
        assert effective_constraints_for(active) == {
            "max_context_chars": 2048, "max_retrieval_hops": 3, "max_refinement_steps": 2,
            "max_perspectives": 1, "max_fanout": 8, "session_limit": -1}
        assert effective_constraints_for(demoted) is None

    def test_old_policy_files_without_status_are_active(self, home):
        path = home / "policies"
        path.mkdir(parents=True)
        (path / "pol-old.json").write_text(json.dumps({
            "policy_id": "pol-old", "title": "t", "tier": "nano", "region": "memory",
            "metadata": {"created_at": "x", "updated_at": "x", "created_by": "y", "version": 3, "source": None}}))
        loaded = PolicyBackend(path).load("pol-old")
        assert loaded.metadata.status == "active"
        assert effective_constraints_for(loaded)["max_context_chars"] == 512


# ---------------------------------------------------------------------------
# litellm_call(policy_id=...): the production reader and writer
# ---------------------------------------------------------------------------

class _Recorder:
    def __init__(self, content="ok", exc=None, finish_reason="stop"):
        self.models, self.extra = [], []
        self.content, self.exc, self.finish_reason = content, exc, finish_reason

    def __call__(self, model, messages, max_tokens, temperature, **kw):
        self.models.append(model)
        self.extra.append(kw.get("extra_body"))
        if self.exc:
            raise self.exc
        content, finish = self.content, self.finish_reason

        class Resp:
            raw = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}

            def to_dict(self_inner):
                return {"model": model, "content": content}
        return Resp()


@pytest.fixture
def call(home, monkeypatch):
    sys.path.insert(0, str(REPO / "mcp"))
    from tools import litellm_tools

    class FakeServer:
        def __init__(self):
            self.tools = {}

        def tool(self):
            return lambda fn: self.tools.setdefault(fn.__name__, fn)

    fake = FakeServer()
    litellm_tools.register(fake)

    def go(rec=None, content="hi", call_id=NOT_ON_PROBATION, **kw):
        rec = rec or _Recorder()
        monkeypatch.setattr(litellm_tools, "call_litellm_proxy", rec)
        monkeypatch.setattr(litellm_tools, "_new_call_id", lambda: call_id)
        out = json.loads(fake.tools["litellm_call"](messages=[{"role": "user", "content": content}], **kw))
        return out, rec
    return go


def _records(home, pid):
    path = home / "adherence" / f"{pid}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class TestLitellmCallUnderPolicy:
    def test_active_policy_sets_the_tier_and_records_adherence(self, home, call):
        _policy(home, "pol-l", tier=PolicyTier.LIGHT)
        out, rec = call(model="complex-tier", tier="heavy", policy_id="pol-l")
        assert rec.models == ["simple-tier"]                 # the policy's light tier, not the caller's heavy
        assert out["policy"] == {"policy_id": "pol-l", "call_id": "call-27", "applied": True, "tier": "light",
                                 "probation": False, "adherence_recorded": True}
        [row] = _records(home, "pol-l")
        row.pop("timestamp")
        assert row == {
            "policy_id": "pol-l", "call_id": "call-27", "tier_requested": "light", "model_requested": "complex-tier",
            "model_used": "simple-tier", "was_downgraded": True, "r_cor": 1.0, "r_step": -0.01,
            "context": {"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok"}}

    def test_a_real_call_id_is_random_hex(self, home, call, monkeypatch):
        from tools import litellm_tools
        assert re.fullmatch(r"[0-9a-f]{32}", litellm_tools._new_call_id())

    def test_without_policy_id_nothing_is_recorded(self, home, call):
        out, rec = call(model="complex-tier", tier="heavy")
        assert rec.models == ["complex-tier"]
        assert "policy" not in out
        assert not (home / "adherence").exists()

    def test_demoted_policy_is_not_applied(self, home, call):
        _policy(home, "pol-l", tier=PolicyTier.LIGHT, status="demoted")
        out, rec = call(model="complex-tier", tier="heavy", policy_id="pol-l")
        assert rec.models == ["complex-tier"]               # the caller's heavy tier stands
        assert out["policy"] == {"policy_id": "pol-l", "call_id": "call-27", "applied": False, "reason": "demoted",
                                 "probation": False, "adherence_recorded": True}
        [row] = _records(home, "pol-l")
        assert row["context"] == {"source": "litellm_call", "policy_applied": False, "probation": False,
                                  "outcome": "ok"}
        assert adherence_steps("pol-l", home / "adherence") == []

    def test_context_over_the_policy_limit_is_not_sent(self, home, call):
        _policy(home, "pol-n", tier=PolicyTier.NANO)          # max_context_chars 512
        out, rec = call(model="simple-tier", content="x" * 513, policy_id="pol-n")
        assert rec.models == []
        assert out["error"] == "context 513 chars exceeds policy pol-n limit 512; the model was not called"
        [row] = _records(home, "pol-n")
        assert (row["r_cor"], row["context"]["outcome"]) == (0.0, "context_over_limit")

    def test_context_at_the_policy_limit_is_sent(self, home, call):
        _policy(home, "pol-n", tier=PolicyTier.NANO)
        out, rec = call(model="simple-tier", content="x" * 512, policy_id="pol-n")
        assert rec.models == ["simple-tier"]
        assert out["content"] == "ok"

    def test_learned_genes_tighten_the_limit_when_the_flag_is_on(self, home, call, tmp_path, monkeypatch):
        registry = tmp_path / "flags.toml"
        registry.write_text("")                               # learned_genes not registered off
        monkeypatch.setattr(policy_mod, "DEFAULT_FLAG_REGISTRY", registry)
        _policy(home, "pol-g", tier=PolicyTier.NANO, config={"learned_genes": {"context_chars_scale": 0.5}})
        out, rec = call(model="simple-tier", content="x" * 300, policy_id="pol-g")
        assert rec.models == ["simple-tier"]                  # flag env off: the tier's 512 applies
        monkeypatch.setenv("LOCI_LEARNED_GENES", "1")
        out, rec = call(model="simple-tier", content="x" * 300, policy_id="pol-g")
        assert rec.models == []
        assert out["error"] == "context 300 chars exceeds policy pol-g limit 256; the model was not called"

    def test_unknown_policy_is_refused(self, home, call):
        out, rec = call(model="simple-tier", policy_id="no-such")
        assert rec.models == []
        assert out["error"] == "policy not found: no-such; the model was not called"
        assert not (home / "adherence").exists()

    @pytest.mark.parametrize("rec, outcome", [
        (_Recorder(content=""), "empty"),
        (_Recorder(exc=ConnectionError("down")), "error"),
    ])
    def test_a_failed_call_records_zero_correctness(self, home, call, rec, outcome):
        _policy(home, "pol-f", tier=PolicyTier.LIGHT)
        call(rec=rec, model="simple-tier", policy_id="pol-f")
        [row] = _records(home, "pol-f")
        assert (row["r_cor"], row["context"]["outcome"]) == (0.0, outcome)


# ---------------------------------------------------------------------------
# the local nightly runner
# ---------------------------------------------------------------------------

def _nightly():
    spec = importlib.util.spec_from_file_location("policy_evolve_nightly", REPO / "scripts" / "policy_evolve_nightly.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestNightly:
    def _run(self, home, *extra):
        log = home / "logs" / "nightly.jsonl"
        code = _nightly().main(["--loci-home", str(home), "--log", str(log), *extra])
        lines = log.read_text().splitlines()
        assert len(lines) == 1
        summary = json.loads(lines[0])
        summary.pop("ts")
        return code, summary

    def test_promotes_and_demotes_from_adherence(self, home):
        _policy(home, "pol-good")
        _policy(home, "pol-bad")
        _adh(home, "pol-good", 5, 1.0)
        _adh(home, "pol-bad", 5, 0.0)
        code, summary = self._run(home)
        assert code == 0
        assert {k: summary[k] for k in ("status", "total", "promoted", "demoted", "kept", "errors", "rows_read")} == \
            {"status": "ok", "total": 2, "promoted": 1, "demoted": 1, "kept": 0, "errors": 0, "rows_read": 10}
        assert [(r["policy_id"], r["action"]) for r in summary["results"]] == [("pol-bad", "demote"), ("pol-good", "promote")]
        assert PolicyBackend(home / "policies").load("pol-bad").metadata.status == "demoted"

    def test_no_data_is_reported_not_silent(self, home):
        code, summary = self._run(home)
        assert code == 0
        assert summary == {"status": "no_data", "total": 0, "promoted": 0, "demoted": 0, "kept": 0, "errors": 0,
                           "rows_read": 0, "results": [], "exit": 0}

    def test_an_error_exits_non_zero(self, home):
        _adh(home, "pol-orphan", 5, 1.0)                      # rows for a policy that is not stored
        _policy(home, "pol-good")
        _adh(home, "pol-good", 5, 1.0)
        code, summary = self._run(home)
        assert code == 1
        assert (summary["status"], summary["errors"], summary["promoted"], summary["exit"]) == ("error", 1, 1, 1)
        assert [(r["policy_id"], r["action"], r.get("error")) for r in summary["results"]] == \
            [("pol-good", "promote", None), ("pol-orphan", "error", "policy_not_found")]

    def test_a_crash_exits_non_zero_and_is_logged(self, home, monkeypatch):
        module = _nightly()

        async def boom(*a, **k):
            raise RuntimeError("disk gone")
        monkeypatch.setattr(module, "evolve_all_policies", boom)
        _policy(home, "pol-good")
        _adh(home, "pol-good", 5, 1.0)
        log = home / "logs" / "nightly.jsonl"
        assert module.main(["--loci-home", str(home), "--log", str(log)]) == 1
        summary = json.loads(log.read_text().splitlines()[0])
        assert (summary["status"], summary["error"], summary["exit"]) == ("error", "RuntimeError('disk gone')", 1)


# ---------------------------------------------------------------------------
# r_cor is a deterministic grade of the governed call
# ---------------------------------------------------------------------------

class TestGrade:
    def _one(self, home, pid):
        [row] = _records(home, pid)
        return row["r_cor"], row["context"]["outcome"]

    def test_truncated_output_is_zero(self, home, call):
        _policy(home, "pol-t", tier=PolicyTier.LIGHT)
        call(rec=_Recorder(content="half an ans", finish_reason="length"), model="simple-tier", policy_id="pol-t")
        assert self._one(home, "pol-t") == (0.0, "truncated")

    def test_finished_output_is_one(self, home, call):
        _policy(home, "pol-t", tier=PolicyTier.LIGHT)
        call(rec=_Recorder(content="a whole answer", finish_reason="stop"), model="simple-tier", policy_id="pol-t")
        assert self._one(home, "pol-t") == (1.0, "ok")

    def test_json_requested_and_not_json_is_zero(self, home, call):
        _policy(home, "pol-j", tier=PolicyTier.LIGHT)
        fmt = {"type": "json_object"}
        out, rec = call(rec=_Recorder(content="sure! {a: 1}"), model="simple-tier", policy_id="pol-j",
                        response_format=fmt)
        assert rec.extra == [{"response_format": {"type": "json_object"}}]
        assert self._one(home, "pol-j") == (0.0, "invalid_json")

    def test_json_requested_and_json_is_one(self, home, call):
        _policy(home, "pol-j", tier=PolicyTier.LIGHT)
        call(rec=_Recorder(content=' {"a": 1}\n'), model="simple-tier", policy_id="pol-j",
             response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}})
        assert self._one(home, "pol-j") == (1.0, "ok")

    def test_json_not_requested_is_not_parsed(self, home, call):
        _policy(home, "pol-j", tier=PolicyTier.LIGHT)
        out, rec = call(rec=_Recorder(content="sure! {a: 1}"), model="simple-tier", policy_id="pol-j")
        assert rec.extra == [None]
        assert self._one(home, "pol-j") == (1.0, "ok")

    def test_constraint_violations_are_zero_rows_that_count(self, home, call):
        _policy(home, "pol-n", tier=PolicyTier.NANO)
        _policy(home, "pol-z", tier=PolicyTier.ZERO)
        call(model="simple-tier", content="x" * 600, policy_id="pol-n")
        out, rec = call(model="simple-tier", policy_id="pol-z")
        assert rec.models == []
        assert self._one(home, "pol-n") == (0.0, "context_over_limit")
        assert self._one(home, "pol-z") == (0.0, "tier_forbids_model")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-n", home / "adherence")] == [0.0]
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-z", home / "adherence")] == [0.0]


# ---------------------------------------------------------------------------
# an outcome label keyed to a governed call's call_id overrides its r_cor
# ---------------------------------------------------------------------------

class TestLabels:
    def _label(self, home, call_id, r_cor, pid="pol-b"):
        AdherenceStore(home / "adherence").record(PolicyAdherenceRecord(
            policy_id=pid, call_id=call_id, tier_requested="", model_requested="", model_used="",
            was_downgraded=False, r_cor=r_cor, r_step=-0.01))

    def _cors(self, home):
        return [(s["call_id"], s["reward"]["r_cor"]) for s in adherence_steps("pol-b", home / "adherence")]

    def test_a_label_overrides_the_governed_row(self, home):
        _adh(home, "pol-b", 2, 1.0)
        self._label(home, "c0", 0.0)
        assert self._cors(home) == [("c0", 0.0), ("c1", 1.0)]

    def test_a_label_for_an_unknown_call_adds_nothing(self, home):
        _adh(home, "pol-b", 2, 1.0)
        self._label(home, "zz", 0.0)
        assert self._cors(home) == [("c0", 1.0), ("c1", 1.0)]

    def test_the_latest_label_wins(self, home):
        _adh(home, "pol-b", 1, 1.0)
        self._label(home, "c0", 0.0)
        self._label(home, "c0", 0.5)
        assert self._cors(home) == [("c0", 0.5)]

    def test_an_out_of_range_label_is_ignored(self, home):
        _adh(home, "pol-b", 1, 0.0)
        self._label(home, "c0", 1.5)
        assert self._cors(home) == [("c0", 0.0)]
        self._label(home, "c0", 1.0)                          # twin: an in-range label on the same row applies
        assert self._cors(home) == [("c0", 1.0)]


# ---------------------------------------------------------------------------
# probation: a demoted policy is still applied to a small share of its calls
# ---------------------------------------------------------------------------

class TestProbation:
    def test_selection_is_a_deterministic_hash_of_the_call_id(self):
        assert [probation_selected(c, 0.1) for c in (ON_PROBATION, NOT_ON_PROBATION)] == [True, False]
        assert probation_selected(NOT_ON_PROBATION, 0.12) is True
        assert probation_selected("call-25", 0.0) is False   # hash fraction 0.00098: share 0 selects nothing
        assert probation_selected(NOT_ON_PROBATION, 1.0) is True

    @pytest.mark.parametrize("raw, share", [(None, 0.1), ("0.25", 0.25), ("0", 0.0), ("abc", 0.1), ("1.5", 0.1),
                                            ("nan", 0.1)])
    def test_share_comes_from_the_environment(self, monkeypatch, raw, share):
        if raw is None:
            monkeypatch.delenv("LOCI_POLICY_PROBATION_SHARE", raising=False)
        else:
            monkeypatch.setenv("LOCI_POLICY_PROBATION_SHARE", raw)
        assert probation_share() == share

    def test_a_demoted_policy_is_applied_on_probation(self, home, call):
        _policy(home, "pol-l", tier=PolicyTier.LIGHT, status="demoted")
        out, rec = call(model="complex-tier", tier="heavy", policy_id="pol-l", call_id=ON_PROBATION)
        assert rec.models == ["simple-tier"]
        assert out["policy"] == {"policy_id": "pol-l", "call_id": "call-15", "applied": True, "tier": "light",
                                 "probation": True, "adherence_recorded": True}
        [row] = _records(home, "pol-l")
        assert row["context"] == {"source": "litellm_call", "policy_applied": True, "probation": True,
                                  "outcome": "ok"}
        assert [(s["call_id"], s["probation"]) for s in adherence_steps("pol-l", home / "adherence")] == \
            [("call-15", True)]

    def test_share_zero_turns_probation_off(self, home, call, monkeypatch):
        monkeypatch.setenv("LOCI_POLICY_PROBATION_SHARE", "0")
        _policy(home, "pol-l", tier=PolicyTier.LIGHT, status="demoted")
        out, rec = call(model="complex-tier", tier="heavy", policy_id="pol-l", call_id=ON_PROBATION)
        assert rec.models == ["complex-tier"]
        assert out["policy"]["applied"] is False


# ---------------------------------------------------------------------------
# the way back: rows since the last status change decide; probation rows can re-promote
# ---------------------------------------------------------------------------

NOW = datetime(2026, 8, 1, tzinfo=timezone.utc)
PROBATION = {"source": "litellm_call", "policy_applied": True, "probation": True, "outcome": "ok"}


class TestReturnFromDemotion:
    def _demoted(self, home, pid="pol-r"):
        pol = _policy(home, pid, status="demoted")
        pol.metadata.status_since = "2026-06-01T00:00:00+00:00"
        PolicyBackend(home / "policies").store(pol)
        _adh(home, pid, 5, 0.0, ts="2026-05-01T00:00:00+00:00")          # the rows that demoted it

    def _evolve(self, home, pid="pol-r", now=NOW):
        return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                             adherence_dir=home / "adherence", now=now)

    def test_probation_rows_re_promote(self, home):
        self._demoted(home)
        _adh(home, "pol-r", 5, 1.0, context=PROBATION, start=5, ts="2026-07-01T00:00:00+00:00")
        out = self._evolve(home)
        assert (out["action"], out["steps_analyzed"]) == ("promote", 5)
        assert out["score"] == pytest.approx(0.999, abs=1e-12)
        m = PolicyBackend(home / "policies").load("pol-r").metadata
        assert (m.status, m.status_since, m.version) == ("active", "2026-08-01T00:00:00+00:00", 2)

    def test_too_few_probation_rows_do_not_re_promote(self, home):
        self._demoted(home)
        _adh(home, "pol-r", 4, 1.0, context=PROBATION, start=5, ts="2026-07-01T00:00:00+00:00")
        out = self._evolve(home)
        assert (out["action"], out["reason"]) == ("keep", "insufficient_data: 4 steps < 5 needed to re-promote")
        assert PolicyBackend(home / "policies").load("pol-r").metadata.status == "demoted"

    def test_rows_before_the_re_promotion_do_not_demote_again(self, home):
        self._demoted(home)
        _adh(home, "pol-r", 5, 1.0, context=PROBATION, start=5, ts="2026-07-01T00:00:00+00:00")
        self._evolve(home)
        _adh(home, "pol-r", 5, 1.0, start=10, ts="2026-08-02T00:00:00+00:00")
        out = self._evolve(home, now=datetime(2026, 8, 3, tzinfo=timezone.utc))
        assert (out["action"], out["steps_analyzed"]) == ("promote", 5)
        assert PolicyBackend(home / "policies").load("pol-r").metadata.status_since == "2026-08-01T00:00:00+00:00"

    def test_demotion_stamps_status_since(self, home):
        _policy(home, "pol-d")
        _adh(home, "pol-d", 5, 0.0, ts="2026-07-01T00:00:00+00:00")
        assert self._evolve(home, "pol-d")["action"] == "demote"
        m = PolicyBackend(home / "policies").load("pol-d").metadata
        assert (m.status, m.status_since) == ("demoted", "2026-08-01T00:00:00+00:00")


# ---------------------------------------------------------------------------
# discovery-phase policies are promotable from adherence rows
# ---------------------------------------------------------------------------

class TestDiscoveryPhase:
    def _evolve(self, home, pid):
        return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                             adherence_dir=home / "adherence")

    def test_a_discovery_policy_is_promoted_by_good_calls(self, home):
        _policy(home, "pol-disc", discovery=True)
        _adh(home, "pol-disc", 5, 1.0)
        out = self._evolve(home, "pol-disc")
        assert out["action"] == "promote"
        assert out["score"] == pytest.approx(0.999, abs=1e-12)

    def test_trajectory_rows_keep_their_phase_weights(self, home):
        _policy(home, "pol-disc", discovery=True)
        store = TrajectoryStore(home / "trajectories")
        for i in range(2):
            store.push("pol-disc", {"step": i, "action": "SEARCH", "reward": _zero_reward(1.0, 0.0)})
        out = self._evolve(home, "pol-disc")
        assert (out["action"], out["score"]) == ("keep", 0.5)       # discovery r_cor weight 0.5
        _adh(home, "pol-disc", 2, 1.0)
        out = self._evolve(home, "pol-disc")                         # (2 * 0.5 + 2 * 0.999) / 4
        assert out["action"] == "promote"
        assert out["score"] == pytest.approx(0.7495, abs=1e-12)
