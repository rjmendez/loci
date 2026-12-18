"""DRPG policy evolution, end to end on this machine: litellm_call writes adherence, evolution reads it,
demotion persists, and the reader stops applying a demoted policy.

Before this change the loop was a no-op: the nightly GitHub workflow ran against empty /tmp dirs, nothing in
production wrote trajectory or adherence rows, evolve_policy wrote nothing on demote, and nothing read a
policy's (effective) constraints.

Mutation runs (each applied to the named file, confirmed red, reverted) are listed in the PR body.
"""
import importlib.util
import json
import os
import re
import sys
import urllib.error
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
PROD = {"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok", "caller": "agent-a",
        "caller_bound": True}
OWNER = "agent-a"     # the transport-bound owner every _policy() gets by default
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
    monkeypatch.setenv("HERMES_AGENT_ID", "agent-a")         # the caller litellm_call records on its rows
    monkeypatch.delenv("LOCI_ADHERENCE_KEEP_ROTATED", raising=False)
    return root


def _policy(home, pid, tier=PolicyTier.STANDARD, discovery=False, status=None, config=None, owners=(OWNER,)):
    cfg = {"discovery_mode": discovery}
    cfg.update(config or {})
    pol = Policy(policy_id=pid, title=f"policy {pid}", tier=tier, config=cfg)
    pol.metadata.owners = list(owners)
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
        assert adherence_steps("pol-b", home / "adherence", owners=[OWNER]) == [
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
        assert adherence_steps("pol-b", home / "adherence", owners=[OWNER]) == []
        # twin: one production row on the same file is picked up, and only that one
        _adh(home, "pol-b", 1, 1.0, start=5)
        assert [s["call_id"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == ["c5"]

    def test_out_of_range_rows_are_skipped(self, home):
        _adh(home, "pol-b", 1, 1.5)          # r_cor outside [-1, 1]: refused like a bad trajectory push
        _adh(home, "pol-b", 1, 0.5, start=1)
        assert [s["call_id"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == ["c1"]

    def test_evolution_is_driven_by_adherence_alone(self, home):
        _policy(home, "pol-p")
        _adh(home, "pol-p", 5, 1.0)
        out = evolve_policy("pol-p", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence")
        # refinement weights: 1.0 * r_cor + (-0.1) * |r_step| = 1.0 - 0.001
        # Test-weakened-because: an already-active policy whose score would promote is reported as keep (review
        # fixes 5), so the nightly does not count it as promoted every night; the reason shows the promote decision.
        assert (out["action"], out["steps_analyzed"], out["reason"]) == ("keep", 5, "already_active: the score would promote, but the policy is already active")
        assert out["score"] == pytest.approx(0.999, abs=1e-12)
        # Test-weakened-because: promote of an already-active policy no longer bumps the version (review fixes 4)
        assert PolicyBackend(home / "policies").load("pol-p").metadata.version == 1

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
        assert (out["action"], out["steps_analyzed"], out["reason"]) == ("keep", 5, "already_active: the score would promote, but the policy is already active")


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
        probation = {"source": "litellm_call", "policy_applied": True, "probation": True, "outcome": "empty",
                     "caller": OWNER, "caller_bound": True}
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

    import caller_identity

    def go(rec=None, content="hi", call_id=NOT_ON_PROBATION, messages=None, bound_as=OWNER, **kw):
        """*bound_as*: the transport-bound caller (None: unbound, the HERMES_AGENT_ID / "unknown" fallback)."""
        rec = rec or _Recorder()
        monkeypatch.setattr(litellm_tools, "call_litellm_proxy", rec)
        monkeypatch.setattr(litellm_tools, "_new_call_id", lambda: call_id)
        with caller_identity.bound(bound_as):
            out = json.loads(fake.tools["litellm_call"](
                messages=messages if messages is not None else [{"role": "user", "content": content}], **kw))
        return out, rec
    return go


def _graded_records(home, pid):
    """The rows in the graded file (a bound owner's calls that ran)."""
    path = home / "adherence" / f"{pid}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _records(home, pid):
    """Every governed row of *pid*, in call order: the graded file plus ``unowned/`` (refusals, non-owner calls)."""
    side = home / "adherence" / "unowned" / f"{pid}.jsonl"
    rows = _graded_records(home, pid)
    rows += [json.loads(line) for line in side.read_text().splitlines()] if side.exists() else []
    return sorted(rows, key=lambda r: r["timestamp"])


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
            "context": {"source": "litellm_call", "policy_applied": True, "probation": False, "outcome": "ok",
                        "caller": "agent-a", "caller_bound": True}}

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
                                  "outcome": "ok", "caller": "agent-a", "caller_bound": True}
        assert adherence_steps("pol-l", home / "adherence", owners=[OWNER]) == []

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
        _policy(home, "pol-good", status="demoted")       # a promote that changes something: re-promotion
        _policy(home, "pol-bad")
        _adh(home, "pol-good", 5, 1.0, context=PROBATION)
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
        assert summary == {"status": "no_data", "total": 0, "promoted": 0, "demoted": 0, "kept": 0, "skipped": 0,
                           "errors": 0, "rows_read": 0, "results": [], "exit": 0}

    def test_an_error_exits_non_zero(self, home):
        _adh(home, "pol-orphan", 5, 1.0)                      # rows for a policy that is not stored
        _policy(home, "pol-good", status="demoted")
        _adh(home, "pol-good", 5, 1.0, context=PROBATION)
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

    def test_refusals_are_recorded_but_not_graded(self, home, call):
        _policy(home, "pol-n", tier=PolicyTier.NANO)
        _policy(home, "pol-z", tier=PolicyTier.ZERO)
        call(model="simple-tier", content="x" * 600, policy_id="pol-n")
        out, rec = call(model="simple-tier", policy_id="pol-z")
        assert rec.models == []
        assert self._one(home, "pol-n") == (0.0, "context_over_limit")
        assert self._one(home, "pol-z") == (0.0, "tier_forbids_model")
        assert adherence_steps("pol-n", home / "adherence", owners=[OWNER]) == []
        assert adherence_steps("pol-z", home / "adherence", owners=[OWNER]) == []
        # twin: a call that ran under the same policy is graded and counts
        call(model="simple-tier", content="x" * 100, policy_id="pol-n")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-n", home / "adherence", owners=[OWNER])] == [1.0]


# ---------------------------------------------------------------------------
# an outcome label keyed to a governed call's call_id overrides its r_cor
# ---------------------------------------------------------------------------

class TestLabels:
    def _label(self, home, call_id, r_cor, pid="pol-b"):
        from loci.adherence import record_label
        return record_label(home / "adherence", pid, call_id, r_cor, "agent-a", caller_bound=True, owners=[OWNER])

    def _cors(self, home):
        return [(s["call_id"], s["reward"]["r_cor"]) for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])]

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
                                  "outcome": "ok", "caller": "agent-a", "caller_bound": True}
        assert [(s["call_id"], s["probation"]) for s in adherence_steps("pol-l", home / "adherence", owners=[OWNER])] == \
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
PROBATION = {"source": "litellm_call", "policy_applied": True, "probation": True, "outcome": "ok",
             "caller": OWNER, "caller_bound": True}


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
        assert (m.status, m.status_since, m.version) == ("active", "2026-07-01T00:00:00+00:00", 2)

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
        assert (out["action"], out["steps_analyzed"], out["reason"]) == ("keep", 5, "already_active: the score would promote, but the policy is already active")
        assert PolicyBackend(home / "policies").load("pol-r").metadata.status_since == "2026-07-01T00:00:00+00:00"

    def test_demotion_stamps_status_since(self, home):
        _policy(home, "pol-d")
        _adh(home, "pol-d", 5, 0.0, ts="2026-07-01T00:00:00+00:00")
        assert self._evolve(home, "pol-d")["action"] == "demote"
        m = PolicyBackend(home / "policies").load("pol-d").metadata
        # the read time: the newest row the decision read, not the evolution time (NOW)
        assert (m.status, m.status_since) == ("demoted", "2026-07-01T00:00:00+00:00")
        # the newest row itself is not read again by the next evolution
        assert self._evolve(home, "pol-d")["steps_analyzed"] == 0

    def test_a_trajectory_only_status_change_is_stamped_with_now(self, home):
        _policy(home, "pol-d")
        store = TrajectoryStore(home / "trajectories")
        for i in range(5):
            store.push("pol-d", {"step": i, "action": "SEARCH", "reward": _zero_reward(0.0, 0.0)})
        assert self._evolve(home, "pol-d")["action"] == "demote"
        assert PolicyBackend(home / "policies").load("pol-d").metadata.status_since == "2026-08-01T00:00:00+00:00"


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
        assert (out["action"], out["reason"]) == ("keep", "already_active: the score would promote, but the policy is already active")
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
        assert (out["action"], out["reason"]) == ("keep", "already_active: the score would promote, but the policy is already active")
        assert out["score"] == pytest.approx(0.7495, abs=1e-12)


# ---------------------------------------------------------------------------
# Review fixes 2
# ---------------------------------------------------------------------------

from loci import jsonl_bounds  # noqa: E402
from loci.adherence import REFUSAL_OUTCOMES, keep_rotated_default, read_labels, record_label  # noqa: E402
from loci.policy import PolicyConflictError  # noqa: E402


class TestF1RefusalsDoNotDecide:
    def _evolve(self, home, pid):
        return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                             adherence_dir=home / "adherence", now=NOW)

    def test_refusal_outcomes(self):
        assert REFUSAL_OUTCOMES == frozenset({"context_over_limit", "tier_forbids_model"})

    def test_callers_breaking_a_policy_do_not_demote_it(self, home, call):
        _policy(home, "pol-s")                                   # standard: max_context_chars 8192
        for _ in range(5):
            call(model="medium-tier", content="x" * 9000, policy_id="pol-s")
        out = self._evolve(home, "pol-s")
        assert (out["action"], out["steps_analyzed"], out["refused_calls"]) == ("keep", 0, 5)
        pol = PolicyBackend(home / "policies").load("pol-s")
        assert (pol.metadata.status, effective_constraints_for(pol)["max_context_chars"]) == ("active", 8192)

    def test_calls_that_ran_badly_do_demote_it(self, home, call):
        _policy(home, "pol-s")
        for _ in range(5):
            call(rec=_Recorder(content=""), model="medium-tier", content="x" * 100, policy_id="pol-s")
        out = self._evolve(home, "pol-s")
        assert (out["action"], out["steps_analyzed"], out["refused_calls"]) == ("demote", 5, 0)
        assert effective_constraints_for(PolicyBackend(home / "policies").load("pol-s")) is None

    def test_the_report_counts_refusals_apart(self, home, call):
        _policy(home, "pol-s")
        for _ in range(2):
            call(model="medium-tier", content="x" * 9000, policy_id="pol-s")
        call(model="medium-tier", content="x" * 10, policy_id="pol-s")
        report = AdherenceStore(home / "adherence").compute_report("pol-s", min_records=1)
        assert (report["record_count"], report["refused_count"]) == (1, 2)


class TestF2LabelsAreOwnedAndSeparate:
    def _governed(self, home, call, pid="pol-b"):
        _policy(home, pid, tier=PolicyTier.LIGHT)
        out, _ = call(model="simple-tier", policy_id=pid, call_id="call-27")
        return out["policy"]["call_id"]

    def test_the_caller_that_made_the_call_can_label_it(self, home, call):
        cid = self._governed(home, call)
        assert record_label(home / "adherence", "pol-b", cid, 0.0, "agent-a", caller_bound=True, owners=[OWNER]) == (True, "labelled")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == [0.0]
        assert len(_records(home, "pol-b")) == 1                 # the label is not in the governed file
        assert [(lb["call_id"], lb["r_cor"], lb["caller"]) for lb in read_labels(home / "adherence", "pol-b")] == \
            [("call-27", 0.0, "agent-a")]

    def test_another_caller_cannot(self, home, call):
        cid = self._governed(home, call)
        assert record_label(home / "adherence", "pol-b", cid, 0.0, "agent-b", caller_bound=True, owners=[OWNER, "agent-b"]) == \
            (False, "caller mismatch: call call-27 was made by agent-a")
        assert read_labels(home / "adherence", "pol-b") == []
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == [1.0]

    def test_a_forged_label_line_from_another_caller_is_ignored_on_read(self, home, call):
        cid = self._governed(home, call)
        path = home / "adherence" / "labels" / "pol-b.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"call_id": cid, "r_cor": 0.0, "caller": "agent-b"}) + "\n")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == [1.0]
        record_label(home / "adherence", "pol-b", cid, 0.25, "agent-a", caller_bound=True, owners=[OWNER])   # twin: the owner's label applies
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-b", home / "adherence", owners=[OWNER])] == [0.25]

    def test_an_unknown_call_id_is_not_a_label(self, home, call):
        self._governed(home, call)
        assert record_label(home / "adherence", "pol-b", "nope", 0.0, "agent-a", caller_bound=True, owners=[OWNER]) == (False, "unknown call_id nope")
        assert read_labels(home / "adherence", "pol-b") == []

    def test_an_out_of_range_label_is_refused(self, home, call):
        cid = self._governed(home, call)
        assert record_label(home / "adherence", "pol-b", cid, 1.5, "agent-a", caller_bound=True, owners=[OWNER]) == (False, "r_cor 1.5 not in [0, 1]")
        assert record_label(home / "adherence", "pol-b", cid, 1.0, "agent-a", caller_bound=True, owners=[OWNER]) == (True, "labelled")


class TestF4AtomicStoreAndConflicts:
    def test_a_reader_sees_the_old_file_until_the_rename(self, home, monkeypatch):
        backend = PolicyBackend(home / "policies")
        pol = _policy(home, "pol-w")
        seen = []
        real = policy_mod._REPLACE

        def replace(tmp, final):
            seen.append(json.loads(Path(final).read_text(encoding="utf-8"))["metadata"]["version"])
            real(tmp, final)
        monkeypatch.setattr(policy_mod, "_REPLACE", replace)
        pol.metadata.version = 2
        backend.store(pol)
        assert seen == [1]
        assert json.loads((home / "policies" / "pol-w.json").read_text())["metadata"]["version"] == 2
        assert sorted(p.name for p in (home / "policies").iterdir()) == ["pol-w.json"]

    def test_a_stale_version_is_refused(self, home):
        backend = PolicyBackend(home / "policies")
        pol = _policy(home, "pol-w")
        newer = Policy.from_dict(pol.to_dict())
        newer.metadata.version = 2
        backend.store(newer)
        with pytest.raises(PolicyConflictError, match=r"pol-w is at version 2, expected 1"):
            backend.store(pol, expected_version=1)
        backend.store(newer, expected_version=2)                 # twin: the current version is accepted

    def test_evolution_does_not_overwrite_a_concurrent_update(self, home):
        _policy(home, "pol-w", status="demoted")     # re-promotion writes; promoting an active policy does not
        _adh(home, "pol-w", 5, 1.0, context=PROBATION)

        class Racing(PolicyBackend):
            raced = False

            def load(self, policy_id):
                pol = super().load(policy_id)
                if not self.raced:
                    self.raced = True
                    other = Policy.from_dict(pol.to_dict())
                    other.metadata.version, other.metadata.source = 7, "owner-edit"
                    super().store(other)
                return pol

        out = evolve_policy("pol-w", Racing(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence", now=NOW)
        assert (out["action"], out["reason"]) == ("keep", "conflict: pol-w is at version 7, expected 1")
        m = PolicyBackend(home / "policies").load("pol-w").metadata
        assert (m.version, m.source) == (7, "owner-edit")

    def test_a_failed_store_leaves_the_cached_policy_unchanged(self, home):
        _policy(home, "pol-w", status="demoted")
        _adh(home, "pol-w", 5, 1.0, context=PROBATION)
        backend = PolicyBackend(home / "policies")
        cached = backend.load("pol-w")
        newer = Policy.from_dict(cached.to_dict())
        newer.metadata.version = 3
        (home / "policies" / "pol-w.json").write_text(json.dumps(newer.to_dict()))
        out = evolve_policy("pol-w", _StaleBackend(home / "policies", cached), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence", now=NOW)
        assert out["action"] == "keep"
        assert (cached.metadata.version, cached.metadata.source) == (1, None)


class _StaleBackend(PolicyBackend):
    """Hands out a stale policy object, as a cache would after another process wrote the file."""

    def __init__(self, path, stale):
        super().__init__(path)
        self._stale = stale

    def load(self, policy_id):
        return self._stale


class TestF5RotatedFilesArePruned:
    def test_only_the_newest_rotations_are_kept(self, home):
        store = AdherenceStore(home / "adherence", max_rows=2, keep_rotated=2)
        _adh_into(store, "pol-r", 10)
        names = sorted(p.name for p in (home / "adherence").iterdir() if p.is_file())
        assert names == ["pol-r.jsonl", "pol-r.jsonl.3", "pol-r.jsonl.4"]
        assert [r.call_id for r in store.read("pol-r")] == ["c8", "c9"]

    def test_without_a_limit_every_rotation_stays(self, home):
        path = home / "plain.jsonl"
        path.parent.mkdir(parents=True)
        for i in range(10):
            jsonl_bounds.append_bounded(path, json.dumps({"i": i}), max_rows=2)
        assert sorted(p.name for p in home.iterdir()) == [
            "plain.jsonl", "plain.jsonl.1", "plain.jsonl.2", "plain.jsonl.3", "plain.jsonl.4"]

    @pytest.mark.parametrize("raw, k", [(None, 5), ("3", 3), ("0", 5), ("x", 5)])
    def test_the_limit_comes_from_the_environment(self, monkeypatch, raw, k):
        if raw is None:
            monkeypatch.delenv("LOCI_ADHERENCE_KEEP_ROTATED", raising=False)
        else:
            monkeypatch.setenv("LOCI_ADHERENCE_KEEP_ROTATED", raw)
        assert keep_rotated_default() == k


def _adh_into(store, pid, n):
    for i in range(n):
        store.record(PolicyAdherenceRecord(
            policy_id=pid, call_id=f"c{i}", tier_requested="standard", model_requested="m",
            model_used="m", was_downgraded=False, r_cor=1.0, r_step=-0.01, context=dict(PROD)))


class TestF7ReportExcludesLabels:
    def test_a_legacy_label_row_is_not_a_record(self, home):
        _adh(home, "pol-b", 5, 1.0)
        store = AdherenceStore(home / "adherence")
        store.record(PolicyAdherenceRecord(policy_id="pol-b", call_id="c0", tier_requested="", model_requested="",
                                           model_used="", was_downgraded=False, r_cor=0.0, r_step=-0.01))
        assert store.compute_report("pol-b")["record_count"] == 5

    def test_a_manual_row_for_another_call_is_a_record(self, home):
        _adh(home, "pol-b", 5, 1.0)
        store = AdherenceStore(home / "adherence")
        store.record(PolicyAdherenceRecord(policy_id="pol-b", call_id="m1", tier_requested="", model_requested="",
                                           model_used="", was_downgraded=False, r_cor=0.0, r_step=-0.01))
        assert store.compute_report("pol-b")["record_count"] == 6


class TestF3StrayFilesAreSkipped:
    def test_a_manual_only_file_for_an_unknown_policy_is_skipped(self, home):
        _adh(home, "pol-stray", 3, 1.0, context={})          # e.g. policy_adherence_record with a made-up id
        _policy(home, "pol-good", status="demoted")
        _adh(home, "pol-good", 5, 1.0, context=PROBATION)
        code, summary = TestNightly()._run(home)
        assert code == 0
        assert (summary["status"], summary["skipped"], summary["errors"], summary["promoted"]) == ("ok", 1, 0, 1)
        assert [(r["policy_id"], r["action"]) for r in summary["results"]] == \
            [("pol-good", "promote"), ("pol-stray", "skipped")]

    def test_a_stored_policy_without_rows_is_listed(self, home):
        _policy(home, "pol-quiet")
        code, summary = TestNightly()._run(home)
        assert (code, summary["status"]) == (0, "no_data")
        assert [(r["policy_id"], r["action"], r["reason"]) for r in summary["results"]] == \
            [("pol-quiet", "keep", "insufficient_data: 0 steps < 5 needed to demote")]


class TestF4ReadsRetryTheRenameWindow:
    """On Windows, opening a file while another process renames over it fails with PermissionError for a moment."""

    def _flaky(self, monkeypatch, failures):
        calls = []
        real = policy_mod._OPEN

        def opener(path, *a, **k):
            calls.append(Path(path).name)
            if len(calls) <= failures:
                raise PermissionError(13, "Permission denied")
            return real(path, *a, **k)
        monkeypatch.setattr(policy_mod, "_OPEN", opener)
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        return calls

    def test_a_load_during_a_rename_retries_and_succeeds(self, home, monkeypatch):
        _policy(home, "pol-o", tier=PolicyTier.NANO)
        policy_mod._POLICY_CACHE.invalidate("pol-o")
        calls = self._flaky(monkeypatch, 2)
        assert PolicyBackend(home / "policies").load("pol-o").tier is PolicyTier.NANO
        assert calls == ["pol-o.json"] * 3

    def test_a_file_that_stays_locked_is_reported(self, home, monkeypatch):
        _policy(home, "pol-o")
        policy_mod._POLICY_CACHE.invalidate("pol-o")
        calls = self._flaky(monkeypatch, 10 ** 6)
        with pytest.raises(PermissionError, match="Permission denied"):
            PolicyBackend(home / "policies").load("pol-o")
        assert len(calls) == policy_mod._REPLACE_RETRIES

    def test_the_version_check_retries_too(self, home, monkeypatch):
        pol = _policy(home, "pol-o")
        newer = Policy.from_dict(pol.to_dict())
        newer.metadata.version = 2
        PolicyBackend(home / "policies").store(newer)
        self._flaky(monkeypatch, 1)
        with pytest.raises(PolicyConflictError, match=r"pol-o is at version 2, expected 1"):
            PolicyBackend(home / "policies").store(pol, expected_version=1)

    def test_an_unreadable_version_refuses_the_store(self, home, monkeypatch):
        pol = _policy(home, "pol-o")
        newer = Policy.from_dict(pol.to_dict())
        newer.metadata.version = 2
        PolicyBackend(home / "policies").store(newer)
        self._flaky(monkeypatch, 10 ** 6)
        with pytest.raises(PermissionError, match="Permission denied"):
            PolicyBackend(home / "policies").store(pol, expected_version=1)
        assert json.loads((home / "policies" / "pol-o.json").read_text())["metadata"]["version"] == 2

    def test_a_load_that_sees_the_file_missing_mid_rename_retries(self, home, monkeypatch):
        # observed on this PC: 806 of 7007 reads during 300 renames got FileNotFoundError
        _policy(home, "pol-o", tier=PolicyTier.NANO)
        policy_mod._POLICY_CACHE.invalidate("pol-o")
        calls = []
        real = policy_mod._OPEN

        def opener(path, *a, **k):
            calls.append(Path(path).name)
            if len(calls) <= 2:
                raise FileNotFoundError(2, "No such file or directory")
            return real(path, *a, **k)
        monkeypatch.setattr(policy_mod, "_OPEN", opener)
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        assert PolicyBackend(home / "policies").load("pol-o").tier is PolicyTier.NANO
        assert calls == ["pol-o.json"] * 3


    def test_the_version_check_retries_a_missing_file(self, home, monkeypatch):
        pol = _policy(home, "pol-o")
        newer = Policy.from_dict(pol.to_dict())
        newer.metadata.version = 2
        PolicyBackend(home / "policies").store(newer)
        calls = []
        real = policy_mod._OPEN

        def opener(path, *a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise FileNotFoundError(2, "No such file or directory")
            return real(path, *a, **k)
        monkeypatch.setattr(policy_mod, "_OPEN", opener)
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        with pytest.raises(PolicyConflictError, match=r"pol-o is at version 2, expected 1"):
            PolicyBackend(home / "policies").store(pol, expected_version=1)




# ---------------------------------------------------------------------------
# delta review of ab6795e
# ---------------------------------------------------------------------------

from loci.adherence import GRADED_MAX_TOKENS_FLOOR, UNGRADED_OUTCOMES, UNKNOWN_CALLER  # noqa: E402
from loci.litellm_client import LLMHTTPError  # noqa: E402


class TestUnknownCallerOwnsNothing:
    def _governed(self, home, call, pid="pol-u", bound_as=OWNER):
        _policy(home, pid, tier=PolicyTier.LIGHT)
        out, _ = call(model="simple-tier", policy_id=pid, call_id="call-27", bound_as=bound_as)
        return out["policy"]["call_id"]

    def test_the_fallback_identity_is_the_constant(self, monkeypatch):
        sys.path.insert(0, str(REPO / "mcp"))
        import caller_identity
        monkeypatch.delenv("HERMES_AGENT_ID", raising=False)
        assert caller_identity.caller_id() == UNKNOWN_CALLER == "unknown"

    def test_two_unidentified_callers_cannot_label_each_other(self, home, call, monkeypatch):
        monkeypatch.delenv("HERMES_AGENT_ID", raising=False)
        cid = self._governed(home, call, bound_as=None)
        assert {k: _records(home, "pol-u")[0]["context"][k] for k in ("caller", "caller_bound")} == \
            {"caller": "unknown", "caller_bound": False}
        assert record_label(home / "adherence", "pol-u", cid, 0.0, "unknown", caller_bound=False,
                            owners=["unknown"]) == \
            (False, "unbound_caller: unknown is not authenticated by the transport; only a token-bound owner may label")
        assert read_labels(home / "adherence", "pol-u") == []
        # Test-weakened-because: an unknown caller's row is not graded at all now (owner-only grading), so there is
        # no 1.0 step left to show the label did not apply; the refusal and the empty label file show it.
        assert adherence_steps("pol-u", home / "adherence", owners=[OWNER, "unknown"]) == []

    def test_an_identified_owner_can_label(self, home, call):
        cid = self._governed(home, call)
        assert record_label(home / "adherence", "pol-u", cid, 0.0, "agent-a", caller_bound=True, owners=[OWNER]) == (True, "labelled")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-u", home / "adherence", owners=[OWNER])] == [0.0]

    def test_an_unknown_label_line_is_ignored_on_read(self, home, call, monkeypatch):
        monkeypatch.delenv("HERMES_AGENT_ID", raising=False)
        cid = self._governed(home, call)
        path = home / "adherence" / "labels" / "pol-u.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"call_id": cid, "r_cor": 0.0, "caller": "unknown"}) + "\n")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-u", home / "adherence", owners=[OWNER])] == [1.0]

    def test_an_identified_label_line_applies_on_read(self, home, call):
        cid = self._governed(home, call)
        path = home / "adherence" / "labels" / "pol-u.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"call_id": cid, "r_cor": 0.0, "caller": "agent-a"}) + "\n")
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-u", home / "adherence", owners=[OWNER])] == [0.0]


class TestCallerFailuresDoNotDecide:
    def _evolve(self, home, pid):
        return evolve_policy(pid, PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                             adherence_dir=home / "adherence", now=NOW)

    def _outcomes(self, home, pid):
        return [(r["r_cor"], r["context"]["outcome"]) for r in _records(home, pid)]

    def test_the_ungraded_outcomes_and_the_floor(self):
        assert (UNGRADED_OUTCOMES, GRADED_MAX_TOKENS_FLOOR) == \
            (frozenset({"error", "context_window_exceeded", "caller_max_tokens"}), 256)

    def test_proxy_errors_do_not_demote(self, home, call):
        _policy(home, "pol-e")
        for _ in range(5):
            call(rec=_Recorder(exc=RuntimeError("400 temperature must be <= 2")), model="medium-tier",
                 policy_id="pol-e", temperature=9.0)
        assert self._outcomes(home, "pol-e") == [(0.0, "error")] * 5
        out = self._evolve(home, "pol-e")
        assert (out["action"], out["steps_analyzed"], out["refused_calls"], out["ungraded_calls"]) == \
            ("keep", 0, 0, 5)
        assert PolicyBackend(home / "policies").load("pol-e").metadata.status == "active"

    # LiteLLM's structured rejection: the message starts with the exception class, and OpenAI's error code.
    _WINDOW = ('{"error": {"message": "litellm.ContextWindowExceededError: This model\'s maximum context length '
               'is 8192 tokens. However, your messages resulted in 9100 tokens.", "type": null, "param": null, '
               '"code": "400"}}')
    _WINDOW_CODE = ('{"error": {"message": "This model\'s maximum context length is 8192 tokens.", '
                    '"type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}')
    _MAX_TOKENS_WINDOW = ('{"error": {"message": "litellm.ContextWindowExceededError: maximum context length is '
                          '131072 tokens. However, you requested 200010 tokens (10 in the messages, 200000 in the '
                          'completion).", "code": "400"}}')
    _TEXT_PARTS = [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "text", "text": "here"}]}]
    _IMAGE_PARTS = [{"role": "user", "content": [{"type": "text", "text": "look"},
                                                 {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
    _TYPE_ONLY = ('{"error": {"message": "prompt is too long", "type": "context_length_exceeded", '
                  '"param": null, "code": null}}')
    _TYPE_OTHER = ('{"error": {"message": "prompt is too long", "type": "invalid_request_error", '
                   '"param": null, "code": null}}')

    def _five(self, home, call, exc, model="medium-tier", **kw):
        _policy(home, "pol-w")                                   # standard tier: max_context_chars 8192
        for _ in range(5):
            call(rec=_Recorder(exc=exc), model=model, policy_id="pol-w", **kw)
        out = self._evolve(home, "pol-w")
        return self._outcomes(home, "pol-w"), (out["action"], out["steps_analyzed"], out["ungraded_calls"])

    _WINDOW_KEPT = ([(0.0, "context_window_exceeded")] * 5, ("keep", 0, 5))
    _KEPT = ([(0.0, "error")] * 5, ("keep", 0, 5))

    @pytest.mark.parametrize("exc, kw", [
        (LLMHTTPError(400, _WINDOW), {}),
        (LLMHTTPError(400, _WINDOW_CODE), {}),
        (LLMHTTPError(413, _WINDOW_CODE), {}),
        (LLMHTTPError(400, _TYPE_ONLY), {}),
        (LLMHTTPError(400, _WINDOW), {"max_tokens": 8192}),
        (LLMHTTPError(400, _WINDOW), {"messages": _TEXT_PARTS}),
        (LLMHTTPError(400, _MAX_TOKENS_WINDOW), {"max_tokens": 200000}),
        (LLMHTTPError(400, _WINDOW), {"max_tokens": 8193}),
        (LLMHTTPError(400, _WINDOW), {"messages": _IMAGE_PARTS}),
    ], ids=["litellm-400", "code-400", "code-413", "type-only-400", "max-tokens-8192", "text-parts",
            "caller-max-tokens-200k", "max-tokens-8193", "image-part"])
    def test_a_structured_window_rejection_is_labelled_but_not_graded(self, home, call, exc, kw):
        # Test-weakened-because: a window rejection is the caller's to provoke (model within the tier, message
        # count, non-content keys, token density), so it no longer demotes; it keeps its own outcome label.
        assert self._five(home, call, exc, **kw) == self._WINDOW_KEPT

    @pytest.mark.parametrize("exc, kw", [
        (LLMHTTPError(400, _TYPE_OTHER), {}),
        (LLMHTTPError(500, '{"error": {"message": "failed to compute context length"}}'), {}),
        (LLMHTTPError(500, _WINDOW), {}),
        (LLMHTTPError(400, '{"error": {"message": "Invalid value: \'context window\'"}}'), {}),
        (LLMHTTPError(400, "maximum context length exceeded"), {}),
        (LLMHTTPError(413, "Request Entity Too Large"), {}),
        (LLMHTTPError(413, '{"error": {"message": "payload too large"}}'), {}),
        (LLMHTTPError(413, _WINDOW), {}),
        (LLMHTTPError(500, _WINDOW_CODE), {}),
        (LLMHTTPError(400, '{"error": {"message": "temperature must be <= 2"}}'), {}),
        (LLMHTTPError(503, "upstream connect error"), {}),
        (urllib.error.URLError(ConnectionRefusedError(10061, "refused")), {}),
    ], ids=["400-other-type", "500-free-text", "500-structured", "400-echoed-caller-value", "400-free-text",
            "413-plain", "413-json-no-code", "413-litellm-class-only", "500-code", "caller-param-400", "proxy-503",
            "unreachable"])
    def test_any_other_failure_is_a_plain_error(self, home, call, exc, kw):
        assert self._five(home, call, exc, **kw) == self._KEPT

    @pytest.mark.parametrize("body, outcome", [
        (_TYPE_ONLY, "context_window_exceeded"), (_TYPE_OTHER, "error")])
    def test_the_type_field_alone_names_a_window_rejection(self, body, outcome):
        sys.path.insert(0, str(REPO / "mcp"))
        from tools import litellm_tools
        assert litellm_tools._failure_outcome(LLMHTTPError(400, body)) == outcome

    # The re-review's five ways a stranger demoted any policy at f8bf7be: each now stays "keep", counted ungraded.
    def test_attack_a_cheaper_model_within_the_tier(self, home, call, monkeypatch):
        # The caller names the light tier's model under a standard policy: the policy cannot bound its window.
        monkeypatch.setenv("LOCI_LITELLM_TIER_MAP", json.dumps(dict(PROXY_MAP, standard=["medium-tier", "small-ctx"])))
        outcomes, decision = self._five(home, call, LLMHTTPError(400, self._WINDOW), model="small-ctx")
        assert (outcomes, decision) == self._WINDOW_KEPT
        assert [r["model_used"] for r in _records(home, "pol-w")] == ["small-ctx"] * 5

    def test_attack_twenty_thousand_empty_messages(self, home, call):
        msgs = [{"role": "user", "content": ""}] * 20000          # 0 counted chars: under any limit
        assert self._five(home, call, LLMHTTPError(400, self._WINDOW), messages=msgs) == self._WINDOW_KEPT

    def test_attack_huge_name_and_tool_call_id(self, home, call):
        msgs = [{"role": "tool", "content": "ok", "name": "n" * 200000, "tool_call_id": "t" * 200000}]
        assert self._five(home, call, LLMHTTPError(400, self._WINDOW), messages=msgs) == self._WINDOW_KEPT

    def test_attack_emoji_density(self, home, call):
        msgs = [{"role": "user", "content": "\U0001F600" * 8192}]   # 8192 chars, at the limit; many more tokens
        assert self._five(home, call, LLMHTTPError(400, self._WINDOW), messages=msgs) == self._WINDOW_KEPT

    def test_attack_five_strangers_then_evolve(self, home, call, monkeypatch):
        _policy(home, "pol-w")
        for i in range(5):
            monkeypatch.setenv("HERMES_AGENT_ID", f"stranger-{i}")
            call(rec=_Recorder(exc=LLMHTTPError(400, self._WINDOW_CODE)), model="medium-tier", policy_id="pol-w",
                 bound_as=None)
        assert [r["context"]["caller"] for r in _records(home, "pol-w")] == [f"stranger-{i}" for i in range(5)]
        out = self._evolve(home, "pol-w")
        assert (out["action"], out["steps_analyzed"], out["ungraded_calls"]) == ("keep", 0, 5)
        assert PolicyBackend(home / "policies").load("pol-w").metadata.status == "active"

    def test_genuine_bad_answers_still_demote_beside_window_rejections(self, home, call):
        # Positive twin: the same policy, five window rejections (ungraded) and five empty answers (graded 0.0).
        _policy(home, "pol-w")
        for _ in range(5):
            call(rec=_Recorder(exc=LLMHTTPError(400, self._WINDOW)), model="medium-tier", policy_id="pol-w")
            call(rec=_Recorder(content=""), model="medium-tier", policy_id="pol-w")
        out = self._evolve(home, "pol-w")
        assert (out["action"], out["steps_analyzed"], out["ungraded_calls"]) == ("demote", 5, 5)
        assert PolicyBackend(home / "policies").load("pol-w").metadata.status == "demoted"

    def test_a_demoted_policys_window_rejection_is_not_graded(self, home, call):
        # Test-weakened-because: the window rejection now keeps its own label; it was "error" when not applied.
        _policy(home, "pol-w", status="demoted")
        call(rec=_Recorder(exc=LLMHTTPError(400, self._WINDOW)), model="medium-tier", policy_id="pol-w",
             call_id=NOT_ON_PROBATION)
        [row] = _records(home, "pol-w")
        assert (row["context"]["policy_applied"], row["context"]["outcome"]) == (False, "context_window_exceeded")
        assert adherence_steps("pol-w", home / "adherence", owners=[OWNER]) == []

    def test_a_max_tokens_below_the_floor_does_not_demote(self, home, call):
        _policy(home, "pol-m")
        for content in ("h", "", "{"):
            call(rec=_Recorder(content=content, finish_reason="length"), model="medium-tier", policy_id="pol-m",
                 max_tokens=1)
        call(rec=_Recorder(content="", finish_reason="stop"), model="medium-tier", policy_id="pol-m",
             max_tokens=GRADED_MAX_TOKENS_FLOOR - 1)
        call(rec=_Recorder(content="x"), model="medium-tier", policy_id="pol-m", max_tokens=1,
             response_format={"type": "json_object"})
        assert self._outcomes(home, "pol-m") == [(0.0, "caller_max_tokens")] * 5
        out = self._evolve(home, "pol-m")
        assert (out["action"], out["steps_analyzed"], out["ungraded_calls"]) == ("keep", 0, 5)

    def test_truncation_at_the_floor_still_demotes(self, home, call):
        _policy(home, "pol-m")
        for _ in range(5):
            call(rec=_Recorder(content="half", finish_reason="length"), model="medium-tier", policy_id="pol-m",
                 max_tokens=GRADED_MAX_TOKENS_FLOOR)
        assert self._outcomes(home, "pol-m") == [(0.0, "truncated")] * 5
        out = self._evolve(home, "pol-m")
        assert (out["action"], out["steps_analyzed"], out["ungraded_calls"]) == ("demote", 5, 0)

    def test_a_good_answer_under_a_small_cap_is_still_graded(self, home, call):
        _policy(home, "pol-m")
        call(rec=_Recorder(content="yes"), model="medium-tier", policy_id="pol-m", max_tokens=1)
        assert self._outcomes(home, "pol-m") == [(1.0, "ok")]
        assert [s["reward"]["r_cor"] for s in adherence_steps("pol-m", home / "adherence", owners=[OWNER])] == [1.0]

    def test_the_report_counts_ungraded_calls_apart(self, home, call):
        _policy(home, "pol-e")
        call(rec=_Recorder(exc=RuntimeError("boom")), model="medium-tier", policy_id="pol-e")
        call(rec=_Recorder(content="", finish_reason="length"), model="medium-tier", policy_id="pol-e",
             max_tokens=1)
        call(model="medium-tier", policy_id="pol-e")
        report = AdherenceStore(home / "adherence").compute_report("pol-e", min_records=1)
        assert (report["record_count"], report["refused_count"], report["ungraded_count"]) == (1, 0, 2)


class TestStoreRefusesWhatItCannotCompare:
    def _file(self, home, pid="pol-o"):
        return home / "policies" / f"{pid}.json"

    def test_a_policy_deleted_since_load_is_a_conflict(self, home, monkeypatch):
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        pol = _policy(home, "pol-o")
        self._file(home).unlink()
        with pytest.raises(PolicyConflictError, match=r"^pol-o no longer exists, expected version 1$"):
            PolicyBackend(home / "policies").store(pol, expected_version=1)
        assert not self._file(home).exists()

    def test_a_store_without_an_expected_version_creates_it(self, home):
        pol = _policy(home, "pol-o")
        self._file(home).unlink()
        PolicyBackend(home / "policies").store(pol)
        assert PolicyBackend(home / "policies").load("pol-o").metadata.version == 1

    @pytest.mark.parametrize("text, why", [
        ("[1, 2]", "is not a policy object"),
        ('{"metadata": []}', "is not a policy object"),
        ('{"metadata": {"version": "two"}}', "has an unreadable version 'two'"),
        ('{"metadata": {"version": 1.5}}', "has an unreadable version 1.5"),   # int(1.5) == 1 would match
        ("{", "is not readable JSON"),
    ])
    def test_an_unreadable_stored_policy_is_a_conflict(self, home, text, why):
        pol = _policy(home, "pol-o")
        self._file(home).write_text(text)
        with pytest.raises(PolicyConflictError, match="^pol-o " + re.escape(why)):
            PolicyBackend(home / "policies").store(pol, expected_version=1)
        assert self._file(home).read_text() == text

    def test_a_readable_stored_policy_at_that_version_stores(self, home):
        pol = _policy(home, "pol-o")
        pol.metadata.version = 2
        PolicyBackend(home / "policies").store(pol, expected_version=1)
        assert json.loads(self._file(home).read_text())["metadata"]["version"] == 2

    def test_an_integral_float_version_compares_as_that_integer(self, home):
        pol = _policy(home, "pol-o")
        self._file(home).write_text(json.dumps({**pol.to_dict(), "metadata": {**pol.to_dict()["metadata"],
                                                                                "version": 1.0}}))
        pol.metadata.version = 2
        PolicyBackend(home / "policies").store(pol, expected_version=1)
        assert json.loads(self._file(home).read_text())["metadata"]["version"] == 2

    def test_evolve_keeps_a_corrupt_policy_with_a_reason(self, home):
        _policy(home, "pol-o")
        _adh(home, "pol-o", 5, 0.0)
        self._file(home).write_text("{")
        policy_mod._POLICY_CACHE.invalidate("pol-o")
        out = evolve_policy("pol-o", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence", now=NOW)
        assert out == {"policy_id": "pol-o", "action": "keep", "score": 0.0, "suggestions": [], "steps_analyzed": 0,
                       "refused_calls": 0, "ungraded_calls": 0, "unowned_caller_calls": 0,
                       "reason": "unreadable policy file: Expecting property name enclosed in double quotes: "
                                 "line 1 column 2 (char 1)"}
        assert self._file(home).read_text() == "{"

    def test_evolve_of_a_readable_policy_still_decides(self, home):
        _policy(home, "pol-o")
        _adh(home, "pol-o", 5, 0.0)
        out = evolve_policy("pol-o", PolicyBackend(home / "policies"), TrajectoryStore(home / "trajectories"),
                            adherence_dir=home / "adherence", now=NOW)
        assert (out["action"], out["steps_analyzed"]) == ("demote", 5)


class TestAPlainMissIsImmediate:
    def _stats(self, monkeypatch):
        stats = []
        real = policy_mod._STAT

        def stat(path):
            stats.append(Path(path).name)
            return real(path)
        monkeypatch.setattr(policy_mod, "_STAT", stat)
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        return stats

    def test_a_policy_that_does_not_exist_is_none_after_one_recheck(self, home, monkeypatch):
        # Two stats, not one: a miss with no temp file in flight is re-stated once, because the first stat can land
        # inside another process's rename that finishes before the temp-file glob runs (see the test below).
        stats = self._stats(monkeypatch)
        assert PolicyBackend(home / "policies").load("no-such") is None
        assert stats == ["no-such.json", "no-such.json"]

    def test_a_rename_that_completes_before_the_glob_still_loads(self, home, monkeypatch):
        # Interleave: the first stat sees the file missing (inside another process's os.replace); the replace then
        # finishes, so the temp-file glob finds nothing.  The file exists and must be returned, not None.
        _policy(home, "pol-r")
        target = home / "policies" / "pol-r.json"
        tmp = home / "policies" / "pol-r.json.k3j9.tmp"
        target.replace(tmp)
        policy_mod._POLICY_CACHE.invalidate("pol-r")
        stats = []
        real = policy_mod._STAT

        def stat(path):
            stats.append(Path(path).name)
            if len(stats) == 1:
                tmp.replace(target)          # the other process's rename completes ...
                raise FileNotFoundError(path)  # ... after this stat already saw the file missing
            return real(path)
        monkeypatch.setattr(policy_mod, "_STAT", stat)
        monkeypatch.setattr(policy_mod, "_RETRY_SLEEP_S", 0.0)
        got = PolicyBackend(home / "policies").load("pol-r")
        assert (got.policy_id, got.metadata.version) == ("pol-r", 1)
        assert stats == ["pol-r.json", "pol-r.json"]
        assert sorted(p.name for p in (home / "policies").iterdir()) == ["pol-r.json"]

    def test_a_present_policy_loads_with_one_stat(self, home, monkeypatch):
        _policy(home, "pol-r")
        policy_mod._POLICY_CACHE.invalidate("pol-r")
        stats = self._stats(monkeypatch)
        got = PolicyBackend(home / "policies").load("pol-r")
        assert (got.policy_id, got.metadata.version) == ("pol-r", 1)
        assert stats == ["pol-r.json"]

    def test_a_miss_while_a_rename_is_in_flight_is_retried(self, home, monkeypatch):
        backend = PolicyBackend(home / "policies")
        (home / "policies" / "pol-x.json.k3j9.tmp").write_text("{}")
        stats = self._stats(monkeypatch)
        assert backend.load("pol-x") is None
        assert stats == ["pol-x.json"] * policy_mod._REPLACE_RETRIES

    def test_a_temp_file_of_another_policy_does_not_count(self, home, monkeypatch):
        backend = PolicyBackend(home / "policies")
        (home / "policies" / "pol-xy.json.k3j9.tmp").write_text("{}")
        stats = self._stats(monkeypatch)
        assert backend.load("pol-x") is None
        assert stats == ["pol-x.json", "pol-x.json"]


class TestStoredPolicyIsWorldReadable:
    def test_the_temp_file_is_chmodded_0644_before_the_rename(self, home, monkeypatch):
        events = []
        real_chmod, real_replace = policy_mod._CHMOD, policy_mod._REPLACE

        def chmod(path, mode):
            events.append(("chmod", Path(path).name.startswith("pol-c.json."), mode))
            return real_chmod(path, mode)

        def replace(src, dst):
            events.append(("replace", Path(src).name.startswith("pol-c.json."), Path(dst).name))
            return real_replace(src, dst)
        monkeypatch.setattr(policy_mod, "_CHMOD", chmod)
        monkeypatch.setattr(policy_mod, "_REPLACE", replace)
        _policy(home, "pol-c")
        assert events == [("chmod", True, 0o644), ("replace", True, "pol-c.json")]

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
    def test_the_stored_file_mode_is_0644(self, home):
        import os
        old = os.umask(0o077)
        try:
            _policy(home, "pol-c")
        finally:
            os.umask(old)
        assert (home / "policies" / "pol-c.json").stat().st_mode & 0o777 == 0o644


# ---------------------------------------------------------------------------
# rotated_out_call reads each rotated file once per (path, mtime, size), not once per label
# ---------------------------------------------------------------------------
from loci import adherence as adherence_mod  # noqa: E402


class TestRotatedOutCallCache:
    def _rotated(self, home, pid="pol-k", start=0, n=3, suffix="1"):
        _adh(home, pid, n, 1.0, start=start)
        base = home / "adherence"
        (base / f"{pid}.jsonl").rename(base / f"{pid}.jsonl.{suffix}")
        return base / f"{pid}.jsonl.{suffix}"

    def _reads(self, monkeypatch):
        reads = []
        real = adherence_mod._READ_TEXT

        def read(path):
            reads.append(Path(path).name)
            return real(path)
        monkeypatch.setattr(adherence_mod, "_READ_TEXT", read)
        monkeypatch.setattr(adherence_mod, "_ROTATED_CALLS", {})
        return reads

    def test_unknown_call_ids_read_each_rotated_file_once(self, home, monkeypatch):
        self._rotated(home)
        reads = self._reads(monkeypatch)
        base = home / "adherence"
        assert [adherence_mod.rotated_out_call(base, "pol-k", f"nope{i}") for i in range(3)] == [False] * 3
        assert reads == ["pol-k.jsonl.1"]

    def test_a_rotated_call_is_still_found_from_the_cache(self, home, monkeypatch):
        self._rotated(home)
        reads = self._reads(monkeypatch)
        base = home / "adherence"
        assert [adherence_mod.rotated_out_call(base, "pol-k", c) for c in ("nope", "c2", "c0")] == [False, True, True]
        assert reads == ["pol-k.jsonl.1"]

    def test_a_rewritten_rotated_file_is_read_again(self, home, monkeypatch):
        rotated = self._rotated(home)
        reads = self._reads(monkeypatch)
        base = home / "adherence"
        assert adherence_mod.rotated_out_call(base, "pol-k", "c7") is False
        st = rotated.stat()
        rotated.unlink()
        self._rotated(home, start=5, n=4)          # same path, new size: c5..c8
        os.utime(rotated, ns=(st.st_atime_ns, st.st_mtime_ns))   # same mtime: only the size tells them apart
        assert rotated.stat().st_mtime_ns == st.st_mtime_ns and rotated.stat().st_size != st.st_size
        assert adherence_mod.rotated_out_call(base, "pol-k", "c7") is True
        assert reads == ["pol-k.jsonl.1", "pol-k.jsonl.1"]

    def test_a_clear_by_another_thread_after_the_store_still_answers(self, home, monkeypatch):
        # Interleave: another thread's clear() runs between this thread storing the entry and returning it.
        self._rotated(home)
        self._reads(monkeypatch)

        class ClearedAfterSet(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                self.clear()
        monkeypatch.setattr(adherence_mod, "_ROTATED_CALLS", ClearedAfterSet())
        base = home / "adherence"
        assert [adherence_mod.rotated_out_call(base, "pol-k", c) for c in ("c1", "nope")] == [True, False]


class TestRotatedFileWithABadByte:
    def _bad_rotated(self, home, pid="pol-b"):
        _adh(home, pid, 2, 1.0)                                    # c0, c1
        base = home / "adherence"
        main = base / f"{pid}.jsonl"
        main.write_bytes(b'{"call_id": "\xff\xfe broken"}\n' + main.read_bytes())
        main.rename(base / f"{pid}.jsonl.1")
        _adh(home, pid, 1, 1.0, start=5)                           # c5 in the live file

    def test_an_unknown_call_is_not_rotated_out(self, home, monkeypatch):
        monkeypatch.setattr(adherence_mod, "_ROTATED_CALLS", {})
        self._bad_rotated(home)
        assert adherence_mod.rotated_out_call(home / "adherence", "pol-b", "nope") is False

    def test_a_call_beside_the_bad_line_is_still_rotated_out(self, home, monkeypatch):
        monkeypatch.setattr(adherence_mod, "_ROTATED_CALLS", {})
        self._bad_rotated(home)
        assert [adherence_mod.rotated_out_call(home / "adherence", "pol-b", c) for c in ("c0", "c1", "c5")] == \
            [True, True, False]
