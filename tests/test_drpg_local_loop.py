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
from pathlib import Path

import pytest

from loci import drpg, policy as policy_mod
from loci.adherence import AdherenceStore, PolicyAdherenceRecord
from loci.drpg import MIN_STEPS_TO_DEMOTE, TrajectoryStore, adherence_steps, evolve_policy
from loci.policy import Policy, PolicyBackend, PolicyTier, effective_constraints_for

REPO = Path(__file__).resolve().parents[1]
PROXY_MAP = {
    "nano": ["simple-tier"], "light": ["simple-tier"],
    "standard": ["medium-tier"], "medium": ["medium-tier"],
    "turbo": ["complex-tier"], "heavy": ["complex-tier"], "research": ["complex-tier"],
}
PROD = {"source": "litellm_call", "policy_applied": True, "outcome": "ok"}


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


def _adh(home, pid, n, r_cor, context=PROD, start=0):
    store = AdherenceStore(home / "adherence")
    for i in range(start, start + n):
        store.record(PolicyAdherenceRecord(
            policy_id=pid, call_id=f"c{i}", tier_requested="standard", model_requested="m",
            model_used="m", was_downgraded=False, r_cor=r_cor, r_step=-0.01, context=dict(context)))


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
             "reward": _zero_reward(1.0, -0.01)},
            {"step": 1, "action": "LLM_CALL", "policy_id": "pol-b", "source": "adherence", "call_id": "c1",
             "reward": _zero_reward(0.0, -0.01)},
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
        out = self._evolve(home, "pol-d")
        assert (out["action"], out["already_demoted"]) == ("demote", True)
        assert PolicyBackend(home / "policies").load("pol-d").metadata.version == 2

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
    def __init__(self, content="ok", exc=None):
        self.models = []
        self.content, self.exc = content, exc

    def __call__(self, model, messages, max_tokens, temperature):
        self.models.append(model)
        if self.exc:
            raise self.exc
        content = self.content

        class Resp:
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

    def go(rec=None, content="hi", **kw):
        rec = rec or _Recorder()
        monkeypatch.setattr(litellm_tools, "call_litellm_proxy", rec)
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
        assert out["policy"] == {"policy_id": "pol-l", "applied": True, "tier": "light", "adherence_recorded": True}
        [row] = _records(home, "pol-l")
        assert re.fullmatch(r"[0-9a-f]{32}", row.pop("call_id"))
        row.pop("timestamp")
        assert row == {
            "policy_id": "pol-l", "tier_requested": "light", "model_requested": "complex-tier",
            "model_used": "simple-tier", "was_downgraded": True, "r_cor": 1.0, "r_step": -0.01,
            "context": {"source": "litellm_call", "policy_applied": True, "outcome": "ok"}}

    def test_without_policy_id_nothing_is_recorded(self, home, call):
        out, rec = call(model="complex-tier", tier="heavy")
        assert rec.models == ["complex-tier"]
        assert "policy" not in out
        assert not (home / "adherence").exists()

    def test_demoted_policy_is_not_applied(self, home, call):
        _policy(home, "pol-l", tier=PolicyTier.LIGHT, status="demoted")
        out, rec = call(model="complex-tier", tier="heavy", policy_id="pol-l")
        assert rec.models == ["complex-tier"]               # the caller's heavy tier stands
        assert out["policy"] == {"policy_id": "pol-l", "applied": False, "reason": "demoted",
                                 "adherence_recorded": True}
        [row] = _records(home, "pol-l")
        assert row["context"] == {"source": "litellm_call", "policy_applied": False, "outcome": "ok"}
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
