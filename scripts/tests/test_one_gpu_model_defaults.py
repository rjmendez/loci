"""Script model defaults come from env/backends.toml, and never from an oversized literal.

qwen3.8:latest (17.7 GB), gemma4:26b (18.6 GB) and the 27B Qwen3.8 heretic build
(17.2 GB) do not fit one 11-12 GB GPU: Ollama splits them across cards and the loads
time out, blocking its scheduler. These scripts used to carry those tags as literal
defaults that bypassed the operator's config.
"""
from __future__ import annotations

import importlib
import pathlib
import sys

import pytest


REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "mcp"))

_MODULES = ("swarm_escalate", "local_deep_think", "model_catalog")
_MODEL_ENV = (
    "LOCI_SWARM_ESCALATE_MODEL", "LOCI_SWARM_SYNTHESIZE_MODEL",
    "LOCI_OLLAMA_GEN_MODEL", "LOCI_OLLAMA_VERIFY_MODEL", "LOCI_OLLAMA_REDTEAM_MODEL",
    "LOCI_LOCAL_DEEP_THINK_VERIFY_MODEL", "LOCI_LOCAL_DEEP_THINK_SYNTHESIZE_MODEL",
    "LOCI_LOCAL_DEEP_THINK_SELF_REFLECT_MODEL", "LOCI_LOCAL_DEEP_THINK_IDEATE_MODELS",
)
_OVERSIZED = ("qwen3.8", "gemma4:26b", "27b")


@pytest.fixture
def reload_scripts(monkeypatch, tmp_path):
    """Reload the scripts against a given backends.toml (None = no config at all)."""

    def _reload(config_text, env=None):
        # Look backends up at call time: other tests pop it from sys.modules, and the
        # scripts import whichever module object is current.
        backends = importlib.import_module("backends")
        for name in _MODEL_ENV:
            monkeypatch.delenv(name, raising=False)
        for name, value in (env or {}).items():
            monkeypatch.setenv(name, value)
        cfg = tmp_path / "backends.toml"
        if config_text is not None:
            cfg.write_text(config_text)
        monkeypatch.setattr(backends, "_CONFIG_PATH", str(cfg))
        # No local inventory: the defaults must not depend on what this box has pulled.
        monkeypatch.setattr(backends, "_ollama_list", lambda: {})
        monkeypatch.setattr(backends, "_ollama_local_tags", lambda: set())
        backends._reset_cache()
        return [importlib.reload(importlib.import_module(name)) for name in _MODULES]

    yield _reload
    monkeypatch.undo()
    importlib.import_module("backends")._reset_cache()
    for name in _MODULES:
        if name in sys.modules:
            importlib.reload(sys.modules[name])


def _assert_one_gpu(model: str) -> None:
    assert model and not any(marker in model.lower() for marker in _OVERSIZED), model


def test_script_defaults_follow_backends(reload_scripts):
    """The script defaults are whatever backends resolves (here via the per-process env override; in service
    the model pool decides)."""
    swarm, deep, catalog = reload_scripts(
        None, env={"LOCI_OLLAMA_GEN_MODEL": "gemma4-e4b-hermes:64k", "LOCI_OLLAMA_VERIFY_MODEL": "gemma4-e4b-hermes:64k"})
    assert swarm._DEFAULT_ESCALATE_MODEL == "gemma4-e4b-hermes:64k"
    assert swarm._DEFAULT_SYNTHESIZE_MODEL == "gemma4-e4b-hermes:64k"
    assert deep._DEFAULT_VERIFY_MODEL == "gemma4-e4b-hermes:64k"
    assert deep._DEFAULT_SYNTH_MODEL == "gemma4-e4b-hermes:64k"
    assert deep._DEFAULT_REFLECT_MODEL == "gemma4-e4b-hermes:64k"
    assert deep._DEFAULT_IDEATE_MODELS == "llama3.1-agent:latest,gemma4-e4b-hermes:64k"
    assert catalog.SWARM_ESCALATION_MODEL == "gemma4-e4b-hermes:64k"
    assert catalog.SWARM_SYNTHESIS_MODEL == "gemma4-e4b-hermes:64k"

    # The CLI paths resolve to the same values when no flag is passed.
    args = swarm.parse_args(["topic"])
    config = swarm._resolve_config(args)
    assert config.escalate_model == "gemma4-e4b-hermes:64k"
    assert config.synthesize_model == "gemma4-e4b-hermes:64k"
    chain = deep._resolve_models(deep.parse_args(["topic"]))
    assert chain.verify_model == "gemma4-e4b-hermes:64k"
    assert chain.synthesize_model == "gemma4-e4b-hermes:64k"
    assert chain.self_reflect_model == "gemma4-e4b-hermes:64k"


def test_swarm_specific_env_wins_over_the_verify_tier(reload_scripts):
    swarm, _, catalog = reload_scripts(None, env={
        "LOCI_OLLAMA_VERIFY_MODEL": "v:4b",
        "LOCI_SWARM_ESCALATE_MODEL": "esc:4b", "LOCI_SWARM_SYNTHESIZE_MODEL": "syn:4b"})
    assert swarm._DEFAULT_ESCALATE_MODEL == catalog.SWARM_ESCALATION_MODEL == "esc:4b"
    assert swarm._DEFAULT_SYNTHESIZE_MODEL == catalog.SWARM_SYNTHESIS_MODEL == "syn:4b"


def test_swarm_models_named_in_config_are_ignored(reload_scripts):
    """Config pins nothing: the swarm tiers follow the verify tier, which with no pool and nothing installed is
    the last-resort default."""
    swarm, _, catalog = reload_scripts(
        '[ollama]\nverify_model = "v:4b"\nswarm_escalate_model = "esc:4b"\nswarm_synthesize_model = "syn:4b"\n')
    backends = importlib.import_module("backends")
    assert swarm._DEFAULT_ESCALATE_MODEL == catalog.SWARM_ESCALATION_MODEL == backends.ONE_GPU_FALLBACK_MODEL
    assert swarm._DEFAULT_SYNTHESIZE_MODEL == catalog.SWARM_SYNTHESIS_MODEL == backends.ONE_GPU_FALLBACK_MODEL


def test_swarm_env_still_wins_over_config(reload_scripts, monkeypatch):
    reload_scripts('[ollama]\nswarm_escalate_model = "cfg:4b"\n')
    monkeypatch.setenv("LOCI_SWARM_ESCALATE_MODEL", "env-esc:4b")
    monkeypatch.setenv("LOCI_SWARM_SYNTHESIZE_MODEL", "env-syn:4b")
    swarm = importlib.reload(importlib.import_module("swarm_escalate"))
    assert swarm._DEFAULT_ESCALATE_MODEL == "env-esc:4b"
    assert swarm._DEFAULT_SYNTHESIZE_MODEL == "env-syn:4b"


def test_no_config_no_env_never_resolves_an_oversized_model(reload_scripts):
    swarm, deep, catalog = reload_scripts(None)
    defaults = [
        swarm._DEFAULT_CHEAP_MODEL,
        swarm._DEFAULT_ESCALATE_MODEL,
        swarm._DEFAULT_SYNTHESIZE_MODEL,
        swarm._TIER_ESCALATE_MODEL,
        swarm._TIER_SYNTHESIZE_MODEL,
        deep._DEFAULT_VERIFY_MODEL,
        deep._DEFAULT_SYNTH_MODEL,
        deep._DEFAULT_REFLECT_MODEL,
        deep._TIER_VERIFY_MODEL,
        deep._TIER_SYNTH_MODEL,
        deep._TIER_REFLECT_MODEL,
        catalog.SWARM_ESCALATION_MODEL,
        catalog.SWARM_SYNTHESIS_MODEL,
        *catalog.SAFETY_SPECIALIST_MODELS,
        *deep._DEFAULT_IDEATE_MODELS.split(","),
    ]
    for model in defaults:
        _assert_one_gpu(model)
    chain = deep._resolve_models(deep.parse_args(["topic", "--red-team"]))
    for model in (chain.verify_model, chain.synthesize_model, chain.self_reflect_model,
                  chain.redteam_model, *chain.ideate_models):
        _assert_one_gpu(model)
    tiered = swarm._resolve_config(swarm.parse_args(["topic", "--seeds", "2"]))
    _assert_one_gpu(tiered.escalate_model)
    _assert_one_gpu(tiered.synthesize_model)


def test_scripts_fail_open_when_backends_lookup_raises(reload_scripts, monkeypatch):
    reload_scripts(None)
    backends = importlib.import_module("backends")
    monkeypatch.setattr(backends, "swarm_escalate_model", _boom)
    monkeypatch.setattr(backends, "ollama_verify_model", _boom)
    swarm = importlib.reload(importlib.import_module("swarm_escalate"))
    deep = importlib.reload(importlib.import_module("local_deep_think"))
    assert swarm._DEFAULT_ESCALATE_MODEL == "qwen2.5:3b"
    assert deep._DEFAULT_VERIFY_MODEL == "qwen2.5:3b"


def _boom():
    raise RuntimeError("backends unavailable")


# The live pool shape on 2026-12-18 (~/.loci/backends.toml): gen = gemma4-e4b-hermes:16k, redteam/code =
# gemma4-12b-heretic:Q4_K_M, guardian = llama-guard3:8b. A lower-ranked redteam entry is listed first and the old
# literals (qwen2.5:3b, the 8B heretic) are installed, so neither input order nor "it is installed" can pick them.
_LIVE_POOL = '''
[models]
max_vram_gb = 10

[[models.pool]]
name = "abliterated-qwen:7b"
roles = ["redteam"]
rank = 2
vram_gb = 6.0

[[models.pool]]
name = "Qwen/Qwen3-4B-Instruct-2507:latest"
roles = ["gen"]
rank = 3
vram_gb = 6.8

[[models.pool]]
name = "gemma4-e4b-hermes:16k"
roles = ["gen", "verify"]
rank = 1
vram_gb = 7.0

[[models.pool]]
name = "gemma4-12b-heretic:Q4_K_M"
roles = ["redteam", "code"]
rank = 1
vram_gb = 8.0

[[models.pool]]
name = "llama-guard3:8b"
roles = ["guardian"]
rank = 1
vram_gb = 5.0
'''
_INSTALLED = ("abliterated-qwen:7b", "Qwen/Qwen3-4B-Instruct-2507:latest", "gemma4-e4b-hermes:16k",
              "gemma4-12b-heretic:Q4_K_M", "llama-guard3:8b", "qwen2.5:3b", "heretic-llama31-8b-instruct:latest")


@pytest.fixture
def live_pool(reload_scripts, monkeypatch):
    """Reload the scripts against the live pool shape, with an Ollama inventory that holds every pooled tag."""
    import model_pool

    monkeypatch.setattr(model_pool, "inventory", lambda base_url=None: {t: 4 * 10**9 for t in _INSTALLED})
    monkeypatch.setattr(model_pool, "resident_models", lambda base_url=None: set())
    monkeypatch.delenv("LOCI_MODEL_POOL_SHADOW", raising=False)
    monkeypatch.delenv("LOCI_SWARM_CHEAP_MODEL", raising=False)
    monkeypatch.delenv("LOCI_LLM_MODEL_REDTEAM", raising=False)
    monkeypatch.delenv("LOCI_LLM_LOCAL_MODELS", raising=False)

    def _load(proxy: bool):
        if proxy:
            monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", "http://127.0.0.1:1")
        else:
            monkeypatch.delenv("LOCI_LITELLM_PROXY_URL", raising=False)
        return reload_scripts(_LIVE_POOL)

    return _load


def test_fallback_models_come_from_the_pool_without_a_proxy(live_pool):
    swarm, deep, _ = live_pool(proxy=False)
    backends = importlib.import_module("backends")
    assert backends.ollama_gen_model() == "gemma4-e4b-hermes:16k"
    assert backends.ollama_gen_tag() == "gemma4-e4b-hermes:16k"
    assert backends.ollama_redteam_model() == "gemma4-12b-heretic:Q4_K_M"
    assert backends.ollama_guardian_model() == "llama-guard3:8b"
    assert swarm._DEFAULT_CHEAP_MODEL == "gemma4-e4b-hermes:16k"
    assert swarm._TIER_ESCALATE_MODEL == "gemma4-12b-heretic:Q4_K_M"
    assert swarm._TIER_SYNTHESIZE_MODEL == "gemma4-12b-heretic:Q4_K_M"
    assert deep._TIER_VERIFY_MODEL == "gemma4-12b-heretic:Q4_K_M"
    assert deep._TIER_SYNTH_MODEL == "gemma4-12b-heretic:Q4_K_M"
    assert deep._TIER_REFLECT_MODEL == "gemma4-12b-heretic:Q4_K_M"
    tiered = swarm._resolve_config(swarm.parse_args(["topic", "--seeds", "2"]))
    assert (tiered.cheap_model, tiered.escalate_model, tiered.synthesize_model) == (
        "gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")


def test_gen_fallback_goes_through_the_resident_proxy_when_configured(live_pool):
    """With the proxy configured the cheap tier is the proxy's resident gen model; redteam has no proxy group, so it
    stays on the pool's redteam pick (never the gen model: a safety role is not answered by the generator)."""
    swarm, deep, _ = live_pool(proxy=True)
    backends = importlib.import_module("backends")
    assert backends.ollama_gen_model() == "loci-local"
    assert backends.ollama_gen_tag() == "gemma4-e4b-hermes:16k"
    assert swarm._DEFAULT_CHEAP_MODEL == "loci-local"
    assert swarm._TIER_ESCALATE_MODEL == "gemma4-12b-heretic:Q4_K_M"
    assert deep._TIER_VERIFY_MODEL == "gemma4-12b-heretic:Q4_K_M"


def test_literal_fallbacks_only_without_any_pool(reload_scripts, monkeypatch):
    """Twin of the pool tests: no config, nothing installed -> the one-GPU literals are the last resort."""
    monkeypatch.delenv("LOCI_LITELLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LOCI_SWARM_CHEAP_MODEL", raising=False)
    swarm, deep, _ = reload_scripts(None)
    assert swarm._DEFAULT_CHEAP_MODEL == "qwen2.5:3b"
    assert swarm._TIER_ESCALATE_MODEL == "heretic-llama31-8b-instruct:latest"
    assert deep._TIER_VERIFY_MODEL == "heretic-llama31-8b-instruct:latest"


def test_swarm_cheap_model_env_still_wins(live_pool, monkeypatch):
    live_pool(proxy=False)
    monkeypatch.setenv("LOCI_SWARM_CHEAP_MODEL", "env-cheap:1b")
    swarm = importlib.reload(importlib.import_module("swarm_escalate"))
    assert swarm._DEFAULT_CHEAP_MODEL == "env-cheap:1b"


# --- Per-call resolution (review of #573) -----------------------------------------------------------------------
# The MCP server loads swarm_escalate once (llm_tools._SWARM_MODULE) and keeps it for the life of the process. Models
# resolved at import froze there: a backends.toml edit was never seen, and a pool/Ollama that was unreachable at the
# first call pinned the cheap tier to the qwen2.5:3b literal until a restart.

# The operator's edit: a different gen pick and a different redteam pick, both installed (_INSTALLED).
_EDITED_POOL = '''
[models]
max_vram_gb = 10

[[models.pool]]
name = "Qwen/Qwen3-4B-Instruct-2507:latest"
roles = ["gen", "verify"]
rank = 1
vram_gb = 6.8

[[models.pool]]
name = "abliterated-qwen:7b"
roles = ["redteam"]
rank = 1
vram_gb = 6.0
'''


def _resolved(swarm, deep):
    return (swarm.default_cheap_model(), swarm.default_escalate_model(), swarm.tier_escalate_model(),
            swarm.tier_synthesize_model(), deep.tier_verify_model())


def _edit_config(text):
    backends = importlib.import_module("backends")
    pathlib.Path(backends._CONFIG_PATH).write_text(text)
    backends._reset_cache()


def test_swarm_models_follow_a_backends_edit_between_calls(live_pool):
    swarm, deep, _ = live_pool(proxy=False)
    assert _resolved(swarm, deep) == ("gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M",
                                      "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")
    _edit_config(_EDITED_POOL)
    assert _resolved(swarm, deep) == ("Qwen/Qwen3-4B-Instruct-2507:latest", "Qwen/Qwen3-4B-Instruct-2507:latest",
                                      "abliterated-qwen:7b", "abliterated-qwen:7b", "abliterated-qwen:7b")


def test_swarm_models_unchanged_between_calls_without_an_edit(live_pool):
    """Twin: the same config twice resolves the same models twice (the resolver is not just returning something new)."""
    swarm, deep, _ = live_pool(proxy=False)
    first = _resolved(swarm, deep)
    importlib.import_module("backends")._reset_cache()
    assert _resolved(swarm, deep) == first == (
        "gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M",
        "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")


def test_cheap_tier_recovers_when_the_pool_appears_after_the_first_call(live_pool):
    """No config at the first call -> the literal; the config appears -> the next call picks the pool's gen model."""
    swarm, deep, _ = live_pool(proxy=False)
    pathlib.Path(importlib.import_module("backends")._CONFIG_PATH).unlink()
    importlib.import_module("backends")._reset_cache()
    assert swarm.default_cheap_model() == "qwen2.5:3b"
    _edit_config(_LIVE_POOL)
    assert swarm.default_cheap_model() == "gemma4-e4b-hermes:16k"


def _swarm_reason_models(swarm, monkeypatch, **kwargs):
    """Run the MCP tool against the real (cached) swarm module; record the SwarmConfig it builds."""
    import llm_tools

    seen = []

    def fake_run_swarm(config, deps=None):
        seen.append(config)
        return {"schema_version": 1, "topic": config.topic, "findings": [], "summary": "ok",
                "stats": {"fanout_count": 0, "escalated_count": 0, "escalation_rate": 0.0}, "degraded": False}

    monkeypatch.setattr(llm_tools, "_load_swarm_escalate", lambda: swarm)
    monkeypatch.setattr(swarm, "run_swarm", fake_run_swarm)
    monkeypatch.setattr(swarm, "validate_swarm_result", lambda result: [])
    llm_tools.swarm_reason("topic", **kwargs)
    assert len(seen) == 1
    return seen[0].cheap_model, seen[0].escalate_model, seen[0].synthesize_model


def test_swarm_reason_tool_sees_a_backends_edit_without_a_restart(live_pool, monkeypatch):
    swarm, _, _ = live_pool(proxy=False)
    assert _swarm_reason_models(swarm, monkeypatch, seeds=2) == (
        "gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")
    _edit_config(_EDITED_POOL)
    assert _swarm_reason_models(swarm, monkeypatch, seeds=2) == (
        "Qwen/Qwen3-4B-Instruct-2507:latest", "abliterated-qwen:7b", "abliterated-qwen:7b")
    assert _swarm_reason_models(swarm, monkeypatch) == (
        "Qwen/Qwen3-4B-Instruct-2507:latest", "Qwen/Qwen3-4B-Instruct-2507:latest",
        "Qwen/Qwen3-4B-Instruct-2507:latest")


def test_swarm_reason_tool_explicit_models_still_win_after_an_edit(live_pool, monkeypatch):
    """Twin: an explicit caller model is not replaced by the per-call resolution."""
    swarm, _, _ = live_pool(proxy=False)
    _edit_config(_EDITED_POOL)
    assert _swarm_reason_models(swarm, monkeypatch, seeds=2, cheap_model="c:1b", escalate_model="e:1b",
                                synthesize_model="s:1b") == ("c:1b", "e:1b", "s:1b")


def test_deep_think_config_follows_a_backends_edit_between_calls(live_pool, monkeypatch):
    monkeypatch.delenv("LOCI_LOCAL_DEEP_THINK_SAFETY_CHECK", raising=False)
    _, deep, _ = live_pool(proxy=False)

    def models(*argv):
        c = deep._resolve_models(deep.parse_args(["topic", *argv]))
        return c.verify_model, c.synthesize_model, c.self_reflect_model

    assert models("--safety-check") == ("gemma4-12b-heretic:Q4_K_M",) * 3
    assert models() == ("gemma4-e4b-hermes:16k",) * 3
    _edit_config(_EDITED_POOL)
    assert models("--safety-check") == ("abliterated-qwen:7b",) * 3
    assert models() == ("Qwen/Qwen3-4B-Instruct-2507:latest",) * 3


# --- One pool pick per role per call (re-review of #573) ----------------------------------------------------------
# With LOCI_MODEL_POOL_SHADOW=1 every model_pool.pick writes a shadow decision row, and with exploration on each pick
# can return a different model. A comparison that only asks "is this the default?" must not pick again.

@pytest.fixture
def picks(live_pool, monkeypatch):
    """Load the live pool and count model_pool.pick calls per role (the real pick still answers)."""
    import model_pool

    swarm, deep, _ = live_pool(proxy=False)
    real = model_pool.pick
    counts: dict = {}

    def counting(role, hint=""):
        counts[role] = counts.get(role, 0) + 1
        return real(role, hint)

    monkeypatch.setattr(model_pool, "pick", counting)
    return swarm, deep, counts


def test_swarm_config_defaults_pick_each_role_once(picks):
    swarm, _, counts = picks
    c = swarm.SwarmConfig(topic="t")
    assert (c.cheap_model, c.escalate_model, c.synthesize_model) == (
        "gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k")
    assert counts == {"gen": 1, "verify": 1}


def test_swarm_config_tier_defaults_pick_each_role_once(picks):
    swarm, _, counts = picks
    c = swarm.SwarmConfig(topic="t", seeds=2)
    assert (c.cheap_model, c.escalate_model, c.synthesize_model) == (
        "gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")
    assert counts == {"gen": 1, "redteam": 1}


@pytest.mark.parametrize("tier_active, expected, picked", [
    (True, ("gemma4-12b-heretic:Q4_K_M",) * 2, {"redteam": 1}),
    (False, ("gemma4-e4b-hermes:16k",) * 2, {"verify": 1}),
])
def test_resolve_tier_models_picks_once(picks, tier_active, expected, picked):
    swarm, _, counts = picks
    assert swarm.resolve_tier_models(escalate_model=None, synthesize_model=None, tier_active=tier_active) == expected
    assert counts == picked


def test_resolve_tier_models_explicit_models_pick_nothing(picks):
    """Twin: both models given -> no pick at all."""
    swarm, _, counts = picks
    assert swarm.resolve_tier_models(escalate_model="e:1b", synthesize_model="s:1b", tier_active=True) == (
        "e:1b", "s:1b")
    assert counts == {}


@pytest.mark.parametrize("kwargs, expected, picked", [
    ({}, ("gemma4-e4b-hermes:16k",) * 3, {"gen": 1, "verify": 1}),
    ({"seeds": 2}, ("gemma4-e4b-hermes:16k", "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M"),
     {"gen": 1, "redteam": 1}),
])
def test_swarm_reason_tool_picks_each_role_once(picks, monkeypatch, kwargs, expected, picked):
    swarm, _, counts = picks
    assert _swarm_reason_models(swarm, monkeypatch, **kwargs) == expected
    assert counts == picked


def test_deep_think_resolve_models_picks_each_role_once(picks, monkeypatch):
    monkeypatch.delenv("LOCI_LOCAL_DEEP_THINK_SAFETY_CHECK", raising=False)
    _, deep, counts = picks
    c = deep._resolve_models(deep.parse_args(["topic", "--safety-check"]))
    assert (c.verify_model, c.synthesize_model, c.self_reflect_model, c.redteam_model) == (
        ("gemma4-12b-heretic:Q4_K_M",) * 4)
    assert c.ideate_models == ["llama3.1-agent:latest", "gemma4-e4b-hermes:16k"]
    assert counts == {"verify": 1, "gen": 1, "redteam": 1}


# --- __post_init__ upgrades compare against this call's resolution, not a snapshot ----------------------------------

def test_swarm_post_init_upgrades_a_default_resolved_in_the_same_call(live_pool):
    """The caller resolved the default escalate model through a SwarmModels and passes it, not explicit: the tier
    replaces it. After a backends edit the default is the new pool pick, which the import snapshot never held."""
    swarm, _, _ = live_pool(proxy=False)
    _edit_config(_EDITED_POOL)
    models = swarm.SwarmModels()
    default = models.default_escalate()
    assert default == models.default_synthesize() == "Qwen/Qwen3-4B-Instruct-2507:latest" != \
        swarm._DEFAULT_ESCALATE_MODEL
    c = swarm.SwarmConfig(topic="t", seeds=2, escalate_model=default, synthesize_model=default, models=models)
    assert (c.escalate_model, c.synthesize_model) == ("abliterated-qwen:7b", "abliterated-qwen:7b")


def test_swarm_post_init_keeps_a_non_default_or_explicit_model(live_pool):
    """Twins: a value that is not this call's default, or one marked explicit, is not upgraded."""
    swarm, _, _ = live_pool(proxy=False)
    _edit_config(_EDITED_POOL)
    models = swarm.SwarmModels()
    default = models.default_escalate()
    c = swarm.SwarmConfig(topic="t", seeds=2, escalate_model=swarm._DEFAULT_ESCALATE_MODEL,
                          synthesize_model=default, synthesize_model_explicit=True, models=models)
    assert (c.escalate_model, c.synthesize_model) == (swarm._DEFAULT_ESCALATE_MODEL, default)


def test_deep_think_post_init_upgrades_against_the_resolved_default(live_pool):
    _, deep, _ = live_pool(proxy=False)
    _edit_config(_EDITED_POOL)
    base = dict(topic="t", investigation_id="i", title="t", collections=["c"], ideate_models=["m"],
                redteam_model="r", safety_check=True,
                default_model="Qwen/Qwen3-4B-Instruct-2507:latest", tier_model="abliterated-qwen:7b")
    c = deep.ChainConfig(verify_model="Qwen/Qwen3-4B-Instruct-2507:latest",
                         synthesize_model=deep._DEFAULT_VERIFY_MODEL, self_reflect_model="Qwen/Qwen3-4B-Instruct-2507:latest",
                         self_reflect_model_explicit=True, **base)
    assert (c.verify_model, c.synthesize_model, c.self_reflect_model) == (
        "abliterated-qwen:7b", deep._DEFAULT_VERIFY_MODEL, "Qwen/Qwen3-4B-Instruct-2507:latest")


def test_deep_think_ideate_default_follows_a_backends_edit(live_pool, monkeypatch):
    monkeypatch.delenv("LOCI_LOCAL_DEEP_THINK_IDEATE_MODELS", raising=False)
    _, deep, _ = live_pool(proxy=False)
    assert deep._resolve_models(deep.parse_args(["topic"])).ideate_models == [
        "llama3.1-agent:latest", "gemma4-e4b-hermes:16k"]
    _edit_config(_EDITED_POOL)
    assert deep._resolve_models(deep.parse_args(["topic"])).ideate_models == [
        "llama3.1-agent:latest", "Qwen/Qwen3-4B-Instruct-2507:latest"]


def test_deep_think_tier_is_the_pool_redteam_pick_not_the_redteam_override(picks, monkeypatch):
    """--redteam-model sets the red-team critic only; the safety_check tier still comes from the pool's redteam pick."""
    monkeypatch.delenv("LOCI_LOCAL_DEEP_THINK_SAFETY_CHECK", raising=False)
    _, deep, counts = picks
    c = deep._resolve_models(deep.parse_args(["topic", "--redteam-model", "custom:1b", "--safety-check"]))
    assert (c.verify_model, c.synthesize_model, c.self_reflect_model, c.redteam_model) == (
        "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M", "custom:1b")
    assert counts == {"verify": 1, "gen": 1, "redteam": 1}


def test_swarm_import_snapshot_picks_each_role_once(picks):
    """Loading the module resolves its _DEFAULT_*/_TIER_* snapshot through one SwarmModels."""
    _, _, counts = picks
    swarm = importlib.reload(importlib.import_module("swarm_escalate"))
    assert (swarm._DEFAULT_CHEAP_MODEL, swarm._DEFAULT_ESCALATE_MODEL, swarm._DEFAULT_SYNTHESIZE_MODEL,
            swarm._TIER_ESCALATE_MODEL, swarm._TIER_SYNTHESIZE_MODEL) == (
        "gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k", "gemma4-e4b-hermes:16k",
        "gemma4-12b-heretic:Q4_K_M", "gemma4-12b-heretic:Q4_K_M")
    assert counts == {"gen": 1, "verify": 1, "redteam": 1}
