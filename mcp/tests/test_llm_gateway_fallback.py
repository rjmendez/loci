"""llm_gateway when the proxy cannot be connected to, and what stays protected or direct around it.

Transport is faked at ``urllib.request.urlopen`` (``_fake_openai``); the gateway, the client and every caller run
for real."""
import os
import sys
import urllib.error

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))     # after mcp/: both have embed_ops

import backends  # noqa: E402
import decide as D  # noqa: E402
import embed_ops  # noqa: E402
import llm_gateway as G  # noqa: E402
import llm_local  # noqa: E402
import model_lease  # noqa: E402
import qdrant_ops  # noqa: E402
import teacher_pilot  # noqa: E402
from _fake_openai import FakeOpenAI, chat_reply, embed_reply  # noqa: E402
from memcheck import llm as memcheck_llm  # noqa: E402

PROXY = "http://proxy:4000"
OLLAMA = "http://ollama:11434"
TAG = "local:7b"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith(("LOCI_LLM_", "LOCI_LITELLM_", "LOCI_OLLAMA_", "LOCI_DECIDE_"))]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(backends, "_CONFIG_PATH", str(tmp_path / "backends.toml"))
    monkeypatch.setattr(backends, "ollama_gen_url", lambda *a, **k: OLLAMA)
    monkeypatch.setattr(backends, "ollama_gen_tag", lambda: TAG)
    monkeypatch.setattr(qdrant_ops, "_OLLAMA_BASE", OLLAMA)
    monkeypatch.setattr(qdrant_ops, "_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setattr(qdrant_ops, "_EMBED_API_KEY", "")
    monkeypatch.setattr(qdrant_ops, "_endpoint_ready", lambda url: True)
    monkeypatch.setattr(qdrant_ops, "_breaker_is_open", lambda op: (False, 0.0))
    monkeypatch.setattr(embed_ops, "_OLLAMA", OLLAMA)
    monkeypatch.setattr(embed_ops, "_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setattr(memcheck_llm, "_ollama_base", lambda: OLLAMA)
    monkeypatch.setattr(memcheck_llm, "_ollama_gen_base", lambda: OLLAMA)
    monkeypatch.setattr(memcheck_llm, "_embed_model", lambda: "nomic-embed-text")
    backends._config.cache_clear()
    yield
    backends._config.cache_clear()


def _proxy(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "sk-proxy")


def _config(tmp_path, text):
    (tmp_path / "backends.toml").write_text(text)
    backends._config.cache_clear()


def _proxy_down(reply):
    return lambda url, body: urllib.error.URLError("refused") if url.startswith(PROXY) else reply


EMBEDDERS = [
    pytest.param(lambda: embed_ops.embed_texts(["a"]), [[1.0]], id="embed_ops"),
    pytest.param(lambda: qdrant_ops._embed("a", use_cache=False), [1.0], id="qdrant_ops"),
    pytest.param(lambda: memcheck_llm.embed_texts(["a"]), [[1.0]], id="memcheck"),
]


@pytest.mark.parametrize("embed,expected", EMBEDDERS)
def test_every_embedder_goes_through_the_proxy(monkeypatch, embed, expected):
    _proxy(monkeypatch)
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0]]))
    assert embed() == expected
    assert [(c["url"], c["body"]["model"], c["body"]["metadata"]) for c in fake.calls] == [
        (PROXY + "/v1/embeddings", "embedding", {"loci_internal_call": True})]


@pytest.mark.parametrize("embed,expected", EMBEDDERS)
def test_an_unreachable_proxy_falls_back_to_ollamas_nomic(monkeypatch, embed, expected):
    _proxy(monkeypatch)
    fake = FakeOpenAI(monkeypatch, _proxy_down(embed_reply([[1.0]])))
    assert embed() == expected
    assert [(c["url"], c["body"]) for c in fake.calls][1:] == [
        (OLLAMA + "/v1/embeddings", {"model": "nomic-embed-text", "input": ["a"]})]
    assert "authorization" not in fake.calls[1]["headers"]       # the proxy key does not leave for Ollama


def test_qdrant_uses_ollama_when_its_readiness_gate_finds_the_proxy_closed(monkeypatch):
    _proxy(monkeypatch)
    monkeypatch.setattr(qdrant_ops, "_endpoint_ready", lambda url: url == OLLAMA)
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0]]))
    assert qdrant_ops._embed("a", use_cache=False) == [1.0]
    assert [c["url"] for c in fake.calls] == [OLLAMA + "/v1/embeddings"]


def test_a_non_nomic_proxy_embed_group_has_no_fallback(monkeypatch, tmp_path):
    _proxy(monkeypatch)
    _config(tmp_path, '[llm]\nlocal_models = ["loci-local", "other-embed"]\n[llm.models]\nembed = "other-embed"\n')
    fake = FakeOpenAI(monkeypatch, _proxy_down(embed_reply([[1.0]])))
    with pytest.raises(urllib.error.URLError, match="refused"):
        G.embed(G.embed_target(OLLAMA, "nomic-embed-text"), ["a"])
    assert [c["url"] for c in fake.calls] == [PROXY + "/v1/embeddings"]


def test_qdrant_sends_the_embed_providers_key(monkeypatch):
    monkeypatch.setattr(qdrant_ops, "_EMBED_API_KEY", "sk-embed")
    monkeypatch.setattr(qdrant_ops, "_EMBED_API_KEY_HEADER", "api-key")
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0]]))
    assert qdrant_ops._embed("a", use_cache=False) == [1.0]
    assert fake.calls[0]["headers"]["api-key"] == "sk-embed"


def test_memcheck_cuts_each_embedding_input_to_2000_chars(monkeypatch):
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0], [2.0]]))
    assert memcheck_llm.embed_texts(["x" * 2500, "y" * 10]) == [[1.0], [2.0]]
    assert fake.calls[0]["body"]["input"] == ["x" * 2000, "y" * 10]


def test_generation_falls_back_to_a_local_ollama_tag(monkeypatch, caplog):
    _proxy(monkeypatch)
    fake = FakeOpenAI(monkeypatch, _proxy_down(chat_reply("from ollama")))
    out = llm_local.generate("p", model="loci-local")
    assert (out["ok"], out["text"], out["model"]) == (True, "from ollama", TAG)
    assert [(c["url"], c["body"]["model"]) for c in fake.calls] == [
        (PROXY + "/v1/chat/completions", "loci-local"), (OLLAMA + "/v1/chat/completions", TAG)]
    assert "metadata" not in fake.calls[1]["body"]
    assert "unreachable" in caplog.text and TAG in caplog.text


def test_memcheck_generation_falls_back_too(monkeypatch):
    _proxy(monkeypatch)
    FakeOpenAI(monkeypatch, _proxy_down(chat_reply("yes")))
    assert memcheck_llm._call_ollama("p", False, 5, model="loci-local") == "yes"


@pytest.mark.parametrize("error,match", [(503, "503"), (TimeoutError("slow"), "slow")])
def test_a_proxy_that_answered_or_timed_out_reading_is_not_bypassed(monkeypatch, error, match):
    _proxy(monkeypatch)
    fake = FakeOpenAI(monkeypatch, error)
    with pytest.raises((G.litellm_client.LLMHTTPError, TimeoutError), match=match):
        G.chat(G.chat_target("loci-local"), "p")
    assert len(fake.calls) == 1


def test_the_fallback_never_uses_an_ollama_cloud_tag(monkeypatch):
    _proxy(monkeypatch)
    monkeypatch.setattr(backends, "ollama_gen_tag", lambda: "gpt-oss:120b-cloud")
    fake = FakeOpenAI(monkeypatch, _proxy_down(chat_reply("x")))
    with pytest.raises(urllib.error.URLError, match="refused"):
        G.chat(G.chat_target("loci-local"), "p")
    assert [c["url"] for c in fake.calls] == [PROXY + "/v1/chat/completions"]


@pytest.mark.parametrize("role", ["guardian", "redteam"])
def test_a_safety_role_group_is_never_answered_by_the_generation_model(monkeypatch, tmp_path, role):
    _proxy(monkeypatch)
    _config(tmp_path, f'[llm]\nlocal_models = ["loci-local", "role-local"]\n[llm.models]\n{role} = "role-local"\n')
    fake = FakeOpenAI(monkeypatch, _proxy_down(chat_reply("No")))
    with pytest.raises(urllib.error.URLError, match="refused"):
        G.chat(G.chat_target("role-local"), "p")
    assert [c["url"] for c in fake.calls] == [PROXY + "/v1/chat/completions"]


@pytest.mark.parametrize("model", ["medium-tier", "qwen2.5:3b"])
def test_an_unlisted_model_with_no_ollama_url_sends_nothing(monkeypatch, model):
    _proxy(monkeypatch)
    monkeypatch.setattr(memcheck_llm, "_ollama_gen_base", lambda: "")
    fake = FakeOpenAI(monkeypatch, chat_reply("x"))
    assert memcheck_llm._call_ollama("secret", False, 5, model=model) is None
    with pytest.raises(ValueError, match="no LLM endpoint for model"):
        G.chat(G.Target("", model), "secret")
    with pytest.raises(ValueError, match="no LLM endpoint for model"):
        G.embed(G.Target("", model), ["secret"])
    assert fake.calls == []
    assert memcheck_llm._call_ollama("p", False, 5, model="loci-local") == "x"    # the listed name still goes
    assert [c["url"] for c in fake.calls] == [PROXY + "/v1/chat/completions"]


def test_the_pilot_judge_uses_the_proxy_and_refuses_to_start_without_an_endpoint(monkeypatch):
    _proxy(monkeypatch)
    fake = FakeOpenAI(monkeypatch, chat_reply("{}"))
    call, model = teacher_pilot._local_judge()
    assert (model, call("p")) == ("loci-local", "{}")
    assert fake.calls[0]["url"] == PROXY + "/v1/chat/completions"
    monkeypatch.setenv("LOCI_PILOT_JUDGE_MODEL", "medium-tier")
    monkeypatch.setattr(backends, "ollama_gen_url", lambda *a, **k: "")
    with pytest.raises(RuntimeError, match="no LLM endpoint for judge model 'medium-tier'"):
        teacher_pilot._local_judge()


def test_decide_sends_the_proxy_model_key_and_internal_marker(monkeypatch, tmp_path):
    _proxy(monkeypatch)
    _config(tmp_path, '[llm.models]\ndecide = "loci-local"\n')
    reply = {"choices": [{"logprobs": {"content": [{"top_logprobs": [
        {"token": "A", "logprob": -4.0}, {"token": "B", "logprob": -0.05}]}]}}]}
    fake = FakeOpenAI(monkeypatch, reply)
    res = D.decide({"a": 1}, {"q": {"type": "noul", "instructions": "ok?"}}, limits=D.Limits())
    assert (res["ok"], res["model"]) == (True, "loci-local")
    call = fake.calls[0]
    assert call["url"] == PROXY + "/v1/chat/completions"
    assert call["headers"]["authorization"] == "Bearer sk-proxy"
    assert (call["body"]["model"], call["body"]["metadata"]) == ("loci-local", {"loci_internal_call": True})


# ------------------------------------------------------------------------------------------ model_lease

RESIDENT = [{"name": "served:4b", "size_gb": 6.0}, {"name": "idle:4b", "size_gb": 3.0}]


def _victims():
    plan = model_lease.plan(RESIDENT, 4.0, "normal", [], {}, model_lease.inflight_models())
    return [v.name for v in plan.victims]


def test_a_proxied_call_protects_the_tag_behind_the_group(monkeypatch, tmp_path):
    _proxy(monkeypatch)
    _config(tmp_path, '[llm.model_tags]\nloci-local = ["served:4b"]\n')
    seen = []
    FakeOpenAI(monkeypatch, lambda url, body: seen.append(_victims()) or chat_reply("x"))
    assert llm_local.generate("p", model="loci-local")["ok"] is True
    assert seen == [["idle:4b"]]
    assert sorted(_victims()) == ["idle:4b", "served:4b"]          # released after the call


def test_the_fallback_call_protects_the_tag_it_loads(monkeypatch):
    _proxy(monkeypatch)
    seen = []

    def reply(url, body):
        if url.startswith(PROXY):
            return urllib.error.URLError("refused")
        seen.append(TAG in model_lease._inflight)
        return chat_reply("x")

    FakeOpenAI(monkeypatch, reply)
    assert G.chat(G.chat_target("loci-local"), "p").content == "x"
    assert seen == [True] and TAG not in model_lease._inflight


def test_backing_tags_come_from_the_proxys_model_info(monkeypatch):
    _proxy(monkeypatch)
    info = {"data": [
        {"model_name": "loci-local", "litellm_params": {"model": "ollama_chat/served:4b"}},
        {"model_name": "loci-local", "litellm_params": {"model": "ollama/untagged"}},
        {"model_name": "loci-local", "litellm_params": {"model": "openai/remote"}},
        {"model_name": "other", "litellm_params": {"model": "ollama_chat/not-this:1b"}}]}
    fake = FakeOpenAI(monkeypatch, info)
    assert G.backing_tags("loci-local") == {"served:4b", "untagged", "untagged:latest"}
    assert (fake.calls[0]["url"], fake.calls[0]["headers"]["authorization"]) == (
        PROXY + "/v1/model/info", "Bearer sk-proxy")
    assert G.backing_tags("qwen2.5:3b") == set()                    # not proxied: its own name is the tag


def test_unknown_tags_protect_every_resident_model(monkeypatch):
    _proxy(monkeypatch)
    FakeOpenAI(monkeypatch, urllib.error.URLError("refused"))
    with model_lease.inflight("loci-local"):
        assert _victims() == []
    assert sorted(_victims()) == ["idle:4b", "served:4b"]


# ------------------------------------------------------------------------------ direct-Ollama callers

def test_direct_callers_get_an_ollama_tag_while_the_gateway_callers_get_the_group(monkeypatch):
    import bench_local_models
    import gpu_warm

    _proxy(monkeypatch)
    monkeypatch.delenv("WARM_GEN_MODEL", raising=False)
    monkeypatch.setattr(bench_local_models, "backends", backends)
    assert backends.ollama_gen_model() == "loci-local"
    assert (gpu_warm._resolve_gen_model(), bench_local_models._default_model()) == (TAG, TAG)


def test_health_checks_residency_of_the_ollama_tag_when_the_proxy_is_down(monkeypatch):
    import server

    _proxy(monkeypatch)
    asked = []
    monkeypatch.setattr(backends, "_alive", lambda *a, **k: True)
    monkeypatch.setattr(backends, "_http_probe", lambda *a, **k: (True, {"models": []}))
    monkeypatch.setattr(server, "_gen_residency", lambda url, model: asked.append(model))
    FakeOpenAI(monkeypatch, OSError("refused"))
    server.loci_health()
    assert asked == [TAG]
