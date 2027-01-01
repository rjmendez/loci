"""llm_gateway: which endpoint and model each of Loci's own calls goes to, and what is sent."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import backends  # noqa: E402
import llm_gateway as G  # noqa: E402
from _fake_openai import FakeOpenAI, chat_reply, embed_reply  # noqa: E402

PROXY = "http://proxy:4000"
OLLAMA = "http://ollama:11434"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith(("LOCI_LLM_", "LOCI_LITELLM_", "LOCI_OLLAMA_"))]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(backends, "_CONFIG_PATH", str(tmp_path / "backends.toml"))
    backends._config.cache_clear()
    yield
    backends._config.cache_clear()


def _config(tmp_path, text):
    (tmp_path / "backends.toml").write_text(text)
    backends._config.cache_clear()


def test_without_a_proxy_a_call_goes_to_the_ollama_v1_endpoint_and_sends_no_proxy_fields(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "sk-proxy")
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    out = G.chat(G.chat_target("qwen2.5:3b", OLLAMA), "p", max_tokens=7, temperature=0.5, think=False,
                 json_mode=True, keep_alive="1h", timeout=9)
    assert out.content == "hi"
    call = fake.calls[0]
    assert call["url"] == "http://ollama:11434/v1/chat/completions"
    assert call["body"] == {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "p"}], "max_tokens": 7,
                            "temperature": 0.5, "response_format": {"type": "json_object"},
                            "reasoning_effort": "none", "keep_alive": "1h"}
    assert "authorization" not in call["headers"]
    assert call["timeout"] == 9


def test_think_true_and_unset_leave_the_models_default(monkeypatch):
    fake = FakeOpenAI(monkeypatch, chat_reply("x"))
    G.chat(G.chat_target("m:1", OLLAMA), "p", think=True)
    G.chat(G.chat_target("m:1", OLLAMA), "p")
    assert [c["body"] for c in fake.calls] == [{"model": "m:1", "messages": [{"role": "user", "content": "p"}]}] * 2


def test_a_base_url_already_ending_in_v1_is_not_doubled(monkeypatch):
    fake = FakeOpenAI(monkeypatch, chat_reply("x"))
    G.chat(G.chat_target("m:1", OLLAMA + "/v1/"), "p")
    assert fake.calls[0]["url"] == "http://ollama:11434/v1/chat/completions"


def test_with_a_proxy_a_local_model_goes_there_with_key_and_internal_marker(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "sk-proxy")
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    target = G.chat_target("loci-local", OLLAMA)
    G.chat(target, "p")
    call = fake.calls[0]
    assert call["url"] == "http://proxy:4000/v1/chat/completions"
    assert call["headers"]["authorization"] == "Bearer sk-proxy"
    assert call["headers"]["x-loci-client"] == "loci-mcp"
    assert call["body"]["metadata"] == {"loci_internal_call": True}


@pytest.mark.parametrize("model", ["medium-tier", "code", "claude-direct-opus", "qwen2.5:3b"])
def test_a_name_that_is_not_listed_as_local_never_reaches_the_proxy(monkeypatch, model):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    assert G.chat_target("loci-local", OLLAMA).base == PROXY     # the proxy is configured and usable
    assert G.chat_target(model, OLLAMA) == G.Target(OLLAMA, model)


def test_role_models_default_to_loci_local_only_with_a_proxy(monkeypatch):
    assert [G.role_model(r) for r in ("gen", "verify", "guardian", "redteam")] == ["", "", "", ""]
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    assert [G.role_model(r) for r in ("gen", "verify", "guardian", "redteam")] == ["loci-local", "loci-local", "", ""]


def test_a_cloud_group_set_for_a_role_is_ignored_until_listed_as_local(monkeypatch, tmp_path):
    _config(tmp_path, '[llm]\nurl = "http://proxy:4000"\n[llm.models]\ngen = "medium-tier"\nredteam = "redteam"\n')
    assert (G.role_model("gen"), G.role_model("redteam")) == ("loci-local", "")
    _config(tmp_path, '[llm]\nurl = "http://proxy:4000"\nlocal_models = ["loci-local", "medium-tier"]\n'
                      '[llm.models]\ngen = "medium-tier"\n')
    assert G.role_model("gen") == "medium-tier"


def test_proxy_url_and_key_come_from_config_and_env_wins(monkeypatch, tmp_path):
    _config(tmp_path, '[llm]\nurl = "http://from-toml:4000/"\napi_key = "k-toml"\n')
    assert (G.proxy_url(), G.proxy_key()) == ("http://from-toml:4000", "k-toml")
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    monkeypatch.setenv("LOCI_LITELLM_API_KEY", "k-env")
    assert (G.proxy_url(), G.proxy_key()) == (PROXY, "k-env")


def test_backends_resolvers_pick_the_proxy_model_and_env_tags_still_win(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    assert (backends.ollama_gen_model(), backends.ollama_verify_model()) == ("loci-local", "loci-local")
    monkeypatch.setenv("LOCI_OLLAMA_GEN_MODEL", "mine:7b")
    assert backends.ollama_gen_model() == "mine:7b"


def test_nomic_embeddings_use_the_proxy_group(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0], [2.0]]))
    target = G.embed_target(OLLAMA, "nomic-embed-text", {"api-key": "cloud"})
    assert G.embed(target, ["a", "b"]) == [[1.0], [2.0]]
    call = fake.calls[0]
    assert call["url"] == "http://proxy:4000/v1/embeddings"
    assert call["body"] == {"model": "embedding", "input": ["a", "b"], "metadata": {"loci_internal_call": True}}
    assert "api-key" not in call["headers"]


def test_another_embed_model_stays_on_its_own_endpoint_with_its_headers(monkeypatch):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    fake = FakeOpenAI(monkeypatch, embed_reply([[1.0]]))
    G.embed(G.embed_target(OLLAMA, "text-embedding-3-small", {"api-key": "cloud"}), ["a"])
    call = fake.calls[0]
    assert call["url"] == "http://ollama:11434/v1/embeddings"
    assert call["body"] == {"model": "text-embedding-3-small", "input": ["a"]}
    assert call["headers"]["api-key"] == "cloud"


def test_vectors_come_back_in_input_order_and_a_short_reply_raises(monkeypatch):
    reply = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    FakeOpenAI(monkeypatch, reply)
    target = G.embed_target(OLLAMA, "nomic-embed-text")
    assert G.embed(target, ["a", "b"]) == [[1.0], [2.0]]
    with pytest.raises(ValueError, match=r"2 vector\(s\) for 3 input\(s\)"):
        G.embed(target, ["a", "b", "c"])


def test_an_http_error_raises_with_its_status(monkeypatch):
    FakeOpenAI(monkeypatch, 503)
    with pytest.raises(G.litellm_client.LLMHTTPError, match="503: boom") as err:
        G.chat(G.chat_target("m:1", OLLAMA), "p")
    assert err.value.status_code == 503


@pytest.mark.parametrize("reply,status", [({}, "ok"), (OSError("refused"), "unreachable")])
def test_health_reports_the_configured_proxy(monkeypatch, reply, status):
    import json

    import server
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    fake = FakeOpenAI(monkeypatch, lambda url, body: reply if url.startswith(PROXY) else OSError("other backend"))
    out = json.loads(server.loci_health())
    assert out["llm_proxy"]["status"] == status
    assert [f for f in out.get("failures", []) if f.startswith("llm_proxy")] == (
        [] if status == "ok" else ["llm_proxy: unreachable"])
    assert PROXY + "/health/liveliness" in [c["url"] for c in fake.calls]


@pytest.mark.parametrize("model", ["dory-chips-q4", "dory-chips-bf16"])
def test_dory_proxy_preserves_json_without_ollama_options(monkeypatch, model):
    monkeypatch.setenv("LOCI_LITELLM_PROXY_URL", PROXY)
    monkeypatch.setenv("LOCI_LLM_LOCAL_MODELS", f"loci-local,embedding,{model}")
    monkeypatch.setenv("LOCI_LLM_MODEL_GEN", model)
    fake = FakeOpenAI(monkeypatch, chat_reply("{}"))
    G.chat(G.chat_target(G.role_model("gen"), OLLAMA), "p", think=False, keep_alive="30m", json_mode=True)
    assert fake.calls[0]["url"] == "http://proxy:4000/v1/chat/completions"
    assert fake.calls[0]["body"] == {
        "model": model, "messages": [{"role": "user", "content": "p"}],
        "metadata": {"loci_internal_call": True}, "response_format": {"type": "json_object"},
    }
    assert G.role_model("embed") == "embedding"
    assert G.role_model("verify") == "loci-local"
