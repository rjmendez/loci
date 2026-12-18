"""Command offload lane: a role mapped to a lane name is served by a configured command.

subprocess is replaced by a recording stub, the clock by a fake; no tmux, no network.
"""
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from _fake_openai import FakeOpenAI, chat_reply  # noqa: E402
import backends  # noqa: E402
import llm_local as L  # noqa: E402
import offload_lane  # noqa: E402
import server  # noqa: E402

CMD = ["tool-bin", "offload.py"]


class _Runner:
    """Records every subprocess call; replies per subcommand."""

    def __init__(self):
        self.calls = []
        self.health = 0
        self.ask_rc = 0
        self.ask_out = "hello"
        self.ask_exc = None
        self.health_exc = None
        self.envs = []

    def __call__(self, cmd, input, timeout, env):
        self.calls.append({"cmd": list(cmd), "input": input, "timeout": timeout, "env": env})
        self.envs.append(env)
        if cmd[-1] == "health":
            if self.health_exc:
                raise self.health_exc
            return self.health, ""
        if self.ask_exc:
            raise self.ask_exc
        return self.ask_rc, self.ask_out

    def asks(self):
        return [{k: c[k] for k in ("cmd", "input", "timeout")} for c in self.calls if "ask" in c["cmd"]]

    def healths(self):
        return [c for c in self.calls if c["cmd"][-1] == "health"]


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(monkeypatch):
    runner = _Runner()
    clock = _Clock()
    offload_lane.reset_cache()
    monkeypatch.setattr(offload_lane, "_run", runner)
    monkeypatch.setattr(offload_lane, "_clock", clock)
    monkeypatch.setattr(backends, "tmux_offload_enabled", lambda: True)
    monkeypatch.setattr(backends, "tmux_offload_role_sessions", lambda: {"triage": "copilot"})
    monkeypatch.setattr(backends, "tmux_offload_expensive_roles", lambda: set())
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: False)
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": {"command": CMD}}})
    monkeypatch.setenv("LOCI_OLLAMA_GEN_URL", "http://fake-ollama:11434")
    monkeypatch.setattr(backends, "ollama_gen_model", lambda: "qwen2.5:3b")
    yield runner, clock
    offload_lane.reset_cache()


def _set_lane(monkeypatch, **extra):
    cfg = {"command": CMD}
    cfg.update(extra)
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": cfg}})


def _tmux_recorder(monkeypatch, live):
    seen = []

    def fake(name):
        seen.append(name)
        return live
    monkeypatch.setattr(L, "_tmux_session_available", fake)
    return seen


def _fake_ollama(monkeypatch):
    """The normal fallback path: a fake server answering 'ollama'. Returns the URLs it was asked."""
    posts = []
    FakeOpenAI(monkeypatch, lambda url, body: (posts.append(url), chat_reply("ollama"))[1])
    return posts


# --- config ---------------------------------------------------------------

def test_offload_lane_defaults(monkeypatch):
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": {"command": CMD}}})
    assert backends.offload_lane("copilot") == {
        "command": CMD, "allow_cloud": False, "health_timeout_s": 30.0,
        "timeout_s": 180.0, "cache_ttl_s": 60.0, "max_chars": 20000,
        "ask_args": [], "env_passthrough": [],
    }


def test_offload_lane_none_without_config_or_command(monkeypatch):
    monkeypatch.setattr(backends, "_config", lambda: {})
    assert backends.offload_lane("copilot") is None
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": {"command": []}}})
    assert backends.offload_lane("copilot") is None
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": {"command": CMD}}})
    assert backends.offload_lane("other") is None
    assert backends.offload_lane("copilot")["command"] == CMD


def test_offload_lane_reads_overrides(monkeypatch):
    monkeypatch.setattr(backends, "_config", lambda: {"offload_lane": {"copilot": {
        "command": CMD, "allow_cloud": True, "timeout_s": 5, "max_chars": 10}}})
    lane = backends.offload_lane("copilot")
    assert (lane["allow_cloud"], lane["timeout_s"], lane["max_chars"]) == (True, 5.0, 10)


# --- availability + cache -------------------------------------------------

def test_available_true_when_health_exits_zero(env):
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    assert [{k: c[k] for k in ("cmd", "input", "timeout")} for c in runner.calls] == [
        {"cmd": CMD + ["health"], "input": None, "timeout": 30.0}]


def test_available_false_when_health_nonzero_or_raises(env):
    runner, clock = env
    lane = backends.offload_lane("copilot")
    runner.health = 1
    assert offload_lane.available("copilot", lane) is False
    clock.t += 61
    runner.health, runner.health_exc = 0, subprocess.TimeoutExpired(CMD, 30)
    assert offload_lane.available("copilot", lane) is False
    clock.t += 61
    runner.health_exc = None
    assert offload_lane.available("copilot", lane) is True  # positive twin


def test_available_cached_until_ttl(env):
    runner, clock = env
    lane = backends.offload_lane("copilot")
    offload_lane.available("copilot", lane)
    clock.t += 59
    offload_lane.available("copilot", lane)
    assert len(runner.healths()) == 1
    clock.t += 2  # 61 s since the probe
    offload_lane.available("copilot", lane)
    assert len(runner.healths()) == 2


# --- policy ---------------------------------------------------------------

def test_policy_uses_command_lane_and_never_asks_tmux(env, monkeypatch):
    seen = _tmux_recorder(monkeypatch, True)
    policy = L._tmux_offload_policy("triage")
    assert policy == {
        "enabled": True, "role": "triage", "priority": "normal", "session": "copilot",
        "available": True, "require_mapped_session": False,
        "reason": "command lane available", "lane": "command",
    }
    assert seen == []


def test_policy_unavailable_lane_reported(env):
    runner, _ = env
    runner.health = 1
    policy = L._tmux_offload_policy("triage")
    assert (policy["available"], policy["reason"]) == (False, "command lane unavailable")


def test_tmux_path_unchanged_without_lane_config(env, monkeypatch):
    runner, _ = env
    monkeypatch.setattr(backends, "_config", lambda: {})
    seen = _tmux_recorder(monkeypatch, True)
    policy = L._tmux_offload_policy("triage")
    assert policy == {
        "enabled": True, "role": "triage", "priority": "normal", "session": "copilot",
        "available": True, "require_mapped_session": False, "reason": "session available",
    }
    assert seen == ["copilot"]
    assert runner.calls == []


def test_strict_refusal_text_unchanged_when_lane_down(env, monkeypatch):
    runner, _ = env
    runner.health = 1
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: True)
    r = L.generate("triage this", role="triage")
    assert r["ok"] is False
    assert r["tier"] == "tmux-offload-refused"
    assert r["why"] == "tmux offload required for role 'triage' but session 'copilot' is unavailable"
    assert runner.asks() == []


def test_strict_mode_served_when_lane_up(env, monkeypatch):
    runner, _ = env
    runner.ask_out = "lane says hi"
    monkeypatch.setattr(backends, "tmux_offload_require_mapped_session", lambda: True)
    r = L.generate("triage this", role="triage")
    assert (r["ok"], r["text"], r["tier"]) == (True, "lane says hi", "command-lane")


# --- dispatch -------------------------------------------------------------

def test_dispatch_serves_text_with_prompt_on_stdin_local_only(env):
    runner, _ = env
    runner.ask_out = "the answer"
    r = L.generate("what is 2+2", role="triage")
    assert r["ok"] is True
    assert r["text"] == "the answer"
    assert r["model"] == "command-lane:copilot"
    assert r["tier"] == "command-lane"
    assert runner.asks() == [{"cmd": CMD + ["ask", "--prompt", "-", "--local-only"],
                              "input": "what is 2+2", "timeout": 180.0}]


def test_dispatch_omits_local_only_only_when_allow_cloud(env, monkeypatch):
    runner, _ = env
    _set_lane(monkeypatch, allow_cloud=True)
    L.generate("p", role="triage")
    assert runner.asks()[0]["cmd"] == CMD + ["ask", "--prompt", "-"]


def test_dispatch_unwraps_offload_json_answer(env):
    runner, _ = env
    runner.ask_out = json.dumps({"answer": "inner", "model": "m", "note": "n"})
    assert L.generate("p", role="triage")["text"] == "inner"


def test_dispatch_caps_output(env, monkeypatch):
    runner, _ = env
    _set_lane(monkeypatch, max_chars=5)
    runner.ask_out = "0123456789"
    assert L.generate("p", role="triage")["text"] == "01234"


@pytest.mark.parametrize("what", ["timeout", "nonzero", "empty"])
def test_lane_failure_falls_open_to_local(env, monkeypatch, what):
    runner, _ = env
    posts = _fake_ollama(monkeypatch)
    if what == "timeout":
        runner.ask_exc = subprocess.TimeoutExpired(CMD, 180)
    elif what == "nonzero":
        runner.ask_rc = 2
    else:
        runner.ask_out = "  \n"
    r = L.generate("p", role="triage")
    assert len(runner.asks()) == 1
    assert (r["ok"], r["text"], r["model"]) == (True, "ollama", "qwen2.5:3b")
    assert len(posts) == 1


def test_ask_reasons(env):
    runner, _ = env
    lane = backends.offload_lane("copilot")
    runner.ask_exc = subprocess.TimeoutExpired(CMD, 180)
    assert offload_lane.ask(lane, "p") == {"ok": False, "text": "", "why": "command lane timed out after 180.0s"}
    runner.ask_exc, runner.ask_rc = None, 3
    assert offload_lane.ask(lane, "p")["why"] == "command lane exited 3"
    runner.ask_rc, runner.ask_out = 0, ""
    assert offload_lane.ask(lane, "p")["why"] == "command lane returned no text"
    runner.ask_out = "ok"
    assert offload_lane.ask(lane, "p") == {"ok": True, "text": "ok", "why": ""}  # positive twin


def test_json_fmt_invalid_reply_falls_back(env, monkeypatch):
    runner, _ = env
    posts = _fake_ollama(monkeypatch)
    runner.ask_out = "not json"
    r = L.generate("p", role="triage", fmt="json")
    assert len(runner.asks()) == 1
    assert len(posts) == 1
    assert r["model"] == "qwen2.5:3b"
    assert "tier" not in r


def test_json_fmt_valid_reply_is_served(env, monkeypatch):
    runner, _ = env
    posts = _fake_ollama(monkeypatch)
    runner.ask_out = json.dumps({"answer": '{"a": 1}'})
    r = L.generate("p", role="triage", fmt="json")
    assert (r["text"], r["tier"], posts) == ('{"a": 1}', "command-lane", [])


def test_unavailable_lane_never_asks(env, monkeypatch):
    runner, _ = env
    runner.health = 1
    posts = _fake_ollama(monkeypatch)
    L.generate("p", role="triage")
    assert runner.asks() == []
    assert len(posts) == 1


# --- loci_health ----------------------------------------------------------

class _Tmux:
    stdout = "claude: 1 windows (created ...)\n"
    returncode = 0


def _health(monkeypatch, required):
    if required:
        monkeypatch.setenv("LOCI_TMUX_COMPANION_REQUIRED", "1")
    else:
        monkeypatch.delenv("LOCI_TMUX_COMPANION_REQUIRED", raising=False)
    monkeypatch.setenv("LOCI_TMUX_COMPANION_SESSIONS", "claude,copilot")
    monkeypatch.setattr(backends, "_alive", lambda url, timeout=1.0: True)
    monkeypatch.setattr(backends, "_http_probe", lambda *a, **k: (True, {}))
    monkeypatch.setattr(backends, "ollama_url", lambda *a, **k: "http://localhost:11434")
    monkeypatch.setattr(backends, "ollama_gen_url", lambda *a, **k: "http://localhost:11434")
    monkeypatch.setattr(backends, "qdrant", lambda: ("http://localhost:6333", ""))
    monkeypatch.setattr(server.subprocess, "run", lambda *a, **k: _Tmux())
    return json.loads(server.loci_health())


def test_health_healthy_lane_replaces_missing_copilot(env, monkeypatch):
    runner, _ = env
    offload_lane.available("copilot", backends.offload_lane("copilot"))  # a dispatch warmed the cache
    runner.calls.clear()
    out = _health(monkeypatch, required=True)
    assert runner.calls == []
    # Not "== ok": process-wide counters left by earlier tests (embed or rerank failures)
    # can legitimately make a full-suite run "degraded". The lane claim is that the
    # missing copilot session no longer makes it unhealthy or lists a failure.
    assert out["status"] in ("ok", "degraded")
    assert [f for f in out.get("failures", []) if "tmux" in f] == []
    assert out["tmux_companion_command_lanes"] == ["copilot"]
    assert "tmux_companion_missing" not in out


def test_health_unhealthy_lane_still_reports_missing(env, monkeypatch):
    runner, _ = env
    runner.health = 1
    offload_lane.available("copilot", backends.offload_lane("copilot"))
    runner.calls.clear()
    out = _health(monkeypatch, required=True)
    assert runner.calls == []
    assert out["status"] == "unhealthy"
    assert out["tmux_companion_missing"] == ["copilot"]
    assert "tmux_companion_command_lanes" not in out


def test_health_without_lane_config_unchanged(env, monkeypatch):
    monkeypatch.setattr(backends, "_config", lambda: {})
    out = _health(monkeypatch, required=False)
    assert out["tmux_companion_optional_down"] == ["copilot"]
    assert out["tmux_companion_missing"] == ["copilot"]


def test_health_never_runs_the_command_when_cache_is_cold(env, monkeypatch):
    runner, _ = env
    out = _health(monkeypatch, required=True)
    assert runner.calls == []
    assert out["status"] == "unhealthy"
    assert out["tmux_companion_missing"] == ["copilot"]


def test_last_known_expires_after_five_ttls(env):
    _, clock = env
    lane = backends.offload_lane("copilot")
    offload_lane.available("copilot", lane)
    clock.t += 299
    assert offload_lane.last_known("copilot", lane) is True
    clock.t += 2
    assert offload_lane.last_known("copilot", lane) is None


# --- negative cache, concurrency, timestamp after probe ----------------------

def test_failed_probe_cached_for_ttl_then_rerun(env):
    runner, clock = env
    lane = backends.offload_lane("copilot")
    runner.health = 1
    assert offload_lane.available("copilot", lane) is False
    clock.t += 30
    assert offload_lane.available("copilot", lane) is False
    assert len(runner.healths()) == 1
    clock.t += 31  # positive twin: past the TTL it probes again and sees the recovery
    runner.health = 0
    assert offload_lane.available("copilot", lane) is True
    assert len(runner.healths()) == 2


def test_cache_stamped_after_probe_not_before(env):
    runner, clock = env
    lane = backends.offload_lane("copilot")
    real = runner.__call__

    def slow(cmd, input, timeout, env):
        clock.t += 50  # the probe itself takes 50 s
        return real(cmd, input, timeout, env)
    offload_lane._run = slow
    offload_lane.available("copilot", lane)
    clock.t += 59  # 59 s after the probe finished: still cached
    offload_lane.available("copilot", lane)
    assert len(runner.healths()) == 1


def test_concurrent_available_spawns_one_probe(env):
    import threading
    runner, _ = env
    lane = backends.offload_lane("copilot")
    gate = threading.Event()
    started = []
    real = runner.__call__

    def blocking(cmd, input, timeout, env):
        started.append(1)
        gate.wait(5)
        return real(cmd, input, timeout, env)
    offload_lane._run = blocking
    results = []
    threads = [threading.Thread(target=lambda: results.append(offload_lane.available("copilot", lane)))
               for _ in range(8)]
    for t in threads:
        t.start()
    while not started:
        pass
    gate.set()
    for t in threads:
        t.join(10)
    assert results == [True] * 8
    assert len(runner.healths()) == 1


# --- _answer ----------------------------------------------------------------

def test_json_without_answer_is_not_served(env):
    runner, _ = env
    lane = backends.offload_lane("copilot")
    runner.ask_out = json.dumps({"error": "refused: prompt contains private key block"})
    assert offload_lane.ask(lane, "p") == {
        "ok": False, "text": "", "why": "command lane reply had no answer: refused: prompt contains private key block"}
    runner.ask_out = json.dumps({"answer": "fine"})  # positive twin
    assert offload_lane.ask(lane, "p") == {"ok": True, "text": "fine", "why": ""}


def test_json_without_answer_falls_back_in_generate(env, monkeypatch):
    runner, _ = env
    posts = _fake_ollama(monkeypatch)
    runner.ask_out = json.dumps({"error": "boom"})
    r = L.generate("p", role="triage")
    assert len(posts) == 1
    assert (r["text"], r["model"]) == ("ollama", "qwen2.5:3b")


# --- environment + ask_args ---------------------------------------------------

def test_child_env_drops_secrets_keeps_allowlist_and_passthrough(monkeypatch):
    monkeypatch.setenv("LOCI_TOKEN", "s1")
    monkeypatch.setenv("OPENAI_API_KEY", "s2")
    monkeypatch.setenv("OFFLOAD_ROUTER_URL", "http://r")
    monkeypatch.setenv("MY_PASS", "p1")
    monkeypatch.setenv("PATH", "/bin")
    base = {"env_passthrough": []}
    env = offload_lane.child_env(base)
    assert "LOCI_TOKEN" not in env and "OPENAI_API_KEY" not in env and "MY_PASS" not in env
    assert env["OFFLOAD_ROUTER_URL"] == "http://r"
    assert env["PATH"] == "/bin"
    env = offload_lane.child_env({"env_passthrough": ["my_pass"]})
    assert env["MY_PASS"] == "p1"
    assert "LOCI_TOKEN" not in env


def test_runner_receives_filtered_env_and_ask_args(env, monkeypatch):
    runner, _ = env
    monkeypatch.setenv("LOCI_TOKEN", "s1")
    _set_lane(monkeypatch, ask_args=["--no-loci"])
    L.generate("p", role="triage")
    assert "LOCI_TOKEN" not in runner.envs[-1]
    assert runner.asks()[0]["cmd"] == CMD + ["ask", "--prompt", "-", "--no-loci", "--local-only"]


# --- real subprocesses ------------------------------------------------------------

_FAKE_TOOL = r"""
import json, os, subprocess, sys, time
cmd = sys.argv[1]
if cmd == "health":
    sys.exit(0)
if "--prompt" in sys.argv and sys.argv[sys.argv.index("--prompt") + 1] == "-":
    prompt = sys.stdin.read()
mode = os.environ.get("FAKE_MODE", "env")
if mode == "hang":
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(25)"])
    open(os.environ["FAKE_PIDFILE"], "w").write(str(g.pid))
    time.sleep(25)
print(json.dumps({"answer": json.dumps({
    "token": os.environ.get("LOCI_TOKEN"), "pass": os.environ.get("MY_PASS"),
    "prompt": prompt, "argv": sys.argv[1:]})}))
"""


def _alive(pid):
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    import os
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@pytest.fixture
def real(monkeypatch, tmp_path):
    script = tmp_path / "fake_tool.py"
    script.write_text(_FAKE_TOOL, encoding="utf-8")
    offload_lane.reset_cache()
    monkeypatch.setattr(offload_lane, "_run", offload_lane._exec)
    monkeypatch.setattr(offload_lane, "_clock", __import__("time").monotonic)
    monkeypatch.setenv("FAKE_PIDFILE", str(tmp_path / "pid"))
    lane = {"command": [sys.executable, str(script)], "allow_cloud": False, "health_timeout_s": 10.0,
            "timeout_s": 3.0, "cache_ttl_s": 60.0, "max_chars": 20000, "ask_args": [], "env_passthrough": []}
    yield lane, tmp_path
    offload_lane.reset_cache()


def test_real_child_sees_prompt_and_argv_but_not_secrets(real, monkeypatch):
    lane, _ = real
    monkeypatch.setenv("LOCI_TOKEN", "topsecret")
    monkeypatch.setenv("MY_PASS", "passme")
    monkeypatch.setenv("FAKE_MODE", "env")  # FAKE_MODE is not allow-listed: child defaults to "env" too
    lane["env_passthrough"] = ["MY_PASS"]
    res = offload_lane.ask(lane, "hello there")
    assert res["ok"] is True
    seen = json.loads(res["text"])
    assert seen == {"token": None, "pass": "passme", "prompt": "hello there",
                    "argv": ["ask", "--prompt", "-", "--local-only"]}


def test_real_timeout_kills_grandchild_and_returns_promptly(real, monkeypatch):
    import time
    lane, tmp = real
    monkeypatch.setenv("FAKE_MODE", "hang")
    lane["env_passthrough"] = ["FAKE_MODE", "FAKE_PIDFILE"]
    t0 = time.monotonic()
    res = offload_lane.ask(lane, "x")
    elapsed = time.monotonic() - t0
    assert res == {"ok": False, "text": "", "why": "command lane timed out after 3.0s"}
    assert elapsed < 5.0
    pid = int((tmp / "pid").read_text())
    for _ in range(40):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert _alive(pid) is False


def test_real_available_true_for_exit_zero(real):
    lane, _ = real
    assert offload_lane.available("copilot", lane) is True
    lane2 = dict(lane, command=[sys.executable, "-c", "import sys; sys.exit(1)", "x"])
    offload_lane.reset_cache()
    assert offload_lane.available("copilot", lane2) is False


# --- JSON replies from a chat-model lane (2026-12-18) -----------------------

# Verbatim stdout of `offload.py ask --prompt - --no-loci` for a "Return strict JSON only" prompt, captured
# 2026-12-18 (the fallback_reason detail is shortened). The router answers in a Markdown fence: before the fix
# every such reply failed json.loads and fell back to direct Ollama (2,625 times in one server log).
_LIVE_FENCED_STDOUT = json.dumps({
    "answer": "```json\n{\n  \"label\": \"positive\",\n  \"confidence\": 0.0\n}\n```",
    "model": "simple-tier", "backend": "router", "loci": False,
    "fallback_reason": "copilot: copilot failed (exit 1); copilot-local: copilot timed out after 45s",
    "truncated": False, "note": "non-author opinion, not the independent review",
    "usage": {"prompt_tokens": 298, "completion_tokens": 23, "total_tokens": 321},
}, indent=2)


def test_json_fmt_live_fenced_reply_is_served(env, monkeypatch):
    runner, _ = env
    posts = _fake_ollama(monkeypatch)
    runner.ask_out = _LIVE_FENCED_STDOUT
    r = L.generate("p", role="triage", fmt="json")
    assert (r["ok"], r["tier"], r["model"]) == (True, "command-lane", "command-lane:copilot")
    assert r["text"] == '{\n  "label": "positive",\n  "confidence": 0.0\n}'
    assert json.loads(r["text"]) == {"label": "positive", "confidence": 0.0}
    assert posts == []
    assert len(runner.asks()) == 1


def test_json_fmt_malformed_fenced_reply_falls_back(env, monkeypatch):
    """Negative twin of the live reply: the same fence, cut off mid-object, is not JSON and goes to Ollama."""
    runner, _ = env
    posts = []
    FakeOpenAI(monkeypatch, lambda url, body: (posts.append(url), chat_reply('{"label": "neutral"}'))[1])
    runner.ask_out = json.dumps({"answer": "```json\n{\n  \"label\": \"positive\",\n```", "model": "simple-tier"})
    r = L.generate("p", role="triage", fmt="json")
    assert (r["ok"], r["text"], r["model"]) == (True, '{"label": "neutral"}', "qwen2.5:3b")
    assert "tier" not in r
    assert len(posts) == 1
    assert len(runner.asks()) == 1


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', '{"a": 1}'),
    ('  {"a": [1, 2]}\n', '{"a": [1, 2]}'),
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('\n  ```\n{"b": 2}\n```  \n', '{"b": 2}'),
    ('```JSON\r\n{"a": 1}\r\n```\r\n', '{"a": 1}'),
])
def test_json_reply_extracts_the_document(text, expected):
    assert offload_lane.json_reply(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "not json", '```json\n{"a": 1,\n```', '{"a": 1', "```json\n```"])
def test_json_reply_none_without_a_document(text):
    assert offload_lane.json_reply(text) is None


# A JSON object somewhere in prose is not the answer: the first object in the text wins, and that is an example, a
# refusal's empty object or the first of two fences as often as it is the answer. Only a whole-reply document counts.
_EXAMPLE_THEN_ANSWER = ('The format is {"label": "example", "confidence": 1.0}. My answer:\n'
                        '{"label": "negative", "confidence": 0.4}')
_REFUSAL_EMPTY_OBJECT = "I cannot answer that. {} "
_TWO_FENCES = '```json\n{"label": "draft"}\n```\nCorrected:\n```json\n{"label": "final"}\n```'


@pytest.mark.parametrize("text", [_EXAMPLE_THEN_ANSWER, _REFUSAL_EMPTY_OBJECT, _TWO_FENCES,
                                  'Here you go:\n{"a": {"b": 2}}\nHope that helps.'])
def test_json_reply_refuses_an_object_embedded_in_prose(text):
    assert offload_lane.json_reply(text) is None


def test_json_reply_single_fence_is_the_positive_twin_of_two_fences():
    """Same fence as the first of _TWO_FENCES, alone in the reply: accepted."""
    assert offload_lane.json_reply('```json\n{"label": "draft"}\n```') == '{"label": "draft"}'


@pytest.mark.parametrize("text", ["42", '"text"', "[1, 2]", "null", "true", '```json\n[{"a": 1}]\n```'])
def test_json_reply_requires_an_object(text):
    assert offload_lane.json_reply(text) is None


def test_json_fmt_refusal_with_empty_object_falls_back(env, monkeypatch):
    """End to end: the refusal + {} reply is not served as an ok JSON answer; the call goes to Ollama."""
    runner, _ = env
    posts = []
    FakeOpenAI(monkeypatch, lambda url, body: (posts.append(url), chat_reply('{"label": "neutral"}'))[1])
    runner.ask_out = json.dumps({"answer": _REFUSAL_EMPTY_OBJECT, "model": "simple-tier"})
    r = L.generate("p", role="triage", fmt="json")
    assert (r["ok"], r["text"], r["model"]) == (True, '{"label": "neutral"}', "qwen2.5:3b")
    assert "tier" not in r
    assert len(posts) == 1


def test_down_lane_is_cached_and_skipped_until_ttl(env, monkeypatch):
    """A lane that cannot answer (non-zero exit) is marked down: the next call inside the TTL neither probes nor
    asks, it goes straight to Ollama; after the TTL the lane is probed and used again."""
    runner, clock = env
    posts = _fake_ollama(monkeypatch)
    runner.ask_rc = 1
    L.generate("p", role="triage")
    assert (len(runner.healths()), len(runner.asks()), len(posts)) == (1, 1, 1)
    clock.t += 59
    r = L.generate("p", role="triage")
    assert (len(runner.healths()), len(runner.asks()), len(posts)) == (1, 1, 2)
    assert r["model"] == "qwen2.5:3b"
    clock.t += 2   # 61 s after the failure
    runner.ask_rc = 0
    r = L.generate("p", role="triage")
    assert (len(runner.healths()), len(runner.asks()), len(posts)) == (2, 2, 2)
    assert (r["text"], r["tier"]) == ("hello", "command-lane")


@pytest.mark.parametrize("what", ["timeout", "spawn"])
def test_ask_with_name_marks_lane_down_on_transport_failure(env, what):
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    runner.ask_exc = subprocess.TimeoutExpired(CMD, 180) if what == "timeout" else FileNotFoundError("tool-bin")
    assert offload_lane.ask(lane, "p", name="copilot")["ok"] is False
    assert offload_lane.available("copilot", lane) is False
    assert len(runner.healths()) == 1


def test_content_failure_does_not_mark_lane_down(env):
    """Positive twin: a reply with no text is a bad answer, not a down lane; the lane stays available."""
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    runner.ask_out = "  \n"
    assert offload_lane.ask(lane, "p", name="copilot")["why"] == "command lane returned no text"
    assert offload_lane.available("copilot", lane) is True
    assert len(runner.healths()) == 1


def test_ask_without_name_caches_nothing(env):
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    runner.ask_rc = 1
    assert offload_lane.ask(lane, "p")["why"] == "command lane exited 1"
    assert offload_lane.available("copilot", lane) is True


def test_successful_ask_clears_a_down_mark(env):
    """One caller's timeout marks the lane down; a concurrent caller's ask that then succeeds marks it up again,
    so the lane is not withheld from everyone for a TTL because of one slow request."""
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    runner.ask_exc = subprocess.TimeoutExpired(CMD, 180)
    assert offload_lane.ask(lane, "p", name="copilot")["ok"] is False
    assert offload_lane.available("copilot", lane) is False
    runner.ask_exc = None
    assert offload_lane.ask(lane, "p", name="copilot") == {"ok": True, "text": "hello", "why": ""}
    assert offload_lane.available("copilot", lane) is True
    assert len(runner.healths()) == 1


def test_content_failure_does_not_clear_a_down_mark(env):
    """Twin: after the same timeout, a reply with no text is not proof the lane is up; it stays down."""
    runner, _ = env
    lane = backends.offload_lane("copilot")
    assert offload_lane.available("copilot", lane) is True
    runner.ask_exc = subprocess.TimeoutExpired(CMD, 180)
    offload_lane.ask(lane, "p", name="copilot")
    runner.ask_exc = None
    runner.ask_out = "  \n"
    assert offload_lane.ask(lane, "p", name="copilot")["why"] == "command lane returned no text"
    assert offload_lane.available("copilot", lane) is False
    assert len(runner.healths()) == 1


def test_mark_up_does_not_wait_for_an_in_flight_probe(env):
    """available() holds the lane's lock while it probes; a reply arriving meanwhile records the lane up at once
    instead of blocking the asking thread behind the probe."""
    import threading

    runner, _ = env
    lane = backends.offload_lane("copilot")
    probing = offload_lane._lock_for("copilot")
    probing.acquire()                       # a health probe is in flight
    try:
        out = {}
        t = threading.Thread(target=lambda: out.update(r=offload_lane.ask(lane, "p", name="copilot")))
        t.start()
        t.join(5.0)
        assert t.is_alive() is False
        assert out["r"] == {"ok": True, "text": "hello", "why": ""}
        assert offload_lane._CACHE["copilot"][1] is True
    finally:
        probing.release()
    assert offload_lane.available("copilot", lane) is True
    assert runner.healths() == []


def test_mark_down_does_not_wait_for_an_in_flight_probe(env):
    """Twin: a timeout during the same in-flight probe records the lane down at once."""
    import threading

    runner, _ = env
    lane = backends.offload_lane("copilot")
    runner.ask_exc = subprocess.TimeoutExpired(CMD, 180)
    probing = offload_lane._lock_for("copilot")
    probing.acquire()
    try:
        t = threading.Thread(target=lambda: offload_lane.ask(lane, "p", name="copilot"))
        t.start()
        t.join(5.0)
        assert t.is_alive() is False
        assert offload_lane._CACHE["copilot"][1] is False
    finally:
        probing.release()
    assert offload_lane.available("copilot", lane) is False
    assert runner.healths() == []


def _blocked_probe(monkeypatch, rc, clock=None, advance=0.0):
    """A health probe that starts, waits until released, then exits ``rc``; ask calls are unused here.

    With ``advance`` the fake clock moves forward as a real one would: once after the probe starts (before it
    signals ``started``, so a mark made meanwhile is stamped later than the probe's start) and once more before it
    returns (so a stamp taken after the probe is later than the mark)."""
    import threading

    started, release = threading.Event(), threading.Event()

    def run(cmd, input, timeout, env):
        if clock is not None:
            clock.t += advance
        started.set()
        release.wait(5.0)
        if clock is not None:
            clock.t += advance
        return rc, ""

    monkeypatch.setattr(offload_lane, "_run", run)
    return started, release


@pytest.mark.parametrize("advance", [1.0, 0.0], ids=["clock-advances", "frozen-tie"])
@pytest.mark.parametrize("mark, probe_rc, expected", [
    ("up", 1, True),      # a reply arrived while a probe that will fail was in flight
    ("down", 0, False),   # twin: a timeout arrived while a probe that will pass was in flight
])
def test_a_mark_made_during_a_probe_wins_over_the_probe(env, monkeypatch, mark, probe_rc, expected, advance):
    """The probe started before the mark, so its result is older news: it must not overwrite the mark.

    clock-advances: probe starts at 1000, mark at 1001, probe returns at 1002 -- only a start stamp taken before
    the probe tells the mark is newer. frozen-tie: every stamp is 1000 (a coarse clock); the mark still wins."""
    import threading

    _, clock = env
    lane = backends.offload_lane("copilot")
    started, release = _blocked_probe(monkeypatch, probe_rc, clock, advance)
    out = {}
    t = threading.Thread(target=lambda: out.update(ok=offload_lane.available("copilot", lane)))
    t.start()
    assert started.wait(5.0)
    (offload_lane.mark_up if mark == "up" else offload_lane.mark_down)("copilot")
    assert offload_lane._CACHE["copilot"] == (1000.0 + advance, expected)
    release.set()
    t.join(5.0)
    assert out["ok"] is expected
    assert offload_lane._CACHE["copilot"] == (1000.0 + advance, expected)
    assert offload_lane.available("copilot", lane) is expected


def test_a_mark_in_the_check_then_store_window_is_not_overwritten(env, monkeypatch):
    """After the probe, available() checks for a newer mark and then stores its own result. A mark_up that lands
    between the check and the store (here: from the store's own _clock() call) must survive. The fake clock fires
    the mark from another thread on that call; with the cache lock it waits for the store and then lands."""
    import threading

    runner, _ = env
    runner.health = 1                                       # the probe says down
    lane = backends.offload_lane("copilot")
    times = iter([1000.0, 1002.0, 1003.0])                 # t0, the probe's store stamp, the mark's stamp
    marker = {}

    def clock():
        now = next(times)
        if now == 1002.0:                                  # available() is between its check and its store
            marker["t"] = threading.Thread(target=offload_lane.mark_up, args=("copilot",))
            marker["t"].start()
            marker["t"].join(0.5)                          # unlocked: the mark lands now, inside the window
        return now

    monkeypatch.setattr(offload_lane, "_clock", clock)
    assert offload_lane.available("copilot", lane) is False
    marker["t"].join(5.0)
    assert marker["t"].is_alive() is False
    assert offload_lane._CACHE["copilot"] == (1003.0, True)


def test_marks_do_not_wait_on_the_cache_lock_during_a_probe(env, monkeypatch):
    """Twin of the window test: while a probe runs (no cache lock held), a mark lands at once."""
    import threading

    _, clock = env
    lane = backends.offload_lane("copilot")
    started, release = _blocked_probe(monkeypatch, 1, clock, 1.0)
    t = threading.Thread(target=lambda: offload_lane.available("copilot", lane))
    t.start()
    assert started.wait(5.0)
    m = threading.Thread(target=offload_lane.mark_up, args=("copilot",))
    m.start()
    m.join(5.0)
    assert m.is_alive() is False
    assert offload_lane._CACHE["copilot"] == (1001.0, True)
    release.set()
    t.join(5.0)


@pytest.mark.parametrize("probe_rc, expected", [(1, False), (0, True)])
def test_a_probe_with_no_mark_during_it_is_stored(env, monkeypatch, probe_rc, expected):
    """Twin: same blocked probe, nobody marks the lane meanwhile -> the probe's own result is cached."""
    import threading

    lane = backends.offload_lane("copilot")
    started, release = _blocked_probe(monkeypatch, probe_rc)
    out = {}
    t = threading.Thread(target=lambda: out.update(ok=offload_lane.available("copilot", lane)))
    t.start()
    assert started.wait(5.0)
    release.set()
    t.join(5.0)
    assert out["ok"] is expected
    assert offload_lane._CACHE["copilot"][1] is expected
