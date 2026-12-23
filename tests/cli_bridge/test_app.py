"""The app (with the real CliRunner, argv builder and parsers) is the unit; only
the process boundary is replaced, by a recording fake that replays real CLI
captures from fixtures/."""
import asyncio
import json
import os
import threading
from pathlib import Path

import httpx
import pytest

from cli_bridge.app import create_app
from cli_bridge.config import BridgeConfig, ConfigError
from cli_bridge.runners import (
    CLAUDE_SYSTEM_PROMPT,
    CliRunner,
    ProcResult,
    _unwrap_npm_shim,
    flatten_messages,
)

FIX = Path(__file__).parent / "fixtures"
KEY = "test-bridge-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
STDOUT = {
    "codex": (FIX / "codex_exec.jsonl").read_text(encoding="utf-8"),
    "copilot": (FIX / "copilot_p.jsonl").read_text(encoding="utf-8"),
    "claude": (FIX / "claude_p.json").read_text(encoding="utf-8"),
}
BINS = {"cli-codex": "/opt/bin/codex", "cli-copilot": "/opt/bin/copilot", "cli-claude": "/opt/bin/claude"}
PONG = {"role": "user", "content": "Reply with the word PONG"}


class RecordingExec:
    """Stands in for run_subprocess: records each call, replays a capture."""

    def __init__(self, gate=None, result=None):
        self.calls = []
        self.gate = gate  # callable run inside the call, to hold it open
        self.result = result  # ProcResult to return instead of the capture

    def __call__(self, argv, stdin, cwd, env, timeout):
        self.calls.append({"argv": list(argv), "stdin": stdin, "cwd": cwd, "env": dict(env), "timeout": timeout, "cwd_existed": os.path.isdir(cwd)})
        if self.gate:
            self.gate()
        if self.result is not None:
            return self.result
        name = Path(argv[0]).name
        return ProcResult(0, STDOUT[name], "")


def _config(tmp_path, **kw):
    base = dict(api_key=KEY, workdir=str(tmp_path / "runtime"), binaries=BINS)
    base.update(kw)
    return BridgeConfig(**base)


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bridge")


def _run(coro):
    return asyncio.run(coro)


def _post(app, body, headers=AUTH):
    async def go():
        async with _client(app) as c:
            return await c.post("/v1/chat/completions", json=body, headers=headers)

    return _run(go())


def _make(tmp_path, gate=None, base_env=None, **kw):
    fake = RecordingExec(gate)
    cfg = _config(tmp_path, **kw)
    runner = CliRunner(cfg, exec_fn=fake, which=lambda name: None, base_env=base_env or {"PATH": "/usr/bin"})
    return create_app(cfg, runner), fake


# ---------------------------------------------------------------- tools


def test_tools_present_is_400_tools_unsupported_and_cli_not_run(tmp_path):
    app, fake = _make(tmp_path)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = _post(app, {"model": "cli-codex", "messages": [PONG], "tools": tools})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "tools_unsupported"
    assert fake.calls == []


def test_functions_present_is_400_tools_unsupported(tmp_path):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "cli-codex", "messages": [PONG], "functions": [{"name": "f"}]})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "tools_unsupported")
    assert fake.calls == []


def test_without_tools_is_200_with_cli_content(tmp_path):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "cli-codex", "messages": [PONG], "tools": []})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "cli-codex"
    assert body["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "PONG"}, "finish_reason": "stop"}]
    assert body["usage"] == {"prompt_tokens": 14729, "completion_tokens": 6, "total_tokens": 14735}
    assert len(fake.calls) == 1


# ---------------------------------------------------------------- auth


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}])
def test_bad_bearer_is_401_and_cli_not_run(tmp_path, headers):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "cli-claude", "messages": [PONG]}, headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"
    assert fake.calls == []


def test_good_bearer_is_200(tmp_path):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "cli-claude", "messages": [PONG]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "PONG"
    assert r.json()["usage"] == {"prompt_tokens": 11538, "completion_tokens": 5, "total_tokens": 11543}


def test_models_requires_auth_and_lists_exactly_three(tmp_path):
    app, _ = _make(tmp_path)

    async def go():
        async with _client(app) as c:
            return await c.get("/v1/models"), await c.get("/v1/models", headers=AUTH)

    bad, good = _run(go())
    assert bad.status_code == 401
    assert good.status_code == 200
    assert [m["id"] for m in good.json()["data"]] == ["cli-codex", "cli-copilot", "cli-claude"]


def test_missing_api_key_refuses_to_configure():
    with pytest.raises(ConfigError, match="CLI_BRIDGE_API_KEY is not set"):
        BridgeConfig.from_env({})
    assert BridgeConfig.from_env({"CLI_BRIDGE_API_KEY": "k"}).port == 4020


# ---------------------------------------------------------------- stream


def test_stream_is_one_content_chunk_then_done(tmp_path):
    app, _ = _make(tmp_path)
    r = _post(app, {"model": "cli-claude", "messages": [PONG], "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [line[len("data: "):] for line in r.text.split("\n\n") if line]
    assert len(events) == 2
    assert events[1] == "[DONE]"
    chunk = json.loads(events[0])
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"] == [{"index": 0, "delta": {"role": "assistant", "content": "PONG"}, "finish_reason": "stop"}]


def test_no_stream_is_single_json_body(tmp_path):
    app, _ = _make(tmp_path)
    r = _post(app, {"model": "cli-claude", "messages": [PONG], "stream": False})
    assert r.headers["content-type"] == "application/json"
    assert r.json()["choices"][0]["message"]["content"] == "PONG"


# ---------------------------------------------------------------- concurrency


def test_over_cap_waits_then_429(tmp_path):
    started, release = threading.Event(), threading.Event()

    def gate():
        started.set()
        assert release.wait(10)

    app, fake = _make(tmp_path, gate=gate, max_inflight={"cli-codex": 1, "cli-copilot": 2, "cli-claude": 2}, queue_timeout_s=0.2)
    body = {"model": "cli-codex", "messages": [PONG]}

    async def go():
        async with _client(app) as c:
            first = asyncio.create_task(c.post("/v1/chat/completions", json=body, headers=AUTH))
            assert await asyncio.to_thread(started.wait, 10)
            second = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            release.set()
            return await first, second

    first, second = _run(go())
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "queue_timeout"
    assert first.status_code == 200
    assert len(fake.calls) == 1


def test_under_cap_both_run_concurrently_200(tmp_path):
    both = threading.Barrier(2, timeout=10)  # only passes if two calls are in flight together
    app, fake = _make(tmp_path, gate=both.wait, max_inflight={"cli-codex": 2, "cli-copilot": 2, "cli-claude": 2}, queue_timeout_s=0.2)
    body = {"model": "cli-codex", "messages": [PONG]}

    async def go():
        async with _client(app) as c:
            return await asyncio.gather(*(c.post("/v1/chat/completions", json=body, headers=AUTH) for _ in range(2)))

    a, b = _run(go())
    assert (a.status_code, b.status_code) == (200, 200)
    assert len(fake.calls) == 2


# ---------------------------------------------------------------- availability


def test_copilot_quota_capture_is_503_with_cli_message(tmp_path):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "cli-copilot", "messages": [PONG]})
    assert r.status_code == 503
    assert r.json()["error"] == {
        "message": "You have exceeded your monthly quota (Request ID: 247ce3c0-103b-4b95-b569-1d7b4f719816)",
        "type": "service_unavailable",
        "code": "cli_unavailable",
    }
    assert len(fake.calls) == 1


NO_MODEL_STDOUT = (FIX / "copilot_p_no_model.jsonl").read_text(encoding="utf-8")


def _copilot_with(tmp_path, result):
    fake = RecordingExec(result=result)
    cfg = _config(tmp_path)
    app = create_app(cfg, CliRunner(cfg, exec_fn=fake, which=lambda name: None, base_env={}))
    return _post(app, {"model": "cli-copilot", "messages": [PONG]})


def test_copilot_no_model_capture_exit1_is_503_with_stderr_message(tmp_path):
    stderr = (FIX / "copilot_p_no_model.stderr").read_text(encoding="utf-8")
    r = _copilot_with(tmp_path, ProcResult(1, NO_MODEL_STDOUT, stderr))
    assert r.status_code == 503
    assert r.json()["error"]["message"] == "Error: No supported model available"


def test_copilot_no_message_other_stderr_is_502_cli_error(tmp_path, caplog):
    stderr = "Error: segfault in renderer at C:\\Users\\someone\\x.js\n"
    with caplog.at_level("WARNING", logger="cli_bridge"):
        r = _copilot_with(tmp_path, ProcResult(1, NO_MODEL_STDOUT, stderr))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "cli_error"
    # the stderr tail stays in the server log, out of the HTTP answer
    assert r.json()["error"]["message"] == "copilot: no assistant.message (exitCode=1) (exit 1)"
    assert [rec.getMessage() for rec in caplog.records] == [
        "cli-copilot failed: copilot: no assistant.message (exitCode=1) (exit 1); "
        "stderr tail: 'Error: segfault in renderer at C:\\\\Users\\\\someone\\\\x.js'"
    ]


def test_missing_binary_is_503_cli_unavailable(tmp_path):
    fake = RecordingExec()
    cfg = _config(tmp_path, binaries={"cli-codex": None, "cli-copilot": None, "cli-claude": None})
    app = create_app(cfg, CliRunner(cfg, exec_fn=fake, which=lambda name: None, base_env={}))
    r = _post(app, {"model": "cli-codex", "messages": [PONG]})
    assert r.status_code == 503
    assert r.json()["error"]["message"] == "codex binary not found on PATH (set CLI_BRIDGE_CODEX_BIN)"
    assert fake.calls == []


def test_unknown_model_is_404(tmp_path):
    app, fake = _make(tmp_path)
    r = _post(app, {"model": "medium-tier", "messages": [PONG]})
    assert (r.status_code, r.json()["error"]["code"]) == (404, "model_not_found")
    assert fake.calls == []


# ---------------------------------------------------------------- runner argv / isolation


def test_codex_argv_exact_and_prompt_on_stdin(tmp_path):
    app, fake = _make(tmp_path)
    _post(app, {"model": "cli-codex", "messages": [{"role": "system", "content": "Be terse."}, PONG]})
    call = fake.calls[0]
    d = call["cwd"]
    assert call["argv"] == [
        "/opt/bin/codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "-c", "project_doc_max_bytes=0",
        "--disable", "plugins", "--disable", "apps", "--disable", "shell_tool", "--disable", "unified_exec",
        "--disable", "code_mode_host", "--disable", "view_image", "--disable", "browser_use",
        "--disable", "computer_use", "--disable", "in_app_browser", "--disable", "image_generation",
        "--disable", "multi_agent", "--disable", "goals", "-c", 'web_search="disabled"',
        "-s", "read-only", "-C", d, "-o", os.path.join(d, "last.txt"), "-",
    ]
    assert call["stdin"] == "Be terse.\n\n[user]: Reply with the word PONG"
    assert call["timeout"] == 600.0
    # never pinned: with "never" a surviving tool would run without asking
    assert not any("approval_policy" in a for a in call["argv"])


def test_copilot_argv_exact_prompt_in_argv(tmp_path):
    app, fake = _make(tmp_path)
    _post(app, {"model": "cli-copilot", "messages": [PONG]})
    call = fake.calls[0]
    assert call["argv"] == [
        "/opt/bin/copilot", "-p", "[user]: Reply with the word PONG", "--output-format", "json", "-s",
        "--no-ask-user", "--stream", "off", "--no-custom-instructions", "--disable-builtin-mcps",
        "--no-color", "--max-ai-credits", "30", "-C", call["cwd"],
    ]
    assert call["stdin"] is None
    assert not any(a.startswith("--allow") for a in call["argv"])


CLAUDE_TAIL = [
    "--output-format", "json", "--no-session-persistence", "--setting-sources", "",
    "--system-prompt", CLAUDE_SYSTEM_PROMPT, "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
    "--tools", "", "--disallowedTools", "*", "--max-budget-usd", "0.50",
]


def test_claude_argv_without_api_key_has_no_bare(tmp_path):
    app, fake = _make(tmp_path, base_env={"PATH": "/usr/bin", "CLI_BRIDGE_API_KEY": KEY})
    _post(app, {"model": "cli-claude", "messages": [PONG]})
    call = fake.calls[0]
    assert call["argv"] == ["/opt/bin/claude", "-p"] + CLAUDE_TAIL
    assert "ANTHROPIC_API_KEY" not in call["env"]
    assert call["env"] == {"PATH": "/usr/bin", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def test_claude_argv_with_api_key_adds_bare_and_env(tmp_path):
    app, fake = _make(tmp_path, claude_api_key="sk-test-console", base_env={"PATH": "/usr/bin", "CLI_BRIDGE_CLAUDE_API_KEY": "sk-test-console"})
    _post(app, {"model": "cli-claude", "messages": [PONG]})
    call = fake.calls[0]
    assert call["argv"] == ["/opt/bin/claude", "-p", "--bare"] + CLAUDE_TAIL
    assert call["env"] == {"PATH": "/usr/bin", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "ANTHROPIC_API_KEY": "sk-test-console"}


def test_fresh_temp_cwd_per_call_deleted_afterwards(tmp_path):
    app, fake = _make(tmp_path)
    _post(app, {"model": "cli-claude", "messages": [PONG]})
    _post(app, {"model": "cli-claude", "messages": [PONG]})
    cwds = [c["cwd"] for c in fake.calls]
    assert [c["cwd_existed"] for c in fake.calls] == [True, True]
    assert cwds[0] != cwds[1]
    assert [Path(c).parent for c in cwds] == [tmp_path / "runtime"] * 2
    assert [os.path.exists(c) for c in cwds] == [False, False]


def test_flatten_system_first_then_role_turns():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "S"},
        {"role": "assistant", "content": [{"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}]},
    ]
    assert flatten_messages(msgs) == "S\n\n[user]: hi\n\n[assistant]: a1\na2"


def test_image_content_is_400_unsupported_content(tmp_path):
    app, fake = _make(tmp_path)
    msg = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}
    r = _post(app, {"model": "cli-claude", "messages": [msg]})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "unsupported_content")
    assert fake.calls == []


def test_npm_shim_unwrapped_to_node_and_script(tmp_path):
    js = tmp_path / "node_modules" / "@github" / "copilot" / "npm-loader.js"
    js.parent.mkdir(parents=True)
    js.write_text("//", encoding="utf-8")
    (tmp_path / "node.exe").write_text("", encoding="utf-8")
    shim = tmp_path / "copilot.cmd"
    shim.write_text('endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\\node_modules\\@github\\copilot\\npm-loader.js" %*\r\n', encoding="utf-8")
    assert _unwrap_npm_shim(str(shim), lambda n: None) == [str(tmp_path / "node.exe"), str(js)]
    shim.write_text("@ECHO off\r\nnode something %*\r\n", encoding="utf-8")
    assert _unwrap_npm_shim(str(shim), lambda n: None) is None
