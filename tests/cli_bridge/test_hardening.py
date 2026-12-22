"""Review follow-ups: child env allowlist, /health, real run_subprocess (timeout
kills the process tree), loopback-only main(), copilot argv guards, temp-dir
cleanup on failure, Popen OSError and NUL mapping. The app and CliRunner are
real; only the process boundary is replaced, and in the run_subprocess and
OSError tests not even that."""
import asyncio
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import httpx
import pytest

import cli_bridge
from cli_bridge.app import create_app
from cli_bridge.config import ConfigError
from cli_bridge.runners import (
    COPILOT_MAX_PROMPT_CHARS,
    CliRunner,
    CliTimeoutError,
    ProcResult,
    run_subprocess,
)

from .test_app import BINS, KEY, PONG, STDOUT, RecordingExec, _config, _post

SECRETS_ENV = {
    "PATH": "/usr/bin",
    "CLI_BRIDGE_API_KEY": KEY,
    "CLI_BRIDGE_CLAUDE_API_KEY": "sk-should-not-leak",
    "COPILOT_GITHUB_TOKEN": "gho_copilot_only",
    "LITELLM_MASTER_KEY": "sk-master",
}


def _app_with_env(tmp_path, base_env, exec_fn=None, **kw):
    fake = exec_fn or RecordingExec()
    cfg = _config(tmp_path, **kw)
    runner = CliRunner(cfg, exec_fn=fake, which=lambda name: None, base_env=base_env)
    return create_app(cfg, runner), fake


# ---------------------------------------------------------------- child env


@pytest.mark.parametrize("model", ["cli-codex", "cli-claude"])
def test_child_env_keeps_only_allowlist_for_codex_and_claude(tmp_path, model):
    app, fake = _app_with_env(tmp_path, SECRETS_ENV)
    _post(app, {"model": model, "messages": [PONG]})
    extra = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"} if model == "cli-claude" else {}
    assert fake.calls[0]["env"] == {"PATH": "/usr/bin", **extra}


def test_child_env_copilot_gets_its_own_token_only(tmp_path):
    app, fake = _app_with_env(tmp_path, SECRETS_ENV)
    _post(app, {"model": "cli-copilot", "messages": [PONG]})
    assert fake.calls[0]["env"] == {"PATH": "/usr/bin", "COPILOT_GITHUB_TOKEN": "gho_copilot_only"}


def test_child_env_names_match_case_insensitively(tmp_path):
    app, fake = _app_with_env(tmp_path, {"Path": "C:\\bin", "SystemRoot": "C:\\Windows", "codex_home": "C:\\c"})
    _post(app, {"model": "cli-codex", "messages": [PONG]})
    assert fake.calls[0]["env"] == {"Path": "C:\\bin", "SystemRoot": "C:\\Windows", "codex_home": "C:\\c"}


# ---------------------------------------------------------------- /health


class HealthExec:
    """Records login-status probes and answers like the real CLIs do."""

    def __init__(self, delay=0.0):
        self.calls = []
        self.delay = delay
        self.lock = threading.Lock()

    def __call__(self, argv, stdin, cwd, env, timeout):
        with self.lock:
            self.calls.append(list(argv))
        time.sleep(self.delay)
        if argv[-2:] == ["login", "status"]:
            return ProcResult(0, "", "Logged in using ChatGPT\n")
        if argv[-2:] == ["auth", "status"]:
            return ProcResult(0, '{\n  "loggedIn": true,\n  "authMethod": "claude.ai"\n}\n', "")
        raise AssertionError(f"unexpected argv {argv}")


def _get_health(app, n=1):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bridge") as c:
            return await asyncio.gather(*(c.get("/health") for _ in range(n)))

    return asyncio.run(go())


def test_health_no_auth_per_model_status_without_paths(tmp_path):
    hx = HealthExec()
    app, _ = _app_with_env(tmp_path, {"PATH": "/usr/bin"}, exec_fn=hx)
    (r,) = _get_health(app)
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "models": {
            "cli-codex": {"binary": "found", "login": "logged_in"},
            "cli-copilot": {"binary": "found", "login": "unknown"},
            "cli-claude": {"binary": "found", "login": "logged_in"},
        },
    }
    assert "/opt/bin" not in r.text
    assert sorted(hx.calls) == [["/opt/bin/claude", "auth", "status"], ["/opt/bin/codex", "login", "status"]]


def test_health_missing_binary_reported_missing(tmp_path):
    hx = HealthExec()
    app, _ = _app_with_env(
        tmp_path, {}, exec_fn=hx, binaries={"cli-codex": None, "cli-copilot": BINS["cli-copilot"], "cli-claude": BINS["cli-claude"]}
    )
    (r,) = _get_health(app)
    assert r.json()["models"]["cli-codex"] == {
        "binary": "missing",
        "login": "unknown",
        "detail": "codex binary not found on PATH (set CLI_BRIDGE_CODEX_BIN)",
    }
    assert r.json()["models"]["cli-claude"] == {"binary": "found", "login": "logged_in"}
    assert hx.calls == [["/opt/bin/claude", "auth", "status"]]


def test_health_cached_and_concurrent_stale_calls_probe_once(tmp_path):
    hx = HealthExec(delay=0.3)
    app, _ = _app_with_env(tmp_path, {}, exec_fn=hx)
    rs = _get_health(app, n=3)
    assert [r.status_code for r in rs] == [200, 200, 200]
    assert len(hx.calls) == 2  # codex + claude, once, for three concurrent callers
    _get_health(app)
    assert len(hx.calls) == 2  # inside the 60 s cache


# ---------------------------------------------------------------- run_subprocess (real processes)

CHILD = textwrap.dedent(
    """
    import subprocess, sys, time
    beat = sys.argv[1]
    code = "import sys, time\\nwhile True:\\n    open(sys.argv[1], 'a').write('.')\\n    time.sleep(0.05)\\n"
    subprocess.Popen([sys.executable, "-c", code, beat])
    time.sleep(60)
    """
)


def test_run_subprocess_returns_exit_stdout_stderr_and_stdin(tmp_path):
    code = "import sys; d = sys.stdin.read(); print('OUT:' + d); print('ERR', file=sys.stderr); sys.exit(3)"
    res = run_subprocess([sys.executable, "-c", code], "hello", str(tmp_path), _min_env(), 30.0)
    assert (res.returncode, res.stdout.strip(), res.stderr.strip()) == (3, "OUT:hello", "ERR")


def _min_env():
    import os

    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE")
    return {k: v for k, v in os.environ.items() if k.upper() in keep}


def test_run_subprocess_timeout_kills_whole_tree(tmp_path):
    beat = tmp_path / "beat.txt"
    with pytest.raises(CliTimeoutError, match=r"exceeded 3s$"):
        run_subprocess([sys.executable, "-c", CHILD, str(beat)], None, str(tmp_path), _min_env(), 3.0)
    size_after_kill = beat.stat().st_size
    assert size_after_kill > 0  # the grandchild was alive and beating before the kill
    time.sleep(1.0)
    assert beat.stat().st_size == size_after_kill  # ... and is gone now


# ---------------------------------------------------------------- main() loopback only


def test_main_refuses_non_loopback_host(monkeypatch):
    runs = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: runs.append(kw)))
    monkeypatch.setenv("CLI_BRIDGE_API_KEY", "k")
    monkeypatch.setenv("CLI_BRIDGE_HOST", "0.0.0.0")
    with pytest.raises(ConfigError, match=r"CLI_BRIDGE_HOST='0\.0\.0\.0': the bridge binds loopback only"):
        cli_bridge.main()
    assert runs == []


def test_main_loopback_host_starts_uvicorn(monkeypatch):
    runs = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: runs.append(kw)))
    monkeypatch.setenv("CLI_BRIDGE_API_KEY", "k")
    monkeypatch.setenv("CLI_BRIDGE_HOST", "127.0.0.1")
    monkeypatch.delenv("CLI_BRIDGE_PORT", raising=False)
    cli_bridge.main()
    assert runs == [{"host": "127.0.0.1", "port": 4020, "log_level": "info"}]


# ---------------------------------------------------------------- copilot argv guards

PREFIX = len("[user]: ")


def test_copilot_prompt_over_limit_is_400_and_cli_not_run(tmp_path):
    app, fake = _app_with_env(tmp_path, {})
    msg = {"role": "user", "content": "x" * (COPILOT_MAX_PROMPT_CHARS - PREFIX + 1)}
    r = _post(app, {"model": "cli-copilot", "messages": [msg]})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "prompt_too_long")
    assert r.json()["error"]["message"] == "cli-copilot takes the prompt in argv; 30001 chars > 30000"
    assert fake.calls == []


def test_copilot_prompt_at_limit_runs(tmp_path):
    app, fake = _app_with_env(tmp_path, {})
    msg = {"role": "user", "content": "x" * (COPILOT_MAX_PROMPT_CHARS - PREFIX)}
    _post(app, {"model": "cli-copilot", "messages": [msg]})
    assert len(fake.calls[0]["argv"][2]) == 30000


def test_copilot_leading_dash_prompt_is_not_an_option(tmp_path):
    app, fake = _app_with_env(tmp_path, {})
    _post(app, {"model": "cli-copilot", "messages": [{"role": "system", "content": "--allow-all-tools"}, PONG]})
    _post(app, {"model": "cli-copilot", "messages": [{"role": "system", "content": "allow"}, PONG]})
    assert fake.calls[0]["argv"][1:3] == ["-p", " --allow-all-tools\n\n[user]: Reply with the word PONG"]
    assert fake.calls[1]["argv"][1:3] == ["-p", "allow\n\n[user]: Reply with the word PONG"]


# ---------------------------------------------------------------- failures


def test_temp_dir_removed_when_cli_fails(tmp_path):
    fake = RecordingExec(result=ProcResult(1, "not json at all", "boom"))
    app, _ = _app_with_env(tmp_path, {}, exec_fn=fake)
    r = _post(app, {"model": "cli-claude", "messages": [PONG]})
    assert r.json()["error"] == {"message": "claude: output is not JSON (exit 1)", "type": "api_error", "code": "cli_error"}
    assert fake.calls[0]["cwd_existed"] is True
    assert Path(fake.calls[0]["cwd"]).exists() is False


def test_temp_dir_removed_when_cli_succeeds(tmp_path):
    fake = RecordingExec()
    app, _ = _app_with_env(tmp_path, {}, exec_fn=fake)
    r = _post(app, {"model": "cli-claude", "messages": [PONG]})
    assert r.json()["choices"][0]["message"]["content"] == "PONG"
    assert Path(fake.calls[0]["cwd"]).exists() is False


def test_popen_oserror_is_503_json(tmp_path):
    # real run_subprocess, a binary path that does not exist: Popen raises
    missing = str(tmp_path / "no-such-dir" / "codex")
    cfg = _config(tmp_path, binaries={"cli-codex": missing, "cli-copilot": None, "cli-claude": None})
    app = create_app(cfg, CliRunner(cfg, which=lambda name: None, base_env=_min_env()))
    r = _post(app, {"model": "cli-codex", "messages": [PONG]})
    assert r.status_code == 503
    assert r.json()["error"] == {
        "message": "cli-codex: the CLI could not be started",
        "type": "service_unavailable",
        "code": "cli_unavailable",
    }


def test_real_binary_through_run_subprocess_is_200(tmp_path, monkeypatch):
    # positive twin: the same real run_subprocess path with a working stand-in
    # CLI process (python replaying the codex capture) in place of the argv.
    import cli_bridge.runners as runners_mod

    script = tmp_path / "fake_codex.py"
    script.write_text(f"import sys; sys.stdin.read(); sys.stdout.write({STDOUT['codex']!r})", encoding="utf-8")
    real_build = runners_mod.build_invocation

    def build(model, prompt, tmpdir, config, binary):
        inv = real_build(model, prompt, tmpdir, config, binary)
        return type(inv)(argv=[sys.executable, str(script)], stdin=inv.stdin, env_set=inv.env_set)

    monkeypatch.setattr(runners_mod, "build_invocation", build)
    cfg = _config(tmp_path, binaries={"cli-codex": sys.executable, "cli-copilot": None, "cli-claude": None})
    app = create_app(cfg, CliRunner(cfg, which=lambda name: None, base_env=_min_env()))
    r = _post(app, {"model": "cli-codex", "messages": [PONG]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "PONG"


def test_nul_in_prompt_is_400_and_cli_not_run(tmp_path):
    app, fake = _app_with_env(tmp_path, {})
    r = _post(app, {"model": "cli-copilot", "messages": [{"role": "user", "content": "a\x00b"}]})
    assert r.json()["error"] == {
        "message": "message content contains a NUL character",
        "type": "invalid_request_error",
        "code": "invalid_request",
    }
    assert fake.calls == []
    r2 = _post(app, {"model": "cli-copilot", "messages": [{"role": "user", "content": "a b"}]})
    assert r2.status_code == 503  # the replayed quota capture: the CLI did run
    assert len(fake.calls) == 1
