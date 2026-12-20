"""Codex command offload lane (scripts/codex_offload_lane.py).

Unit tests replace only the codex process (``_run``) with a recording fake. The end-to-end tests run the
real script through ``offload_lane.ask`` with a fake ``codex`` executable, so the lane's argv, environment
filter and JSON unwrapping are exercised for real; no network, no real Codex.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_MCP_DIR = _HERE.parent
_SCRIPTS = _MCP_DIR.parent / "scripts"
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

# Loaded by path, not by putting scripts/ on sys.path: scripts/llm_local.py would shadow mcp/llm_local.py.
_spec = importlib.util.spec_from_file_location("codex_offload_lane", _SCRIPTS / "codex_offload_lane.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

import offload_lane

EXE = "codex-bin"


class _Codex:
    """Records each codex call; for `exec` writes `answer` to the -o file like the real CLI."""

    def __init__(self, rc=0, answer="the answer", status_out="Logged in using ChatGPT", status_rc=0, err=""):
        self.calls = []
        self.rc, self.answer, self.err = rc, answer, err
        self.status_out, self.status_rc = status_out, status_rc
        self.workdirs = []

    def __call__(self, cmd, input, timeout):
        self.calls.append({"cmd": list(cmd), "input": input, "timeout": timeout})
        if cmd[1:3] == ["login", "status"]:
            return self.status_rc, self.status_out, ""
        out_file = cmd[cmd.index("-o") + 1]
        self.workdirs.append(cmd[cmd.index("-C") + 1])
        if self.answer is not None:
            Path(out_file).write_text(self.answer, encoding="utf-8")
        return self.rc, "progress noise on stdout", self.err


@pytest.fixture
def codex(monkeypatch):
    fake = _Codex()
    monkeypatch.setattr(C, "_run", fake)
    return fake


def _out(capsys):
    return json.loads(capsys.readouterr().out)


# --- argv ----------------------------------------------------------------------------------------------------------

def test_cloud_argv_is_ephemeral_read_only_and_reads_stdin():
    cmd, backend, model = C.build_exec_cmd(EXE, "W", "W/o.txt", local_only=False, no_loci=False, env={})
    assert cmd == [EXE, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                   "--color", "never", "-C", "W", "-o", "W/o.txt", "-"]
    assert (backend, model) == ("codex", None)


def test_cloud_model_from_env():
    cmd, backend, model = C.build_exec_cmd(EXE, "W", "o", local_only=False, no_loci=False,
                                           env={"OFFLOAD_CODEX_MODEL": "gpt-5.5-codex"})
    assert cmd[-3:] == ["-m", "gpt-5.5-codex", "-"]
    assert (backend, model) == ("codex", "gpt-5.5-codex")


def test_no_loci_drops_user_config_and_its_absence_keeps_it():
    with_flag, _, _ = C.build_exec_cmd(EXE, "W", "o", local_only=False, no_loci=True, env={})
    without, _, _ = C.build_exec_cmd(EXE, "W", "o", local_only=False, no_loci=False, env={})
    assert "--ignore-user-config" in with_flag
    assert "--ignore-user-config" not in without


def test_local_only_runs_oss_with_configured_model():
    cmd, backend, model = C.build_exec_cmd(EXE, "W", "o", local_only=True, no_loci=False,
                                           env={"OFFLOAD_CODEX_OSS_MODEL": "qwen3-coder:30b"})
    assert cmd[-6:] == ["--oss", "--local-provider", "ollama", "-m", "qwen3-coder:30b", "-"]
    assert (backend, model) == ("codex-oss-ollama", "qwen3-coder:30b")


def test_local_only_without_model_is_refused():
    cmd, why, model = C.build_exec_cmd(EXE, "W", "o", local_only=True, no_loci=False, env={})
    assert cmd is None
    assert why == "--local-only needs OFFLOAD_CODEX_OSS_MODEL (refusing to send the prompt to the cloud)"
    assert model is None


def test_local_only_rejects_unknown_provider_and_accepts_lmstudio():
    bad, why, _ = C.build_exec_cmd(EXE, "W", "o", local_only=True, no_loci=False,
                                   env={"OFFLOAD_CODEX_OSS_MODEL": "m", "OFFLOAD_CODEX_OSS_PROVIDER": "openai"})
    good, backend, _ = C.build_exec_cmd(EXE, "W", "o", local_only=True, no_loci=False,
                                        env={"OFFLOAD_CODEX_OSS_MODEL": "m", "OFFLOAD_CODEX_OSS_PROVIDER": "lmstudio"})
    assert bad is None and why == "OFFLOAD_CODEX_OSS_PROVIDER must be one of ollama, lmstudio"
    assert good[-5:-1] == ["--local-provider", "lmstudio", "-m", "m"] and backend == "codex-oss-lmstudio"


# --- ask -----------------------------------------------------------------------------------------------------------

def test_ask_returns_final_message_and_removes_workdir(codex, capsys):
    rc = C.ask("explain X", local_only=False, no_loci=True, env={"OFFLOAD_CODEX_BIN": EXE})
    assert rc == 0
    assert _out(capsys) == {"answer": "the answer", "backend": "codex", "model": None}
    assert len(codex.calls) == 1
    call = codex.calls[0]
    assert call["input"] == "explain X"
    assert call["timeout"] is None
    assert call["cmd"][:2] == [EXE, "exec"] and "--ignore-user-config" in call["cmd"]
    assert not os.path.exists(codex.workdirs[0])


def test_ask_local_only_without_model_never_runs_codex(codex, capsys):
    rc = C.ask("explain X", local_only=True, no_loci=False, env={"OFFLOAD_CODEX_BIN": EXE})
    assert rc == 2
    assert _out(capsys) == {"error": "--local-only needs OFFLOAD_CODEX_OSS_MODEL (refusing to send the prompt to the cloud)"}
    assert codex.calls == []


def test_ask_local_only_with_model_runs_oss(codex, capsys):
    rc = C.ask("explain X", local_only=True, no_loci=False,
               env={"OFFLOAD_CODEX_BIN": EXE, "OFFLOAD_CODEX_OSS_MODEL": "qwen3-coder:30b"})
    assert rc == 0
    assert _out(capsys) == {"answer": "the answer", "backend": "codex-oss-ollama", "model": "qwen3-coder:30b"}
    assert "--oss" in codex.calls[0]["cmd"]


def test_ask_nonzero_exit_is_an_error_with_stderr_tail(codex, capsys):
    codex.rc, codex.err = 1, "boom:\n  rate limited\n"
    rc = C.ask("q", local_only=False, no_loci=False, env={"OFFLOAD_CODEX_BIN": EXE})
    assert rc == 1
    assert _out(capsys) == {"error": "codex exec exited 1: boom: rate limited"}


def test_ask_without_final_message_is_an_error(codex, capsys):
    codex.answer = "   \n"
    rc = C.ask("q", local_only=False, no_loci=False, env={"OFFLOAD_CODEX_BIN": EXE})
    assert rc == 1
    assert _out(capsys) == {"error": "codex exec wrote no final message"}


def test_ask_empty_prompt_never_runs_codex(codex, capsys):
    rc = C.ask("  \n", local_only=False, no_loci=False, env={"OFFLOAD_CODEX_BIN": EXE})
    assert rc == 2
    assert _out(capsys) == {"error": "empty prompt"}
    assert codex.calls == []


# --- health --------------------------------------------------------------------------------------------------------

def test_health_signed_in(codex, capsys):
    assert C.health({"OFFLOAD_CODEX_BIN": EXE}) == 0
    assert _out(capsys) == {"ok": True, "signed_in": True, "local_model": False}
    assert codex.calls[0]["cmd"] == [EXE, "login", "status"]


def test_health_not_signed_in_fails(codex, capsys):
    codex.status_rc, codex.status_out = 1, "Not logged in"
    assert C.health({"OFFLOAD_CODEX_BIN": EXE}) == 4
    assert _out(capsys) == {"error": "codex is not signed in and OFFLOAD_CODEX_OSS_MODEL is unset"}


def test_health_not_signed_in_but_local_model_passes(codex, capsys):
    codex.status_rc, codex.status_out = 1, "Not logged in"
    assert C.health({"OFFLOAD_CODEX_BIN": EXE, "OFFLOAD_CODEX_OSS_MODEL": "m"}) == 0
    assert _out(capsys) == {"ok": True, "signed_in": False, "local_model": True}


# --- end to end through offload_lane with a fake codex executable --------------------------------------------------

_FAKE_CODEX = r'''
import json, sys
args = sys.argv[1:]
if args[:2] == ["login", "status"]:
    print("Logged in using ChatGPT"); sys.exit(0)
prompt = sys.stdin.read()
with open(args[args.index("-o") + 1], "w", encoding="utf-8") as f:
    f.write("ECHO:" + prompt.strip())
with open(sys.argv[0] + ".argv.json", "w", encoding="utf-8") as f:
    json.dump(args, f)
'''


@pytest.fixture
def fake_codex_bin(tmp_path):
    py = tmp_path / "fake_codex.py"
    py.write_text(_FAKE_CODEX, encoding="utf-8")
    if sys.platform == "win32":
        exe = tmp_path / "fake_codex.cmd"
        exe.write_text(f'@"{sys.executable}" "{py}" %*\r\n', encoding="utf-8")
    else:
        exe = tmp_path / "fake_codex"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
    return exe, py


def _lane(allow_cloud):
    return {"command": [sys.executable, str(_SCRIPTS / "codex_offload_lane.py")], "allow_cloud": allow_cloud,
            "health_timeout_s": 60.0, "timeout_s": 60.0, "cache_ttl_s": 60.0, "max_chars": 20000,
            "ask_args": ["--no-loci"], "env_passthrough": []}


def test_lane_end_to_end_cloud_answer(fake_codex_bin, monkeypatch):
    exe, py = fake_codex_bin
    monkeypatch.setenv("OFFLOAD_CODEX_BIN", str(exe))
    monkeypatch.delenv("OFFLOAD_CODEX_OSS_MODEL", raising=False)
    offload_lane.reset_cache()
    assert offload_lane.available("codex-e2e", _lane(True)) is True
    got = offload_lane.ask(_lane(True), "summarise the diff", name="codex-e2e")
    assert got == {"ok": True, "text": "ECHO:summarise the diff", "why": ""}
    argv = json.loads(Path(str(py) + ".argv.json").read_text(encoding="utf-8"))
    assert argv[:3] == ["exec", "--ephemeral", "--skip-git-repo-check"]
    assert "--ignore-user-config" in argv and "--oss" not in argv and argv[-1] == "-"


def test_lane_end_to_end_local_only_without_model_falls_back(fake_codex_bin, monkeypatch):
    exe, py = fake_codex_bin
    monkeypatch.setenv("OFFLOAD_CODEX_BIN", str(exe))
    monkeypatch.delenv("OFFLOAD_CODEX_OSS_MODEL", raising=False)
    offload_lane.reset_cache()
    got = offload_lane.ask(_lane(False), "summarise the diff", name="codex-e2e-local")
    assert got == {"ok": False, "text": "", "why": "command lane exited 2"}
    assert not Path(str(py) + ".argv.json").exists()
