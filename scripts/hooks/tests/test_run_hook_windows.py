"""scripts/hooks/run_hook_windows.py, run for real as a child process.

HOME / USERPROFILE point at a temp directory, so the wrapper reads the temp
backends.toml, and the "WSL home" is another temp directory holding a probe hook.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

WRAPPER = Path(__file__).resolve().parent.parent / "run_hook_windows.py"

PROBE = """\
import json, os, sys
keys = ("HOOK_RECALL_MIN_SCORE", "HERMES_PROFILE", "HERMES_HOME", "HERMES_SUBAGENT",
        "OLLAMA_BASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "LOCI_MEMORY_DIR", "HOOK_FLAG")
print(json.dumps({"marker": MARKER, "env": {k: os.environ.get(k) for k in keys},
                  "isolated": sys.flags.isolated, "stdin": sys.stdin.read()}))
sys.exit(3)
"""

TAIL = (" Do NOT rely on parametric memory for cross-file references, API names, field names, "
        "or import paths. Read the relevant files before using any name.]")
NO_HOME = ("[WARNING: memory grounding UNAVAILABLE this turn \u2014 no WSL home is configured "
           "(set LOCI_HOOK_WSL_HOME or [hooks] wsl_home in ~/.loci/backends.toml)." + TAIL)


def _wsl_home(root: Path, marker: str = "a") -> Path:
    hooks = root / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "probe.py").write_text(PROBE.replace("MARKER", repr(marker)), encoding="utf-8")
    return root


def _config(home: Path, text: str) -> None:
    (home / ".loci").mkdir(parents=True, exist_ok=True)
    (home / ".loci" / "backends.toml").write_text(text, encoding="utf-8")


def _run(home: Path, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    clean = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
    clean.update({"HOME": str(home), "USERPROFILE": str(home)})
    clean.update(env or {})
    return subprocess.run([sys.executable, "-I", str(WRAPPER), *args], env=clean, input="PAYLOAD",
                          capture_output=True, text=True, timeout=60)


def _warning(event: str, text: str) -> dict:
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


@pytest.mark.parametrize("extra,event", [((), "UserPromptSubmit"), (("subagent",), "SubagentStart")])
def test_no_wsl_home_warns_and_exits_zero(tmp_path, extra, event):
    proc = _run(tmp_path, "probe.py", *extra)
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == _warning(event, NO_HOME)


def test_the_script_runs_with_the_hooks_env_table(tmp_path):
    home, wsl = tmp_path / "home", _wsl_home(tmp_path / "wsl")
    _config(home, f"""
[hooks]
wsl_home = '{wsl}'
[hooks.env]
HOOK_RECALL_MIN_SCORE = "0.42"
HERMES_PROFILE = "someprofile"
HOOK_FLAG = false
[ollama]
url = "http://ollama.invalid:11434"
[qdrant]
url = "http://qdrant.invalid:6333"
api_key = "placeholder-key"
""")
    proc = _run(home, "probe.py")
    assert proc.returncode == 3  # the hook's own exit code
    assert json.loads(proc.stdout) == {
        "marker": "a",
        "isolated": 1,
        "stdin": "PAYLOAD",
        "env": {
            "HOOK_RECALL_MIN_SCORE": "0.42",
            "HERMES_PROFILE": "someprofile",
            "HERMES_HOME": os.path.join(str(wsl), ".hermes"),
            "HERMES_SUBAGENT": None,
            "OLLAMA_BASE_URL": "http://ollama.invalid:11434",
            "QDRANT_URL": "http://qdrant.invalid:6333",
            "QDRANT_API_KEY": "placeholder-key",
            "LOCI_MEMORY_DIR": str(home / ".loci" / "memory-sessions"),
            "HOOK_FLAG": "false",
        },
    }


def test_no_personal_value_is_set_without_the_hooks_env_table(tmp_path):
    home, wsl = tmp_path / "home", _wsl_home(tmp_path / "wsl")
    _config(home, f"[hooks]\nwsl_home = '{wsl}'\n")
    env = json.loads(_run(home, "probe.py").stdout)["env"]
    assert (env["HOOK_RECALL_MIN_SCORE"], env["HERMES_PROFILE"]) == (None, None)
    assert env["HERMES_HOME"] == os.path.join(str(wsl), ".hermes")


def test_the_environment_wins_over_the_config(tmp_path):
    home = tmp_path / "home"
    from_config = _wsl_home(tmp_path / "cfg", "config")
    from_env = _wsl_home(tmp_path / "env", "environment")
    _config(home, f"[hooks]\nwsl_home = '{from_config}'\n[hooks.env]\nHERMES_PROFILE = \"table\"\n")

    out = json.loads(_run(home, "probe.py", env={"LOCI_HOOK_WSL_HOME": str(from_env),
                                                 "HERMES_PROFILE": "shell"}).stdout)
    assert (out["marker"], out["env"]["HERMES_PROFILE"]) == ("environment", "shell")

    out = json.loads(_run(home, "probe.py").stdout)
    assert (out["marker"], out["env"]["HERMES_PROFILE"]) == ("config", "table")


def test_subagent_is_passed_to_the_script(tmp_path):
    wsl = _wsl_home(tmp_path / "wsl")
    env = {"LOCI_HOOK_WSL_HOME": str(wsl)}
    assert json.loads(_run(tmp_path, "probe.py", "subagent", env=env).stdout)["env"]["HERMES_SUBAGENT"] == "1"
    assert json.loads(_run(tmp_path, "probe.py", env=env).stdout)["env"]["HERMES_SUBAGENT"] is None


def test_an_unreachable_script_warns_and_exits_zero(tmp_path):
    wsl = _wsl_home(tmp_path / "wsl")
    proc = _run(tmp_path, "absent.py", env={"LOCI_HOOK_WSL_HOME": str(wsl)})
    script = os.path.join(str(wsl), ".claude", "hooks", "absent.py")
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == _warning(
        "UserPromptSubmit",
        "[WARNING: memory grounding UNAVAILABLE this turn \u2014 the hook script is unreachable at "
        + script + " (WSL share not mounted?)." + TAIL)
    assert proc.stderr.strip() == "run_hook: script unreachable, failing open: " + script


def test_a_corrupt_config_fails_open(tmp_path):
    _config(tmp_path, "[hooks\nwsl_home = ")
    proc = _run(tmp_path, "probe.py")
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == _warning("UserPromptSubmit", NO_HOME)


@pytest.mark.parametrize("args", [(), ("probe.py", "other"), ("probe.py", "subagent", "x")])
def test_bad_arguments_print_usage_and_run_nothing(tmp_path, args):
    proc = _run(tmp_path, *args, env={"LOCI_HOOK_WSL_HOME": str(_wsl_home(tmp_path / "wsl"))})
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr.strip() == "usage: run_hook_windows.py <script.py> [subagent]"


# ---------------------------------------------------------------------------
# the hook's injection log, written for turns the hook never ran
# ---------------------------------------------------------------------------

HOOK = "pre_llm_grounding.py"


def _log(home: Path) -> Path:
    return home / ".loci" / "instrumentation" / "memory_use_hook.jsonl"


def _one_row(path: Path) -> dict:
    [line] = path.read_text("utf-8").splitlines()
    row = json.loads(line)
    assert re.fullmatch(r"[0-9a-f]{16}", row.pop("event_id"))
    assert datetime.fromisoformat(row.pop("ts")).utcoffset() == timedelta(0)
    return row


def _unreachable(event: str) -> dict:
    return {"schema": 1, "event": "hook_unreachable", "session": "", "host_event": event}


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("extra,event", [((), "UserPromptSubmit"), (("subagent",), "SubagentStart")])
def test_each_fail_open_turn_writes_one_hook_unreachable_row(tmp_path, configured, extra, event):
    env = {"LOCI_HOOK_WSL_HOME": str(_wsl_home(tmp_path / "wsl"))} if configured else {}
    proc = _run(tmp_path, HOOK, *extra, env=env)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["hookSpecificOutput"]["hookEventName"] == event
    assert _one_row(_log(tmp_path)) == _unreachable(event)


def test_the_row_goes_beside_the_memory_dir_in_the_environment(tmp_path):
    memory = tmp_path / "data" / "memory-sessions"
    _run(tmp_path, HOOK, env={"LOCI_MEMORY_DIR": str(memory)})
    assert _one_row(tmp_path / "data" / "instrumentation" / "memory_use_hook.jsonl") == (
        _unreachable("UserPromptSubmit"))
    assert not _log(tmp_path).exists()


def test_a_hook_that_runs_gets_no_row_from_the_wrapper(tmp_path):
    wsl = _wsl_home(tmp_path / "wsl")
    (wsl / ".claude" / "hooks" / HOOK).write_text("print('ran')\n", encoding="utf-8")
    proc = _run(tmp_path, HOOK, env={"LOCI_HOOK_WSL_HOME": str(wsl)})
    assert proc.stdout == "ran\n"
    assert not _log(tmp_path).exists()


def test_another_scripts_fail_open_is_not_an_injection_turn(tmp_path):
    proc = _run(tmp_path, "pre_tool_grounding.py")
    assert proc.returncode == 0
    assert not _log(tmp_path).exists()


@pytest.mark.parametrize("where", ["environment", "config"])
def test_hook_use_log_0_writes_no_row(tmp_path, where):
    env = {}
    if where == "environment":
        env = {"HOOK_USE_LOG": "0"}
    else:
        _config(tmp_path, '[hooks.env]\nHOOK_USE_LOG = "0"\n')
    proc = _run(tmp_path, HOOK, env=env)
    assert proc.returncode == 0
    assert not _log(tmp_path).exists()


def test_an_unwritable_log_still_fails_open(tmp_path):
    _log(tmp_path).mkdir(parents=True)
    proc = _run(tmp_path, HOOK)
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == _warning("UserPromptSubmit", NO_HOME)
    error = "PermissionError" if os.name == "nt" else "IsADirectoryError"
    assert proc.stderr.splitlines() == [
        f"run_hook: injection log row not written ({error})",
        "run_hook: no WSL home configured, failing open"]


def test_the_wrapper_rotates_past_8_mib_and_keeps_4(tmp_path):
    log = _log(tmp_path)
    log.parent.mkdir(parents=True)
    log.write_bytes(b"x" * 8388608)
    for n in range(1, 5):
        log.with_name(f"{log.name}.{n}").write_text(f"old {n}", encoding="utf-8")
    _run(tmp_path, HOOK)
    assert _one_row(log) == _unreachable("UserPromptSubmit")
    assert sorted(p.name for p in log.parent.iterdir()) == [log.name] + [
        f"{log.name}.{n}" for n in range(1, 5)] + [f"{log.name}.lock"]
    assert log.with_name(f"{log.name}.1").stat().st_size == 8388608
    assert [log.with_name(f"{log.name}.{n}").read_text("utf-8") for n in range(2, 5)] == [
        "old 1", "old 2", "old 3"]
