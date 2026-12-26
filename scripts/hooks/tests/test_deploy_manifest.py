"""scripts/deploy_manifest.py over a small real git tree."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy_manifest.py"


def _load():
    spec = importlib.util.spec_from_file_location("_deploy_manifest_uut", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dm = _load()

PRE_LLM = b"import os\nfrom legacy_env import apply\ntry:\n    import revocation\nexcept ImportError:\n    pass\n"
LEGACY = b"def apply():\n    pass\n"
REVOCATION = b"LIMIT = 1\n"
PRE_TOOL_V1 = b"STEP = 1\n"
PRE_TOOL_V2 = b"STEP = 2\n"
WRAPPER = b"import sys\nsys.exit(0)\n"


def _git(where, *args) -> str:
    done = subprocess.run(
        ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "core.autocrlf=false", *args],
        check=True, capture_output=True, text=True, timeout=60)
    return done.stdout.strip()


def _write(root: Path, name: str, data: bytes) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def tree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    for name, data in {"pre_llm_grounding.py": PRE_LLM, "legacy_env.py": LEGACY,
                       "revocation.py": REVOCATION, "pre_tool_grounding.py": PRE_TOOL_V1,
                       "run_hook_windows.py": WRAPPER}.items():
        _write(repo, "scripts/hooks/" + name, data)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    first = _git(repo, "rev-parse", "HEAD")
    _write(repo, "scripts/hooks/pre_tool_grounding.py", PRE_TOOL_V2)
    _git(repo, "commit", "-q", "-am", "two")
    main = _git(repo, "rev-parse", "HEAD")

    # server: at main, checked out with CRLF line endings
    server = tmp_path / "server"
    _git(tmp_path, "clone", "-q", "--no-checkout", str(repo), str(server))
    _git(server, "config", "core.autocrlf", "true")
    subprocess.run(["git", "-C", str(server), "checkout", "-q", "main"],
                   check=True, capture_output=True, timeout=60)
    # ingest: one commit behind
    ingest = tmp_path / "ingest"
    _git(tmp_path, "clone", "-q", str(repo), str(ingest))
    _git(ingest, "checkout", "-q", "--detach", first)
    # cli-bridge: not a checkout at all
    bridge = tmp_path / "bridge"
    bridge.mkdir()

    hooks = tmp_path / "installed"
    _write(hooks, "pre_llm_grounding.py", PRE_LLM.replace(b"\n", b"\r\n"))  # CRLF only
    _write(hooks, "legacy_env.py", LEGACY.replace(b"pass", b"past"))        # one byte
    _write(hooks, "pre_tool_grounding.py", PRE_TOOL_V1)                     # previous version
    _write(hooks, "local_only.py", b"X = 1\n")                              # not in the repo
    wrapper = _write(tmp_path, "win/run_hook.py", WRAPPER)

    run = "python.exe -I C:/x/run_hook.py "
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"hooks": {
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": run + "pre_llm_grounding.py"}]}],
        "SubagentStart": [{"hooks": [{"type": "command", "command": run + "pre_llm_grounding.py subagent"}]}],
        "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python.exe",
                        "args": ["C:/x/run_hook.py", "pre_tool_grounding.py"]}]}],
        "Stop": [{"hooks": [{"type": "command", "command": run + "local_only.py"},
                            {"type": "command", "command": "echo unrelated.py"}]}],
    }}), encoding="utf-8")

    argv = ["--repo", str(repo), "--ref", "main", "--server", str(server), "--settings", str(settings),
            "--hooks-dir", str(hooks), "--wrapper", str(wrapper), "--ingest", str(ingest),
            "--cli-bridge", str(bridge)]
    return {"root": tmp_path, "argv": argv, "repo": repo, "server": server, "ingest": ingest,
            "bridge": bridge, "hooks": hooks, "wrapper": wrapper, "first": first, "main": main}


def _rows(tree, capsys) -> dict:
    assert dm.main(tree["argv"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return {row["component"]: row for row in rows}


def _row(component, path, sha, behind, matches, in_repo):
    return {"component": component, "path": str(path), "sha_or_sha256": sha,
            "behind_main": behind, "matches_main": matches, "in_repo": in_repo}


def test_every_component_and_its_local_imports_get_one_exact_row(tree, capsys):
    hooks = tree["hooks"]
    rows = _rows(tree, capsys)
    assert list(rows) == ["server", "hook:legacy_env.py", "hook:revocation.py",
                          "hook:pre_llm_grounding.py", "hook:pre_tool_grounding.py",
                          "hook:local_only.py", "wrapper", "artex_ingest", "cli_bridge"]
    assert rows["server"] == _row("server", tree["server"], tree["main"], 0, True, True)
    assert rows["artex_ingest"] == _row("artex_ingest", tree["ingest"], tree["first"], 1, False, True)
    assert rows["cli_bridge"] == _row("cli_bridge", tree["bridge"], None, None, False, False)
    # CRLF only: same as main
    assert rows["hook:pre_llm_grounding.py"] == _row(
        "hook:pre_llm_grounding.py", hooks / "pre_llm_grounding.py",
        _sha(PRE_LLM.replace(b"\n", b"\r\n")), 0, True, True)
    # one changed byte: no version of main
    assert rows["hook:legacy_env.py"] == _row(
        "hook:legacy_env.py", hooks / "legacy_env.py",
        _sha(LEGACY.replace(b"pass", b"past")), None, False, True)
    assert rows["hook:pre_tool_grounding.py"] == _row(
        "hook:pre_tool_grounding.py", hooks / "pre_tool_grounding.py", _sha(PRE_TOOL_V1), 1, False, True)
    # imported on main, not installed
    assert rows["hook:revocation.py"] == _row(
        "hook:revocation.py", hooks / "revocation.py", None, None, False, True)
    assert rows["hook:local_only.py"] == _row(
        "hook:local_only.py", hooks / "local_only.py", _sha(b"X = 1\n"), None, False, False)
    assert rows["wrapper"] == _row("wrapper", tree["wrapper"], _sha(WRAPPER), 0, True, True)


def test_a_version_from_a_merged_side_branch_is_counted(tree, capsys):
    repo = tree["repo"]
    path = "scripts/hooks/pre_tool_grounding.py"
    side_version = b"STEP = 'side'\n"
    _git(repo, "checkout", "-q", "-b", "side", tree["first"])
    _write(repo, path, side_version)
    _git(repo, "commit", "-q", "-am", "side")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "-s", "ours", "-m", "keep main's file", "side")  # history simplification hides "side"
    _write(tree["hooks"], "pre_tool_grounding.py", side_version)
    row = _rows(tree, capsys)["hook:pre_tool_grounding.py"]
    assert row == _row("hook:pre_tool_grounding.py", tree["hooks"] / "pre_tool_grounding.py",
                       _sha(side_version), 1, False, True)


def test_a_dirty_checkout_does_not_match_main(tree, capsys):
    target = tree["server"] / "scripts" / "hooks" / "legacy_env.py"
    assert target.read_bytes() == LEGACY.replace(b"\n", b"\r\n")  # the fixture really is CRLF
    target.write_bytes(target.read_bytes().replace(b"pass", b"past"))
    rows = _rows(tree, capsys)
    assert rows["server"] == _row("server", tree["server"], tree["main"], 0, False, True)


def test_a_commit_that_is_not_on_main_is_not_in_repo(tree, capsys):
    ingest = tree["ingest"]
    _git(ingest, "checkout", "-q", "--detach", tree["main"])
    _git(ingest, "commit", "-q", "--allow-empty", "-m", "local")
    local = _git(ingest, "rev-parse", "HEAD")
    rows = _rows(tree, capsys)
    assert rows["artex_ingest"] == _row("artex_ingest", ingest, local, 0, True, False)


def test_a_directory_inside_another_repository_is_not_a_checkout(tree, capsys):
    nested = tree["server"] / "scripts"
    tree["argv"][tree["argv"].index("--cli-bridge") + 1] = str(nested)
    rows = _rows(tree, capsys)
    assert rows["cli_bridge"] == _row("cli_bridge", nested, None, None, False, False)
    assert rows["server"]["sha_or_sha256"] == tree["main"]


def test_it_writes_nothing(tree, capsys):
    stale = tree["server"] / "scripts" / "hooks" / "legacy_env.py"
    os.utime(stale, (1, 1))  # a stat-dirty file tempts git into rewriting the index
    before = _snapshot(tree["root"])
    _rows(tree, capsys)
    assert _snapshot(tree["root"]) == before


def test_the_command_line_runs_in_isolated_mode(tree):
    proc = subprocess.run([sys.executable, "-I", str(SCRIPT), *tree["argv"]],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.splitlines()[0]) == _row(
        "server", tree["server"], tree["main"], 0, True, True)


def test_an_unknown_ref_is_an_error(tree):
    tree["argv"][tree["argv"].index("--ref") + 1] = "no-such-ref"
    with pytest.raises(SystemExit, match="no-such-ref is not a commit"):
        dm.main(tree["argv"])


def test_local_imports_finds_statements_and_named_files_but_only_siblings():
    source = (b"import os, alpha\nfrom beta.sub import x\n"
              b"def f():\n    load('gamma.py')\n    load('../delta.py')\n    import json\n")
    siblings = {"alpha.py", "beta.py", "gamma.py", "delta.py", "unused.py"}
    assert sorted(dm.local_imports(source, siblings)) == ["alpha.py", "beta.py", "gamma.py"]
