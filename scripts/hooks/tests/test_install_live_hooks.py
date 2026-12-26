"""scripts/install_live_hooks.py against a temp source and destination."""
from __future__ import annotations

import datetime
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "install_live_hooks.py"


def _load():
    spec = importlib.util.spec_from_file_location("_install_live_hooks_uut", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = _load()

NOW = datetime.datetime(2026, 1, 2, 3, 4, 5)
STAMP = ".bak-20260102030405"

SOURCES = {
    "pre_llm_grounding.py": b"try:\n    import revocation\nexcept ImportError:\n    pass\nNEW = 1\n",
    "revocation.py": b"from norm_text import norm\n",
    "norm_text.py": b"def norm(s):\n    return s\n",
    "pre_tool_grounding.py": b"SAME = 1\n",
    "session_end_sync.py": b"SYNC = 2\n",
    "workflow_balanced_models.py": b"WORKFLOW = 1\n",
    "run_hook_windows.py": b"WRAPPER = 2\n",
    "not_imported.py": b"UNUSED = 1\n",
}


def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def tree(tmp_path):
    src, dest, win = tmp_path / "src", tmp_path / "dest", tmp_path / "win"
    for directory in (src, dest, win):
        directory.mkdir()
    for name, data in SOURCES.items():
        (src / name).write_bytes(data.replace(b"\n", b"\r\n"))  # a Windows checkout
    (dest / "pre_llm_grounding.py").write_bytes(b"OLD = 1\n")
    (dest / "pre_tool_grounding.py").write_bytes(b"SAME = 1\n")
    (dest / "session_end_sync.py").write_bytes(b"SYNC = 2\r\n")  # differs by CRLF only
    (dest / "keep_me.sh").write_bytes(b"echo\n")
    (win / "run_hook.py").write_bytes(b"WRAPPER = 1\n")
    argv = ["--src", str(src), "--dest", str(dest), "--wrapper-dest", str(win / "run_hook.py")]
    return {"root": tmp_path, "src": src, "dest": dest, "win": win, "argv": argv}


def _lines(tree, capsys, *extra) -> list[tuple]:
    assert installer.main(tree["argv"] + list(extra), now=NOW) == 0
    out = []
    for line in capsys.readouterr().out.splitlines():
        verb, path = line[:14].strip(), line[14:].split(" (backup ")[0]
        out.append((verb, Path(path).name))
    return out


def test_dry_run_reports_and_changes_no_bytes(tree, capsys):
    before = _snapshot(tree["root"])
    assert _lines(tree, capsys) == [
        ("would create", "norm_text.py"), ("would create", "revocation.py"),
        ("would update", "pre_llm_grounding.py"), ("unchanged", "pre_tool_grounding.py"),
        ("unchanged", "session_end_sync.py"), ("would create", "workflow_balanced_models.py"),
        ("would update", "run_hook.py"),
    ]
    assert _snapshot(tree["root"]) == before


def test_apply_backs_up_what_it_replaces_and_installs_sibling_imports(tree, capsys):
    assert _lines(tree, capsys, "--apply") == [
        ("created", "norm_text.py"), ("created", "revocation.py"),
        ("updated", "pre_llm_grounding.py"), ("unchanged", "pre_tool_grounding.py"),
        ("unchanged", "session_end_sync.py"), ("created", "workflow_balanced_models.py"),
        ("updated", "run_hook.py"),
    ]
    assert _snapshot(tree["dest"]) == {
        "keep_me.sh": b"echo\n",
        "norm_text.py": SOURCES["norm_text.py"],
        "pre_llm_grounding.py": SOURCES["pre_llm_grounding.py"],
        "pre_llm_grounding.py" + STAMP: b"OLD = 1\n",
        "pre_tool_grounding.py": b"SAME = 1\n",
        "revocation.py": SOURCES["revocation.py"],
        "session_end_sync.py": b"SYNC = 2\r\n",
        "workflow_balanced_models.py": SOURCES["workflow_balanced_models.py"],
    }
    assert _snapshot(tree["win"]) == {"run_hook.py": b"WRAPPER = 2\n", "run_hook.py" + STAMP: b"WRAPPER = 1\n"}


def test_a_second_apply_changes_nothing(tree, capsys):
    _lines(tree, capsys, "--apply")
    before = _snapshot(tree["root"])
    assert {verb for verb, _ in _lines(tree, capsys, "--apply")} == {"unchanged"}
    assert _snapshot(tree["root"]) == before


def test_an_existing_backup_is_not_overwritten(tree, capsys):
    earlier = tree["dest"] / ("pre_llm_grounding.py" + STAMP)
    earlier.write_bytes(b"EARLIER\n")
    _lines(tree, capsys, "--apply")
    assert earlier.read_bytes() == b"EARLIER\n"
    assert (tree["dest"] / ("pre_llm_grounding.py" + STAMP + "-1")).read_bytes() == b"OLD = 1\n"


@pytest.mark.parametrize("flag", ["--dest", "--wrapper-dest"])
def test_a_missing_directory_is_refused_and_not_created(tree, capsys, flag):
    missing = tree["root"] / "unmounted" / "run_hook.py"
    tree["argv"][tree["argv"].index(flag) + 1] = str(missing if flag == "--wrapper-dest" else missing.parent)
    before = _snapshot(tree["root"])
    assert installer.main(tree["argv"] + ["--apply"], now=NOW) == 2
    assert capsys.readouterr().err.strip() == f"install_live_hooks: no such directory: {missing.parent}"
    assert _snapshot(tree["root"]) == before
    assert not missing.parent.exists()


@pytest.mark.parametrize("name,content", [("norm_text.py", b"def (:\n"), ("run_hook_windows.py", None)])
def test_a_bad_source_writes_nothing(tree, capsys, name, content):
    if content is None:
        (tree["src"] / name).unlink()
    else:
        (tree["src"] / name).write_bytes(content)
    before = _snapshot(tree["root"])
    assert installer.main(tree["argv"] + ["--apply"], now=NOW) == 2
    assert capsys.readouterr().err.startswith("install_live_hooks: ")
    assert _snapshot(tree["root"]) == before


def test_the_repo_hooks_resolve_from_the_command_line(tmp_path):
    wrapper = tmp_path / "run_hook.py"
    proc = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--dest", str(tmp_path), "--wrapper-dest", str(wrapper)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    legacy = lines.index(f"would create  {tmp_path / 'legacy_env.py'}")
    assert legacy < lines.index(f"would create  {tmp_path / 'pre_llm_grounding.py'}")
    assert lines[-1] == f"would create  {wrapper}"
    assert list(tmp_path.iterdir()) == []
