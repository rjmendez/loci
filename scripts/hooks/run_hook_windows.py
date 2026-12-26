"""Launch a grounding hook from Windows: run_hook_windows.py <script.py> [subagent]

For a host where Claude Code runs on Windows, the hook scripts are installed in a
WSL home, and the backends listen on Windows loopback (unreachable from WSL). This
runs the script with Windows Python, reaching it over the UNC share. Install it
with scripts/install_live_hooks.py --wrapper-dest.

Settings, from ~/.loci/backends.toml (see backends.toml.example):
  [hooks] wsl_home   the WSL home as Windows sees it (env LOCI_HOOK_WSL_HOME wins)
  [hooks.env]        per-machine environment for the hook scripts
  [ollama], [qdrant] endpoints

A variable already set in the environment is never overwritten; [hooks.env] wins
over the defaults set here.

No WSL home, or a script that cannot be reached, is not an error: the wrapper
prints a warning as hook context and exits 0. For pre_llm_grounding.py it also
adds a hook_unreachable row to that hook's injection log (HOOK_USE_LOG=0 to not).
"""
import contextlib
import json
import os
import random
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

USAGE = "usage: run_hook_windows.py <script.py> [subagent]"

# The hook's injection log; same path, size and rotation as in pre_llm_grounding.py,
# and the lock of log_lock.py.
# This file is installed alone, so it cannot import them.
LOGGED_SCRIPT = "pre_llm_grounding.py"
USE_LOG_MAX_BYTES = 8 * 1024 * 1024
USE_LOG_KEEP = 4
LOG_LOCK_WAIT_S = 2.0
LOG_LOCK_STALE_S = 1.0


def _table(parent: dict, name: str) -> dict:
    value = parent.get(name)
    return value if isinstance(value, dict) else {}


def load_config() -> dict:
    try:
        return tomllib.loads((Path.home() / ".loci" / "backends.toml").read_text("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}  # fail open: the hook reports grounding unavailable


def hook_env(config: dict, wsl_home: str) -> dict:
    env = dict(os.environ)
    ollama, qdrant = _table(config, "ollama"), _table(config, "qdrant")
    values = {
        "OLLAMA_BASE_URL": ollama.get("url"),
        "QDRANT_URL": qdrant.get("url"),
        "QDRANT_API_KEY": qdrant.get("api_key"),
        "HERMES_HOME": os.path.join(wsl_home, ".hermes"),
        # Meant to make "~" in the hook scripts the WSL home. Windows normally sets
        # USERPROFILE already, and then this has no effect.
        "USERPROFILE": wsl_home,
        # The wiring-obligation check reads the live server's investigation store,
        # which is under the Windows home, not the WSL one.
        "LOCI_MEMORY_DIR": str(Path.home() / ".loci" / "memory-sessions"),
    }
    for name, value in _table(_table(config, "hooks"), "env").items():
        if isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            values[name] = str(value)
        else:
            print(f"run_hook: [hooks.env] {name} is not a scalar, ignored", file=sys.stderr)
    for name, value in values.items():
        if value and not env.get(name):
            env[name] = value
    return env


# A copy of log_lock.py, which says why: the two must exclude each other.


def _os_lock(fd: int) -> None:
    """Lock the first byte of ``fd``; OSError if another holds it."""
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_os(path: str, deadline: float):
    """The open, locked file at ``path``, or None if it was not had by ``deadline``."""
    fd = None
    while True:
        try:
            if fd is None:    # a refused open can be momentary on Windows: retry it too
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
            _os_lock(fd)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                if fd is not None:
                    os.close(fd)
                return None
            time.sleep(random.uniform(0.001, 0.005))


def _lock_log(lock: str, deadline: float) -> bool:
    """Create ``lock`` exclusively; False if that had not worked by ``deadline``."""
    seen, since = None, 0.0
    while True:
        try:
            os.close(os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return True
        except OSError:
            pass    # held, or just released: PermissionError on Windows, ENOENT on 9p
        now = time.monotonic()
        if now >= deadline:
            return False
        try:
            stat = os.stat(lock)
            holder = (stat.st_ino, stat.st_mtime_ns)
            if holder != seen:
                seen, since = holder, now
            elif now - since >= LOG_LOCK_STALE_S:
                os.unlink(lock)
        except OSError:
            seen = None
        time.sleep(random.uniform(0.001, 0.005))


def _unlock_log(lock: str) -> None:
    for _ in range(50):
        try:
            os.unlink(lock)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.002)    # Windows: a waiter has it open this instant


@contextlib.contextmanager
def _held(log):
    """Hold both locks while the body appends to, or rotates, ``log``.

    After LOG_LOCK_WAIT_S without them the body runs anyway: a late row beats a lost one.
    """
    deadline = time.monotonic() + LOG_LOCK_WAIT_S
    fd = _lock_os(f"{log}.lock", deadline)
    lock = f"{log}.excl"
    locked = fd is not None and _lock_log(lock, deadline)
    try:
        yield
    finally:
        if locked:
            _unlock_log(lock)
        if fd is not None:
            os.close(fd)    # releases the OS lock


def log_unreachable(env: dict, subagent: bool) -> None:
    """One injection-log row for a turn the hook never ran. Every error is swallowed."""
    try:
        memory_dir = env.get("LOCI_MEMORY_DIR")
        if not memory_dir or env.get("HOOK_USE_LOG", "1").strip() == "0":
            return
        path = Path(memory_dir).parent / "instrumentation" / "memory_use_hook.jsonl"
        line = (json.dumps({
            "schema": 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": "hook_unreachable",
            "event_id": os.urandom(8).hex(),
            "session": "",      # stdin, which names it, is not read here
            "host_event": "SubagentStart" if subagent else "UserPromptSubmit",
        }, separators=(",", ":")) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        with _held(path):
            try:
                size = path.stat().st_size
                if size and size + len(line) > USE_LOG_MAX_BYTES:
                    for n in range(USE_LOG_KEEP - 1, 0, -1):
                        older = path.with_name(f"{path.name}.{n}")
                        if older.exists():
                            os.replace(older, path.with_name(f"{path.name}.{n + 1}"))
                    os.replace(path, path.with_name(f"{path.name}.1"))
            except OSError:
                pass    # no file yet, or a reader holds one open: append anyway
            flags = (os.O_WRONLY | os.O_APPEND | os.O_CREAT
                     | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
            fd = os.open(path, flags, 0o666)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
    except Exception as error:
        try:    # stderr may be on the same full disk
            print(f"run_hook: injection log row not written ({type(error).__name__})",
                  file=sys.stderr)
        except Exception:
            pass


def warn_unavailable(subagent: bool, reason: str, note: str) -> int:
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "SubagentStart" if subagent else "UserPromptSubmit",
        "additionalContext": (
            "[WARNING: memory grounding UNAVAILABLE this turn \u2014 " + reason + ". "
            "Do NOT rely on parametric memory for cross-file references, API names, field names, "
            "or import paths. Read the relevant files before using any name.]"
        ),
    }}))
    print("run_hook: " + note, file=sys.stderr)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2) or (len(argv) == 2 and argv[1] != "subagent"):
        print(USAGE, file=sys.stderr)
        return 1
    subagent = len(argv) == 2

    config = load_config()
    wsl_home = os.environ.get("LOCI_HOOK_WSL_HOME") or _table(config, "hooks").get("wsl_home")
    if not isinstance(wsl_home, str) or not wsl_home:
        if argv[0] == LOGGED_SCRIPT:
            log_unreachable(hook_env(config, ""), subagent)
        return warn_unavailable(
            subagent,
            "no WSL home is configured (set LOCI_HOOK_WSL_HOME or [hooks] wsl_home in ~/.loci/backends.toml)",
            "no WSL home configured, failing open",
        )

    env = hook_env(config, wsl_home)
    if subagent:
        env["HERMES_SUBAGENT"] = "1"
    script = os.path.join(wsl_home, ".claude", "hooks", argv[0])

    # The scripts live behind the \\wsl.localhost share, which is briefly unavailable while the
    # distro starts or the provider initialises. Python exits 2 for a missing script, and the host
    # reads exit 2 from a UserPromptSubmit hook as "block this prompt". Retry briefly, then fail
    # open with a visible warning, the same as the script does when its own backends are down.
    for _ in range(4):
        if os.path.isfile(script):
            break
        time.sleep(0.5)
    else:
        if argv[0] == LOGGED_SCRIPT:
            log_unreachable(env, subagent)
        return warn_unavailable(
            subagent,
            "the hook script is unreachable at " + script + " (WSL share not mounted?)",
            "script unreachable, failing open: " + script,
        )

    return subprocess.run([sys.executable, "-I", script], env=env).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
