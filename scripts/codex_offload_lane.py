#!/usr/bin/env python3
"""Command offload lane backed by the OpenAI Codex CLI (``codex exec``).

Implements the command-lane contract of ``mcp/offload_lane.py``:

    codex_offload_lane.py health
    codex_offload_lane.py ask --prompt - [--no-loci] [--local-only]

``ask`` reads the prompt from stdin, runs one non-interactive ``codex exec`` turn and prints
``{"answer": ..., "backend": ..., "model": ...}``. Any failure prints ``{"error": ...}`` and exits
non-zero, so the lane falls back to the normal tiers.

Each turn runs ephemeral (no session files), in a fresh empty working directory, with the
``read-only`` sandbox, which blocks writes but NOT reads: a prompt that carries injected text can
make the agent read files the user account can read (``~/.codex/auth.json``, other token files)
and return them in the answer. Send it only prompts you trust, and treat its output as untrusted.
Whether the sandbox is enforced on Windows has not been verified here. ``--ignore-user-config`` is
always passed (``--no-loci`` is accepted and implied): it drops the MCP servers in
``~/.codex/config.toml`` (Loci among them) so a lane prompt cannot call back into Loci; sign-in
still comes from ``CODEX_HOME``. ``OFFLOAD_CODEX_USER_CONFIG=1`` opts the user config back in.
On Windows the ``codex.cmd`` shim is bypassed (``node <pkg>/bin/codex.js``) so arguments do not go
through cmd.exe.

``--local-only`` (passed by the lane unless ``allow_cloud = true``) must not reach OpenAI: it runs
``codex exec --oss`` against a local provider and needs ``OFFLOAD_CODEX_OSS_MODEL``. Without it the
ask is refused rather than sent to the cloud.

Environment (``OFFLOAD_*`` names pass the lane's environment filter):
  OFFLOAD_CODEX_BIN           codex executable (default: ``codex`` on PATH)
  OFFLOAD_CODEX_MODEL         ``-m`` for cloud turns (default: the Codex config's model)
  OFFLOAD_CODEX_OSS_MODEL     model for ``--local-only`` turns (required for them)
  OFFLOAD_CODEX_OSS_PROVIDER  ``ollama`` (default) or ``lmstudio``
  OFFLOAD_CODEX_TIMEOUT_S     deadline of one ``codex exec`` (default 170, below the lane's 180)
  OFFLOAD_CODEX_USER_CONFIG   ``1`` keeps the user's codex config (MCP servers) in the turn
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OSS_PROVIDERS = ("ollama", "lmstudio")
HEALTH_TIMEOUT_S = 20.0
# Below the lane's default timeout_s (180), so a direct caller gets a bounded turn too; the lane still enforces its own.
DEFAULT_EXEC_TIMEOUT_S = 170.0
STALE_WORKDIR_S = 3600.0                       # leftover codex-lane-* dirs (a killed turn never runs `finally`)
WORKDIR_PREFIX = "codex-lane-"


def _exec(cmd: list, input: str | None, timeout: float | None) -> tuple:
    """``(returncode, stdout, stderr)`` of ``cmd``; raises ``subprocess.TimeoutExpired``."""
    proc = subprocess.run(cmd, input=input, capture_output=True, text=True, encoding="utf-8", check=False,
                          errors="replace", timeout=timeout,
                          stdin=None if input is not None else subprocess.DEVNULL)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


_run = _exec                                   # seam for tests: (cmd, input, timeout) -> (rc, stdout, stderr)


def codex_bin(env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    explicit = (env.get("OFFLOAD_CODEX_BIN") or "").strip()
    if explicit:
        return explicit
    return shutil.which("codex")


def codex_argv0(exe: str, *, platform: str | None = None, node: str | None = None) -> list:
    """The argv prefix that runs ``exe``.

    On Windows the npm shim is ``codex.cmd``; run through it, the arguments go via cmd.exe, where ``& ^ %`` in a model
    name or path are not escaped, and a timeout kills only cmd.exe. So run ``node <pkg>/bin/codex.js`` directly when
    the shim's package is beside it; any other executable runs as given.
    """
    if (platform or sys.platform) == "win32" and exe.lower().endswith((".cmd", ".bat")):
        js = Path(exe).parent / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"
        node_exe = node or shutil.which("node")
        if js.is_file() and node_exe:
            return [node_exe, str(js)]
    return [exe]


def _exec_timeout(env: dict) -> float:
    try:
        v = float((env.get("OFFLOAD_CODEX_TIMEOUT_S") or "").strip() or DEFAULT_EXEC_TIMEOUT_S)
    except ValueError:
        return DEFAULT_EXEC_TIMEOUT_S
    return v if v > 0 else DEFAULT_EXEC_TIMEOUT_S


def _sweep_stale_workdirs(now: float | None = None) -> None:
    """Remove codex-lane-* temp dirs older than STALE_WORKDIR_S: a turn the lane killed never reached ``finally``."""
    import time
    now = time.time() if now is None else now
    try:
        for d in Path(tempfile.gettempdir()).glob(WORKDIR_PREFIX + "*"):
            try:
                if d.is_dir() and now - d.stat().st_mtime > STALE_WORKDIR_S:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _fail(msg: str, code: int = 1) -> int:
    _emit({"error": msg[:500]})
    return code


def health(env: dict | None = None) -> int:
    """0 when codex runs and can serve: signed in (cloud), or a local model is configured."""
    env = os.environ if env is None else env
    exe = codex_bin(env)
    if not exe:
        return _fail("codex not found (install @openai/codex or set OFFLOAD_CODEX_BIN)", 2)
    try:
        rc, out, err = _run(codex_argv0(exe) + ["login", "status"], None, HEALTH_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return _fail("codex login status timed out", 3)
    except OSError as exc:
        return _fail(f"codex failed to run: {exc}", 2)
    signed_in = rc == 0 and "logged in" in (out + err).lower() and "not logged in" not in (out + err).lower()
    local = bool((env.get("OFFLOAD_CODEX_OSS_MODEL") or "").strip())
    if signed_in or local:
        _emit({"ok": True, "signed_in": signed_in, "local_model": local})
        return 0
    return _fail("codex is not signed in and OFFLOAD_CODEX_OSS_MODEL is unset", 4)


def build_exec_cmd(exe: str | list, workdir: str, out_file: str, *, local_only: bool, env: dict) -> tuple:
    """``(argv, backend, model)`` for one ``codex exec`` turn, or ``(None, error, None)``.

    ``--ignore-user-config`` is always passed (no MCP servers, so no way back into Loci; sign-in still comes from
    ``CODEX_HOME``) unless ``OFFLOAD_CODEX_USER_CONFIG=1`` opts the user's config back in.
    """
    cmd = (list(exe) if isinstance(exe, list) else [exe]) + [
        "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
        "--color", "never", "-C", workdir, "-o", out_file]
    if (env.get("OFFLOAD_CODEX_USER_CONFIG") or "").strip() != "1":
        cmd.append("--ignore-user-config")
    if local_only:
        model = (env.get("OFFLOAD_CODEX_OSS_MODEL") or "").strip()
        if not model:
            return None, "--local-only needs OFFLOAD_CODEX_OSS_MODEL (refusing to send the prompt to the cloud)", None
        provider = (env.get("OFFLOAD_CODEX_OSS_PROVIDER") or "ollama").strip().lower()
        if provider not in OSS_PROVIDERS:
            return None, f"OFFLOAD_CODEX_OSS_PROVIDER must be one of {', '.join(OSS_PROVIDERS)}", None
        cmd += ["--oss", "--local-provider", provider, "-m", model]
        backend = f"codex-oss-{provider}"
    else:
        model = (env.get("OFFLOAD_CODEX_MODEL") or "").strip() or None
        if model:
            cmd += ["-m", model]
        backend = "codex"
    cmd.append("-")                            # prompt from stdin
    return cmd, backend, model


def ask(prompt: str, *, local_only: bool, env: dict | None = None) -> int:
    env = os.environ if env is None else env
    if not prompt.strip():
        return _fail("empty prompt", 2)
    exe = codex_bin(env)
    if not exe:
        return _fail("codex not found (install @openai/codex or set OFFLOAD_CODEX_BIN)", 2)
    _sweep_stale_workdirs()
    workdir = tempfile.mkdtemp(prefix=WORKDIR_PREFIX)
    try:
        out_file = str(Path(workdir) / "last_message.txt")
        cmd, backend, model = build_exec_cmd(codex_argv0(exe), workdir, out_file, local_only=local_only, env=env)
        if cmd is None:
            return _fail(backend, 2)
        timeout = _exec_timeout(env)
        try:
            rc, _out, err = _run(cmd, prompt, timeout)
        except subprocess.TimeoutExpired:
            return _fail(f"codex exec timed out after {timeout:g}s", 3)
        except OSError as exc:
            return _fail(f"codex failed to run: {exc}", 2)
        if rc != 0:
            tail = " ".join(err.strip().split())[-300:]
            return _fail(f"codex exec exited {rc}" + (f": {tail}" if tail else ""), 1)
        try:
            answer = Path(out_file).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            answer = ""
        if not answer:
            return _fail("codex exec wrote no final message", 1)
        _emit({"answer": answer, "backend": backend, "model": model})
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description="Loci command offload lane over `codex exec`.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    a = sub.add_parser("ask")
    a.add_argument("--prompt", required=True, help="'-' reads the prompt from stdin")
    a.add_argument("--local-only", action="store_true")
    a.add_argument("--no-loci", action="store_true", help="accepted for lane config; always in effect (see build_exec_cmd)")
    args = p.parse_args(argv)
    if args.cmd == "health":
        return health()
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    return ask(prompt, local_only=args.local_only)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
