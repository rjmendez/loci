#!/usr/bin/env python3
"""Command offload lane backed by the OpenAI Codex CLI (``codex exec``).

Implements the command-lane contract of ``mcp/offload_lane.py``:

    codex_offload_lane.py health
    codex_offload_lane.py ask --prompt - [--no-loci] [--local-only]

``ask`` reads the prompt from stdin, runs one non-interactive ``codex exec`` turn and prints
``{"answer": ..., "backend": ..., "model": ...}``. Any failure prints ``{"error": ...}`` and exits
non-zero, so the lane falls back to the normal tiers.

Each turn runs ephemeral (no session files), in a fresh empty working directory, with the
``read-only`` sandbox: the agent can read and answer, it cannot write files or run anything that
writes. ``--no-loci`` adds ``--ignore-user-config``, which drops the MCP servers in
``~/.codex/config.toml`` (Loci among them) so a lane prompt cannot call back into Loci; sign-in
still comes from ``CODEX_HOME``.

``--local-only`` (passed by the lane unless ``allow_cloud = true``) must not reach OpenAI: it runs
``codex exec --oss`` against a local provider and needs ``OFFLOAD_CODEX_OSS_MODEL``. Without it the
ask is refused rather than sent to the cloud.

Environment (``OFFLOAD_*`` names pass the lane's environment filter):
  OFFLOAD_CODEX_BIN           codex executable (default: ``codex`` on PATH)
  OFFLOAD_CODEX_MODEL         ``-m`` for cloud turns (default: the Codex config's model)
  OFFLOAD_CODEX_OSS_MODEL     model for ``--local-only`` turns (required for them)
  OFFLOAD_CODEX_OSS_PROVIDER  ``ollama`` (default) or ``lmstudio``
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
        rc, out, err = _run([exe, "login", "status"], None, HEALTH_TIMEOUT_S)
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


def build_exec_cmd(exe: str, workdir: str, out_file: str, *, local_only: bool, no_loci: bool,
                   env: dict) -> tuple:
    """``(argv, backend, model)`` for one ``codex exec`` turn, or ``(None, error, None)``."""
    cmd = [exe, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
           "--color", "never", "-C", workdir, "-o", out_file]
    if no_loci:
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


def ask(prompt: str, *, local_only: bool, no_loci: bool, env: dict | None = None) -> int:
    env = os.environ if env is None else env
    if not prompt.strip():
        return _fail("empty prompt", 2)
    exe = codex_bin(env)
    if not exe:
        return _fail("codex not found (install @openai/codex or set OFFLOAD_CODEX_BIN)", 2)
    workdir = tempfile.mkdtemp(prefix="codex-lane-")
    try:
        out_file = str(Path(workdir) / "last_message.txt")
        cmd, backend, model = build_exec_cmd(exe, workdir, out_file, local_only=local_only,
                                             no_loci=no_loci, env=env)
        if cmd is None:
            return _fail(backend, 2)
        try:
            rc, _out, err = _run(cmd, prompt, None)    # the lane enforces the deadline and kills the tree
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
    a.add_argument("--no-loci", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "health":
        return health()
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    return ask(prompt, local_only=args.local_only, no_loci=args.no_loci)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
