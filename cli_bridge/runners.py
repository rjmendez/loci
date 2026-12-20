"""Run one CLI call: flatten messages, build argv, spawn, parse.

The subprocess call is an injectable ``exec_fn`` so tests can replace only the
process boundary (a recording fake) and still exercise argv building, temp-dir
handling and parsing for real.

Isolation for every call: a fresh empty temp cwd under ``workdir`` (deleted
afterwards), no MCP servers, no tools, no user/project instruction files.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .config import MODEL_CLI, MODELS, BridgeConfig
from .parsers import (
    CliOutputError,
    CliUnavailableError,
    Completion,
    parse_claude,
    parse_codex,
    is_unavailable_message,
    parse_copilot,
)

# claude -p's default system prompt carries git status and account details of
# the host; a fixed neutral one keeps those out of answers served to callers.
CLAUDE_SYSTEM_PROMPT = "You are a text-only assistant. Answer the request directly."

# CreateProcess caps a command line at 32767 chars; copilot takes the prompt in argv.
COPILOT_MAX_PROMPT_CHARS = 30000

# Bridge secrets never reach a child CLI.
_CHILD_ENV_DROP = ("CLI_BRIDGE_API_KEY", "CLI_BRIDGE_CLAUDE_API_KEY")


class BadRequestError(Exception):
    """The request cannot be turned into a CLI prompt (maps to HTTP 400)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CliTimeoutError(Exception):
    """The CLI did not finish within CLI_BRIDGE_TIMEOUT_S."""


@dataclass(frozen=True)
class ProcResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class Invocation:
    argv: list[str]
    stdin: str | None
    env_set: Mapping[str, str] = field(default_factory=dict)


ExecFn = Callable[[Sequence[str], "str | None", str, Mapping[str, str], float], ProcResult]


# ---------------------------------------------------------------- prompt


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            else:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                raise BadRequestError("unsupported_content", f"content part {kind!r} is not text")
        return "\n".join(parts)
    raise BadRequestError("unsupported_content", "message content must be a string or text parts")


def flatten_messages(messages: Sequence[Mapping]) -> str:
    """System messages first (raw), then every other turn as ``[role]: content``."""
    if not messages:
        raise BadRequestError("invalid_request", "messages must be a non-empty list")
    system: list[str] = []
    turns: list[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            raise BadRequestError("invalid_request", "each message must be an object")
        role = str(msg.get("role", ""))
        text = _content_text(msg.get("content"))
        if role in ("system", "developer"):
            system.append(text)
        else:
            turns.append(f"[{role}]: {text}")
    return "\n\n".join(system + turns)


# ---------------------------------------------------------------- binaries

_SHIM_JS_RE = re.compile(r'"%dp0%\\(node_modules\\[^"]+?\.js)"')


def _unwrap_npm_shim(cmd_path: str, which: Callable[[str], str | None]) -> list[str] | None:
    """npm's .cmd shim runs ``node <pkg>.js``; call that directly.

    Running a .cmd means cmd.exe re-parses the arguments, and copilot gets the
    prompt in argv, so a prompt with ``&`` or ``|`` would be a shell command.
    """
    try:
        text = Path(cmd_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _SHIM_JS_RE.search(text)
    if not m:
        return None
    base = Path(cmd_path).parent
    script = base.joinpath(*m.group(1).split("\\"))
    if not script.is_file():
        return None
    local_node = base / "node.exe"
    node = str(local_node) if local_node.is_file() else which("node")
    if not node:
        return None
    return [node, str(script)]


def resolve_binary(
    model: str,
    config: BridgeConfig,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    short, default_name = MODEL_CLI[model]
    explicit = config.binaries.get(model)
    path = explicit or which(default_name)
    if not path:
        raise CliUnavailableError(
            f"{default_name} binary not found on PATH (set CLI_BRIDGE_{short}_BIN)"
        )
    if os.name == "nt" and path.lower().endswith((".cmd", ".bat")):
        unwrapped = _unwrap_npm_shim(path, which)
        if unwrapped is None:
            raise CliUnavailableError(
                f"{path} is a batch shim the bridge cannot unwrap; set CLI_BRIDGE_{short}_BIN "
                "to the CLI's .exe or .js entry point"
            )
        return unwrapped
    return [path]


# ---------------------------------------------------------------- argv


def build_invocation(
    model: str, prompt: str, tmpdir: str, config: BridgeConfig, binary: Sequence[str]
) -> Invocation:
    """The exact command for one call. Prompt goes on stdin where the CLI allows it."""
    exe = list(binary)
    if model == "cli-codex":
        argv = exe + [
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            # plugins/apps carry their own MCP servers, which --ignore-user-config leaves on
            "--disable",
            "plugins",
            "--disable",
            "apps",
            # no AGENTS.md from a parent repo (the temp dir sits under $HOME)
            "-c",
            "project_doc_max_bytes=0",
            "-s",
            "read-only",
            "-C",
            tmpdir,
            "-o",
            os.path.join(tmpdir, "last.txt"),
            "-",
        ]
        return Invocation(argv=argv, stdin=prompt)
    if model == "cli-copilot":
        if len(prompt) > COPILOT_MAX_PROMPT_CHARS:
            raise BadRequestError(
                "prompt_too_long",
                f"cli-copilot takes the prompt in argv; {len(prompt)} chars > {COPILOT_MAX_PROMPT_CHARS}",
            )
        # A leading '-' would be read as an option, not as the prompt.
        if prompt.startswith("-"):
            prompt = " " + prompt
        argv = exe + [
            "-p",
            prompt,
            "--output-format",
            "json",
            "-s",
            "--no-ask-user",
            "--stream",
            "off",
            "--no-custom-instructions",
            "--disable-builtin-mcps",
            "--no-color",
            "--max-ai-credits",
            config.copilot_max_credits,
            "-C",
            tmpdir,
        ]
        return Invocation(argv=argv, stdin=None)
    if model == "cli-claude":
        argv = exe + ["-p"]
        env_set = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
        if config.claude_api_key:
            argv.append("--bare")
            env_set["ANTHROPIC_API_KEY"] = config.claude_api_key
        argv += [
            "--output-format",
            "json",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--system-prompt",
            CLAUDE_SYSTEM_PROMPT,
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--disallowedTools",
            "*",
            "--max-budget-usd",
            config.claude_max_budget_usd,
        ]
        return Invocation(argv=argv, stdin=prompt, env_set=env_set)
    raise KeyError(model)


# ---------------------------------------------------------------- process


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=30,
        )
    else:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass


def run_subprocess(
    argv: Sequence[str], stdin: str | None, cwd: str, env: Mapping[str, str], timeout: float
) -> ProcResult:
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **kwargs,
    )
    try:
        out, err = proc.communicate(
            input=stdin.encode("utf-8") if stdin is not None else None, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        proc.communicate(timeout=30)
        raise CliTimeoutError(f"{Path(argv[0]).name} exceeded {timeout:g}s") from None
    return ProcResult(
        returncode=proc.returncode,
        stdout=out.decode("utf-8", errors="replace"),
        stderr=err.decode("utf-8", errors="replace"),
    )


def child_env(base: Mapping[str, str], env_set: Mapping[str, str]) -> dict[str, str]:
    env = {k: v for k, v in base.items() if k not in _CHILD_ENV_DROP}
    env.update(env_set)
    return env


class CliRunner:
    def __init__(
        self,
        config: BridgeConfig,
        exec_fn: ExecFn = run_subprocess,
        which: Callable[[str], str | None] = shutil.which,
        base_env: Mapping[str, str] | None = None,
    ):
        self.config = config
        self.exec_fn = exec_fn
        self.which = which
        self.base_env = os.environ if base_env is None else base_env

    def prepare(self, model: str, messages: Sequence[Mapping]) -> str:
        """Validate before queueing: bad requests fail fast, without a slot."""
        if model not in MODELS:
            raise KeyError(model)
        return flatten_messages(messages)

    def _run_sync(self, model: str, prompt: str) -> Completion:
        binary = resolve_binary(model, self.config, self.which)
        Path(self.config.workdir).mkdir(parents=True, exist_ok=True)
        tmpdir = tempfile.mkdtemp(prefix=f"{model}-", dir=self.config.workdir)
        try:
            inv = build_invocation(model, prompt, tmpdir, self.config, binary)
            proc = self.exec_fn(
                inv.argv,
                inv.stdin,
                tmpdir,
                child_env(self.base_env, inv.env_set),
                self.config.timeout_s,
            )
            try:
                if model == "cli-codex":
                    last_path = Path(tmpdir) / "last.txt"
                    last = (
                        last_path.read_text(encoding="utf-8", errors="replace")
                        if last_path.is_file()
                        else None
                    )
                    return parse_codex(proc.stdout, last)
                if model == "cli-copilot":
                    return parse_copilot(proc.stdout)
                return parse_claude(proc.stdout)
            except CliOutputError as exc:
                lines = [l.strip() for l in proc.stderr.splitlines() if l.strip()]
                if proc.returncode != 0 and lines and is_unavailable_message(lines[-1]):
                    # e.g. copilot: 'Error: No supported model available', exit 1
                    raise CliUnavailableError(lines[-1]) from exc
                tail = proc.stderr.strip()[-400:]
                raise CliOutputError(
                    f"{exc} (exit {proc.returncode}; stderr tail: {tail!r})"
                ) from exc
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    async def run(self, model: str, prompt: str) -> Completion:
        return await asyncio.to_thread(self._run_sync, model, prompt)

    # ------------------------------------------------------------ health

    def _login_sync(self, model: str) -> dict:
        try:
            binary = resolve_binary(model, self.config, self.which)
        except CliUnavailableError as exc:
            return {"binary": None, "login": "unknown", "detail": str(exc)}
        info: dict = {"binary": binary[-1], "login": "unknown"}
        if model == "cli-copilot":
            # copilot has no non-interactive login-status command; a call answers it.
            return info
        argv = binary + (["login", "status"] if model == "cli-codex" else ["auth", "status"])
        cwd = self.config.workdir
        Path(cwd).mkdir(parents=True, exist_ok=True)
        try:
            res = self.exec_fn(argv, None, cwd, child_env(self.base_env, {}), 30.0)
        except (CliTimeoutError, OSError) as exc:
            info["detail"] = str(exc)
            return info
        text = (res.stdout + "\n" + res.stderr).strip()
        if model == "cli-codex":
            info["login"] = "logged_in" if res.returncode == 0 and "Logged in" in text else "logged_out"
        else:
            info["login"] = "logged_in" if '"loggedIn": true' in text else "logged_out"
        return info

    async def login_status(self) -> dict:
        results = await asyncio.gather(
            *(asyncio.to_thread(self._login_sync, m) for m in MODELS)
        )
        return dict(zip(MODELS, results))

