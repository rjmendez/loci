"""Bridge configuration, read once from the environment.

Every knob is an environment variable so the PowerShell launcher can load them
from ``~/.config/cli-bridge/cli-bridge.env`` without the values ever appearing
on a command line.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

MODELS: tuple[str, ...] = ("cli-codex", "cli-copilot", "cli-claude")

# model id -> (short name used in env var suffixes, default binary name)
MODEL_CLI: dict[str, tuple[str, str]] = {
    "cli-codex": ("CODEX", "codex"),
    "cli-copilot": ("COPILOT", "copilot"),
    "cli-claude": ("CLAUDE", "claude"),
}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4020
DEFAULT_MAX_INFLIGHT = 2
DEFAULT_QUEUE_TIMEOUT_S = 30.0
DEFAULT_TIMEOUT_S = 600.0
# copilot 1.0.129 rejects anything lower: 'Use at least 30 AI credits.'
DEFAULT_COPILOT_MAX_CREDITS = "30"
DEFAULT_CLAUDE_MAX_BUDGET_USD = "0.50"


class ConfigError(Exception):
    """The environment does not describe a bridge that may start."""


def _default_workdir() -> str:
    return str(Path.home() / "tmp" / "cli-bridge" / "runtime")


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be > 0, got {raw!r}")
    return value


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ConfigError(f"{name} must be >= 1, got {raw!r}")
    return value


@dataclass(frozen=True)
class BridgeConfig:
    api_key: str
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    workdir: str = field(default_factory=_default_workdir)
    timeout_s: float = DEFAULT_TIMEOUT_S
    queue_timeout_s: float = DEFAULT_QUEUE_TIMEOUT_S
    max_inflight: Mapping[str, int] = field(
        default_factory=lambda: {m: DEFAULT_MAX_INFLIGHT for m in MODELS}
    )
    copilot_max_credits: str = DEFAULT_COPILOT_MAX_CREDITS
    claude_max_budget_usd: str = DEFAULT_CLAUDE_MAX_BUDGET_USD
    claude_api_key: str | None = None
    # model id -> explicit binary path (CLI_BRIDGE_<X>_BIN); None = resolve on PATH
    binaries: Mapping[str, str | None] = field(
        default_factory=lambda: {m: None for m in MODELS}
    )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BridgeConfig":
        env = os.environ if env is None else env
        api_key = env.get("CLI_BRIDGE_API_KEY", "").strip()
        if not api_key:
            raise ConfigError("CLI_BRIDGE_API_KEY is not set; refusing to start without auth")
        max_inflight = {
            model: _int(env, f"CLI_BRIDGE_MAX_INFLIGHT_{short}", DEFAULT_MAX_INFLIGHT)
            for model, (short, _) in MODEL_CLI.items()
        }
        binaries = {
            model: (env.get(f"CLI_BRIDGE_{short}_BIN") or None)
            for model, (short, _) in MODEL_CLI.items()
        }
        return cls(
            api_key=api_key,
            host=env.get("CLI_BRIDGE_HOST") or DEFAULT_HOST,
            port=_int(env, "CLI_BRIDGE_PORT", DEFAULT_PORT),
            workdir=env.get("CLI_BRIDGE_WORKDIR") or _default_workdir(),
            timeout_s=_float(env, "CLI_BRIDGE_TIMEOUT_S", DEFAULT_TIMEOUT_S),
            queue_timeout_s=_float(env, "CLI_BRIDGE_QUEUE_TIMEOUT_S", DEFAULT_QUEUE_TIMEOUT_S),
            max_inflight=max_inflight,
            copilot_max_credits=env.get("CLI_BRIDGE_COPILOT_MAX_CREDITS") or DEFAULT_COPILOT_MAX_CREDITS,
            claude_max_budget_usd=env.get("CLI_BRIDGE_CLAUDE_MAX_BUDGET_USD") or DEFAULT_CLAUDE_MAX_BUDGET_USD,
            claude_api_key=(env.get("CLI_BRIDGE_CLAUDE_API_KEY") or "").strip() or None,
            binaries=binaries,
        )
