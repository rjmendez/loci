"""cli-bridge: OpenAI-compatible chat completions served by the codex, copilot
and claude CLIs. See docs/CLI_BRIDGE.md."""
from .config import MODELS, BridgeConfig, ConfigError

__all__ = ["MODELS", "BridgeConfig", "ConfigError", "main"]


def main() -> None:
    import uvicorn

    from .app import create_app

    config = BridgeConfig.from_env()
    if config.host not in ("127.0.0.1", "::1", "localhost"):
        raise ConfigError(f"CLI_BRIDGE_HOST={config.host!r}: the bridge binds loopback only")
    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level="info")
