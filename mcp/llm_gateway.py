"""Where Loci's own model calls go: one OpenAI-compatible endpoint, one client (``loci.litellm_client``).

With a LiteLLM proxy configured (``LOCI_LITELLM_PROXY_URL`` or ``[llm].url``) the local model names go to it.
Without one, and for any other model name (an Ollama tag), the call goes to Ollama's own ``/v1``.

Only names in ``local_models`` (``[llm].local_models`` / ``LOCI_LLM_LOCAL_MODELS``) are ever sent to the proxy, so a
role mapped to a group that can reach a cloud model is ignored. Ollama lifecycle calls are in ``ollama_admin``.
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

_REPO = Path(__file__).resolve().parent.parent
if (_REPO / "loci" / "litellm_client.py").is_file() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))     # this checkout's library, for entry points started from mcp/

import backends  # noqa: E402
from loci import litellm_client  # noqa: E402

logger = logging.getLogger("loci-mcp.llm_gateway")

DEFAULT_LOCAL_MODELS = ("loci-local", "embedding")
_ROLE_DEFAULTS = {"gen": "loci-local", "verify": "loci-local", "embed": "embedding"}
_NOMIC = ("nomic-embed-text", "nomic-embed-text:latest")   # what the "embedding" group serves
_warned: set = set()


def proxy_url() -> str:
    """The configured proxy, or "" when there is none."""
    return str(os.environ.get("LOCI_LITELLM_PROXY_URL") or backends._cfg("llm", "url", "") or "").rstrip("/")


def proxy_key() -> str:
    return str(os.environ.get("LOCI_LITELLM_API_KEY") or backends._cfg("llm", "api_key", "") or "")


def local_models() -> set:
    raw = os.environ.get("LOCI_LLM_LOCAL_MODELS") or backends._cfg("llm", "local_models", None) or DEFAULT_LOCAL_MODELS
    items = raw.split(",") if isinstance(raw, str) else raw
    return {str(m).strip() for m in items if str(m).strip()}


def role_model(role: str, *, default: Optional[str] = None) -> str:
    """The proxy model for ``role``, or "" (no proxy, or the role stays on Ollama).

    ``LOCI_LLM_MODEL_<ROLE>`` -> ``[llm.models].<role>`` -> loci-local (gen, verify) / embedding (embed)."""
    if not proxy_url():
        return ""
    local = local_models()
    name = str(os.environ.get(f"LOCI_LLM_MODEL_{role.upper()}") or backends._cfg_nested("llm", "models", role, "") or "")
    if name and name not in local:
        if (role, name) not in _warned:
            _warned.add((role, name))
            logger.warning("llm_gateway: [llm.models].%s=%r ignored: not listed in [llm].local_models", role, name)
        name = ""
    if not name:
        name = _ROLE_DEFAULTS.get(role, "") if default is None else default
    return name if name in local else ""


def ollama_gen_base() -> str:
    """Ollama's generation endpoint (not necessarily the embedding one), or ""."""
    try:
        return backends.ollama_gen_url() or ""
    except Exception as exc:
        logger.debug("llm_gateway: no Ollama generation URL: %r", exc)
        return ""


@dataclass(frozen=True)
class Target:
    base: str
    model: str
    api_key: str = ""
    proxied: bool = False
    headers: dict = field(default_factory=dict)

    @property
    def metadata(self) -> Optional[dict]:
        # The proxy's callbacks neither ground nor write back a call marked internal.
        return {"loci_internal_call": True} if self.proxied else None


def chat_target(model: str, ollama_base: Union[str, Callable[[], str], None] = None) -> Target:
    if ollama_base is None:
        ollama_base = ollama_gen_base
    url = proxy_url()
    if url and model in local_models():
        return Target(url, model, proxy_key(), True)
    return Target((ollama_base() if callable(ollama_base) else ollama_base) or "", model)


def embed_target(ollama_base: str, model: str, headers: Optional[dict] = None) -> Target:
    """``model``/``ollama_base`` are what the caller uses without a proxy. The proxy's embedding group is used only
    if it matches: ``model`` is nomic-embed-text, or an embed model is configured for the proxy. Anything else would
    put vectors from a different model into the existing collections."""
    name = role_model("embed", default="embedding" if model in _NOMIC else "")
    if name:
        return Target(proxy_url(), name, proxy_key(), True)
    return Target(ollama_base or "", model, headers=dict(headers or {}))


def chat(target: Target, prompt: str, *, max_tokens: Optional[int] = None, temperature: Optional[float] = None,
         timeout: Optional[float] = None, json_mode: bool = False, think: Optional[bool] = None,
         keep_alive: Optional[str] = None) -> "litellm_client.LiteLLMResponse":
    """One single-turn completion. Raises on any failure."""
    extra: dict = {}
    if json_mode:
        extra["response_format"] = {"type": "json_object"}
    if think is False:
        extra["reasoning_effort"] = "none"     # what Ollama's /v1 takes for think=False
    if keep_alive is not None:
        extra["keep_alive"] = keep_alive
    return litellm_client.call_litellm_proxy(
        target.model, [{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature,
        metadata=target.metadata, extra_body=extra, base_url=target.base, api_key=target.api_key, timeout=timeout)


def embed(target: Target, texts: list, *, timeout: Optional[float] = None) -> list:
    """One vector per text. Raises on any failure."""
    return litellm_client.create_embeddings(target.model, texts, base_url=target.base, api_key=target.api_key,
                                            timeout=timeout, metadata=target.metadata, headers=target.headers)
