"""Where Loci's own model calls go: one OpenAI-compatible endpoint, one client (``loci.litellm_client``).

With a LiteLLM proxy configured (``LOCI_LITELLM_PROXY_URL`` or ``[llm].url``) the local model names go to it.
Without one, and for any other model name (an Ollama tag), the call goes to Ollama's own ``/v1``.

Only names in ``local_models`` (``[llm].local_models`` / ``LOCI_LLM_LOCAL_MODELS``) are ever sent to the proxy, so a
role mapped to a group that can reach a cloud model is ignored. Ollama lifecycle calls are in ``ollama_admin``.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

_REPO = Path(__file__).resolve().parent.parent
if (_REPO / "loci" / "litellm_client.py").is_file() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))     # this checkout's library, for entry points started from mcp/

import backends  # noqa: E402
from loci import litellm_client  # noqa: E402

# Every importer of this module is Loci itself (the server, decide, teacher_pilot, ... and their __main__s): its cwd
# is the deploy checkout, not the caller's work, so its calls must not claim that checkout's branch as their
# x-loci-session (the proxy's merge labeller would credit it). An explicit session (LOCI_SESSION, `session=`) still
# goes out. The plain library client (a CLI tool importing loci.litellm_client alone) keeps deriving.
litellm_client.SESSION_FROM_CWD = False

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


ANY_MODEL = "*"      # backing_tags: a proxied call whose Ollama tag cannot be learned


def backing_tags(model: str) -> set:
    """The Ollama tags a proxied call to ``model`` can load (``model_lease`` must not evict them).

    ``[llm.model_tags].<model>`` wins; else the proxy's ``/v1/model/info``. set() for a name that is not proxied,
    {ANY_MODEL} when the tags cannot be learned."""
    url = proxy_url()
    if not url or model not in local_models():
        return set()
    tags = backends._cfg_nested("llm", "model_tags", model, None)
    if isinstance(tags, str):
        tags = [tags]
    if not tags:
        try:
            info = litellm_client.get_json(litellm_client.endpoint_url(url, "/v1/model/info"),
                                           api_key=proxy_key(), timeout=3.0)
            tags = []
            for d in info.get("data") or []:
                provider, _, tag = str((d.get("litellm_params") or {}).get("model") or "").partition("/")
                if d.get("model_name") == model and provider in ("ollama", "ollama_chat"):
                    tags.append(tag)
        except Exception as exc:
            logger.warning("llm_gateway: cannot learn the Ollama tags behind %r: %r", model, exc)
    if not tags:
        return {ANY_MODEL}
    # Ollama reports an untagged name as ``name:latest``.
    return {str(t) for t in tags} | {f"{t}:latest" for t in tags if ":" not in str(t)}


@dataclass(frozen=True)
class Target:
    base: str
    model: str
    api_key: str = ""
    proxied: bool = False
    headers: dict = field(default_factory=dict)
    # Where to go when the proxy cannot be connected to: a direct Ollama target, or None.
    fallback: Optional[Callable[[], Optional["Target"]]] = field(default=None, compare=False)

    @property
    def metadata(self) -> Optional[dict]:
        # The proxy's callbacks neither ground nor write back a call marked internal.
        return {"loci_internal_call": True} if self.proxied else None


def chat_target(model: str, ollama_base: Union[str, Callable[[], str], None] = None) -> Target:
    if ollama_base is None:
        ollama_base = ollama_gen_base
    def base() -> str:
        return (ollama_base() if callable(ollama_base) else ollama_base) or ""

    def direct() -> Optional[Target]:
        # A safety role's own group must not be answered by the generation model (see ollama_guardian_model).
        own = {role_model("guardian"), role_model("redteam")} - {role_model("gen"), role_model("verify")}
        if model in own:
            return None
        # A local Ollama tag only: an Ollama "cloud" tag would send the prompt off the machine.
        url, tag = base(), backends.ollama_gen_tag()
        return Target(url, tag) if url and tag and "cloud" not in tag.lower() else None

    url = proxy_url()
    if url and model in local_models():
        return Target(url, model, proxy_key(), True, fallback=direct)
    return Target(base(), model)


def embed_target(ollama_base: str, model: str, headers: Optional[dict] = None) -> Target:
    """``model``/``ollama_base`` are what the caller uses without a proxy. The proxy's embedding group is used only
    if it matches: ``model`` is nomic-embed-text, or an embed model is configured for the proxy. Anything else would
    put vectors from a different model into the existing collections."""
    direct = Target(ollama_base or "", model, headers=dict(headers or {}))
    name = role_model("embed", default="embedding" if model in _NOMIC else "")
    if name:
        # Only the "embedding" group is known to be nomic, so only it may fall back to Ollama's nomic.
        same = name == "embedding" and model in _NOMIC and direct.base
        return Target(proxy_url(), name, proxy_key(), True, fallback=(lambda: direct) if same else None)
    return direct


def fallback_target(target: Target, why: object) -> Optional[Target]:
    """The direct Ollama target for an unconnectable proxy, logged; None when there is none."""
    alt = target.fallback() if target.fallback else None
    if alt is not None:
        logger.warning("llm_gateway: proxy %s unreachable (%r); using Ollama %s at %s",
                       target.base, why, alt.model, alt.base)
    return alt


def _send(target: Target, call: Callable[[Target], object]):
    """``call(target)``; when the proxy cannot be connected to, ``call`` the fallback. An HTTP status or a read
    timeout is an answer from a running proxy and is raised."""
    if not target.base:
        # The client would otherwise default an empty base to the proxy, past the local_models allow-list.
        raise ValueError(f"no LLM endpoint for model {target.model!r}: it is not a proxy model and no Ollama URL")
    try:
        return call(target), None
    except (urllib.error.URLError, ConnectionError) as exc:
        alt = fallback_target(target, exc)
        if alt is None:
            raise
    try:
        import model_lease
        guard = model_lease.inflight(alt.model)
    except Exception:
        guard = contextlib.nullcontext()
    with guard:
        return call(alt), alt.model


def chat(target: Target, prompt: str, *, max_tokens: Optional[int] = None, temperature: Optional[float] = None,
         timeout: Optional[float] = None, json_mode: bool = False, think: Optional[bool] = None,
         keep_alive: Optional[str] = None) -> "litellm_client.LiteLLMResponse":
    """One single-turn completion. Raises on any failure.

    After a fallback ``response.raw["loci_fallback_model"]`` names the Ollama tag that answered."""
    def complete(t: Target):
        extra: dict = {}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        # Recompute for each attempt so an Ollama fallback keeps its own options.
        if not (t.proxied and t.model in ("dory-chips-q4", "dory-chips-bf16")):
            if think is False:
                extra["reasoning_effort"] = "none"
            if keep_alive is not None:
                extra["keep_alive"] = keep_alive
        return litellm_client.call_litellm_proxy(
            t.model, [{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature,
            metadata=t.metadata, extra_body=extra, base_url=t.base, api_key=t.api_key, timeout=timeout)

    response, fallback_model = _send(target, complete)
    if fallback_model:
        response.raw["loci_fallback_model"] = fallback_model
    return response


def embed(target: Target, texts: list, *, timeout: Optional[float] = None) -> list:
    """One vector per text. Raises on any failure."""
    return _send(target, lambda t: litellm_client.create_embeddings(
        t.model, texts, base_url=t.base, api_key=t.api_key, timeout=timeout, metadata=t.metadata,
        headers=t.headers))[0]
