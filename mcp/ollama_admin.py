"""The Ollama-only operations: inventory, residency, load and unload. None has an OpenAI-compatible form.

Generation and embedding go through ``llm_gateway``; nothing here produces text or vectors."""
from __future__ import annotations

import json
import logging
import urllib.request
from typing import Optional

logger = logging.getLogger("loci-mcp.ollama_admin")


def http_json(url: str, body: Optional[dict] = None, timeout: float = 5.0) -> Optional[dict]:
    """GET (or POST ``body``) and parse the JSON object, or None on any failure."""
    try:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - operator-configured URL
            raw = resp.read().decode("utf-8", "replace")
        out = json.loads(raw) if raw.strip() else {}
        return out if isinstance(out, dict) else None
    except Exception as exc:
        logger.debug("ollama_admin: %s failed: %r", url, exc)
        return None


def tags(base_url: str, timeout: float = 5.0) -> Optional[dict]:
    """Installed models (``/api/tags``)."""
    return http_json(base_url.rstrip("/") + "/api/tags", timeout=timeout)


def ps(base_url: str, timeout: float = 5.0) -> Optional[dict]:
    """Resident models (``/api/ps``)."""
    return http_json(base_url.rstrip("/") + "/api/ps", timeout=timeout)


def set_keep_alive(base_url: str, name: str, keep_alive, *, embedding: bool, timeout: float) -> bool:
    """Load ``name`` (or, with ``keep_alive=0``, drop it) without generating anything."""
    if embedding:
        path, body = "/api/embed", {"model": name, "input": "warm" if keep_alive else "x", "keep_alive": keep_alive}
    else:
        path, body = "/api/generate", {"model": name, "prompt": "", "stream": False, "keep_alive": keep_alive}
    return http_json(base_url.rstrip("/") + path, body, timeout) is not None
