"""Mnemosyne's sleep-time LLM conflict validation, pointed at the LiteLLM proxy.

mnemosyne-memory 4.0.0 (``mnemosyne.core.llm_conflict_detector``) validates
the heuristic conflict pairs a sleep pass finds when
``MNEMOSYNE_LLM_CONFLICT_DETECTION`` is on, posting to
``$MNEMOSYNE_CONFLICT_LLM_BASE_URL/chat/completions`` with
``MNEMOSYNE_CONFLICT_LLM_MODEL`` and ``MNEMOSYNE_CONFLICT_LLM_API_KEY``. Two
things keep the env vars alone from working here:

* they are read once at import, and
* ``conflict_endpoint_is_safe`` refuses to send a key over plain http, while
  the LiteLLM proxy is ``http://127.0.0.1:4000`` behind its master key.

``conflict_validation`` sets the detector module's settings for the duration
of one run, allows plain http only for loopback hosts (the key never leaves
the machine), caps the validation calls per run and counts calls, transport
errors and confirmed conflicts. A failed call fails open: the library treats
it as "no conflict" and the pair stays untouched.

Settings (env): LOCI_CONFLICT_LLM (1/true to enable),
LOCI_CONFLICT_LLM_BASE_URL (default LOCI_LITELLM_PROXY_URL),
LOCI_CONFLICT_LLM_MODEL (default simple-tier),
LOCI_CONFLICT_LLM_MAX_PER_RUN (default 20), key from
LOCI_CONFLICT_LLM_API_KEY, else LOCI_LITELLM_API_KEY, else LITELLM_MASTER_KEY
in LOCI_LITELLM_ENV_FILE (default %LOCALAPPDATA%\\litellm\\.env), the file
start_loci.ps1 reads.
"""
from __future__ import annotations

import ipaddress
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional
from urllib.parse import urlsplit

DEFAULT_MODEL = "simple-tier"
DEFAULT_MAX_CALLS = 20
_TRUE = ("1", "true", "yes", "on")


class ConflictLLMConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ConflictLLMConfig:
    enabled: bool
    base_url: str
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    max_calls: int = DEFAULT_MAX_CALLS

    def public(self) -> dict:
        return {"enabled": self.enabled, "base_url": self.base_url, "model": self.model,
                "max_calls": self.max_calls, "api_key_set": bool(self.api_key)}


def _default_env_file(env: Mapping[str, str]) -> Path:
    base = env.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local")
    return Path(base) / "litellm" / ".env"


def key_from_env_file(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    m = re.search(r"^\s*LITELLM_MASTER_KEY\s*=\s*(.+?)\s*$", text, re.MULTILINE)
    return m.group(1).strip("\"'") if m else ""


def config_from_env(env: Mapping[str, str] = os.environ) -> ConflictLLMConfig:
    enabled = str(env.get("LOCI_CONFLICT_LLM", "")).strip().lower() in _TRUE
    base = (env.get("LOCI_CONFLICT_LLM_BASE_URL") or env.get("LOCI_LITELLM_PROXY_URL")
            or "http://127.0.0.1:4000").rstrip("/")
    raw = env.get("LOCI_CONFLICT_LLM_MAX_PER_RUN")
    max_calls = DEFAULT_MAX_CALLS
    if raw is not None and raw.strip() != "":
        try:
            max_calls = int(raw.strip())
        except ValueError:
            max_calls = 0
        if max_calls < 1:
            raise ConflictLLMConfigError(
                f"LOCI_CONFLICT_LLM_MAX_PER_RUN must be a positive integer, got {raw!r}")
    key = env.get("LOCI_CONFLICT_LLM_API_KEY") or env.get("LOCI_LITELLM_API_KEY") or ""
    if not key:
        path = env.get("LOCI_LITELLM_ENV_FILE")
        key = key_from_env_file(Path(path) if path else _default_env_file(env))
    return ConflictLLMConfig(enabled=enabled, base_url=base, api_key=key,
                             model=env.get("LOCI_CONFLICT_LLM_MODEL") or DEFAULT_MODEL,
                             max_calls=max_calls)


@dataclass
class ConflictLLMStats:
    enabled: bool
    model: str
    max_calls: int
    calls: int = 0
    errors: int = 0
    confirmed: int = 0
    skipped_cap: int = 0

    def as_dict(self) -> dict:
        return {"enabled": self.enabled, "model": self.model, "max_calls": self.max_calls,
                "calls": self.calls, "errors": self.errors, "confirmed": self.confirmed,
                "skipped_cap": self.skipped_cap}


_ACTIVE: Optional[ConflictLLMStats] = None


def _is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@contextmanager
def conflict_validation(cfg: ConflictLLMConfig, detector: Any,
                        beam_module: Any = None) -> Iterator[ConflictLLMStats]:
    """Configure ``detector`` (mnemosyne.core.llm_conflict_detector) for one run."""
    global _ACTIVE
    stats = ConflictLLMStats(enabled=cfg.enabled, model=cfg.model, max_calls=cfg.max_calls)
    names = ("LLM_CONFLICT_DETECTION_ENABLED", "CONFLICT_LLM_BASE_URL", "CONFLICT_LLM_API_KEY",
             "CONFLICT_LLM_MODEL", "conflict_endpoint_is_safe", "_call_conflict_llm_with_retry",
             "validate_conflict_pair")
    saved = {n: getattr(detector, n) for n in names}
    saved_budget = getattr(beam_module, "_CONFLICT_PAIR_BUDGET", None)
    orig_safe = saved["conflict_endpoint_is_safe"]
    orig_call = saved["_call_conflict_llm_with_retry"]
    orig_validate = saved["validate_conflict_pair"]

    def safe() -> bool:
        if orig_safe():
            return True
        try:
            parts = urlsplit(detector.CONFLICT_LLM_BASE_URL or "")
        except (TypeError, ValueError):
            return False
        return (parts.scheme == "http" and _is_loopback(parts.hostname)
                and not parts.username and not parts.password)

    def call(prompt, *a, **k):
        try:
            out = orig_call(prompt, *a, **k)
        except Exception:
            out = None
        if out is None:
            stats.errors += 1
        return out

    def validate(older, newer, *a, **k):
        if stats.calls >= cfg.max_calls:
            stats.skipped_cap += 1
            return False, 0.0, None
        stats.calls += 1
        try:
            verdict = orig_validate(older, newer, *a, **k)
        except Exception:
            stats.errors += 1
            return False, 0.0, None
        if verdict and verdict[0] is True:
            stats.confirmed += 1
        return verdict

    try:
        # Disabled: leave the detector exactly as configured (e.g. by the
        # library's own MNEMOSYNE_* env vars).
        if cfg.enabled:
            detector.LLM_CONFLICT_DETECTION_ENABLED = True
            detector.CONFLICT_LLM_BASE_URL = cfg.base_url
            detector.CONFLICT_LLM_API_KEY = cfg.api_key
            detector.CONFLICT_LLM_MODEL = cfg.model
            detector.conflict_endpoint_is_safe = safe
            detector._call_conflict_llm_with_retry = call
            detector.validate_conflict_pair = validate
            if saved_budget is not None:
                beam_module._CONFLICT_PAIR_BUDGET = cfg.max_calls
        _ACTIVE = stats
        yield stats
    finally:
        _ACTIVE = None
        for n, v in saved.items():
            setattr(detector, n, v)
        if saved_budget is not None:
            beam_module._CONFLICT_PAIR_BUDGET = saved_budget


def preview_conflicts(bm: Any, planned_summaries: list[dict], detector: Any) -> dict:
    """Report-mode preview: run the library's pair heuristics on each planned
    chunk and, when validation is on, ask the LLM about the pairs (up to the
    cap). Nothing is invalidated or written."""
    pairs_detected = validated = would = 0
    stats = _ACTIVE
    for chunk in planned_summaries:
        ids = list(chunk.get("ids") or [])
        if len(ids) < 2:
            continue
        marks = ",".join("?" * len(ids))
        rows = {r["id"]: dict(r) for r in bm.conn.execute(
            f"SELECT id, content, timestamp, superseded_by FROM working_memory WHERE id IN ({marks})",
            ids)}
        ordered = [rows[i] for i in ids if i in rows]
        pairs = bm._detect_conflicts(ordered)
        pairs_detected += len(pairs)
        if not detector.LLM_CONFLICT_DETECTION_ENABLED:
            continue
        for older, newer in pairs:
            before = stats.calls if stats else 0
            verdict = detector.validate_conflict_pair(
                rows[older]["content"], rows[newer]["content"], "default")
            if stats is None or stats.calls > before:
                validated += 1
                if verdict and verdict[0] is True:
                    would += 1
    return {"pairs_detected": pairs_detected, "pairs_validated": validated,
            "would_invalidate": would}
