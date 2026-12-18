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
the machine), caps the validation calls per run and counts them. A failed
call fails open: the library treats it as "no conflict" and the pair stays
untouched.

Concurrency: the settings are module globals of the detector (and
``beam._CONFLICT_PAIR_BUDGET``), so ``conflict_validation`` holds
``consolidation_cap._LOCK`` (re-entrant) from patching to restoring. Two
overlapping runs used to save each other's patched values as "originals"
and leave the detector enabled, with the key and a dead wrapper, for good.

What counts as validated: the library returns ``(False, 0.0, None)`` both for
a real "no conflict" and for a transport failure or a reply that does not
parse into a verdict. The wrapper sees the raw reply, so a pair counts as
``validated`` only when the reply parses under the library's own rules;
otherwise it is ``failed`` (``transport_errors``: no reply;
``parse_errors``: a reply that is not a verdict; ``validate_errors``: the
validator raised).

Budget: ``CallBudget`` is the cap; pass one budget to several
``conflict_validation`` calls (one per bank) to share it across a run.

Cost log: on every parsed verdict the library calls
``mnemosyne.core.cost_log.log_cost(db_path=...)``. Inside a sleep it passes the
bank's DB (``cost_entries`` table there); ``preview_conflicts`` passes
``cost_db`` through, and with ``cost_db=None`` the library writes
``~/.mnemosyne/data/cost_log.db``. The scheduled runner points it at a
Loci-owned file next to its log.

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
import json
import math
import os
import re
import threading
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
class CallBudget:
    """Validation calls allowed per run; share one across banks."""
    limit: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


@dataclass
class ConflictLLMStats:
    enabled: bool
    model: str
    max_calls: int
    calls: int = 0              # validations attempted (each spends one budget call)
    validated: int = 0          # replies that parsed into a verdict
    failed: int = 0             # transport_errors + parse_errors + validate_errors
    transport_errors: int = 0
    parse_errors: int = 0
    validate_errors: int = 0
    confirmed: int = 0
    skipped_cap: int = 0

    def as_dict(self) -> dict:
        return {"enabled": self.enabled, "model": self.model, "max_calls": self.max_calls,
                "calls": self.calls, "validated": self.validated, "failed": self.failed,
                "transport_errors": self.transport_errors, "parse_errors": self.parse_errors,
                "validate_errors": self.validate_errors, "confirmed": self.confirmed,
                "skipped_cap": self.skipped_cap}


def reply_is_verdict(raw: Any) -> bool:
    """Whether a raw completion parses into a verdict under the rules of
    mnemosyne 4.0.0 ``validate_conflict_pair`` (fence strip, JSON object,
    bool ``is_conflict``, finite ``confidence`` in [0, 1], ``correct_fact``
    str or null)."""
    if not isinstance(raw, str):
        return False
    text = raw.strip()
    if text.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if m:
            text = m.group(1)
    try:
        data = json.loads(text)
    except ValueError:
        return False
    if not isinstance(data, dict) or type(data.get("is_conflict")) is not bool:
        return False
    conf: Any = data.get("confidence")
    fact = data.get("correct_fact")
    if type(conf) not in (int, float) or not math.isfinite(conf) or not 0 <= conf <= 1:
        return False
    return fact is None or isinstance(fact, str)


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


def _run_lock() -> Any:
    import consolidation_cap
    return consolidation_cap.run_lock()


@contextmanager
def conflict_validation(cfg: ConflictLLMConfig, detector: Any, beam_module: Any = None,
                        budget: Optional[CallBudget] = None) -> Iterator[ConflictLLMStats]:
    """Configure ``detector`` (mnemosyne.core.llm_conflict_detector) for one run,
    holding the consolidation run lock throughout (``consolidation_cap.run_lock``:
    raises ConsolidationBusy after its timeout instead of waiting unbounded)."""
    with _run_lock():
        with _conflict_validation(cfg, detector, beam_module, budget) as stats:
            yield stats


@contextmanager
def _conflict_validation(cfg: ConflictLLMConfig, detector: Any, beam_module: Any,
                         budget: Optional[CallBudget]) -> Iterator[ConflictLLMStats]:
    global _ACTIVE
    budget = budget if budget is not None else CallBudget(cfg.max_calls)
    stats = ConflictLLMStats(enabled=cfg.enabled, model=cfg.model, max_calls=budget.limit)
    seen = threading.local()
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
        seen.reply = out
        return out

    def validate(older, newer, *a, **k):
        if budget.used >= budget.limit:
            stats.skipped_cap += 1
            return False, 0.0, None
        budget.used += 1
        stats.calls += 1
        seen.reply = None
        try:
            verdict = orig_validate(older, newer, *a, **k)
        except Exception:
            stats.failed += 1
            stats.validate_errors += 1
            return False, 0.0, None
        reply = seen.reply
        if not reply:
            stats.failed += 1
            stats.transport_errors += 1
        elif not reply_is_verdict(reply[0]):
            stats.failed += 1
            stats.parse_errors += 1
        else:
            stats.validated += 1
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
                beam_module._CONFLICT_PAIR_BUDGET = budget.remaining
        _ACTIVE = stats
        yield stats
    finally:
        _ACTIVE = None
        for n, v in saved.items():
            setattr(detector, n, v)
        if saved_budget is not None:
            beam_module._CONFLICT_PAIR_BUDGET = saved_budget


def preview_conflicts(bm: Any, planned_summaries: list[dict], detector: Any,
                      cost_db: Optional[Path] = None) -> dict:
    """Report-mode preview: run the library's pair heuristics on each planned
    chunk and, when Loci's validation is on (inside an enabled
    ``conflict_validation``), ask the LLM about the pairs (up to the cap).
    Nothing in the bank is invalidated or written; the library's cost entry
    for each verdict goes to ``cost_db`` (see the module docstring)."""
    pairs_detected = validated = failed = would = 0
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
        # Only Loci's own, accounted validation: the detector may also be
        # switched on by MNEMOSYNE_* env with no wrapper to count its calls.
        if stats is None or not stats.enabled:
            continue
        for older, newer in pairs:
            v0, f0 = stats.validated, stats.failed
            verdict = detector.validate_conflict_pair(
                rows[older]["content"], rows[newer]["content"], "default", cost_db)
            if stats.validated > v0:
                validated += 1
                if verdict and verdict[0] is True:
                    would += 1
            elif stats.failed > f0:
                failed += 1
    return {"pairs_detected": pairs_detected, "pairs_validated": validated,
            "pairs_failed": failed, "would_invalidate": would}
