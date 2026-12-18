"""
Policy Adherence Confidence tracking.

Records whether policy enforcement actually changed model behavior:
- Was the requested model rewritten by tier routing?
- Did the rewritten call achieve similar r_cor (correctness)?
- Are policies being systematically bypassed?

Stored as JSONL per policy: ~/.loci/adherence/{policy_id}.jsonl

Written in production by ``litellm_call(policy_id=...)`` (mcp/tools/litellm_tools.py), whose rows carry
``context={"source": "litellm_call", "policy_applied": ..., "outcome": ...}``.  Only those rows, with
``policy_applied`` true and made by a transport-bound owner of the policy (``context.caller_bound``, see
``is_owner_row``), feed DRPG evolution (``loci.drpg.adherence_steps``); rows written through the
manual ``policy_adherence_record`` MCP tool have no source and are reported but never decide promotion.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import math

from loci.jsonl_bounds import MAX_FILE_ROWS, _rotations, append_bounded, tail_lines
from loci.policy import loci_home, validate_policy_id

#: ``context["source"]`` of the rows litellm_call writes: the only rows DRPG evolution reads.
PRODUCTION_SOURCE = "litellm_call"

#: Outcomes of a governed call the policy refused (the model never ran).  Recorded and counted apart, never graded:
#: a caller that breaks a policy must not be able to demote it for everyone.
REFUSAL_OUTCOMES = frozenset({"context_over_limit", "tier_forbids_model"})

#: Outcomes of a call that ran but whose failure says nothing about the policy, so they are counted apart and never
#: graded: "error" (the proxy raised: a bad caller parameter, or the proxy/provider down; neither is the policy's
#: choice, and an outage would otherwise demote every policy at once), "context_window_exceeded" (the provider's
#: structured rejection of the context as too long: the caller picks the model within the tier, the message count,
#: keys other than content and the token density, so any caller can provoke it), and "caller_max_tokens" (the call
#: failed while the caller capped max_tokens below GRADED_MAX_TOKENS_FLOOR, so the caller chose the truncation).
UNGRADED_OUTCOMES = frozenset({"error", "context_window_exceeded", "caller_max_tokens"})
GRADED_MAX_TOKENS_FLOOR = 256

#: caller_identity.caller_id() when the caller is not identified.  It owns nothing: a call recorded with it cannot
#: be labelled, since any other unidentified caller would share the identity.
UNKNOWN_CALLER = "unknown"

#: Files beside the governed rows: outcome labels and manual (policy_adherence_record) rows, each with its own
#: bounds, so neither can rotate governed rows out of the read window.
LABELS_SUBDIR = "labels"
MANUAL_SUBDIR = "manual"
#: Governed rows that are never graded, kept beside the graded file: refusals (no model ran) and calls by a caller
#: that is not a bound owner.  Their own file and bounds: a flood of them cannot rotate the owners' rows out.
UNOWNED_SUBDIR = "unowned"

KEEP_ROTATED_DEFAULT = 5
KEEP_ROTATED_ENV = "LOCI_ADHERENCE_KEEP_ROTATED"


def keep_rotated_default() -> int:
    """How many rotated files to keep per adherence file: $LOCI_ADHERENCE_KEEP_ROTATED (a positive integer), else 5."""
    raw = os.getenv(KEEP_ROTATED_ENV)
    try:
        value = int(raw) if raw is not None else KEEP_ROTATED_DEFAULT
    except ValueError:
        return KEEP_ROTATED_DEFAULT
    return value if value > 0 else KEEP_ROTATED_DEFAULT


def default_adherence_dir() -> Path:
    """$LOCI_ADHERENCE_DIR, else <LOCI_HOME or ~/.loci>/adherence, resolved at call time (never at import)."""
    override = os.getenv("LOCI_ADHERENCE_DIR")
    if override:
        return Path(override).expanduser()
    return loci_home() / "adherence"


def read_records(adherence_dir: Path, policy_id: str, limit: int = 100) -> List["PolicyAdherenceRecord"]:
    """The last ``limit`` records for *policy_id* under *adherence_dir*; creates nothing, [] when absent.

    A malformed line among them is skipped, so fewer than ``limit`` records can come back.
    """
    path = Path(adherence_dir) / f"{validate_policy_id(policy_id)}.jsonl"
    if not path.exists():
        return []
    records = []
    for raw in tail_lines(path, limit):
        try:
            records.append(PolicyAdherenceRecord.from_dict(json.loads(raw)))
        except (json.JSONDecodeError, TypeError):
            continue
    return records


def is_refusal(rec: "PolicyAdherenceRecord") -> bool:
    ctx = rec.context if isinstance(rec.context, dict) else {}
    return ctx.get("outcome") in REFUSAL_OUTCOMES


def is_ungraded(rec: "PolicyAdherenceRecord") -> bool:
    ctx = rec.context if isinstance(rec.context, dict) else {}
    return ctx.get("outcome") in UNGRADED_OUTCOMES


def is_governed(rec: "PolicyAdherenceRecord") -> bool:
    ctx = rec.context if isinstance(rec.context, dict) else {}
    return ctx.get("source") == PRODUCTION_SOURCE


def is_owner_row(rec: "PolicyAdherenceRecord", owners: Iterable[str]) -> bool:
    """Was *rec* made by a transport-bound caller (``context.caller_bound is True``) that is one of *owners*?
    Only such rows are graded: an unbound caller's id is self-asserted (HERMES_AGENT_ID or "unknown"), and any
    other bound caller is a stranger to the policy."""
    ctx = rec.context if isinstance(rec.context, dict) else {}
    caller = ctx.get("caller")
    return ctx.get("caller_bound") is True and isinstance(caller, str) and caller != UNKNOWN_CALLER \
        and caller in frozenset(owners)


def _label_value(r_cor: Any) -> Optional[float]:
    if isinstance(r_cor, bool) or not isinstance(r_cor, (int, float)) or not math.isfinite(r_cor):
        return None
    return float(r_cor) if 0.0 <= r_cor <= 1.0 else None


def read_labels(adherence_dir: Path, policy_id: str, limit: int = MAX_FILE_ROWS) -> List[Dict[str, Any]]:
    """The label lines ``{"call_id", "r_cor", "caller", "timestamp"}`` of *policy_id*, oldest first; [] when none."""
    path = Path(adherence_dir) / LABELS_SUBDIR / f"{validate_policy_id(policy_id)}.jsonl"
    if not path.exists():
        return []
    out = []
    for raw in tail_lines(path, limit):
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("call_id"), str):
            out.append(entry)
    return out


# errors="replace": a bad byte spoils only its own line (skipped as bad JSON), not the whole rotated file.
_READ_TEXT = lambda path: Path(path).read_text(encoding="utf-8", errors="replace")   # noqa: E731 -- seam for tests
_ROTATED_CALLS: Dict[tuple, frozenset] = {}     # (path, mtime_ns, size) -> governed call_ids in that rotated file
_ROTATED_CALLS_MAX = 256


def _rotated_governed_calls(rotated: Path) -> Optional[frozenset]:
    """The governed call_ids in the rotated file, read once per (path, mtime_ns, size); None when unreadable."""
    try:
        st = rotated.stat()
        key = (str(rotated), st.st_mtime_ns, st.st_size)
        hit = _ROTATED_CALLS.get(key)
        if hit is not None:
            return hit
        lines = _READ_TEXT(rotated).splitlines()
    except OSError:
        return None
    calls = set()
    for raw in lines:
        try:
            rec = PolicyAdherenceRecord.from_dict(json.loads(raw))
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
        if is_governed(rec):
            calls.add(rec.call_id)
    if len(_ROTATED_CALLS) >= _ROTATED_CALLS_MAX:
        _ROTATED_CALLS.clear()
    found = frozenset(calls)
    _ROTATED_CALLS[key] = found
    return found          # not _ROTATED_CALLS[key]: another thread's clear() may run in between


def rotated_out_call(adherence_dir: Path, policy_id: str, call_id: str) -> bool:
    """Is *call_id* a governed call of *policy_id* that is only in a rotated file (``<id>.jsonl.<k>``, in
    *adherence_dir* or its ``unowned/`` side directory)?  Evolution
    reads the live file only, so a label for such a call would never apply.  A rotated file is parsed once per
    (path, mtime, size): repeated labels for unknown call_ids do not re-read every rotation."""
    name = f"{validate_policy_id(policy_id)}.jsonl"
    for path in (Path(adherence_dir) / name, Path(adherence_dir) / UNOWNED_SUBDIR / name):
        for _, rotated in _rotations(path):
            calls = _rotated_governed_calls(rotated)
            if calls is not None and call_id in calls:
                return True
    return False


def record_label(adherence_dir: Path, policy_id: str, call_id: str, r_cor: Any, caller: str,
                 *, caller_bound: bool, owners: Iterable[str],
                 keep_rotated: Optional[int] = None) -> "tuple[bool, str]":
    """Label the governed call *call_id* of *policy_id* with *r_cor* (0..1).  Only a transport-bound caller
    (*caller_bound*) that is one of the policy's *owners* may label, and only a call that caller made.  Returns
    ``(True, "labelled")`` or ``(False, reason)``; a refused caller's reason starts with ``unbound_caller:`` or
    ``not_owner:``, a refused or ungraded call's (it is never graded, so a label could not apply) with
    ``not_graded:``.  Nothing is written on False."""
    value = _label_value(r_cor)
    if value is None:
        return False, f"r_cor {r_cor!r} not in [0, 1]"
    if caller_bound is not True or not caller or caller == UNKNOWN_CALLER:
        return False, (f"unbound_caller: {caller or UNKNOWN_CALLER} is not authenticated by the transport; "
                       "only a token-bound owner may label")
    if caller not in frozenset(owners):
        return False, f"not_owner: {caller} does not own policy {policy_id}"
    found = next(((r, side) for side, d in ((False, Path(adherence_dir)), (True, Path(adherence_dir) / UNOWNED_SUBDIR))
                  for r in reversed(read_records(d, policy_id, MAX_FILE_ROWS))
                  if is_governed(r) and r.call_id == call_id), None)
    if found is None:
        return False, f"unknown call_id {call_id}"
    row, in_side_file = found
    owner = row.context.get("caller")
    if owner == UNKNOWN_CALLER:
        return False, f"caller unknown: call {call_id} has no identified owner"
    if not owner or owner != caller:      # before the outcome: another caller's call reveals nothing about it
        return False, f"caller mismatch: call {call_id} was made by {owner or 'an unrecorded caller'}"
    outcome = row.context.get("outcome") if isinstance(row.context, dict) else None
    if outcome in REFUSAL_OUTCOMES or outcome in UNGRADED_OUTCOMES:
        return False, f"not_graded: call {call_id} was {outcome}; refused and ungraded calls cannot be labelled"
    if in_side_file:                      # unowned/ is never graded, so its label could never apply
        return False, (f"not_graded: call {call_id} was made while its caller did not own the policy; "
                       "it is never graded")
    path = Path(adherence_dir) / LABELS_SUBDIR / f"{policy_id}.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        append_bounded(path, json.dumps({"call_id": call_id, "r_cor": value, "caller": caller,
                                         "timestamp": datetime.now(timezone.utc).isoformat()}),
                       keep_rotated=keep_rotated if keep_rotated is not None else keep_rotated_default())
    except (OSError, ValueError) as exc:
        return False, f"not written: {exc}"
    return True, "labelled"


def list_adherence_policies(adherence_dir: Path) -> List[str]:
    """Policy ids that have an adherence file under *adherence_dir* (stray file names are skipped)."""
    ids = []
    base = Path(adherence_dir)
    if not base.is_dir():
        return ids
    for path in base.glob("*.jsonl"):
        try:
            ids.append(validate_policy_id(path.stem))
        except ValueError:
            continue
    return sorted(ids)


@dataclass
class PolicyAdherenceRecord:
    """One call's adherence data."""
    policy_id: str
    call_id: str
    tier_requested: str       # tier from policy
    model_requested: str      # model caller asked for
    model_used: str           # model actually used (post-routing)
    was_downgraded: bool      # tier routing fired
    r_cor: float              # correctness reward (0.0-1.0)
    r_step: float             # step cost
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PolicyAdherenceRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class AdherenceStore:
    """Stores and queries policy adherence records."""

    def __init__(self, adherence_dir: Optional[Path] = None, *, max_rows: int = MAX_FILE_ROWS,
                 keep_rotated: Optional[int] = None):
        self.adherence_dir = Path(adherence_dir or default_adherence_dir())
        self.adherence_dir.mkdir(parents=True, exist_ok=True)
        self.max_rows = max_rows
        self.keep_rotated = keep_rotated if keep_rotated is not None else keep_rotated_default()

    def _append(self, directory: Path, rec: PolicyAdherenceRecord) -> bool:
        try:
            path = directory / f"{validate_policy_id(rec.policy_id)}.jsonl"
            directory.mkdir(parents=True, exist_ok=True)
            append_bounded(path, json.dumps(rec.to_dict()), max_rows=self.max_rows, keep_rotated=self.keep_rotated)
        except (OSError, ValueError):
            return False
        return True

    def record(self, rec: PolicyAdherenceRecord) -> bool:
        """Append one adherence record to the governed file. Fail-open: returns False (and writes nothing) on an
        I/O error or an unsafe policy id.

        The per-policy file is bounded: past ``max_rows`` (5000) rows or 1 MiB it is rotated to
        ``<policy_id>.jsonl.<k>`` (plain JSONL) and a fresh file is started; only the newest ``keep_rotated``
        rotations ($LOCI_ADHERENCE_KEEP_ROTATED, default 5) are kept.
        """
        return self._append(self.adherence_dir, rec)

    def record_unowned(self, rec: PolicyAdherenceRecord) -> bool:
        """Append a governed row that is never graded (a refusal, or a caller that is not a bound owner) to
        ``unowned/<policy_id>.jsonl``: counted in reports and evolution, never a step, never in the graded window."""
        return self._append(self.adherence_dir / UNOWNED_SUBDIR, rec)

    def record_manual(self, rec: PolicyAdherenceRecord) -> bool:
        """Append a manual (policy_adherence_record) row to ``manual/<policy_id>.jsonl``: reported, never a step."""
        return self._append(self.adherence_dir / MANUAL_SUBDIR, rec)

    def read(self, policy_id: str, limit: int = 100) -> List[PolicyAdherenceRecord]:
        """Read the most recent N adherence records for a policy.

        Only the last ``limit`` lines of the file are read (cost bounded by ``limit``, not file
        size); a malformed line among them is skipped, so fewer than ``limit`` records can come back.
        """
        return read_records(self.adherence_dir, policy_id, limit)

    def compute_report(self, policy_id: str, min_records: int = 5,
                       owners: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """
        Compute adherence confidence report for a policy.

        Returns:
        {
            "policy_id": str,
            "record_count": int,
            "adherence_rate": float,          # fraction of calls where routing fired
            "downgrade_effectiveness": float, # avg r_cor on downgraded calls vs baseline
            "confidence": float,              # overall adherence confidence (0-1)
            "recommendation": str,            # "effective" | "ineffective" | "monitoring"
            "avg_r_cor_downgraded": float,
            "avg_r_cor_baseline": float,
            "avg_r_step": float,
        }
        """
        main = self.read(policy_id) + read_records(self.adherence_dir / UNOWNED_SUBDIR, policy_id)
        governed_ids = {r.call_id for r in main if is_governed(r)}
        refused = sum(1 for r in main if is_governed(r) and is_refusal(r))
        ungraded = sum(1 for r in main if is_governed(r) and is_ungraded(r))
        extra: Dict[str, Any] = {}
        if owners is not None:      # owner-only grading: a governed call not made by a bound owner is not counted
            owner_set = frozenset(owners)
            unowned = [r for r in main if is_governed(r) and not is_refusal(r) and not is_ungraded(r)
                       and not is_owner_row(r, owner_set)]
            main = [r for r in main if not any(r is u for u in unowned)]
            extra = {"unowned_caller_count": len(unowned), "no_owner": not owner_set}
        # refusals never ran and ungraded calls say nothing about the policy; a legacy label row (not governed,
        # call_id of a governed row) is not a call
        records = [r for r in main if (is_governed(r) and not is_refusal(r) and not is_ungraded(r))
                   or (not is_governed(r) and r.call_id not in governed_ids)]
        records += read_records(self.adherence_dir / MANUAL_SUBDIR, policy_id)
        if len(records) < min_records:
            return {
                "policy_id": policy_id,
                "record_count": len(records),
                "refused_count": refused,
                "ungraded_count": ungraded,
                "recommendation": "insufficient_data",
                "confidence": 0.0,
                **extra,
            }

        downgraded = [r for r in records if r.was_downgraded]
        baseline = [r for r in records if not r.was_downgraded]

        adherence_rate = len(downgraded) / len(records)
        avg_r_cor_down = sum(r.r_cor for r in downgraded) / len(downgraded) if downgraded else 0.0
        avg_r_cor_base = sum(r.r_cor for r in baseline) / len(baseline) if baseline else avg_r_cor_down
        avg_r_step = sum(r.r_step for r in records) / len(records)

        # Effectiveness: downgraded calls maintain >=85% of baseline correctness
        effectiveness = avg_r_cor_down / avg_r_cor_base if avg_r_cor_base > 0 else 0.0
        confidence = min(1.0, (len(records) / 20) * effectiveness)

        recommendation = (
            "effective" if effectiveness >= 0.85 and adherence_rate > 0.1
            else "ineffective" if effectiveness < 0.7 and len(downgraded) > 3
            else "monitoring"
        )

        return {
            "policy_id": policy_id,
            "record_count": len(records),
            "adherence_rate": round(adherence_rate, 3),
            "downgrade_effectiveness": round(effectiveness, 3),
            "confidence": round(confidence, 3),
            "recommendation": recommendation,
            "avg_r_cor_downgraded": round(avg_r_cor_down, 3),
            "avg_r_cor_baseline": round(avg_r_cor_base, 3),
            "avg_r_step": round(avg_r_step, 4),
            "refused_count": refused,
            "ungraded_count": ungraded,
            **extra,
        }
