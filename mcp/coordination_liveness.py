"""Session liveness for the investigation coordination queue (issue #546, slice S1).

A queue lease is a wall-clock TTL that its owner renews by claiming again. Nothing
tells a peer that the owner died, so a crashed coordinator's 4 h claim looks as
healthy as a live one. This module adds an opt-in heartbeat:

- ``record_heartbeat`` stores ``coordination.sessions[session] = {last_seen, ttl_seconds}``
  and renews the lease of every item that session holds, in one call.
- ``stale_claims`` lists claimed items whose lease has lapsed, or whose owner has a
  heartbeat record older than its TTL (``owner_quiet``). Owned ``blocked`` items have
  no lease, so they are listed only when their heartbeating owner has gone quiet.

Pure functions over the manifest dict; the caller does the locking and saving.
A session that never heartbeats has no record, so only its lease decides whether
its claim is live (the pre-#546 behaviour). Once a session heartbeats it is
expected to keep heartbeating: a quiet owner is stale even while a long lease runs.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

DEFAULT_HEARTBEAT_TTL_SECONDS = 300.0

# Injectable clock: tests replace this; every liveness and lease decision reads it.
_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)  # noqa: E731


def utcnow() -> datetime:
    return _clock()


def _parse_ts(value) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def lease_expired(item: dict, now: Optional[datetime] = None) -> bool:
    """True when the item has no parseable lease or the lease is at or before ``now``."""
    expires = _parse_ts(item.get("lease_expires_at"))
    if expires is None:
        return True
    return expires <= (now or utcnow())


def _sessions(manifest: dict) -> dict:
    coordination = manifest.setdefault("coordination", {})
    sessions = coordination.get("sessions")
    if not isinstance(sessions, dict):
        sessions = {}
        coordination["sessions"] = sessions
    return sessions


def owner_quiet(manifest: dict, session: str, now: Optional[datetime] = None,
                stale_after_seconds: Optional[float] = None) -> bool:
    """True only for a session that has heartbeated and then gone quiet past its TTL."""
    record = ((manifest.get("coordination") or {}).get("sessions") or {}).get(session)
    if not isinstance(record, dict):
        return False
    last_seen = _parse_ts(record.get("last_seen"))
    if last_seen is None:
        return True
    ttl = stale_after_seconds if stale_after_seconds is not None else record.get("ttl_seconds")
    try:
        ttl = float(ttl)
    except (TypeError, ValueError):
        ttl = DEFAULT_HEARTBEAT_TTL_SECONDS
    return (now or utcnow()) - last_seen > timedelta(seconds=ttl)


def claim_stale_reason(manifest: dict, item: dict, now: Optional[datetime] = None,
                       stale_after_seconds: Optional[float] = None) -> Optional[str]:
    """``"lease_expired"``, ``"owner_quiet"`` or None (live, or nothing owned).

    An owned ``blocked`` item carries no lease, so only its owner's heartbeat age can
    make it stale; a blocked item whose owner never heartbeated is never stale.
    """
    state = item.get("state")
    owner = item.get("owner_session")
    now = now or utcnow()
    if state == "blocked":
        if owner and owner_quiet(manifest, owner, now, stale_after_seconds):
            return "owner_quiet"
        return None
    if state != "claimed":
        return None
    if lease_expired(item, now):
        return "lease_expired"
    if owner and owner_quiet(manifest, owner, now, stale_after_seconds):
        return "owner_quiet"
    return None


def record_heartbeat(manifest: dict, session: str, now: Optional[datetime] = None,
                     ttl_seconds: float = DEFAULT_HEARTBEAT_TTL_SECONDS) -> dict:
    """Mark ``session`` alive at ``now`` and renew every lease it holds to ``now + ttl``.

    Returns ``{owner_session, last_seen, ttl_seconds, lease_expires_at, renewed}``.
    """
    session = str(session or "").strip()
    if not session:
        raise ValueError("owner_session is required for a heartbeat.")
    ttl = float(ttl_seconds)
    if not ttl > 0 or ttl == float("inf"):
        raise ValueError("ttl_seconds must be a positive finite number.")
    now = now or utcnow()
    last_seen = now.isoformat()
    expires = (now + timedelta(seconds=ttl)).isoformat()
    _sessions(manifest)[session] = {"last_seen": last_seen, "ttl_seconds": ttl}
    renewed = []
    for item in (manifest.get("coordination") or {}).get("items") or []:
        if item.get("state") == "claimed" and item.get("owner_session") == session:
            item["lease_expires_at"] = expires
            item["updated_at"] = last_seen
            renewed.append(item.get("id"))
    return {
        "owner_session": session,
        "last_seen": last_seen,
        "ttl_seconds": ttl,
        "lease_expires_at": expires,
        "renewed": renewed,
    }


def stale_claims(manifest: dict, now: Optional[datetime] = None,
                 stale_after_seconds: Optional[float] = None) -> list[dict]:
    """Claimed items whose lease lapsed or whose heartbeating owner went quiet."""
    now = now or utcnow()
    sessions = (manifest.get("coordination") or {}).get("sessions") or {}
    out = []
    for item in (manifest.get("coordination") or {}).get("items") or []:
        reason = claim_stale_reason(manifest, item, now, stale_after_seconds)
        if reason is None:
            continue
        record = sessions.get(item.get("owner_session")) or {}
        out.append({
            "item_id": item.get("id"),
            "owner_session": item.get("owner_session"),
            "reason": reason,
            "last_seen": record.get("last_seen"),
            "lease_expires_at": item.get("lease_expires_at"),
        })
    return out
