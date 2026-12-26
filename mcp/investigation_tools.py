"""Investigation lifecycle MCP tools, split from server.py.

Storage primitives come from ``inv_store``. Server-side collaborators still
needed here are injected through ``register()`` so this module never imports
``server`` and avoids an import cycle. The memory root is injected the same
way, so tests that rebind it still steer these tools.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

import caller_identity
import coordination_liveness
from ladybug_ops import _ladybug_upsert_investigation
from inv_store import (
    _acl_access_denied,
    acl_denied_json,
    _append_jsonl,
    _inv_dir,
    _load_manifest,
    _load_manifest_fresh,
    _load_retracted_ids,
    _locked_file,
    StoreBusyError,
    _now,
    _read_jsonl,
    _retraction_events,
    _save_manifest,
    _validated_investigation_id,
    _node_numeric_confidence,
    _NEUTRAL_NUMERIC_CONFIDENCE,
)
from provenance_firewall import _asserted_raw_tier, normalize_provenance_tier, provenance_fields
from quarantine import is_quarantine, names_quarantine
from replay_fingerprint import apply_finding_fingerprints
from untrusted_memory import wrap_untrusted_memory_text

logger = logging.getLogger("loci-mcp")

# --- injected by register() -------------------------------------------------
_get_memory_dir = None
_apply_lifecycle = None
_compute_self_check = None
_event_log_append = None
_qdrant_upsert = None
_tier_grant_error = None


def _root():
    """The investigation memory root, resolved through the injected accessor."""
    return _get_memory_dir()


def _wrap_finding_text(finding: dict, *, text_key: str = "text") -> dict:
    """Return a shallow copy with the primary free-text field wrapped for LLM safety."""
    wrapped = dict(finding or {})
    text = str(wrapped.get(text_key) or "").strip()
    if not text:
        return wrapped
    wrapped[text_key] = wrap_untrusted_memory_text(
        text,
        origin="loci_memory",
        investigation_id=wrapped.get("investigation_id"),
        finding_id=wrapped.get("id") or wrapped.get("finding_id"),
        kind=wrapped.get("record_type") or wrapped.get("type") or "finding",
        source=wrapped.get("source"),
    )
    return wrapped


def _reflect_context_bullets(findings: list, investigation_id: str) -> str:
    """Bounded, wrapped finding context shared by reflect's model-authored passes."""
    rows: list[str] = []
    for f in findings:
        prov = provenance_fields(f)
        derived = f.get("derived_from")
        if isinstance(derived, (list, tuple, set)):
            derived_ids = [str(d).strip() for d in derived if str(d).strip()]
        elif derived:
            derived_ids = [str(derived).strip()]
        else:
            derived_ids = []
        meta = [
            f"id={str(f.get('id') or '?')}",
            f"type={str(f.get('type') or f.get('record_type') or '?')}",
            f"source={str(f.get('source') or 'unknown')[:80]}",
            f"confidence={str(f.get('confidence') or 'medium')}",
            f"numeric_confidence={_node_numeric_confidence(f):.3f}",
            f"provenance={prov.get('evidence_provenance_tier')}",
        ]
        if prov.get("provenance_defaulted"):
            meta.append("provenance_defaulted=true")
        if derived_ids:
            preview = ",".join(derived_ids[:3])
            if len(derived_ids) > 3:
                preview += f",+{len(derived_ids) - 3} more"
            meta.append(f"derived_from={preview}")
        wrapped = wrap_untrusted_memory_text(
            str(f.get("text", ""))[:300],
            origin="loci_memory",
            investigation_id=investigation_id,
            finding_id=str(f.get("id") or ""),
            kind=str(f.get("type") or f.get("record_type") or "finding"),
            source=str(f.get("source") or "investigation_reflect"),
        )
        rows.append(f"- [{' | '.join(meta)}] {wrapped}")
    return "\n".join(rows)


def _coordination_error(message: str) -> str:
    """Return a fail-safe error payload for queue operations."""
    return json.dumps({"error": message}, indent=2)


def _coordination_manifest(manifest: dict) -> dict:
    """Normalize manifest coordination state for legacy and new investigations."""
    coordination = manifest.get("coordination")
    if not isinstance(coordination, dict):
        coordination = {}
    coordination.setdefault("version", 1)
    items = coordination.get("items")
    if not isinstance(items, list):
        items = []
    normalized_items = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        item_id = str(item.get("id") or "").strip()
        if not item_id:
            continue
        scope_kind = str(item.get("scope_kind") or "investigation").strip().lower()
        if not scope_kind or not re.fullmatch(r"[A-Za-z0-9_.:-]+", scope_kind):
            scope_kind = "investigation"
        target_value = item.get("scope_targets")
        if isinstance(target_value, str):
            try:
                scope_targets = json.loads(target_value)
            except json.JSONDecodeError:
                scope_targets = [t.strip() for t in target_value.split(',') if t.strip()]
        elif isinstance(target_value, (list, tuple, set)):
            scope_targets = [str(t).strip() for t in target_value if str(t).strip()]
        else:
            scope_targets = []
        scope_targets = [str(t).strip() for t in scope_targets if str(t).strip()]
        state = str(item.get("state") or "queued").strip().lower()
        if state not in {"queued", "claimed", "done", "blocked", "cancelled"}:
            state = "queued"
        owner_session = item.get("owner_session")
        if owner_session is not None:
            owner_session = str(owner_session).strip() or None
        lease_expires_at = item.get("lease_expires_at")
        if lease_expires_at is not None:
            lease_expires_at = str(lease_expires_at).strip() or None
        dependencies = item.get("dependencies") or []
        if isinstance(dependencies, str):
            try:
                dependencies = json.loads(dependencies)
            except json.JSONDecodeError:
                dependencies = [d.strip() for d in dependencies.split(',') if d.strip()]
        if not isinstance(dependencies, list):
            dependencies = []
        dependencies = [str(d).strip() for d in dependencies if str(d).strip()]
        notes = item.get("notes")
        if notes is None:
            notes = ""
        notes = str(notes).strip()
        normalized_items.append({
            "id": item_id,
            "scope_kind": scope_kind,
            "scope_targets": scope_targets,
            "state": state,
            "owner_session": owner_session,
            "lease_expires_at": lease_expires_at,
            "dependencies": dependencies,
            "notes": notes,
            "created_at": item.get("created_at") or _now(),
            "updated_at": item.get("updated_at") or _now(),
        })
    coordination["items"] = normalized_items
    manifest["coordination"] = coordination
    return manifest


def _coordination_migrate_manifest(manifest: dict) -> dict:
    """Persist a manifest migration once so old investigations acquire the queue state."""
    before = json.dumps(manifest, sort_keys=True)
    migrated = _coordination_manifest(manifest)
    after = json.dumps(migrated, sort_keys=True)
    if before != after:
        _save_manifest(migrated)
    return migrated


def _coordination_now_plus(seconds: float) -> str:
    ts = coordination_liveness.utcnow().timestamp() + float(seconds)
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


_COORDINATION_DEFAULT_LEASE_SECONDS = 300  # same default as investigation_queue_claim


def _coordination_unmet_dependencies(manifest: dict, item: dict) -> list[str]:
    """Dependency ids that are missing or not yet ``done`` (all-of gating)."""
    states = {
        dep.get('id'): dep.get('state')
        for dep in (manifest.get('coordination') or {}).get('items', [])
    }
    return [dep for dep in item.get('dependencies') or [] if states.get(dep) != 'done']


def _coordination_lease_expired(item: dict) -> bool:
    # A claim without a lease is not a live claim: treating it as held would let an
    # enqueue/import with owner_session but no lease lock the item forever.
    return coordination_liveness.lease_expired(item)


def _coordination_item_from_payload(payload: dict, *, require_id: bool = True) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Queue payload must be a JSON object.")
    item = dict(payload)
    item_id = str(item.get("id") or "").strip()
    if require_id and not item_id:
        raise ValueError("Queue item id is required.")

    scope_kind = str(item.get("scope_kind") or "investigation").strip().lower()
    if not scope_kind or not re.fullmatch(r"[A-Za-z0-9_.:-]+", scope_kind):
        raise ValueError("scope_kind must be a short stable identifier.")

    raw_targets = item.get("scope_targets")
    if raw_targets is None:
        scope_targets = ["investigation"]
    elif isinstance(raw_targets, str):
        text = raw_targets.strip()
        if not text:
            raise ValueError("scope_targets must include at least one target.")
        try:
            parsed_targets = json.loads(text)
        except json.JSONDecodeError:
            parsed_targets = [p.strip() for p in text.split(",") if p.strip()]
        if isinstance(parsed_targets, str):
            parsed_targets = [parsed_targets]
        if not isinstance(parsed_targets, (list, tuple, set)):
            raise ValueError("scope_targets must be a list of target IDs or a comma-separated string.")
        scope_targets = [str(p).strip() for p in parsed_targets if str(p).strip()]
    elif isinstance(raw_targets, (list, tuple, set)):
        scope_targets = [str(p).strip() for p in raw_targets if str(p).strip()]
    else:
        raise ValueError("scope_targets must be a list of target IDs or a comma-separated string.")
    if not scope_targets:
        raise ValueError("scope_targets must include at least one target.")

    state_raw = item.get("state")
    if state_raw is None:
        state = "queued"
    elif not isinstance(state_raw, str):
        raise ValueError("state must be one of queued, claimed, done, blocked, cancelled.")
    else:
        state = state_raw.strip().lower()
    if state not in {"queued", "claimed", "done", "blocked", "cancelled"}:
        raise ValueError("state must be one of queued, claimed, done, blocked, cancelled.")

    owner_session = item.get("owner_session")
    if owner_session is not None:
        owner_session = str(owner_session).strip() or None

    dependencies_raw = item.get("dependencies")
    if dependencies_raw is None:
        dependencies = []
    elif isinstance(dependencies_raw, str):
        try:
            parsed_deps = json.loads(dependencies_raw)
        except json.JSONDecodeError:
            parsed_deps = [d.strip() for d in dependencies_raw.split(",") if d.strip()]
        if isinstance(parsed_deps, str):
            parsed_deps = [parsed_deps]
        if not isinstance(parsed_deps, (list, tuple, set)):
            raise ValueError("dependencies must be a list of item IDs.")
        dependencies = [str(d).strip() for d in parsed_deps if str(d).strip()]
    elif isinstance(dependencies_raw, (list, tuple, set)):
        dependencies = [str(d).strip() for d in dependencies_raw if str(d).strip()]
    else:
        raise ValueError("dependencies must be a list of item IDs.")
    if item_id in dependencies:
        raise ValueError("Item dependencies must not include the item itself.")

    notes = item.get("notes")
    notes = "" if notes is None else str(notes).strip()

    lease_expires_at = item.get("lease_expires_at")
    if lease_expires_at is not None:
        if not isinstance(lease_expires_at, str):
            raise ValueError("lease_expires_at must be an ISO 8601 datetime string or null.")
        lease_expires_at = lease_expires_at.strip()
        if not lease_expires_at:
            raise ValueError("lease_expires_at must be an ISO 8601 datetime string or null.")
        try:
            datetime.fromisoformat(lease_expires_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("lease_expires_at must be an ISO 8601 datetime string or null.") from exc

    result = {
        "id": item_id,
        "scope_kind": scope_kind,
        "scope_targets": scope_targets,
        "state": state,
        "owner_session": owner_session,
        "lease_expires_at": lease_expires_at,
        "dependencies": dependencies,
        "notes": notes,
        "created_at": item.get("created_at") or _now(),
        "updated_at": item.get("updated_at") or _now(),
    }
    return result
def _coordination_payload_from_json(value, *, field_name: str) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} must not be empty.")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {field_name}: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{field_name} must decode to a JSON object.")
        return parsed
    raise ValueError(f"{field_name} must be a JSON object or JSON string.")


def _coordination_find_item(manifest: dict, item_id: str) -> tuple[int, dict] | None:
    coordination = manifest.get("coordination") or {}
    items = coordination.get("items") or []
    for index, item in enumerate(items):
        if item.get("id") == item_id:
            return index, item
    return None


def _coordination_require_item(manifest: dict, item_id: str) -> dict:
    match = _coordination_find_item(manifest, item_id)
    if match is None:
        raise ValueError(f"Queue item '{item_id}' not found.")
    return match[1]


def _queue_locked(investigation_id: str, fn) -> str:
    """Run one queue read-modify-write under the investigation's file lock.

    The queue lives in manifest.json. Without the lock, two processes (or two
    server workers) that claim the same item both read "queued", both write
    "claimed", and the second write silently wins, so two sessions believe they
    own the item. This takes the same per-investigation ``.lock`` that retract,
    restore and tier changes use, re-reads the manifest from disk (the
    in-process cache can be stale when another process wrote), and saves inside
    the lock. A lock held past the bounded wait returns a retryable ``busy``.
    """
    try:
        if not _load_manifest(investigation_id):
            return _coordination_error(f"Investigation '{investigation_id}' not found.")
        inv_dir = _inv_dir(investigation_id)
    except ValueError as exc:
        return _coordination_error(str(exc))
    try:
        with _locked_file(inv_dir / ".lock", "a+", exclusive=True):
            manifest = _load_manifest_fresh(investigation_id)
            if not manifest:
                return _coordination_error(f"Investigation '{investigation_id}' not found.")
            return fn(_coordination_manifest(manifest))
    except StoreBusyError as exc:
        return json.dumps({
            "error": "busy",
            "detail": str(exc),
            "retryable": True,
            "investigation_id": investigation_id,
        })


def investigation_queue_enqueue(
    investigation_id: str,
    item_id: Optional[str] = None,
    item_json: Optional[str | dict] = None,
    scope_kind: Optional[str] = None,
    scope_targets: Optional[list | str] = None,
    notes: Optional[str] = None,
    dependencies: Optional[list | str] = None,
    state: Optional[str] = None,
    owner_session: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """Enqueue a deterministic work item into an investigation's coordination queue."""
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    return _queue_locked(
        investigation_id,
        lambda manifest: _queue_enqueue_locked(
            manifest,
            investigation_id,
            item_id=item_id,
            item_json=item_json,
            scope_kind=scope_kind,
            scope_targets=scope_targets,
            notes=notes,
            dependencies=dependencies,
            state=state,
            owner_session=owner_session,
        ),
    )


def _queue_enqueue_locked(
    manifest: dict,
    investigation_id: str,
    item_id: Optional[str] = None,
    item_json: Optional[str | dict] = None,
    scope_kind: Optional[str] = None,
    scope_targets: Optional[list | str] = None,
    notes: Optional[str] = None,
    dependencies: Optional[list | str] = None,
    state: Optional[str] = None,
    owner_session: Optional[str] = None,
) -> str:
    # Runs under the investigation .lock with a fresh manifest (see _queue_locked).
    try:
        payload = _coordination_payload_from_json(item_json, field_name='item_json') if item_json is not None else {}
    except ValueError as exc:
        return _coordination_error(str(exc))
    if item_id is not None:
        payload['id'] = item_id
    if scope_kind is not None:
        payload['scope_kind'] = scope_kind
    if scope_targets is not None:
        payload['scope_targets'] = scope_targets
    if notes is not None:
        payload['notes'] = notes
    if dependencies is not None:
        payload['dependencies'] = dependencies
    if state is not None:
        payload['state'] = state
    if owner_session is not None:
        payload['owner_session'] = owner_session
    try:
        item = _coordination_item_from_payload(payload)
    except ValueError as exc:
        return _coordination_error(str(exc))
    coordination = manifest['coordination']
    if any(existing.get('id') == item['id'] for existing in coordination['items']):
        return _coordination_error(f"Queue item '{item['id']}' already exists.")
    item['created_at'] = _now()
    item['updated_at'] = _now()
    if item['state'] not in {'queued', 'claimed'}:
        item['state'] = 'queued'
    if item['state'] == 'claimed':
        # Every claim carries a lease, so a crashed owner cannot hold the item forever.
        if not item['owner_session']:
            return _coordination_error("state='claimed' requires owner_session.")
        if not item['lease_expires_at']:
            item['lease_expires_at'] = _coordination_now_plus(_COORDINATION_DEFAULT_LEASE_SECONDS)
    else:
        item['owner_session'] = None
        item['lease_expires_at'] = None
    coordination['items'].append(item)
    _save_manifest(manifest)
    return json.dumps({"queued": True, "item": item}, indent=2)


def investigation_queue_claim(
    investigation_id: str,
    item_id: str,
    owner_session: str,
    lease_seconds: float | int = 300,
    requesting_agent_id: Optional[str] = None,
    takeover: bool = False,
) -> str:
    """Claim / renew a queue item for a specific session with a lease TTL.

    ``takeover=True`` takes a claim from another session explicitly. It is allowed only
    while the current owner is stale (lease lapsed, or a heartbeating owner went quiet;
    see ``investigation_queue_heartbeat``) and is refused while the owner is live. The
    handoff ``from -> to`` with its timestamp is appended to the item's notes.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    return _queue_locked(
        investigation_id,
        lambda manifest: _queue_claim_locked(
            manifest,
            investigation_id,
            item_id=item_id,
            owner_session=owner_session,
            lease_seconds=lease_seconds,
            takeover=takeover,
        ),
    )


def _queue_claim_locked(
    manifest: dict,
    investigation_id: str,
    item_id: str,
    owner_session: str,
    lease_seconds: float | int = 300,
    takeover: bool = False,
) -> str:
    # Runs under the investigation .lock with a fresh manifest (see _queue_locked).
    try:
        ttl = float(lease_seconds)
    except (TypeError, ValueError):
        return _coordination_error('lease_seconds must be a positive number.')
    if not math.isfinite(ttl) or ttl <= 0:
        return _coordination_error("lease_seconds must be a positive number.")
    item_id = str(item_id).strip()
    owner_session = str(owner_session).strip()
    if not item_id or not owner_session:
        return _coordination_error('item_id and owner_session are required.')
    item = _coordination_require_item(manifest, item_id)
    if item['state'] in {'done', 'blocked', 'cancelled'}:
        return _coordination_error(f"Queue item '{item_id}' is already final: {item['state']}")
    current_owner = item.get('owner_session')
    handoff = None
    if current_owner and current_owner != owner_session:
        stale_reason = coordination_liveness.claim_stale_reason(manifest, item)
        if takeover:
            if stale_reason is None:
                return _coordination_error(
                    f"Queue item '{item_id}' is held by live session '{current_owner}'; takeover refused."
                )
            handoff = (
                f"[handoff {coordination_liveness.utcnow().isoformat()}] "
                f"{current_owner} -> {owner_session} ({stale_reason})"
            )
        elif not _coordination_lease_expired(item):
            return _coordination_error(
                f"Queue item '{item_id}' is already claimed by session '{current_owner}'."
            )
    unmet = _coordination_unmet_dependencies(manifest, item)
    if unmet:
        # Report ids missing from this queue (legacy or cross-investigation strings)
        # separately from ones that exist but are not done, so they can be diagnosed.
        known = {dep.get('id') for dep in (manifest.get('coordination') or {}).get('items', [])}
        not_done = [dep for dep in unmet if dep in known]
        unknown = [dep for dep in unmet if dep not in known]
        detail = "; ".join(
            part for part in (
                f"not done: {', '.join(not_done)}" if not_done else "",
                f"not in this investigation's queue: {', '.join(unknown)}" if unknown else "",
            ) if part
        )
        return json.dumps({
            "error": f"Queue item '{item_id}' has unmet dependencies (must exist and be done). {detail}",
            "unmet_dependencies": not_done,
            "unknown_dependencies": unknown,
        }, indent=2)
    item['owner_session'] = owner_session
    item['state'] = 'claimed'
    item['lease_expires_at'] = _coordination_now_plus(ttl)
    item['updated_at'] = _now()
    if handoff:
        item['notes'] = f"{item['notes']}\n{handoff}".strip() if item.get('notes') else handoff
    _save_manifest(manifest)
    payload = {"claimed": True, "item": item}
    if handoff:
        payload["handoff"] = handoff
    return json.dumps(payload, indent=2)


def investigation_queue_complete(
    investigation_id: str,
    item_id: str,
    owner_session: Optional[str] = None,
    state: str = 'done',
    notes: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """Finalize a queue item as done, blocked, or cancelled."""
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    return _queue_locked(
        investigation_id,
        lambda manifest: _queue_complete_locked(
            manifest,
            investigation_id,
            item_id=item_id,
            owner_session=owner_session,
            state=state,
            notes=notes,
        ),
    )


def _queue_complete_locked(
    manifest: dict,
    investigation_id: str,
    item_id: str,
    owner_session: Optional[str] = None,
    state: str = 'done',
    notes: Optional[str] = None,
) -> str:
    # Runs under the investigation .lock with a fresh manifest (see _queue_locked).
    item_id = str(item_id).strip()
    if not item_id:
        return _coordination_error('item_id is required.')
    state = str(state or 'done').strip().lower()
    if state not in {'done', 'blocked', 'cancelled'}:
        return _coordination_error('state must be one of done, blocked, cancelled.')
    owner_session = str(owner_session).strip() if owner_session is not None else None
    item = _coordination_require_item(manifest, item_id)
    if item['state'] in {'done', 'blocked', 'cancelled'}:
        if state != item['state']:
            return _coordination_error(
                f"Queue item '{item_id}' is already final with state '{item['state']}'."
            )
    current_owner = item.get('owner_session')
    if current_owner and owner_session is None:
        return _coordination_error(
            f"Queue item '{item_id}' is owned by session '{current_owner}' and requires owner_session to complete."
        )
    if current_owner and current_owner != owner_session:
        return _coordination_error(
            f"Queue item '{item_id}' is owned by session '{current_owner}' and cannot be completed by '{owner_session}'."
        )
    if notes is not None:
        notes = str(notes).strip()
        if notes:
            item['notes'] = notes
    item['state'] = state
    item['lease_expires_at'] = None
    if owner_session:
        item['owner_session'] = owner_session
    item['updated_at'] = _now()
    _save_manifest(manifest)
    return json.dumps({"updated": True, "item": item}, indent=2)

def investigation_queue_release(
    investigation_id: str,
    item_id: str,
    owner_session: Optional[str] = None,
    notes: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """Give up a claim: return the item to ``queued`` with no owner or lease.

    Release is not terminal; any session may claim the item again. To stop the line use
    ``investigation_queue_complete(state='blocked')``.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    return _queue_locked(
        investigation_id,
        lambda manifest: _queue_release_locked(
            manifest,
            investigation_id,
            item_id=item_id,
            owner_session=owner_session,
            notes=notes,
        ),
    )


def _queue_release_locked(
    manifest: dict,
    investigation_id: str,
    item_id: str,
    owner_session: Optional[str] = None,
    notes: Optional[str] = None,
) -> str:
    # Runs under the investigation .lock with a fresh manifest (see _queue_locked).
    item_id = str(item_id).strip()
    if not item_id:
        return _coordination_error('item_id is required.')
    owner_session = str(owner_session).strip() if owner_session is not None else None
    item = _coordination_require_item(manifest, item_id)
    if item['state'] in {'done', 'blocked', 'cancelled'}:
        return _coordination_error(f"Queue item '{item_id}' is already final: {item['state']}")
    current_owner = item.get('owner_session')
    if current_owner and current_owner != owner_session:
        return _coordination_error(
            f"Queue item '{item_id}' is owned by session '{current_owner}' and cannot be released by '{owner_session}'."
        )
    if notes is not None:
        notes = str(notes).strip()
        if notes:
            item['notes'] = notes
    item['state'] = 'queued'
    item['owner_session'] = None
    item['lease_expires_at'] = None
    item['updated_at'] = _now()
    _save_manifest(manifest)
    # "updated" kept for callers of the old release (an alias of complete(state='blocked')).
    return json.dumps({"released": True, "updated": True, "item": item}, indent=2)


def investigation_queue_status(
    investigation_id: str,
    item_id: Optional[str] = None,
    state: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
    stale_only: bool = False,
) -> str:
    """Return the queue snapshot or a single item's status.

    Each item carries derived ``owner_live`` (None unless claimed, or blocked with an
    owner) and ``stale`` (a claim whose lease lapsed, or a claimed/blocked item whose
    heartbeating owner went quiet). ``stale_only=True`` returns only stale items.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    manifest = _load_manifest(investigation_id)
    if not manifest:
        return _coordination_error(f"Investigation '{investigation_id}' not found.")
    manifest = _coordination_manifest(manifest)
    items = list((manifest.get('coordination') or {}).get('items', []))
    if item_id is not None:
        item_id = str(item_id).strip()
        items = [item for item in items if item.get('id') == item_id]
        if not items:
            return _coordination_error(f"Queue item '{item_id}' not found.")
    if state is not None:
        value = str(state).strip().lower()
        if value not in {'queued', 'claimed', 'done', 'blocked', 'cancelled'}:
            return _coordination_error(
                'state filter must be one of queued, claimed, done, blocked, cancelled.'
            )
        items = [item for item in items if item.get('state') == value]
    # Derived, read-only fields: the stored state stays 'claimed' after a lease lapses,
    # so say explicitly whether the lease is live and whether the item can be claimed now.
    view = []
    now = coordination_liveness.utcnow()
    for item in items:
        lease_expired = item.get('state') == 'claimed' and _coordination_lease_expired(item)
        open_state = item.get('state') == 'queued' or lease_expired
        stale_reason = coordination_liveness.claim_stale_reason(manifest, item, now)
        if stale_only and stale_reason is None:
            continue
        view.append(dict(
            item,
            lease_expired=lease_expired,
            available=open_state and not _coordination_unmet_dependencies(manifest, item),
            owner_live=(stale_reason is None) if (
                item.get('state') == 'claimed'
                or (item.get('state') == 'blocked' and item.get('owner_session'))
            ) else None,
            stale=stale_reason is not None,
        ))
    items = view
    payload = {
        "investigation_id": investigation_id,
        "queue": items,
        "item_count": len(items),
    }
    return json.dumps(payload, indent=2)


def investigation_queue_heartbeat(
    investigation_id: str,
    owner_session: str,
    lease_seconds: float | int = 300,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """Mark a session alive and renew every claim it holds in this investigation.

    Records ``last_seen`` for ``owner_session`` and sets each of its claimed items'
    lease to now + ``lease_seconds``. A session that heartbeats is reported stale
    (and can be taken over with ``investigation_queue_claim(takeover=True)``) once
    ``lease_seconds`` pass without another heartbeat, even if it claimed with a longer
    lease. Sessions that never heartbeat keep the plain lease behaviour.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied

    def _locked(manifest: dict) -> str:
        try:
            ttl = float(lease_seconds)
            result = coordination_liveness.record_heartbeat(
                manifest, str(owner_session or ""), ttl_seconds=ttl,
            )
        except (TypeError, ValueError) as exc:
            return _coordination_error(str(exc))
        _save_manifest(manifest)
        return json.dumps(dict(result, heartbeat=True), indent=2)

    return _queue_locked(investigation_id, _locked)


def investigation_queue_list(
    investigation_id: str,
    item_id: Optional[str] = None,
    state: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """Alias for queue status."""
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    return investigation_queue_status(investigation_id=investigation_id, item_id=item_id, state=state)


def investigation_start(
    investigation_id: str,
    title: str,
    context: Optional[str] = None,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Create or resume an investigation manifest. Idempotent: an existing ID
    returns the current manifest unchanged.

    Args:
        investigation_id: Short identifier — ticket number, case ID, or a
                          descriptive slug (e.g. "RQ41919026", "pww-actor-2026").
        title: One-line description of the investigation.
        context: Optional background to record on first creation only.

    Returns:
        JSON ``{"status":"created"|"resumed","manifest":{...}}``. The
        investigation ID is at ``result["manifest"]["id"]``, not
        ``result["investigation_id"]``. An invalid id (empty, a missing-value
        sentinel such as ``undefined``/``null``/``None``, or characters outside
        ``[A-Za-z0-9_-]``) returns ``{"error": ...}`` and creates nothing.
    """
    # Reject before anything touches disk. The legacy 'undefined' investigation came from an
    # orchestrator that substituted an unset JS variable into the id; answering with a clear
    # error (rather than an uncaught ValueError) tells the caller to fix its template.
    try:
        investigation_id = _validated_investigation_id(investigation_id)
    except ValueError as exc:
        return json.dumps({
            "error": str(exc),
            "hint": "pass a real investigation id; 'undefined'/'null'/'None' usually means the "
                    "caller substituted an unset variable",
        })
    existing = _load_manifest(investigation_id)
    if existing:
        denied = _acl_access_denied(existing, requesting_agent_id)
        if denied:
            return json.dumps({"error": "permission_denied", "detail": denied})
        existing = _coordination_migrate_manifest(existing)
        _ladybug_upsert_investigation(investigation_id, existing.get("title", ""))
        return json.dumps({"status": "resumed", "manifest": existing}, indent=2)

    manifest = {
        "id": investigation_id,
        "title": title,
        "context": context or "",
        "status": "active",
        "created_at": _now(),
        "updated_at": _now(),
        "hypothesis": None,
        "open_questions": [],
        "next_step": None,
        "checked_sources": {},
        "finding_counts": {"observed": 0, "inferred": 0, "assumed": 0, "gap": 0},
        "closed_at": None,
        "closed_summary": None,
        # The caller the transport vouches for, else this process's own identity (HERMES_AGENT_ID); "" when neither
        # exists. Without an owner nobody can be refused an ACL change, so any caller could share a case with itself
        # and lock the real users out (audit S4-01).
        "owner": caller_identity.bound_agent_id() or caller_identity.process_agent_id(),
        "acl": [],
        "summary_l1": [],
        "summary_l2": "",
        "coordination": {"version": 1, "items": []},
    }
    manifest = _coordination_migrate_manifest(manifest)
    _save_manifest(manifest)
    _ladybug_upsert_investigation(investigation_id, title)
    logger.info("Created investigation %s", investigation_id)
    return json.dumps({"status": "created", "manifest": manifest}, indent=2)


# Access rows are text-less AND the newest rows, so any findings[-N:] slice fills up with them.
_NON_FINDING_RECORD_TYPES = frozenset({"access"})


def _only_findings(records: list) -> list:
    """Drop the non-finding rows from a raw findings.jsonl read."""
    return [r for r in records
            if isinstance(r, dict)
            and (r.get("record_type") or r.get("type") or "") not in _NON_FINDING_RECORD_TYPES]


# Structured, low-cardinality metadata only. Free text is deliberately excluded:
# these are facts about the SET, and a prose field has no class to report.
_INVARIANT_FIELDS = ("record_type", "confidence", "resolution", "tier",
                     "authored_by", "agent_id", "source")
# Past this many distinct values a field is an identifier, not a class. Listing it
# restates the data instead of describing it, so only the count is reported.
_INVARIANT_MAX_VALUES = 5
_INVARIANT_ABSENT = "(absent)"


def _field_invariants(findings: list) -> dict:
    """Describe a finding SET by the structured fields its members share.

    This is the deterministic floor under model-authored summaries. At
    ``fidelity="summary"`` or ``"brief"``, it preserves structured facts the
    model could omit or invent, such as every finding sharing one confidence
    tier or one record being a gap.

    Each field is reported as one of three shapes: constant across the set,
    a counted small enumeration, or a distinct-count-only identifier. The
    output is bounded by construction, so nothing is silently shed.
    """
    n = len(findings)
    out: dict = {"n": n, "constant": {}, "varies": {}, "distinct_only": {}}
    if not n:
        return out

    for field in _INVARIANT_FIELDS:
        counts: dict = {}
        for f in findings:
            raw = f.get(field)
            # Older records carry "type" where newer ones carry "record_type".
            if raw in (None, "") and field == "record_type":
                raw = f.get("type")
            value = _INVARIANT_ABSENT if raw in (None, "") else str(raw)
            counts[value] = counts.get(value, 0) + 1
        if not counts or list(counts) == [_INVARIANT_ABSENT]:
            continue  # no finding carried it; say nothing rather than "(absent)×n"
        if len(counts) == 1:
            out["constant"][field] = next(iter(counts))
        elif len(counts) <= _INVARIANT_MAX_VALUES:
            out["varies"][field] = dict(
                sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        else:
            out["distinct_only"][field] = len(counts)

    # Tags are a list per finding, so they get set semantics rather than a class:
    # which tags EVERY finding carries, and how many distinct ones exist at all.
    tag_sets = [{str(t) for t in (f.get("tags") or [])} for f in findings]
    universe: set = set()
    for s in tag_sets:
        universe |= s
    if universe:
        shared = set.intersection(*tag_sets) if all(tag_sets) else set()
        out["tags_on_every_finding"] = sorted(shared)
        out["tags_distinct"] = len(universe)
    return out


# A gap is something that should be checked and has not been; an assumption is a
# working hypothesis carrying no evidence. Both are open obligations, and both are
# most dangerous exactly when they have aged out of the recent window — the older a
# gap is, the more likely everyone has forgotten it is still open. Recency is the
# wrong axis to drop them on.
_PROTECTED_RECORD_TYPES = frozenset({"gap", "assumed"})
# Promotion is off for windows below this. Two reasons. A caller asking for a
# handful of findings wants a tight recent view, and spending half of it on
# promotions distorts a small sample far more than a large one. And concretely:
# grounding.py loads a case with last_n_findings=6 and then takes [:3], which —
# since selection is chronological and promoted records are older than the window
# — would have handed it three gaps and no recent findings at all. Measured on
# dama-gunshot-2026-08-25, which has four gaps among 51 findings, that is exactly
# what happened. The default window of 20 is unaffected.
_MIN_WINDOW_FOR_PROMOTION = 10


def _record_type(finding: dict) -> str:
    return str(finding.get("record_type") or finding.get("type") or "")


def _select_findings(findings: list, limit: int) -> tuple:
    """Pick which findings ``last_n_findings`` returns, and say what it dropped.

    Pure recency silently dropped early ``gap`` and ``assumed`` records from
    long investigations. This selector lets those protected types claim up to
    half the window, newest first, while the rest stay recency-based.

    Whatever does not fit is reported in ``omitted`` instead of disappearing.
    Small windows below ``_MIN_WINDOW_FOR_PROMOTION`` never promote protected
    records, so tight recent views stay recent.

    Returns ``(selected, omitted)`` where selected stays in chronological order.
    """
    total = len(findings)
    if limit <= 0 or total <= limit:
        return list(findings), {}

    kept = list(range(total - limit, total))
    older = range(0, total - limit)
    promotable = ([i for i in older if _record_type(findings[i]) in _PROTECTED_RECORD_TYPES]
                  if limit >= _MIN_WINDOW_FOR_PROMOTION else [])
    max_promoted = max(1, limit // 2)

    promoted = 0
    for i in reversed(promotable):  # newest-first: an older gap loses to a newer one
        if promoted >= max_promoted:
            break
        victim = next((j for j in kept
                       if _record_type(findings[j]) not in _PROTECTED_RECORD_TYPES), None)
        if victim is None:
            break  # every slot already holds a protected finding
        kept.remove(victim)
        kept.append(i)
        promoted += 1
    kept.sort()

    keptset = set(kept)
    by_type: dict = {}
    for i in range(total):
        if i in keptset:
            continue
        rt = _record_type(findings[i]) or "(untyped)"
        by_type[rt] = by_type.get(rt, 0) + 1
    omitted = {
        "count": total - len(kept),
        "by_record_type": dict(sorted(by_type.items(), key=lambda kv: (-kv[1], kv[0]))),
        "promoted_past_the_window": promoted,
        "note": ("Selection is recency plus protected types "
                 f"({', '.join(sorted(_PROTECTED_RECORD_TYPES))}); raise "
                 "last_n_findings or use investigation_search to see the rest."),
    }
    return [findings[i] for i in kept], omitted


_INDEX_HINT_CAP = 50
_INDEX_HINT_TIMEOUT_S = 2.0


def _index_only_hint(investigation_id: str) -> dict:
    """One bounded, fail-open semantic-index lookup for an id missing from the store.

    Servers sharing a Qdrant keep separate stores, so investigation_search can
    surface findings for an id this server cannot load. Returns the extra
    ``investigation_load`` error fields, or {} when the index has nothing or is
    unreachable. Read-only: never writes a store or builds a manifest.
    """
    try:
        from concurrent.futures import ThreadPoolExecutor
        from qdrant_ops import _get_qdrant
        client, col = _get_qdrant()
        if client is None:
            return {}
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        def _scroll():
            points, _ = client.scroll(
                col,
                scroll_filter=Filter(must=[FieldCondition(
                    key="investigation_id", match=MatchValue(value=investigation_id))]),
                limit=_INDEX_HINT_CAP + 1,
                with_payload=False,
                with_vectors=False,
                timeout=max(1, int(_INDEX_HINT_TIMEOUT_S)),
            )
            return len(points)

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            n = pool.submit(_scroll).result(timeout=_INDEX_HINT_TIMEOUT_S)
        finally:
            pool.shutdown(wait=False)
        if not n:
            return {}
        hint = {
            "indexed_findings": min(n, _INDEX_HINT_CAP),
            "indexed_investigation_id": investigation_id,
            "hint": (
                "Findings for this id exist in the shared semantic index but "
                "the investigation is not in this server's store, so there is "
                "no manifest to load. Use investigation_search to read them."
            ),
        }
        if n > _INDEX_HINT_CAP:
            hint["indexed_findings_capped"] = True
        return hint
    except Exception as exc:
        logger.debug("index-only hint for %r skipped: %s", investigation_id, exc)
        return {}


def investigation_load(
    investigation_id: str,
    last_n_findings: int = 20,
    include_retracted: bool = False,
    requesting_agent_id: Optional[str] = None,
    fidelity: str = "full",
) -> str:
    """
    Load an investigation manifest plus a recent-finding view for resuming work.

    Retracted findings are excluded by default so known hallucinations and their
    contaminated lineage do not re-enter recall. They are not lost: set
    ``include_retracted=True`` to include them, and the excluded count is always
    reported as ``excluded_retracted``.

    Args:
        investigation_id: Investigation identifier.
        last_n_findings: Window size (default 20). Mostly recency-based, except
            older ``gap`` and ``assumed`` records may claim up to half the
            window so open obligations do not age out silently. Anything left
            out is reported as ``findings_omitted``.
        include_retracted: Include soft-retracted findings (default False).
        requesting_agent_id: Optional agent_id of the requesting agent. When
                             the investigation has a non-empty ACL, the caller
                             must be the owner or in the ACL, else
                             permission_denied; a member sees findings
                             authored by ACL members or by itself. The caller
                             is the transport-bound identity (a per-agent MCP
                             token or an A2A session), else the local agent
                             (HERMES_AGENT_ID). This argument is self-declared,
                             so it can only narrow: naming a member does not
                             admit a caller that is not one.
        fidelity: Controls how much detail is returned. One of:
                  "full"    — manifest plus recent findings.
                  "summary" — manifest plus ``summary_l1`` and ``summary_l2``
                              instead of the full finding list.
                  "brief"   — manifest plus ``summary_l2`` only.

    Returns:
        JSON with the manifest, total-finding counts, and the view selected by
        ``fidelity``. ``summary`` and ``full`` also include deterministic
        ``field_invariants`` computed over the whole surviving finding set, not
        just the visible window. ``full`` adds ``findings_omitted`` only when
        the window was partial; its presence is the signal that the list is not
        complete.
    """
    manifest = _load_manifest(investigation_id)
    if not manifest:
        out = {
            "error": f"Investigation '{investigation_id}' not found. Call investigation_start first."
        }
        out.update(_index_only_hint(investigation_id))
        return json.dumps(out)
    manifest = _coordination_migrate_manifest(manifest)
    denied = _acl_access_denied(manifest, requesting_agent_id)
    if denied:
        return json.dumps({"error": "permission_denied", "detail": denied})

    # Ensure summary fields exist (backwards-compatible with manifests created before this feature)
    summary_l1 = manifest.get("summary_l1") or []
    summary_l2 = manifest.get("summary_l2") or ""

    if fidelity == "brief":
        return json.dumps({
            "manifest": manifest,
            "fidelity": "brief",
            "summary_l2": summary_l2,
        }, indent=2)

    if fidelity == "summary":
        findings = _only_findings(_read_jsonl(_inv_dir(investigation_id) / "findings.jsonl"))
        all_retracted = _load_retracted_ids(investigation_id)
        total_retracted = len(all_retracted)
        retracted = set() if include_retracted else all_retracted
        excluded_retracted = 0
        if retracted:
            kept = [f for f in findings if str(f.get("id", "")) not in retracted]
            excluded_retracted = len(findings) - len(kept)
            findings = kept
        return json.dumps({
            "manifest": manifest,
            "fidelity": "summary",
            "total_findings": len(findings),
            "summary_l1": summary_l1,
            "summary_l2": summary_l2,
            # summary_l1/l2 are model-authored; this is not. At this fidelity the
            # findings themselves are withheld, so without it every word the
            # caller reads about them is generated.
            "field_invariants": _field_invariants(findings),
            "excluded_retracted": excluded_retracted,
            "total_retracted": total_retracted,
            "include_retracted": include_retracted,
        }, indent=2)

    findings = _only_findings(_read_jsonl(_inv_dir(investigation_id) / "findings.jsonl"))
    all_retracted = _load_retracted_ids(investigation_id)
    total_retracted = len(all_retracted)
    retracted = set() if include_retracted else all_retracted
    excluded_retracted = 0
    if retracted:
        kept = [f for f in findings if str(f.get("id", "")) not in retracted]
        excluded_retracted = len(findings) - len(kept)
        findings = kept

    acl = manifest.get("acl") or []
    viewer = requesting_agent_id or caller_identity.bound_agent_id()
    if viewer and acl:
        acl_set = set(acl)
        findings = [
            f for f in findings
            if f.get("authored_by", "") == viewer
            or f.get("authored_by", "") in acl_set
        ]

    recent, findings_omitted = _select_findings(findings, last_n_findings)
    # Append-log overrides win, else stored/default "open"; findings without these fields read open and not-stale.
    _apply_lifecycle(recent, investigation_id)

    payload = {
        "manifest": manifest,
        "fidelity": "full",
        "total_findings": len(findings),
        "recent_findings": [_wrap_finding_text(f) for f in recent],
        # Computed over every finding that survived filtering, not over the
        # last_n_findings slice: its job is to describe the set the caller is
        # being given a count of, including the part the slice left out.
        "field_invariants": _field_invariants(findings),
        "excluded_retracted": excluded_retracted,
        # Present only when the window actually left something out, so a load that
        # returned everything does not carry a paragraph saying it dropped nothing.
        **({"findings_omitted": findings_omitted} if findings_omitted else {}),
        "total_retracted": total_retracted,
        "include_retracted": include_retracted,
    }
    verifications = _verification_summary(investigation_id)
    if verifications:
        payload["verifications"] = verifications
    return json.dumps(payload, indent=2)


def _verification_summary(investigation_id: str) -> Optional[dict]:
    """Fold finding_verifications.jsonl into something a reader will actually see.

    ``investigation_verify_all`` writes adversarial verdicts to a separate log.
    This surfaces them where readers already look: investigation loads.

    Returns ``None`` when there are no verdicts, so unaffected investigations are
    unchanged. ``degraded`` verdicts are counted separately and never as
    refutations: they mean no model was reached, not that the finding was judged
    false.
    """
    try:
        rows = _read_jsonl(_inv_dir(investigation_id) / "finding_verifications.jsonl")
    except Exception as exc:
        logger.debug("verification summary unreadable for %s: %r", investigation_id, exc)
        return None
    if not rows:
        return None

    # Append-only: last verdict per finding wins, same rule as finding_updates.
    latest: dict = {}
    for r in rows:
        if isinstance(r, dict) and r.get("finding_id"):
            latest[str(r["finding_id"])] = r

    counts = {"refuted": 0, "confirmed": 0, "uncertain": 0, "degraded": 0}
    refuted: list[dict] = []
    for fid, r in latest.items():
        if r.get("degraded"):
            counts["degraded"] += 1
            continue
        verdict = str(r.get("verdict") or "uncertain")
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict == "refuted":
            try:
                conf = float(r.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            refuted.append({"finding_id": fid, "confidence": conf, "ts": r.get("ts")})

    refuted.sort(key=lambda x: -x["confidence"])
    # A degraded row means no verifier was reached: it is an attempt, not a verification.
    out = {"counts": counts, "verified_findings": len(latest) - counts["degraded"],
           "verification_attempts": len(latest)}
    if refuted:
        out["refuted"] = refuted
        out["hint"] = ("adversarial verdicts, advisory only — they do NOT change a "
                       "finding's resolution. Review, then finding_resolve if warranted.")
    return out


def _retracted_as_of(events: list[tuple[str, bool]], as_of_dt: datetime) -> bool:
    """True when the last retraction-log entry at or before ``as_of_dt`` is active."""
    state = False
    for ts, active in events:
        try:
            ev_dt = datetime.fromisoformat(ts)
        except (ValueError, TypeError):
            continue
        if ev_dt.tzinfo is None:
            ev_dt = ev_dt.replace(tzinfo=timezone.utc)
        if ev_dt <= as_of_dt:
            state = active
    return state


def investigation_as_of(
    investigation_id: str,
    as_of_timestamp: str,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Return findings as they were believed at a specific time.

    A finding is included only if it already existed
    (``created_at_ts <= as_of_epoch``) and either has no ``valid_until`` or
    stays valid through ``as_of_timestamp``, and was not retracted at that
    moment per ``retractions.jsonl``. This enables bi-temporal
    reconstruction even after later supersession or retraction.

    Args:
        investigation_id: Investigation identifier.
        as_of_timestamp: ISO8601 timestamp (e.g. "2024-01-15T10:30:00+00:00").
                         Findings created after this moment are excluded, and
                         findings whose valid_until is before this moment are
                         also excluded.
        requesting_agent_id: Optional agent_id. Same ACL rule as
                             investigation_load: the transport-bound (or local)
                             caller must be allowed, and a named agent can only
                             narrow that.

    Returns:
        JSON ``{"investigation_id","as_of","findings","count"}``, or
        ``{"error": ...}``.
    """
    try:
        manifest = _load_manifest(investigation_id)
        if not manifest:
            return json.dumps({"error": f"Investigation '{investigation_id}' not found."})
        denied = _acl_access_denied(manifest, requesting_agent_id)
        if denied:
            return json.dumps({"error": "permission_denied", "detail": denied})

        try:
            as_of_dt = datetime.fromisoformat(as_of_timestamp)
            # Make timezone-aware if naive (assume UTC)
            if as_of_dt.tzinfo is None:
                as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
            as_of_epoch = int(as_of_dt.timestamp())
        except (ValueError, TypeError) as exc:
            return json.dumps({"error": f"Invalid as_of_timestamp: {exc}"})

        findings_path = _inv_dir(investigation_id) / "findings.jsonl"
        all_findings = _read_jsonl(findings_path)
        # Retraction intervals come from the append-only log, so memory_restore
        # is an exact inverse. Older retracts also stamped valid_until with the
        # retraction ts; that stamp defers to the log instead of hiding for good.
        retraction_events = _retraction_events(_inv_dir(investigation_id) / "retractions.jsonl")

        result_findings = []
        for f in all_findings:
            created_at_ts = f.get("created_at_ts")
            if created_at_ts is None:
                # Older findings without created_at_ts: include them (fail-open)
                pass
            elif int(created_at_ts) > as_of_epoch:
                continue

            fid_events = retraction_events.get(str(f.get("id") or ""), [])
            if _retracted_as_of(fid_events, as_of_dt):
                continue

            valid_until = f.get("valid_until")
            if valid_until is not None and any(
                active and ts == str(valid_until) for ts, active in fid_events
            ):
                valid_until = None
            if valid_until is not None:
                try:
                    vu_dt = datetime.fromisoformat(str(valid_until))
                    if vu_dt.tzinfo is None:
                        vu_dt = vu_dt.replace(tzinfo=timezone.utc)
                    if vu_dt < as_of_dt:
                        continue
                except (ValueError, TypeError) as exc:
                    logger.debug("investigation_as_of: valid_until parse failed (fail-open): %r", exc)
                    pass  # fail-open: include if valid_until can't be parsed

            result_findings.append(f)

        return json.dumps({
            "investigation_id": investigation_id,
            "as_of": as_of_timestamp,
            "findings": [_wrap_finding_text(f) for f in result_findings],
            "count": len(result_findings),
        }, indent=2)
    except Exception as exc:
        logger.exception("investigation_as_of failed")
        return json.dumps({"error": f"investigation_as_of failed: {exc}"})


def investigation_note(
    investigation_id: str,
    field: str,
    value: str,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Update a manifest field for the investigation. Use to track the working
    hypothesis, next action, open questions, and which sources have been checked.

    Args:
        investigation_id: Investigation identifier.
        field: One of:
               context             — overwrite the investigation context (corrects stale
                                     framing set at creation time).
               hypothesis          — current working hypothesis (overwrite).
               next_step           — recommended next action (overwrite).
               open_question_add   — append a question to the open list.
               open_question_remove — remove a question from the open list.
               checked_source      — mark a source as checked; format as
                                     "tool_name: one-line summary of what was found".
               closed_summary      — close the investigation with a final summary.

    Returns:
        JSON with the updated manifest.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    manifest = _load_manifest(investigation_id)
    if not manifest:
        return json.dumps({"error": f"Investigation '{investigation_id}' not found."})

    raw_value = value if isinstance(value, str) else ("" if value is None else str(value))
    if field in ("context", "hypothesis", "next_step"):
        stripped = raw_value.strip()
        if not stripped:
            return json.dumps({"error": f"Field '{field}' must not be empty or whitespace-only."})
        manifest[field] = stripped
        manifest[f"{field}_ts"] = _now()
    elif field == "open_question_add":
        stripped = raw_value.strip()
        if not stripped:
            return json.dumps({"error": "open_question_add value must not be empty"})
        if stripped not in manifest["open_questions"]:
            manifest["open_questions"].append(stripped)
    elif field == "open_question_remove":
        stripped = raw_value.strip()
        if not stripped:
            return json.dumps({"error": "open_question_remove value must not be empty"})
        manifest["open_questions"] = [q for q in manifest["open_questions"] if q != stripped]
    elif field == "checked_source":
        parts = raw_value.rsplit(":", 1)
        tool = parts[0].strip()
        summary = parts[1].strip() if len(parts) > 1 else ""
        if not tool:
            return json.dumps({"error": "checked_source tool name must not be empty"})
        if not summary:
            return json.dumps({"error": "checked_source summary must not be empty"})
        manifest["checked_sources"].setdefault(tool, []).append({"summary": summary, "ts": _now()})
    elif field == "closed_summary":
        stripped = raw_value.strip()
        if not stripped:
            return json.dumps({"error": "closed_summary must not be empty or whitespace-only."})
        manifest["closed_summary"] = stripped
        manifest["status"] = "closed"
        manifest["closed_at"] = _now()
    else:
        return json.dumps({
            "error": (
                f"Unknown field '{field}'. Valid: context, hypothesis, next_step, "
                "open_question_add, open_question_remove, checked_source, closed_summary"
            )
        })

    _save_manifest(manifest)
    _event_log_append({
        "op": "note",
        "investigation_id": investigation_id,
        "field": field,
    })
    return json.dumps({"updated": field, "manifest": manifest}, indent=2)


def investigation_reflect(investigation_id: str, requesting_agent_id: Optional[str] = None) -> str:
    """
    Synthesize the current state of an investigation. Returns a structured
    summary of what has been established, what is still open, and what has
    not been checked. Call before write actions, at handoff points, or when
    context is growing long.

    Args:
        investigation_id: Investigation identifier.

    Returns:
        JSON reflection: finding breakdown, open questions, gaps, hypothesis,
        checked vs unchecked sources, most recent findings per type,
        summary_l1/summary_l2, and an optional plain-text ``self_critique``
        skeptical pass when the local model is available.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    manifest = _load_manifest(investigation_id)
    if not manifest:
        return json.dumps({"error": f"Investigation '{investigation_id}' not found."})

    findings = _only_findings(_read_jsonl(_inv_dir(investigation_id) / "findings.jsonl"))
    retracted = _load_retracted_ids(investigation_id)
    excluded_retracted = 0
    if retracted:
        kept = [f for f in findings if str(f.get("id", "")) not in retracted]
        excluded_retracted = len(findings) - len(kept)
        findings = kept

    by_type: dict[str, list] = {"observed": [], "inferred": [], "assumed": [], "gap": []}
    for f in findings:
        by_type.setdefault(f.get("type", "observed"), []).append(f)

    # Fail-open: degrades to empty lists, never blocks reflect.
    checks = _compute_self_check(investigation_id)
    self_check = {
        "unsupported_observed": [
            {
                "refs": v.refs,
                "excerpt": v.subject_excerpt,
                "rationale": v.rationale,
                "decision": v.decision,
                "confidence": v.confidence,
            }
            for v in checks["unsupported_observed"]
        ],
        "contradictions": [
            {
                "refs": v.refs,
                "excerpt": v.subject_excerpt,
                "rationale": v.rationale,
                "decision": v.decision,
                "confidence": v.confidence,
            }
            for v in checks["contradictions"]
        ],
        "hallucination_candidates": checks.get("hallucination_candidates", []),
    }

    entity_counts: dict[str, dict[str, int]] = {
        "ips": {}, "emails": {}, "hostnames": {}, "hashes": {}, "cves": {}
    }
    for f in findings:
        for etype, vals in (f.get("entities") or {}).items():
            if etype in entity_counts:
                for v in (vals or []):
                    v = str(v).lower()
                    if v:
                        entity_counts[etype][v] = entity_counts[etype].get(v, 0) + 1
    key_entities = {
        etype: sorted(freq.items(), key=lambda x: x[1], reverse=True)[:5]
        for etype, freq in entity_counts.items()
        if freq
    }

    # Persisted to the manifest so investigation_load need not re-read findings; fail-open to the deterministic summary.
    summary_l1: list[str] = []
    summary_l2: str = ""
    self_critique: Optional[str] = None
    try:
        last_20 = findings[-20:]
        try:
            from memcheck import llm as _llm
            if _llm.llm_available() and last_20:
                context_bullets = _reflect_context_bullets(last_20, investigation_id)
                l1_prompt = (
                    f"Investigation: {manifest['title']}\n"
                    f"Recent findings (up to 20):\n{context_bullets}\n\n"
                    "Produce exactly 5-7 concise key-point bullet strings that capture "
                    "the most important things known so far. Each bullet should be a "
                    "single sentence under 120 characters. Reply with ONLY a JSON array "
                    "of strings, no other text. Example: [\"First point.\", \"Second point.\"]"
                )
                # json_mode=False on purpose: Ollama's format=json coerces the reply to an OBJECT, and this prompt needs a bare ARRAY.
                l1_raw = _llm.call_llm(l1_prompt, timeout=60.0)
                if l1_raw:
                    try:
                        parsed = json.loads(l1_raw)
                        # Accept a bare array, or one wrapped in a single-key object.
                        if isinstance(parsed, dict):
                            for _v in parsed.values():
                                if isinstance(_v, list):
                                    parsed = _v
                                    break
                        if isinstance(parsed, list):
                            summary_l1 = [str(b) for b in parsed if str(b).strip()][:7]
                    except Exception as _l1_exc:
                        logger.debug("investigation_reflect: L1 summary JSON parse failed (fail-open): %r", _l1_exc)

                if summary_l1:
                    l2_prompt = (
                        f"Investigation: {manifest['title']}\n"
                        f"Key points:\n" + "\n".join(f"- {b}" for b in summary_l1) + "\n\n"
                        "Write a 2-3 sentence 'state of knowledge' paragraph summarising "
                        "what is established, what is uncertain, and what remains to check. "
                        "Be direct and concise. Reply with only the paragraph text."
                    )
                    l2_raw = _llm.call_llm(l2_prompt, timeout=60.0)
                    if l2_raw:
                        summary_l2 = l2_raw.strip()

                critique_prompt = (
                    f"Investigation: {manifest['title']}\n"
                    f"Recent findings (up to 20):\n{context_bullets}\n\n"
                    "What in this investigation's current state is weakest, least verified, "
                    "most likely to be an unfounded assumption, or most likely to be wrong? "
                    "Be specific and cite which findings/claims are weakest by finding id when visible. "
                    "Reply with ONLY 2-4 short bullet lines of plain text, one concern per line."
                )
                critique_raw = _llm.call_llm(critique_prompt, timeout=60.0)
                if critique_raw:
                    critique_lines = [line.strip() for line in str(critique_raw).splitlines() if line.strip()]
                    bullet_lines = [line for line in critique_lines if line.lstrip().startswith(("-", "*"))]
                    if bullet_lines:
                        critique_lines = bullet_lines
                    if critique_lines:
                        self_critique = "\n".join(critique_lines[:4])
        except Exception as exc:
            logger.debug("investigation_reflect: LLM summary ladder failed (fail-open): %r", exc)

        # Deterministic fallback when LLM is unavailable or failed to produce output
        if not summary_l1:
            summary_l1 = []
            for f in findings[-5:]:
                text = str(f.get("text", "")).strip()
                if not text:
                    continue
                prov = provenance_fields(f)
                summary_l1.append(
                    f"[{str(f.get('type') or f.get('record_type') or '?')}"
                    f" source={str(f.get('source') or 'unknown')[:60]}"
                    f" confidence={str(f.get('confidence') or 'medium')}"
                    f" provenance={prov.get('evidence_provenance_tier')}] "
                    f"{text[:100]}"
                )
        if not summary_l2:
            n = len(findings)
            latest_text = str(findings[-1].get("text", "")) if findings else ""
            latest_meta = ""
            if findings:
                latest = findings[-1]
                latest_prov = provenance_fields(latest)
                latest_meta = (
                    f" [{str(latest.get('type') or latest.get('record_type') or '?')}"
                    f" source={str(latest.get('source') or 'unknown')[:60]}"
                    f" confidence={str(latest.get('confidence') or 'medium')}"
                    f" provenance={latest_prov.get('evidence_provenance_tier')}]"
                )
            summary_l2 = (
                f"Investigation with {n} finding{'s' if n != 1 else ''}."
                + (f" Latest{latest_meta}: {latest_text[:200]}" if latest_text else "")
            )

        # Persist to manifest (write-through cache via _save_manifest)
        manifest["summary_l1"] = summary_l1
        manifest["summary_l2"] = summary_l2
        _save_manifest(manifest)
    except Exception as exc:
        logger.debug("investigation_reflect: summary ladder persist failed (fail-open): %r", exc)  # fail-open: summary generation never breaks reflect

    result = {
        "investigation_id": investigation_id,
        "title": manifest["title"],
        "status": manifest["status"],
        "hypothesis": manifest["hypothesis"],
        "next_step": manifest["next_step"],
        "finding_counts": {t: len(v) for t, v in by_type.items()},
        "open_questions": manifest["open_questions"],
        "checked_sources": manifest["checked_sources"],
        "gaps": [
            wrap_untrusted_memory_text(
                f["text"],
                origin="loci_memory",
                investigation_id=investigation_id,
                finding_id=f.get("id", ""),
                kind=f.get("type") or f.get("record_type") or "gap",
                source=f.get("source", ""),
            )
            for f in by_type.get("gap", [])
        ],
        "recent_per_type": {
            t: [_wrap_finding_text(entry) for entry in entries[-3:]]
            for t, entries in by_type.items() if entries
        },
        "key_entities": key_entities,
        "excluded_retracted": excluded_retracted,
        "self_check": self_check,
        "summary_l1": summary_l1,
        "summary_l2": summary_l2,
    }
    if self_critique:
        result["self_critique"] = self_critique
    return json.dumps(result, indent=2)


def investigation_finding_provenance(
    finding_id: str,
    investigation_id: str,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Trace a finding back through its derivation chain to root observed evidence.

    Follows the ``derived_from`` links stored on each finding, walking up the
    chain until it reaches findings with no parent (root observations) or a
    cycle is detected. Returns the full chain so the analyst can verify that
    an inference is actually grounded in observed data and not built on top of
    another inference or assumption.

    A chain that terminates in an ``assumed`` finding — rather than ``observed``
    data — means the conclusion is a hypothesis chain, not an evidence chain.

    Args:
        finding_id: The ID of the finding to trace.
        investigation_id: The investigation containing the finding.

    Returns:
        JSON with the chain from the target finding to its root evidence,
        each node annotated with its type, confidence, source, and text.
    """
    _acl_denied = acl_denied_json(investigation_id, requesting_agent_id)
    if _acl_denied:
        return _acl_denied
    # Not _inv_dir(): it creates the directory, so a bad id would silently leave an empty investigation behind.
    inv_path = _root() / _validated_investigation_id(investigation_id)
    if not inv_path.is_dir():
        return json.dumps({"error": f"Investigation '{investigation_id}' not found."})

    findings_by_id: dict[str, dict] = {
        str(f.get("id", "")): f
        for f in _read_jsonl(inv_path / "findings.jsonl")
        if f.get("id")
    }

    target = findings_by_id.get(finding_id)
    if not target:
        return json.dumps({"error": f"Finding '{finding_id}' not found in '{investigation_id}'"})

    chain: list[dict] = []
    visited: set[str] = set()
    current_id = finding_id
    _MAX_CHAIN_DEPTH = 5

    while current_id and current_id not in visited and len(chain) < _MAX_CHAIN_DEPTH:
        visited.add(current_id)
        node = findings_by_id.get(current_id)
        if not node:
            chain.append({"finding_id": current_id, "error": "not_found"})
            break
        chain.append({
            "finding_id": current_id,
            "ts": node.get("ts"),
            "record_type": node.get("record_type") or node.get("type"),
            "confidence": node.get("confidence"),
            "numeric_confidence": _node_numeric_confidence(node),
            "source": node.get("source"),
            "text": wrap_untrusted_memory_text(
                str(node.get("text", ""))[:400],
                origin="loci_memory",
                investigation_id=investigation_id,
                finding_id=current_id,
                kind=node.get("record_type") or node.get("type") or "finding",
                source=node.get("source"),
            ),
            "derived_from": node.get("derived_from", []),
        })
        # Only the first parent is followed: grounded_in_observed reflects the first-listed branch only.
        parents = node.get("derived_from") or []
        if not parents:
            break
        current_id = str(parents[0]) if parents else None

    root = chain[-1] if chain else None
    root_type = root.get("record_type") if root else None
    grounded = root_type == "observed"

    # A finding without numeric_confidence resolves from its own confidence label
    # (_node_numeric_confidence); an unstamped record is not worth 1.0.
    try:
        aggregate_confidence = 1.0
        for node_entry in chain:
            if "error" not in node_entry:
                nc = node_entry.get("numeric_confidence", _NEUTRAL_NUMERIC_CONFIDENCE)
                try:
                    aggregate_confidence *= float(nc)
                except (TypeError, ValueError) as exc:
                    logger.debug("investigation_finding_provenance: fail-open swallow: %r", exc)
        aggregate_confidence = round(aggregate_confidence, 6)
    except Exception:
        aggregate_confidence = None

    return json.dumps({
        "investigation_id": investigation_id,
        "chain_length": len(chain),
        "grounded_in_observed": grounded,
        "grounding_assessment": (
            "fully grounded" if grounded
            else f"chain terminates in '{root_type}' — not directly observed evidence"
        ),
        "aggregate_confidence": aggregate_confidence,
        "chain": chain,
    }, indent=2, default=str)


def investigation_list(
    limit: int = 30,
    offset: int = 0,
    summary: bool = True,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    List investigations, newest-updated first.

    The default is bounded to avoid tool-result overflow: return ``limit``
    investigations starting at ``offset``. ``summary=True`` returns compact
    rows; ``summary=False`` adds ``created_at``, ``open_questions_count``,
    ``hypothesis``, ``visibility``, and ``tier_counts``.

    Args:
        limit: Max investigations to return (default 30). Use 0 or a negative
            value for no limit. ``offset`` is still honored, so limit<=0 means
            "everything starting at offset", not the entire list.
        offset: Number of investigations to skip from the front (default 0).
            Always applied, including when limit<=0.
        summary: If True (default), return only compact fields; if False,
            return the full record including tier counts.

    Returns:
        JSON: {"investigations": [...], "total": N, "limit": ..., "offset": ...,
        "skipped_investigations": [{"investigation_id", "reason"}]}. Directories
        whose name fails id validation (e.g. a legacy ``undefined``) or whose
        manifest cannot be read are listed in ``skipped_investigations`` and
        excluded from ``total``, instead of failing the call.
    """
    # Coerce BEFORE any early return, so the empty-root path and the normal path echo the same normalized ints.
    try:
        offset = max(0, int(offset))
    except (TypeError, ValueError):
        offset = 0
    # None collapses into the documented limit<=0 no-limit case; garbage falls back to the default.
    if limit is None:
        limit = 0
    else:
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 30

    # None and '' must preserve summary=True: only 'false'/'0'/'no' may select the overflow-prone full mode.
    if summary is None:
        summary = True
    elif isinstance(summary, str):
        summary = summary.strip().lower() not in ("false", "0", "no")
    else:
        summary = bool(summary)

    if not _root().exists():
        return json.dumps({"investigations": [], "total": 0, "limit": limit, "offset": offset,
                           "skipped_investigations": []})

    def _mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    # Filter to real investigation dirs first: pagination is over investigations, and the findings scan only runs for the page returned.
    # Per-dir fail-safe: one legacy dir whose name no longer validates (e.g. 'undefined', created before
    # ids were validated) or whose manifest is unreadable must not fail every page. It is reported in
    # skipped_investigations and left on disk untouched.
    entries = []
    skipped = []
    for d in sorted(_root().iterdir(), key=_mtime, reverse=True):
        if not d.is_dir():
            continue
        try:
            manifest = _load_manifest(d.name)
        except (ValueError, TypeError, OSError) as exc:  # TypeError: a non-object manifest.json
            skipped.append({"investigation_id": d.name, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if manifest is None:
            continue
        if not isinstance(manifest, dict):
            skipped.append({"investigation_id": d.name, "reason": "manifest.json is not a JSON object"})
            continue
        if _acl_access_denied(manifest, requesting_agent_id):
            continue          # titles, hypotheses and visibility of a private investigation are not listed to a non-member
        entries.append((d, manifest))

    total = len(entries)

    if limit <= 0:
        page = entries[offset:]
    else:
        page = entries[offset:offset + limit]

    investigations = []
    for d, manifest in page:
        # .get(): a legacy manifest missing a field must not fail the whole page with a KeyError.
        record = {
            "id": manifest.get("id") or d.name,
            "title": manifest.get("title"),
            "status": manifest.get("status"),
            "updated_at": manifest.get("updated_at"),
            "finding_counts": manifest.get("finding_counts") or {},
        }
        if not summary:
            tier_counts = {"hot": 0, "warm": 0, "cold": 0}
            try:
                findings_path = d / "findings.jsonl"
                for f in _read_jsonl(findings_path):
                    t = f.get("tier", "warm")
                    if t in tier_counts:
                        tier_counts[t] += 1
                    else:
                        tier_counts["warm"] += 1  # default for legacy findings
            except Exception as exc:
                logger.debug("investigation_list: tier count scan failed (fail-open): %r", exc)
                pass  # fail-open
            # acl only feeds visibility, a full-mode-only field, so the summary path skips the lookup.
            acl = manifest.get("acl") or []
            record.update({
                "created_at": manifest.get("created_at"),
                "open_questions_count": len(manifest.get("open_questions") or []),
                "hypothesis": manifest.get("hypothesis"),
                "visibility": "shared" if acl else "private",
                "tier_counts": tier_counts,
            })
        investigations.append(record)

    return json.dumps({
        "investigations": investigations,
        "total": total,
        "limit": limit,
        "offset": offset,
        "skipped_investigations": skipped,
    }, indent=2)


def investigation_share(
    investigation_id: str,
    agent_ids: list,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Grant investigation access to one or more agents.

    Adds ``agent_ids`` to the investigation ACL. Idempotent: already-present
    agents are left as-is. Only the owner or an existing ACL member may change
    the ACL (an unnamed caller is the local agent, ``HERMES_AGENT_ID``).

    Args:
        investigation_id: Investigation identifier.
        agent_ids: List of agent_id strings to add to the ACL.
        requesting_agent_id: Optional agent_id of the caller.

    Returns:
        JSON: {"shared_with": [...], "total_acl": N}
        On error: {"error": "<message>"}
    """
    try:
        manifest = _load_manifest(investigation_id)
        if not manifest:
            return json.dumps({"error": f"Investigation '{investigation_id}' not found."})
        denied = _acl_access_denied(manifest, requesting_agent_id, open_when_acl_empty=False)
        if denied:
            return json.dumps({"error": "permission_denied", "detail": denied})

        current_acl = list(manifest.get("acl") or [])
        current_set = set(current_acl)
        added = []
        for agent_id in (agent_ids or []):
            if agent_id and agent_id not in current_set:
                current_acl.append(agent_id)
                current_set.add(agent_id)
                added.append(agent_id)

        manifest["acl"] = current_acl
        claimed = None
        if not manifest.get("owner"):
            # An investigation from before owners were recorded: whoever makes the first ACL change (the transport-bound
            # caller, else this process; never the self-declared requesting_agent_id) becomes its owner, so a later caller
            # cannot take it over by sharing it with itself.
            claimed = caller_identity.bound_agent_id() or caller_identity.process_agent_id() or None
            if claimed:
                manifest["owner"] = claimed
        _save_manifest(manifest)

        out = {
            "shared_with": added,
            "total_acl": len(current_acl),
        }
        if claimed:
            out["owner_claimed"] = claimed
        return json.dumps(out, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def investigation_unshare(
    investigation_id: str,
    agent_ids: list,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Revoke investigation access from one or more agents.

    Removes ``agent_ids`` from the ACL. Idempotent: missing agents are ignored.
    Only the owner or an existing ACL member may change the ACL.

    Args:
        investigation_id: Investigation identifier.
        agent_ids: List of agent_id strings to remove from the ACL.
        requesting_agent_id: Optional agent_id of the caller.

    Returns:
        JSON: {"removed": [...], "total_acl": N}
        On error: {"error": "<message>"}
    """
    try:
        manifest = _load_manifest(investigation_id)
        if not manifest:
            return json.dumps({"error": f"Investigation '{investigation_id}' not found."})
        denied = _acl_access_denied(manifest, requesting_agent_id, open_when_acl_empty=False)
        if denied:
            return json.dumps({"error": "permission_denied", "detail": denied})

        current_acl = list(manifest.get("acl") or [])
        remove_set = set(agent_ids or [])
        removed = [a for a in current_acl if a in remove_set]
        current_acl = [a for a in current_acl if a not in remove_set]

        manifest["acl"] = current_acl
        _save_manifest(manifest)

        return json.dumps({
            "removed": removed,
            "total_acl": len(current_acl),
        }, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# Bundle 1.1 adds the lifecycle logs; 1.0 bundles (no logs) still import.
_BUNDLE_SCHEMA_VERSION = "1.1"
_IMPORTABLE_SCHEMA_VERSIONS = ("1.0", "1.1")
_BUNDLE_LIFECYCLE_LOGS = {
    "retractions": "retractions.jsonl",
    "finding_updates": "finding_updates.jsonl",
    "finding_verifications": "finding_verifications.jsonl",
}
# Manifest fields an import takes from the bundle. Everything else — owner, acl,
# coordination leases, finding_counts, ids and timestamps — is the importer's own
# or is recomputed, never trusted from an untrusted bundle.
_IMPORTED_MANIFEST_FIELDS = (
    "title", "context", "status", "hypothesis", "open_questions", "next_step",
    "checked_sources", "closed_at", "closed_summary", "summary_l1", "summary_l2",
)


def investigation_export(
    investigation_id: str,
    include_embeddings: bool = False,
    requesting_agent_id: Optional[str] = None,
) -> str:
    """
    Export an investigation as a portable JSON bundle.

    The bundle (schema 1.1) includes the manifest, findings, conflicts,
    entities, and the lifecycle logs that decide how those findings read:
    retractions, resolution updates and verification verdicts. Without them an
    import would bring retracted findings back live and reset every resolution.
    ``include_embeddings`` is accepted for forward compatibility, but embeddings
    are not yet exported.

    Args:
        investigation_id: Investigation identifier to export.
        include_embeddings: Reserved for future use — embeddings are not yet
                            included.  Pass ``True`` to opt-in once supported.
        requesting_agent_id: Optional agent_id of the caller. An investigation
                             with a non-empty ACL is exported only to its owner
                             or an ACL member.

    Returns:
        JSON: {"exported": true, "investigation_id": str, "bundle": {...},
               "finding_count": int, "size_bytes": int}
        On error: {"error": str}
    """
    if is_quarantine(investigation_id):
        # An export/import round trip would give quarantine claims a fresh, searchable id.
        return json.dumps({"error": "quarantine_not_retrievable", "investigation_id": investigation_id})
    try:
        manifest = _load_manifest(investigation_id)
        if not manifest:
            return json.dumps({"error": f"Investigation '{investigation_id}' not found."})
        denied = _acl_access_denied(manifest, requesting_agent_id)
        if denied:
            return json.dumps({"error": "permission_denied", "detail": denied})

        inv_dir = _inv_dir(investigation_id)

        findings_raw = _read_jsonl(inv_dir / "findings.jsonl")
        findings = [
            (
                apply_finding_fingerprints(
                    finding,
                    source=finding.get("source"),
                    explicit_provenance_tier=(
                        (finding.get("metadata") or {}).get("evidence_provenance_tier")
                        if isinstance(finding.get("metadata"), dict)
                        else None
                    ),
                )
                if isinstance(finding, dict)
                else finding
            )
            for finding in findings_raw
        ]
        conflicts = _read_jsonl(inv_dir / "conflicts.jsonl")
        entities = _read_jsonl(inv_dir / "entities.jsonl")

        bundle = {
            "schema_version": _BUNDLE_SCHEMA_VERSION,
            "exported_at": _now(),
            "manifest": manifest,
            "findings": findings,
            "conflicts": conflicts,
            "entities": entities,
        }
        for key, filename in _BUNDLE_LIFECYCLE_LOGS.items():
            bundle[key] = _read_jsonl(inv_dir / filename)

        bundle_str = json.dumps(bundle)
        size_bytes = len(bundle_str.encode("utf-8"))

        return json.dumps({
            "exported": True,
            "investigation_id": investigation_id,
            "bundle": bundle,
            "finding_count": len(findings),
            "size_bytes": size_bytes,
        })
    except Exception as exc:
        logger.warning("investigation_export failed: %s", exc)
        return json.dumps({"error": f"Export failed: {exc}"})


def _remap_ref(value, id_map: dict):
    """Map a finding-id reference (a str or a list of them) through ``id_map``;
    anything not in the map (e.g. a free-text claim) is left as it was."""
    if isinstance(value, str):
        return id_map.get(value, value)
    if isinstance(value, list):
        return [id_map.get(v, v) if isinstance(v, str) else v for v in value]
    return value


_TIER_KEYS = ("evidence_provenance_tier", "provenance_tier", "evidence_kind")


def _downgrade_ungranted_tier(finding: dict) -> None:
    """A tier this caller could not write directly (human_authored without a grant, in any alias or key the
    provenance firewall reads) becomes model_asserted in every tier key; the raw claim is kept as
    ``imported_tier_claimed``."""
    raw = _asserted_raw_tier(finding)
    if not raw or _tier_grant_error(normalize_provenance_tier(finding)) is None:
        return
    finding["imported_tier_claimed"] = raw
    for k in _TIER_KEYS:
        if k in finding:
            finding[k] = "model_asserted"
    finding["evidence_provenance_tier"] = "model_asserted"
    meta = finding.get("metadata")
    if isinstance(meta, dict):
        finding["metadata"] = {**meta, **{k: "model_asserted" for k in _TIER_KEYS if k in meta}}


def investigation_import(
    bundle_json: str,
    new_title: Optional[str] = None,
) -> str:
    """
    Import an ``investigation_export`` bundle under a new investigation ID.

    A fresh UUID is always assigned; the original ID is preserved as
    ``imported_from``. Every finding also gets a fresh id (the bundle's id is
    kept as ``imported_finding_id``) so the import can never overwrite another
    investigation's Qdrant points. The importer owns the copy: owner is the local
    agent, the ACL is empty, coordination leases are dropped and finding counts
    are recomputed. Retractions, resolutions and verifications carried by a 1.1
    bundle are replayed onto the new ids; 1.0 bundles, which have none, still
    import. Findings are re-indexed into Qdrant on a best-effort, fail-open
    basis, and ``qdrant_indexed`` counts only confirmed upserts.

    Args:
        bundle_json: The JSON string produced by ``investigation_export`` (the
                     value of the ``bundle`` key, or the whole export response).
        new_title: Optional override for the investigation title.  When omitted
                   the original title from the bundle is used.

    Returns:
        JSON: {"imported": true, "new_investigation_id": str,
               "original_investigation_id": str, "schema_version": str,
               "findings_imported": int, "skipped_invalid": int,
               "retractions_imported": int, "resolutions_imported": int,
               "verifications_imported": int, "qdrant_indexed": int,
               "qdrant_failed": int}
        On error: {"error": str}
    """
    _MAX_BUNDLE_BYTES = 10 * 1024 * 1024  # 10 MB
    try:
        raw_bytes = bundle_json.encode("utf-8") if isinstance(bundle_json, str) else bundle_json
        if len(raw_bytes) > _MAX_BUNDLE_BYTES:
            return json.dumps({"error": "bundle too large"})

        try:
            data = json.loads(bundle_json)
        except Exception as exc:
            return json.dumps({"error": f"Invalid JSON in bundle_json: {exc}"})

        # Accept either the raw bundle or the whole export response.
        if "bundle" in data and isinstance(data.get("bundle"), dict):
            data = data["bundle"]

        schema_version = data.get("schema_version")
        if schema_version not in _IMPORTABLE_SCHEMA_VERSIONS:
            return json.dumps({
                "error": f"Unsupported schema_version: {schema_version!r}. "
                         f"Expected one of {list(_IMPORTABLE_SCHEMA_VERSIONS)}."
            })

        required_keys = {"manifest", "findings"}
        missing = required_keys - set(data.keys())
        if missing:
            return json.dumps({"error": f"Bundle is missing required keys: {sorted(missing)}"})

        src_manifest = data["manifest"]
        if not isinstance(src_manifest, dict):
            return json.dumps({"error": "Bundle manifest is not a dict."})

        original_id = src_manifest.get("id", "unknown")
        if is_quarantine(original_id) or any(isinstance(f, dict) and names_quarantine(f)
                                             for f in (data.get("findings") or [])):
            return json.dumps({"error": "quarantine_not_retrievable", "detail": "a quarantine bundle is never imported"})

        new_id = str(uuid.uuid4())

        findings = data.get("findings") or []
        if not isinstance(findings, list):
            findings = []

        # Fresh ids for every row: the bundle is untrusted, and its ids are the
        # source investigation's Qdrant point ids.
        id_map: dict[str, str] = {}
        new_findings: list[dict] = []
        skipped_invalid = 0
        for finding in findings:
            if not isinstance(finding, dict):
                skipped_invalid += 1
                continue
            f = dict(finding)
            old_fid = str(f.get("id") or "")
            f["id"] = id_map.get(old_fid) or str(uuid.uuid4())
            if old_fid:
                f["imported_finding_id"] = old_fid
                id_map[old_fid] = f["id"]
            f["investigation_id"] = new_id
            _downgrade_ungranted_tier(f)
            new_findings.append(f)
        for f in new_findings:
            for ref_key in ("derived_from", "finding_id"):
                if ref_key in f:
                    f[ref_key] = _remap_ref(f[ref_key], id_map)

        now = _now()
        finding_counts = {"observed": 0, "inferred": 0, "assumed": 0, "gap": 0}
        for f in new_findings:
            ftype = str(f.get("type") or "")
            if ftype in finding_counts:
                finding_counts[ftype] += 1
        new_manifest = {
            "id": new_id,
            "title": "",
            "context": "",
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "hypothesis": None,
            "open_questions": [],
            "next_step": None,
            "checked_sources": {},
            "finding_counts": finding_counts,
            "closed_at": None,
            "closed_summary": None,
            "owner": os.environ.get("HERMES_AGENT_ID", ""),
            "acl": [],
            "summary_l1": [],
            "summary_l2": "",
            "coordination": {"version": 1, "items": []},
        }
        for key in _IMPORTED_MANIFEST_FIELDS:
            if key in src_manifest:
                new_manifest[key] = src_manifest[key]
        new_manifest["imported_from"] = original_id
        if new_title:
            new_manifest["title"] = new_title

        inv_dir = _inv_dir(new_id)
        _save_manifest(new_manifest)

        findings_path = inv_dir / "findings.jsonl"
        for f in new_findings:
            _append_jsonl(findings_path, f)

        conflicts = data.get("conflicts")
        if conflicts and isinstance(conflicts, list):
            conflicts_path = inv_dir / "conflicts.jsonl"
            for entry in conflicts:
                if isinstance(entry, dict):
                    entry = dict(entry)
                    entry["investigation_id"] = new_id
                    for ref_key in ("finding_id_a", "finding_id_b"):
                        if ref_key in entry:
                            entry[ref_key] = _remap_ref(entry[ref_key], id_map)
                    _append_jsonl(conflicts_path, entry)

        entities = data.get("entities")
        if entities and isinstance(entities, list):
            entities_path = inv_dir / "entities.jsonl"
            for entry in entities:
                if isinstance(entry, dict):
                    entry = dict(entry)
                    if "finding_refs" in entry:
                        entry["finding_refs"] = _remap_ref(entry["finding_refs"], id_map)
                    _append_jsonl(entities_path, entry)

        # Replay the lifecycle logs onto the new ids. Rows naming a finding the
        # bundle does not carry are dropped: they cannot refer to anything here.
        replayed = {}
        for key, filename in _BUNDLE_LIFECYCLE_LOGS.items():
            rows = data.get(key)
            replayed[key] = 0
            if not isinstance(rows, list):
                continue
            log_path = inv_dir / filename
            for entry in rows:
                if not isinstance(entry, dict):
                    continue
                fid = str(entry.get("finding_id") or "")
                if fid not in id_map:
                    continue
                entry = dict(entry)
                entry["finding_id"] = id_map[fid]
                if "investigation_id" in entry:
                    entry["investigation_id"] = new_id
                if "seed_id" in entry:
                    entry["seed_id"] = _remap_ref(entry["seed_id"], id_map)
                _append_jsonl(log_path, entry)
                replayed[key] += 1

        # Re-index findings into Qdrant (fail-open).
        qdrant_indexed = 0
        qdrant_failed = 0
        import_ts = int(datetime.now(timezone.utc).timestamp())
        for finding in new_findings:
            text = str(finding.get("text") or "").strip()
            finding_id = finding["id"]
            if not text:
                continue
            try:
                # Index the whole finding, as the native store path does
                # (server._store_finding). A hand-built payload dropped
                # created_at_ts, and every age check reads that key: ranking
                # decay skipped the row and the retention purge could not match
                # it, so imported findings outranked native ones forever.
                payload = dict(finding)
                payload.update({
                    "investigation_id": new_id,
                    "type": finding.get("type") or finding.get("record_type") or "observed",
                    "source": finding.get("source") or "",
                    "confidence": finding.get("confidence") or "medium",
                    "tags": finding.get("tags") or [],
                })
                if not payload.get("created_at_ts"):
                    # A bundle with no age at all: substitute import time and say so,
                    # so a reader can tell a real age from a stand-in.
                    payload["created_at_ts"] = import_ts
                    payload["age_source"] = "imported"
                # _qdrant_upsert swallows its own failures; only True means written.
                if _qdrant_upsert(finding_id, text, payload) is True:
                    qdrant_indexed += 1
                else:
                    qdrant_failed += 1
            except Exception as exc:
                qdrant_failed += 1
                logger.debug("investigation_import: qdrant upsert skipped for %s: %s", finding_id, exc)

        return json.dumps({
            "imported": True,
            "new_investigation_id": new_id,
            "original_investigation_id": original_id,
            "schema_version": schema_version,
            "findings_imported": len(new_findings),
            "skipped_invalid": skipped_invalid,
            "retractions_imported": replayed["retractions"],
            "resolutions_imported": replayed["finding_updates"],
            "verifications_imported": replayed["finding_verifications"],
            "qdrant_indexed": qdrant_indexed,
            "qdrant_failed": qdrant_failed,
        })
    except Exception as exc:
        logger.warning("investigation_import failed: %s", exc)
        return json.dumps({"error": f"Import failed: {exc}"})


def register(mcp, get_memory_dir, deps):
    """Inject deps and register every investigation tool on the shared FastMCP instance.

    ``deps`` supplies the server-side collaborators that stayed in server.py; passing
    them explicitly (rather than importing server) is what keeps this module acyclic.
    """
    global _get_memory_dir, _apply_lifecycle, _compute_self_check
    global _event_log_append, _qdrant_upsert, _tier_grant_error
    _get_memory_dir = get_memory_dir
    _apply_lifecycle = deps["_apply_lifecycle"]
    _compute_self_check = deps["_compute_self_check"]
    _event_log_append = deps["_event_log_append"]
    _qdrant_upsert = deps["_qdrant_upsert"]
    _tier_grant_error = deps["_tier_grant_error"]
    for fn in (
        investigation_start,
        investigation_load,
        investigation_as_of,
        investigation_note,
        investigation_reflect,
        investigation_finding_provenance,
        investigation_list,
        investigation_share,
        investigation_unshare,
        investigation_export,
        investigation_import,
        investigation_queue_enqueue,
        investigation_queue_claim,
        investigation_queue_complete,
        investigation_queue_release,
        investigation_queue_status,
        investigation_queue_list,
        investigation_queue_heartbeat,
    ):
        mcp.tool()(fn)
