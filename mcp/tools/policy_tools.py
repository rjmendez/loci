"""Policy MCP tools: mcp__loci__policy_store, mcp__loci__policy_load."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import caller_identity
from loci.policy import Policy, PolicyBackend, PolicyMetadata, PolicyTier, PolicyRegion


def _owners_for_store(requested: Optional[list[str]]) -> "tuple[Optional[list[str]], Optional[str]]":
    """``(owners, None)`` for a new policy, or ``(None, error)``.  The owners are the transport-bound caller
    followed by *requested* (deduplicated).  Only a bound caller may name owners; an unbound caller (stdio, a shared
    token, loopback with no token: its id is self-asserted) gets no owners, so DRPG grades none of the policy's
    calls."""
    caller, is_bound = caller_identity.caller_binding()    # bound as "unknown" (A2A) counts as unbound
    bound = caller if is_bound else None
    if requested is not None and not isinstance(requested, list):
        return None, "owners must be a list of agent ids"
    if requested and not bound:
        return None, ("owners can only be set by a transport-bound caller (a per-agent token, "
                      "LOCI_MCP_AGENT_TOKENS); nothing was stored")
    owners: list[str] = []
    for agent in ([bound] if bound else []) + list(requested or []):
        if not isinstance(agent, str) or not agent.strip() or agent.strip() == "unknown":
            return None, f"invalid owner {agent!r}; nothing was stored"
        if agent.strip() not in owners:
            owners.append(agent.strip())
    return owners, None


def register(mcp_server):
    """Register policy tools on the given FastMCP server."""

    @mcp_server.tool()
    async def policy_store(
        title: str,
        tier: str = "medium",
        region: str = "memory",
        labels: Optional[list[str]] = None,
        config: Optional[dict[str, Any]] = None,
        owners: Optional[list[str]] = None,
    ) -> str:
        """Store a policy.md document (tier-aware retrieval/routing constraints) and return its policy_id.

        The policy's owners (``metadata.owners``, returned as ``owners``) are the transport-bound caller plus any
        ``owners`` listed; only a bound caller (per-agent token) may list owners. DRPG evolution grades only the
        governed calls and labels of a bound owner; a policy with no owners (stored by an unbound caller) is never
        graded and its evolution reports ``no_owner``."""
        owner_list, error = _owners_for_store(owners)
        if error:
            return json.dumps({"error": error})
        try:
            policy = Policy(
                title=title,
                tier=PolicyTier(tier),
                region=PolicyRegion(region),
                labels=labels or [],
                config=config or {},
                metadata=PolicyMetadata(owners=owner_list),
            )
            backend = PolicyBackend()
            result = await asyncio.to_thread(backend.store, policy)
            result["owners"] = owner_list
            return json.dumps(result)
        except ValueError as exc:
            return json.dumps({"error": str(exc)})

    @mcp_server.tool()
    async def policy_load(policy_id: str) -> str:
        """Load a stored policy.md document by policy_id; returns its full serialized form or not_found."""
        backend = PolicyBackend()
        try:
            policy = await asyncio.to_thread(backend.load, policy_id)
        except ValueError as exc:
            return json.dumps({"error": str(exc), "policy_id": policy_id})
        if policy is None:
            return json.dumps({"error": "not_found", "policy_id": policy_id})
        return json.dumps(policy.to_dict())
