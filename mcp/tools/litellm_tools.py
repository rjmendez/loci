"""LiteLLM MCP tools: mcp__loci__litellm_call, mcp__loci__litellm_health."""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from loci.adherence import PRODUCTION_SOURCE, AdherenceStore, PolicyAdherenceRecord
from loci.litellm_client import call_litellm_proxy, check_proxy_health
from loci.policy import PolicyBackend, PolicyTier, downgrade_model_to_tier, effective_constraints_for

# r_step recorded for every governed call (the policy_adherence_record default): a flat per-call cost.
CALL_STEP_COST = -0.01


def _context_chars(messages: List[Dict[str, Any]]) -> int:
    """Characters of message text: string contents, plus the ``text`` of list (multimodal) parts."""
    total = 0
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(len(p.get("text") or "") for p in content if isinstance(p, dict))
    return total


def _record(policy_id: str, tier: str, requested: str, used: str, downgraded: bool, applied: bool,
            outcome: str) -> bool:
    """One adherence row for a governed call; r_cor is 1.0 only when the model returned non-empty content."""
    try:
        store = AdherenceStore()
    except OSError:
        return False
    return store.record(PolicyAdherenceRecord(
        policy_id=policy_id, call_id=uuid.uuid4().hex, tier_requested=tier, model_requested=requested,
        model_used=used, was_downgraded=downgraded, r_cor=1.0 if outcome == "ok" else 0.0, r_step=CALL_STEP_COST,
        context={"source": PRODUCTION_SOURCE, "policy_applied": applied, "outcome": outcome},
    ))


def register(mcp_server):
    """Register LiteLLM proxy tools on the given FastMCP server."""

    @mcp_server.tool()
    def litellm_call(
        model: str,
        messages: List[Dict[str, str]],
        tier: str = "medium",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        policy_id: str = "",
    ) -> str:
        """Make a governed LiteLLM proxy call with tier-based model routing.

        ``policy_id`` (optional, default off): run the call under a stored policy. An active policy replaces
        ``tier`` with its own tier and refuses a context longer than its effective ``max_context_chars``; a
        policy DRPG demoted is not applied. Either way one adherence row is recorded for the call, which the
        nightly policy evolution reads. An unknown policy_id is refused without calling the model.
        """
        policy_info: Optional[Dict[str, Any]] = None
        limit: Optional[int] = None
        if policy_id:
            try:
                policy = PolicyBackend().load(policy_id)
            except ValueError as exc:
                return json.dumps({"error": f"{exc}; the model was not called", "model": ""})
            if policy is None:
                return json.dumps({"error": f"policy not found: {policy_id}; the model was not called", "model": ""})
            constraints = effective_constraints_for(policy)
            if constraints is None:
                policy_info = {"policy_id": policy_id, "applied": False, "reason": "demoted"}
            else:
                policy_info = {"policy_id": policy_id, "applied": True, "tier": policy.tier.value}
                tier = policy.tier.value
                limit = constraints.get("max_context_chars")

        tier_enum = PolicyTier(tier) if tier else PolicyTier.MEDIUM
        decision = downgrade_model_to_tier(model, tier_enum, pool=False)   # name only models the proxy serves (LOCI_TIER_MODEL_MAP)
        resolved_model, was_rewritten = decision

        def finish(result: Dict[str, Any], used: str, outcome: str) -> str:
            if policy_info is not None:
                policy_info["adherence_recorded"] = _record(
                    policy_id, tier_enum.value, model, used, bool(was_rewritten), policy_info["applied"], outcome)
                result["policy"] = policy_info
            return json.dumps(result)

        if getattr(decision, "tier_unresolved", False) and not decision.usable_model:
            return finish({
                "error": f"tier {tier_enum.value} allows no model; the requested model was not called",
                "model": "",
                "original_model": model,
            }, "", "tier_forbids_model")
        if limit is not None:
            chars = _context_chars(messages)
            if chars > limit:
                return finish({
                    "error": f"context {chars} chars exceeds policy {policy_id} limit {limit}; the model was not called",
                    "model": "",
                }, "", "context_over_limit")
        try:
            response = call_litellm_proxy(
                model=resolved_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            result = response.to_dict()
            if was_rewritten:
                result["model_rewritten"] = True
                result["original_model"] = model
            content = result.get("content")
            return finish(result, resolved_model, "ok" if isinstance(content, str) and content.strip() else "empty")
        except Exception as exc:
            return finish({"error": str(exc), "model": resolved_model}, resolved_model, "error")
    @mcp_server.tool()
    def litellm_health() -> str:
        """Check LiteLLM proxy health: status ok / auth_required / error / unreachable, and whether it answered."""
        return json.dumps(check_proxy_health())
