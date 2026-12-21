"""LiteLLM MCP tools: mcp__loci__litellm_call, mcp__loci__litellm_health."""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

import caller_identity
from loci.adherence import (
    GRADED_MAX_TOKENS_FLOOR, PRODUCTION_SOURCE, REFUSAL_OUTCOMES, AdherenceStore, PolicyAdherenceRecord, is_owner_row,
)
from loci.litellm_client import LLMHTTPError, call_litellm_proxy, check_proxy_health
from loci.policy import (
    PolicyBackend, PolicyTier, downgrade_model_to_tier, effective_constraints_for, policy_owners, probation_selected,
    probation_share,
)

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


_JSON_FORMATS = ("json_object", "json_schema")


def _new_call_id() -> str:
    return uuid.uuid4().hex


def _grade(response: Any, content: Any, response_format: Optional[Dict[str, Any]]) -> str:
    """The outcome of a call that returned: "empty" (no text), "truncated" (finish_reason "length"),
    "invalid_json" (JSON was requested and the text does not parse), else "ok".  Only "ok" grades r_cor 1.0."""
    if not isinstance(content, str) or not content.strip():
        return "empty"
    raw = getattr(response, "raw", None)
    choices = raw.get("choices") if isinstance(raw, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
            and choices[0].get("finish_reason") == "length":
        return "truncated"
    if isinstance(response_format, dict) and response_format.get("type") in _JSON_FORMATS:
        try:
            json.loads(content)
        except ValueError:
            return "invalid_json"
    return "ok"


_WINDOW_CODE = "context_length_exceeded"                       # OpenAI-style error.code / error.type
_WINDOW_CLASS_PREFIX = "litellm.contextwindowexceedederror"   # LiteLLM's error.message starts with its class name


def _structured_window_rejection(exc: BaseException) -> bool:
    """A 400 (or 413) whose JSON body is LiteLLM's ContextWindowExceededError or carries the
    ``context_length_exceeded`` code.  Free text is not read: the body can echo caller values."""
    if not isinstance(exc, LLMHTTPError) or exc.status_code not in (400, 413):
        return False
    try:
        err = json.loads(getattr(exc, "detail", "") or "").get("error")
    except (ValueError, AttributeError):
        return False
    if not isinstance(err, dict):
        return False
    if err.get("code") == _WINDOW_CODE or err.get("type") == _WINDOW_CODE:
        return True
    message = err.get("message")
    return exc.status_code == 400 and isinstance(message, str) and message.lower().startswith(_WINDOW_CLASS_PREFIX)


def _failure_outcome(exc: BaseException) -> str:
    """The outcome of a call that raised: "context_window_exceeded" for a structured window rejection
    (_structured_window_rejection), else "error".  Both are UNGRADED_OUTCOMES: never graded, never demote.

    A window rejection is the caller's to provoke, not the policy's: the caller picks the model within the tier (a
    smaller window), the message count, keys other than content (name, tool_call_id), and the token density of the
    text (emoji), none of which max_context_chars bounds -- and litellm_call does not check who owns policy_id.
    The label stays so reports show the rejections."""
    return "context_window_exceeded" if _structured_window_rejection(exc) else "error"


def _record(policy_id: str, call_id: str, tier: str, requested: str, used: str, downgraded: bool, applied: bool,
            probation: bool, outcome: str, owners: frozenset = frozenset()) -> bool:
    """One adherence row for a governed call, with the caller and whether the transport bound it
    (``caller_identity.caller_binding``); evolution grades it only for a bound owner, who alone may label it.  r_cor is 1.0
    only for outcome "ok"; failures, truncation and unparseable JSON are 0.0.  Refusals (REFUSAL_OUTCOMES) and
    UNGRADED_OUTCOMES (proxy errors; context-window rejections; failures under a max_tokens below
    GRADED_MAX_TOKENS_FLOOR) are recorded with 0.0 but never graded by evolution.

    Only a bound owner's call that ran is written to the graded file; a refusal (no model ran, so it is free to
    repeat) and any call by a caller that is not a bound owner of *owners* go to ``unowned/<policy_id>.jsonl``, so a
    flood of them cannot rotate the owner's rows out of the window evolution reads."""
    try:
        store = AdherenceStore()
    except OSError:
        return False
    caller, caller_bound = caller_identity.caller_binding()
    rec = PolicyAdherenceRecord(
        policy_id=policy_id, call_id=call_id, tier_requested=tier, model_requested=requested,
        model_used=used, was_downgraded=downgraded, r_cor=1.0 if outcome == "ok" else 0.0, r_step=CALL_STEP_COST,
        context={"source": PRODUCTION_SOURCE, "policy_applied": applied, "probation": probation, "outcome": outcome,
                 "caller": caller, "caller_bound": caller_bound},
    )
    if outcome in REFUSAL_OUTCOMES or not is_owner_row(rec, owners):
        return store.record_unowned(rec)
    return store.record(rec)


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
        response_format: Optional[Dict[str, Any]] = None,
        task_class: str = "",
        session: str = "",
        client: str = "",
    ) -> str:
        """Make a governed LiteLLM proxy call with tier-based model routing.

        ``policy_id`` (optional, default off): run the call under a stored policy. An active policy replaces
        ``tier`` with its own tier and refuses a context longer than its effective ``max_context_chars``; a
        policy DRPG demoted is not applied. Either way one adherence row is recorded for the call, which the
        nightly policy evolution reads. An unknown policy_id is refused without calling the model.
        A demoted policy is still applied to a small share of calls (probation, LOCI_POLICY_PROBATION_SHARE,
        default 0.1) so it can earn its way back. The row's r_cor is 1.0 only when the call returned complete text
        (and valid JSON when ``response_format`` asks for JSON). A provider's context-window rejection (outcome
        ``context_window_exceeded``), an unreachable or failing proxy, a caller parameter the provider refused, or a
        failure with ``max_tokens`` below 256, is recorded but not graded. ``policy.call_id`` in the result names the row;
        ``policy_adherence_record`` with that call_id relabels its r_cor. Evolution grades a row only when its
        caller was bound by the transport (a per-agent token) and owns the policy; other callers' rows are recorded
        but never graded.

        task_class: the caller's role for the proxy's router (build, review, scan, chat) -> x-loci-task-class.
        session: "<owner/repo>@<branch>" of the PR the work is for -> x-loci-session (merged PRs credit it).
        client: a stable caller name -> x-loci-client. Empty: the server's LOCI_* env, its cwd's git session,
        "loci-mcp".
        """
        policy_info: Optional[Dict[str, Any]] = None
        owners: frozenset = frozenset()
        limit: Optional[int] = None
        call_id = _new_call_id()
        if policy_id:
            try:
                policy = PolicyBackend().load(policy_id)
            except ValueError as exc:
                return json.dumps({"error": f"{exc}; the model was not called", "model": ""})
            if policy is None:
                return json.dumps({"error": f"policy not found: {policy_id}; the model was not called", "model": ""})
            owners = policy_owners(policy)
            constraints = effective_constraints_for(policy)
            probation = False
            if constraints is None and probation_selected(call_id, probation_share()):
                constraints, probation = policy.get_effective_constraints(), True
            if constraints is None:
                policy_info = {"policy_id": policy_id, "call_id": call_id, "applied": False, "reason": "demoted",
                               "probation": False}
            else:
                policy_info = {"policy_id": policy_id, "call_id": call_id, "applied": True,
                               "tier": policy.tier.value, "probation": probation}
                tier = policy.tier.value
                limit = constraints.get("max_context_chars")

        tier_enum = PolicyTier(tier) if tier else PolicyTier.MEDIUM
        decision = downgrade_model_to_tier(model, tier_enum, pool=False)   # name only models the proxy serves (LOCI_TIER_MODEL_MAP)
        resolved_model, was_rewritten = decision

        def finish(result: Dict[str, Any], used: str, outcome: str) -> str:
            if policy_info is not None:
                policy_info["adherence_recorded"] = _record(
                    policy_id, call_id, tier_enum.value, model, used, bool(was_rewritten), policy_info["applied"],
                    policy_info["probation"], outcome, owners)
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
            kwargs: Dict[str, Any] = {"extra_body": {"response_format": response_format}} if response_format else {}
            response = call_litellm_proxy(
                model=resolved_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                task_class=task_class or None,
                session=session or None,
                client=client or None,
                **kwargs,
            )
            result = response.to_dict()
            if was_rewritten:
                result["model_rewritten"] = True
                result["original_model"] = model
            outcome = _grade(response, result.get("content"), response_format)
            if outcome != "ok" and max_tokens < GRADED_MAX_TOKENS_FLOOR:
                outcome = "caller_max_tokens"   # the caller capped the answer; not the policy's failure
            return finish(result, resolved_model, outcome)
        except Exception as exc:
            return finish({"error": str(exc), "model": resolved_model}, resolved_model,
                          _failure_outcome(exc))
    @mcp_server.tool()
    def litellm_health() -> str:
        """Check LiteLLM proxy health: status ok / auth_required / error / unreachable, and whether it answered."""
        return json.dumps(check_proxy_health())
