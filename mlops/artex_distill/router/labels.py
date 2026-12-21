"""Outcome labels. Outcomes, cost and latency only: provider text is never a target."""
from __future__ import annotations

from typing import Mapping


def success(led: Mapping, has_tools: bool, tool_valid: bool | None) -> int:
    """ok and not empty and not cut by length and, for a tool call, the tool call was not invalid."""
    ok = led.get("ok") is True and led.get("empty_response") is not True and led.get("finish_reason") != "length"
    if has_tools and tool_valid is False:
        ok = False
    return 1 if ok else 0


def build(u: Mapping, led: Mapping | None, tool_valid: bool | None, retried: bool | None,
          goal_outcome: str | None) -> dict:
    out = {"success": None, "tool_call_valid": tool_valid, "retried": retried, "goal_outcome": goal_outcome,
           "cost_usd": None, "latency_s": None, "latency_ms": u.get("latency_ms"),
           "error_class": None, "finish_reason": None}
    if led is not None:
        out.update(success=success(led, bool(led.get("has_tools")), tool_valid),
                   cost_usd=float(led.get("cost_usd") or 0.0),
                   latency_s=float(led["latency_s"]) if led.get("latency_s") is not None else None,
                   error_class=led.get("error_class") or "", finish_reason=led.get("finish_reason") or "")
    return out
