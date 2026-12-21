"""Types 4a / 4b: operator decisions.

4a ``operator_decision.intercept``: a structured intercept situation -> the decision. Rows come from
``intercept_pending`` and ``target_pins``; only a decision whose source maps to ``human`` in
decision_map.toml is kept. ``tool_input`` (unknown author) is never extracted and counted as dropped.

4b ``operator_decision.ledger``: a PM-ledger entry -> the text the owner typed and its class. Only an
entry whose author maps to ``human`` in origin_map.toml ``[authors]`` is kept; PM-written fields
(``question``, a non-owner ``situation_text``) are dropped.
"""
from __future__ import annotations

import re
from typing import Mapping

from .config import Config, sha256_hex
from .extract_loci import JsonlSource
from .provenance import taint_check
from .rows_common import Accounting, make_row, prov

RT_INTERCEPT = "operator_decision.intercept"
RT_LEDGER = "operator_decision.ledger"
LEDGER_SOURCE = "loci:bma360-coordination.ledger"
_ENUM = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_DENY = re.compile(r"\b(no|nope|deny|denied|reject(?:ed)?|stop|hold|don'?t|do not|never|revert)\b", re.I)
_APPROVE = re.compile(r"\b(go|yes|approved?|ok(?:ay)?|merge|ship|lgtm|proceed|do it)\b", re.I)


def ledger_class_v1(text: str) -> str:
    """deny when a refusal word occurs, else approve on an approval word, else other."""
    if _DENY.search(text):
        return "deny"
    if _APPROVE.search(text):
        return "approve"
    return "other"


def _lookup(m: dict[str, str], v) -> str | None:
    return m.get(sha256_hex(str(v))) if v not in (None, "") else None


def _task_int(v) -> int | None:
    s = str(v) if v is not None else ""
    return int(s) if s.isdigit() else None


def build_intercept(pending: list[Mapping], rules: list[Mapping], pins: list[Mapping], cfg: Config,
                    acct: Accounting, decision_map_sha8: str) -> list[dict]:
    rule_by_id = {int(r["id"]): r for r in rules}
    pin_by_intercept = {int(p["intercept_id"]): p for p in pins if p.get("intercept_id") is not None}
    pending_by_id = {int(p["id"]): p for p in pending}
    rule_id = f"decision_map@{decision_map_sha8}"
    rows: list[dict] = []

    def situation(ip: Mapping | None, pin: Mapping | None, ref: str) -> tuple[dict, dict]:
        rule = rule_by_id.get(int(ip["rule_id"])) if ip and ip.get("rule_id") is not None else None
        inp = {"tool_name": ip.get("tool_name") if ip else None,
               "rule_id": int(ip["rule_id"]) if ip and ip.get("rule_id") is not None else None,
               "match_target": rule.get("match_target") if rule else None,
               "match_type": rule.get("match_type") if rule else None,
               "action": rule.get("action") if rule else None,
               "timeout_action": rule.get("timeout_action") if rule else None,
               "agent_key": ip.get("agent_name") if ip else None}
        if pin is not None:
            inp["target_host"] = pin.get("host")
            inp["target_port"] = pin.get("port")
        pv = {f"/input/{k}": prov("serializer", "artex_schema", ref) for k in inp}
        pv["/input/rule_id"] = prov("ingest", "ingest", ref)
        for k in ("target_host", "target_port"):
            if k in inp:
                pv[f"/input/{k}"] = prov("tool", "target_pins.resolver", f"artex:target_pins:{pin['id']}")
        return inp, pv

    for ip in pending:
        src, ids = "artex:intercept_pending", [f"intercept_pending:{ip['id']}"]
        acct.candidate(RT_INTERCEPT, src)
        decision = _lookup(cfg.intercept_status, ip.get("status"))
        if decision is None:
            acct.exclude(RT_INTERCEPT, src, "unmapped_status", ids)
            continue
        if _lookup(cfg.decision_source, ip.get("decision_source")) != "human":
            acct.exclude(RT_INTERCEPT, src, "non_human_decision", ids)
            continue
        t = _task_int(ip.get("task_id"))
        if t is None:
            acct.exclude(RT_INTERCEPT, src, "no_task_link", ids)
            continue
        ref = f"artex:intercept_pending:{ip['id']}"
        inp, pv = situation(ip, pin_by_intercept.get(int(ip["id"])), ref)
        pv["/target"] = prov("human", "owner", ref)
        rows.append(make_row(RT_INTERCEPT, f"task:{t}", f"ip{ip['id']}", inp, {"decision": decision}, decision,
                             rule_id, pv, {"system": "artex", "task_id": t, "commit": None, "ids": ids}))
        acct.emit(RT_INTERCEPT, src)
        acct.drop_field(RT_INTERCEPT, "unknown_author")          # tool_input

    for pin in pins:
        src, ids = "artex:target_pins", [f"target_pins:{pin['id']}"]
        acct.candidate(RT_INTERCEPT, src)
        decision = _lookup(cfg.pin_status, pin.get("status"))
        if decision is None:
            acct.exclude(RT_INTERCEPT, src, "unmapped_status", ids)
            continue
        if _lookup(cfg.pin_decided_from, pin.get("decided_from")) != "human":
            acct.exclude(RT_INTERCEPT, src, "non_human_decision", ids)
            continue
        t = _task_int(pin.get("task_id"))
        if t is None:
            acct.exclude(RT_INTERCEPT, src, "no_task_link", ids)
            continue
        ref = f"artex:target_pins:{pin['id']}"
        ip = pending_by_id.get(int(pin["intercept_id"])) if pin.get("intercept_id") is not None else None
        inp, pv = situation(ip, pin, ref)
        pv["/target"] = prov("human", "owner", ref)
        rows.append(make_row(RT_INTERCEPT, f"task:{t}", f"pin{pin['id']}", inp, {"decision": decision}, decision,
                             rule_id, pv, {"system": "artex", "task_id": t, "commit": None, "ids": ids}))
        acct.emit(RT_INTERCEPT, src)
    return rows


def _id_list(v) -> list:
    return [x for x in v if isinstance(x, (int, str)) and str(x).isdigit()] if isinstance(v, list) else []


def build_ledger(ledger: JsonlSource | None, cfg: Config, shingles: set[str], acct: Accounting) -> list[dict]:
    rows: list[dict] = []
    if ledger is None:
        return rows
    if ledger.bad_lines:
        acct.candidate(RT_LEDGER, LEDGER_SOURCE, ledger.bad_lines)
        acct.exclude(RT_LEDGER, LEDGER_SOURCE, "ledger_bad_json", [], ledger.bad_lines)
    for e in ledger.rows:
        lid = e.get("ledger_id")
        ids = [f"ledger:{lid}"]
        acct.candidate(RT_LEDGER, LEDGER_SOURCE)
        if not isinstance(lid, str) or not _ENUM.fullmatch(lid):
            acct.exclude(RT_LEDGER, LEDGER_SOURCE, "malformed_record", ids)
            continue
        if _lookup(cfg.authors, e.get("author")) != "human":
            acct.exclude(RT_LEDGER, LEDGER_SOURCE, "unknown_author", ids)
            continue
        text = e.get("decision_text")
        if not isinstance(text, str) or not text.strip():
            acct.exclude(RT_LEDGER, LEDGER_SOURCE, "malformed_record", ids)
            continue
        if taint_check(text, shingles):
            acct.exclude(RT_LEDGER, LEDGER_SOURCE, "provider_text_echo", ids)
            continue
        ref = f"loci:bma360-coordination/{lid}"
        task_ids = sorted({int(x) for x in _id_list(e.get("task_ids"))})
        inp = {"ledger_id": lid, "task_ids": task_ids,
               "prior_decision_ids": [str(x) for x in e.get("prior_decision_ids") or [] if isinstance(x, str)
                                      and _ENUM.fullmatch(x)]}
        pv = {"/input/ledger_id": prov("ingest", "ingest", ref), "/input/task_ids": prov("ingest", "ingest", ref),
              "/input/prior_decision_ids": prov("ingest", "ingest", ref)}
        for k in ("lane_kind", "action_class"):
            v = e.get(k)
            inp[k] = v if isinstance(v, str) and _ENUM.fullmatch(v) else None
            pv[f"/input/{k}"] = prov("serializer", "ledger_schema", ref)
            if v is not None and inp[k] is None:
                acct.drop_field(RT_LEDGER, f"{k}_not_enum")
        st = e.get("situation_text")
        if isinstance(st, str) and st.strip():
            if _lookup(cfg.authors, e.get("situation_author")) == "human" and not taint_check(st, shingles):
                inp["situation_text"] = st
                pv["/input/situation_text"] = prov("human", "owner", ref)
            else:
                acct.drop_field(RT_LEDGER, "provider_authored_text")
        if e.get("question"):
            acct.drop_field(RT_LEDGER, "provider_authored_text")
        cls = ledger_class_v1(text)
        target = {"decision_text": text, "decision_class": cls}
        pv["/target/decision_text"] = prov("human", "owner", ref)
        pv["/target/decision_class"] = prov("ingest", "ledger_class_v1", ref)
        group = f"task:{task_ids[0]}" if task_ids else f"ledger:{lid}"
        rows.append(make_row(RT_LEDGER, group, lid, inp, target, cls, "ledger_class_v1", pv,
                             {"system": "loci", "task_id": task_ids[0] if task_ids else None, "commit": None,
                              "ids": ids}))
        acct.emit(RT_LEDGER, LEDGER_SOURCE)
    return rows
