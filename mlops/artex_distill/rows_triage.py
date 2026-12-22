"""Type 2 ``coverage_triage``: does a stored coverage finding still close its goal on the pinned tree?

Input is structural only: the tool-verified anchor, the claim key, finding flags and, per span, the
expected hash (ingest) next to the hash the slate gate's own normalizer gives on the pinned tree
(tool). The question / claim prose is provider text and never enters a row. The label is the real
``slate_gate.gate()`` on a one-goal slate built from the record.

Also counts the cut row types: the goal->slate-line join (type 3) and hypothesis outcomes (type 5).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import gate as G
from .anchors import HEX_KEY, RANGE_RE, Anchor, repo_file, verify_anchor
from .config import Config
from .extract_loci import JsonlSource
from .rows_common import Accounting, make_row, prov

ROW_TYPE = "coverage_triage"
COVERAGE_SOURCE = "loci:bma360-firmware-coverage"
_SHA = re.compile(r"[0-9a-f]{64}")


@dataclass
class GateCase:
    """Everything the mutation eval needs to re-run the gate. Held in memory, never written."""
    row_id: str
    group_id: str
    goal: dict
    finding: dict
    anchor: Anchor
    source_ref: str


def norm_claim_key(ck) -> str | None:
    if isinstance(ck, str) and HEX_KEY.fullmatch(ck.lower()):
        return ck.lower()
    return None


def acceptance_matches(goal: dict, finding: dict) -> bool:
    current = G.load_gate().acceptance_id(goal.get("acceptance"))
    return current is not None and current == finding.get("acceptance_id")


def build_input(anchor_text: str, claim_key: str | None, finding_meta: dict, span_shas, repo_root: Path,
                anchor: Anchor, source_ref: str, tree_tag: str) -> tuple[dict, dict, list[str]]:
    """(input, provenance, dropped-field reasons) for one goal/finding pair."""
    gsha8 = G.SLATE_GATE_SHA256[:8]
    pv = {
        "/input/anchor": prov("tool", f"pinned_tree@{tree_tag}", f"file:{anchor.file}@{anchor.file_sha8}"),
        "/input/claim_key": prov("ingest", "ingest", source_ref),
        "/input/finding": prov("ingest", "ingest", source_ref),
        "/input/finding/acceptance_matches": prov("gate", G.rule_id(), source_ref),
        "/input/finding/n_spans": prov("serializer", "serializer", source_ref),
        "/input/finding/anchor": prov("tool", f"pinned_tree@{tree_tag}", f"file:{anchor.file}@{anchor.file_sha8}"),
        "/input/spans": prov("ingest", "ingest", source_ref),
    }
    dropped: list[str] = []
    spans = []
    for i, s in enumerate(span_shas if isinstance(span_shas, list) else []):
        if not (isinstance(s, list) and len(s) >= 3):
            spans.append({"path": None, "range": None, "expected_sha256": None, "observed_sha256": None})
            dropped.append("malformed_span")
            continue
        path, rng, exp = s[0], str(s[1]), s[2]
        f = repo_file(repo_root, path) if isinstance(path, str) else None
        ok_rng = bool(RANGE_RE.fullmatch(rng))
        ok_exp = isinstance(exp, str) and bool(_SHA.fullmatch(exp))
        if f is None:
            dropped.append("span_path_unverified")
        if not ok_rng:
            dropped.append("range_malformed")
        if not ok_exp:
            dropped.append("expected_sha_malformed")
        obs = G.observed_sha(repo_root, path, rng) if f is not None and ok_rng else None
        spans.append({"path": path if f is not None else None, "range": rng if ok_rng else None,
                      "expected_sha256": exp if ok_exp else None, "observed_sha256": obs})
        ref = f"file:{path}@{obs[:8]}" if obs else source_ref
        pv[f"/input/spans/{i}/path"] = prov("tool", f"pinned_tree@{tree_tag}", ref)
        pv[f"/input/spans/{i}/range"] = prov("ingest", "ingest", source_ref)
        pv[f"/input/spans/{i}/expected_sha256"] = prov("ingest", "ingest", source_ref)
        pv[f"/input/spans/{i}/observed_sha256"] = prov(
            "tool", f"slate_gate.{'normalize_image' if rng == 'image' else 'normalize_span'}@{gsha8}", ref)
    inp = {"anchor": anchor_text, "claim_key": claim_key,
           "finding": {"acceptance_matches": finding_meta["acceptance_matches"],
                       "finding_id": finding_meta["finding_id"], "anchor": finding_meta["anchor"],
                       "claim_key": finding_meta["claim_key"],
                       "pre_close_eligible": bool(finding_meta["pre_close_eligible"]),
                       "evidence_unlinked": bool(finding_meta["evidence_unlinked"]),
                       "n_spans": len(spans)},
           "spans": spans}
    return inp, pv, dropped


def _target(res: dict) -> dict:
    if res["action"] == "pre_close":
        return {"action": "pre_close", "finding_id": res["finding_id"]}
    return {"action": "submit_live", "reason": res["reason"]}


def _criterion_key(row: dict, question: str | None) -> tuple:
    key = norm_claim_key(row.get("claim_key"))
    return (row.get("anchor"), key, None if key else G.load_gate().normalize_claim(question or ""))


def _records(registries: list[JsonlSource], coverage: JsonlSource | None, cfg: Config):
    """(source, group or None, goal, finding, source_ref, k) per record; malformed -> group 'malformed'."""
    reg_groups: dict[tuple, str] = {}
    criteria: dict[tuple, str | None] = {}
    for src in registries:
        group = cfg.registry_groups.get(src.name)
        for r in src.rows:
            gid = r.get("gid")
            ok = isinstance(gid, str) and gid and isinstance(r.get("anchor"), str)
            goal = {"anchor": r.get("anchor"), "claim_key": r.get("claim_key"), "question": r.get("question"),
                    "acceptance": r.get("acceptance")}
            finding = {"finding_id": f"{src.name}#{gid}",
                       "acceptance_id": r.get("acceptance_id"),
                       "anchor": r.get("anchor"), "claim": r.get("question") or "",
                       "claim_key": r.get("claim_key"), "pre_close_eligible": r.get("pre_close_eligible"),
                       "evidence_unlinked": r.get("evidence_unlinked", False),
                       "span_shas": r.get("span_shas"), "commit": r.get("commit"), "repo": r.get("repo")}
            if ok and group:
                key = _criterion_key(r, r.get("question"))
                reg_groups[key] = group
                value = r.get("acceptance")
                criteria[key] = value if criteria.get(key, value) == value else None
            yield (f"registry:{src.name}", group if ok else "malformed", goal, finding,
                   f"file:{src.path.name}@{src.sha256[:8]}", f"{src.name}.{gid}")
    if coverage is not None:
        for r in coverage.rows:
            fid = r.get("finding_id")
            ok = isinstance(fid, str) and fid and isinstance(r.get("anchor"), str)
            key = _criterion_key(r, r.get("claim"))
            group = reg_groups.get(key, f"finding:{fid}") if ok else "malformed"
            goal = {"anchor": r.get("anchor"), "claim_key": r.get("claim_key"), "question": r.get("claim"),
                    "acceptance": criteria.get(key)}
            yield (COVERAGE_SOURCE, group, goal, dict(r), f"loci:bma360-firmware-coverage/{fid}", fid)


def build(registries: list[JsonlSource], coverage: JsonlSource | None, cfg: Config, repo_root: Path | None,
          work_parent: Path, acct: Accounting, tree_tag: str) -> tuple[list[dict], list[GateCase]]:
    rows: list[dict] = []
    cases: list[GateCase] = []
    if coverage is not None and coverage.bad_lines:
        acct.candidate(ROW_TYPE, COVERAGE_SOURCE, coverage.bad_lines)
        acct.exclude(ROW_TYPE, COVERAGE_SOURCE, "coverage_bad_json", [], coverage.bad_lines)
    for src in registries:
        if src.bad_lines:
            acct.candidate(ROW_TYPE, f"registry:{src.name}", src.bad_lines)
            acct.exclude(ROW_TYPE, f"registry:{src.name}", "coverage_bad_json", [], src.bad_lines)
    for source, group, goal, finding, ref, k in _records(registries, coverage, cfg):
        acct.candidate(ROW_TYPE, source)
        ids = [f"{source}#{k}"]
        if group == "malformed":
            acct.exclude(ROW_TYPE, source, "malformed_record", ids)
            continue
        if group is None:
            acct.exclude(ROW_TYPE, source, "no_group", ids)
            continue
        anchor = verify_anchor(repo_root, goal["anchor"])
        if anchor is None:
            acct.exclude(ROW_TYPE, source, "anchor_unverified", ids)
            continue
        ck = norm_claim_key(goal["claim_key"])
        meta = {"acceptance_matches": acceptance_matches(goal, finding),
                "finding_id": finding["finding_id"], "anchor": anchor.text, "claim_key": ck,
                "pre_close_eligible": finding.get("pre_close_eligible") is True,
                "evidence_unlinked": finding.get("evidence_unlinked") is True}
        inp, pv, dropped = build_input(anchor.text, ck, meta, finding.get("span_shas"), repo_root, anchor, ref,
                                       tree_tag)
        res = G.gate_single(goal, [finding], repo_root, work_parent)
        target = _target(res)
        pv["/target"] = prov("gate", G.rule_id(), ref)
        row = make_row(ROW_TYPE, group, k, inp, target, res["action"], G.rule_id(), pv,
                       {"system": "registry" if source.startswith("registry:") else "loci",
                        "task_id": int(group[5:]) if group.startswith("task:") and group[5:].isdigit() else None,
                        "commit": finding.get("commit"), "ids": ids})
        acct.emit(ROW_TYPE, source)
        acct.drop_field(ROW_TYPE, "provider_authored_text")      # question / claim prose
        if anchor.symbol is None:
            acct.drop_field(ROW_TYPE, "anchor_symbol_unverifiable")
        if goal["claim_key"] is not None and ck is None:
            acct.drop_field(ROW_TYPE, "claim_key_malformed")
        for d in dropped:
            acct.drop_field(ROW_TYPE, d)
        rows.append(row)
        cases.append(GateCase(row["row_id"], group, goal, finding, anchor, ref))
    return rows, cases


def count_cuts(registries: list[JsonlSource], coverage: JsonlSource | None, acct: Accounting) -> dict:
    """Types 3 and 5 are counted and cut. Returns the join regression check (registry goals whose
    (anchor, claim_key) has a coverage record)."""
    cov_keys = {(r.get("anchor"), norm_claim_key(r.get("claim_key"))) for r in (coverage.rows if coverage else [])}
    matched = 0
    for src in registries:
        source = f"registry:{src.name}"
        for r in src.rows:
            ids = [f"{source}#{r.get('gid')}"]
            acct.candidate("goal_slate_join", source)
            acct.exclude("goal_slate_join", source, "row_type_cut:join_is_pure_function", ids)
            matched += (r.get("anchor"), norm_claim_key(r.get("claim_key"))) in cov_keys
            spans = r.get("span_shas") if isinstance(r.get("span_shas"), list) else []
            if any(isinstance(s, list) and len(s) > 1 and s[1] == "image" for s in spans):
                acct.candidate("hypothesis_outcome", source)
                acct.exclude("hypothesis_outcome", source, "row_type_cut:no_deterministic_comparator", ids)
    return {"registry_goals": sum(len(s.rows) for s in registries), "with_coverage_record": matched}
