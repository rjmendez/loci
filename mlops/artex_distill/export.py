"""The export run: extract -> attribute -> build rows -> dedup -> split -> trainer rows -> mutation eval
-> manifest. Reuses ``mcp/distill.split_rows`` for the split and keeps the accounting invariant
``candidates == emitted + sum(excluded)`` per row type and source, or fails the run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from . import gate as G
from . import mutation, rows_decision, rows_goal_action, rows_triage, to_sft
from .anchors import repo_file
from .config import CONFIG_DIR, Config, load_config, sha256_hex
from .errors import ArtexDistillError
from .extract_artex import Runner, extract, read_extract
from .extract_loci import LociSources, load_sources
from .provenance import UsageIndex, build_shingles, resolve_model, write_shingles
from .reuse import REPO, distill
from .rows_common import Accounting, dumps, sha_json

SPLITS = ("train", "validation", "test")
ROW_FILES = {"goal_next_action": "goal_next_action.jsonl", "coverage_triage": "coverage_triage.jsonl",
             "operator_decision.intercept": "operator_decision.jsonl",
             "operator_decision.ledger": "operator_decision.jsonl"}
_RUN_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")


@dataclass
class ExportInputs:
    registries: list[Path] = field(default_factory=list)
    coverage: Path | None = None
    ledger: Path | None = None
    slates: list[Path] = field(default_factory=list)
    pinned_repo: Path | None = None


def _jsonl_bytes(rows: Sequence) -> bytes:
    return "".join(dumps(r) + "\n" for r in rows).encode("utf-8")


def _write_jsonl(path: Path, rows: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_jsonl_bytes(rows))


def acct_source(row: dict) -> str:
    rt, first = row["row_type"], row["source"]["ids"][0]
    if rt == "goal_next_action":
        return rows_goal_action.SOURCE
    if rt == "coverage_triage":
        return first.split("#", 1)[0]
    if rt == "operator_decision.ledger":
        return rows_decision.LEDGER_SOURCE
    return "artex:" + first.split(":", 1)[0]


def tree_digest(root: Path | None) -> str | None:
    if root is None:
        return None
    h = hashlib.sha256()
    for f in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        h.update(f.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode("ascii") + b"\n")
    return h.hexdigest()


def git_head(repo: Path = REPO) -> str:
    try:
        p = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    out = p.stdout.decode("ascii", "replace").strip()
    return out if p.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", out) else "unavailable"


def provider_texts(ptext: list[dict], loci: LociSources, cfg: Config) -> list[str]:
    """Every text a provider (or an unattested author) wrote, for the echo shingles."""
    out = []
    for r in ptext:
        if r.get("src") == "task_constraint" and \
                cfg.origins.get(sha256_hex(str(r.get("origin") or ""))) in ("human", "tool"):
            continue
        out.append(str(r.get("text") or ""))
    for src in loci.registries:
        out += [str(r.get("question") or "") for r in src.rows]
    if loci.coverage is not None:
        for r in loci.coverage.rows:
            out += [str(r.get("claim") or ""), str(r.get("verdict") or "")]
    for _, path, _ in loci.slates:
        out.append(path.read_text(encoding="utf-8", errors="replace"))
    if loci.ledger is not None:
        for e in loci.ledger.rows:
            out.append(str(e.get("question") or ""))
            if cfg.authors.get(sha256_hex(str(e.get("situation_author") or ""))) != "human":
                out.append(str(e.get("situation_text") or ""))
            if cfg.authors.get(sha256_hex(str(e.get("author") or ""))) != "human":
                out.append(str(e.get("decision_text") or ""))
    return [t for t in out if t]


def assign_splits(rows: list[dict], cfg: Config) -> tuple[dict[str, str], str | None]:
    """{row_id: split}. The unit of assignment is the group (one ARTEX task): groups in ``force_test``
    go to test, the rest through distill.split_rows keyed by group id."""
    D = distill()
    group_of = {r["row_id"]: r["group_id"] for r in rows}
    groups = sorted(set(group_of.values()))
    rest = [g for g in groups if g not in cfg.force_test]
    try:
        parts = D.split_rows([{"query_id": g, "row_id": g} for g in rest], cfg.seed,
                             cfg.validation_frac, cfg.test_frac)
    except D.DistillError as e:
        return {}, str(e)
    split_of_group = {g: "test" for g in groups if g in cfg.force_test}
    for s, lst in parts.items():
        for p in lst:
            split_of_group[p["query_id"]] = s
    return {rid: split_of_group[g] for rid, g in group_of.items()}, None


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    where: dict[str, set] = {}
    for s, rows in splits.items():
        for r in rows:
            where.setdefault(r["group_id"], set()).add(s)
    split_groups = sorted(g for g, ss in where.items() if len(ss) > 1)
    if split_groups:
        raise ArtexDistillError(f"split disjointness: {len(split_groups)} group(s) span splits, "
                                f"first {split_groups[0]}")
    seen: dict[str, str] = {}
    for s in SPLITS:
        for r in splits.get(s, []):
            h = sha_json(r["input"])
            if seen.setdefault(h, s) != s:
                raise ArtexDistillError(f"split disjointness: an input occurs in {seen[h]} and {s}")


def run_export(data_dir: Path, run_id: str | None, inputs: ExportInputs, runner: Runner, *,
               config_dir: Path = CONFIG_DIR, psql: Sequence[str] | None = None, timeout_s: float = 120.0,
               now: datetime | None = None, loci_commit: str | None = None) -> tuple[dict, Path]:
    cfg = load_config(config_dir)
    runs = Path(data_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    if run_id is not None and not _RUN_ID.fullmatch(run_id):
        raise ArtexDistillError("run id must match [A-Za-z0-9_.-]{1,80}")
    work = runs / (run_id if run_id is not None else f".staging-{stamp}-{os.getpid()}")
    if work.exists():
        raise ArtexDistillError(f"run dir already exists: runs/{work.name}")
    if (inputs.registries or inputs.coverage) and (inputs.pinned_repo is None or not Path(inputs.pinned_repo).is_dir()):
        raise ArtexDistillError("registries / coverage need --pinned-repo (the staged tree at the pinned commit)")
    work.mkdir()
    for d in ("raw", "provenance", "rows", "excluded", "splits", "trainer", "eval"):
        (work / d).mkdir()
    raw = work / "raw"
    pinned = Path(inputs.pinned_repo) if inputs.pinned_repo else None

    # ---- extract
    tables = extract(raw, runner, psql, timeout_s)
    loci = load_sources(raw, inputs.registries, inputs.coverage, inputs.ledger, inputs.slates)
    ex = {t: read_extract(raw, t) for t in tables}
    pg_version = ex["meta"][0].get("pg_version") if ex["meta"] else None

    # ---- provenance inputs
    shingles = build_shingles(provider_texts(ex["provider_text"], loci, cfg))
    write_shingles(work / "provenance" / "provider_shingles.sha", shingles)
    model_calls = Counter(str(r.get("model") or "") for r in ex["llm_usage"])
    resolution = []
    for m, n in sorted(model_calls.items(), key=lambda kv: sha256_hex(kv[0])):
        a = resolve_model(m, cfg)
        reg = cfg.models.get(sha256_hex(m)) if m else None
        resolution.append({"model_sha256": sha256_hex(m), "registry_class": reg["class"] if reg else "unregistered",
                           "class": a.cls, "reason": a.reason, "calls": n})
    _write_jsonl(work / "provenance" / "model_resolution.jsonl", resolution)
    index = UsageIndex(ex["llm_usage"], cfg)
    tree = tree_digest(pinned)
    tree_tag = tree[:8] if tree else "none"

    # ---- rows
    acct = Accounting()
    cov_records = [r for s in loci.registries for r in s.rows] + (loci.coverage.rows if loci.coverage else [])
    rows1, steps = rows_goal_action.build(ex["activity"], ex["tasks"], ex["exploration_nodes"],
                                          ex["exploration_edges"], index, cfg, pinned, cov_records, shingles,
                                          acct, tree_tag)
    _write_jsonl(work / "provenance" / "step_attribution.jsonl", steps)
    rows2, cases = rows_triage.build(loci.registries, loci.coverage, cfg, pinned, work / "eval" / ".gate_work",
                                     acct, tree_tag)
    join_check = rows_triage.count_cuts(loci.registries, loci.coverage, acct)
    rows4a = rows_decision.build_intercept(ex["intercept_pending"], ex["intercept_rules"], ex["target_pins"], cfg,
                                           acct, cfg.sha256["decision_map"][:8])
    rows4b = rows_decision.build_ledger(loci.ledger, cfg, shingles, acct)

    # ---- dedup within a row type (same input and target)
    rows: list[dict] = []
    seen: set = set()
    for r in rows1 + rows2 + rows4a + rows4b:
        key = (r["row_type"], sha_json([r["input"], r["target"]]))
        if key in seen:
            acct.retract(r["row_type"], acct_source(r), "duplicate", [r["row_id"]])
            continue
        seen.add(key)
        rows.append(r)

    # ---- splits (whole groups; an input never on two sides)
    split_of, split_error = assign_splits(rows, cfg)
    splits: dict[str, list[dict]] = {s: [] for s in SPLITS}
    if split_error is None:
        first_split: dict[str, str] = {}
        kept = []
        for s in SPLITS:
            for r in sorted((r for r in rows if split_of[r["row_id"]] == s), key=lambda r: r["row_id"]):
                h = sha_json(r["input"])
                if first_split.setdefault(h, s) != s:
                    acct.retract(r["row_type"], acct_source(r), "cross_split_duplicate", [r["row_id"]])
                    continue
                splits[s].append(dict(r, split=s))
                kept.append(r)
        rows = kept
        assert_disjoint(splits)
    for rt in ("goal_next_action", "coverage_triage"):
        _write_jsonl(work / "rows" / ROW_FILES[rt], sorted((r for r in rows if r["row_type"] == rt),
                                                            key=lambda r: r["row_id"]))
    _write_jsonl(work / "rows" / "operator_decision.jsonl",
                 sorted((r for r in rows if r["row_type"].startswith("operator_decision.")), key=lambda r: r["row_id"]))
    for s in SPLITS:
        _write_jsonl(work / "splits" / f"{s}.jsonl", splits[s])

    # ---- trainer rows
    tacct = Accounting()
    for s in ("train", "validation"):
        to_sft.write(work / "trainer" / f"sft_{s}.jsonl", to_sft.build(splits[s], s, tacct))

    # ---- mutation eval
    final_ids = {r["row_id"]: r for r in rows}
    pre_close = [c for c in cases if c.row_id in final_ids and final_ids[c.row_id]["label"]["value"] == "pre_close"]
    row_split = {r["row_id"]: split_of.get(r["row_id"]) for r in rows}
    mrows, mstats = mutation.build(pre_close, pinned, work / "eval", row_split, tree_tag) if pre_close else \
        ([], {"cases": 0, "by_kind": {}, "skipped": {}, "gate_selfcheck": "pass"})
    _write_jsonl(work / "eval" / "mutation.jsonl", mrows)
    criteria = dict(cfg.criteria, min_test_rows=cfg.min_test_rows, mutation_cases=mstats["cases"])
    (work / "eval" / "criteria.json").write_text(json.dumps(criteria, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")

    # ---- accounting
    acct.check()
    tacct.check()
    for a in (acct, tacct):
        for reason, entries in a.excluded_ids.items():
            path = work / "excluded" / (reason.replace(":", "__") + ".jsonl")
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                for e in entries:
                    f.write(dumps(dict(e, reason=reason)) + "\n")

    # ---- gate
    summ = acct.summary()
    reasons = []
    if split_error:
        reasons.append(f"splits: {split_error}")
    test_by_type = Counter(r["row_type"] for r in splits["test"])
    empty_splits = {}
    for rt, n in summ["emitted"].items():
        if n == 0:
            continue
        empty = [s for s in SPLITS if not any(r["row_type"] == rt for r in splits[s])]
        if empty:
            empty_splits[rt] = empty
        if test_by_type[rt] < cfg.min_test_rows.get(rt, 0):
            reasons.append(f"{rt}: {test_by_type[rt]} test rows, need {cfg.min_test_rows[rt]}")
    if not rows:
        reasons.append("no rows emitted")

    # ---- manifest
    src_shas = {"tables": {t: v["extract_sha256"] for t, v in tables.items()},
                "loci": [s.sha256 for s in loci.registries] +
                        [x.sha256 for x in (loci.coverage, loci.ledger) if x is not None] +
                        [sh for _, _, sh in loci.slates]}
    commits = sorted({str(r.get("commit")) for r in cov_records if r.get("commit")})
    images = {}
    for r in cov_records:
        for s in r.get("span_shas") or []:
            if isinstance(s, list) and len(s) >= 2 and s[1] == "image" and pinned is not None:
                f = repo_file(pinned, s[0])
                if f is not None:
                    images[s[0]] = hashlib.sha256(f.read_bytes()).hexdigest()
    loci_m = {}
    for x in (loci.coverage, loci.ledger):
        if x is not None:
            loci_m[x.name] = {"rows": len(x.rows), "bad_json": x.bad_lines, "sha256": x.sha256}
    manifest = {
        "schema": "artex-distill-export/v1", "run_id": None, "seed": cfg.seed,
        "fractions": {"validation": cfg.validation_frac, "test": cfg.test_frac},
        "pipeline": {"loci_commit": loci_commit if loci_commit is not None else git_head(),
                     "slate_gate_sha256": G.gate_sha256(), "config_sha256": dict(sorted(cfg.sha256.items()))},
        "sources": {"artex": {"pg_version": pg_version, "tables": tables,
                              "task_ids": sorted(int(t["id"]) for t in ex["tasks"])},
                    "loci": loci_m,
                    "registries": {s.path.name: {"rows": len(s.rows), "bad_json": s.bad_lines, "sha256": s.sha256}
                                   for s in loci.registries},
                    "slates": {n: sh for n, _, sh in loci.slates},
                    "pinned_repo": {"commit": commits[0] if len(commits) == 1 else commits,
                                    "tree_sha256": tree, "image_sha256": images}},
        "model_resolution": {r["model_sha256"][:16]: {"class": r["registry_class"], "calls": r["calls"]}
                             for r in resolution},
        "provider_shingles": len(shingles),
        "candidates": summ["candidates"], "emitted": summ["emitted"], "excluded": summ["excluded"],
        "field_dropped": summ["field_dropped"], "by_source": summ["by_source"],
        "join_check": join_check,
        "splits": {}, "empty_splits": empty_splits,
        "trainer": dict(tacct.summary(), dpo={"row_type_cut:dpo_no_pairs": sum(tacct.summary()["emitted"].values())}),
        "mutation": mstats,
        "gate": {"ready": not reasons, "reasons": reasons},
    }
    if split_error:
        manifest["splits"]["error"] = split_error
    for s in SPLITS:
        labels: dict[str, Counter] = {}
        for r in splits[s]:
            labels.setdefault(r["row_type"], Counter())[r["label"]["value"]] += 1
        manifest["splits"][s] = {
            "rows": len(splits[s]), "groups": sorted({r["group_id"] for r in splits[s]}),
            "by_type": dict(sorted(Counter(r["row_type"] for r in splits[s]).items())),
            "labels": {rt: dict(sorted(c.items())) for rt, c in sorted(labels.items())},
            "sha256": hashlib.sha256((work / "splits" / f"{s}.jsonl").read_bytes()).hexdigest()}

    run_dir = work
    if run_id is None:
        sha8 = sha256_hex(dumps({"config": cfg.sha256, "sources": src_shas}))[:8]
        run_dir = runs / f"{stamp}_{sha8}"
        if run_dir.exists():
            raise ArtexDistillError(f"run dir already exists: runs/{run_dir.name}")
        work.rename(run_dir)
    manifest["run_id"] = run_dir.name
    manifest["files"] = {p.relative_to(run_dir).as_posix(): {"bytes": p.stat().st_size,
                                                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(run_dir.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8", newline="\n")
    return manifest, run_dir
