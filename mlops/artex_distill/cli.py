"""CLI. stdout carries the manifest (aggregates: counts, sha256, exclusion reasons) and nothing else.

    python -m mlops.artex_distill export --data-dir D:/artex_distill [--run-id ID] [sources...]
    python -m mlops.artex_distill --check        # the whole pipeline on synthetic fixtures
    python -m mlops.artex_distill router --data-dir D:/artex_distill [--run-id ID] [--ledger PATH]
        [--shadow PATH ...] [--governor-audit PATH] [--coverage PATH] [--caps-json PATH]
        [--split-at ISO | --holdout-frac 0.3] [--replay-plan] [--timeout 120] [--spendlogs-env VAR]
    python -m mlops.artex_distill ingest --data-dir D:/artex_distill [--dry-run | --write] [--registry T-FW-D]
    python -m mlops.artex_distill ingest --data-dir D:/artex_distill --sweep-legacy     # plan only
    python -m mlops.artex_distill coverage-export --data-dir D:/artex_distill [--out PATH]
    python -m mlops.artex_distill recall [--dry-run | --write] [--limit 500]            # every ARTEX task
    python -m mlops.artex_distill scorecard --data-dir D:/artex_distill [--dry-run | --write]   # build vs build
    python -m mlops.artex_distill next-slate --data-dir D:/artex_distill [--stage-manifest LANE=FILE]   # README.md
    python -m mlops.artex_distill next-slate --data-dir D:/artex_distill --check-proposed DRAFT
    python -m mlops.artex_distill rewrites accept DRAFT --data-dir D:/artex_distill --lines N [N ...] --by NAME
    python -m mlops.artex_distill stage-manifest --from SOURCE_DIR --source REPO@COMMIT --out FILE   # staging.py
    python -m mlops.artex_distill stage-check --staged DIR --manifest FILE [--slate FILE]

Exit: 0 exported and the promotion gate is satisfied; 1 exported but the gate holds (too few test
rows, no split possible), stage-check refused the folder, or a proposed rewrite was refused; 2 input, extract, config, accounting or gate self-check error.

Sources default to ``<data-dir>/inputs/``: ``registries/*-registry.jsonl``, ``coverage.jsonl``,
``ledger.jsonl``, ``slates/*``, ``pinned/`` (the staged tree at the pinned commit).

``ingest`` (zero LLM; ingest.py, loci_write.py) stamps ARTEX task goals against the slate registries and
the staged trees (``inputs/trees/<task>``). ``--dry-run`` is the default and writes nothing anywhere: no
Loci, no ledger, no file; stdout carries aggregates only (no claim, fact or anchor text). ``--write``
stores into the Loci investigation and appends ``<data-dir>/ingest/write_ledger.jsonl``.
``recall`` (zero LLM; recall.py) lands every task's goals, facts, findings and run statistics in the
separate investigation ``artex-results``; dry run by default, exit 2 when any store failed.
``scorecard`` (zero LLM; scorecard.py) measures finished tasks and compares ARTEX builds; dry run by default,
exit 2 when a finding could not be planned or written with ``--write``.
``coverage-export`` folds the live Loci export into ``inputs/coverage.jsonl`` (+ ``coverage_<sha8>.jsonl``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Sequence

from . import coverage_export, ingest, loci_write, next_slate, recall
from . import scorecard, staging
from .config import CONFIG_DIR
from .errors import ArtexDistillError
from .export import ExportInputs, run_export
from .extract_artex import fetch, psql_argv, subprocess_runner
from .extract_loci import read_jsonl_counted
from .next_slate import add_parser as add_next_slate, run as run_next_slate
from .rewrites import accept as accept_rewrites, load as load_rewrites

make_loci_client = loci_write.McpHttpClient     # tests swap in a recording fake

DEFAULT_LEDGER = Path.home() / ".loci" / "litellm_cost_ledger.jsonl"
DEFAULT_SHADOWS = (Path("F:/services/litellm/router/shadow_rows.jsonl.1"),
                   Path("F:/services/litellm/router/shadow_rows.jsonl"))
DEFAULT_GOVERNOR_AUDIT = Path("F:/services/litellm/governor/audit/audit.jsonl")


def _inputs(a: argparse.Namespace) -> ExportInputs:
    base = Path(a.data_dir) / "inputs"
    regs = a.registry if a.registry else sorted((base / "registries").glob("*-registry.jsonl"))
    cov = a.coverage if a.coverage else (base / "coverage.jsonl" if (base / "coverage.jsonl").is_file() else None)
    led = a.ledger if a.ledger else (base / "ledger.jsonl" if (base / "ledger.jsonl").is_file() else None)
    slates = a.slate if a.slate else sorted(p for p in (base / "slates").glob("*") if p.is_file())
    pinned = a.pinned_repo if a.pinned_repo else (base / "pinned" if (base / "pinned").is_dir() else None)
    return ExportInputs(registries=list(regs), coverage=cov, ledger=led, slates=list(slates), pinned_repo=pinned)


def _print(manifest: dict) -> None:
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def run_check() -> int:
    """Run the full export on synthetic fixtures and verify what the manifest claims."""
    from .fixtures import MARKER, build_fixture
    with tempfile.TemporaryDirectory(prefix="artex_distill_check_") as td:
        fx = build_fixture(Path(td))
        manifest, run_dir = run_export(fx.data_dir, "check", fx.inputs, fx.runner, config_dir=fx.config_dir,
                                       loci_commit="check")
        import hashlib
        bad = [p for p, v in manifest["files"].items()
               if hashlib.sha256((run_dir / p).read_bytes()).hexdigest() != v["sha256"]]
        text = json.dumps(manifest)
        problems = []
        if bad:
            problems.append(f"{len(bad)} file hashes differ from the manifest")
        if MARKER in text:
            problems.append("fixture text reached the manifest")
        if manifest["mutation"]["gate_selfcheck"] != "pass" or manifest["mutation"]["cases"] == 0:
            problems.append("mutation self-check did not run")
        if sum(manifest["emitted"].values()) == 0:
            problems.append("no rows emitted")
        _print({"check": "fail" if problems else "pass", "problems": problems,
                "emitted": manifest["emitted"], "excluded": manifest["excluded"],
                "mutation": manifest["mutation"], "files": len(manifest["files"])})
        return 2 if problems else 0


def _router(a: argparse.Namespace) -> dict:
    from .router.pipeline import RouterInputs, run_router
    base = Path(a.data_dir) / "inputs"
    pinned = a.pinned_repo if a.pinned_repo else (base / "pinned" if (base / "pinned").is_dir() else None)
    inputs = RouterInputs(ledger=a.ledger or DEFAULT_LEDGER, shadows=list(a.shadow or DEFAULT_SHADOWS),
                          governor=a.governor_audit or DEFAULT_GOVERNOR_AUDIT,
                          coverage=a.coverage or base / "coverage.jsonl", pinned=pinned, caps_json=a.caps_json,
                          ledger_max_rotations=a.ledger_max_rotations)
    manifest, _ = run_router(a.data_dir, a.run_id, inputs, subprocess_runner, config_dir=a.config_dir,
                             psql=psql_argv(a.distro, a.container), timeout_s=a.timeout, split_at=a.split_at,
                             holdout_frac=a.holdout_frac, replay=a.replay_plan, spendlogs_env=a.spendlogs_env,
                             collapse_workers=a.collapse_workers)
    return manifest


def _loci_plan(client, inv: str, records: list[dict], ledger: Path) -> dict | str:
    try:
        folded = loci_write.fold(client.export(inv))
    except loci_write.LociError as ex:
        sys.stderr.write(f"artex_distill: {ex}; plan skipped\n")
        return "loci_unreachable"
    acts = loci_write.plan(records, folded)
    return dict(loci_write.plan_counts(acts),
                reconcile=len(loci_write.pending_supersedes(loci_write.read_ledger(ledger), folded)))


def run_ingest(a: argparse.Namespace) -> int:
    data_dir = Path(a.data_dir)
    ledger = data_dir / "ingest" / "write_ledger.jsonl"
    client = make_loci_client()
    if a.sweep_legacy:
        if a.write:
            raise ArtexDistillError("ingest --sweep-legacy --write is not implemented yet (plan only)")
        _print({"schema": "artex-ingest-run/v1", "mode": "sweep_legacy_plan", "investigation": a.investigation,
                "legacy": loci_write.legacy_plan(loci_write.fold(client.export(a.investigation)))})
        return 0
    entries, map_sha = ingest.load_ingest_map(a.map, data_dir)
    goal_map, goal_map_sha = ingest.load_goal_map(
        a.goal_map, ingest.slate_registries(Path(a.config_dir) / "slate_task_map.toml"))
    if a.registry:
        unknown = sorted(set(a.registry) - {e.registry for e in entries})
        if unknown:
            raise ArtexDistillError(f"ingest: --registry {unknown} not in the ingest map")
        entries = [e for e in entries if e.registry in a.registry]
    bad = ingest.map_mismatches(Path(a.config_dir) / "slate_task_map.toml", entries)
    if bad:
        raise ArtexDistillError("ingest map disagrees with slate_task_map: " + "; ".join(bad))
    regs = {}
    for e in entries:
        if not Path(e.tree).is_dir():
            raise ArtexDistillError(f"ingest: tree for {e.registry} (task {e.task_id}) missing: {e.tree}")
        regs[e.registry] = read_jsonl_counted(data_dir / "inputs" / "registries" / f"{e.registry}-registry.jsonl",
                                              e.registry)
    psql = psql_argv(a.distro, a.container)
    tables, shas = {}, {}
    for t in ingest.TABLES:
        tables[t], data = fetch(subprocess_runner, psql, a.timeout, t)
        shas[t] = hashlib.sha256(data).hexdigest()
    results = ingest.compute(entries, regs, tables, goal_map)
    records = [r for res in results for r in res.records]
    out = {"schema": "artex-ingest-run/v1", "mode": "write" if a.write else "dry_run",
           "investigation": a.investigation, "map_sha256": map_sha, "goal_map_sha256": goal_map_sha, "extract_sha256": shas,
           "extract_rows": {t: len(v) for t, v in tables.items()},
           "registries": {res.entry.registry: res.aggregates(regs[res.entry.registry]) for res in results}}
    if a.write:
        out["write"] = loci_write.write(client, records, ledger, a.investigation)
    else:
        out["plan"] = _loci_plan(client, a.investigation, records, ledger)
    _print(out)
    return 0


def run_coverage_export(a: argparse.Namespace) -> int:
    lines, counts = coverage_export.select(make_loci_client().export(a.investigation))
    out = Path(a.out) if a.out else Path(a.data_dir) / "inputs" / "coverage.jsonl"
    sha, copy = coverage_export.write(lines, out)
    _print({"schema": "artex-coverage-export/v1", "investigation": a.investigation, "counts": counts,
            "sha256": sha, "out": out.as_posix(), "copy": copy.as_posix()})
    return 0


def run_recall(a: argparse.Namespace) -> int:
    if a.limit < 1:
        raise ArtexDistillError("recall: --limit must be at least 1")
    psql = psql_argv(a.distro, a.container)
    tables = {t: fetch(subprocess_runner, psql, a.timeout, t)[0] for t in recall.TABLES}
    rewrites, bad = load_rewrites(a.rewrites)
    # what next-slate and the scorecard read too: <data-dir>/inputs (staging, slates) beside the rewrites
    links = next_slate.shared_links(rewrites, tables["recall_nodes"], tables["recall_tasks"],
                                    Path(a.rewrites).parent if a.rewrites else None)
    records = recall.compute(tables, links)
    client = make_loci_client()
    out = {"schema": "artex-recall-run/v1", "mode": "write" if a.write else "dry_run",
           "investigation": a.investigation, "extract_rows": {t: len(v) for t, v in tables.items()},
           "computed": recall.summary(records), "rewrites": {"read": len(rewrites), "bad_lines": bad}}
    if a.write:
        out["write"] = recall.write(client, records, a.investigation, a.limit)
    else:
        out["plan"] = recall.plan_counts(*recall.plan(records, client.export(a.investigation)))
    _print(out)
    return 2 if a.write and out["write"]["failed"] else 0


def add_rewrites_parser(sub) -> None:
    w = sub.add_parser("rewrites", help="accept proposed narrow goals a person has read (submits nothing)")
    x = w.add_subparsers(dest="action", required=True).add_parser(
        "accept", help="copy the named lines that pass the checks to inputs/rewrites/")
    x.add_argument("draft", help="the next-slate draft the proposals answer")
    x.add_argument("--data-dir", required=True, type=Path)
    x.add_argument("--lines", required=True, nargs="+", type=int, help="line numbers of proposed/rewrites/DRAFT.jsonl")
    x.add_argument("--by", default="", help="who accepted; kept in every accepted line")
    x.add_argument("--builds", type=Path, default=CONFIG_DIR / "scorecard_builds.toml")


def run_accept(a: argparse.Namespace) -> int:
    lines = accept_rewrites(a.data_dir, a.draft, a.lines, a.by)
    refused = sum(not x["accepted"] for x in lines)
    _print({"schema": "artex-rewrite-accept/v1", "draft": a.draft, "accepted": len(lines) - refused,
            "refused": refused, "lines": lines,
            "history_appended": next_slate.record_history(a.data_dir, a.draft, a.builds)})
    return 1 if refused else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops.artex_distill", description="ARTEX distillation export")
    ap.add_argument("--check", action="store_true", help="self-test on synthetic fixtures")
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("export", help="extract, attribute, split, write a new run dir and its manifest")
    e.add_argument("--data-dir", required=True, type=Path)
    e.add_argument("--run-id", help="run dir name under <data-dir>/runs (default <UTCstamp>_<sha8>)")
    e.add_argument("--registry", action="append", type=Path, default=[])
    e.add_argument("--coverage", type=Path)
    e.add_argument("--ledger", type=Path)
    e.add_argument("--slate", action="append", type=Path, default=[])
    e.add_argument("--pinned-repo", type=Path)
    e.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    e.add_argument("--distro", default="Debian")
    e.add_argument("--container", default="artex-postgres-1")
    e.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")
    r = sub.add_parser("router", help="router dataset, per-cell policy snapshot and off-policy eval (no deploy)")
    r.add_argument("--data-dir", required=True, type=Path)
    r.add_argument("--run-id", help="writes runs/<ID>/router (default runs/<UTCstamp>_<sha8>/router)")
    r.add_argument("--ledger", type=Path, help=f"default {DEFAULT_LEDGER}")
    r.add_argument("--ledger-max-rotations", type=int, default=5,
                  help="also read up to N numbered rotation siblings (<ledger>.1, .2, ...); 0 disables")
    r.add_argument("--shadow", action="append", type=Path, help="colony shadow rows, read in the order given")
    r.add_argument("--governor-audit", type=Path, help=f"default {DEFAULT_GOVERNOR_AUDIT}")
    r.add_argument("--coverage", type=Path, help="default <data-dir>/inputs/coverage.jsonl")
    r.add_argument("--pinned-repo", type=Path, help="default <data-dir>/inputs/pinned (goal subsystem only)")
    r.add_argument("--caps-json", type=Path, help="colony caps as decimal strings (default Caps())")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--split-at", help="ISO timestamp: calls at or after it are the eval split")
    g.add_argument("--holdout-frac", type=float, default=0.3)
    r.add_argument("--replay-plan", action="store_true", help="write replay_plan.jsonl (ids only; runs nothing)")
    r.add_argument("--spendlogs-env", help="env var holding a read-only LiteLLM DSN (value never printed)")
    r.add_argument("--collapse-workers", action="store_true", help="one cell artex|- instead of one per worker")
    r.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    r.add_argument("--distro", default="Debian")
    r.add_argument("--container", default="artex-postgres-1")
    r.add_argument("--timeout", type=float, default=120.0)
    i = sub.add_parser("ingest", help="stamp ARTEX goals against the slate registries (dry run by default)")
    i.add_argument("--data-dir", required=True, type=Path)
    mode = i.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="compute and print aggregates; write nothing (default)")
    mode.add_argument("--write", action="store_true", help="store into Loci and append the write ledger")
    i.add_argument("--sweep-legacy", action="store_true", help="plan for legacy v1/v2 findings (plan only)")
    i.add_argument("--registry", action="append", default=[])
    i.add_argument("--map", type=Path, default=CONFIG_DIR / "ingest_map.toml")
    i.add_argument("--goal-map", type=Path, default=CONFIG_DIR / "goal_map.toml",
                   help="hand-verified ARTEX goal node -> registry gid join (default config/goal_map.toml)")
    i.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    i.add_argument("--investigation", default=loci_write.INVESTIGATION)
    i.add_argument("--distro", default="Debian")
    i.add_argument("--container", default="artex-postgres-1")
    i.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")
    c = sub.add_parser("coverage-export", help="live Loci export -> inputs/coverage.jsonl")
    c.add_argument("--data-dir", required=True, type=Path)
    c.add_argument("--out", type=Path)
    c.add_argument("--investigation", default=loci_write.INVESTIGATION)
    q = sub.add_parser("recall", help="land every ARTEX task in Loci (dry run by default)")
    qm = q.add_mutually_exclusive_group()
    qm.add_argument("--dry-run", action="store_true", help="print aggregates and the plan; write nothing (default)")
    qm.add_argument("--write", action="store_true", help="store into Loci")
    q.add_argument("--rewrites", type=Path, help="folder of narrow goals written by hand; a goal that is one names "
                                                 "the goal it came from (scheduled: <data-dir>/inputs/rewrites)")
    q.add_argument("--limit", type=int, default=500, help="most records stored in one run")
    q.add_argument("--investigation", default=recall.INVESTIGATION)
    q.add_argument("--distro", default="Debian")
    q.add_argument("--container", default="artex-postgres-1")
    q.add_argument("--timeout", type=float, default=120.0, help="seconds per extract query")
    scorecard.add_parser(sub)
    add_next_slate(sub)
    add_rewrites_parser(sub)
    staging.add_parser(sub)
    a = ap.parse_args(argv)
    try:
        if a.check:
            return run_check()
        if a.cmd == "router":
            _print(_router(a))
            return 0
        if a.cmd == "ingest":
            return run_ingest(a)
        if a.cmd == "recall":
            return run_recall(a)
        if a.cmd == "scorecard":
            return scorecard.run(a, subprocess_runner, make_loci_client)
        if a.cmd == "next-slate":
            if a.check_proposed:
                out, code = next_slate.run_check_proposed(a)
                return _print(out) or code
            return _print(run_next_slate(a, subprocess_runner)) or 0
        if a.cmd == "rewrites":
            return run_accept(a)
        if a.cmd == "stage-manifest":
            return _print(staging.run_manifest(a)) or 0
        if a.cmd == "stage-check":
            out, code = staging.run_check(a)
            return _print(out) or code
        if a.cmd == "coverage-export":
            return run_coverage_export(a)
        if a.cmd != "export":
            ap.error("give --check or a command (export, router, ingest, recall, coverage-export, scorecard, next-slate, "
                     "rewrites, stage-manifest, stage-check)")
        manifest, _ = run_export(a.data_dir, a.run_id, _inputs(a), subprocess_runner, config_dir=a.config_dir,
                                 psql=psql_argv(a.distro, a.container), timeout_s=a.timeout)
    except ArtexDistillError as ex:
        sys.stderr.write(f"artex_distill: {ex}\n")
        return 2
    except Exception as ex:  # noqa: BLE001 -- a traceback message can quote row content: never print it
        tb = traceback.extract_tb(ex.__traceback__)
        where = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "?"
        sys.stderr.write(f"artex_distill: internal error {type(ex).__name__} at {where} (message withheld)\n")
        return 2
    _print(manifest)
    return 0 if manifest["gate"]["ready"] else 1
