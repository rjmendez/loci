"""scripts/memory_use_fold.py: the weekly memory use row, its thresholds and its gaps."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import revocation_list
from mlops.artex_distill.loci_write import LociError

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fold = _load("memory_use_fold", REPO / "scripts" / "memory_use_fold.py")
build_cli = _load("_build_revocation_list_cli", REPO / "scripts" / "build_revocation_list.py")

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)    # a Saturday in 2026-W52
HOUR = 3600
DAY = 86400
PRIVATE = "zebra-quartz private finding text"


def iso(ago: float) -> str:
    return (NOW - timedelta(seconds=ago)).isoformat()


def item(fid: str, c: str = "loci_memory", tier: str = "tool_verified", sel: bool = True,
         src: str = "tool", th: str = "", inv: str = "inv-a") -> dict:
    return {"c": c, "id": fid, "inv": inv, "src": src, "tier": tier, "th": th, "s": 0.8,
            "ms": 0.6, "ph": 0.0, "sel": sel, "rank": 0, "explored": False}


def turn(event_id: str, ago: float, items=(), *, observer: bool = True,
         host: str = "UserPromptSubmit", outcome: str = "injected", listed: str = "ok",
         dropped: dict | None = None, took: float | None = 1) -> list[dict]:
    """``turn_start`` ``ago`` seconds before NOW and ``turn_end`` ``took`` seconds later."""
    base = {"schema": 1, "event_id": event_id, "session": "s" * 16, "host_event": host}
    rows = [{**base, "ts": iso(ago), "event": "turn_start"}]
    if took is not None:
        rows.append({**base, "ts": iso(ago - took), "event": "turn_end", "observer": observer,
                     "hook_sha": "0" * 12, "arm": "A", "ranker": "v3", "block_format": 1,
                     "outcome": outcome, "reason": "",
                     "revocation": {"list": listed, "dropped": dropped or
                                    {"retracted": 0, "superseded": 0, "text_match": 0,
                                     "source": {}}},
                     "fallback": False, "candidates": list(items)})
    return rows


def unreachable(ago: float) -> dict:
    return {"schema": 1, "ts": iso(ago), "event": "hook_unreachable"}


def cited(ago: float, ids: list, investigation: str = "inv-a") -> dict:
    return {"schema": 1, "ts": iso(ago), "event": "cited", "investigation_id": investigation,
            "finding_id": "child", "cited_ids": ids, "cited_count": len(ids)}


def answer_check(ago: float, support=(), contradiction=(), investigation: str = "inv-a") -> dict:
    refs = lambda ids: [{"id": i, "origin": "qdrant", "score": 0.9} for i in ids]  # noqa: E731
    return {"schema": 1, "ts": iso(ago), "event": "answer_check", "investigation_id": investigation,
            "claims": [{"claim_index": 0, "support": refs(support),
                        "contradiction": refs(contradiction), "semantic_candidates": []}]}


def _append(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


class Store:
    def __init__(self, root: Path):
        self.memory = root / "memory-sessions"
        self.instr = root / "instrumentation"
        (self.memory / "inv-a").mkdir(parents=True)
        self.instr.mkdir()
        self.log = self.instr / "memory_use_hook.jsonl"
        self.uses = self.instr / "memory_use.jsonl"
        self.weekly = self.instr / "memory_use_weekly.jsonl"

    def finding(self, fid: str, text: str | None = None, inv: str = "inv-a", **extra) -> None:
        _append(self.memory / inv / "findings.jsonl",
                [{"id": fid, "ts": iso(30 * DAY), "text": text or f"{PRIVATE} {fid}", **extra}])

    def findings(self, *fids: str) -> None:
        for fid in fids:
            self.finding(fid)

    def retract(self, fid: str, ago: float, active: bool = True, inv: str = "inv-a") -> None:
        _append(self.memory / inv / "retractions.jsonl",
                [{"finding_id": fid, "active": active, "ts": iso(ago)}])

    def resolve(self, fid: str, resolution: str, ago: float, inv: str = "inv-a") -> None:
        _append(self.memory / inv / "finding_updates.jsonl",
                [{"record_type": "resolution", "finding_id": fid, "resolution": resolution,
                  "ts": iso(ago)}])

    def hook(self, *turns) -> None:
        rows = []
        for t in turns:
            rows.extend(t if isinstance(t, list) else [t])
        _append(self.log, rows)

    def use(self, *rows) -> None:
        _append(self.uses, list(rows))

    def recent_turn(self) -> None:
        """One clean observed turn, so the state is ok."""
        self.hook(turn("recent", HOUR, outcome="no_match"))

    def rows(self) -> list[dict]:
        return [json.loads(line) for line in self.weekly.read_text("utf-8").splitlines()]


class FakeLoci:
    """Records every call; keeps the gaps it is given so a second run sees them."""

    def __init__(self, summaries=None, fail_store: bool = False):
        self.calls: list = []
        self.findings: list = []
        self.updates: list = []
        self.summaries = list(summaries or [])
        self.fail_store = fail_store

    def start(self, inv, title):
        self.calls.append(("start", inv, title))

    def export(self, inv):
        self.calls.append(("export", inv))
        return {"findings": list(self.findings), "retractions": [],
                "finding_updates": list(self.updates)}

    def store(self, **kwargs):
        self.calls.append(("store", kwargs))
        if self.fail_store:
            raise LociError("loci investigation_store: ConnectError")
        fid = f"gap-{len(self.findings)}"
        self.findings.append({"id": fid, "tags": kwargs["tags"].split(","), "ts": iso(0)})
        return fid

    def search(self, query):
        self.calls.append(("search", query))
        if not self.summaries:
            return {"results": []}
        summary = self.summaries.pop(0)
        return {"results": [], "provenance_summary": summary}

    @property
    def stored(self) -> list[dict]:
        return [c[1] for c in self.calls if c[0] == "store"]

    @property
    def tags(self) -> list[str]:
        return [kwargs["tags"] for kwargs in self.stored]

    @property
    def searched(self) -> list[str]:
        return [c[1] for c in self.calls if c[0] == "search"]


def run(store: Store, client: FakeLoci | None = None, *extra: str, now: datetime = NOW):
    client = client if client is not None else FakeLoci()
    code = fold.main(["--memory-dir", str(store.memory), *extra], client=client, now=now)
    return code, store.rows()[-1]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("HOOK_NEVER_SUPPRESS_INVESTIGATIONS", raising=False)
    return Store(tmp_path)


# ── use ───────────────────────────────────────────────────────────────────────

def test_use_counts_only_later_observed_uses_of_live_ids(store):
    store.findings("f1", "f2", "f3", "f4", "f5", "f6", "f7")
    store.retract("f4", HOUR)                                   # after it was injected
    store.hook(
        turn("e1", 2 * DAY, [item("f1"), item("f2", tier="model_asserted"), item("f3"),
                             item("f4"), item("f5"), item("f6"), item("f8", sel=False)]),
        turn("e2", DAY, [item("f1")]),
        turn("e3", DAY, [item("f7")], observer=False, host="SubagentStart"),
    )
    store.use(
        cited(3 * DAY, ["f6"]),                                 # before the injection
        answer_check(12 * HOUR, support=["f2"], contradiction=["f3"]),
        cited(12 * HOUR, ["f1"]),                               # credits e2, the latest before it
        cited(12 * HOUR, ["f5"], investigation="artex-results"),
        cited(6 * HOUR, ["f7"]),                                # only a subagent saw it
        cited(2 * HOUR, ["f2"]),                                # f2 again: one event
        cited(HOUR / 2, ["f4"]),                                # revoked
    )
    client = FakeLoci()

    code, row = run(store, client)

    assert code == 0
    assert (row["schema"], row["week"], row["fold_ts"], row["state"]) == (
        2, "2026-W52", NOW.isoformat(), "ok")
    assert (row["turns"], row["turn_end_rows"], row["subagent_starts"], row["subagent_injected"]) == (3, 3, 1, 1)
    assert (row["injected_events"], row["injected_items"], row["distinct_items"]) == (2, 7, 6)
    assert row["injected_by_collection"] == {"loci_memory": 7}
    assert row["injected_by_source"] == {"tool": 7}
    assert row["injected_no_finding_id"] == 0
    assert (row["use_eligible_items"], row["used_items"], row["use_rate"]) == (6, 2, 0.333333)
    assert row["use_rate_by_tier"] == {
        "tool_verified": {"eligible": 5, "used": 1, "use_rate": 0.2},
        "model_asserted": {"eligible": 1, "used": 1, "use_rate": 1.0},
    }
    assert row["contradicted_items"] == 1
    assert row["leaks"] == {"injected_retracted": 0, "injected_superseded": 0, "text_match": 0}
    assert (row["referenced_items"], row["policy_evolve"], row["ab"]) == (
        None, "disabled", {"variant": "", "state": "none"})
    assert client.stored == []
    assert PRIVATE not in store.weekly.read_text("utf-8")


@pytest.mark.parametrize("investigation, used", [
    ("artex-results", 0), ("copilot-self-reflection-loop", 0), ("flybrain-queue-health", 0),
    ("ops-logs-rag", 0), ("loci-loop-gaps", 0), ("inv-a", 1),
])
def test_automated_investigations_are_not_a_use(store, investigation, used):
    store.finding("f1")
    store.hook(turn("e1", DAY, [item("f1")]))
    store.use(cited(HOUR, ["f1"], investigation=investigation),
              answer_check(HOUR, support=["f1"], investigation=investigation))

    _, row = run(store)

    assert (row["used_items"], row["injected_items"]) == (used, 1)


@pytest.mark.parametrize("after, used", [(-1, 0), (0, 0), (1, 1), (7 * DAY, 1), (7 * DAY + 1, 0)])
def test_a_use_is_later_than_its_injection_and_within_seven_days(store, after, used):
    store.finding("f1")
    turns = {"e1": {"observer": True, "end": 1000.0, "items": [item("f1")]}}
    uses = [[1000.0 + after, "use", "f1", "inv-a"]]
    canon = fold.Canon(store.memory)

    got, contradicted = fold.credit(turns, uses, canon)

    assert got == ({("e1", "f1")} if used else set())
    assert contradicted == set()


def test_the_row_covers_the_seven_days_up_to_the_run(store):
    store.findings("f1", "f2")
    store.hook(turn("old", 7 * DAY + 10, [item("f1")]), turn("new", 7 * DAY - 10, [item("f2")]))
    store.recent_turn()

    _, row = run(store)

    assert (row["injected_items"], row["turns"]) == (1, 2)


def test_would_suppress_lists_often_injected_never_used_ids(store, monkeypatch):
    ids = ["f-plain", "f-19", "f-late", "f-used", "f-human", "f-owner", "f-ledger", "f-coord"]
    store.findings("f-plain", "f-19", "f-late", "f-used")
    store.finding("f-human", metadata={"evidence_provenance_tier": "human_authored"})
    store.finding("f-owner", tags=["owner-decision"])
    store.finding("f-ledger", tags=["approval-ledger"])
    store.finding("f-coord", inv="bma360-coordination")
    for n in range(20):
        shown = [item(fid, tier="") for fid in ids if not (fid == "f-19" and n == 19)]
        store.hook(turn(f"e{n}", 10 * DAY + n * 60, shown))
    store.use(cited(DAY, ["f-late"]),           # 9 days after the last injection: too late
              cited(6 * DAY, ["f-used"]))       # 4 days after it
    store.recent_turn()

    _, row = run(store)

    listed = [json.loads(line) for line in
              (store.instr / "would_suppress.jsonl").read_text("utf-8").splitlines()]
    assert listed == [{"id": "f-late", "inv": "inv-a", "injections": 20},
                      {"id": "f-plain", "inv": "inv-a", "injections": 20}]
    assert row["would_suppress"] == 2

    monkeypatch.setenv("HOOK_NEVER_SUPPRESS_INVESTIGATIONS", "some-other")
    _, row = run(store)
    assert row["would_suppress"] == 3           # f-coord is no longer exempt


# ── leaks ─────────────────────────────────────────────────────────────────────

LEAKS_NONE = {"injected_retracted": 0, "injected_superseded": 0, "text_match": 0}


@pytest.mark.parametrize("kind, revoke", [
    ("injected_retracted", lambda s: s.retract("f1", DAY)),
    ("injected_superseded", lambda s: s.resolve("f1", "superseded", DAY)),
])
def test_an_injection_is_a_leak_only_after_the_revocation(store, kind, revoke):
    store.finding("f1")
    revoke(store)
    store.hook(turn("before", 2 * DAY, [item("f1")]))
    store.recent_turn()
    client = FakeLoci()

    _, row = run(store, client)

    assert row["leaks"] == LEAKS_NONE
    assert client.stored == []

    store.hook(turn("after", 12 * HOUR, [item("f1")]))
    _, row = run(store, client)

    assert row["leaks"] == {**LEAKS_NONE, kind: 1}
    assert client.tags == ["metric-leaks"]


@pytest.mark.parametrize("history", [
    lambda s: s.resolve("f1", "wontfix", 3 * DAY),
    lambda s: (s.retract("f1", 4 * DAY), s.retract("f1", 3 * DAY, active=False)),
    lambda s: (s.resolve("f1", "superseded", 4 * DAY), s.resolve("f1", "open", 3 * DAY)),
])
def test_a_wontfix_restored_or_reopened_finding_is_no_leak(store, history):
    store.finding("f1")
    history(store)
    store.hook(turn("e1", DAY, [item("f1")]))

    _, row = run(store)

    assert row["leaks"] == LEAKS_NONE
    assert row["use_eligible_items"] == 1


def test_a_finding_stored_superseded_and_a_subagent_injection_leak(store):
    store.finding("f1", resolution="superseded")
    store.hook(turn("e1", DAY, [item("f1")], observer=False, host="SubagentStart"))

    _, row = run(store)

    assert row["leaks"] == {**LEAKS_NONE, "injected_superseded": 1}
    assert row["injected_items"] == 0


def test_idless_rows_are_matched_by_text_as_of_the_injection(store):
    store.finding("f1", text="The Loader reads   two files")
    store.finding("live", text="the loader reads two files")
    store.retract("f1", DAY)
    hashed = revocation_list.text_hash("The Loader reads   two files")
    idless = item("", c="mnemosyne", th=hashed, tier="")
    point_id = item("9b1f-mnemosyne-point", c="mnemosyne", th=hashed, tier="")
    with_live_id = item("live", th=hashed)
    store.hook(turn("before", 2 * DAY, [idless]),
               turn("after", HOUR, [idless, point_id, with_live_id]))

    _, row = run(store)

    assert row["leaks"] == {**LEAKS_NONE, "text_match": 2}
    assert row["injected_no_finding_id"] == 3


# ── thresholds ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ended, no_end, not_reached, tags", [
    (18, 1, 1, []),                             # 2 of 20: at 10 %
    (17, 2, 1, ["metric-hook_no_end"]),         # 3 of 20
])
def test_lost_hook_turns_over_ten_percent(store, ended, no_end, not_reached, tags):
    store.hook(*[turn(f"ok{n}", HOUR, outcome="no_match") for n in range(ended)],
               *[turn(f"lost{n}", HOUR, took=None) for n in range(no_end)],
               *[unreachable(HOUR + n) for n in range(not_reached)])
    client = FakeLoci()

    _, row = run(store, client)

    assert (row["turns"], row["hook_no_end"], row["hook_unreachable"]) == (20, no_end, not_reached)
    assert client.tags == tags


@pytest.mark.parametrize("ago, took, turns, no_end", [
    (HOUR, 120, 2, 0),
    (HOUR, 121, 2, 1),
    (119, None, 1, 0),                          # still running: not counted yet
    (121, None, 2, 1),
])
def test_a_turn_is_lost_after_120_seconds_without_an_end(store, ago, took, turns, no_end):
    store.recent_turn()
    store.hook(turn("e1", ago, took=took))

    _, row = run(store)

    assert (row["turns"], row["hook_no_end"]) == (turns, no_end)


def test_unavailable_and_dropped_counts(store):
    dropped = {"retracted": 1, "superseded": 2, "text_match": 3, "source": {"litellm": 4}}
    store.hook(turn("e1", HOUR, outcome="unavailable", dropped=dropped),
               turn("e2", HOUR, outcome="no_match", dropped=dropped))

    _, row = run(store)

    assert row["hook_unavailable"] == 1
    assert row["dropped"] == {"retracted": 2, "superseded": 4, "text_match": 6,
                              "source": {"litellm": 8}}


@pytest.mark.parametrize("ok, stale, missing, tags", [
    (19, 1, 0, []),                             # 5 %
    (18, 1, 1, ["metric-revocation_list"]),
])
def test_stale_or_missing_revocation_lists_over_five_percent(store, ok, stale, missing, tags):
    states = ["ok"] * ok + ["stale"] * stale + ["missing"] * missing
    store.hook(*[turn(f"e{n}", HOUR, outcome="no_match", listed=s) for n, s in enumerate(states)])
    client = FakeLoci()

    _, row = run(store, client)

    assert row["revocation_list"] == {"ok": ok, "stale": stale, "missing": missing}
    assert client.tags == tags


def _weekly(store: Store, *weeks) -> None:
    _append(store.weekly, [{"schema": 2, "week": week, "use_rate": rate, "fold_ts": iso(7 * DAY)}
                           for week, rate in weeks])


def _injections(store: Store, items: int, used: int) -> None:
    ids = [f"f{n}" for n in range(items)]
    for start in range(0, items, 15):
        store.hook(turn(f"e{start}", DAY, [item(i) for i in ids[start:start + 15]]))
    store.use(cited(HOUR, ids[:used]))


# The median of the four latest earlier weeks is 0.1. W47 is too old, the first W51 row is
# replaced by the later one and W52 is the running week.
FOUR_WEEKS = (("2026-W47", 0.9), ("2026-W48", 0.02), ("2026-W49", 0.1), ("2026-W50", 0.9),
              ("2026-W51", 0.9), ("2026-W51", 0.1), ("2026-W52", 0.9))


@pytest.mark.parametrize("items, used, weeks, tags", [
    (300, 15, FOUR_WEEKS, []),                              # 0.05, half the median
    (300, 14, FOUR_WEEKS, ["metric-use_rate"]),
    (299, 0, FOUR_WEEKS, []),                               # too few items to judge
    (300, 0, FOUR_WEEKS[2:], []),                           # only three earlier weeks
])
def test_use_rate_below_half_the_previous_median(store, items, used, weeks, tags):
    _weekly(store, *weeks)
    _injections(store, items, used)
    client = FakeLoci()

    _, row = run(store, client)

    assert (row["injected_items"], row["used_items"]) == (items, used)
    assert client.tags == tags


@pytest.mark.parametrize("last, tags", [(9, []), (8, ["metric-search_probe"])])
def test_search_rows_without_ids_over_ten_percent(store, last, tags):
    store.recent_turn()
    client = FakeLoci(summaries=[{"rows": 10, "identified": 9, "defaulted": 1, "unknown": 1}] * 19
                      + [{"rows": 10, "identified": last, "defaulted": 2}])

    _, row = run(store, client)

    assert row["search_probe"] == {"rows": 200, "identified": 171 + last, "defaulted": 21}
    assert client.searched == list(fold.SEARCH_QUERIES)
    assert len(set(client.searched)) == 20
    assert client.tags == tags


def test_search_probe_is_null_while_the_server_has_no_provenance_summary(store):
    store.recent_turn()
    client = FakeLoci()

    code, row = run(store, client)

    assert (code, row["search_probe"], row["errors"]) == (0, None, {})
    assert client.searched == [fold.SEARCH_QUERIES[0]]
    assert client.stored == []


def _pool_logs(store: Store, calls: int, ok: int) -> None:
    decisions = [{"decision_id": f"d{n}", "role": "guardian", "shadow_status": "no_selector"}
                 for n in range(calls)]
    outcomes = [{"decision_id": f"d{n}", "model": "small:1b", "ok": n < ok, "latency_ms": 5}
                for n in range(calls)]
    _append(store.instr / "model_pool_shadow.jsonl", decisions)
    _append(store.instr / "model_pool_outcomes.jsonl", outcomes)


@pytest.mark.parametrize("calls, ok, rate, tags", [
    (200, 180, 0.9, []),
    (200, 179, 0.895, ["metric-pool"]),
    (199, 100, 0.503, []),
])
def test_a_pool_arm_under_90_percent_ok(store, calls, ok, rate, tags):
    store.recent_turn()
    _pool_logs(store, calls, ok)
    client = FakeLoci()

    _, row = run(store, client)

    assert row["pool"] == {"decisions": calls, "outcomes": calls,
                           "arms": {"guardian/small:1b": {"calls": calls, "ok_rate": rate}}}
    assert client.tags == tags


DEPLOY_ARGS = ["--deploy-repo", "R", "--deploy-server", "S", "--deploy-settings", "T",
               "--deploy-hooks-dir", "H", "--deploy-wrapper", "W", "--deploy-ingest", "I",
               "--deploy-cli-bridge", "C"]


def _manifest(behind: int, wrapper_matches: bool = True) -> list[dict]:
    row = lambda component, matches=True, behind_main=0: {  # noqa: E731
        "component": component, "matches_main": matches, "behind_main": behind_main}
    return [row("server", False, behind), row("hook:pre_llm_grounding.py"),
            row("wrapper", wrapper_matches), row("artex_ingest", False, 99),
            row("cli_bridge", False, 99)]


@pytest.mark.parametrize("behind, wrapper_matches, matching, tags", [
    (20, True, 2, []),
    (21, True, 2, ["metric-deploy"]),
    (0, False, 1, ["metric-deploy"]),
])
def test_deploy_drift(store, monkeypatch, behind, wrapper_matches, matching, tags):
    asked = []
    monkeypatch.setattr(fold, "deploy_rows",
                        lambda ns: asked.append(vars(ns)) or _manifest(behind, wrapper_matches))
    store.recent_turn()
    client = FakeLoci()

    _, row = run(store, client, *DEPLOY_ARGS)

    assert asked == [{"ref": "origin/main", "repo": "R", "server": "S", "settings": "T",
                      "hooks_dir": "H", "wrapper": "W", "ingest": "I", "cli_bridge": "C"}]
    assert row["deploy"] == {"behind_main": behind, "hooks_matching": matching, "hooks_total": 2}
    assert client.tags == tags


def test_deploy_is_null_unless_every_path_is_given(store, monkeypatch):
    asked = []
    monkeypatch.setattr(fold, "deploy_rows", lambda ns: asked.append(ns) or _manifest(99))
    store.recent_turn()

    _, row = run(store, None, *DEPLOY_ARGS[:-2])

    assert (row["deploy"], row["errors"], asked) == (None, {}, [])


def _git(where: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-C", str(where), "-c", "user.name=t", "-c",
                    "user.email=t@example.invalid", "-c", "core.autocrlf=false", *args],
                   check=True, capture_output=True, env=env, timeout=60)


def test_deploy_section_reads_the_real_manifest(store, tmp_path):
    repo, installed = tmp_path / "repo", tmp_path / "installed"
    (repo / "scripts" / "hooks").mkdir(parents=True)
    installed.mkdir()
    for name in ("pre_llm_grounding.py", "run_hook_windows.py"):
        (repo / "scripts" / "hooks" / name).write_bytes(b"VALUE = 1\n")
        (installed / name).write_bytes(b"VALUE = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [
        {"command": "python run_hook.py pre_llm_grounding.py"}]}]}}), encoding="utf-8")
    args = ["--deploy-ref", "HEAD", "--deploy-repo", str(repo), "--deploy-server", str(repo),
            "--deploy-settings", str(settings), "--deploy-hooks-dir", str(installed),
            "--deploy-wrapper", str(installed / "run_hook_windows.py"),
            "--deploy-ingest", str(repo), "--deploy-cli-bridge", str(repo)]
    store.recent_turn()

    _, row = run(store, None, *args)
    assert (row["deploy"], row["errors"]) == (
        {"behind_main": 0, "hooks_matching": 2, "hooks_total": 2}, {})

    (installed / "pre_llm_grounding.py").write_bytes(b"VALUE = 2\n")
    _, row = run(store, None, *args)
    assert row["deploy"] == {"behind_main": 0, "hooks_matching": 1, "hooks_total": 2}

    _, row = run(store, None, "--deploy-ref", "no-such-ref", *args[2:])
    assert (row["deploy"], row["errors"]) == (None, {"deploy": "SystemExit"})


def test_reflection_and_neuromodulation_are_read_from_their_files(store):
    store.recent_turn()
    _, row = run(store)
    assert (row["reflection"], row["slow_neuromod"]) == (None, None)

    counts = {"open": 3, "regressed": 1, "verified_quiet": 2, "unobserved": 0}
    (store.instr / "reflection_signatures.json").write_text(
        json.dumps({"counts": counts, "signatures": {}}), encoding="utf-8")
    state_dir = store.memory / "_slow_neuromodulation"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(
        json.dumps({"routing_tone": 0.25, "events_seen": 7}), encoding="utf-8")

    _, row = run(store)
    assert row["reflection"] == counts
    assert row["slow_neuromod"] == {"routing_tone": 0.25, "events_seen": 7}


# ── gaps ──────────────────────────────────────────────────────────────────────

def _five_percent_missing(store: Store) -> None:
    store.hook(turn("e1", HOUR, outcome="no_match", listed="missing"))


def test_a_gap_is_counts_only_and_not_opened_twice(store):
    _five_percent_missing(store)
    client = FakeLoci()

    _, first = run(store, client)
    _, second = run(store, client)

    assert (first["gaps_opened"], second["gaps_opened"]) == (["revocation_list"], [])
    assert client.stored == [{
        "investigation_id": "loci-loop-gaps", "finding_type": "gap",
        "text": "[loop metric revocation_list, 2026-W52] ok 0, stale 0, missing 1, "
                "turn_end_rows 1. Resolve with finding_resolve once the cause is fixed.",
        "source": "memory_use_fold", "confidence": "high", "tags": "metric-revocation_list",
        "code_refs": [], "evidence_provenance_tier": "model_asserted",
        "metadata": {"kind": "loop_metric", "metric": "revocation_list", "week": "2026-W52",
                     "counts": {"ok": 0, "stale": 0, "missing": 1, "turn_end_rows": 1}},
    }]
    assert client.calls[-3:] == [("search", fold.SEARCH_QUERIES[0]),
                                 ("start", "loci-loop-gaps", "Loci loop gaps"),
                                 ("export", "loci-loop-gaps")]


def test_a_resolved_gap_is_opened_again(store):
    _five_percent_missing(store)
    client = FakeLoci()
    run(store, client)
    client.updates.append({"record_type": "resolution", "finding_id": "gap-0",
                           "resolution": "fixed", "ts": iso(0)})

    _, row = run(store, client)

    assert row["gaps_opened"] == ["revocation_list"]
    assert client.tags == ["metric-revocation_list"] * 2


def test_six_breaches_open_five_and_the_sixth_next_run(store, monkeypatch):
    monkeypatch.setattr(fold, "deploy_rows", lambda ns: _manifest(21))
    store.finding("f1")
    store.retract("f1", DAY)
    store.hook(turn("e1", HOUR, [item("f1")], listed="missing"), unreachable(HOUR))
    _pool_logs(store, 200, 100)
    summaries = [{"rows": 10, "identified": 0, "defaulted": 0}] * 40
    client = FakeLoci(summaries=summaries)

    _, first = run(store, client, *DEPLOY_ARGS)
    _, second = run(store, client, *DEPLOY_ARGS)

    assert first["gaps_opened"] == [
        "leaks", "revocation_list", "hook_no_end", "search_probe", "deploy"]
    assert second["gaps_opened"] == ["pool"]
    assert len(client.stored) == 6


def test_a_gap_that_cannot_be_stored_is_reported_and_the_row_kept(store, capsys):
    _five_percent_missing(store)

    code, row = run(store, FakeLoci(fail_store=True))

    assert code == 1
    assert (row["gaps_opened"], row["errors"]) == (
        [], {"gaps": "loci investigation_store: ConnectError"})
    assert "gaps not stored" in capsys.readouterr().err


def test_gaps_round_trip_through_the_real_server_tools(tmp_path, monkeypatch):
    """The real HTTP client, the real tool schemas and the real store. Replaced: the transport,
    the two indexes and the search (which needs an embedding model)."""
    import server

    live = tmp_path / "live" / "memory-sessions"
    live.mkdir(parents=True)
    monkeypatch.setattr(server, "MEMORY_DIR", live)
    monkeypatch.setattr(server, "_qdrant_upsert", lambda *a, **k: True)
    monkeypatch.setattr(server, "_mnemo_remember", lambda *a, **k: True)
    config = tmp_path / "claude.json"
    config.write_text(json.dumps({"mcpServers": {"loci": {"url": "http://127.0.0.1:1/mcp"}}}),
                      encoding="utf-8")

    asked = []

    @asynccontextmanager
    async def in_process(url, headers, timeout_s):
        async def call_tool(tool, args):
            asked.append(tool)
            if tool == "investigation_search":
                content = [SimpleNamespace(text='{"results": []}')]
            else:
                out = await server.mcp.call_tool(tool, args)
                content = out[0] if isinstance(out, tuple) else out
            return SimpleNamespace(content=content, isError=False)

        yield SimpleNamespace(call_tool=call_tool)

    client = fold.FoldClient(config, session_factory=in_process)
    watched = Store(tmp_path / "watched")
    _five_percent_missing(watched)

    _, first = run(watched, client)
    _, second = run(watched, client)

    gaps = [json.loads(line) for line in
            (live / "loci-loop-gaps" / "findings.jsonl").read_text("utf-8").splitlines()]
    assert (first["gaps_opened"], second["gaps_opened"]) == (["revocation_list"], [])
    assert (first["errors"], first["search_probe"]) == ({}, None)
    assert [(g["type"], g["tags"],
             g["evidence_provenance_tier"], g["source"]) for g in gaps] == [
        ("gap", ["metric-revocation_list"], "model_asserted", "memory_use_fold")]

    assert asked == ["investigation_search", "investigation_start", "investigation_export",
                     "investigation_store",
                     "investigation_search", "investigation_start", "investigation_export"]

    server.finding_resolve("loci-loop-gaps", gaps[0]["id"], "fixed")
    _, third = run(watched, client)
    assert third["gaps_opened"] == ["revocation_list"]


# ── no usable log ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("make_log, state", [
    (lambda s: s.log.write_text("", encoding="utf-8"), "no_injection_rows"),
    (lambda s: None, "log_missing"),
])
def test_an_empty_or_absent_log_exits_2_and_never_reports_a_use_rate(store, capsys, make_log, state):
    make_log(store)
    client = FakeLoci()

    code, row = run(store, client)

    assert code == 2
    assert (row["state"], row["use_rate"], row["rows_read"]) == (state, None, 0)
    assert json.loads(capsys.readouterr().out) == {
        "log_path": str(store.log), "rows_read": 0, "state": state}
    assert client.tags == ["metric-state"]


@pytest.mark.parametrize("ago, code, state, rate", [
    (47 * HOUR, 0, "ok", 0.0),
    (48 * HOUR + 1, 0, "ok", 0.0),              # its turn_end is exactly 48 h old
    (48 * HOUR + 2, 2, "no_injection_rows", None),
    (49 * HOUR, 2, "no_injection_rows", None),
])
def test_no_turn_end_in_48_hours(store, ago, code, state, rate):
    store.finding("f1")
    store.hook(turn("e1", ago, [item("f1")]))

    got, row = run(store)

    assert (got, row["state"], row["use_rate"], row["injected_items"]) == (code, state, rate, 1)


def test_memory_dir_comes_from_the_environment_and_never_from_home(store, monkeypatch, capsys):
    store.recent_turn()
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(store.memory))
    assert fold.main([], client=FakeLoci(), now=NOW) == 0
    assert len(store.rows()) == 1

    monkeypatch.delenv("LOCI_MEMORY_DIR")
    assert fold.main([], client=FakeLoci(), now=NOW) == 2
    assert "give --memory-dir" in capsys.readouterr().err
    assert len(store.rows()) == 1


def test_an_unlistable_memory_dir_writes_nothing(tmp_path, capsys):
    client = FakeLoci()

    code = fold.main(["--memory-dir", str(tmp_path / "absent")], client=client, now=NOW)

    assert (code, client.calls) == (2, [])
    assert "cannot list memory dir" in capsys.readouterr().err
    assert not (tmp_path / "instrumentation").exists()


# ── rotation and state ────────────────────────────────────────────────────────

def test_rotation_between_two_runs_loses_no_counts(store):
    store.findings("f1", "f2")
    store.hook(turn("e1", 2 * DAY, [item("f1")]))
    store.use(cited(DAY, ["f1"]))
    _, first = run(store)

    store.log.unlink()                          # rotated past the last kept generation
    store.uses.unlink()
    store.hook(turn("e2", HOUR, [item("f2")]))
    _, second = run(store)

    assert (first["injected_items"], first["used_items"]) == (1, 1)
    assert (second["injected_items"], second["used_items"], second["rows_read"]) == (2, 1, 2)


def test_every_rotated_generation_is_read_once(store):
    store.findings("f1", "f2", "f3", "f4")
    for generation, fid in ((4, "f1"), (2, "f2"), (1, "f3")):
        _append(store.instr / f"memory_use_hook.jsonl.{generation}",
                turn(fid, generation * DAY, [item(fid)]))
    store.hook(turn("f4", HOUR, [item("f4")]))
    _append(store.instr / "memory_use.jsonl.1", [cited(HOUR / 2, ["f1", "f2"])])
    (store.instr / "memory_use_hook.jsonl.lock").write_text("not a row\n", encoding="utf-8")

    _, first = run(store)
    _, again = run(store)

    for row in (first, again):
        assert (row["rows_read"], row["injected_items"], row["used_items"]) == (8, 4, 2)


def test_state_drops_rows_after_35_days(store):
    store.hook(turn("old", 36 * DAY), turn("kept", 34 * DAY), unreachable(36 * DAY))
    store.recent_turn()
    store.use(cited(36 * DAY, ["a"]), cited(34 * DAY, ["b"]))

    run(store)

    state = json.loads((store.instr / "memory_use_state.json").read_text("utf-8"))
    assert sorted(state["turns"]) == ["kept", "recent"]
    assert state["unreachable"] == {}
    assert [use[2] for use in state["uses"]] == ["b"]


def test_a_broken_state_file_is_moved_aside_not_overwritten(store):
    broken = store.instr / "memory_use_state.json"
    broken.write_text("{half", encoding="utf-8")
    store.recent_turn()

    code, row = run(store)

    assert (code, row["turns"]) == (0, 1)
    aside = store.instr / f"memory_use_state.json.corrupt-{int(NOW.timestamp())}"
    assert aside.read_text("utf-8") == "{half"


# ── staleness, by a second process ────────────────────────────────────────────

@pytest.mark.parametrize("ages, stale", [
    ([47 * HOUR], False),
    ([48 * HOUR], False),
    ([48 * HOUR + 1], True),
    ([200 * HOUR, 47 * HOUR], False),           # the newest row counts
    ([49 * HOUR], True),
    ([], True),                                 # never reported
])
def test_check_fold_fires_after_48_hours(store, ages, stale):
    _append(store.weekly, [{"schema": 2, "fold_ts": iso(age)} for age in ages])
    client = FakeLoci()

    result = fold.check_fold(store.memory, client, now=NOW)

    assert result == {"fold_stale": stale, "gap_opened": stale}
    assert client.tags == (["metric-fold-stale"] if stale else [])
    if not stale:
        assert client.calls == []
    assert fold.check_fold(store.memory, client, now=NOW) == {"fold_stale": stale, "gap_opened": False}
    assert len(client.stored) == int(stale)


def _checked_cli(store, monkeypatch, age: float, client: FakeLoci, *flags: str):
    made = []
    monkeypatch.setattr(fold, "make_client", lambda *a: made.append(a) or client)
    monkeypatch.setitem(sys.modules, "memory_use_fold", fold)
    store.finding("f1")
    store.retract("f1", HOUR)
    stamp = (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()
    _append(store.weekly, [{"schema": 2, "fold_ts": stamp}])
    code = build_cli.main(["--memory-dir", str(store.memory), *flags])
    listed = json.loads((store.instr / "revoked.json").read_text("utf-8"))["ids"]
    return code, listed, made


@pytest.mark.parametrize("age, tags", [(49 * HOUR, ["metric-fold-stale"]), (47 * HOUR, [])])
def test_build_revocation_list_check_fold(store, monkeypatch, age, tags):
    client = FakeLoci()

    code, listed, _ = _checked_cli(store, monkeypatch, age, client, "--check-fold")

    assert (code, listed, client.tags) == (0, {"f1": "r"}, tags)


def test_build_revocation_list_without_the_flag_checks_nothing(store, monkeypatch):
    code, listed, made = _checked_cli(store, monkeypatch, 49 * HOUR, FakeLoci())

    assert (code, listed, made) == (0, {"f1": "r"}, [])


def test_build_revocation_list_reports_a_gap_it_could_not_store(store, monkeypatch, capsys):
    code, listed, _ = _checked_cli(
        store, monkeypatch, 49 * HOUR, FakeLoci(fail_store=True), "--check-fold")

    assert (code, listed) == (1, {"f1": "r"})
    assert "fold staleness not checked: LociError" in capsys.readouterr().err


# ── the revocation probe ──────────────────────────────────────────────────────

STUB_HOOK = """
import json, os
from pathlib import Path

PLAN = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
SEEN = Path(__file__).with_suffix(".seen")

def _embed(text):
    with SEEN.open("a", encoding="utf-8") as f:
        f.write(json.dumps([text, os.environ.get("LOCI_MEMORY_DIR")]) + "\\n")
    return PLAN.get("vector", [0.1])

def search_filtered(vector):
    return list(PLAN["hits"]), PLAN.get("failed", 0)

def drop_revoked(hits):
    return [h for h in hits if h.get("point_id") not in PLAN.get("drops", [])], "ok"
"""


def _stub_hook(tmp_path: Path, **plan) -> Path:
    path = tmp_path / "stub_hook.py"
    path.write_text(STUB_HOOK, encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(plan), encoding="utf-8")
    return path


def _embedded(path: Path) -> list:
    seen = path.with_suffix(".seen")
    lines = [json.loads(line) for line in seen.read_text("utf-8").splitlines()]
    seen.unlink()
    return lines


def _hit(point_id: str, collection: str = "loci_memory", content: str = "x") -> dict:
    return {"collection": collection, "point_id": point_id, "content": content, "payload": {}}


@pytest.mark.parametrize("hits, drops, leaked", [
    ([_hit("gone"), _hit("live")], [], 1),
    ([_hit("live")], [], 0),
    ([_hit("gone")], ["gone"], 0),                              # the hook's own drop removed it
    ([_hit("m-1", "mnemosyne", "  Gone   TEXT ")], [], 1),      # id-less, matched by text
    ([_hit("m-1", "mnemosyne", "live text")], [], 0),
    ([{**_hit("uuid"), "payload": {"finding_id": "old"}}], [], 1),
])
def test_probe_counts_a_returned_revoked_candidate(store, tmp_path, hits, drops, leaked):
    store.finding("gone", text="gone text")
    store.finding("old", text="old text")
    store.finding("live", text="live text")
    store.retract("gone", DAY)
    store.resolve("old", "superseded", DAY)
    store.recent_turn()
    hook = _stub_hook(tmp_path, hits=hits, drops=drops)
    client = FakeLoci()

    code, row = run(store, client, "--hook-path", str(hook))

    assert code == 0
    assert row["revocation_probe"] == {"sampled": 2, "probed": 2, "leaked": leaked}
    assert client.tags == (["metric-revocation_probe"] if leaked else [])
    assert _embedded(hook) == [["gone text", str(store.memory)], ["old text", str(store.memory)]]


def test_probe_samples_20_retracted_and_20_superseded_by_iso_week(store, tmp_path):
    for n in range(25):
        store.finding(f"r{n:02d}")
        store.retract(f"r{n:02d}", DAY)
    for n in range(22):
        store.finding(f"s{n:02d}")
        store.resolve(f"s{n:02d}", "superseded", DAY)
    store.recent_turn()
    hook = _stub_hook(tmp_path, hits=[])
    asked = []
    for now in (NOW, NOW + timedelta(hours=1), NOW + timedelta(days=2)):   # W52, W52, W53
        _, row = run(store, None, "--hook-path", str(hook), now=now)
        assert row["revocation_probe"] == {"sampled": 40, "probed": 40, "leaked": 0}
        asked.append([text.split()[-1] for text, _ in _embedded(hook)])

    assert [fid[0] for fid in asked[0]] == ["r"] * 20 + ["s"] * 20
    assert len(set(asked[0])) == 40
    assert asked[1] == asked[0]
    assert asked[2] != asked[0]


@pytest.mark.parametrize("plan", [{"hits": [], "failed": 1}, {"hits": [], "vector": None}])
def test_a_probe_that_could_not_search_is_unmeasured_not_zero(store, tmp_path, plan):
    store.finding("gone")
    store.retract("gone", DAY)
    store.recent_turn()

    code, row = run(store, None, "--hook-path", str(_stub_hook(tmp_path, **plan)))

    assert code == 1
    assert row["revocation_probe"] == {"sampled": 1, "probed": 0, "leaked": None}


def test_a_hook_that_cannot_be_loaded_is_an_error(store, tmp_path):
    store.recent_turn()

    code, row = run(store, None, "--hook-path", str(tmp_path / "absent.py"))

    assert (code, row["revocation_probe"]) == (1, None)
    assert row["errors"] == {"revocation_probe": "FileNotFoundError"}


class _Backends(BaseHTTPRequestHandler):
    """An embeddings endpoint and a Qdrant that returns one superseded point, unflagged."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if self.path.endswith("/embeddings"):
            reply = {"data": [{"embedding": [0.1, 0.2]}]}
        elif self.path == "/collections/loci_memory/points/search":
            reply = {"result": [{"id": "old", "score": 0.9,
                                 "payload": {"text": "old text", "investigation_id": "inv-a"}}]}
        else:
            reply = {"result": []}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def backends(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Backends)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    empty = tmp_path / "empty"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("QDRANT_URL", url)
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    monkeypatch.delenv("MNEMOSYNE_EMBEDDING_API_URL", raising=False)
    monkeypatch.delenv("LOCI_HOOK_WSL_HOME", raising=False)
    monkeypatch.delenv("GROUNDING_EXTRA_COLLECTIONS", raising=False)
    monkeypatch.setenv("LOCI_ENV_FILE", str(empty))
    monkeypatch.setenv("LOCI_CONFIG", str(empty))
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("listed, leaked", [(True, 0), (False, 1)])
def test_probe_runs_the_installed_hooks_search_and_drop(store, backends, tmp_path, listed, leaked):
    store.finding("old", text="old text")
    store.resolve("old", "superseded", DAY)
    store.recent_turn()
    installed = tmp_path / "hooks"
    installed.mkdir()
    for name in ("pre_llm_grounding.py", "revocation.py", "legacy_env.py", "log_lock.py"):
        shutil.copy(REPO / "scripts" / "hooks" / name, installed / name)
    if listed:
        revocation_list.write(store.memory)
    before = dict(os.environ)

    _, row = run(store, None, "--hook-path", str(installed / "pre_llm_grounding.py"))

    assert row["revocation_probe"] == {"sampled": 1, "probed": 1, "leaked": leaked}
    assert dict(os.environ) == before
    assert not (installed / "__pycache__").exists()
    assert [name for name, module in list(sys.modules.items())
            if str(getattr(module, "__file__", "") or "").startswith(str(installed))
            and name != "_fold_installed_hook"] == []
    searches = {path: body for path, body in backends.requests if path.endswith("/points/search")}
    assert sorted(searches) == ["/collections/loci_memory/points/search",
                                "/collections/loci_sessions/points/search",
                                "/collections/mnemosyne/points/search"]
    assert {"key": "resolution", "match": {"value": "superseded"}} in (
        searches["/collections/loci_memory/points/search"]["filter"]["must_not"])


def test_the_hook_gets_the_wrappers_environment(store, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".loci").mkdir(parents=True)
    (home / ".loci" / "backends.toml").write_text(
        "[hooks]\nwsl_home = 'wsl'\n[hooks.env]\nHOOK_RECALL_MIN_SCORE = 0.25\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HOOK_RECALL_MIN_SCORE", raising=False)
    monkeypatch.delenv("LOCI_HOOK_WSL_HOME", raising=False)
    hook = tmp_path / "env_hook.py"
    hook.write_text("import os\nSCORE = os.environ.get('HOOK_RECALL_MIN_SCORE')\n"
                    "PROFILE = os.environ['USERPROFILE']\n", encoding="utf-8")

    with fold.installed_hook(hook, store.memory) as module:
        assert (module.SCORE, module.PROFILE) == ("0.25", str(home))
    assert "HOOK_RECALL_MIN_SCORE" not in os.environ


def test_default_client_searches_through_investigation_search(monkeypatch):
    calls = []
    monkeypatch.setattr(fold.FoldClient, "_call",
                        lambda self, tool, args: calls.append((tool, args)) or {"results": []})

    assert fold.make_client(None).search("a query") == {"results": []}
    assert calls == [("investigation_search", {"query": "a query", "limit": 10})]


def test_the_cli_runs_from_a_fresh_interpreter(store):
    """The script's own sys.path: no conftest to find mcp/ and mlops/ for it."""
    store.recent_turn()
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "memory_use_fold.py"),
         "--memory-dir", str(store.memory), "--claude-config", str(store.memory / "absent.json")],
        capture_output=True, text=True, timeout=120)

    out = json.loads(done.stdout)
    assert (out["rows_read"], Path(out["log_path"])) == (2, store.log)
    row = store.rows()[-1]
    assert row["errors"]["search_probe"] == "LociError"
    assert row["pool"] == {"decisions": 0, "outcomes": 0, "arms": {}}


# ── referenced items (finding tags) ───────────────────────────────────────────

def referenced(ago: float, event_id: str, fid: str) -> dict:
    return {"event": "referenced", "session": "s" * 16, "id": fid, "event_id": event_id,
            "where": "assistant_text", "ts": iso(ago)}


def tagged_turn(event_id: str, ago: float, items=()) -> list[dict]:
    rows = turn(event_id, ago, items)
    rows[-1]["block_format"] = 2
    return rows


def test_referenced_items_are_counted_apart_from_use(store):
    store.findings("f1", "f2", "f3")
    store.hook(tagged_turn("e1", 2 * DAY, [item("f1"), item("f2"), item("f3")]))
    store.use(cited(DAY, ["f1"]))
    _, before = run(store)
    assert (before["referenced_items"], before["used_items"], before["use_rate"]) == (
        0, 1, round(1 / 3, 6))

    store.hook(referenced(DAY, "e1", "f2"), referenced(DAY, "e1", "f2"),
               referenced(DAY, "e1", "f3"),
               referenced(DAY, "e1", "not-injected"), referenced(DAY, "no-such-turn", "f1"))
    _, after = run(store)
    assert after["referenced_items"] == 2
    assert (after["used_items"], after["use_eligible_items"], after["use_rate"]) == (
        1, 3, round(1 / 3, 6))
    assert after["use_rate_by_tier"] == before["use_rate_by_tier"]


def test_referenced_items_is_null_while_no_turn_showed_a_tag(store):
    store.findings("f1")
    store.hook(turn("e1", DAY, [item("f1")]), referenced(HOUR, "e1", "f1"))
    _, row = run(store)
    assert row["referenced_items"] is None


def test_a_referenced_revoked_item_is_not_counted(store):
    store.findings("f1", "f2")
    store.hook(tagged_turn("e1", 2 * DAY, [item("f1"), item("f2")]),
               referenced(DAY, "e1", "f1"), referenced(DAY, "e1", "f2"))
    store.retract("f1", HOUR)
    _, row = run(store)
    assert row["referenced_items"] == 1


def test_references_survive_log_rotation_and_old_state_files_load(store):
    store.findings("f1")
    store.hook(tagged_turn("e1", DAY, [item("f1")]), referenced(HOUR, "e1", "f1"))
    state = store.instr / "memory_use_state.json"
    state.write_text(json.dumps({"schema": 1, "turns": {}, "unreachable": {}, "uses": []}))
    _, first = run(store)
    store.log.unlink()
    store.recent_turn()
    _, second = run(store)
    assert (first["referenced_items"], second["referenced_items"]) == (1, 1)
    assert not list(store.instr.glob("memory_use_state.json.corrupt-*"))


# ── use prior ─────────────────────────────────────────────────────────────────

HOOK_PATH = REPO / "scripts" / "hooks" / "pre_llm_grounding.py"
TODAY = 12 * HOUR       # NOW is noon: anything older than this was before today


def _prior(store: Store) -> dict:
    return json.loads((store.instr / "use_prior.json").read_text("utf-8"))


def test_the_prior_counts_only_events_before_today(store):
    store.findings("f1", "f2", "f3")
    store.retract("f3", HOUR)
    store.hook(turn("e1", 3 * DAY, [item("f1"), item("f2"), item("f3"), item("", th="ab")]),
               turn("e2", 2 * DAY, [item("f1")]),
               turn("e3", 2 * DAY, [item("f2")], observer=False, host="SubagentStart"),
               turn("e4", TODAY - HOUR, [item("f1"), item("f2")]))
    store.use(cited(2 * DAY - HOUR, ["f1"]),     # credits e2, before today
              cited(HOUR, ["f2"]))               # credits e4, today
    run(store)
    assert _prior(store) == {
        "schema": 1, "fitted_ts": NOW.isoformat(), "cutoff_ts": "2026-12-26T00:00:00+00:00",
        "ids": {"f1": {"uses": 1, "injections": 2}, "f2": {"uses": 0, "injections": 1}}}

    run(store, now=NOW + timedelta(days=1))
    assert _prior(store)["ids"] == {"f1": {"uses": 1, "injections": 3},
                                    "f2": {"uses": 1, "injections": 2}}


def test_without_injection_rows_the_last_prior_is_left_to_age(store):
    (store.instr / "use_prior.json").write_text("kept", encoding="utf-8")
    code, _ = run(store)
    assert (code, (store.instr / "use_prior.json").read_text("utf-8")) == (2, "kept")
    store.recent_turn()
    run(store)
    assert _prior(store)["ids"] == {}


def test_the_hook_reads_the_prior_the_fold_wrote(store, monkeypatch):
    store.findings("f1")
    store.hook(turn("e1", 2 * DAY, [item("f1")]))
    store.use(cited(DAY, ["f1"]))
    store.recent_turn()
    # The events, fold and hook must share the fixture clock.
    run(store, now=NOW)
    fitted = _prior(store)["ids"]
    with fold.installed_hook(HOOK_PATH, store.memory) as hook:
        monkeypatch.setattr(hook, "time", SimpleNamespace(time=NOW.timestamp))
        priors, status = hook._load_use_prior()
    assert fitted == {"f1": {"uses": 1, "injections": 1}}
    assert status == "ok"
    assert priors == {fid: (v["uses"], v["injections"]) for fid, v in fitted.items()}


# ── ranker A/B ────────────────────────────────────────────────────────────────

TEST_NAME = "session-label permutation, one-sided"


def session_turn(name: str, arm: str, items: int, *, ago: float = 2 * DAY,
                 variant: str = "v3+phero", prior: str = "") -> list[dict]:
    """One experiment turn of session ``name``: ``items`` findings ``<name>-<n>``."""
    rows = turn(f"e-{name}", ago, [item(f"{name}-{n}") for n in range(items)])
    for row in rows:
        row["session"] = name
    rows[-1].update(arm=arm, ranker=variant if arm == "B" else "v3", variant=variant, arm_p=0.5)
    if prior:
        rows[-1]["prior"] = prior
    return rows


def experiment(store: Store, used_a: list, used_b: list, *, per_session: int = 100,
               ago: float = 2 * DAY, **over) -> None:
    """One session per entry, with that many of its items cited a day after injection."""
    store.recent_turn()
    for arm, used in (("A", used_a), ("B", used_b)):
        for i, count in enumerate(used):
            name = f"{arm}{i}"
            store.hook(session_turn(name, arm, per_session, ago=ago, **over))
            if count:
                store.use(cited(ago - DAY, [f"{name}-{n}" for n in range(count)]))


def _verdicts(store: Store) -> list[dict]:
    path = store.instr / "ab_verdicts.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _four(ab: dict) -> tuple:
    return ab["used_a"], ab["items_a"], ab["used_b"], ab["items_b"]


def test_more_use_in_b_passes_and_the_four_counts_are_printed(store, capsys):
    experiment(store, [5] * 11, [15] * 11)
    code, row = run(store)
    ab = row["ab"]
    assert code == 0
    assert ab == {
        "variant": "v3+phero", "state": "pass", "test": TEST_NAME,
        "used_a": 55, "items_a": 1100, "contradicted_a": 0, "sessions_a": 11,
        "used_b": 165, "items_b": 1100, "contradicted_b": 0, "sessions_b": 11,
        "leaks": 0, "diff": 0.1, "p": 1 / 10001, "shuffles": 10000, "seed": 20261226,
        "judged_ts": NOW.isoformat()}
    assert _verdicts(store) == [ab]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["ab"] == ab


def test_less_use_in_b_fails(store):
    experiment(store, [15] * 11, [5] * 11)
    ab = run(store)[1]["ab"]
    assert (ab["state"], ab["diff"], ab["p"]) == ("fail", -0.1, 1 / 10001)


# Enumerating all C(22,11) labelings of the first two gives p = 0.2615.
@pytest.mark.parametrize("used_a,used_b,diff,p", [
    ([4, 8, 12, 6, 10, 14, 5, 9, 13, 7, 11], [5, 9, 13, 7, 11, 15, 6, 10, 14, 8, 12],
     0.01, 2595 / 10001),
    ([5, 9, 13, 7, 11, 15, 6, 10, 14, 8, 12], [4, 8, 12, 6, 10, 14, 5, 9, 13, 7, 11],
     -0.01, 2510 / 10001),
    ([10] * 11, [10] * 11, 0.0, 1.0),
])
def test_a_difference_within_the_noise_is_no_difference(store, used_a, used_b, diff, p):
    experiment(store, used_a, used_b)
    ab = run(store)[1]["ab"]
    assert (ab["state"], ab["diff"], ab["p"]) == ("no_difference", diff, p)


def test_the_labels_move_with_whole_sessions_not_items(store):
    """Every use is in one session of B: shuffling items would call that a sure win."""
    experiment(store, [0] * 11, [100] + [0] * 10)
    ab = run(store)[1]["ab"]
    assert _four(ab) == (0, 1100, 100, 1100)
    assert (ab["state"], ab["p"]) == ("no_difference", 4987 / 10001)     # exactly 0.5


@pytest.mark.parametrize("last,state", [(99, "collecting"), (100, "pass")])
def test_no_verdict_until_each_arm_has_1100_items(store, last, state):
    experiment(store, [5] * 11, [15] * 10)
    store.hook(session_turn("B10", "B", last))
    store.use(cited(DAY, [f"B10-{n}" for n in range(15)]))
    ab = run(store)[1]["ab"]
    assert (ab["state"], _four(ab), ab["test"]) == (state, (55, 1100, 165, 1000 + last), TEST_NAME)
    assert ("p" in ab, "diff" in ab) == (state == "pass", state == "pass")
    assert _verdicts(store) == ([ab] if state == "pass" else [])


def test_the_verdict_is_taken_once(store):
    experiment(store, [5] * 11, [15] * 11)
    first = run(store)[1]["ab"]
    # Enough further uses in arm A to reverse the difference.
    for i in range(11):
        store.use(cited(HOUR, [f"A{i}-{n}" for n in range(5, 90)]))
    second = run(store, now=NOW + timedelta(hours=2))[1]["ab"]
    assert second == first and first["state"] == "pass"
    assert _verdicts(store) == [first]


@pytest.mark.parametrize("in_a,in_b,state", [(0, 1, "no_difference"), (1, 1, "pass")])
def test_a_pass_needs_the_contradicted_rate_in_b_not_above_a(store, in_a, in_b, state):
    experiment(store, [5] * 11, [15] * 11)
    store.use(answer_check(DAY, contradiction=[f"A0-{n}" for n in range(50, 50 + in_a)]
                           + [f"B0-{n}" for n in range(50, 50 + in_b)]))
    ab = run(store)[1]["ab"]
    assert (ab["contradicted_a"], ab["contradicted_b"], ab["state"]) == (in_a, in_b, state)


def test_a_leak_stops_a_pass(store):
    experiment(store, [5] * 11, [15] * 11)
    store.finding("B0-99")
    store.retract("B0-99", 3 * DAY)          # before it was injected
    ab = run(store)[1]["ab"]
    assert (ab["leaks"], ab["items_b"], ab["state"]) == (1, 1099, "collecting")
    store.hook(session_turn("B11", "B", 1))
    ab = run(store)[1]["ab"]
    assert (ab["leaks"], ab["items_b"], ab["state"]) == (1, 1100, "no_difference")


@pytest.mark.parametrize("prior,items_b", [("ok", 110), ("stale", 100), ("missing", 100)])
def test_turns_without_a_prior_are_left_out(store, prior, items_b):
    experiment(store, [1], [2], variant="v3+use_prior", prior="ok")
    store.hook(session_turn("B9", "B", 10, variant="v3+use_prior", prior=prior))
    ab = run(store)[1]["ab"]
    assert (ab["items_a"], ab["items_b"]) == (100, items_b)


def test_subagent_and_unassigned_turns_are_not_in_the_experiment(store):
    experiment(store, [1], [2])
    subagent = session_turn("B8", "B", 10)
    subagent[-1].update(observer=False)
    store.hook(subagent, turn("plain", DAY, [item("x1")]))
    ab = run(store)[1]["ab"]
    assert _four(ab) == (1, 100, 2, 100)


def test_an_experiment_being_collected_outlives_the_35_days(store):
    experiment(store, [5] * 11, [15] * 10, ago=34 * DAY)
    assert run(store)[1]["ab"]["state"] == "collecting"
    # 20 days later the first turns are 54 days old; a recent one keeps the experiment alive.
    later = NOW + timedelta(days=20)
    store.hook(session_turn("A11", "A", 1, ago=-19 * DAY))
    run(store, now=later)
    store.log.unlink()
    store.uses.unlink()
    store.hook(session_turn("B10", "B", 100, ago=-21 * DAY))
    ab = run(store, now=NOW + timedelta(days=22))[1]["ab"]
    assert (ab["state"], _four(ab)) == ("pass", (55, 1101, 150, 1100))


def test_a_judged_or_abandoned_experiment_is_pruned(store):
    experiment(store, [5] * 11, [15] * 11, ago=34 * DAY)
    assert run(store)[1]["ab"]["state"] == "pass"
    store.hook(turn("plain", -19 * DAY, outcome="no_match"))
    _, row = run(store, now=NOW + timedelta(days=20))
    state = json.loads((store.instr / "memory_use_state.json").read_text("utf-8"))
    assert (list(state["turns"]), state["uses"]) == (["recent", "plain"], [])
    assert row["ab"] == {"variant": "", "state": "none"}


def test_no_experiment_rows_report_none_and_stdout_is_unchanged(store, capsys):
    store.recent_turn()
    _, row = run(store)
    assert row["ab"] == {"variant": "", "state": "none"}
    assert sorted(json.loads(capsys.readouterr().out.splitlines()[-1])) == [
        "log_path", "rows_read", "state"]
    assert _verdicts(store) == []


def test_the_real_hooks_arm_rows_are_what_the_fold_counts(store, monkeypatch):
    """One turn per arm through the installed hook, then the fold over its log."""
    monkeypatch.setenv("HOOK_AB_VARIANT", "v3+phero")
    monkeypatch.setenv("HOOK_PHERO_EPSILON", "0")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.invalid:6333")
    monkeypatch.setenv("TMPDIR", str(store.instr.parent))
    monkeypatch.setattr("tempfile.tempdir", str(store.instr.parent))
    with fold.installed_hook(HOOK_PATH, store.memory) as hook:
        monkeypatch.setattr(hook, "_embed", lambda text: [0.1])
        monkeypatch.setattr(hook, "_load_rules_summary", lambda: "")
        monkeypatch.setattr(hook, "_pheromone_deposit", lambda *a, **k: None)
        monkeypatch.setattr(hook, "_search_collection", lambda collection, *a, **k: [
            {"collection": collection, "point_id": "f1", "score": 0.9, "importance": 0.9,
             "fused": 0.81, "content": "the loader reads two files", "payload": {}}
        ] if collection == "loci_memory" else [])
        for session in ("s-1", "s-3"):
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({
                "hook_event_name": "UserPromptSubmit", "prompt": "loader",
                "session_id": session})))
            hook.main()
    ab = run(store, now=datetime.now(timezone.utc))[1]["ab"]
    assert (ab["variant"], ab["state"], _four(ab), ab["sessions_a"], ab["sessions_b"]) == (
        "v3+phero", "collecting", (0, 1, 0, 1), 1, 1)
