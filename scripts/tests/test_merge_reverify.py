"""merge_reverify: after a merge, queue re-verification for findings that cite the changed files.

The poller's only write is a coordination-queue item in the finding's own
investigation (plus its high-water-mark file). These tests run it against a tmp
corpus and a recording fake of the `gh` CLI, and read the real manifest it wrote.
"""
import importlib.util
import json
import math
import pathlib
import re
from datetime import datetime, timezone

import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("merge_reverify", _SCRIPTS / "merge_reverify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _load()

REPO = "acme/widget"
SHA_7 = "a" * 40
SHA_8 = "b" * 40

PATCH_SERVER = "@@ -10,5 +10,7 @@ def f():\n ctx\n-old\n+new\n+new2\n@@ -40 +42,2 @@\n-x\n+y\n+z"


class FakeGh:
    """Records every gh call and answers from canned PR data."""

    def __init__(self, prs, files):
        self.prs = prs          # list of pr-list rows
        self.files = files      # {pr number: [file rows]}
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        if args[:2] == ["pr", "list"]:
            return json.dumps(self.prs)
        if args[0] == "api":
            number = int(args[-1].split("/pulls/")[1].split("/")[0])
            return "\n".join(json.dumps(r) for r in self.files[number]) + "\n"
        raise AssertionError(f"unexpected gh call {args}")


def _pr(number, sha, merged_at, title="t"):
    return {"number": number, "title": title, "mergedAt": merged_at, "mergeCommit": {"oid": sha}}


def _file(path, status="modified", previous=None, patch=None):
    row = {"filename": path, "status": status}
    if previous:
        row["previous_filename"] = previous
    if patch is not None:
        row["patch"] = patch
    return row


def _corpus(root, spec, retracted=None):
    """spec: {investigation: [finding rows]}; retracted: {investigation: [ids]}."""
    for inv, rows in spec.items():
        d = root / inv
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"id": inv, "title": inv}), encoding="utf-8")
        with open(d / "findings.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"investigation_id": inv, **r}) + "\n")
    for inv, ids in (retracted or {}).items():
        with open(root / inv / "retractions.jsonl", "w", encoding="utf-8") as fh:
            for fid in ids:
                fh.write(json.dumps({"finding_id": fid, "active": True, "ts": "2026-12-01T00:00:00Z"}) + "\n")
    return root


def _queue(root, inv):
    manifest = json.loads((root / inv / "manifest.json").read_text(encoding="utf-8"))
    return (manifest.get("coordination") or {}).get("items") or []


NOW = datetime(2026, 12, 13, 0, 0, 0, tzinfo=timezone.utc)


def _run(root, gh, dry_run=False, scopes=None, state=None, initial_days=7, now=NOW, **kw):
    return mr.run(
        memory_dir=root,
        state_path=state or (root / "_reverify" / "state.json"),
        scopes=scopes or {REPO: ["loci-*"]},
        gh=gh,
        dry_run=dry_run,
        initial_days=initial_days,
        now=now,
        **kw,
    )


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def base(tmp_path):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [
            {"id": "f-cited", "text": "the bug is in mcp/server.py:12 where f() drops it", "tier": "warm"},
            {"id": "f-uncited", "text": "the reranker docs in docs/RERANK.md are wrong", "tier": "warm"},
            {"id": "f-bare", "text": "server.py is huge", "tier": "warm"},
        ],
    })
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z", "fix server")],
                {7: [_file("mcp/server.py", patch=PATCH_SERVER)]})
    return root, gh


def test_cited_changed_file_queues_one_reverify_item(base):
    root, gh = base
    report = _run(root, gh)
    items = _queue(root, "loci-a")
    assert [i["id"] for i in items] == ["reverify:f-cited:aaaaaaaaaaaa"]
    item = items[0]
    assert item["scope_kind"] == "finding_reverify"
    assert item["scope_targets"] == ["f-cited"]
    assert item["state"] == "queued"
    assert json.loads(item["notes"]) == {
        "kind": "merge_reverify",
        "action": "re-verify this finding against the merged code; do not demote or retract on this item alone",
        "finding_id": "f-cited",
        "investigation_id": "loci-a",
        "priority": "normal",
        "merges": [{
            "repo": REPO,
            "pr": 7,
            "pr_title": "fix server",
            "merge_sha": SHA_7,
            "merged_at": "2026-12-10T10:00:00Z",
            "low_priority": False,
            "files": [{
                "path": "mcp/server.py",
                "previous_path": None,
                "status": "modified",
                "cited_as": "mcp/server.py",
                "cited_lines": [12],
                "cited_lines_in_changed_hunks": [12],
                "changed_old_ranges": [[10, 14], [40, 40]],
                "changed_new_ranges": [[10, 16], [42, 43]],
                "recent_merges_touching": 1,
            }],
        }],
    }
    assert report["repos"][REPO]["queued"] == 1
    assert report["repos"][REPO]["already_queued"] == 0
    assert report["status"] == "ok"


def test_uncited_and_basename_only_findings_are_not_queued(base):
    # Twin of the test above, same fixture: only the exact path citation matches.
    root, gh = base
    _run(root, gh)
    targets = [i["scope_targets"][0] for i in _queue(root, "loci-a")]
    assert "f-uncited" not in targets
    assert "f-bare" not in targets
    assert targets == ["f-cited"]


def test_rerun_never_duplicates(base, tmp_path):
    root, gh = base
    first = _run(root, gh)
    # A fresh state file makes the second run see PR 7 again.
    second = _run(root, gh, state=tmp_path / "other-state.json")
    assert [i["id"] for i in _queue(root, "loci-a")] == ["reverify:f-cited:aaaaaaaaaaaa"]
    assert (first["repos"][REPO]["queued"], first["repos"][REPO]["already_queued"]) == (1, 0)
    assert (second["repos"][REPO]["queued"], second["repos"][REPO]["already_queued"]) == (0, 1)


def test_cold_and_retracted_findings_are_not_queued(tmp_path):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [
            {"id": "f-warm", "text": "see mcp/server.py", "tier": "warm"},
            {"id": "f-cold", "text": "see mcp/server.py", "tier": "cold"},
            {"id": "f-retracted", "text": "see mcp/server.py", "tier": "hot"},
            # Last row wins: this one was demoted after it was written.
            {"id": "f-later-cold", "text": "see mcp/server.py", "tier": "warm"},
            {"id": "f-later-cold", "text": "see mcp/server.py", "tier": "cold"},
        ],
    }, retracted={"loci-a": ["f-retracted"]})
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    report = _run(root, gh)
    assert [i["scope_targets"][0] for i in _queue(root, "loci-a")] == ["f-warm"]
    assert report["skipped_cold"] == 2
    assert report["skipped_retracted"] == 1


def test_finding_demoted_after_the_snapshot_is_not_queued(tmp_path, monkeypatch):
    # The state is re-read under the investigation lock at enqueue time.
    root = _corpus(tmp_path / "mem", {"loci-a": [
        {"id": "f-1", "text": "see mcp/server.py", "tier": "warm"},
        {"id": "f-2", "text": "see mcp/server.py", "tier": "warm"},
    ]})
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    real_index = mr.build_citation_index

    def index_then_demote(*a, **k):
        out = real_index(*a, **k)
        with open(root / "loci-a" / "findings.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "f-2", "text": "see mcp/server.py", "tier": "cold"}) + "\n")
        return out

    monkeypatch.setattr(mr, "build_citation_index", index_then_demote)
    report = _run(root, gh)
    assert [i["scope_targets"][0] for i in _queue(root, "loci-a")] == ["f-1"]
    assert report["repos"][REPO]["skipped_now_cold"] == 1


def test_renamed_file_matches_findings_citing_the_old_path(tmp_path):
    root = _corpus(tmp_path / "mem", {"loci-a": [
        {"id": "f-old", "text": "logic lives in mcp/old_name.py:3", "tier": "warm"},
        {"id": "f-other", "text": "logic lives in mcp/unrelated.py", "tier": "warm"},
    ]})
    gh = FakeGh([_pr(9, SHA_8, "2026-12-11T10:00:00Z")],
                {9: [_file("mcp/new_name.py", status="renamed", previous="mcp/old_name.py")]})
    _run(root, gh)
    items = _queue(root, "loci-a")
    assert [i["scope_targets"][0] for i in items] == ["f-old"]
    files = json.loads(items[0]["notes"])["merges"][0]["files"]
    assert files == [{
        "path": "mcp/new_name.py",
        "previous_path": "mcp/old_name.py",
        "status": "renamed",
        "cited_as": "mcp/old_name.py",
        "cited_lines": [3],
        "cited_lines_in_changed_hunks": [],
        "changed_old_ranges": [],
        "changed_new_ranges": [],
        "recent_merges_touching": 1,
    }]


def test_code_refs_field_is_a_citation(tmp_path):
    root = _corpus(tmp_path / "mem", {"loci-a": [
        {"id": "f-ref", "text": "no path in the text", "tier": "warm",
         "code_refs": [{"path": "mcp/server.py", "hash": "0" * 64}]},
        {"id": "f-noref", "text": "no path in the text", "tier": "warm"},
    ]})
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    _run(root, gh)
    assert [i["scope_targets"][0] for i in _queue(root, "loci-a")] == ["f-ref"]


def test_findings_outside_the_repo_scope_are_not_queued(tmp_path):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [{"id": "f-in", "text": "see mcp/server.py", "tier": "warm"}],
        "other-project": [{"id": "f-out", "text": "see mcp/server.py", "tier": "warm"}],
    })
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    _run(root, gh)
    assert [i["scope_targets"][0] for i in _queue(root, "loci-a")] == ["f-in"]
    assert _queue(root, "other-project") == []


def test_each_repo_queues_only_its_own_investigations(tmp_path):
    # Both investigations cite the same generic path; each repo's merge reaches only its scope.
    root = _corpus(tmp_path / "mem", {
        "loci-a": [{"id": "f-loci", "text": "see scripts/build.py", "tier": "warm"}],
        "other-project": [{"id": "f-other", "text": "see scripts/build.py", "tier": "warm"}],
    })
    by_repo = {
        REPO: FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("scripts/build.py")]}),
        "acme/other": FakeGh([_pr(3, SHA_8, "2026-12-10T11:00:00Z")], {3: [_file("scripts/build.py")]}),
    }

    def gh(args):
        repo = args[args.index("--repo") + 1] if "--repo" in args else args[-1].split("/pulls/")[0][len("repos/"):]
        return by_repo[repo](args)

    _run(root, gh, scopes={REPO: ["loci-*"], "acme/other": ["other-*"]})
    assert [i["id"] for i in _queue(root, "loci-a")] == ["reverify:f-loci:aaaaaaaaaaaa"]
    assert [i["id"] for i in _queue(root, "other-project")] == ["reverify:f-other:bbbbbbbbbbbb"]


def test_dry_run_writes_nothing_and_reports_what_it_would_queue(base):
    root, gh = base
    before = _snapshot(root)
    report = _run(root, gh, dry_run=True)
    assert _snapshot(root) == before
    assert not (root / "_reverify").exists()
    assert report["dry_run"] is True
    assert report["repos"][REPO]["would_queue"] == [{
        "investigation_id": "loci-a", "finding_id": "f-cited", "pr": 7,
        "action": "create", "low_priority": False, "files": ["mcp/server.py"],
    }]
    assert report["repos"][REPO]["queued"] == 0


def test_dry_run_reports_items_already_queued(base, tmp_path):
    root, gh = base
    _run(root, gh)
    report = _run(root, gh, dry_run=True, state=tmp_path / "fresh.json")
    assert report["repos"][REPO]["would_queue"] == []
    assert report["repos"][REPO]["already_queued"] == 1


def test_high_water_mark_advances_only_on_a_real_run(base):
    root, _ = base
    state = root / "_reverify" / "state.json"
    gh = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z"), _pr(6, "c" * 40, "2026-12-09T10:00:00Z")],
                {7: [_file("mcp/server.py")], 6: [_file("README.md")]})
    _run(root, gh, dry_run=True)
    assert not state.exists()
    _run(root, gh)
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["repos"][REPO] == {"merged_at": "2026-12-10T10:00:00Z", "pr": 7, "merge_sha": SHA_7}

    # Next run searches from the day before the mark (date-only search, other
    # time zones) and drops what the wider search returns at or before the mark.
    gh2 = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z"), _pr(8, SHA_8, "2026-12-12T10:00:00Z")],
                 {8: [_file("docs/RERANK.md")]})
    report = _run(root, gh2)
    list_call = [c for c in gh2.calls if c[:2] == ["pr", "list"]][0]
    assert list_call[list_call.index("--search") + 1] == "merged:>=2026-12-09"
    assert [c for c in gh2.calls if c[0] == "api"] == [
        ["api", "--paginate", "--jq", ".[] | {filename, previous_filename, status, patch}",
         f"repos/{REPO}/pulls/8/files?per_page=100"]]
    assert report["repos"][REPO]["prs_scanned"] == 1
    assert json.loads(state.read_text(encoding="utf-8"))["repos"][REPO]["pr"] == 8
    assert sorted(i["scope_targets"][0] for i in _queue(root, "loci-a")) == ["f-cited", "f-uncited"]


def test_gh_failure_degrades_and_keeps_the_mark(base):
    root, _ = base
    state = root / "_reverify" / "state.json"

    def broken_gh(args):
        raise mr.GhError("gh: HTTP 502")

    report = _run(root, broken_gh)
    assert report["status"] == "degraded"
    assert report["repos"][REPO]["error"] == "gh: HTTP 502"
    assert not state.exists()
    assert _queue(root, "loci-a") == []


def _set_state(root, inv, item_id, state):
    path = root / inv / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for item in manifest["coordination"]["items"]:
        if item["id"] == item_id:
            item["state"] = state
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _two_merges():
    return FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z"), _pr(8, SHA_8, "2026-12-11T10:00:00Z")],
                  {7: [_file("mcp/server.py")], 8: [_file("mcp/server.py")]})


def test_two_merges_on_a_cited_file_coalesce_into_one_open_item(base):
    root, _ = base
    report = _run(root, _two_merges())
    items = _queue(root, "loci-a")
    assert [i["id"] for i in items] == ["reverify:f-cited:aaaaaaaaaaaa"]
    assert [(m["pr"], m["merge_sha"]) for m in json.loads(items[0]["notes"])["merges"]] == [
        (7, SHA_7), (8, SHA_8)]
    assert (report["repos"][REPO]["queued"], report["repos"][REPO]["appended"]) == (1, 1)


def test_dry_run_plans_the_same_coalescing(base):
    root, _ = base
    report = _run(root, _two_merges(), dry_run=True)
    assert [(w["pr"], w["action"]) for w in report["repos"][REPO]["would_queue"]] == [
        (7, "create"), (8, "append")]


@pytest.mark.parametrize("final_state", ["done", "cancelled", "blocked"])
def test_a_completed_item_lets_the_next_merge_open_a_new_one(base, final_state):
    root, _ = base
    one = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    _run(root, one)
    _set_state(root, "loci-a", "reverify:f-cited:aaaaaaaaaaaa", final_state)
    _run(root, _two_merges())
    items = _queue(root, "loci-a")
    assert [(i["id"], i["state"]) for i in items] == [
        ("reverify:f-cited:aaaaaaaaaaaa", final_state), ("reverify:f-cited:bbbbbbbbbbbb", "queued")]
    assert [m["pr"] for m in json.loads(items[0]["notes"])["merges"]] == [7]
    assert [m["pr"] for m in json.loads(items[1]["notes"])["merges"]] == [8]


def test_a_claimed_item_is_still_open_and_takes_the_next_merge(base):
    # Twin of the completed case: claimed-but-not-complete is appended to.
    root, _ = base
    one = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    _run(root, one)
    _set_state(root, "loci-a", "reverify:f-cited:aaaaaaaaaaaa", "claimed")
    _run(root, _two_merges())
    items = _queue(root, "loci-a")
    assert [(i["id"], i["state"]) for i in items] == [("reverify:f-cited:aaaaaaaaaaaa", "claimed")]
    assert [m["pr"] for m in json.loads(items[0]["notes"])["merges"]] == [7, 8]


def test_rerun_after_coalescing_changes_nothing(base, tmp_path):
    root, _ = base
    _run(root, _two_merges())
    before = (root / "loci-a" / "manifest.json").read_bytes()
    report = _run(root, _two_merges(), state=tmp_path / "fresh.json")
    assert (root / "loci-a" / "manifest.json").read_bytes() == before
    rep = report["repos"][REPO]
    assert (rep["queued"], rep["appended"], rep["already_queued"]) == (0, 0, 2)


def test_first_run_only_considers_merges_in_the_initial_window(base):
    root, _ = base
    gh = FakeGh([_pr(5, "c" * 40, "2026-12-03T10:00:00Z"), _pr(7, SHA_7, "2026-12-10T10:00:00Z")],
                {5: [_file("mcp/server.py")], 7: [_file("mcp/server.py")]})
    report = _run(root, gh, initial_days=7)
    list_call = [c for c in gh.calls if c[:2] == ["pr", "list"]][0]
    assert list_call[list_call.index("--search") + 1] == "merged:>=2026-12-05"
    assert report["repos"][REPO]["prs_scanned"] == 1
    items = _queue(root, "loci-a")
    assert [m["pr"] for m in json.loads(items[0]["notes"])["merges"]] == [7]
    saved = json.loads((root / "_reverify" / "state.json").read_text(encoding="utf-8"))
    assert saved["repos"][REPO] == {"merged_at": "2026-12-10T10:00:00Z", "pr": 7, "merge_sha": SHA_7}


def test_zero_initial_days_queues_nothing_and_starts_the_mark_now(base):
    root, gh = base
    report = _run(root, gh, initial_days=0)
    assert _queue(root, "loci-a") == []
    assert report["repos"][REPO]["prs_scanned"] == 0
    saved = json.loads((root / "_reverify" / "state.json").read_text(encoding="utf-8"))
    # The mark starts at now minus the settle time, not now: a merge the search
    # index has not caught up with yet is picked up next run.
    assert saved["repos"][REPO] == {"merged_at": "2026-12-12T23:55:00Z", "pr": 0, "merge_sha": ""}
    # Positive twin: a merge after the mark is queued on the next run.
    later = FakeGh([_pr(9, SHA_8, "2026-12-14T10:00:00Z")], {9: [_file("mcp/server.py")]})
    _run(root, later, now=datetime(2026, 12, 15, tzinfo=timezone.utc))
    assert [i["id"] for i in _queue(root, "loci-a")] == ["reverify:f-cited:bbbbbbbbbbbb"]


def test_churned_files_mark_items_low_priority_but_still_queue(tmp_path):
    root = _corpus(tmp_path / "mem", {"loci-a": [
        {"id": "f-churn", "text": "see ci/manifest.toml", "tier": "warm"},
        {"id": "f-normal", "text": "see mcp/server.py", "tier": "warm"},
        {"id": "f-both", "text": "see ci/manifest.toml and mcp/server.py", "tier": "warm"},
    ]})
    shas = {n: str(n) * 40 for n in range(1, 6)}
    prs = [_pr(n, shas[n], f"2026-12-{n + 5:02d}T10:00:00Z") for n in range(1, 6)]
    files = {n: [_file("ci/manifest.toml")] for n in range(1, 5)}
    files[5] = [_file("ci/manifest.toml"), _file("mcp/server.py")]
    report = _run(root, FakeGh(prs, files), churn_days=14, churn_threshold=3)

    notes = {i["scope_targets"][0]: json.loads(i["notes"]) for i in _queue(root, "loci-a")}
    assert notes["f-churn"]["priority"] == "low"
    assert [m["low_priority"] for m in notes["f-churn"]["merges"]] == [True] * 5
    assert notes["f-churn"]["merges"][0]["files"][0]["recent_merges_touching"] == 5
    assert notes["f-normal"]["priority"] == "normal"
    assert [m["low_priority"] for m in notes["f-normal"]["merges"]] == [False]
    # One non-churned cited file in the merge keeps it normal.
    assert notes["f-both"]["priority"] == "normal"
    assert [m["low_priority"] for m in notes["f-both"]["merges"]] == [True, True, True, True, False]
    assert report["repos"][REPO]["low_priority"] == 9


def test_churn_threshold_is_strictly_more_than(tmp_path):
    root = _corpus(tmp_path / "mem", {"loci-a": [{"id": "f-churn", "text": "see ci/manifest.toml", "tier": "warm"}]})
    prs = [_pr(n, str(n) * 40, f"2026-12-{n + 5:02d}T10:00:00Z") for n in range(1, 4)]
    files = {n: [_file("ci/manifest.toml")] for n in range(1, 4)}
    _run(root, FakeGh(prs, files), churn_days=14, churn_threshold=3)
    notes = json.loads(_queue(root, "loci-a")[0]["notes"])
    assert notes["priority"] == "normal"
    assert notes["merges"][0]["files"][0]["recent_merges_touching"] == 3


def _by_repo(fakes):
    def gh(args):
        repo = args[args.index("--repo") + 1] if "--repo" in args else args[-1].split("/pulls/")[0][len("repos/"):]
        return fakes[repo](args)
    return gh


def test_churn_window_is_time_based_not_a_merge_count(tmp_path):
    # A busy repo: 30 merges in 12 days. ci/manifest.toml changed 4 times inside the
    # 14-day window (once more before it). A 20-merge window would see only 2 of them.
    root = _corpus(tmp_path / "mem", {"loci-a": [{"id": "f-ci", "text": "see ci/manifest.toml", "tier": "warm"}]})
    prs, files = [], {}
    for n in range(1, 31):
        day, hour = 1 + (n - 1) * 11 // 29, (n * 7) % 24
        prs.append(_pr(n, f"{n:040d}", f"2026-12-{day:02d}T{hour:02d}:00:00Z"))
        files[n] = [_file(f"src/m{n}.py")]
    for n in (1, 5, 10, 30):
        files[n].append(_file("ci/manifest.toml"))
    prs.append(_pr(99, "9" * 40, "2026-11-20T10:00:00Z"))
    files[99] = [_file("ci/manifest.toml")]
    gh = FakeGh(prs, files)
    _run(root, gh, churn_days=14, churn_threshold=3)
    churn_call = [c for c in gh.calls if c[:2] == ["pr", "list"]][1]
    assert churn_call[churn_call.index("--search") + 1] == "merged:>=2026-11-28"
    notes = json.loads(_queue(root, "loci-a")[0]["notes"])
    assert [m["pr"] for m in notes["merges"]] == [30]
    assert notes["merges"][0]["files"][0]["recent_merges_touching"] == 4
    assert notes["merges"][0]["low_priority"] is True
    assert notes["priority"] == "low"


QUIET = "acme/quiet"


@pytest.mark.parametrize("override, touching, low", [
    (None, 4, True),                       # default 14 days: all four changes count
    ({"churn_days": 3}, 2, False),         # per-repo 3 days: only 12-11 and 12-12
    ({"churn_threshold": 10}, 4, False),   # per-repo threshold
])
def test_churn_settings_can_be_overridden_per_repo(tmp_path, override, touching, low):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [{"id": "f-busy", "text": "see ci/manifest.toml", "tier": "warm"}],
        "quiet-a": [{"id": "f-quiet", "text": "see ci/manifest.toml", "tier": "warm"}],
    })
    dates = ["2026-12-05T10:00:00Z", "2026-12-08T10:00:00Z", "2026-12-11T10:00:00Z", "2026-12-12T10:00:00Z"]
    busy = FakeGh([_pr(n + 1, f"{n + 1:040d}", d) for n, d in enumerate(dates)],
                  {n + 1: [_file("ci/manifest.toml")] for n in range(4)})
    quiet = FakeGh([_pr(n + 11, f"{n + 11:040d}", d) for n, d in enumerate(dates)],
                   {n + 11: [_file("ci/manifest.toml")] for n in range(4)})
    quiet_cfg = ["quiet-*"] if override is None else {"investigations": ["quiet-*"], **override}
    _run(root, _by_repo({REPO: busy, QUIET: quiet}),
         scopes={REPO: ["loci-*"], QUIET: quiet_cfg}, churn_days=14, churn_threshold=3)
    q = json.loads(_queue(root, "quiet-a")[0]["notes"])
    assert [m["files"][0]["recent_merges_touching"] for m in q["merges"]][-1] == touching
    assert q["merges"][-1]["low_priority"] is low
    # The other repo keeps the defaults whatever the quiet repo overrides.
    b = json.loads(_queue(root, "loci-a")[0]["notes"])
    assert b["merges"][-1]["files"][0]["recent_merges_touching"] == 4
    assert b["merges"][-1]["low_priority"] is True


QUIET_INV = {"quiet-a": [{"id": "f-quiet", "text": "see mcp/server.py", "tier": "warm"}]}


def _two_repo_fixture(tmp_path):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [{"id": "f-loci", "text": "see mcp/server.py", "tier": "warm"}], **QUIET_INV})
    busy = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    quiet = FakeGh([_pr(3, SHA_8, "2026-12-10T11:00:00Z")], {3: [_file("mcp/server.py")]})
    return root, busy, quiet


@pytest.mark.parametrize("entry, message", [
    ({"investigations": ["quiet-*"], "churn_threshold": "abc"}, "churn_threshold must be a non-negative integer, got 'abc'"),
    ({"investigations": ["quiet-*"], "churn_threshold": 2.9}, "churn_threshold must be a non-negative integer, got 2.9"),
    ({"investigations": ["quiet-*"], "churn_threshold": -1}, "churn_threshold must be a non-negative integer, got -1"),
    ({"investigations": ["quiet-*"], "churn_threshold": True}, "churn_threshold must be a non-negative integer, got True"),
    ({"investigations": ["quiet-*"], "churn_days": 0}, "churn_days must be a finite number in (0, 3650], got 0"),
    ({"investigations": ["quiet-*"], "churn_days": -5}, "churn_days must be a finite number in (0, 3650], got -5"),
    ({"investigations": ["quiet-*"], "churn_days": 1e9}, "churn_days must be a finite number in (0, 3650], got 1000000000.0"),
    ({"investigations": ["quiet-*"], "churn_days": math.nan}, "churn_days must be a finite number in (0, 3650], got nan"),
    ({"investigations": ["quiet-*"], "churn_days": "14"}, "churn_days must be a finite number in (0, 3650], got '14'"),
    ({"churn_days": 3}, "investigations is required"),
    ({"investigations": []}, "investigations must be a non-empty list of strings"),
    ({"investigations": ["quiet-*"], "churn_day": 3}, "unknown keys: churn_day"),
    ([], "investigations must be a non-empty list of strings"),
    (["quiet-*", 3], "investigations must be a non-empty list of strings"),
    ("quiet-*", "a repo entry must be a list of investigation globs or an object, got 'quiet-*'"),
])
def test_a_bad_repo_entry_is_reported_for_that_repo_and_the_rest_run(tmp_path, entry, message):
    root, busy, quiet = _two_repo_fixture(tmp_path)
    state = root / "_reverify" / "state.json"
    quiet_mark = {"merged_at": "2026-12-01T00:00:00Z", "pr": 1, "merge_sha": "1" * 40}
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"version": 1, "repos": {QUIET: quiet_mark}, "churn_files": {}}), encoding="utf-8")
    report = _run(root, _by_repo({REPO: busy, QUIET: quiet}), scopes={REPO: ["loci-*"], QUIET: entry})
    assert report["status"] == "degraded"
    assert report["repos"][QUIET]["error"] == f"config: {message}"
    assert quiet.calls == []
    assert _queue(root, "quiet-a") == []
    # The good repo still ran.
    assert report["repos"][REPO].get("error") is None
    assert [i["id"] for i in _queue(root, "loci-a")] == ["reverify:f-loci:aaaaaaaaaaaa"]
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert sorted(saved["repos"]) == sorted([REPO, QUIET])
    assert saved["repos"][QUIET] == quiet_mark
    assert saved["repos"][REPO]["pr"] == 7


def test_override_values_at_the_edges_are_accepted(tmp_path):
    # Positive twin of the validation table: 0 threshold and a fractional window are valid.
    root, busy, quiet = _two_repo_fixture(tmp_path)
    entry = {"investigations": ["quiet-*"], "churn_days": 3.5, "churn_threshold": 0}
    report = _run(root, _by_repo({REPO: busy, QUIET: quiet}), scopes={REPO: ["loci-*"], QUIET: entry})
    assert report["status"] == "ok"
    notes = json.loads(_queue(root, "quiet-a")[0]["notes"])
    # 1 merge > threshold 0 -> churned.
    assert notes["merges"][0]["low_priority"] is True
    churn_call = [c for c in quiet.calls if c[:2] == ["pr", "list"]][1]
    assert churn_call[churn_call.index("--search") + 1] == "merged:>=2026-12-08"


@pytest.mark.parametrize("kwargs, message", [
    ({"churn_days": 0}, "churn_days must be a finite number in (0, 3650], got 0"),
    ({"churn_days": 1e9}, "churn_days must be a finite number in (0, 3650], got 1000000000.0"),
    ({"churn_threshold": 2.9}, "churn_threshold must be a non-negative integer, got 2.9"),
    ({"initial_days": -1}, "initial_days must be a finite number in [0, 3650], got -1"),
    ({"initial_days": math.inf}, "initial_days must be a finite number in [0, 3650], got inf"),
    ({"limit": 0}, "limit must be an integer in [1, 1000], got 0"),
    # GitHub search returns at most 1000 results: a larger limit would never see a full page.
    ({"limit": 1001}, "limit must be an integer in [1, 1000], got 1001"),
    ({"scopes": [REPO]}, "the config must be a JSON object of repo entries, got list"),
])
def test_run_rejects_invalid_global_settings(base, kwargs, message):
    root, gh = base
    with pytest.raises(mr.ConfigError, match=re.escape(message)):
        _run(root, gh, **kwargs)
    assert gh.calls == []


@pytest.mark.parametrize("argv, message", [
    (["--churn-days", "-5"], "churn_days must be a finite number in (0, 3650], got -5.0"),
    (["--churn-days", "1e9"], "churn_days must be a finite number in (0, 3650], got 1000000000.0"),
    (["--churn-threshold", "2.9"], "invalid int value: '2.9'"),
    (["--churn-threshold", "-1"], "churn_threshold must be a non-negative integer, got -1"),
    (["--initial-days", "nan"], "initial_days must be a finite number in [0, 3650], got nan"),
])
def test_cli_rejects_bad_values(argv, message, capsys):
    with pytest.raises(SystemExit, match="^2$"):
        mr.parse_args(argv)
    assert message in capsys.readouterr().err


def test_cli_rejects_a_limit_above_the_search_cap(capsys):
    with pytest.raises(SystemExit, match="^2$"):
        mr.parse_args(["--limit", "1500"])
    assert "limit must be an integer in [1, 1000], got 1500" in capsys.readouterr().err


def test_cli_accepts_the_search_cap_as_limit():
    assert mr.parse_args(["--limit", "1000"]).limit == 1000


def test_cli_accepts_edge_values():
    a = mr.parse_args(["--churn-days", "0.5", "--churn-threshold", "0", "--initial-days", "0", "--limit", "5"])
    assert (a.churn_days, a.churn_threshold, a.initial_days, a.limit) == (0.5, 0, 0.0, 5)


def test_merges_inside_the_settle_time_wait_for_the_next_run(base):
    root, _ = base
    state = root / "_reverify" / "state.json"
    gh = FakeGh([_pr(6, SHA_7, "2026-12-12T23:50:00Z"), _pr(7, SHA_8, "2026-12-12T23:58:00Z")],
                {6: [_file("mcp/server.py")], 7: [_file("mcp/server.py")]})
    report = _run(root, gh)
    assert report["repos"][REPO]["prs_scanned"] == 1
    assert json.loads(state.read_text(encoding="utf-8"))["repos"][REPO]["pr"] == 6
    item = _queue(root, "loci-a")[0]
    assert [m["pr"] for m in json.loads(item["notes"])["merges"]] == [6]
    # Ten minutes later PR 7 has settled and is recorded.
    _run(root, gh, now=datetime(2026, 12, 13, 0, 10, tzinfo=timezone.utc))
    item = _queue(root, "loci-a")[0]
    assert [m["pr"] for m in json.loads(item["notes"])["merges"]] == [6, 7]
    assert json.loads(state.read_text(encoding="utf-8"))["repos"][REPO]["pr"] == 7


def test_a_full_search_page_degrades_the_repo_and_keeps_the_mark(base):
    root, _ = base
    gh = FakeGh([_pr(6, "c" * 40, "2026-12-09T10:00:00Z"), _pr(7, SHA_7, "2026-12-10T10:00:00Z")],
                {6: [_file("README.md")], 7: [_file("mcp/server.py")]})
    report = _run(root, gh, limit=2)
    assert report["status"] == "degraded"
    assert report["repos"][REPO]["error"] == (
        "gh pr list returned 2 PRs, which is --limit; the list may be cut off")
    assert report["repos"][REPO]["prs_scanned"] == 0
    assert _queue(root, "loci-a") == []
    assert not (root / "_reverify" / "state.json").exists()


def test_a_search_below_the_limit_runs(base):
    # Twin: same PRs, limit one higher.
    root, _ = base
    gh = FakeGh([_pr(6, "c" * 40, "2026-12-09T10:00:00Z"), _pr(7, SHA_7, "2026-12-10T10:00:00Z")],
                {6: [_file("README.md")], 7: [_file("mcp/server.py")]})
    report = _run(root, gh, limit=3)
    assert report["status"] == "ok"
    assert report["repos"][REPO]["prs_scanned"] == 2
    assert [i["id"] for i in _queue(root, "loci-a")] == ["reverify:f-cited:aaaaaaaaaaaa"]


def test_window_edges_include_since_and_exclude_one_second_before(base):
    # now 2026-12-13T00:00:00Z, 7 days -> since 2026-12-06T00:00:00Z for both windows.
    root, _ = base
    gh = FakeGh([_pr(4, "4" * 40, "2026-12-05T23:59:59Z"), _pr(5, "5" * 40, "2026-12-06T00:00:00Z"),
                 _pr(6, "6" * 40, "2026-12-10T00:00:00Z")],
                {4: [_file("mcp/server.py")], 5: [_file("mcp/server.py")], 6: [_file("mcp/server.py")]})
    _run(root, gh, initial_days=7, churn_days=7)
    notes = json.loads(_queue(root, "loci-a")[0]["notes"])
    assert [m["pr"] for m in notes["merges"]] == [5, 6]
    assert notes["merges"][0]["files"][0]["recent_merges_touching"] == 2


def test_unknown_repo_and_non_object_config_exit_2(tmp_path, capsys):
    assert mr.main(["--repo", "acme/none", "--dry-run"]) == 2
    assert "unknown repo: acme/none" in capsys.readouterr().err
    cfg = tmp_path / "cfg.json"
    cfg.write_text("[1]", encoding="utf-8")
    assert mr.main(["--config", str(cfg), "--dry-run"]) == 2
    assert "the config must be a JSON object of repo entries, got list" in capsys.readouterr().err
    cfg.write_text("{not json", encoding="utf-8")
    assert mr.main(["--config", str(cfg), "--dry-run"]) == 2
    assert "the config is not valid JSON" in capsys.readouterr().err


def test_select_scopes_keeps_named_repos(tmp_path):
    # Twin: a known repo and a valid config file select cleanly.
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({REPO: ["loci-*"], QUIET: ["quiet-*"]}), encoding="utf-8")
    assert mr.select_scopes(str(cfg), [QUIET]) == {QUIET: ["quiet-*"]}
    assert mr.select_scopes(None, ["rjmendez/loci"]) == {"rjmendez/loci": ["loci-*"]}


def _unreadable_fixture(tmp_path):
    root = _corpus(tmp_path / "mem", {
        "loci-a": [{"id": "f-a", "text": "see mcp/server.py", "tier": "warm"}],
        "loci-b": [{"id": "f-b", "text": "see mcp/server.py", "tier": "warm"}],
        **QUIET_INV,
    })
    busy = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z")], {7: [_file("mcp/server.py")]})
    quiet = FakeGh([_pr(3, SHA_8, "2026-12-10T11:00:00Z")], {3: [_file("mcp/server.py")]})
    return root, busy, quiet


def test_an_unreadable_retraction_log_degrades_only_the_repos_covering_it(tmp_path):
    root, busy, quiet = _unreadable_fixture(tmp_path)
    (root / "loci-a" / "retractions.jsonl").mkdir()  # unreadable as a file
    report = _run(root, _by_repo({REPO: busy, QUIET: quiet}), scopes={REPO: ["loci-*"], QUIET: ["quiet-*"]})
    assert report["status"] == "degraded"
    assert report["retractions_unreadable"] == ["loci-a"]
    assert report["repos"][REPO]["error"] == "retraction log unreadable in: loci-a"
    # loci-a's findings are not queued (their state is unknown); loci-b's still are.
    assert _queue(root, "loci-a") == []
    assert [i["id"] for i in _queue(root, "loci-b")] == ["reverify:f-b:aaaaaaaaaaaa"]
    saved = json.loads((root / "_reverify" / "state.json").read_text(encoding="utf-8"))
    assert REPO not in saved["repos"]  # the mark stays put until the log is readable
    # Twin in the same run: the repo not covering it is untouched.
    assert report["repos"][QUIET].get("error") is None
    assert [i["id"] for i in _queue(root, "quiet-a")] == ["reverify:f-quiet:bbbbbbbbbbbb"]
    assert saved["repos"][QUIET]["pr"] == 3


def test_a_retraction_log_unreadable_under_the_lock_fails_that_pr(tmp_path, monkeypatch):
    root, busy, quiet = _unreadable_fixture(tmp_path)
    real_index = mr.build_citation_index

    def index_then_break(*a, **k):
        out = real_index(*a, **k)
        (root / "loci-a" / "retractions.jsonl").mkdir()
        return out

    monkeypatch.setattr(mr, "build_citation_index", index_then_break)
    report = _run(root, busy)
    rep = report["repos"][REPO]
    assert report["status"] == "degraded"
    assert rep["failed"] == [{"finding_id": "f-a", "pr": 7, "why": "failed:finding state unreadable (OSError)"}]
    assert _queue(root, "loci-a") == []
    # loci-b was written in the same PR; the PR still keeps the mark from moving.
    assert [i["id"] for i in _queue(root, "loci-b")] == ["reverify:f-b:aaaaaaaaaaaa"]
    saved = json.loads((root / "_reverify" / "state.json").read_text(encoding="utf-8"))
    assert REPO not in saved["repos"]


def test_parse_hunks_reads_old_and_new_ranges():
    assert mr.parse_hunks(PATCH_SERVER) == ([[10, 14], [40, 40]], [[10, 16], [42, 43]])
    # A pure insertion has no old lines; a pure deletion no new ones.
    assert mr.parse_hunks("@@ -5,0 +6,2 @@\n+a\n+b\n@@ -20,3 +21,0 @@\n-x\n-y\n-z") == (
        [[20, 22]], [[6, 7]])
    assert mr.parse_hunks(None) == ([], [])
