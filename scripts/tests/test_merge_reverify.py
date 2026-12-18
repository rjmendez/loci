"""merge_reverify: after a merge, queue re-verification for findings that cite the changed files.

The poller's only write is a coordination-queue item in the finding's own
investigation (plus its high-water-mark file). These tests run it against a tmp
corpus and a recording fake of the `gh` CLI, and read the real manifest it wrote.
"""
import importlib.util
import json
import pathlib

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


def _run(root, gh, dry_run=False, scopes=None, state=None):
    return mr.run(
        memory_dir=root,
        state_path=state or (root / "_reverify" / "state.json"),
        scopes=scopes or {REPO: ["loci-*"]},
        gh=gh,
        dry_run=dry_run,
        initial=20,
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
        "repo": REPO,
        "pr": 7,
        "pr_title": "fix server",
        "merge_sha": SHA_7,
        "merged_at": "2026-12-10T10:00:00Z",
        "files": [{
            "path": "mcp/server.py",
            "previous_path": None,
            "status": "modified",
            "cited_as": "mcp/server.py",
            "cited_lines": [12],
            "cited_lines_in_changed_hunks": [12],
            "changed_old_ranges": [[10, 14], [40, 40]],
            "changed_new_ranges": [[10, 16], [42, 43]],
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
    files = json.loads(items[0]["notes"])["files"]
    assert files == [{
        "path": "mcp/new_name.py",
        "previous_path": "mcp/old_name.py",
        "status": "renamed",
        "cited_as": "mcp/old_name.py",
        "cited_lines": [3],
        "cited_lines_in_changed_hunks": [],
        "changed_old_ranges": [],
        "changed_new_ranges": [],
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
        "item_id": "reverify:f-cited:aaaaaaaaaaaa", "files": ["mcp/server.py"],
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

    # Next run asks gh only for merges since the mark, and skips PRs at or before it.
    gh2 = FakeGh([_pr(7, SHA_7, "2026-12-10T10:00:00Z"), _pr(8, SHA_8, "2026-12-12T10:00:00Z")],
                 {8: [_file("docs/RERANK.md")]})
    report = _run(root, gh2)
    list_call = [c for c in gh2.calls if c[:2] == ["pr", "list"]][0]
    assert list_call[list_call.index("--search") + 1] == "merged:>=2026-12-10"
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


def test_parse_hunks_reads_old_and_new_ranges():
    assert mr.parse_hunks(PATCH_SERVER) == ([[10, 14], [40, 40]], [[10, 16], [42, 43]])
    # A pure insertion has no old lines; a pure deletion no new ones.
    assert mr.parse_hunks("@@ -5,0 +6,2 @@\n+a\n+b\n@@ -20,3 +21,0 @@\n-x\n-y\n-z") == (
        [[20, 22]], [[6, 7]])
    assert mr.parse_hunks(None) == ([], [])
