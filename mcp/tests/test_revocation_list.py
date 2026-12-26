"""mcp/revocation_list.py: the canonical revocation list the grounding hook reads."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

import revocation_list

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "scripts" / "build_revocation_list.py"
HOOK_RULES = REPO / "scripts" / "hooks" / "revocation.py"
NOW = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)

TEXTS = {
    "f-retracted": "  The Loader   reads two files",
    "f-superseded": "The cache holds ten rows",
    "f-wontfix": "The port is left open on purpose",
    "f-open": "The retry loop has no ceiling",
}


def _hook_rules():
    spec = importlib.util.spec_from_file_location("_hook_revocation_rules", HOOK_RULES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _store(tmp_path: Path) -> Path:
    """One finding each: retracted, superseded, wontfix, open."""
    memory = tmp_path / "memory-sessions"
    inv = memory / "inv-a"
    inv.mkdir(parents=True)
    _jsonl(inv / "findings.jsonl",
           [{"id": fid, "text": text} for fid, text in TEXTS.items()])
    _jsonl(inv / "retractions.jsonl",
           [{"finding_id": "f-retracted", "active": True}])
    _jsonl(inv / "finding_updates.jsonl",
           [{"record_type": "resolution", "finding_id": "f-superseded", "resolution": "superseded"},
            {"record_type": "resolution", "finding_id": "f-wontfix", "resolution": "wontfix"}])
    return memory


def test_golden_text_hash_matches_the_hook():
    """Pinned also in scripts/hooks/tests/test_pre_llm_grounding.py."""
    assert revocation_list.norm("A  Retracted   Claim ") == "a retracted claim"
    assert revocation_list.text_hash("A  Retracted   Claim ") == "7236fa33ed5be47b"
    assert _hook_rules().text_hash("A  Retracted   Claim ") == "7236fa33ed5be47b"


def test_builder_and_hook_agree_on_the_location_and_the_cut(tmp_path):
    hook = _hook_rules()
    memory = str(tmp_path / "memory-sessions")
    expected = tmp_path / "instrumentation" / "revoked.json"
    assert revocation_list.list_path(memory) == expected == hook.list_path(memory)
    long_text = "Ab " * 90
    assert revocation_list.text_hash(long_text) == hook.text_hash(long_text)
    assert revocation_list.text_hash(long_text) == revocation_list.text_hash(long_text[:200])
    assert revocation_list.text_hash(long_text) != revocation_list.text_hash(long_text[:199])


def test_lists_exactly_the_retracted_and_superseded_findings(tmp_path):
    memory = _store(tmp_path)

    out, data = revocation_list.write(memory, now=NOW)

    assert out == tmp_path.resolve() / "instrumentation" / "revoked.json"
    assert json.loads(out.read_text(encoding="utf-8")) == data
    assert data == {
        "schema": 1,
        "built_ts": "2026-01-03T12:00:00+00:00",
        "ids": {"f-retracted": "r", "f-superseded": "s"},
        "text_hashes": sorted([
            revocation_list.text_hash("The Loader   reads two files"),
            revocation_list.text_hash("The cache holds ten rows"),
        ]),
        "counts": {"retracted": 1, "superseded": 1},
        "skipped": [],
    }
    assert [p.name for p in out.parent.iterdir()] == ["revoked.json"]


def test_the_hook_reads_what_the_builder_writes(tmp_path):
    out, data = revocation_list.write(_store(tmp_path), now=NOW)

    loaded, status = _hook_rules().load_list(out, now=NOW.timestamp() + 3600)

    assert status == "ok"
    assert loaded == {"ids": data["ids"], "text_hashes": set(data["text_hashes"])}


def test_retracted_wins_and_a_restored_or_reopened_finding_leaves_the_list(tmp_path):
    memory = _store(tmp_path)
    inv = memory / "inv-a"
    _jsonl(inv / "retractions.jsonl",
           [{"finding_id": "f-superseded", "active": True},
            {"finding_id": "f-retracted", "active": True},
            {"finding_id": "f-retracted", "active": False}])

    data = revocation_list.build(memory, now=NOW)

    assert data["ids"] == {"f-superseded": "r"}
    assert data["counts"] == {"retracted": 1, "superseded": 1}
    assert data["text_hashes"] == [revocation_list.text_hash("The cache holds ten rows")]

    _jsonl(inv / "retractions.jsonl", [])
    _jsonl(inv / "finding_updates.jsonl",
           [{"record_type": "resolution", "finding_id": "f-superseded", "resolution": "superseded"},
            {"record_type": "resolution", "finding_id": "f-superseded", "resolution": "open"}])
    assert revocation_list.build(memory, now=NOW)["ids"] == {}


def test_an_unreadable_investigation_is_named_and_the_others_are_listed(tmp_path):
    memory = _store(tmp_path)
    broken = memory / "inv-broken"
    (broken / "retractions.jsonl").mkdir(parents=True)   # reading a directory fails

    data = revocation_list.build(memory, now=NOW)

    assert [s["investigation_id"] for s in data["skipped"]] == ["inv-broken"]
    assert data["ids"] == {"f-retracted": "r", "f-superseded": "s"}


@pytest.mark.parametrize("name", ["absent", "a-file"])
def test_unlistable_memory_dir_raises(tmp_path, name):
    (tmp_path / "a-file").write_text("x")
    with pytest.raises(revocation_list.MemoryDirUnreadable, match="cannot list memory dir"):
        revocation_list.build(tmp_path / name)


def _cli(memory: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), "--memory-dir", str(memory)],
        capture_output=True, text=True, timeout=60, env=dict(os.environ))


def test_cli_writes_the_list_and_prints_counts(tmp_path):
    done = _cli(_store(tmp_path))

    assert done.returncode == 0, done.stderr
    out = tmp_path.resolve() / "instrumentation" / "revoked.json"
    assert json.loads(done.stdout) == {
        "path": str(out), "retracted": 1, "superseded": 1, "text_hashes": 2, "skipped": 0}
    assert json.loads(out.read_text(encoding="utf-8"))["ids"] == {
        "f-retracted": "r", "f-superseded": "s"}


def test_cli_keeps_the_old_list_and_exits_2_when_the_dir_cannot_be_listed(tmp_path):
    old = tmp_path / "instrumentation" / "revoked.json"
    old.parent.mkdir()
    old.write_text('{"kept": true}')

    done = _cli(tmp_path / "memory-sessions")     # never created

    assert done.returncode == 2
    assert done.stdout == ""
    assert "the existing list is unchanged" in done.stderr
    assert old.read_text() == '{"kept": true}'
