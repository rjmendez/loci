"""Mnemosyne recall rows are tied back to their findings, or read as unknown provenance.

mnemosyne ``recall()`` returns ``id`` and ``tier`` per row but no metadata, so
``_mnemo_recall`` reads ``working_memory.metadata_json`` by id and takes tier and
text from the investigation log. Here the recall function and Qdrant are
recording fakes and the database is a temp sqlite file; ``_mnemo_recall`` and
``investigation_search`` are real. The last test runs the installed library.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import inv_store  # noqa: E402
import mnemo_ops  # noqa: E402
import server  # noqa: E402

LONG_TEXT = "The cache eviction runs every five minutes. " * 20  # past the library's 500 char cap
UNKNOWN = {
    "evidence_provenance_tier": "model_asserted",
    "provenance_defaulted": True,
    "provenance_unknown": True,
    "evidence_usable": False,
}


class Recall:
    """Rows shaped like mnemosyne 4.0.0 ``recall()``: an id and a tier, no metadata."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.calls: list[str] = []

    def __call__(self, query, top_k=10, **kwargs):
        self.calls.append(query)
        return [dict(r) for r in self.rows]


class Qdrant:
    """Stands in for _qdrant_similarity_search."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.calls: list[str] = []

    def __call__(self, query, **kwargs):
        self.calls.append(query)
        return {"ok": True, "reason": "hybrid", "results": [dict(r) for r in self.rows]}


def _row(row_id: str, content: str, score: float, tier: str = "working") -> dict:
    return {"id": row_id, "content": content, "score": score, "tier": tier,
            "source": "loci-mcp", "timestamp": "2026-01-02T03:04:05"}


def _qrow(inv: str, fid: str, text: str) -> dict:
    return {"id": fid, "investigation_id": inv, "text": text, "score": 0.5, "source": "unit-test",
            "origin": "qdrant", "evidence_provenance_tier": "tool_verified", "provenance_defaulted": False}


@pytest.fixture
def env(tmp_path, monkeypatch):
    mem = tmp_path / "mem"
    mem.mkdir()
    data = tmp_path / "mnemo"
    data.mkdir()
    monkeypatch.setattr(server, "MEMORY_DIR", mem)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data))
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")  # the search itself is faked below
    for var in ("LOCI_MNEMO_BANK", "LOCI_MNEMO_HYDRATE", "LOCI_RECALL_EXCLUDE_SOURCES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(server, "_get_qdrant", lambda *a, **k: (None, None))
    inv_store._manifest_cache.clear()
    yield Env(mem, data, monkeypatch)
    inv_store._manifest_cache.clear()


class Env:
    def __init__(self, mem: Path, data: Path, monkeypatch):
        self.mem, self.data, self.monkeypatch = mem, data, monkeypatch
        self.db = data / "mnemosyne.db"

    def finding(self, inv: str, fid: str, text: str, **extra) -> None:
        directory = self.mem / inv
        directory.mkdir(exist_ok=True)
        record = {"id": fid, "type": "observed", "text": text, "source": "unit-test",
                  "confidence": "high", **extra}
        with (directory / "findings.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def log(self, inv: str, name: str, record: dict) -> None:
        with (self.mem / inv / name).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def remembered(self, row_id: str, metadata: dict | None) -> None:
        conn = sqlite3.connect(self.db)
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS working_memory "
                         "(id TEXT PRIMARY KEY, content TEXT, metadata_json TEXT)")
            conn.execute("INSERT INTO working_memory (id, metadata_json) VALUES (?, ?)",
                         (row_id, None if metadata is None else json.dumps(metadata)))
        conn.close()

    def linked(self, row_id: str, inv: str, fid: str) -> None:
        self.remembered(row_id, {"investigation_id": inv, "finding_id": fid,
                                 "record_type": "observed", "source": "unit-test"})

    def recall(self, rows: list[dict]) -> Recall:
        fake = Recall(rows)
        funcs = lambda: (None, fake)  # noqa: E731
        self.monkeypatch.setattr(server, "_get_mnemo_funcs", funcs)
        self.monkeypatch.setattr(mnemo_ops, "_get_mnemo_funcs", funcs)
        return fake

    def qdrant(self, rows: list[dict]) -> Qdrant:
        fake = Qdrant(rows)
        self.monkeypatch.setattr(server, "_qdrant_similarity_search", fake)
        return fake


def _search(**kwargs) -> dict:
    return json.loads(server.investigation_search("cache", **kwargs))


def _ids(response: dict) -> list:
    return [r.get("finding_id") or r.get("id") for r in response["results"]]


def _provenance(row: dict) -> dict:
    return {k: row[k] for k in (*UNKNOWN, "finding_id") if k in row}


# --- _mnemo_recall ------------------------------------------------------------


def test_working_row_reads_its_finding_and_the_row_without_metadata_is_unknown_and_last(env):
    env.finding("inv-a", "f-1", LONG_TEXT, evidence_provenance_tier="human_authored", provenance_defaulted=False)
    env.linked("m-1", "inv-a", "f-1")
    env.remembered("m-2", {"record_type": "audit", "source": "audit_log", "investigation_id": "inv-a",
                           "evidence_provenance_tier": "tool_verified"})
    env.recall([_row("m-2", "audit output", 0.9), _row("m-1", LONG_TEXT[:500], 0.4)])

    rows = mnemo_ops._mnemo_recall("cache")

    assert [r["text"] for r in rows] == [LONG_TEXT, "audit output"]
    assert _provenance(rows[0]) == {"finding_id": "f-1", "evidence_provenance_tier": "human_authored",
                                    "provenance_defaulted": False}
    assert rows[0]["investigation_id"] == "inv-a"
    assert rows[0]["record_type"] == "observed"
    assert rows[0]["source"] == "unit-test"
    assert _provenance(rows[1]) == UNKNOWN
    assert rows[1]["investigation_id"] == "inv-a"


def test_untagged_finding_stays_defaulted_and_a_backfilled_tier_is_folded_in(env):
    env.finding("inv-a", "f-old", "legacy claim")
    env.finding("inv-b", "f-back", "backfilled claim")
    env.log("inv-b", "provenance_updates.jsonl", {"record_type": "provenance_tier", "finding_id": "f-back",
                                                  "evidence_provenance_tier": "model_asserted", "rule": "r"})
    env.linked("m-1", "inv-a", "f-old")
    env.linked("m-2", "inv-b", "f-back")
    env.recall([_row("m-1", "legacy claim", 0.9), _row("m-2", "backfilled claim", 0.8)])

    rows = mnemo_ops._mnemo_recall("cache")

    assert [_provenance(r) for r in rows] == [
        {"finding_id": "f-old", "evidence_provenance_tier": "tool_verified", "provenance_defaulted": True},
        {"finding_id": "f-back", "evidence_provenance_tier": "model_asserted", "provenance_defaulted": False},
    ]


def test_episodic_row_is_unknown_even_when_a_working_row_has_its_id(env):
    env.finding("inv-a", "f-1", "cache claim", evidence_provenance_tier="human_authored")
    env.linked("m-1", "inv-a", "f-1")
    env.recall([_row("m-1", "cache claim", 0.9, tier="episodic")])
    assert [_provenance(r) for r in mnemo_ops._mnemo_recall("cache")] == [UNKNOWN]

    env.recall([_row("m-1", "cache claim", 0.9, tier="working")])
    assert [_provenance(r) for r in mnemo_ops._mnemo_recall("cache")] == [
        {"finding_id": "f-1", "evidence_provenance_tier": "human_authored", "provenance_defaulted": False}]


def test_finding_missing_from_its_log_is_unknown_and_search_creates_no_directory(env):
    env.finding("inv-a", "f-1", "cache claim", evidence_provenance_tier="human_authored")
    env.linked("m-gone", "inv-gone", "f-9")
    env.recall([_row("m-gone", "orphan claim", 0.9)])
    qdrant = env.qdrant([])

    assert [_provenance(r) for r in mnemo_ops._mnemo_recall("cache")] == [{"finding_id": "f-9", **UNKNOWN}]
    response = _search(limit=1, resolution="open")

    assert _ids(response) == ["f-9"]
    assert qdrant.calls == ["cache"]
    assert sorted(p.name for p in env.mem.iterdir() if p.name.startswith("inv-")) == ["inv-a"]


def test_investigation_filter_applies_after_hydration(env):
    env.finding("inv-a", "f-a", "cache claim a")
    env.finding("inv-b", "f-b", "cache claim b")
    env.linked("m-a", "inv-a", "f-a")
    env.linked("m-b", "inv-b", "f-b")
    env.recall([_row("m-a", "cache claim a", 0.9), _row("m-b", "cache claim b", 0.8)])

    assert [r["finding_id"] for r in mnemo_ops._mnemo_recall("cache", investigation_id="inv-b")] == ["f-b"]


@pytest.mark.parametrize("name,value", [("LOCI_MNEMO_BANK", "other"), ("LOCI_MNEMO_HYDRATE", "0")])
def test_non_default_bank_and_hydrate_off_leave_every_row_unknown(env, name, value):
    env.finding("inv-a", "f-1", LONG_TEXT, evidence_provenance_tier="human_authored")
    env.linked("m-1", "inv-a", "f-1")
    env.recall([_row("m-1", "stored content", 0.9)])

    env.monkeypatch.setenv(name, value)
    rows = mnemo_ops._mnemo_recall("cache")
    assert [(r["text"], r["investigation_id"], _provenance(r)) for r in rows] == [("stored content", "", UNKNOWN)]

    env.monkeypatch.setenv(name, {"LOCI_MNEMO_BANK": "default", "LOCI_MNEMO_HYDRATE": "1"}[name])
    assert [r["finding_id"] for r in mnemo_ops._mnemo_recall("cache")] == ["f-1"]


@pytest.mark.parametrize("contents", [None, b"this is not a sqlite database" * 64])
def test_unreadable_database_reads_unknown_queries_qdrant_and_is_not_written(env, contents):
    env.finding("inv-a", "f-1", "cache claim", evidence_provenance_tier="human_authored")
    if contents is not None:
        env.db.write_bytes(contents)
    env.recall([_row("m-1", "cache claim", 0.9)])
    qdrant = env.qdrant([_qrow("inv-a", "f-q", "qdrant claim")])

    response = _search(limit=1)

    assert qdrant.calls == ["cache"]
    assert _ids(response) == ["f-q"]
    assert response["provenance_summary"] == {"rows": 1, "identified": 1, "defaulted": 0, "unknown": 0}
    assert (env.db.read_bytes() if env.db.exists() else None) == contents


# --- investigation_search: what fills the limit -------------------------------


def test_unknown_rows_do_not_fill_the_limit_and_are_listed_last(env):
    for n in (1, 2, 3):
        env.remembered(f"m-{n}", {})
    env.recall([_row(f"m-{n}", f"unknown claim {n}", 1.0 - n / 10) for n in (1, 2, 3)])
    qdrant = env.qdrant([_qrow("inv-a", "f-q", "qdrant claim")])

    response = _search(limit=3)

    assert qdrant.calls == ["cache"]
    assert [r.get("finding_id") or r.get("id") for r in response["results"]] == ["f-q", None, None]
    assert ["unknown claim 1" in r["text"] for r in response["results"]] == [False, True, False]
    assert ["unknown claim 2" in r["text"] for r in response["results"]] == [False, False, True]
    assert response["provenance_summary"] == {"rows": 3, "identified": 1, "defaulted": 2, "unknown": 2}


def test_identified_rows_fill_the_limit_without_qdrant(env):
    for n in (1, 2):
        env.finding("inv-a", f"f-{n}", f"cache claim {n}", evidence_provenance_tier="human_authored")
        env.linked(f"m-{n}", "inv-a", f"f-{n}")
    env.recall([_row("m-1", "cache claim 1", 0.9), _row("m-2", "cache claim 2", 0.8)])
    qdrant = env.qdrant([_qrow("inv-a", "f-q", "qdrant claim")])

    response = _search(limit=2)

    assert qdrant.calls == []
    assert _ids(response) == ["f-1", "f-2"]
    assert response["provenance_summary"] == {"rows": 2, "identified": 2, "defaulted": 0, "unknown": 0}


def _superseded(env):
    env.log("inv-a", "finding_updates.jsonl",
            {"record_type": "resolution", "finding_id": "f-1", "resolution": "superseded"})


def _fixed(env):
    env.log("inv-a", "finding_updates.jsonl",
            {"record_type": "resolution", "finding_id": "f-1", "resolution": "fixed"})


def _retracted(env):
    env.log("inv-a", "retractions.jsonl", {"finding_id": "f-1", "active": True, "ts": "2026-01-03T00:00:00"})


def _private(env):
    (env.mem / "inv-a" / "manifest.json").write_text(
        json.dumps({"id": "inv-a", "owner": "someone-else", "acl": ["someone-else"]}), encoding="utf-8")


def _nothing(env):
    pass


# name, what disqualifies the Mnemosyne row, search arguments
_FILTERS = [
    ("superseded", _superseded, {}),
    ("resolution", _fixed, {"resolution": "open"}),
    ("retracted", _retracted, {}),
    ("acl", _private, {"requesting_agent_id": "me"}),
    ("confidence", _nothing, {"min_confidence": "high"}),
]


@pytest.mark.parametrize("disqualify,kwargs", [f[1:] for f in _FILTERS], ids=[f[0] for f in _FILTERS])
def test_a_filtered_mnemosyne_row_does_not_keep_qdrant_from_being_queried(env, disqualify, kwargs):
    env.finding("inv-a", "f-1", "cache claim 1", evidence_provenance_tier="human_authored")
    env.finding("inv-b", "f-q", "qdrant claim")
    disqualify(env)
    env.linked("m-1", "inv-a", "f-1")
    env.recall([_row("m-1", "cache claim 1", 0.9)])
    qdrant = env.qdrant([{**_qrow("inv-b", "f-q", "qdrant claim"), "confidence": "high"}])

    response = _search(limit=1, **kwargs)

    assert qdrant.calls == ["cache"]
    assert _ids(response) == ["f-q"]


@pytest.mark.parametrize("kwargs", [{}, {"resolution": "open"}, {"requesting_agent_id": "me"}],
                         ids=["default", "resolution", "acl"])
def test_a_row_that_passes_the_filters_fills_the_limit(env, kwargs):
    env.finding("inv-a", "f-1", "cache claim 1", evidence_provenance_tier="human_authored")
    env.linked("m-1", "inv-a", "f-1")
    env.recall([_row("m-1", "cache claim 1", 0.9)])
    qdrant = env.qdrant([_qrow("inv-b", "f-q", "qdrant claim")])

    response = _search(limit=1, **kwargs)

    assert qdrant.calls == []
    assert _ids(response) == ["f-1"]


def test_one_finding_from_both_lanes_is_returned_once(env):
    env.finding("inv-a", "f-1", "cache claim 1", evidence_provenance_tier="human_authored")
    env.linked("m-1", "inv-a", "f-1")
    env.recall([_row("m-1", "cache claim 1", 0.9)])
    env.qdrant([_qrow("inv-a", "f-1", "cache claim 1"), _qrow("inv-a", "f-2", "cache claim 2")])

    assert _ids(_search(limit=5)) == ["f-1", "f-2"]


def test_provenance_summary_counts_the_returned_rows(env):
    env.finding("inv-a", "f-1", "tagged claim", evidence_provenance_tier="human_authored")
    env.finding("inv-a", "f-2", "untagged claim")
    env.linked("m-1", "inv-a", "f-1")
    env.linked("m-2", "inv-a", "f-2")
    env.recall([_row("m-1", "tagged claim", 0.9), _row("m-2", "untagged claim", 0.8),
                _row("m-3", "no metadata", 0.7)])
    env.qdrant([_qrow("inv-a", "f-3", "qdrant claim")])

    assert _search(limit=10)["provenance_summary"] == {"rows": 4, "identified": 3, "defaulted": 2, "unknown": 1}
    assert _search(limit=2)["provenance_summary"] == {"rows": 2, "identified": 2, "defaulted": 1, "unknown": 0}


def test_empty_response_carries_a_zero_provenance_summary(env):
    env.recall([])
    env.qdrant([])

    response = _search()

    assert response["mode"] == "no_matches"
    assert response["provenance_summary"] == {"rows": 0, "identified": 0, "defaulted": 0, "unknown": 0}


# --- the installed library ----------------------------------------------------

_ROUND_TRIP = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import inv_store, mnemo_ops
inv_store.register(lambda: Path(sys.argv[2]))
assert mnemo_ops._mnemo_remember("zebra cache eviction interval",
                                 metadata={"investigation_id": "inv-a", "finding_id": "f-1"})
assert mnemo_ops._mnemo_remember("zebra cache audit receipt", metadata={"investigation_id": "inv-a"})
raw = mnemo_ops._get_mnemo_funcs()[1](query="zebra cache", top_k=10, bank="default")
print(json.dumps({"raw_keys": sorted({(r["tier"], "id" in r, "metadata" in r) for r in raw}),
                  "rows": mnemo_ops._mnemo_recall("zebra cache")}))
"""


def test_remember_then_recall_against_the_installed_library(env, tmp_path):
    pytest.importorskip("mnemosyne")
    env.finding("inv-a", "f-1", "zebra cache eviction interval, in full",
                evidence_provenance_tier="human_authored")
    home = tmp_path / "home"
    home.mkdir()
    child_env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home), "MNEMOSYNE_NO_EMBEDDINGS": "1"}

    done = subprocess.run([sys.executable, "-c", _ROUND_TRIP, str(_MCP_DIR), str(env.mem)],
                          env=child_env, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["raw_keys"] == [["working", True, False]]
    assert [(r["text"], r.get("finding_id"), r["evidence_provenance_tier"], r.get("provenance_unknown"))
            for r in out["rows"]] == [
        ("zebra cache eviction interval, in full", "f-1", "human_authored", None),
        ("zebra cache audit receipt", None, "model_asserted", True),
    ]
