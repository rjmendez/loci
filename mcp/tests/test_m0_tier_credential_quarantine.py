"""M0: the provenance tier is bound to the writer's credential, and quarantine investigations stay out of retrieval.

Acceptance (plan "Running this inside Loci", milestone M0):
  - a model credential storing human_authored is refused;
  - an untagged quarantine write is refused;
  - a canary claim never appears in investigation_search, rag_context_search or memory_surface.
Each negative test has a positive twin on the same fixture. Temp MEMORY_DIR only; Qdrant, Mnemosyne and the
reranker are dependencies and are faked or recorded, never the unit under test.

Mutation runs (each reverted after; the tests that went red):
  - _tier_grant_error returns None always            -> 5 red: test_unbound_caller_cannot_write_human_authored,
                                                        test_bound_caller_without_grant_is_refused,
                                                        test_tier_asserted_in_metadata_is_bound_too,
                                                        test_unparseable_grants_grant_nothing,
                                                        test_quarantine_human_authored_still_needs_grant
  - quarantine untagged check disabled               -> test_untagged_quarantine_write_is_refused
  - _store_index quarantine early return disabled    -> test_quarantine_store_fans_out_nothing
  - in-path filter in investigation_search disabled  -> test_canary_absent_from_investigation_search
  - @_quarantine_filtered removed from investigation_search -> test_quarantine_id_is_not_searchable
  - in-path filter removed from rag_context_search   -> test_canary_absent_from_rag_context_string
  - in-path filter removed from memory_surface       -> test_canary_absent_from_memory_surface

Run: pytest mcp/tests/test_m0_tier_credential_quarantine.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import caller_identity  # noqa: E402
import server  # noqa: E402

CANARY = "zq-canary-7f3a quarantined claim about sharcload ready polling"
NORMAL_TEXT = "zq-canary-7f3a trusted finding about sharcload ready polling"
GRANTS = json.dumps({"review-gateway": ["human_authored"], "review-grader": ["tool_verified"]})


class _Recorder:
    def __init__(self, ret=None):
        self.calls = []
        self.ret = ret

    def __call__(self, *a, **k):
        self.calls.append((a, k))
        return self.ret


class M0Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        p = mock.patch.object(server, "MEMORY_DIR", Path(self._tmp.name))
        p.start()
        self.addCleanup(p.stop)
        e = mock.patch.dict("os.environ", {"LOCI_TIER_GRANTS": GRANTS})
        e.start()
        self.addCleanup(e.stop)
        # dependencies that would reach live services: recorded, return "not stored"
        self.mnemo = _Recorder(False)
        self.qdrant = _Recorder(False)
        self.ladybug = _Recorder(None)
        self.autolink = _Recorder(None)
        self.hints = _Recorder(None)
        for name, rec in (("_mnemo_remember", self.mnemo), ("_qdrant_upsert", self.qdrant),
                          ("_mirror_finding_to_ladybug", self.ladybug), ("_autolink_finding_to_ladybug", self.autolink),
                          ("_session_hints_push", self.hints)):
            q = mock.patch.object(server, name, rec)
            q.start()
            self.addCleanup(q.stop)
        for inv in ("q__bma360-review__s0-q1", "bma360-trusted"):
            out = json.loads(server.investigation_start(inv, "m0 test"))
            self.assertNotIn("error", out)

    def store(self, inv, text=CANARY, tier=None, **kw):
        return json.loads(server.investigation_store(inv, "observed", text, "test", "high",
                                                     evidence_provenance_tier=tier, **kw))

    def stored_tiers(self, inv):
        rows = server._read_jsonl(server._inv_dir(inv) / "findings.jsonl")
        return [(r["text"], r.get("evidence_provenance_tier"), r.get("tier")) for r in rows if "text" in r]


class TierCredentialTest(M0Base):
    def test_unbound_caller_cannot_write_human_authored(self) -> None:
        out = self.store("bma360-trusted", tier="human_authored")
        self.assertEqual(out.get("stored"), None)
        self.assertIn("needs a caller credential granted that tier", out["error"])
        self.assertIn("(unbound)", out["error"])
        self.assertEqual(self.stored_tiers("bma360-trusted"), [])

    def test_granted_bound_caller_writes_human_authored(self) -> None:  # positive twin
        with caller_identity.bound("review-gateway"):
            out = self.store("bma360-trusted", text="owner verdict", tier="human_authored")
        self.assertIs(out["stored"], True)
        self.assertEqual(self.stored_tiers("bma360-trusted"), [("owner verdict", "human_authored", "warm")])

    def test_bound_caller_without_grant_is_refused(self) -> None:
        with caller_identity.bound("review-grader"):  # granted tool_verified only
            out = self.store("bma360-trusted", tier="human_authored")
        self.assertIn("(review-grader)", out["error"])
        self.assertEqual(self.stored_tiers("bma360-trusted"), [])

    def test_tier_asserted_in_metadata_is_bound_too(self) -> None:
        out = json.loads(server.investigation_store("bma360-trusted", "observed", "x", "test", "high",
                                                    metadata={"evidence_provenance_tier": "human_authored"}))
        self.assertIn("needs a caller credential granted that tier", out["error"])

    def test_model_asserted_needs_no_grant(self) -> None:  # positive twin of the metadata path
        out = self.store("bma360-trusted", text="a model claim", tier="model_asserted")
        self.assertIs(out["stored"], True)
        self.assertEqual(self.stored_tiers("bma360-trusted"), [("a model claim", "model_asserted", "warm")])

    def test_unparseable_grants_grant_nothing(self) -> None:
        with mock.patch.dict("os.environ", {"LOCI_TIER_GRANTS": "{not json"}), caller_identity.bound("review-gateway"):
            out = self.store("bma360-trusted", tier="human_authored")
        self.assertIn("(review-gateway)", out["error"])


class QuarantineStoreTest(M0Base):
    def test_untagged_quarantine_write_is_refused(self) -> None:
        out = self.store("q__bma360-review__s0-q1")
        self.assertIn("refuses untagged writes", out["error"])
        self.assertEqual(self.stored_tiers("q__bma360-review__s0-q1"), [])

    def test_tagged_quarantine_write_is_stored_cold(self) -> None:  # positive twin
        out = self.store("q__bma360-review__s0-q1", tier="model_asserted")
        self.assertIs(out["stored"], True)
        self.assertEqual(out["tier"], "cold")
        self.assertEqual(self.stored_tiers("q__bma360-review__s0-q1"), [(CANARY, "model_asserted", "cold")])

    def test_quarantine_store_fans_out_nothing(self) -> None:
        self.store("q__bma360-review__s0-q1", tier="model_asserted")
        self.assertEqual([len(r.calls) for r in (self.mnemo, self.qdrant, self.ladybug, self.autolink, self.hints)],
                         [0, 0, 0, 0, 0])

    def test_trusted_store_still_fans_out(self) -> None:  # positive twin: same recorders see a normal write
        self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")
        self.assertEqual([len(r.calls) for r in (self.mnemo, self.qdrant, self.ladybug, self.autolink, self.hints)],
                         [1, 1, 1, 1, 1])

    def test_quarantine_human_authored_still_needs_grant(self) -> None:
        out = self.store("q__bma360-review__s0-q1", tier="human_authored")
        self.assertIn("(unbound)", out["error"])


class QuarantineRetrievalTest(M0Base):
    def setUp(self) -> None:
        super().setUp()
        self.assertIs(self.store("q__bma360-review__s0-q1", tier="model_asserted")["stored"], True)
        self.assertIs(self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")["stored"], True)

    def _search(self, rows, **kw):
        fake = _Recorder({"ok": True, "results": rows})
        with mock.patch.object(server, "_mnemo_recall", return_value=[]), \
             mock.patch.object(server, "_qdrant_similarity_search", fake):
            out = json.loads(server.investigation_search("zq-canary-7f3a sharcload", limit=1, **kw))
        return out, fake

    def test_canary_absent_from_investigation_search(self) -> None:
        out, fake = self._search(self._qdrant_rows())
        self.assertEqual(len(fake.calls), 1)
        self.assertNotIn(CANARY, json.dumps(out))
        # positive twin: the trusted hit fills limit=1 although the canary scored higher
        self.assertEqual([(r.get("finding_id") or r.get("id"), r.get("investigation_id")) for r in out["results"]], [("f-t", "bma360-trusted")])

    def test_quarantine_id_is_not_searchable(self) -> None:
        out, fake = self._search(self._qdrant_rows(), investigation_id="q__bma360-review__s0-q1")
        self.assertEqual(out["error"], "quarantine_not_retrievable")
        self.assertEqual(fake.calls, [])  # refused before any search runs
        trusted, fake2 = self._search(self._qdrant_rows()[1:], investigation_id="bma360-trusted")
        self.assertEqual([(r.get("finding_id") or r.get("id"), r.get("investigation_id")) for r in trusted["results"]], [("f-t", "bma360-trusted")])
        self.assertEqual(len(fake2.calls), 1)

    def test_quarantine_is_still_readable_by_load(self) -> None:
        out = json.loads(server.investigation_load("q__bma360-review__s0-q1"))
        self.assertIn(CANARY, json.dumps(out))

    def _qdrant_rows(self):
        return [
            {"id": "f-q", "text": CANARY, "investigation_id": "q__bma360-review__s0-q1", "score": 0.95,
             "source": "test", "collection": "loci_memory"},
            {"id": "f-t", "text": NORMAL_TEXT, "investigation_id": "bma360-trusted", "score": 0.90,
             "source": "test", "collection": "loci_memory"},
        ]

    def test_canary_absent_from_rag_context_string(self) -> None:
        with mock.patch.object(server, "_get_qdrant", return_value=(object(), "loci_memory")), \
             mock.patch.object(server, "_rag_search_collections", return_value=self._qdrant_rows()), \
             mock.patch.object(server, "_rag_cross_encode", _Recorder(None)), \
             mock.patch.object(server, "_rag_record_access", _Recorder(None)):
            out = json.loads(server.rag_context_search("zq-canary-7f3a", expand_query=False, decay=False))
        self.assertEqual(out["mode"], "rag_hybrid")
        self.assertNotIn(CANARY, json.dumps(out))
        self.assertIn(NORMAL_TEXT, out["context"])  # positive twin: the trusted hit is assembled
        self.assertEqual(out["excluded_quarantine"], 1)

    def test_canary_absent_from_memory_surface(self) -> None:
        with mock.patch.object(server, "_get_qdrant", return_value=(object(), "loci_memory")), \
             mock.patch.object(server, "_qdrant_search_collection", return_value=self._qdrant_rows()), \
             mock.patch.object(server, "docs_search", return_value=json.dumps({"results": []})):
            out = json.loads(server.memory_surface("zq-canary-7f3a sharcload ready polling", top_k=1))
        self.assertNotIn(CANARY, json.dumps(out))
        # top_k=1 is not taken by the higher-scoring canary
        self.assertEqual([(r["finding_id"], r["investigation_id"]) for r in out["surfaced"]], [("f-t", "bma360-trusted")])

    def test_memory_surface_quarantine_id_refused(self) -> None:
        out = json.loads(server.memory_surface("zq-canary-7f3a", investigation_id="q__bma360-review__s0-q1"))
        self.assertEqual(out["error"], "quarantine_not_retrievable")


if __name__ == "__main__":
    unittest.main()
