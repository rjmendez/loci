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
Review follow-up (PR 583), one mutation each, all red:
  - analytics quarantine filter -> test_fast_search_and_stats_skip_quarantine
  - qdrant_ops / mnemo_ops guard -> test_index_writers_refuse_quarantine_payloads
  - export refusal -> test_quarantine_export_is_refused; import refusal -> test_quarantine_bundle_is_never_imported
  - import tier downgrade -> test_unbound_import_downgrades_human_authored
  - downgrade checking the raw value instead of the normalized tier -> test_unbound_import_downgrades_aliases_and_every_tier_key
  - tier-change refusal -> test_quarantine_tier_change_is_refused_except_cold
  - entity-lookup filter, causal most-recent filter -> test_jsonl_fallbacks_skip_quarantine
  - case-insensitive prefix -> test_quarantine_prefix_is_case_insensitive (+ index writers)
  - backfill skip -> test_graph_backfill_skips_quarantine; self-check skip/refusal -> test_self_check_skips_quarantine
  - caller_binding (bound "unknown") -> test_bound_unknown_is_not_an_identity (+ 2 unbound tests)

Run: pytest mcp/tests/test_m0_tier_credential_quarantine.py -v
"""
import json
import sys
import tempfile
import time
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


class ReviewFollowupTest(M0Base):
    """Review of PR 583: quarantine leaks through export/import, fast search, index writers, tier changes and the
    JSONL fallbacks; import must not mint ungranted tiers; case and unnamed-A2A identity."""

    def setUp(self) -> None:
        super().setUp()
        import investigation_tools
        self.it = investigation_tools
        self.it_upsert = _Recorder(True)
        p = mock.patch.object(investigation_tools, "_qdrant_upsert", self.it_upsert)
        p.start()
        self.addCleanup(p.stop)

    def _bundle(self, inv_id, tier):
        finding = {"id": "b1", "investigation_id": inv_id, "type": "observed", "text": "bundle claim",
                   "source": "test", "confidence": "high", "evidence_provenance_tier": tier}
        return json.dumps({"schema_version": "1.1", "manifest": {"id": inv_id, "title": "t"}, "findings": [finding]})

    def _imported_rows(self, out):
        rows = server._read_jsonl(server._inv_dir(out["new_investigation_id"]) / "findings.jsonl")
        return [(r["text"], r.get("evidence_provenance_tier"), r.get("imported_tier_claimed")) for r in rows if "text" in r]

    def test_quarantine_export_is_refused(self) -> None:
        self.assertIs(self.store("q__bma360-review__s0-q1", tier="model_asserted")["stored"], True)
        out = json.loads(self.it.investigation_export("q__bma360-review__s0-q1"))
        self.assertEqual(out, {"error": "quarantine_not_retrievable", "investigation_id": "q__bma360-review__s0-q1"})

    def test_trusted_export_still_works(self) -> None:  # positive twin
        self.assertIs(self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")["stored"], True)
        out = json.loads(self.it.investigation_export("bma360-trusted"))
        self.assertIs(out["exported"], True)
        self.assertEqual([f["text"] for f in out["bundle"]["findings"] if "text" in f], [NORMAL_TEXT])

    def test_quarantine_bundle_is_never_imported(self) -> None:
        out = json.loads(self.it.investigation_import(self._bundle("q__x", "model_asserted")))
        self.assertEqual(out, {"error": "quarantine_not_retrievable", "detail": "a quarantine bundle is never imported"})
        self.assertEqual(self.it_upsert.calls, [])

    def test_unbound_import_downgrades_human_authored(self) -> None:
        out = json.loads(self.it.investigation_import(self._bundle("src-inv", "human_authored")))
        self.assertIs(out["imported"], True)
        self.assertEqual(self._imported_rows(out), [("bundle claim", "model_asserted", "human_authored")])

    def test_unbound_import_downgrades_aliases_and_every_tier_key(self) -> None:
        finding = {"id": "b1", "investigation_id": "src-inv", "type": "observed", "text": "alias claim",
                   "source": "test", "confidence": "high", "provenance_tier": "Human_Authored",
                   "evidence_kind": "human", "metadata": {"evidence_provenance_tier": "human-authored"}}
        bundle = json.dumps({"schema_version": "1.1", "manifest": {"id": "src-inv", "title": "t"}, "findings": [finding]})
        out = json.loads(self.it.investigation_import(bundle))
        rows = [r for r in server._read_jsonl(server._inv_dir(out["new_investigation_id"]) / "findings.jsonl") if "text" in r]
        self.assertEqual([(r["evidence_provenance_tier"], r["provenance_tier"], r["evidence_kind"],
                           r["metadata"]["evidence_provenance_tier"], r["imported_tier_claimed"]) for r in rows],
                         [("model_asserted", "model_asserted", "model_asserted", "model_asserted", "Human_Authored")])

    def test_import_keeps_an_ungated_tier_as_written(self) -> None:  # positive twin of the alias downgrade
        out = json.loads(self.it.investigation_import(self._bundle("src-inv", "Model_Asserted")))
        self.assertEqual(self._imported_rows(out), [("bundle claim", "Model_Asserted", None)])

    def test_granted_import_keeps_human_authored(self) -> None:  # positive twin
        with caller_identity.bound("review-gateway"):
            out = json.loads(self.it.investigation_import(self._bundle("src-inv", "human_authored")))
        self.assertEqual(self._imported_rows(out), [("bundle claim", "human_authored", None)])

    def test_fast_search_and_stats_skip_quarantine(self) -> None:
        from loci import analytics
        if not analytics._DUCKDB_AVAILABLE:
            self.skipTest("duckdb not installed (the analytics tools refuse to run without it)")
        self.assertIs(self.store("q__bma360-review__s0-q1", tier="model_asserted")["stored"], True)
        self.assertNotIn("error", json.loads(server.investigation_start("Q__upper", "m0 test")))
        self.assertIs(self.store("Q__upper", tier="model_asserted")["stored"], True)
        self.assertIs(self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")["stored"], True)
        rows = analytics.cross_investigation_search("zq-canary-7f3a", memory_dir=Path(self._tmp.name))
        self.assertEqual([(r["text"], r["investigation_id"]) for r in rows], [(NORMAL_TEXT, "bma360-trusted")])
        stats = analytics.cross_investigation_stats(memory_dir=Path(self._tmp.name))
        self.assertEqual((stats["total_findings"], stats["investigation_count"]), (1, 1))

    def test_index_writers_refuse_quarantine_payloads(self) -> None:
        import mnemo_ops
        import qdrant_ops
        get_q = _Recorder((None, None))   # (no client): a call that passes the guard is recorded, nothing is written
        get_m = _Recorder((None, None))
        with mock.patch.object(qdrant_ops, "_get_qdrant", get_q), mock.patch.object(mnemo_ops, "_get_mnemo_funcs", get_m):
            self.assertIs(qdrant_ops._qdrant_upsert("p1", "t", {"investigation_id": "Q__x"}), False)
            self.assertIs(mnemo_ops._mnemo_remember("t", metadata={"investigation_id": "q__x"}), False)
            self.assertEqual((get_q.calls, get_m.calls), ([], []))
            # positive twin: a trusted payload reaches the client lookup
            qdrant_ops._qdrant_upsert("p1", "t", {"investigation_id": "bma360-trusted"})
            mnemo_ops._mnemo_remember("t", metadata={"investigation_id": "bma360-trusted"})
            self.assertEqual((len(get_q.calls), len(get_m.calls)), (1, 1))

    def test_quarantine_tier_change_is_refused_except_cold(self) -> None:
        out = self.store("q__bma360-review__s0-q1", tier="model_asserted")
        fid = out["finding_id"]
        self.assertEqual(server._change_finding_tier("q__bma360-review__s0-q1", fid, "warm"),
                         {"error": "quarantine findings stay cold; promote by copying into a trusted investigation"})
        self.assertEqual(self.stored_tiers("q__bma360-review__s0-q1"), [(CANARY, "model_asserted", "cold")])
        trusted = self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")   # positive twin
        self.assertEqual(server._change_finding_tier("bma360-trusted", trusted["finding_id"], "hot")["new_tier"], "hot")

    def test_jsonl_fallbacks_skip_quarantine(self) -> None:
        # quarantine written last, so it is the most recently updated investigation
        self.assertIs(self.store("bma360-trusted", text="sharcload host 10.9.8.7", tier="model_asserted")["stored"], True)
        time.sleep(1.1)
        self.assertIs(self.store("q__bma360-review__s0-q1", text="sharcload at 10.9.8.7", tier="model_asserted")["stored"], True)
        found = server._entity_lookup_jsonl("10.9.8.7", "ip", None, 10)
        self.assertEqual([(f["text"], f["investigation_id"]) for f in found], [("sharcload host 10.9.8.7", "bma360-trusted")])
        inv_id, _ = server._find_most_recent_investigation()
        self.assertEqual(inv_id, "bma360-trusted")

    def test_quarantine_prefix_is_case_insensitive(self) -> None:
        self.assertEqual([server._is_quarantine(x) for x in ("Q__x", " q__x", "q_x", "bma360-trusted")],
                         [True, True, False, False])

    def test_bound_unknown_is_not_an_identity(self) -> None:
        with mock.patch.dict("os.environ", {"LOCI_TIER_GRANTS": json.dumps({"unknown": ["human_authored"]})}), \
                caller_identity.bound("unknown"):
            out = self.store("bma360-trusted", tier="human_authored")
        self.assertIn("(unbound)", out["error"])

    def test_graph_backfill_skips_quarantine(self) -> None:
        import ladybug_ops
        self.assertIs(self.store("q__bma360-review__s0-q1", tier="model_asserted")["stored"], True)
        self.assertIs(self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")["stored"], True)

        class KS:   # recording graph store: empty graph, every batch fully written
            def __init__(self):
                self.investigations, self.findings = [], []

            def code_query(self, q):
                return [[0]]

            def upsert_investigation(self, iv, title):
                self.investigations.append(iv)

            def upsert_findings_batch(self, rows):
                self.findings.extend(rows)
                return len(rows)

            def link_mentions_batch(self, rows):
                return len(rows)

            def link_derived_from_batch(self, rows):
                return len(rows)

        ks = KS()
        with mock.patch.object(ladybug_ops, "_get_memory_dir", lambda: Path(self._tmp.name)):
            ladybug_ops._ladybug_backfill_if_empty(ks)
        self.assertEqual(ks.investigations, ["bma360-trusted"])
        self.assertEqual([(r["investigation"], r["text"]) for r in ks.findings], [("bma360-trusted", NORMAL_TEXT)])

    def test_self_check_skips_quarantine(self) -> None:
        self.assertIs(self.store("q__bma360-review__s0-q1", tier="model_asserted")["stored"], True)
        self.assertIs(self.store("bma360-trusted", text=NORMAL_TEXT, tier="model_asserted")["stored"], True)
        out = json.loads(server.memory_self_check(investigation_id="q__bma360-review__s0-q1"))
        self.assertEqual(out, {"error": "quarantine_not_retrievable", "investigation_id": "q__bma360-review__s0-q1"})
        with mock.patch.object(server, "_get_qdrant", return_value=(None, None)):
            every = json.loads(server.memory_self_check(llm_verify=False))
        self.assertEqual(every["investigation_ids"], ["bma360-trusted"])


if __name__ == "__main__":
    unittest.main()
