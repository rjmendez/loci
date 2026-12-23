"""rag_context_search must refuse a degenerate query loudly instead of silently paying for a real
search on it.

An audit over 2026-12-18..12-23 found a caller building its query by concatenating one label per
row of a batch without deduplicating: when most rows shared a label, the query became that label
repeated dozens of times in a row (e.g. "tradeoff tradeoff tradeoff ..."). Each call still ran a
real (slow) search that could never return a useful match. This guard rejects that shape up front,
before any Qdrant work, and logs it so a similar bug elsewhere is caught early.
"""
import json
import logging
import unittest
from unittest import mock

import server


class TestDegenerateQueryToken(unittest.TestCase):
    def test_five_in_a_row_is_degenerate(self):
        self.assertEqual(server._degenerate_query_token("a b tradeoff tradeoff tradeoff tradeoff tradeoff c"), "tradeoff")

    def test_four_in_a_row_is_not_degenerate(self):
        self.assertIsNone(server._degenerate_query_token("a tradeoff tradeoff tradeoff tradeoff b"))

    def test_the_same_word_scattered_non_consecutively_is_not_degenerate(self):
        self.assertIsNone(server._degenerate_query_token("tradeoff lead tradeoff lead tradeoff lead tradeoff lead"))

    def test_a_normal_query_is_not_degenerate(self):
        self.assertIsNone(server._degenerate_query_token("evolutionary training of simulated quadcopters landing"))

    def test_runs_of_different_words_each_under_the_threshold_are_not_degenerate(self):
        self.assertIsNone(server._degenerate_query_token("lead lead lead lead null null null null"))


class TestRagContextSearchRejectsDegenerateQuery(unittest.TestCase):
    DEGENERATE = ("evolutionary training of simulated quadcopters landing energy shaping reward "
                  "curriculum crash drift tradeoff lead tradeoff tradeoff lead lead lead lead lead")

    def test_rejected_before_any_qdrant_work(self):
        with mock.patch.object(server, "_get_qdrant") as get_qdrant:
            out = json.loads(server.rag_context_search(self.DEGENERATE))
        get_qdrant.assert_not_called()
        self.assertEqual(out["results"], [])
        self.assertIn("lead", out["error"])
        self.assertIn("5", out["error"])

    def test_rejection_is_logged_loudly(self):
        with mock.patch.object(server, "_get_qdrant"), \
             self.assertLogs("loci-mcp", level="WARNING") as logs:
            server.rag_context_search(self.DEGENERATE)
        self.assertTrue(any("degenerate query" in m for m in logs.output))

    def test_a_normal_query_is_not_rejected_by_the_guard(self):
        with mock.patch.object(server, "_get_qdrant", lambda: (None, None)):
            out = json.loads(server.rag_context_search("evolutionary training of simulated quadcopters"))
        self.assertNotIn("repeats", out.get("error") or "")
        self.assertEqual(out.get("mode"), "rag_required")  # no Qdrant configured in this test, but it got past the guard


if __name__ == "__main__":
    unittest.main()
