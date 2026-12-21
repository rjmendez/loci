"""audit_receipt_lookup: a read-only check of audit_log receipts, with the same evidence rule as the store gate.

Mutation runs (each reverted after):
  - `evidence` hard-coded True                      -> test_a_receipt_that_cannot_be_evidence_is_recorded_but_not_evidence FAILED
  - investigation log never searched                -> test_an_investigation_receipt_is_found_only_when_that_investigation_is_named FAILED
  - the 100-id cap removed                          -> test_more_than_100_ids_is_an_error FAILED
  - the ValueError guard removed                    -> test_a_malformed_investigation_id_is_an_error_json_not_a_raise FAILED

Run: pytest mcp/tests/test_audit_receipt_lookup.py -v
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

import server  # noqa: E402

GLOBAL = "rcpt-20261031-aaaaaaaaaaaa"
INV = "rcpt-20261031-bbbbbbbbbbbb"
HOOK = "rcpt-20261031-cccccccccccc"


class AuditReceiptLookupTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.mem = base / "mem"
        self.root = base / "inv"
        self.root.mkdir()
        (base / "audit").mkdir()
        self.audit_file = base / "audit" / "2026-10-31.jsonl"
        self.audit_file.write_text("\n".join(json.dumps(e) for e in (
            {"receipt_id": GLOBAL, "tool": "redis-cli", "ts": "2026-10-31T01:00:00+00:00",
             "investigation_id": "inv", "output": "PONG"},
            # the memcheck hook mirrors calls into the global log: a source that is not evidence
            {"receipt_id": HOOK, "tool": "investigation_store", "source": "memcheck_hook", "output": "x"})) + "\n",
            encoding="utf-8")
        (self.root / "audit.jsonl").write_text(
            json.dumps({"receipt_id": INV, "tool": "nmap", "output": "open"}) + "\n", encoding="utf-8")
        for patcher in (mock.patch.object(server, "MEMORY_DIR", self.mem),
                        mock.patch.object(server, "_inv_dir", lambda _iid: self.root),
                        mock.patch.object(server, "_load_manifest", lambda iid: {"id": iid} if iid == "inv" else None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        self.before = self._snapshot()

    def _snapshot(self):
        return {str(p): p.read_text(encoding="utf-8") for p in Path(self._tmp.name).rglob("*") if p.is_file()}

    def _lookup(self, ids, investigation_id=None):
        return json.loads(server.audit_receipt_lookup(json.dumps(ids) if isinstance(ids, list) else ids,
                                                       investigation_id))

    def test_a_global_receipt_reports_tool_and_time(self) -> None:
        self.assertEqual(self._lookup([GLOBAL]), {"receipts": {GLOBAL: {
            "recorded": True, "evidence": True, "tool": "redis-cli", "ts": "2026-10-31T01:00:00+00:00",
            "investigation_id": "inv"}}})

    def test_a_made_up_receipt_is_not_recorded(self) -> None:
        self.assertEqual(self._lookup(["rcpt-20261031-fabricated00"]),
                         {"receipts": {"rcpt-20261031-fabricated00": {"recorded": False, "evidence": False}}})

    def test_an_investigation_receipt_is_found_only_when_that_investigation_is_named(self) -> None:
        self.assertEqual(self._lookup([INV])["receipts"][INV], {"recorded": False, "evidence": False})
        found = self._lookup([INV], investigation_id="inv")["receipts"][INV]
        self.assertEqual((found["recorded"], found["evidence"], found["tool"]), (True, True, "nmap"))

    def test_an_unknown_investigation_is_ignored_not_an_error(self) -> None:
        self.assertEqual(self._lookup([INV], investigation_id="nope")["receipts"][INV],
                         {"recorded": False, "evidence": False})

    def test_a_receipt_that_cannot_be_evidence_is_recorded_but_not_evidence(self) -> None:
        got = self._lookup([HOOK, GLOBAL])["receipts"]
        self.assertEqual((got[HOOK]["recorded"], got[HOOK]["evidence"]), (True, False))
        self.assertEqual((got[GLOBAL]["recorded"], got[GLOBAL]["evidence"]), (True, True))

    def test_one_bare_id_is_accepted(self) -> None:
        self.assertEqual(list(self._lookup(GLOBAL)["receipts"]), [GLOBAL])

    def test_bad_input_is_an_error_not_a_crash(self) -> None:
        for bad in ("[1, 2]", "[]", "[\"\"]", "[not json", "   "):
            self.assertEqual(list(json.loads(server.audit_receipt_lookup(bad))), ["error"], bad)

    def test_more_than_100_ids_is_an_error_and_exactly_100_is_fine(self) -> None:
        self.assertEqual(json.loads(server.audit_receipt_lookup(json.dumps([f"x{i}" for i in range(101)]))),
                         {"error": "at most 100 receipt ids per call, got 101"})
        self.assertEqual(len(self._lookup([f"x{i}" for i in range(100)])["receipts"]), 100)

    def test_a_malformed_investigation_id_is_an_error_json_not_a_raise(self) -> None:
        def invalid(_iid):
            raise ValueError("Invalid investigation_id")

        with mock.patch.object(server, "_load_manifest", invalid):
            self.assertEqual(json.loads(server.audit_receipt_lookup(json.dumps([GLOBAL]), "../x")),
                             {"error": "investigation_id: Invalid investigation_id"})
        self.assertEqual(self._lookup([GLOBAL])["receipts"][GLOBAL]["recorded"], True)       # twin: no id, no error

    def test_no_part_of_the_audited_output_is_returned(self) -> None:
        self.assertNotIn("PONG", server.audit_receipt_lookup(json.dumps([GLOBAL])))
        self.assertNotIn("output", self._lookup([GLOBAL])["receipts"][GLOBAL])

    def test_the_lookup_writes_nothing(self) -> None:
        self._lookup([GLOBAL, INV, HOOK, "rcpt-20261031-fabricated00"], investigation_id="inv")
        self.assertEqual(self._snapshot(), self.before)


if __name__ == "__main__":
    unittest.main()
