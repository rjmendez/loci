"""The groomer must not be able to quietly undo its own work.

pass_index exists to repair an index the startup purge emptied. _get_qdrant()
runs that purge on its first call in a process — so merely CONNECTING with
retention unset destroys what the pass is there to restore. Measured before the
guard: with python-dotenv unimportable, load_env() reported success, resolved
QDRANT_URL from backends.toml, and left retention at 30.
"""
import importlib.util
import os
import pathlib
import sys
import unittest
from unittest import mock

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("loci_groom_rg", _SCRIPTS / "loci_groom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


groom = _load()


class TestPassIndexRefusesToPurge(unittest.TestCase):
    def _run(self, retention, apply=True):
        touched = []
        fake = mock.Mock()
        fake._retention_days.return_value = retention
        fake._get_qdrant.side_effect = lambda: touched.append("connected") or (None, None)
        fake._qdrant_client_readonly.side_effect = lambda: touched.append("read-only") or (None, None)
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake}):
            return groom.pass_index(apply=apply), touched

    def test_a_nonzero_retention_refuses_before_connecting(self):
        report, touched = self._run(30)
        self.assertEqual(report["status"], "refused")
        self.assertIn("30", report["detail"])
        self.assertEqual(touched, [], "must not connect — connecting IS the purge")

    def test_the_refusal_names_where_to_set_it(self):
        report, _ = self._run(7)
        self.assertIn("backends.toml", report["detail"])
        self.assertIn("LOCI_QDRANT_RETENTION_DAYS", report["detail"])

    def test_zero_retention_proceeds(self):
        report, touched = self._run(0)
        self.assertNotEqual(report["status"], "refused")
        self.assertEqual(touched, ["connected"])

    def test_a_dry_run_never_takes_the_purging_connection(self):
        # A read-only connection cannot purge, so a window is no reason to refuse a report.
        report, touched = self._run(30, apply=False)
        self.assertEqual(report["status"], "degraded")  # the fake read-only client is unreachable
        self.assertEqual(report["detail"], "qdrant unreachable")
        self.assertEqual(touched, ["read-only"])


class TestLoadEnvIsNotSilent(unittest.TestCase):
    def test_retention_resolves_from_backends_when_dotenv_is_missing(self):
        # the durable channel is stdlib tomllib, so it must not depend on dotenv
        fake_backends = mock.Mock()
        fake_backends.qdrant.return_value = ("http://q", "")
        fake_backends.ollama_url.return_value = ""
        fake_backends._cfg.side_effect = lambda s, k, d=None: 0 if (s, k) == ("qdrant", "retention_days") else d
        clean = {k: v for k, v in os.environ.items()
                 if k not in ("LOCI_QDRANT_RETENTION_DAYS", "QDRANT_URL", "OLLAMA_BASE_URL")}
        with mock.patch.dict(os.environ, clean, clear=True), \
             mock.patch.dict(sys.modules, {"backends": fake_backends, "dotenv": None}):
            resolved = groom.load_env()
        self.assertEqual(resolved.get("LOCI_QDRANT_RETENTION_DAYS"), "0")

    def test_a_missing_dotenv_is_logged_not_swallowed(self):
        clean = {k: v for k, v in os.environ.items() if k != "LOCI_QDRANT_RETENTION_DAYS"}
        with mock.patch.dict(os.environ, clean, clear=True), \
             mock.patch.dict(sys.modules, {"dotenv": None}), \
             self.assertLogs("loci-groom", level="WARNING") as cm:
            groom.load_env()
        self.assertTrue(any("LOCI_QDRANT_RETENTION_DAYS" in m for m in cm.output),
                        "the warning must name the setting that silently lapsed")


if __name__ == "__main__":
    unittest.main()


class TestEveryPassRoutesThroughTheGate(unittest.TestCase):
    """The first version of this guard protected pass_index only, while
    pass_recall and pass_knn_tags still connected directly — and connecting IS
    the purge. A guard that has to be remembered at each call site is a guard
    that gets forgotten, so the check lives in one place and this test asserts
    nothing bypasses it."""

    def test_no_pass_calls_get_qdrant_directly(self):
        import re
        src = (_SCRIPTS / "loci_groom.py").read_text()
        parts = re.split(r"\ndef (pass_\w+|connect)\(", src)
        offenders = [parts[i] for i in range(1, len(parts), 2)
                     if parts[i] != "connect" and "_get_qdrant()" in parts[i + 1]]
        self.assertEqual(offenders, [], f"these bypass connect(): {offenders}")

    def _refuses(self, fn, **kw):
        fake = mock.Mock()
        fake._retention_days.return_value = 30
        connected, read_only = [], []
        fake._get_qdrant.side_effect = lambda: connected.append(1) or (None, None)
        fake._qdrant_client_readonly.side_effect = lambda: read_only.append(1) or (None, None)
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake}):
            report = fn(**kw)
        return report, connected, read_only

    def test_recall_never_takes_the_purging_connection(self):
        report, connected, read_only = self._refuses(groom.pass_recall)
        self.assertEqual((report["status"], report["detail"]), ("degraded", "qdrant unreachable"))
        self.assertEqual(connected, [])
        self.assertEqual(read_only, [1])

    def test_knn_tags_never_takes_the_purging_connection(self):
        import tempfile, json as _json, pathlib as _pl
        with tempfile.TemporaryDirectory() as td:
            tmp = _pl.Path(td); (tmp / "inv").mkdir()
            with open(tmp / "inv" / "findings.jsonl", "w") as fh:
                for i in range(6):
                    fh.write(_json.dumps({"id": f"t{i}", "text": "x", "tags": ["mqtt"],
                                          "investigation_id": "inv"}) + "\n")
            report, connected, read_only = self._refuses(groom.pass_knn_tags, memory_dir=tmp)
        self.assertEqual((report["status"], report["detail"]), ("degraded", "qdrant unreachable"))
        self.assertEqual(connected, [])
        self.assertEqual(read_only, [1])

    def test_the_gate_itself_connects_when_safe(self):
        fake = mock.Mock()
        fake._retention_days.return_value = 0
        fake._get_qdrant.return_value = ("client", "col")
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake}):
            client, col, refusal = groom.connect(write=True)
        self.assertIsNone(refusal)
        self.assertEqual((client, col), ("client", "col"))


class TestExitCodeReachesTheRunner(unittest.TestCase):
    """A scheduler only ever sees the exit code. Every failure this tool actually
    produces used to exit 0, so a cron run in which nothing happened recorded
    success — the refusal guard was built to be loud and was silent to its only
    consumer."""

    def _rc(self, statuses):
        passes = {f"p{i}": {"fn": (lambda st: lambda **kw: {"pass": "p", "status": st})(st),
                            "applyable": False}
                  for i, st in enumerate(statuses)}
        with mock.patch.dict(groom.PASSES, passes, clear=True):
            return groom.main(list(passes) + ["--json"])

    def test_all_ok_exits_zero(self):
        self.assertEqual(self._rc(["ok", "ok"]), 0)

    def test_a_refusal_does_not_look_like_success(self):
        self.assertEqual(self._rc(["ok", "refused"]), 3)

    def test_degraded_does_not_look_like_success(self):
        self.assertEqual(self._rc(["degraded"]), 3)

    def test_an_error_still_wins(self):
        self.assertEqual(self._rc(["refused", "error"]), 1)


class TestRecallWritesNoFalseZero(unittest.TestCase):
    def test_all_searches_failing_degrades_instead_of_recording_zero(self):
        import tempfile, pathlib as _pl, json as _json
        with tempfile.TemporaryDirectory() as td:
            tmp = _pl.Path(td); (tmp / "inv").mkdir()
            with open(tmp / "inv" / "findings.jsonl", "w") as fh:
                fh.write(_json.dumps({"id": "a", "text": "finding text a",
                                      "investigation_id": "inv"}) + "\n")

            class _P:
                id = "a"

            client = mock.Mock()
            client.scroll.return_value = ([_P()], None)
            fake = mock.Mock()
            fake._retention_days.return_value = 0
            fake._qdrant_client_readonly.return_value = (client, "c")
            gd = tmp / "_groom"
            with mock.patch.dict(sys.modules, {"qdrant_ops": fake}):
                r = groom.pass_recall(sample=1, paraphrase=False, memory_dir=tmp, groom_dir=gd,
                                      search_fn=lambda q: {"ok": False, "results": []})
        self.assertEqual(r["status"], "degraded")
        self.assertEqual(r["identity"]["attempted"], 0, "report shape stays stable")
        self.assertFalse((gd / "recall.jsonl").exists(),
                         "a missing point is honest; a zero in the trend file is a lie")
