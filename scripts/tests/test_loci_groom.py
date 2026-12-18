"""loci_groom — the passive grooming passes.

The index pass is the one that can write, so most of these pin its arithmetic and
its refusal to write without --apply. The tags pass is asserted to stay in the
proposal lane: nothing it produces may reach findings.jsonl, and nothing outside
the vocabulary it was handed may reach a proposal.
"""
import importlib.util
import json
import os
import pathlib
import sys
import unittest
from unittest import mock

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("loci_groom", _SCRIPTS / "loci_groom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


groom = _load()


def _corpus(tmp, spec):
    """spec: {investigation: [finding-dict, ...]} -> writes findings.jsonl files."""
    for inv, rows in spec.items():
        d = tmp / inv
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "findings.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"investigation_id": inv, **r}) + "\n")
    return tmp


def _f(fid, text="a finding about the reranker", tags=None):
    row = {"id": fid, "text": text}
    if tags is not None:
        row["tags"] = tags
    return row


class _Point:
    def __init__(self, pid):
        self.id = pid


class _Client:
    """Scrolls in pages, like the real one."""

    def __init__(self, ids, page=2):
        self._ids = list(ids)
        self._page = page
        self.upserts = []

    def scroll(self, offset=None, **_kw):
        start = offset or 0
        chunk = self._ids[start:start + self._page]
        nxt = start + self._page
        return [_Point(i) for i in chunk], (nxt if nxt < len(self._ids) else None)


class TestIterFindings(unittest.TestCase):
    def test_it_reads_every_investigation_and_skips_junk_lines(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv-a": [_f("1"), _f("2")], "inv-b": [_f("3")]})
            with open(tmp / "inv-a" / "findings.jsonl", "a") as fh:
                fh.write("not json\n\n")
            ids = sorted(f["id"] for f in groom.iter_findings(tmp))
            self.assertEqual(ids, ["1", "2", "3"])

    def test_it_skips_legacy_access_rows(self):
        # rag_context_search once wrote {id: <finding id>, record_type: access}
        # rows into findings.jsonl. They are bookkeeping, not findings.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv-a": [_f("1"), {"id": "1", "record_type": "access", "query": "q"}]})
            rows = list(groom.iter_findings(tmp))
            self.assertEqual([r.get("text") for r in rows], ["a finding about the reranker"])


class TestIndexPass(unittest.TestCase):
    def _run(self, disk_ids, indexed_ids, apply=False, limit=None):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        tmp = pathlib.Path(self._td.name)
        _corpus(tmp, {"inv": [_f(i) for i in disk_ids]})
        client = _Client(indexed_ids)
        fake_ops = mock.Mock()
        fake_ops._retention_days.return_value = 0  # connect() gate
        # pass_index refuses unless retention resolves to 0 — connecting runs the
        # startup purge, which is the damage this pass exists to repair.
        fake_ops._retention_days.return_value = 0
        fake_ops._get_qdrant.return_value = (client, "loci_memory")
        fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
        fake_ops._qdrant_upsert.side_effect = lambda pid, text, payload: client.upserts.append(pid) or True
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}), \
             mock.patch.object(groom, "MEMORY_DIR", tmp):
            return groom.pass_index(apply=apply, limit=limit), client

    def tearDown(self):
        if getattr(self, "_td", None):
            self._td.cleanup()

    def test_it_counts_the_drift_between_disk_and_the_index(self):
        report, _ = self._run(["a", "b", "c", "d", "e"], ["a", "b"])
        self.assertEqual(report["on_disk"], 5)
        self.assertEqual(report["indexed"], 2)
        self.assertEqual(report["missing"], 3)
        self.assertEqual(report["coverage"], 0.4)

    def test_a_full_index_reports_no_drift(self):
        report, _ = self._run(["a", "b"], ["a", "b"])
        self.assertEqual(report["missing"], 0)
        self.assertEqual(report["coverage"], 1.0)

    def test_without_apply_it_writes_nothing(self):
        report, client = self._run(["a", "b", "c"], [])
        self.assertEqual(client.upserts, [])
        self.assertEqual(report["applied"], 0)

    def test_with_apply_it_reupserts_exactly_the_missing_ones(self):
        report, client = self._run(["a", "b", "c"], ["b"])
        self.assertEqual(report["applied"], 0)      # sanity: default is report-only
        report, client = self._run(["a", "b", "c"], ["b"], apply=True)
        self.assertEqual(sorted(client.upserts), ["a", "c"])
        self.assertEqual(report["applied"], 2)

    def test_limit_caps_the_write(self):
        report, client = self._run(["a", "b", "c", "d"], [], apply=True, limit=2)
        self.assertEqual(len(client.upserts), 2)

    def test_an_unreachable_qdrant_degrades_instead_of_raising(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f("a")]})
            fake_ops = mock.Mock()
            fake_ops._retention_days.return_value = 0
            fake_ops._get_qdrant.return_value = (None, None)
            fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
            with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}), \
                 mock.patch.object(groom, "MEMORY_DIR", tmp):
                report = groom.pass_index()
        self.assertEqual(report["status"], "degraded")
        self.assertEqual(report["applied"], 0)


def test_index_excludes_cold_and_counts_only_successful_writes(monkeypatch, tmp_path):
    rows = [
        {"id": "cold-missing", "text": "cold", "tier": "cold"},
        {"id": "warm", "text": "warm", "tier": "warm"},
        {"id": "legacy", "text": "legacy"},
        {"id": "hot", "text": "hot", "tier": "hot"},
        {"id": "empty", "text": "", "tier": "warm"},
        {"id": "cold-present", "text": "cold", "tier": "cold"},
        {"id": "indexed", "text": "already indexed", "tier": "warm"},
    ]
    client = _Client(["indexed", "cold-present"])
    calls = []

    def upsert(pid, text, payload):
        calls.append((pid, text, payload["id"]))
        if pid == "hot":
            raise OSError("fake backend failure")
        return pid == "legacy"

    fake_ops = mock.Mock()
    fake_ops._retention_days.return_value = 0
    fake_ops._get_qdrant.return_value = (client, "loci_memory")
    fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
    fake_ops._qdrant_upsert.side_effect = upsert
    monkeypatch.setitem(sys.modules, "qdrant_ops", fake_ops)
    monkeypatch.setattr(groom, "MEMORY_DIR", _corpus(tmp_path, {"inv": rows}))

    dry = groom.pass_index()
    assert dry == {
        "pass": "index", "on_disk": 7, "eligible": 5, "cold": 2, "retracted": 0,
        "indexed": 2, "missing": 4, "applied": 0, "failed": 0,
        "status": "ok", "coverage": 0.2,
        "indexed_eligible": 1, "foreign_points": 0, "cap": 2000, "would_apply": 4,
        "unindexable": 0, "unindexable_ids": [],
        "sample_missing": ["warm", "legacy", "hot", "empty"],
    }
    assert calls == []

    report = groom.pass_index(apply=True)
    assert report == {
        "pass": "index", "on_disk": 7, "eligible": 5, "cold": 2, "retracted": 0,
        "indexed": 2, "missing": 4, "applied": 1, "failed": 3,
        "skipped_now_cold": 0, "skipped_now_retracted": 0, "skipped_now_gone": 0,
        "rolled_back_now_cold": 0, "flagged_now_retracted": 0, "rolled_back_now_gone": 0,
        "status": "degraded", "coverage": 0.2,
        "indexed_eligible": 1, "foreign_points": 0, "cap": 2000, "backlog": 0,
        "unindexable": 0, "unindexable_ids": [],
        "detail": "Some missing findings could not be indexed.",
    }
    assert calls == [("warm", "warm", "warm"), ("legacy", "legacy", "legacy"),
                     ("hot", "hot", "hot")]

    calls.clear()
    limited = groom.pass_index(apply=True, limit=2)
    assert (limited["applied"], limited["failed"], limited["status"]) == (1, 1, "degraded")
    assert calls == [("warm", "warm", "warm"), ("legacy", "legacy", "legacy")]


def test_index_all_cold_is_fully_covered_without_writes(monkeypatch, tmp_path):
    fake_ops = mock.Mock()
    fake_ops._retention_days.return_value = 0
    fake_ops._get_qdrant.return_value = (_Client([]), "loci_memory")
    fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
    calls = []
    fake_ops._qdrant_upsert.side_effect = lambda *args: calls.append(args) or True
    monkeypatch.setitem(sys.modules, "qdrant_ops", fake_ops)
    monkeypatch.setattr(groom, "MEMORY_DIR",
                        _corpus(tmp_path, {"inv": [{"id": "cold", "text": "x", "tier": "cold"}]}))
    report = groom.pass_index(apply=True)
    assert report == {
        "pass": "index", "on_disk": 1, "eligible": 0, "cold": 1, "retracted": 0,
        "indexed": 0, "missing": 0, "applied": 0, "failed": 0,
        "skipped_now_cold": 0, "skipped_now_retracted": 0, "skipped_now_gone": 0,
        "rolled_back_now_cold": 0, "flagged_now_retracted": 0, "rolled_back_now_gone": 0,
        "status": "ok", "coverage": 1.0,
        "indexed_eligible": 0, "foreign_points": 0, "cap": 2000, "backlog": 0,
        "unindexable": 0, "unindexable_ids": [],
    }
    assert calls == []


def test_index_cli_returns_degraded_for_false_upsert(monkeypatch, capsys, tmp_path):
    fake_ops = mock.Mock()
    fake_ops._retention_days.return_value = 0
    fake_ops._get_qdrant.return_value = (_Client([]), "loci_memory")
    fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
    calls = []
    outcome = [True]

    def upsert(pid, text, payload):
        calls.append(pid)
        return outcome[0]

    fake_ops._qdrant_upsert.side_effect = upsert
    monkeypatch.setitem(sys.modules, "qdrant_ops", fake_ops)
    monkeypatch.setattr(groom, "MEMORY_DIR",
                        _corpus(tmp_path, {"inv": [{"id": "warm", "text": "x", "tier": "warm"}]}))
    monkeypatch.setattr(groom, "load_env", lambda: {})
    assert groom.main(["index", "--apply", "--json"]) == 0
    success = json.loads(capsys.readouterr().out)[0]
    assert (success["status"], success["applied"], success["failed"]) == ("ok", 1, 0)
    assert calls == ["warm"]

    outcome[0] = False
    calls.clear()
    assert groom.main(["index", "--apply", "--json"]) == 3
    failure = json.loads(capsys.readouterr().out)[0]
    assert (failure["status"], failure["applied"], failure["failed"]) == ("degraded", 0, 1)
    assert calls == ["warm"]


class TestVocabulary(unittest.TestCase):
    def test_single_use_tags_are_not_vocabulary(self):
        findings = [_f(str(i), tags=["mqtt"]) for i in range(6)]
        findings += [_f("x", tags=["one-off-tag-nobody-reuses"])]
        vocab = groom.build_vocabulary(findings, min_uses=5)
        self.assertIn("mqtt", vocab)
        self.assertNotIn("one-off-tag-nobody-reuses", vocab)

    def test_run_provenance_stamps_are_excluded(self):
        findings = [_f(str(i), tags=["dt_run:whatever", "dt_model:haiku", "acoustic"])
                    for i in range(6)]
        vocab = groom.build_vocabulary(findings, min_uses=5)
        self.assertEqual(vocab, ["acoustic"])


class TestTagsPass(unittest.TestCase):
    def _run(self, gen, untagged=3):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        tmp = pathlib.Path(self._td.name)
        rows = [_f(f"t{i}", tags=["mqtt", "acoustic"]) for i in range(6)]
        rows += [_f(f"u{i}", text="the broker dropped the subscription", tags=[])
                 for i in range(untagged)]
        _corpus(tmp, {"inv": rows})
        groomdir = tmp / "_groom"
        report = groom.pass_tags(gen_fn=gen, memory_dir=tmp, groom_dir=groomdir)
        proposals = []
        p = groomdir / "proposals.jsonl"
        if p.exists():
            proposals = [json.loads(l) for l in open(p) if l.strip()]
        return report, proposals, tmp

    def tearDown(self):
        if getattr(self, "_td", None):
            self._td.cleanup()

    def test_it_proposes_vocabulary_tags_for_untagged_findings(self):
        gen = lambda prompts: [{"text": '{"tags": ["mqtt"]}', "ok": True} for _ in prompts]  # noqa: E731
        report, proposals, _ = self._run(gen)
        self.assertEqual(report["candidates"], 3)
        self.assertEqual(report["proposed"], 3)
        self.assertTrue(all(p["value"] == ["mqtt"] for p in proposals))
        self.assertTrue(all(p["proposed_by"] == "loci_groom/tags" for p in proposals))

    def test_it_never_touches_findings_jsonl(self):
        gen = lambda prompts: [{"text": '{"tags": ["mqtt"]}', "ok": True} for _ in prompts]  # noqa: E731
        _, _, tmp = self._run(gen)
        rows = [json.loads(l) for l in open(tmp / "inv" / "findings.jsonl") if l.strip()]
        untagged = [r for r in rows if not r.get("tags")]
        self.assertEqual(len(untagged), 3, "the pass must not write tags into the corpus")

    def test_a_tag_outside_the_vocabulary_is_dropped(self):
        gen = lambda prompts: [{"text": '{"tags": ["invented-label"]}', "ok": True} for _ in prompts]  # noqa: E731
        report, proposals, _ = self._run(gen)
        self.assertEqual(proposals, [])
        self.assertEqual(report["proposed"], 0)

    def test_a_failed_generation_proposes_nothing(self):
        gen = lambda prompts: [{"text": "", "ok": False} for _ in prompts]  # noqa: E731
        report, proposals, _ = self._run(gen)
        self.assertEqual(report["proposed"], 0)
        self.assertEqual(proposals, [])

    def test_non_json_output_is_skipped_not_raised(self):
        gen = lambda prompts: [{"text": "sure thing boss", "ok": True} for _ in prompts]  # noqa: E731
        report, proposals, _ = self._run(gen)
        self.assertEqual(report["proposed"], 0)

    def test_a_second_run_is_idempotent(self):
        gen = lambda prompts: [{"text": '{"tags": ["mqtt"]}', "ok": True} for _ in prompts]  # noqa: E731
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f(f"t{i}", tags=["mqtt", "acoustic"]) for i in range(6)]
                                 + [_f("u0", text="broker dropped it", tags=[])]})
            gd = tmp / "_groom"
            first = groom.pass_tags(gen_fn=gen, memory_dir=tmp, groom_dir=gd)
            second = groom.pass_tags(gen_fn=gen, memory_dir=tmp, groom_dir=gd)
            self.assertEqual(first["proposed"], 1)
            self.assertEqual(second["proposed"], 0)
            self.assertEqual(second["generated"], 1)   # regenerated, then deduped

    def _calibrate(self, answer):
        """pass_tags --calibrate over 6 mqtt+acoustic and 6 build findings."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f(f"t{i}", tags=["mqtt", "acoustic"]) for i in range(6)]
                                 + [_f(f"b{i}", text="the build broke on the runner", tags=["build"])
                                    for i in range(6)]})
            gd = tmp / "_groom"
            gen = lambda prompts: [  # noqa: E731
                {"text": json.dumps({"tags": answer("build broke" in p)}), "ok": True} for p in prompts]
            report = groom.pass_tags(gen_fn=gen, memory_dir=tmp, groom_dir=gd, calibrate=True)
            self.assertFalse((gd / "proposals.jsonl").exists())
        return report

    def test_calibrate_scores_precision_against_the_authors_tags(self):
        # mqtt findings get ["mqtt"] (precision 1.0); build findings get
        # ["mqtt", "build"] (precision 0.5): the mean is 0.75, and every pick hits.
        report = self._calibrate(lambda is_build: ["mqtt", "build"] if is_build else ["mqtt"])
        self.assertEqual(report["checked"], 12)
        self.assertEqual(report["mean_precision"], 0.75)
        self.assertEqual(report["any_correct_rate"], 1.0)

    def test_calibrate_reports_a_pure_miss_as_zero(self):
        report = self._calibrate(lambda is_build: ["mqtt"] if is_build else ["build"])
        self.assertEqual((report["checked"], report["mean_precision"], report["any_correct_rate"]),
                         (12, 0.0, 0.0))

    def test_no_generation_tier_degrades(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f(f"t{i}", tags=["mqtt"]) for i in range(6)]
                                 + [_f("u0", text="x", tags=[])]})
            with mock.patch.dict(sys.modules, {"batched_gen": None}):
                report = groom.pass_tags(memory_dir=tmp, groom_dir=tmp / "_groom")
        self.assertEqual(report["status"], "degraded")


class TestCli(unittest.TestCase):
    def test_apply_is_refused_for_proposal_only_passes(self):
        calls = {}

        def fake_tags(**kw):
            calls.update(kw)
            return {"pass": "tags", "status": "ok"}

        with mock.patch.dict(groom.PASSES, {"tags": {"fn": fake_tags, "applyable": False}}):
            groom.main(["tags", "--apply"])
        self.assertFalse(calls["apply"])

    def test_an_exploding_pass_does_not_take_the_run_down(self):
        def boom(**kw):
            raise RuntimeError("nope")

        with mock.patch.dict(groom.PASSES, {"tags": {"fn": boom, "applyable": False}}):
            rc = groom.main(["tags", "--json"])
        self.assertEqual(rc, 1)

    def test_unknown_pass_is_rejected(self):
        self.assertEqual(groom.main(["nonsense"]), 2)


if __name__ == "__main__":
    unittest.main()


class TestRecallPass(unittest.TestCase):
    """The two probes must stay separable: identity is a wiring test, paraphrase
    is a semantic one, and collapsing them is what makes an outage look like a
    quality dip."""

    def _run(self, *, ranks_for_identity=None, ranks_for_paraphrase=None,
             gen=None, paraphrase=True, sample=3, k=5):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        tmp = pathlib.Path(self._td.name)
        ids = ["a", "b", "c"]
        _corpus(tmp, {"inv": [_f(i, text=f"finding text {i}") for i in ids]})

        def search(query):
            # identity queries carry the finding text; paraphrase queries do not
            is_identity = query.startswith("finding text ")
            table = ranks_for_identity if is_identity else ranks_for_paraphrase
            if table is None:
                return {"ok": False, "reason": "boom", "results": []}
            fid = query.split()[-1] if is_identity else query.split(":")[-1].strip()
            rank = table.get(fid)
            rows = [{"id": f"filler{n}"} for n in range(k)]
            if rank:
                rows[rank - 1] = {"id": fid}
            return {"ok": True, "reason": "hybrid", "results": rows}

        client = _Client(ids)
        fake_ops = mock.Mock()
        fake_ops._retention_days.return_value = 0  # connect() gate
        fake_ops._get_qdrant.return_value = (client, "loci_memory")
        fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}):
            return groom.pass_recall(
                sample=sample, k=k, paraphrase=paraphrase, gen_fn=gen,
                memory_dir=tmp, groom_dir=tmp / "_groom", search_fn=search,
            )

    def tearDown(self):
        if getattr(self, "_td", None):
            self._td.cleanup()

    def test_perfect_identity_recall(self):
        r = self._run(ranks_for_identity={"a": 1, "b": 1, "c": 1}, paraphrase=False)
        self.assertEqual(r["identity"]["recall_at_1"], 1.0)
        self.assertEqual(r["identity"]["mrr"], 1.0)
        self.assertEqual(r["identity"]["attempted"], 3)

    def test_a_finding_the_retriever_cannot_return_is_a_miss_not_an_error(self):
        r = self._run(ranks_for_identity={"a": 1, "b": None, "c": None}, paraphrase=False)
        self.assertAlmostEqual(r["identity"]["recall_at_1"], 1 / 3, places=3)
        self.assertAlmostEqual(r["identity"]["recall_at_5"], 1 / 3, places=3)
        self.assertEqual(r["search_errors"], 0)

    def test_rank_position_shows_up_in_mrr_not_just_recall_at_1(self):
        r = self._run(ranks_for_identity={"a": 1, "b": 2, "c": 4}, paraphrase=False)
        self.assertAlmostEqual(r["identity"]["recall_at_1"], 1 / 3, places=3)
        self.assertEqual(r["identity"]["recall_at_5"], 1.0)
        self.assertAlmostEqual(r["identity"]["mrr"], (1 + 0.5 + 0.25) / 3, places=4)

    def test_identity_and_paraphrase_are_scored_apart(self):
        gen = lambda prompts: [{"text": f"question: {p.split('finding text ')[1][0]}", "ok": True}  # noqa: E731
                               for p in prompts]
        r = self._run(ranks_for_identity={"a": 1, "b": 1, "c": 1},
                      ranks_for_paraphrase={"a": 1, "b": None, "c": None}, gen=gen)
        self.assertEqual(r["identity"]["recall_at_1"], 1.0)
        self.assertAlmostEqual(r["paraphrase"]["recall_at_1"], 1 / 3, places=3)

    def test_a_search_that_reports_not_ok_is_counted_as_an_error(self):
        r = self._run(ranks_for_identity=None, paraphrase=False)
        self.assertEqual(r["search_errors"], 3)
        self.assertEqual(r["identity"]["attempted"], 0)

    def test_an_empty_generated_question_is_unusable_not_a_miss(self):
        gen = lambda prompts: [{"text": "  ", "ok": True} for _ in prompts]  # noqa: E731
        r = self._run(ranks_for_identity={"a": 1, "b": 1, "c": 1},
                      ranks_for_paraphrase={}, gen=gen)
        self.assertEqual(r["paraphrase"]["unusable"], 3)
        self.assertEqual(r["paraphrase"]["attempted"], 0)

    def test_it_only_probes_findings_that_are_actually_indexed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f(i, text=f"finding text {i}") for i in ["a", "b", "c", "d"]]})
            client = _Client(["a", "b"])          # only two of the four are indexed
            fake_ops = mock.Mock()
            fake_ops._retention_days.return_value = 0  # connect() gate
            fake_ops._get_qdrant.return_value = (client, "loci_memory")
            fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
            seen = []

            def search(q):
                seen.append(q)
                return {"ok": True, "reason": "hybrid", "results": []}

            with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}):
                r = groom.pass_recall(sample=10, paraphrase=False, memory_dir=tmp,
                                      groom_dir=tmp / "_groom", search_fn=search)
        self.assertEqual(r["indexed_with_text"], 2)
        self.assertEqual(len(seen), 2)

    def test_it_appends_one_row_per_run_for_trend(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f("a", text="finding text a")]})
            client = _Client(["a"])
            fake_ops = mock.Mock()
            fake_ops._retention_days.return_value = 0  # connect() gate
            fake_ops._get_qdrant.return_value = (client, "loci_memory")
            fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
            gd = tmp / "_groom"
            with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}):
                for _ in range(2):
                    groom.pass_recall(sample=1, paraphrase=False, memory_dir=tmp,
                                      groom_dir=gd,
                                      search_fn=lambda q: {"ok": True, "results": [{"id": "a"}]})
            rows = [json.loads(l) for l in open(gd / "recall.jsonl") if l.strip()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["identity"]["recall_at_1"] == 1.0 for r in rows))

    def test_an_unreachable_qdrant_degrades(self):
        fake_ops = mock.Mock()
        fake_ops._retention_days.return_value = 0  # connect() gate
        fake_ops._get_qdrant.return_value = (None, None)
        fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
        with mock.patch.dict(sys.modules, {"qdrant_ops": fake_ops}):
            r = groom.pass_recall()
        self.assertEqual(r["status"], "degraded")


class TestKnnTags(unittest.TestCase):
    """Label transfer over the embeddings. Deterministic, so unlike the generated
    variant it can be scored against the author's own tags before promotion."""

    def _corpus_and_search(self, tmp, neighbours):
        rows = [_f(f"t{i}", tags=["mqtt", "acoustic"]) for i in range(6)]
        rows += [_f("u0", text="the broker dropped the subscription", tags=[])]
        _corpus(tmp, {"inv": rows})

        def search(_query):
            return {"ok": True, "results": neighbours}
        return search

    def test_a_close_neighbour_outweighs_several_loose_ones(self):
        votes = groom._knn_vote(
            [{"id": "n1", "score": 0.95, "tags": ["mqtt"]},
             {"id": "n2", "score": 0.2, "tags": ["acoustic"]},
             {"id": "n3", "score": 0.2, "tags": ["acoustic"]},
             {"id": "n4", "score": 0.2, "tags": ["acoustic"]}],
            self_id="self", vocab={"mqtt", "acoustic"}, min_weight=0.5)
        self.assertEqual(votes[0][0], "mqtt")

    def test_the_subject_never_votes_for_itself(self):
        votes = groom._knn_vote(
            [{"id": "self", "score": 1.0, "tags": ["mqtt"]}],
            self_id="self", vocab={"mqtt"}, min_weight=0.1)
        self.assertEqual(votes, [])

    def test_tags_outside_the_vocabulary_do_not_vote(self):
        votes = groom._knn_vote(
            [{"id": "n1", "score": 0.9, "tags": ["not-in-vocab"]}],
            self_id="s", vocab={"mqtt"}, min_weight=0.1)
        self.assertEqual(votes, [])

    def test_comma_joined_payload_tags_are_understood(self):
        # one write path stores tags as ",".join(tags)
        self.assertEqual(groom._tags_of({"tags": "mqtt,acoustic"}), ["mqtt", "acoustic"])
        self.assertEqual(groom._tags_of({"tags": ["MQTT", "dt_run:x"]}), ["mqtt"])

    def test_it_proposes_for_untagged_findings_only(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            search = self._corpus_and_search(
                tmp, [{"id": "t1", "score": 0.9, "tags": ["mqtt"]},
                      {"id": "t2", "score": 0.8, "tags": ["mqtt"]}])
            gd = tmp / "_groom"
            report = groom.pass_knn_tags(memory_dir=tmp, groom_dir=gd,
                                         search_fn=search, min_weight=1.0)
            rows = [json.loads(l) for l in open(gd / "proposals.jsonl") if l.strip()]
        self.assertEqual(report["candidates"], 1)
        self.assertEqual(report["proposed"], 1)
        self.assertEqual(rows[0]["subject_id"], "u0")
        self.assertEqual(rows[0]["value"], ["mqtt"])
        self.assertIsNone(rows[0]["model"], "no model was involved")

    def test_weak_agreement_proposes_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            search = self._corpus_and_search(
                tmp, [{"id": "t1", "score": 0.1, "tags": ["mqtt"]}])
            report = groom.pass_knn_tags(memory_dir=tmp, groom_dir=tmp / "_groom",
                                         search_fn=search, min_weight=1.0)
        self.assertEqual(report["proposed"], 0)

    def test_calibrate_scores_against_the_authors_own_tags(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            self._corpus_and_search(tmp, [])
            # every neighbour says "mqtt"; the held-out findings really are mqtt+acoustic
            search = lambda _q: {"ok": True, "results": [  # noqa: E731
                {"id": "other", "score": 0.9, "tags": ["mqtt"]}]}
            report = groom.pass_knn_tags(memory_dir=tmp, groom_dir=tmp / "_groom",
                                         search_fn=search, calibrate=True, min_weight=0.5)
        self.assertEqual(report["checked"], 6)
        self.assertEqual(report["mean_precision"], 1.0)
        self.assertEqual(report["exact_or_partial_hit_rate"], 1.0)

    def test_calibrate_reports_a_miss_as_zero_precision(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            self._corpus_and_search(tmp, [])
            # Pure-miss corpus: every held-out finding gets its neighbours' tag
            # from the OTHER group, so no pick overlaps the author's truth.
            rows = [_f(f"b{i}", text="the build broke on the runner", tags=["build"])
                    for i in range(6)]
            _corpus(tmp, {"inv2": rows})

            def search(query):
                wrong = "mqtt" if "build" in query else "build"
                return {"ok": True, "results": [{"id": "other", "score": 0.9, "tags": [wrong]}]}

            report = groom.pass_knn_tags(memory_dir=tmp, groom_dir=tmp / "_groom",
                                         search_fn=search, calibrate=True, min_weight=0.5)
        self.assertEqual(report["checked"], 12)
        self.assertEqual(report["mean_precision"], 0.0)
        self.assertEqual(report["exact_or_partial_hit_rate"], 0.0)

    def test_calibrate_averages_hits_and_misses(self):
        # 6 hits (the "build" group gets "build") and 6 misses (mqtt+acoustic
        # findings also get "build"): precision is the mean of 1.0 and 0.0.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            self._corpus_and_search(tmp, [])
            _corpus(tmp, {"inv2": [_f(f"b{i}", tags=["build"]) for i in range(6)]})
            search = lambda _q: {"ok": True, "results": [  # noqa: E731
                {"id": "other", "score": 0.9, "tags": ["build"]}]}
            report = groom.pass_knn_tags(memory_dir=tmp, groom_dir=tmp / "_groom",
                                         search_fn=search, calibrate=True, min_weight=0.5)
        self.assertEqual(report["checked"], 12)
        self.assertEqual(report["mean_precision"], 0.5)
        self.assertEqual(report["exact_or_partial_hit_rate"], 0.5)

    def test_calibrate_writes_no_proposals(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            self._corpus_and_search(tmp, [])
            search = lambda _q: {"ok": True, "results": [  # noqa: E731
                {"id": "other", "score": 0.9, "tags": ["mqtt"]}]}
            gd = tmp / "_groom"
            groom.pass_knn_tags(memory_dir=tmp, groom_dir=gd, search_fn=search,
                                calibrate=True, min_weight=0.5)
            self.assertFalse((gd / "proposals.jsonl").exists())


class TestCodelink(unittest.TestCase):
    """Finding -> CodeSymbol proposals. A wrong code link is worse than none —
    it survives as provenance — so the unique/ambiguous split is the contract."""

    SYMBOLS = [
        ("_qdrant_upsert", "sym1", "mcp/qdrant_ops.py"),
        ("parse_frame", "sym2", "a2a_server/server.py"),
        ("parse_frame", "sym3", "mcp/memcheck/daemon.py"),
        ("EskfFusion", "sym4", "android/EskfFusion.java"),
    ]

    def _run(self, text, *, gen=None, calibrate=False, linked=None):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f("f1", text=text)]})
            gd = tmp / "_groom"
            report = groom.pass_codelink(
                memory_dir=tmp, groom_dir=gd, gen_fn=gen, calibrate=calibrate,
                symbols_fn=lambda: list(self.SYMBOLS),
                linked_fn=lambda: list(linked or []),
            )
            rows = []
            if (gd / "proposals.jsonl").exists():
                rows = [json.loads(l) for l in open(gd / "proposals.jsonl") if l.strip()]
            return report, rows

    def test_a_token_naming_exactly_one_symbol_is_evidence(self):
        report, rows = self._run("the _qdrant_upsert path swallows the failure")
        self.assertEqual(report["proposed"], 1)
        self.assertEqual(rows[0]["value"][0]["symbol_id"], "sym1")
        self.assertEqual(rows[0]["value"][0]["file"], "mcp/qdrant_ops.py")
        self.assertIsNone(rows[0]["model"], "no model needed for an unambiguous token")

    def test_an_ambiguous_token_is_not_guessed_at_without_a_model(self):
        report, rows = self._run("the parse_frame path is wrong")
        self.assertEqual(report["ambiguous_tokens"], 1)
        self.assertEqual(report["proposed"], 0)

    def test_the_model_resolves_an_ambiguous_token(self):
        gen = lambda prompts: [{"text": "2", "ok": True} for _ in prompts]  # noqa: E731
        report, rows = self._run("the parse_frame path is wrong", gen=gen)
        self.assertEqual(report["proposed"], 1)
        self.assertEqual(rows[0]["value"][0]["symbol_id"], "sym3")

    def test_a_model_answer_of_zero_declines_rather_than_linking(self):
        gen = lambda prompts: [{"text": "0", "ok": True} for _ in prompts]  # noqa: E731
        report, _ = self._run("the parse_frame path is wrong", gen=gen)
        self.assertEqual(report["proposed"], 0)

    def test_an_out_of_range_choice_is_refused(self):
        gen = lambda prompts: [{"text": "99", "ok": True} for _ in prompts]  # noqa: E731
        report, _ = self._run("the parse_frame path is wrong", gen=gen)
        self.assertEqual(report["proposed"], 0)

    def test_prose_words_do_not_become_symbols(self):
        report, _ = self._run("there should always be a result under these values")
        self.assertEqual(report["proposed"], 0)
        self.assertEqual(report["ambiguous_tokens"], 0)

    def test_already_linked_findings_are_skipped(self):
        report, _ = self._run("the _qdrant_upsert path", linked=[("f1", "sym1")])
        self.assertEqual(report["candidates"], 0)
        self.assertEqual(report["proposed"], 0)

    def test_calibrate_scores_against_the_existing_edges(self):
        report, rows = self._run("the _qdrant_upsert path", calibrate=True,
                                 linked=[("f1", "sym1")])
        self.assertEqual(report["checked"], 1)
        self.assertEqual(report["mean_precision"], 1.0)
        self.assertEqual(report["any_correct_rate"], 1.0)
        self.assertEqual(rows, [], "calibration writes no proposals")

    def test_calibrate_counts_a_wrong_link_as_zero(self):
        report, _ = self._run("the EskfFusion update", calibrate=True,
                              linked=[("f1", "sym1")])
        self.assertEqual(report["checked"], 1)
        self.assertEqual(report["mean_precision"], 0.0)

    def test_an_unreadable_graph_degrades(self):
        def boom():
            raise RuntimeError("locked")
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            _corpus(tmp, {"inv": [_f("f1", text="x")]})
            report = groom.pass_codelink(memory_dir=tmp, groom_dir=tmp / "_groom",
                                         symbols_fn=boom, linked_fn=lambda: [])
        self.assertEqual(report["status"], "degraded")


class TestDistinctiveness(unittest.TestCase):
    """A bare lowercase word that happens to name a symbol is not evidence that
    the author meant the code. The first live calibration linked `device`, `roll`
    and `train` to real symbols on exactly that mistake."""

    def test_bare_words_are_rejected(self):
        for tok in ("device", "position", "confirmed", "roll", "train", "report",
                    "baseline", "remaining", "consumer", "trigger", "refusal"):
            self.assertFalse(groom._is_distinctive(tok), tok)

    def test_structured_identifiers_are_accepted(self):
        for tok in ("_qdrant_upsert", "disarmBeam", "SensorCollectionService",
                    "schroederRt60Ms", "estimateRt60ApproxMs", "parse_frame"):
            self.assertTrue(groom._is_distinctive(tok), tok)

    def test_a_long_lowercase_identifier_still_counts(self):
        self.assertTrue(groom._is_distinctive("triangulationsolver"))
        self.assertFalse(groom._is_distinctive("triangulate"))


# --- index pass vs. a concurrent memory_demote --------------------------------
#
# memory_demote (mcp/server.py _change_finding_tier) rewrites every row of the
# finding to tier=cold under the investigation's .lock, then deletes the Qdrant
# point outside it. pass_index decides eligibility from a snapshot taken before
# it scrolls the index, so without a re-check a demotion landing after the
# snapshot is undone by the re-upsert.

_inv_store = None


def _load_inv_store():
    global _inv_store
    if _inv_store is None:
        sys.path.insert(0, str(_SCRIPTS.parent / "mcp"))
        import inv_store
        _inv_store = inv_store
    return _inv_store


def _demote(inv_dir, fid, points):
    """What _change_finding_tier does for new_tier=cold: rewrite all rows, delete the point."""
    path = inv_dir / "findings.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    with open(path, "w") as fh:
        for r in rows:
            if r.get("id") == fid:
                r = {**r, "tier": "cold"}
            fh.write(json.dumps(r) + "\n")
    points.discard(fid)


def _lock_held(inv_dir):
    """True when another holder has inv_dir/.lock (probed with a fresh handle)."""
    inv_store = _load_inv_store()
    try:
        with inv_store._locked_file(inv_dir / ".lock", "a+", exclusive=True, timeout_s=0.05):
            return False
    except inv_store.StoreBusyError:
        return True


class _Index:
    """A Qdrant stand-in that keeps the point set, so the end state can be asserted."""

    def __init__(self, points, on_scroll=None):
        self.points = set(points)
        self._on_scroll = on_scroll
        self.deletes = []

    def scroll(self, offset=None, **_kw):
        if self._on_scroll is not None:
            hook, self._on_scroll = self._on_scroll, None
            hook()
        return [_Point(i) for i in sorted(self.points)], None

    def delete(self, collection_name, points_selector, **_kw):
        # A plain id list, which QdrantClient.delete accepts as points_selector.
        assert isinstance(points_selector, list), points_selector
        ids = [str(p) for p in points_selector]
        self.deletes.append((collection_name, ids))
        self.points.difference_update(ids)


def _index_ops(monkeypatch, index, upsert):
    fake_ops = mock.Mock()
    fake_ops._retention_days.return_value = 0
    fake_ops._get_qdrant.return_value = (index, "loci_memory")
    fake_ops._qdrant_client_readonly.return_value = fake_ops._get_qdrant.return_value
    fake_ops._qdrant_upsert.side_effect = upsert
    monkeypatch.setitem(sys.modules, "qdrant_ops", fake_ops)
    # CI's script-test job has no qdrant_client: the pass must not need it.
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", None)


def _backdate(inv_dir, seconds=60):
    """Make the investigation's logs look settled: written a minute ago."""
    import time as _time
    old = _time.time_ns() - seconds * 1_000_000_000
    for name in ("findings.jsonl", "retractions.jsonl"):
        if (inv_dir / name).exists():
            os.utime(inv_dir / name, ns=(old, old))


def test_index_skips_a_finding_demoted_after_the_snapshot(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "demoted", "text": "demoted between snapshot and upsert", "tier": "warm"},
        {"id": "stays-warm", "text": "warm twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([], on_scroll=lambda: _demote(root / "inv", "demoted", index.points))
    upserts = []

    def upsert(pid, text, payload):
        upserts.append((pid, payload["tier"]))
        index.points.add(pid)
        return True

    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert upserts == [("stays-warm", "warm")]
    assert index.points == {"stays-warm"}
    assert index.deletes == []
    assert report == {
        "pass": "index", "on_disk": 2, "eligible": 2, "cold": 0, "retracted": 0,
        "indexed": 0, "missing": 2, "applied": 1, "failed": 0,
        "skipped_now_cold": 1, "skipped_now_retracted": 0, "skipped_now_gone": 0,
        "rolled_back_now_cold": 0, "flagged_now_retracted": 0, "rolled_back_now_gone": 0,
        "status": "ok", "coverage": 0.0,
        "indexed_eligible": 0, "foreign_points": 0, "cap": 2000, "backlog": 0,
        "unindexable": 0, "unindexable_ids": [],
    }


def test_index_removes_its_own_upsert_when_a_demotion_lands_during_it(monkeypatch, tmp_path):
    # The tier re-check passed (still warm), then memory_demote rewrote the row
    # and deleted the point while the embedding ran; the stale upsert lands last.
    root = _corpus(tmp_path, {"inv": [
        {"id": "demoted", "text": "demoted during the upsert", "tier": "warm"},
        {"id": "stays-warm", "text": "warm twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([])
    lock_during_upsert = []

    def upsert(pid, text, payload):
        lock_during_upsert.append((pid, _lock_held(root / "inv")))
        if pid == "demoted":
            _demote(root / "inv", "demoted", index.points)
        index.points.add(pid)
        return True

    lock_during_delete = []
    real_delete = index.delete

    def delete(collection_name, points_selector, **kw):
        lock_during_delete.append(_lock_held(root / "inv"))
        return real_delete(collection_name, points_selector, **kw)

    index.delete = delete
    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert index.points == {"stays-warm"}
    assert index.deletes == [("loci_memory", ["demoted"])]
    # The embedding runs without the investigation lock (store calls time out at
    # 1.5 s); the compensating delete runs under it, so a promote cannot slip in
    # between the tier check and the delete.
    assert lock_during_upsert == [("demoted", False), ("stays-warm", False)]
    assert lock_during_delete == [True]
    assert report == {
        "pass": "index", "on_disk": 2, "eligible": 2, "cold": 0, "retracted": 0,
        "indexed": 0, "missing": 2, "applied": 1, "failed": 0,
        "skipped_now_cold": 0, "skipped_now_retracted": 0, "skipped_now_gone": 0,
        "rolled_back_now_cold": 1, "flagged_now_retracted": 0, "rolled_back_now_gone": 0,
        "status": "ok", "coverage": 0.0,
        "indexed_eligible": 0, "foreign_points": 0, "cap": 2000, "backlog": 0,
        "unindexable": 0, "unindexable_ids": [],
    }


def test_index_rechecks_the_latest_row_for_the_finding(monkeypatch, tmp_path):
    # Duplicate rows for one id: the last one is the current state, both ways.
    root = _corpus(tmp_path, {"inv": [
        {"id": "now-cold", "text": "first row warm", "tier": "warm"},
        {"id": "now-warm", "text": "first row cold", "tier": "cold"},
        {"id": "now-cold", "text": "last row cold", "tier": "cold"},
        {"id": "now-warm", "text": "last row warm", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append((pid, text)) or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert upserts == [("now-warm", "last row warm")]
    assert index.points == {"now-warm"}
    assert (report["on_disk"], report["eligible"], report["cold"], report["applied"],
            report["skipped_now_cold"]) == (2, 1, 1, 1, 0)


def test_index_does_not_write_into_a_locked_investigation(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {
        "busy": [{"id": "in-busy", "text": "investigation held by a writer", "tier": "warm"}],
        "free": [{"id": "in-free", "text": "unlocked twin", "tier": "warm"}],
    })
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    monkeypatch.setattr(groom, "_INDEX_LOCK_TIMEOUT_S", 0.05)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    inv_store = _load_inv_store()
    with inv_store._locked_file(root / "busy" / ".lock", "a+", exclusive=True):
        report = groom.pass_index(apply=True)

    assert upserts == ["in-free"]
    assert index.points == {"in-free"}
    assert (report["applied"], report["failed"], report["status"]) == (1, 1, "degraded")


def test_index_skips_a_finding_whose_row_vanished_after_the_snapshot(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "vanished", "text": "row removed after the snapshot", "tier": "warm"},
        {"id": "kept", "text": "kept twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    path = root / "inv" / "findings.jsonl"

    def drop_row():
        rows = [line for line in path.read_text().splitlines() if '"vanished"' not in line]
        path.write_text("\n".join(rows) + "\n")

    index = _Index([], on_scroll=drop_row)
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert upserts == ["kept"]
    assert (report["applied"], report["skipped_now_gone"], report["skipped_now_cold"],
            report["status"]) == (1, 1, 0, "ok")


def _retract(inv_dir, fid, active=True):
    """What memory_retract / memory_restore append to retractions.jsonl."""
    with open(inv_dir / "retractions.jsonl", "a") as fh:
        fh.write(json.dumps({"finding_id": fid, "ts": "2026-12-17T00:00:00+00:00",
                             "active": active}) + "\n")


def test_index_never_reindexes_a_retracted_finding(monkeypatch, tmp_path):
    # memory_retract keeps the point and flags its payload; a re-upsert from the
    # JSONL row would write the point back without the flag.
    root = _corpus(tmp_path, {
        "inv": [
            {"id": "retracted", "text": "a retracted hallucination", "tier": "warm"},
            {"id": "restored", "text": "retracted then restored", "tier": "warm"},
            {"id": "live", "text": "live twin", "tier": "warm"},
        ],
        "other": [{"id": "same-id-elsewhere", "text": "retracted only in inv", "tier": "warm"}],
    })
    _retract(root / "inv", "retracted")
    _retract(root / "inv", "restored")
    _retract(root / "inv", "restored", active=False)
    _retract(root / "inv", "same-id-elsewhere")
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)

    dry = groom.pass_index()
    assert (dry["on_disk"], dry["eligible"], dry["cold"], dry["retracted"], dry["missing"]) == \
        (4, 3, 0, 1, 3)

    report = groom.pass_index(apply=True)
    assert upserts == ["restored", "live", "same-id-elsewhere"]
    assert index.points == {"restored", "live", "same-id-elsewhere"}
    assert (report["applied"], report["failed"], report["status"]) == (3, 0, "ok")


def test_index_handles_a_retraction_racing_the_pass(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "before-upsert", "text": "retracted after the snapshot", "tier": "warm"},
        {"id": "during-upsert", "text": "retracted while embedding", "tier": "warm"},
        {"id": "live", "text": "live twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([], on_scroll=lambda: _retract(root / "inv", "before-upsert"))
    flags = []
    index.set_payload = lambda collection_name, payload, points, **kw: flags.append(
        (collection_name, payload, list(points)))
    upserts = []

    def upsert(pid, text, payload):
        upserts.append(pid)
        if pid == "during-upsert":
            _retract(root / "inv", "during-upsert")
        index.points.add(pid)
        return True

    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert upserts == ["during-upsert", "live"]
    # The point written mid-retraction is flagged the way memory_retract flags one.
    assert index.points == {"during-upsert", "live"}
    assert index.deletes == []
    assert flags == [("loci_memory", {"retracted": True, "retracted_at": "2026-12-17T00:00:00+00:00"},
                      ["during-upsert"])]
    assert (report["applied"], report["skipped_now_retracted"], report["flagged_now_retracted"],
            report["failed"], report["status"]) == (1, 1, 1, 0, "ok")


# --- review fixes: bounded lock spans, cache keys, per-finding errors ----------


def _parse_recorder(monkeypatch, name, inv_dir):
    """Wrap a groom parser; record (file name, whether inv_dir/.lock was held)."""
    real = getattr(groom, name)
    calls = []

    def wrapper(path):
        calls.append((path.name, _lock_held(inv_dir)))
        return real(path)

    monkeypatch.setattr(groom, name, wrapper)
    return calls


def test_index_parses_an_unchanged_investigation_once_and_never_under_the_lock(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": f"w{i}", "text": f"warm finding {i}", "tier": "warm"} for i in range(4)]})
    _retract(root / "inv", "unrelated-id")
    _backdate(root / "inv")
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    f_calls = _parse_recorder(monkeypatch, "_parse_findings_file", root / "inv")
    r_calls = _parse_recorder(monkeypatch, "_parse_retractions_file", root / "inv")
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert upserts == ["w0", "w1", "w2", "w3"]
    assert f_calls == [("findings.jsonl", False)]
    assert r_calls == [("retractions.jsonl", False)]
    assert (report["applied"], report["failed"], report["status"]) == (4, 0, "ok")


def test_index_reparses_an_investigation_that_changed_during_the_pass(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "w0", "text": "first", "tier": "warm"},
        {"id": "w1", "text": "second", "tier": "warm"},
    ]})
    _backdate(root / "inv")
    # The append grows the file, so the key changes; no racy-window re-parse needed.
    monkeypatch.setattr(groom, "_RACY_WINDOW_NS", 0)
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    f_calls = _parse_recorder(monkeypatch, "_parse_findings_file", root / "inv")
    index = _Index([])
    upserts = []

    def upsert(pid, text, payload):
        upserts.append(pid)
        if pid == "w0":  # a live store lands in the same investigation
            with open(root / "inv" / "findings.jsonl", "a") as fh:
                fh.write(json.dumps({"id": "new", "text": "stored mid-pass", "tier": "warm"}) + "\n")
        index.points.add(pid)
        return True

    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert upserts == ["w0", "w1"]
    assert f_calls == [("findings.jsonl", False), ("findings.jsonl", False)]
    assert (report["applied"], report["failed"]) == (2, 0)


def test_index_sees_a_retraction_appended_within_the_same_mtime(monkeypatch, tmp_path):
    # An mtime-only cache key misses an append that keeps the mtime; size must count.
    root = _corpus(tmp_path, {"inv": [
        {"id": "retracted-mid-upsert", "text": "retracted while embedding", "tier": "warm"},
        {"id": "live", "text": "live twin", "tier": "warm"},
    ]})
    _retract(root / "inv", "unrelated-id")
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    log = root / "inv" / "retractions.jsonl"
    index = _Index([])
    mtimes = []
    flags = []
    index.set_payload = lambda collection_name, payload, points, **kw: flags.append(
        (collection_name, payload, list(points)))

    def upsert(pid, text, payload):
        if pid == "retracted-mid-upsert":
            st = os.stat(log)
            _retract(root / "inv", pid)
            os.utime(log, ns=(st.st_atime_ns, st.st_mtime_ns))
            mtimes.append((st.st_mtime_ns, os.stat(log).st_mtime_ns))
        index.points.add(pid)
        return True

    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert len(mtimes) == 1 and mtimes[0][0] == mtimes[0][1]  # the append kept the mtime
    assert flags == [("loci_memory", {"retracted": True, "retracted_at": "2026-12-17T00:00:00+00:00"},
                      ["retracted-mid-upsert"])]
    assert index.deletes == []
    assert (report["applied"], report["flagged_now_retracted"], report["failed"]) == (1, 1, 0)


def test_index_unreadable_retraction_log_fails_only_its_investigation(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {
        "broken": [{"id": "in-broken", "text": "retraction log unreadable", "tier": "warm"}],
        "fine": [{"id": "in-fine", "text": "readable twin", "tier": "warm"}],
    })
    (root / "broken" / "retractions.jsonl").mkdir()  # opening it raises an OSError
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert upserts == ["in-fine"]
    assert (report["applied"], report["failed"], report["status"]) == (1, 1, "degraded")
    assert report["retractions_unreadable"] == ["broken"]


def test_index_upserts_the_current_row_not_the_snapshot(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "promoted", "text": "promoted after the snapshot", "tier": "warm"},
        {"id": "unchanged", "text": "unchanged twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    path = root / "inv" / "findings.jsonl"

    def promote():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        path.write_text("".join(json.dumps({**r, "tier": "hot"} if r["id"] == "promoted" else r) + "\n"
                                for r in rows))

    index = _Index([], on_scroll=promote)
    payloads = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: payloads.append((pid, payload["tier"])) or True)
    groom.pass_index(apply=True)

    assert payloads == [("promoted", "hot"), ("unchanged", "warm")]


def test_index_failed_upsert_is_not_rolled_back(monkeypatch, tmp_path):
    root = _corpus(tmp_path, {"inv": [
        {"id": "failed-then-demoted", "text": "upsert fails, then demoted", "tier": "warm"},
        {"id": "ok-then-demoted", "text": "upsert lands, then demoted", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    index = _Index([])

    def upsert(pid, text, payload):
        _demote(root / "inv", pid, index.points)
        if pid == "ok-then-demoted":
            index.points.add(pid)
            return True
        return False

    _index_ops(monkeypatch, index, upsert)
    report = groom.pass_index(apply=True)

    assert index.deletes == [("loci_memory", ["ok-then-demoted"])]
    assert index.points == set()
    assert (report["applied"], report["failed"], report["rolled_back_now_cold"]) == (0, 1, 1)


def test_index_sees_a_same_size_rewrite_within_one_timestamp_tick(monkeypatch, tmp_path):
    # warm -> cold keeps the size; rewritten in place the inode stays, and on a
    # coarse clock the mtime can too. A log written moments before it was parsed
    # is not trusted from the cache. The pass now waits such a log out of the racy
    # window before its locked check, so the same-tick rewrite lands inside that
    # wait (groom's clock is faked so the wait is deterministic and instant); a
    # rewrite after the wait gets a later mtime, which changes the key.
    import time as _time
    root = _corpus(tmp_path, {"inv": [
        {"id": "demoted", "text": "demoted in place", "tier": "warm"},
        {"id": "stays-warm", "text": "warm twin", "tier": "warm"},
    ]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    path = root / "inv" / "findings.jsonl"
    index = _Index([])
    keys = []

    class _Clock:
        def __init__(self):
            self.now = _time.time_ns()

        def time_ns(self):
            return self.now

        def sleep(self, s):
            if not keys:  # the rewrite, in the same timestamp tick as the parse
                before = os.stat(path)
                path.write_text(path.read_text().replace('"tier": "warm"}', '"tier": "cold"}', 1))
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                after = os.stat(path)
                keys.append(((before.st_ino, before.st_mtime_ns, before.st_size),
                             (after.st_ino, after.st_mtime_ns, after.st_size)))
            self.now += int(s * 1e9)

    monkeypatch.setattr(groom, "time", _Clock())
    upserts = []
    _index_ops(monkeypatch, index, lambda pid, text, payload: upserts.append(pid)
               or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert len(keys) == 1 and keys[0][0] == keys[0][1]  # the file key did not change
    assert upserts == ["stays-warm"]
    assert index.points == {"stays-warm"}
    assert (report["applied"], report["skipped_now_cold"], report["failed"]) == (1, 1, 0)


# --- delta review of #568: bounded settle waits ---------------------------------

_TICK_NS = 100  # NTFS keeps mtimes in 100 ns ticks; the fake clock ticks the same way


class _FakeClock:
    """groom's `time`: sleep advances `now` (rounded up to a tick) and records the ns asked for.

    `on_sleep(now)` runs after each advance, so a test can play a writer.
    """

    def __init__(self, start_ns, on_sleep=None):
        self.now = start_ns
        self.sleeps = []
        self._on_sleep = on_sleep

    def time_ns(self):
        return self.now

    def sleep(self, s):
        ns = round(s * 1e9)
        self.sleeps.append(ns)
        self.now += -(-ns // _TICK_NS) * _TICK_NS
        if self._on_sleep is not None:
            self._on_sleep(self.now)


def _clock_start():
    import time as _time
    return _time.time_ns() // 1_000_000_000 * 1_000_000_000


def _set_mtime(path, ns):
    os.utime(path, ns=(ns, ns))


def _settle_fixture(monkeypatch, tmp_path, mtime_offset_ns):
    root = _corpus(tmp_path, {"inv": [{"id": "w0", "text": "warm", "tier": "warm"}]})
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    clock = _FakeClock(_clock_start())
    _set_mtime(root / "inv" / "findings.jsonl", clock.now + mtime_offset_ns)
    monkeypatch.setattr(groom, "time", clock)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    return clock, upserts


def test_index_does_not_wait_on_a_log_whose_mtime_is_in_the_future(monkeypatch, tmp_path):
    # Reproduced in review: an mtime 1 h ahead made the pass sleep 3602 s. Waiting
    # cannot take such a log out of the racy window, so the pass does not wait.
    clock, upserts = _settle_fixture(monkeypatch, tmp_path, 3600 * 1_000_000_000)
    report = groom.pass_index(apply=True)
    assert clock.sleeps == []
    assert upserts == ["w0"]
    assert (report["applied"], report["failed"], report["status"]) == (1, 0, "ok")


def test_index_waits_a_recent_past_log_out_of_the_racy_window(monkeypatch, tmp_path):
    # Twin of the future-mtime test: written 0.5 s before the clock, the log is
    # waited out once, exactly to the end of the 2 s window (+1 ns, the boundary
    # `_get` still counts as racy).
    clock, upserts = _settle_fixture(monkeypatch, tmp_path, -500_000_000)
    report = groom.pass_index(apply=True)
    assert clock.sleeps == [1_500_000_001]
    assert upserts == ["w0"]
    assert (report["applied"], report["failed"], report["status"]) == (1, 0, "ok")


def test_index_settles_a_constantly_written_investigation_once_per_pass(monkeypatch, tmp_path):
    # Reproduced in review: 20 findings in one hot investigation slept 240 s
    # (3 rounds x ~2 s, twice per finding). Each investigation gets one settle per
    # pass; after that its racy re-parse is accepted under the lock. Two hot
    # investigations pin "per investigation", not "per pass": 2 x 3 rounds.
    # The total is exact, so an unbounded loop fails here instead of hanging.
    root = _corpus(tmp_path, {
        "hot-a": [{"id": f"a{i}", "text": f"a {i}", "tier": "warm"} for i in range(4)],
        "hot-b": [{"id": f"b{i}", "text": f"b {i}", "tier": "warm"} for i in range(4)],
    })
    monkeypatch.setattr(groom, "MEMORY_DIR", root)
    logs = [root / inv / "findings.jsonl" for inv in ("hot-a", "hot-b")]

    def writer(now):  # both logs are written again at every moment the pass looks
        for log in logs:
            _set_mtime(log, now)

    clock = _FakeClock(_clock_start(), on_sleep=writer)
    writer(clock.now)
    monkeypatch.setattr(groom, "time", clock)
    index = _Index([])
    upserts = []
    _index_ops(monkeypatch, index,
               lambda pid, text, payload: upserts.append(pid) or index.points.add(pid) or True)
    report = groom.pass_index(apply=True)

    assert clock.sleeps == [2_000_000_001] * 6
    assert sum(clock.sleeps) == 12_000_000_006
    assert sorted(upserts) == ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"]
    assert (report["applied"], report["failed"], report["status"]) == (8, 0, "ok")
