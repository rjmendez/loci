"""investigation_search_fast reads every findings.jsonl in one DuckDB query; one bad file must not fail it."""
import json
import uuid

import pytest

pytest.importorskip("duckdb")

from loci.analytics import cross_investigation_search, cross_investigation_stats


def _row(i, text):
    return json.dumps({"id": i, "type": "observed", "text": text, "ts": "2026-10-29T01:02:45+00:00"})


def _write(root, investigation, lines):
    d = root / investigation
    d.mkdir()
    (d / "findings.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _found(root, query):
    return sorted((r["investigation_id"], r["text"]) for r in cross_investigation_search(query_text=query, memory_dir=root))


def test_a_torn_line_does_not_fail_the_search(tmp_path):
    _write(tmp_path, "torn", [_row(str(uuid.uuid4()), "zebra before"),
                              'mails": ["a@example.org"], "urls": []}}',
                              _row(str(uuid.uuid4()), "zebra after")])
    _write(tmp_path, "whole", [_row(str(uuid.uuid4()), "zebra elsewhere")])
    assert _found(tmp_path, "zebra") == [("torn", "zebra after"), ("torn", "zebra before"), ("whole", "zebra elsewhere")]
    assert cross_investigation_stats(memory_dir=tmp_path)["total_findings"] == 3


def test_a_torn_line_is_not_listed_as_an_empty_finding(tmp_path):
    _write(tmp_path, "torn", ['"urls": []}}', _row(str(uuid.uuid4()), "zebra")])
    assert [r["text"] for r in cross_investigation_search(memory_dir=tmp_path)] == ["zebra"]


def test_a_late_non_uuid_id_does_not_fail_the_search(tmp_path):
    # DuckDB samples 20480 rows by default; the odd id sits after them.
    lines = [_row(str(uuid.uuid4()), "filler") for _ in range(21_000)]
    lines.append(_row("browser-analysis-20261029", "zebra late"))
    _write(tmp_path, "big", lines)
    rows = cross_investigation_search(query_text="zebra", memory_dir=tmp_path)
    assert [(r["id"], r["text"]) for r in rows] == [("browser-analysis-20261029", "zebra late")]
