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


def test_a_truncated_line_does_not_swallow_the_next_record(tmp_path):
    _write(tmp_path, "cut", ['{"id": "a", "tags": [', _row("b", "zebra next"), '{"id":', _row("c", "zebra last")])
    assert _found(tmp_path, "zebra") == [("cut", "zebra last"), ("cut", "zebra next")]
    assert cross_investigation_stats(memory_dir=tmp_path)["total_findings"] == 2


def test_non_objects_and_odd_values_leave_the_other_findings(tmp_path):
    odd = json.dumps({"text": "zebra no id", "resolution": 5, "record_type": 7})
    _write(tmp_path, "odd", ["5", '"x"', "[1,2]", odd, json.dumps({"id": "only-id"})])
    rows = cross_investigation_search(memory_dir=tmp_path)
    assert sorted((r["id"] or "", r["text"] or "") for r in rows) == [("", "zebra no id"), ("only-id", "")]
    assert cross_investigation_stats(memory_dir=tmp_path)["total_findings"] == 2


def test_a_dir_with_only_unreadable_lines_has_no_findings(tmp_path):
    _write(tmp_path, "junk", ['"urls": []}}', "{"])
    assert cross_investigation_search(memory_dir=tmp_path) == []
    assert cross_investigation_stats(memory_dir=tmp_path)["total_findings"] == 0


def test_text_with_a_literal_backslash_x01_is_kept(tmp_path):
    _write(tmp_path, "bin", [_row("a", r"zebra sends b'\x01\x02'")])
    assert _found(tmp_path, "zebra") == [("bin", r"zebra sends b'\x01\x02'")]


def test_timestamp_offsets_are_converted_to_utc(tmp_path):
    stamps = {"plus": "2026-10-29T01:02:45+02:00", "minus": "2026-10-29T01:02:45-07:00", "none": "2026-10-29T01:02:45"}
    _write(tmp_path, "tz", [json.dumps({"id": k, "text": "zebra", "ts": v}) for k, v in stamps.items()])
    rows = cross_investigation_search(memory_dir=tmp_path)
    assert [(r["id"], r["created_at"]) for r in rows] == [
        ("minus", "2026-10-29T08:02:45Z"), ("none", "2026-10-29T01:02:45Z"), ("plus", "2026-10-28T23:02:45Z")]


def test_a_late_non_uuid_id_does_not_fail_the_search(tmp_path):
    # DuckDB samples 20480 rows by default; the odd id sits after them.
    lines = [_row(str(uuid.uuid4()), "filler") for _ in range(21_000)]
    lines.append(_row("browser-analysis-20261029", "zebra late"))
    _write(tmp_path, "big", lines)
    rows = cross_investigation_search(query_text="zebra", memory_dir=tmp_path)
    assert [(r["id"], r["text"]) for r in rows] == [("browser-analysis-20261029", "zebra late")]
