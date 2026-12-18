"""Tests for advisory LLM wiring-obligation scanning."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import server  # noqa: E402
import wiring_obligation_scan as W  # noqa: E402


def _json(result: str) -> dict:
    return json.loads(result)


def _gen_fn(text=None, *, ok=True, why=None):
    def _fn(prompt, model="", fmt=None, max_tokens=256, temperature=0.0, keep_alive="30m"):
        assert fmt == "json"
        assert "Code to inspect:" in prompt
        if not ok:
            return {"text": text or "", "ok": False, "model": model, "why": why or "not ok"}
        return {"text": text or "", "ok": True, "model": model}

    return _fn


def test_detects_clear_undeclared_obligation_pattern():
    result = W.scan(
        """
class LeaseManager:
    def acquire(self):
        \"\"\"Acquire the lease. Caller must call release() in a finally block.\"\"\"
        self._lock.acquire()
        self._leased = True
        return self
""",
        path="lease_manager.py",
        gen_fn=_gen_fn(
            """{
  "candidates": [
    {
      "description": "LeaseManager.acquire() acquires a lease that callers must later release().",
      "evidence_excerpt": "Caller must call release() in a finally block.\\nself._lock.acquire()",
      "confidence": "high",
      "suggested_declare_args": {
        "class_name": "LeaseManager",
        "method_name": "acquire",
        "expected_effect": "release the acquired lease by calling release()"
      }
    }
  ]
}"""
        ),
    )

    assert result["degraded"] is False
    assert result["error"] is None
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["confidence"] == "high"
    assert "release()" in candidate["description"]
    assert candidate["suggested_declare_args"] == {
        "class_name": "LeaseManager",
        "method_name": "acquire",
        "expected_effect": "release the acquired lease by calling release()",
    }


def test_returns_empty_for_clean_code_with_no_implicit_obligations():
    result = W.scan(
        """
def add(a, b):
    return a + b
""",
        path="math_utils.py",
        gen_fn=_gen_fn('{"candidates": []}'),
    )

    assert result == {"candidates": [], "degraded": False, "error": None}


def test_model_error_fails_open():
    def _boom(*args, **kwargs):
        raise RuntimeError("connection refused")

    result = W.scan("def noop():\n    pass\n", gen_fn=_boom)
    assert result["candidates"] == []
    assert result["degraded"] is True
    assert "generate() raised" in result["error"]


_TOGGLE_CANDIDATES = json.dumps({"candidates": [{
    "description": "Toggle.enable() sets a flag that callers must later disable().",
    "evidence_excerpt": "# caller must later disable() this flag",
    "confidence": "high",
    "suggested_declare_args": {
        "class_name": "Toggle",
        "method_name": "enable",
        "expected_effect": "call disable() to clear the enabled flag",
    },
}]})


def test_scan_has_no_wiring_store_side_effects(monkeypatch):
    """The scan returns a real candidate (scripted model) and still writes nothing.

    Without an injected model the hermetic env yields 0 candidates, so an
    auto-declare of every candidate could not be observed; here there is one.
    """
    from loci_fakes import fake_lazy_generate

    gen = fake_lazy_generate(lambda _prompt: {"text": _TOGGLE_CANDIDATES, "ok": True, "model": "fake"})
    monkeypatch.setattr(W, "_lazy_generate", gen)
    tmp = tempfile.TemporaryDirectory()
    orig = server.MEMORY_DIR
    try:
        server.MEMORY_DIR = Path(tmp.name)
        inv_id = "wiring-scan-no-side-effects"
        server.investigation_start(investigation_id=inv_id, title="scan side effects")
        inv_dir = server.MEMORY_DIR / inv_id
        before = {p.name: p.read_bytes() for p in inv_dir.iterdir() if p.is_file()}

        result = _json(server.wiring_obligation_scan(
            content="""
class Toggle:
    def enable(self):
        # caller must later disable() this flag
        self.enabled = True
""",
            path="toggle.py",
        ))

        after = {p.name: p.read_bytes() for p in inv_dir.iterdir() if p.is_file()}
        listed = _json(server.wiring_obligation_list(investigation_id=inv_id))

        assert len(gen.prompts) == 1
        assert "Code to inspect:" in gen.prompts[0]
        assert result["degraded"] is False
        assert [c["suggested_declare_args"]["class_name"] for c in result["candidates"]] == ["Toggle"]
        # Advisory only: no file in the investigation changed, nothing declared.
        assert before == after
        assert listed["unresolved_count"] == 0
        assert listed["obligations"] == []
    finally:
        server.MEMORY_DIR = orig
        tmp.cleanup()


def test_declare_is_visible_to_the_list_used_above(tmp_path, monkeypatch):
    """Positive twin: the same list call does see a declared obligation, so the
    empty list above means "not declared", not "the list is blind"."""
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    inv_id = "wiring-scan-twin"
    server.investigation_start(investigation_id=inv_id, title="declare twin")
    declared = _json(server.wiring_obligation_declare(
        investigation_id=inv_id, class_name="Toggle", method_name="enable",
        expected_effect="call disable() to clear the enabled flag",
    ))
    listed = _json(server.wiring_obligation_list(investigation_id=inv_id))
    assert listed["unresolved_count"] == 1
    assert [o["id"] for o in listed["obligations"]] == [declared["finding_id"]]


def _write_rows(inv_dir, rows):
    with open(inv_dir / "findings.jsonl", "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_list_skips_access_rows_that_reuse_the_obligation_id(tmp_path, monkeypatch):
    """A legacy access row appended after the obligation reuses its id; reading
    newest-first it must not shadow the open obligation. _read_jsonl drops
    findings.jsonl access rows before the list tool sees them."""
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    inv_id = "wiring-list-access"
    server.investigation_start(investigation_id=inv_id, title="access rows")
    declared = _json(server.wiring_obligation_declare(
        investigation_id=inv_id, class_name="Pub", method_name="send",
        expected_effect="publish to the bus",
    ))
    _write_rows(tmp_path / inv_id, [
        {"id": declared["finding_id"], "record_type": "access", "ts": "2026-12-18T00:00:00Z"},
        {"id": declared["finding_id"], "type": "access", "ts": "2026-12-18T00:00:01Z"},
    ])
    listed = _json(server.wiring_obligation_list(investigation_id=inv_id))
    assert listed["unresolved_count"] == 1
    assert [o["id"] for o in listed["obligations"]] == [declared["finding_id"]]


def test_list_counts_each_id_less_obligation(tmp_path, monkeypatch):
    """Records without an id cannot be deduplicated; each one counts."""
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    inv_id = "wiring-list-idless"
    server.investigation_start(investigation_id=inv_id, title="id-less")
    _write_rows(tmp_path / inv_id, [
        {"text": "first", "record_type": "gap", "tags": ["wiring_obligation"]},
        {"text": "second", "record_type": "gap", "tags": ["wiring_obligation"]},
        {"id": "", "text": "third", "record_type": "gap", "tags": ["wiring_obligation"]},
    ])
    listed = _json(server.wiring_obligation_list(investigation_id=inv_id))
    assert listed["unresolved_count"] == 3
    assert [o["text"] for o in listed["obligations"]] == ["first", "second", "third"]


def test_list_still_lets_a_resolution_shadow_its_obligation(tmp_path, monkeypatch):
    """Twin: real ids still dedup newest-first, so a resolved obligation drops out."""
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    inv_id = "wiring-list-resolved"
    server.investigation_start(investigation_id=inv_id, title="resolved")
    a = _json(server.wiring_obligation_declare(
        investigation_id=inv_id, class_name="A", method_name="m", expected_effect="x"))
    b = _json(server.wiring_obligation_declare(
        investigation_id=inv_id, class_name="B", method_name="m", expected_effect="y"))
    server.wiring_obligation_resolve(investigation_id=inv_id, finding_id=a["finding_id"],
                                     evidence="a.py:1")
    listed = _json(server.wiring_obligation_list(investigation_id=inv_id))
    assert listed["unresolved_count"] == 1
    assert [o["id"] for o in listed["obligations"]] == [b["finding_id"]]


@pytest.mark.parametrize("row", [[1, 2], 3, "text", None])
def test_list_skips_a_non_dict_row(tmp_path, monkeypatch, row):
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    inv_id = "wiring-list-nondict"
    server.investigation_start(investigation_id=inv_id, title="non-dict")
    declared = _json(server.wiring_obligation_declare(
        investigation_id=inv_id, class_name="Pub", method_name="send", expected_effect="x"))
    _write_rows(tmp_path / inv_id, [row])
    listed = _json(server.wiring_obligation_list(investigation_id=inv_id))
    assert listed["unresolved_count"] == 1
    assert [o["id"] for o in listed["obligations"]] == [declared["finding_id"]]
