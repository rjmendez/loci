"""The session-end hook and wiring_obligation_list count the same obligations.

scripts/hooks/session_end_sync.py runs outside the server (a standalone hook)
and re-implements the read, so each fixture here goes through both the hook's
_check_wiring_obligations and the server's wiring_obligation_list, from the same
directory resolution, and the two counts must match the known answer.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import inv_store  # noqa: E402
import legacy_env  # noqa: E402
import server  # noqa: E402

HOOK_PATH = Path(__file__).resolve().parents[2] / "scripts" / "hooks" / "session_end_sync.py"


@pytest.fixture(scope="module")
def hook():
    spec = importlib.util.spec_from_file_location("_session_end_sync_parity", HOOK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gap(fid, text, **extra):
    return {"id": fid, "text": text, "record_type": "gap", "type": "gap",
            "tags": ["wiring_obligation"], **extra}


def _dumps(rec) -> str:
    return rec if isinstance(rec, str) else json.dumps(rec, ensure_ascii=False)


FIXTURES = {
    "non_ascii": ("\n".join(_dumps(r) for r in [
        _gap("a", "\u0101 wire \u2190 \u274c"), _gap("b", "\u0416 \u010d")]) + "\n", 2),
    "u2028_separator": ("\u2028".join(_dumps(r) for r in [_gap("a", "one"), _gap("b", "two")]) + "\n", 2),
    "u0085_separator": ("\u0085".join(_dumps(r) for r in [_gap("a", "one"), _gap("b", "two")]) + "\n", 2),
    "non_dict_rows": ("\n".join(_dumps(r) for r in [_gap("a", "kept"), "[1, 2]", "3", "null"]) + "\n", 1),
    "access_rows": ("\n".join(_dumps(r) for r in [
        _gap("a", "open"), {"id": "a", "record_type": "access"}, {"id": "a", "type": "access"}]) + "\n", 1),
    "id_less": ("\n".join(_dumps(r) for r in [
        {k: v for k, v in _gap("x", "first").items() if k != "id"},
        {k: v for k, v in _gap("x", "second").items() if k != "id"},
        _gap("", "third")]) + "\n", 3),
    "dedup_resolved": ("\n".join(_dumps(r) for r in [
        _gap("a", "resolved later"), _gap("b", "open"),
        {**_gap("a", "resolved later | RESOLVED: x"), "record_type": "observed", "type": "observed",
         "tags": ["wiring_obligation", "wiring_obligation_resolved"]}]) + "\n", 1),
    "undecodable_bytes": (b'{"id": "a", "text": "bad \xff", "record_type": "gap", '
                          b'"tags": ["wiring_obligation"]}\n', 1),
    # The server parses with orjson, which rejects these rows; stdlib json does not.
    "nan_row": (_dumps(_gap("a", "kept")) + "\n"
                + '{"id": "b", "text": "nan", "record_type": "gap", "tags": ["wiring_obligation"], "v": NaN}\n', 1),
    "lone_surrogate_row": (_dumps(_gap("a", "kept")) + "\n"
                           + '{"id": "b", "text": "lone \\ud800", "record_type": "gap", '
                             '"tags": ["wiring_obligation"]}\n', 1),
    "float_overflow_row": (_dumps(_gap("a", "kept")) + "\n"
                           + '{"id": "b", "text": "big", "record_type": "gap", '
                             '"tags": ["wiring_obligation"], "v": 1e400}\n', 1),
    "minus_float_overflow_row": (_dumps(_gap("a", "kept")) + "\n"
                                 + '{"id": "b", "text": "-big", "record_type": "gap", '
                                   '"tags": ["wiring_obligation"], "v": -1e400}\n', 1),
    "int_overflow_row": (_dumps(_gap("a", "kept")) + "\n"
                         + '{"id": "b", "text": "int", "record_type": "gap", '
                           '"tags": ["wiring_obligation"], "v": 2' + "0" * 308 + '}\n', 1),
    "max_double_int_row": (_dumps(_gap("a", "kept")) + "\n"
                           + '{"id": "b", "text": "max", "record_type": "gap", '
                             '"tags": ["wiring_obligation"], "v": 17976931348623157' + "0" * 292 + '}\n', 2),
    "surrogate_pair_row": (_dumps(_gap("a", "kept")) + "\n"
                           + '{"id": "b", "text": "pair \\ud83d\\ude00", "record_type": "gap", '
                             '"tags": ["wiring_obligation"], "v": 1e300}\n', 2),
}


def _hook_count(hook, inv) -> "int | None":
    payload = {}
    note = hook._check_wiring_obligations(inv, payload)
    if note is None:
        return None
    return payload.get("unresolved_wiring_obligations", 0)


@pytest.mark.parametrize("loader", ["default", "stdlib"])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_hook_and_list_tool_count_the_same(hook, tmp_path, monkeypatch, name, loader):
    """`stdlib` forces both sides onto their fallback parser, the one a python
    without orjson runs (WSL's python3; CI, which installs mcp `.[test]` and
    not the `perf` extra). Either way both must count what orjson counts."""
    content, expected = FIXTURES[name]
    if loader == "stdlib":
        monkeypatch.setattr(hook, "_findings_loads", hook._strict_json_loads)
        monkeypatch.setattr(inv_store, "_json_loads", inv_store._strict_json_loads)
    monkeypatch.delenv("LOCI_INVESTIGATIONS_DIR", raising=False)
    monkeypatch.setenv("LOCI_MEMORY_DIR", str(tmp_path))
    monkeypatch.setattr(server, "MEMORY_DIR", Path(legacy_env.memory_dir()))
    inv = f"parity-{name.replace('_', '-')}"
    server.investigation_start(investigation_id=inv, title=name)
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    (tmp_path / inv / "findings.jsonl").write_bytes(data)

    listed = json.loads(server.wiring_obligation_list(investigation_id=inv))
    assert listed["unresolved_count"] == expected
    assert _hook_count(hook, inv) == expected


@pytest.mark.parametrize("env", [
    {"LOCI_MEMORY_DIR": "mem"},
    {"HERMES_MEMORY_DIR": "hermes"},
    {"LOCI_MEMORY_DIR": "mem", "LOCI_INVESTIGATIONS_DIR": "hook-only"},
])
def test_hook_and_server_resolve_the_same_dir(hook, tmp_path, monkeypatch, env):
    """Both resolve through legacy_env.memory_dir() and the same variables; no
    variable moves only one of them."""
    for var in ("LOCI_MEMORY_DIR", "HERMES_MEMORY_DIR", "LOCI_INVESTIGATIONS_DIR"):
        monkeypatch.delenv(var, raising=False)
    for var, sub in env.items():
        monkeypatch.setenv(var, str(tmp_path / sub))
    assert Path(hook._investigations_dir()) == Path(legacy_env.memory_dir())


def _fresh_inv_store(monkeypatch, orjson_module):
    """inv_store loaded afresh with orjson importable or blocked."""
    monkeypatch.setitem(sys.modules, "orjson", orjson_module)
    spec = importlib.util.spec_from_file_location(
        "_inv_store_parity", Path(inv_store.__file__))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inv_store_falls_back_to_the_strict_parser_without_orjson(monkeypatch):
    mod = _fresh_inv_store(monkeypatch, None)
    assert mod._json_loads is mod._strict_json_loads
    with pytest.raises(ValueError, match="non-finite number"):
        mod._json_loads('{"v": NaN}')


def test_inv_store_prefers_orjson_when_importable(monkeypatch):
    """Twin: a recording stand-in for orjson is what _json_loads calls."""
    calls = []

    class _RecordingOrjson:
        @staticmethod
        def loads(b):
            calls.append(b)
            return {"parsed": b}

        @staticmethod
        def dumps(obj):
            return json.dumps(obj).encode("utf-8")

    mod = _fresh_inv_store(monkeypatch, _RecordingOrjson)
    assert mod._json_loads('{"v": NaN}') == {"parsed": '{"v": NaN}'}
    assert calls == ['{"v": NaN}']


@pytest.mark.parametrize("text", [
    '{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}', '{"v": 1e400}', '{"v": -1e400}',
    '{"v": 2' + "0" * 308 + '}', '{"t": "\\ud800"}', '{"t": "\\uDC00"}', '{"\\udc00": 1}',
    '{"t": ["ok", "\\ud83d"]}', '{"t": "raw \ud800"}',
])
def test_hook_and_server_strict_parsers_reject_the_same_rows(hook, text):
    with pytest.raises(ValueError, match="non-finite number|lone surrogate"):
        hook._strict_json_loads(text)
    with pytest.raises(ValueError, match="non-finite number|lone surrogate"):
        inv_store._strict_json_loads(text)


@pytest.mark.parametrize("text, expected", [
    ('{"v": 1.5e300, "n": -0}', {"v": 1.5e300, "n": 0}),
    ('{"v": 17976931348623157' + "0" * 292 + '}', {"v": 17976931348623157 * 10 ** 292}),
    ('{"t": "pair \\ud83d\\ude00", "u": "\\uDBFF\\uDFFF"}', {"t": "pair \U0001F600", "u": "\U0010ffff"}),
    ('{"t": "raw \U0001F600 \u00e9"}', {"t": "raw \U0001F600 \u00e9"}),
    (b'{"t": "bytes"}', {"t": "bytes"}),
])
def test_hook_and_server_strict_parsers_accept_the_same_rows(hook, text, expected):
    """Twin: finite numbers, surrogate pairs and raw non-BMP text parse on both."""
    if not isinstance(text, bytes):
        assert hook._strict_json_loads(text) == expected
    assert inv_store._strict_json_loads(text) == expected
