"""Non-finite floats round-trip through the investigation store as null.

orjson writes NaN, Infinity and -Infinity as null and rejects them on read.
Without orjson, the stdlib writer emitted NaN, which the strict reader then
dropped as a corrupt row; a legacy manifest holding NaN made every manifest
read raise. The fallback writer now nulls non-finite floats as orjson does,
and the manifest loaders parse such a legacy file leniently (finding rows keep
the strict parse, for parity with the session-end hook).

Each test loads a fresh inv_store with orjson blocked, and the twins with the
real orjson (skipped where orjson is not installed: CI's MCP job installs the
`.[test]` extra, not `perf`).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import inv_store  # noqa: E402

NAN, INF = float("nan"), float("inf")
ROW = {"id": "a", "numeric_confidence": NAN, "nested": {"x": [INF, 1.5, -INF]},
       "pair": (1, NAN), "kept": 0.25}
ROW_READ_BACK = {"id": "a", "numeric_confidence": None, "nested": {"x": [None, 1.5, None]},
                 "pair": [1, None], "kept": 0.25}


def _fresh(monkeypatch, tmp_path, orjson_module):
    monkeypatch.setitem(sys.modules, "orjson", orjson_module)
    spec = importlib.util.spec_from_file_location("_inv_store_nonfinite", Path(inv_store.__file__))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.register(lambda: tmp_path)
    return mod


@pytest.fixture
def no_orjson(monkeypatch, tmp_path):
    return _fresh(monkeypatch, tmp_path, None)


@pytest.fixture
def with_orjson(monkeypatch, tmp_path):
    real = pytest.importorskip("orjson")
    return _fresh(monkeypatch, tmp_path, real)


# --- writes never emit NaN / Infinity -------------------------------------------

def test_fallback_append_writes_null_and_reads_the_row_back(no_orjson, tmp_path):
    path = tmp_path / "findings.jsonl"
    no_orjson._append_jsonl(path, ROW)
    assert path.read_bytes().decode("utf-8").splitlines() == [
        '{"id": "a", "numeric_confidence": null, "nested": {"x": [null, 1.5, null]}, '
        '"pair": [1, null], "kept": 0.25}']
    assert no_orjson._read_jsonl(path) == [ROW_READ_BACK]


def test_orjson_append_writes_null_and_reads_the_row_back(with_orjson, tmp_path):
    """Twin: orjson's own writer, the behaviour the fallback copies."""
    path = tmp_path / "findings.jsonl"
    with_orjson._append_jsonl(path, ROW)
    assert path.read_bytes().decode("utf-8").splitlines() == [
        '{"id":"a","numeric_confidence":null,"nested":{"x":[null,1.5,null]},'
        '"pair":[1,null],"kept":0.25}']
    assert with_orjson._read_jsonl(path) == [ROW_READ_BACK]


def test_fallback_dumps_keeps_finite_values_and_does_not_touch_the_input(no_orjson):
    row = {"f": 1e308, "neg": -0.5, "i": 7, "s": "NaN", "b": True, "n": None, "l": [0.0]}
    before = json.dumps(row)
    assert no_orjson._json_dumps(row) == (
        '{"f": 1e+308, "neg": -0.5, "i": 7, "s": "NaN", "b": true, "n": null, "l": [0.0]}')
    assert json.dumps(row) == before
    nan_row = {"v": NAN}
    no_orjson._json_dumps(nan_row)
    assert nan_row["v"] != nan_row["v"]  # still NaN: the caller's dict is not rewritten


# --- legacy manifests holding NaN load, with the value None ----------------------

LEGACY_MANIFEST = ('{"id": "inv1", "title": "t", "score": NaN, '
                   '"nested": {"v": [Infinity, -Infinity, 2.5]}}')
LEGACY_LOADED = {"id": "inv1", "title": "t", "score": None,
                 "nested": {"v": [None, None, 2.5]}, "owner": "", "acl": []}


def _write_manifest(tmp_path, text):
    d = tmp_path / "inv1"
    d.mkdir()
    (d / "manifest.json").write_text(text, encoding="utf-8")


@pytest.mark.parametrize("loader", ["_load_manifest", "_load_manifest_fresh"])
def test_fallback_loads_a_legacy_nan_manifest(no_orjson, tmp_path, loader):
    _write_manifest(tmp_path, LEGACY_MANIFEST)
    assert getattr(no_orjson, loader)("inv1") == LEGACY_LOADED


@pytest.mark.parametrize("loader", ["_load_manifest", "_load_manifest_fresh"])
def test_orjson_loads_a_legacy_nan_manifest(with_orjson, tmp_path, loader):
    """orjson rejects NaN outright; the manifest loader degrades the same way."""
    _write_manifest(tmp_path, LEGACY_MANIFEST)
    assert getattr(with_orjson, loader)("inv1") == LEGACY_LOADED


@pytest.mark.parametrize("loader", ["_load_manifest", "_load_manifest_fresh"])
def test_a_finite_manifest_loads_unchanged(no_orjson, tmp_path, loader):
    """Twin: nothing is nulled when nothing is non-finite."""
    _write_manifest(tmp_path, '{"id": "inv1", "score": 0.5, "owner": "me", "acl": ["x"]}')
    assert getattr(no_orjson, loader)("inv1") == {
        "id": "inv1", "score": 0.5, "owner": "me", "acl": ["x"]}


@pytest.mark.parametrize("loader", ["_load_manifest", "_load_manifest_fresh"])
def test_a_corrupt_manifest_still_raises(no_orjson, tmp_path, loader):
    """The lenient path is for non-finite numbers only, not for broken JSON."""
    _write_manifest(tmp_path, '{"id": "inv1", "title": ')
    with pytest.raises(json.JSONDecodeError, match="Expecting value"):
        getattr(no_orjson, loader)("inv1")


def test_findings_keep_the_strict_parse(no_orjson, tmp_path):
    """A NaN finding row is still dropped, as the hook drops it."""
    path = tmp_path / "findings.jsonl"
    path.write_bytes(b'{"id": "a", "v": NaN}\n{"id": "b", "v": 1}\n')
    assert no_orjson._read_jsonl(path) == [{"id": "b", "v": 1}]


# --- big integers: the one documented difference ---------------------------------

def test_fallback_keeps_an_integer_past_64_bits_exact(no_orjson):
    out = no_orjson._strict_json_loads('{"v": 18446744073709551617}')
    assert out == {"v": 18446744073709551617}
    assert type(out["v"]) is int


def test_orjson_reads_an_integer_past_64_bits_as_a_float(with_orjson):
    """Twin: orjson returns a double. Counts and filters do not depend on it."""
    out = with_orjson._json_loads('{"v": 18446744073709551617}')
    assert out == {"v": 1.8446744073709552e19}
    assert type(out["v"]) is float


# --- _save_manifest writes null too (it does not go through _json_dumps) ----------

@pytest.mark.parametrize("install", ["no_orjson", "with_orjson"])
def test_save_manifest_writes_null_for_a_non_finite_value(request, tmp_path, monkeypatch, install):
    mod = request.getfixturevalue(install)
    monkeypatch.setattr(mod, "_now", lambda: "2026-12-18T00:00:00+00:00")
    (tmp_path / "inv1").mkdir()
    manifest = {"id": "inv1", "metadata": {"x": NAN, "y": [INF, 0.5]}}
    mod._save_manifest(manifest)
    assert (tmp_path / "inv1" / "manifest.json").read_text(encoding="utf-8") == (
        '{\n  "id": "inv1",\n  "metadata": {\n    "x": null,\n    "y": [\n      null,\n'
        '      0.5\n    ]\n  },\n  "updated_at": "2026-12-18T00:00:00+00:00"\n}')
    expected = {"id": "inv1", "metadata": {"x": None, "y": [None, 0.5]},
                "updated_at": "2026-12-18T00:00:00+00:00", "owner": "", "acl": []}
    assert mod._load_manifest("inv1") == expected        # from the write-through cache
    assert mod._load_manifest_fresh("inv1") == expected  # from disk


@pytest.mark.parametrize("install", ["no_orjson", "with_orjson"])
def test_save_manifest_writes_finite_values_unchanged(request, tmp_path, monkeypatch, install):
    """Twin: finite values, and the same indented layout."""
    mod = request.getfixturevalue(install)
    monkeypatch.setattr(mod, "_now", lambda: "2026-12-18T00:00:00+00:00")
    (tmp_path / "inv1").mkdir()
    mod._save_manifest({"id": "inv1", "metadata": {"x": 1.5, "s": "NaN"}})
    assert (tmp_path / "inv1" / "manifest.json").read_text(encoding="utf-8") == (
        '{\n  "id": "inv1",\n  "metadata": {\n    "x": 1.5,\n    "s": "NaN"\n  },\n'
        '  "updated_at": "2026-12-18T00:00:00+00:00"\n}')
    assert mod._load_manifest_fresh("inv1") == {
        "id": "inv1", "metadata": {"x": 1.5, "s": "NaN"},
        "updated_at": "2026-12-18T00:00:00+00:00", "owner": "", "acl": []}


def test_a_circular_manifest_still_raises(no_orjson, tmp_path):
    """Only non-finite floats are nulled; any other dumps error still surfaces."""
    (tmp_path / "inv1").mkdir()
    loop = {"id": "inv1"}
    loop["self"] = loop
    with pytest.raises(ValueError, match="Circular reference detected"):
        no_orjson._save_manifest(loop)


def test_fallback_dumps_a_circular_row_still_raises(no_orjson):
    loop = {"id": "a"}
    loop["self"] = loop
    with pytest.raises(ValueError, match="Circular reference detected"):
        no_orjson._json_dumps(loop)
