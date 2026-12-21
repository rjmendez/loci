"""provenance: model resolution, step / node attribution through worker_map, the echo taint check."""
import pytest

from mlops.artex_distill import fixtures as F
from mlops.artex_distill.config import load_config, sha256_hex
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.fixtures import write_config
from mlops.artex_distill.provenance import (Attribution, UsageIndex, attribute_node, attribute_step,
                                            build_shingles, resolve_model, shingles, taint_check,
                                            write_shingles)

from ._util import cfg as make_cfg

PROVIDER_REG = '''
[[model]]
model = "fixture-hosted-sonnet"
class = "provider"
attested_by = "fixture"
evidence = {route_file = "f.yaml"}
'''


def _usage():
    return F.artex_tables()["llm_usage"]


def _step(worker, t, call_id=None):
    return {"id": 99, "worker": worker, "created_at": F.ts(t), "call_id": call_id}


# ------------------------------------------------------------------ resolve_model

def test_router_alias_resolves_to_unknown_ambiguous(tmp_path):
    c = make_cfg(tmp_path)
    assert resolve_model(F.ROUTER_MODEL, c) == Attribution("unknown", "ambiguous_router_alias",
                                                           sha256_hex(F.ROUTER_MODEL))


def test_local_open_weight_resolves_to_local_model(tmp_path):
    c = make_cfg(tmp_path)
    a = resolve_model(F.LOCAL_MODEL, c)
    assert a == Attribution("local_model", None, sha256_hex(F.LOCAL_MODEL))
    assert a.admissible is True


def test_provider_model_and_unregistered_are_excluded(tmp_path):
    c = make_cfg(tmp_path, model_registry=PROVIDER_REG)
    assert resolve_model("fixture-hosted-sonnet", c) == Attribution(
        "provider", "provider_model", sha256_hex("fixture-hosted-sonnet"))
    assert resolve_model("never-registered", c) == Attribution(
        "unknown", "unknown_model:unregistered", sha256_hex("never-registered"))
    assert resolve_model("", c) == Attribution("unknown", "unknown_model:unregistered", None)


def test_registry_entry_by_sha256_matches_the_exact_string(tmp_path):
    reg = f'''
[[model]]
model_sha256 = "{sha256_hex(F.LOCAL_MODEL)}"
class = "local_open_weight"
attested_by = "fixture"
evidence = {{route_file = "f.yaml"}}
'''
    c = make_cfg(tmp_path, model_registry=reg)
    assert resolve_model(F.LOCAL_MODEL, c).cls == "local_model"
    assert resolve_model(F.LOCAL_MODEL + " ", c).reason == "unknown_model:unregistered"


def test_registry_rejects_an_unknown_class(tmp_path):
    reg = PROVIDER_REG.replace('"provider"', '"maybe_local"')
    with pytest.raises(ArtexDistillError, match=r"class must be one of .*'maybe_local'"):
        load_config(write_config(tmp_path / "c", {"model_registry.toml": reg}))


# ------------------------------------------------------------------ attribute_step

def test_unmapped_worker_is_unknown_even_when_a_call_matches_by_name(tmp_path):
    # "planner-w" is the usage worker name itself; only worker_map may translate activity workers.
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    assert attribute_step(_step("planner-w", 0.5), 13, idx, c) == Attribution(
        "unknown", "unknown_model:worker_unmapped")


def test_mapped_worker_attributes_the_single_preceding_call(tmp_path):
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    assert attribute_step(_step("planner", 0.5), 13, idx, c) == Attribution(
        "local_model", None, sha256_hex(F.LOCAL_MODEL), 1)


def test_call_after_the_step_is_outside_the_default_window(tmp_path):
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    # call 2 is at t=10; a step at 9.5 precedes it
    assert attribute_step(_step("planner", 9.5), 13, idx, c) == Attribution(
        "unknown", "unknown_model:no_call_match")
    # the same step 1.0 s after call 2 is the inclusive edge of 0..1
    assert attribute_step(_step("planner", 11.0), 13, idx, c).call_id == 2


def test_symmetric_window_from_config_matches_a_call_logged_after_the_step(tmp_path):
    wm = F.CONFIG["worker_map.toml"].replace("offset_min_seconds = 0.0", "offset_min_seconds = -1.0")
    c = make_cfg(tmp_path, worker_map=wm)
    idx = UsageIndex(_usage(), c)
    assert attribute_step(_step("planner", 9.5), 13, idx, c) == Attribution(
        "local_model", None, sha256_hex(F.LOCAL_MODEL), 2)


def test_two_calls_in_the_window_are_ambiguous(tmp_path):
    c = make_cfg(tmp_path)
    usage = _usage() + [{"id": 9, "ts": F.ts(0.2), "task_id": "13", "worker": "planner-w",
                         "model": F.LOCAL_MODEL, "status": "ok"}]
    idx = UsageIndex(usage, c)
    assert attribute_step(_step("planner", 0.5), 13, idx, c) == Attribution(
        "unknown", "unknown_model:ambiguous_call_match")


def test_failed_call_and_other_task_do_not_match(tmp_path):
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    assert attribute_step(_step("planner", 30.5), 13, idx, c).reason == "unknown_model:no_call_match"  # call 4 error
    assert attribute_step(_step("planner", 0.5), 14, idx, c).reason == "unknown_model:no_call_match"


def test_exact_call_id_wins_over_the_time_join(tmp_path):
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    assert attribute_step(_step("ghost", 99.0, call_id="3"), 14, idx, c) == Attribution(
        "unknown", "ambiguous_router_alias", sha256_hex(F.ROUTER_MODEL), 3)
    assert attribute_step(_step("ghost", 99.0, call_id="5"), 13, idx, c) == Attribution(
        "local_model", None, sha256_hex(F.LOCAL_MODEL), 5)
    assert attribute_step(_step("ghost", 99.0, call_id="5"), 14, idx, c).reason == "unknown_model:no_call_match"


# ------------------------------------------------------------------ attribute_node

def test_node_via_provenance_activity_id_then_origin_then_unknown(tmp_path):
    c = make_cfg(tmp_path)
    idx = UsageIndex(_usage(), c)
    acts = {int(a["id"]): a for a in F.artex_tables()["activity"]}
    via_act = {"provenance_activity_id": "11", "origin": "ghost", "owner": None, "created_at": F.ts(70)}
    assert attribute_node(via_act, acts, 13, idx, c).call_id == 1
    via_origin = {"provenance_activity_id": None, "origin": "planner", "owner": None, "created_at": F.ts(10.5)}
    assert attribute_node(via_origin, acts, 13, idx, c) == Attribution(
        "local_model", None, sha256_hex(F.LOCAL_MODEL), 2)
    unmapped = {"provenance_activity_id": None, "origin": "cairn", "owner": "nobody", "created_at": F.ts(10.5)}
    assert attribute_node(unmapped, acts, 13, idx, c) == Attribution("unknown", "unknown_model:worker_unmapped")


# ------------------------------------------------------------------ taint

PROVIDER = "the planner asked whether demo clock rate divides the base rate by div for each caller"


def test_echo_of_eight_provider_tokens_is_tainted():
    sh = build_shingles([PROVIDER])
    assert taint_check('{"note": "Demo  CLOCK rate divides the base rate by div"}', sh) is True


def test_seven_shared_tokens_are_not_an_echo():
    sh = build_shingles([PROVIDER])
    assert taint_check("demo clock rate divides the base rate -- unrelated tail text here", sh) is False


def test_shingle_file_holds_16_hex_hashes_only(tmp_path):
    sh = build_shingles([PROVIDER, "short"])
    p = tmp_path / "s.sha"
    write_shingles(p, sh)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 9                       # 16 tokens -> 9 windows of 8; "short" gives none
    assert "597d0bffa74cf72f" in lines           # sha256("the planner asked whether demo clock rate divides")[:16]
    assert lines == sorted(lines)
    assert shingles("only five tokens here now") == set()
