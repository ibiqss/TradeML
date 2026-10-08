"""Adversarial regressions for executable identity, raw rules and report chains."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import (
    LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION, StrategyIdentity,
    strategy_definition_inputs, validate_strategy_definition_binding,
)
from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
from research.execution.long_inputs import prepare_registered_long_inputs, prepare_registered_market_frames
from research.execution.registered_inputs import verify_registered_inputs
from research.strategies.long_core import prepare_long_frames, validate_long_recipe
from research.validation.report_successor import (
    RAW_CONTROL_ARTIFACT, attach_gate_update, attach_artifact_update,
)
from tests.test_registered_trial_runner import _registered_long_plan
from tests.test_research_governance_v2 import (
    _plan, _report, _write, _monte_carlo_evidence_ref, _raw_control_report_fixture,
    _fixed_candidate_report, _install_forward_capture_stub,
)


@pytest.fixture(scope="module")
def long_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("structural_long")
    plan = _registered_long_plan(root, scope_bars=240)
    inputs = verify_registered_inputs(root, plan["inputs"])
    market = prepare_registered_market_frames(plan, inputs, adapter="LONG")
    refs = {ref["input_kind"]: ref for ref in plan["inputs"] if ref.get("input_kind") in
            {"long_signal_source", "long_exit_gates"}}
    source = json.loads(inputs.require(refs["long_signal_source"]).verified_bytes)
    gates = json.loads(inputs.require(refs["long_exit_gates"]).verified_bytes)
    return root, plan, inputs, market, source, gates


def _frames(market):
    return {symbol: frame.copy(deep=True) for symbol, frame in market.raw_frames.items()}


def _prepare(raw, source, gates):
    frame = next(iter(raw.values()))
    return prepare_long_frames(raw, source_payload=source, gates_payload=gates,
                               start=frame.index[0], end=frame.index[-1])


def test_long_recomputes_after_input_mutation_and_ignores_inherited_caches(long_case):
    _, _, _, market, source, gates = long_case
    raw = _frames(market)
    before = _prepare(raw, source, gates)
    assert sum(int(frame.setup.sum()) for frame in before.values()) > 0
    for frame in raw.values():
        # Even attrs originating from an older producer must not be trusted.
        frame.attrs["_long_alpha_features"] = {"range": pd.Series(1.0, index=frame.index)}
        frame.attrs["_long_alpha_feature_arrays"] = {"range": np.ones(len(frame))}
        frame["flow_delta"] = -1e6
    changed = _prepare(raw, source, gates)
    fresh = {symbol: frame.copy(deep=True) for symbol, frame in raw.items()}
    for frame in fresh.values():
        frame.attrs.clear()
    clean = _prepare(fresh, source, gates)
    for symbol in raw:
        pd.testing.assert_frame_equal(changed[symbol], clean[symbol])
        assert not bool(changed[symbol].setup.any())


def test_long_slices_do_not_reuse_parent_sized_arrays_or_mutate_attrs(long_case):
    _, _, _, market, source, gates = long_case
    raw = _frames(market)
    _prepare(raw, source, gates)
    for frame in raw.values():
        assert "_long_alpha_features" not in frame.attrs
        frame.attrs["_long_alpha_feature_arrays"] = {"range": np.ones(len(frame))}
    sliced = {symbol: frame.iloc[-100:].copy() for symbol, frame in raw.items()}
    result = _prepare(sliced, source, gates)
    for symbol in sliced:
        assert result[symbol].index.equals(sliced[symbol].index)


@pytest.mark.parametrize("field,value", [
    ("candle", "unimplemented_candle"), ("vol", "typo"), ("context", "typo"),
    ("ema_gate", "false"), ("flow_floor", True), ("rvol_floor", "nan"),
    ("peer_floor", float("inf")),
])
def test_long_rule_vocabulary_and_types_are_fail_closed(long_case, field, value):
    _, _, _, market, original, gates = long_case
    source = copy.deepcopy(original)
    source["results"][0]["mechanism_research"]["choices"]["BTC"]["base_config"][field] = value
    with pytest.raises(ValueError):
        _prepare(_frames(market), source, gates)


@pytest.mark.parametrize("target,field,value", [
    ("rule", "unknown_max", 2.0), ("rule", "prior_shift", -1),
    ("rule", "prior_shift", True), ("gate", "mode", "xor"),
    ("gate", "scope", "TYPO"), ("condition", "operator", "eq"),
    ("condition", "feature", "signal_future_return"), ("condition", "threshold", "nan"),
])
def test_long_bounds_and_exclusions_are_fail_closed(long_case, target, field, value):
    _, _, _, _, original, original_gates = long_case
    source, gates = copy.deepcopy(original), copy.deepcopy(original_gates)
    item = (source["results"][0]["mechanism_research"]["choices"]["BTC"]["rule"] if target == "rule"
            else gates["results"][0]["gates"][0] if target == "gate"
            else gates["results"][0]["gates"][0]["conditions"][0])
    item[field] = value
    with pytest.raises(ValueError):
        validate_long_recipe(source, gates)


def _changed_recipe(root, plan, payload, name):
    changed = copy.deepcopy(plan)
    path = root / name
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    for reference in changed["inputs"]:
        if reference.get("input_kind") == "long_signal_source":
            reference.update(path=path.name, sha256=gov.file_hash(path))
    return changed


def _rebind_definition(plan):
    identity = plan["strategy_identity"]
    identity["definition_inputs"] = strategy_definition_inputs(plan["inputs"])
    identity["identity_hash"] = gov.digest({key: value for key, value in identity.items() if key != "identity_hash"})


def test_consumed_recipe_cannot_change_without_new_strategy_identity(long_case):
    root, plan, _, _, original, _ = long_case
    source = copy.deepcopy(original)
    for choice in source["results"][0]["mechanism_research"]["choices"].values():
        choice["base_config"]["flow_floor"] = 1e6
    changed = _changed_recipe(root, plan, source, "changed_recipe.json")
    with pytest.raises(ValueError, match="definition_inputs_mismatch"):
        gov.validate_plan(changed, root)
    with pytest.raises(ValueError, match="definition_inputs_mismatch"):
        prepare_registered_long_inputs(changed, verify_registered_inputs(root, changed["inputs"]))
    _rebind_definition(changed)
    assert changed["strategy_identity"]["identity_hash"] != plan["strategy_identity"]["identity_hash"]
    gov.validate_plan(changed, root)


def test_unsupported_recipe_rejected_at_registration_and_before_market_build(long_case, monkeypatch):
    root, plan, _, _, original, _ = long_case
    source = copy.deepcopy(original)
    source["results"][0]["mechanism_research"]["choices"]["BTC"]["base_config"]["candle"] = "unimplemented"
    changed = _changed_recipe(root, plan, source, "unsupported_recipe.json")
    _rebind_definition(changed)
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        gov.register(changed, root)
    import research.execution.long_inputs as adapter
    monkeypatch.setattr(adapter, "_prepare_registered_market_frames", lambda *args: pytest.fail("invalid rule must not build market features"))
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        adapter.prepare_registered_long_inputs(changed, verify_registered_inputs(root, changed["inputs"]))


def test_legacy_identity_is_readable_but_cannot_execute_new_rule_inputs(long_case):
    root, original, _, _, _, _ = long_case
    legacy = copy.deepcopy(original)
    identity = legacy["strategy_identity"]
    identity.pop("definition_inputs")
    identity["schema_version"] = LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION
    identity["identity_hash"] = gov.digest({key: value for key, value in identity.items() if key != "identity_hash"})
    assert StrategyIdentity.from_dict(identity).to_dict() == identity
    gov.validate_plan(legacy, root, allow_legacy_identity=True)
    with pytest.raises(ValueError, match="read-only"):
        gov.validate_plan(legacy, root)


@pytest.mark.parametrize("order", [
    ("walk_forward", "monte_carlo"), ("monte_carlo", "walk_forward"),
    ("independent_signal", "monte_carlo"), ("monte_carlo", "independent_signal"),
])
def test_monte_carlo_and_other_gate_publishers_compose_without_changing_prior_evidence(tmp_path, order):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    source = _report(tmp_path, plan, reg_path, [("trial", 2.0)])
    reference = _write(tmp_path / "base.json", source)
    base_bytes = (tmp_path / reference["path"]).read_bytes()
    previous = source
    for index, gate in enumerate(order):
        if gate == "monte_carlo":
            evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, reg_path, previous)
            output = gov.finalize_monte_carlo_report_successor(tmp_path, source["registration"], reference, evidence_ref)
            assert output["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID", output
            reference = output["successor_report_artifact"]
            report = gov._read_verified_json(tmp_path, reference)
        else:
            report = attach_gate_update(previous, reference, gate,
                {"status": "NOT_VALIDATED", "reason": "honest missing measurement"}, previous["artifacts"]["human_report"])
            gov.validate_report(report, tmp_path)
            reference = _write(tmp_path / f"gate_{index}.json", report)
        assert {key: value for key, value in report["checks"].items() if key != gate} == {
            key: value for key, value in previous["checks"].items() if key != gate}
        previous = report
    assert (tmp_path / "base.json").read_bytes() == base_bytes
    corrupted = copy.deepcopy(previous)
    corrupted["checks"]["causality"] = {"status": "NOT_VALIDATED", "reason": "unrelated edited check"}
    with pytest.raises(ValueError, match="unrelated evidence"):
        gov.validate_report(corrupted, tmp_path)


@pytest.mark.parametrize("raw_first", [False, True])
def test_raw_control_and_gate_updates_compose_in_both_orders(tmp_path, monkeypatch, raw_first):
    plan, reg_path, source, replay_ref, _ = _raw_control_report_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "run_selected_trial_control_replay", lambda *_: replay_ref)
    reference = _write(tmp_path / "source.json", source)
    if not raw_first:
        source = attach_gate_update(source, reference, "walk_forward", source["checks"]["walk_forward"], source["artifacts"]["human_report"])
        reference = _write(tmp_path / "forward.json", source)
    output = gov.finalize_selected_trial_raw_control_successor(tmp_path, source["registration"], reference)
    report = gov._read_verified_json(tmp_path, output["successor_report_artifact"])
    assert report["artifacts"][RAW_CONTROL_ARTIFACT] == output["successor_evidence_artifact"]
    assert report["checks"] == source["checks"]
    evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, reg_path, report)
    mc = gov.finalize_monte_carlo_report_successor(tmp_path, report["registration"], output["successor_report_artifact"], evidence_ref)
    assert mc["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID", mc
    combined = gov._read_verified_json(tmp_path, mc["successor_report_artifact"])
    assert combined["artifacts"][RAW_CONTROL_ARTIFACT] == report["artifacts"][RAW_CONTROL_ARTIFACT]
    gate = attach_gate_update(combined, mc["successor_report_artifact"], "independent_signal",
                             combined["checks"]["independent_signal"], combined["artifacts"]["human_report"])
    assert gov.validate_report(gate, tmp_path)["status"] == "REPORT_CONTRACT_PASS"
    assert gate["artifacts"][RAW_CONTROL_ARTIFACT] == report["artifacts"][RAW_CONTROL_ARTIFACT]


def test_artifact_update_cannot_modify_gates_or_replace_existing_evidence(tmp_path):
    plan = _plan(tmp_path)
    path = gov.register(plan, tmp_path)
    parent = _report(tmp_path, plan, path, [("trial", 2.0)])
    reference = _write(tmp_path / "parent.json", parent)
    artifact = {"path": "diagnostic.json", "sha256": "a" * 64}
    child = attach_artifact_update(parent, reference, RAW_CONTROL_ARTIFACT, artifact)
    child["checks"]["walk_forward"] = {"status": "NOT_VALIDATED", "reason": "hidden second update"}
    with pytest.raises(ValueError, match="unrelated evidence"):
        gov.validate_report(child, tmp_path)
    with pytest.raises(ValueError, match="already attached"):
        attach_artifact_update(child, reference, RAW_CONTROL_ARTIFACT, artifact)


def test_fixed_observation_cannot_bypass_raw_control_validation_with_content_artifact(tmp_path, monkeypatch):
    _install_forward_capture_stub(monkeypatch)
    _, _, report, _ = _fixed_candidate_report(tmp_path, monkeypatch)
    assert gov.validate_report(report, tmp_path)["status"] == "REPORT_CONTRACT_PASS"
    report["artifacts"][RAW_CONTROL_ARTIFACT] = _write(tmp_path / "unsupported_raw.json", {})
    with pytest.raises(ValueError, match="does not support fixed-candidate observation"):
        gov.validate_report(report, tmp_path)


def test_monte_carlo_refresh_is_an_immutable_successor_not_a_rewrite(tmp_path):
    plan = _plan(tmp_path)
    registration = gov.register(plan, tmp_path)
    base = _report(tmp_path, plan, registration, [("trial", 2.0)])
    source_ref = _write(tmp_path / "source.json", base)
    first_evidence = _monte_carlo_evidence_ref(tmp_path, plan, registration, base)
    first = gov.finalize_monte_carlo_report_successor(tmp_path, base["registration"], source_ref, first_evidence)
    assert first["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID"
    first_ref = first["successor_report_artifact"]
    original_bytes = (tmp_path / first_ref["path"]).read_bytes()
    refreshed = gov._read_verified_json(tmp_path, first_evidence)
    refreshed["validation_error"] = "Additional diagnostics confirm that the source is still incomplete."
    second_evidence = _write(tmp_path / "second_mc_evidence.json", refreshed)
    second = gov.finalize_monte_carlo_report_successor(tmp_path, base["registration"], first_ref, second_evidence)
    assert second["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID", second
    assert (tmp_path / first_ref["path"]).read_bytes() == original_bytes
    child = gov._read_verified_json(tmp_path, second["successor_report_artifact"])
    assert child["gate_evidence_update"]["parent_report"] == first_ref
    assert child["checks"]["monte_carlo"]["status"] == "NOT_VALIDATED"


def test_legacy_raw_control_report_extends_without_losing_original_evidence(tmp_path, monkeypatch):
    plan, registration, base, replay_ref, _ = _raw_control_report_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "run_selected_trial_control_replay", lambda *_: replay_ref)
    base_ref = _write(tmp_path / "source.json", base)
    published = gov.finalize_selected_trial_raw_control_successor(tmp_path, base["registration"], base_ref)
    legacy = copy.deepcopy(base)
    legacy[gov._SELECTED_RAW_CONTROL_SUCCESSOR_FIELD] = published["successor_evidence_artifact"]
    legacy_ref = _write(tmp_path / "legacy_raw.json", legacy)
    assert gov.validate_report(legacy, tmp_path)["status"] == "REPORT_CONTRACT_PASS"
    evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, registration, legacy)
    child = gov.finalize_monte_carlo_report_successor(tmp_path, base["registration"], legacy_ref, evidence_ref)
    assert child["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID", child
    content = gov._read_verified_json(tmp_path, child["successor_report_artifact"])
    assert content["artifacts"][RAW_CONTROL_ARTIFACT] == legacy[gov._SELECTED_RAW_CONTROL_SUCCESSOR_FIELD]
    assert gov._SELECTED_RAW_CONTROL_SUCCESSOR_FIELD not in content


@pytest.mark.parametrize("kind", ["long_signal_source", "long_exit_gates", "short_signal_source"])
def test_each_rule_artifact_kind_is_bound_to_the_strategy_identity(kind):
    kwargs = dict(candidate_id="synthetic", candidate_version="v1", blueprint_hash="a" * 64,
                  execution_profile_hash="b" * 64, parameter_hash="c" * 64,
                  executable_sources={role: "d" * 64 for role in ("signal", "entry", "suppression", "exit", "sizing", "risk")})
    first = StrategyIdentity(**kwargs, definition_inputs={kind: "e" * 64})
    second = StrategyIdentity(**kwargs, definition_inputs={kind: "f" * 64})
    assert first.identity_hash != second.identity_hash
    plan = {"strategy_identity": first.to_dict(), "inputs": [{"input_kind": kind, "sha256": "f" * 64}]}
    with pytest.raises(ValueError, match="definition_inputs_mismatch"):
        validate_strategy_definition_binding(plan)
