"""V3 actual engine inputs are wired; release/runtime admission stays closed."""
import copy
import json

import numpy as np
import pytest

from research.strategies.rule_program import (
    LIFECYCLE_PROGRAM_SCHEMA, LIFECYCLE_PORTFOLIO_SCHEMA, validate_program,
    evaluate_program, execution_frames, history_requirement, adapter_version,
)
from research.strategies.rule_lifecycle_contract import empty_lifecycle
from research.execution.rule_execution import engine_config
from research.validation.rule_reference import reference_masks, reference_components
from analysis.pipeline_contracts import canonical_hash
from tests.test_rule_program_pipeline import program, frame
from tests.test_economic_backtrader import profile
from tests.test_rule_lifecycle import checkpoint, policy


def staged_program():
    selected = program()
    selected.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={}, lifecycle=empty_lifecycle())
    selected["features"]["rank"] = dict(op="rolling_rank", arg=dict(field="close"), bars=7, min_periods=3)
    selected["setup"] = dict(left=dict(feature="rank"), op="ge", right=dict(value=.5))
    return selected


def test_raw_numeric_work_does_not_deepcopy_provider_rosters_or_mutate_input():
    class TraceGuard:
        def __deepcopy__(self, memo):
            raise AssertionError("unused provider roster must not be deep-copied")

    selected, raw = staged_program(), frame(16)
    expected = evaluate_program(selected, raw)
    before = raw.to_numpy(copy=True)
    roster = TraceGuard()
    raw.attrs["context_sources"] = roster
    actual = evaluate_program(selected, raw)
    np.testing.assert_array_equal(actual.setup, expected.setup)
    np.testing.assert_array_equal(actual.eligible, expected.eligible)
    compiled, decisions = execution_frames(selected, {"SOL": raw})
    np.testing.assert_array_equal(decisions["SOL"].setup, expected.setup)
    assert compiled["SOL"].attrs.get("context_sources") is None
    assert raw.attrs["context_sources"] is roster
    np.testing.assert_array_equal(raw.to_numpy(), before)


def test_central_v3_masks_match_full_separate_oracle_and_preserve_explicit_version():
    selected, data = staged_program(), frame(16)
    validate_program(selected)
    actual = evaluate_program(selected, data)
    signal, known = reference_masks(selected, data)
    np.testing.assert_array_equal(actual.setup, signal)
    np.testing.assert_array_equal(actual.eligible, known)
    assert not actual.eligible.iloc[:2].any() and actual.eligible.iloc[2:].all()
    assert adapter_version(selected) == "rule_program_economic_v8"
    assert adapter_version(selected, released=True) == "rule_program_release_v8"
    assert history_requirement(selected) == 6
    assert len(actual.checkpoint_inputs) == len(data)


def test_old_schema_cannot_silently_acquire_new_expressions_or_lifecycle():
    selected = staged_program()
    selected["schema_version"] = "tradebotu_rule_program_v1"
    selected.pop("context")
    selected.pop("lifecycle")
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        validate_program(selected)
    selected = program()
    selected["lifecycle"] = empty_lifecycle()
    with pytest.raises(ValueError, match="exact fields"):
        validate_program(selected)


def test_lifecycle_policies_and_measurements_are_in_central_graph_validation_and_history():
    selected = staged_program()
    selected["exit"]["horizon_bars"] = 48
    selected["features"].update(oi6=dict(value=.002), shock=dict(op="rolling_mean", arg=dict(field="close"), bars=300))
    selected["lifecycle"].update(loss_pause=policy(), checkpoint_extension=checkpoint(),
        checkpoint_features=dict(oi6=dict(feature="oi6"), shock=dict(feature="shock")))
    validate_program(selected)
    assert history_requirement(selected) == 299
    invalid = copy.deepcopy(selected)
    invalid["lifecycle"]["checkpoint_features"]["shock"] = dict(op="lag", arg=dict(field="close"), bars=-1)
    with pytest.raises(ValueError): validate_program(invalid)
    invalid = copy.deepcopy(selected)
    invalid["lifecycle"]["checkpoint_features"]["position_return_bps"] = dict(value=100)
    with pytest.raises(ValueError): validate_program(invalid)


def test_v8_frames_and_config_cannot_fall_back_to_fixed_engine():
    selected = staged_program()
    config = engine_config(selected, profile())
    frames, _ = execution_frames(selected, {"SOL": frame()})
    assert config["rule_lifecycle"] == frames["SOL"].attrs["rule_lifecycle_inputs"]["contract"]
    from research.execution.economic_backtrader import run_economic_engine
    with pytest.raises(ValueError, match="separately registered lifecycle"):
        run_economic_engine(frames, {"SOL":frame()[["open","high","low","close"]]}, [], profile(), side="LONG")


def staged_portfolio():
    child = staged_program()
    component = dict(component_id="sol", candidate_id="SYNTHETIC_V3", candidate_version="v3",
                     symbols=["SOL"], program=child, program_hash=canonical_hash(child))
    return dict(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, side="MIXED", timeframe="1h", fields=child["fields"],
        context={}, lifecycle=empty_lifecycle(), entry=child["entry"], exit=child["exit"],
        components=[component], component_priority=["sol"], conflict_policy="registered_component_priority_one_net_position")


def test_component_v3_composition_null_rows_and_common_loss_policy():
    selected, data = staged_portfolio(), frame(16)
    validate_program(selected)
    actual = evaluate_program(selected, data, symbol="SOL")
    signal, known, _ = reference_components(selected, data, "SOL")
    np.testing.assert_array_equal(actual.setup, signal)
    np.testing.assert_array_equal(actual.eligible, known)
    assert all(value is None for value in actual.selected_component.iloc[:2])
    assert len(actual.checkpoint_inputs["sol"]) == len(data)
    selected["components"][0]["program"]["lifecycle"]["loss_pause"] = policy()
    selected["components"][0]["program_hash"] = canonical_hash(selected["components"][0]["program"])
    with pytest.raises(ValueError, match="closed-loss policy"):
        validate_program(selected)


@pytest.mark.parametrize("factory", [staged_program, staged_portfolio])
def test_partial_v8_cannot_enter_runtime_through_a_diagnostic_bundle_root(tmp_path, factory):
    from analysis.strategy_factory import research_governance as gov
    from live_trading.strategies.declarative import RuleProgramAdapter
    selected = factory()
    path = tmp_path/"staged_program.json"
    path.write_text(json.dumps(selected, allow_nan=False), encoding="utf-8")
    bundle = dict(strategy_parameters=dict(program_artifact=dict(path=path.name, sha256=gov.file_hash(path))))
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        RuleProgramAdapter(tmp_path, bundle)
    from live_trading.core.rule_observer import RuleEconomicObserver
    with pytest.raises(ValueError,match="CAPABILITY_REQUIRED"):
        RuleEconomicObserver(tmp_path/"observer",program=selected,profile=profile(),strategy_identity_hash="e"*64,
            history_origin="2026-01-01T00:00:00Z")
    assert not (tmp_path/"observer").exists()
