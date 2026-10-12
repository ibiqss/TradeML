import copy
import json

import numpy as np
import pandas as pd
import pytest

from research.strategies.rule_lifecycle_contract import (
    SCHEMA, checkpoint_inputs, empty_lifecycle, maximum_horizon,
    portfolio_loss_policy, validate_lifecycle,
)
from tests.test_rule_lifecycle import checkpoint, policy


def lifecycle():
    return dict(schema_version=SCHEMA, loss_pause=policy(), checkpoint_extension=checkpoint(),
        checkpoint_features={"oi6": {"feature": "oi6"}, "shock": {"feature": "shock"}})


def test_parent_validates_each_checkpoint_expression_without_budget_escape():
    selected = lifecycle()
    original = copy.deepcopy(selected)
    visited = []
    validate_lifecycle(selected, base_horizon=48, visit_expression=visited.append)
    assert visited == list(selected["checkpoint_features"].values())
    assert selected == original
    visited.clear()
    validate_lifecycle(empty_lifecycle(), base_horizon=48, visit_expression=visited.append)
    assert not visited


@pytest.mark.parametrize("change", [
    lambda p: p.update(schema_version="old_implicit"),
    lambda p: p.update(extra="ignored_policy"),
    lambda p: p["checkpoint_features"].update(unused={"field": "close"}),
    lambda p: p["checkpoint_features"].pop("oi6"),
    lambda p: p["checkpoint_features"].update(position_return_bps={"field": "close"}),
    lambda p: p.update(checkpoint_extension=None),
    lambda p: p["loss_pause"].update(loss_count=False),
])
def test_malformed_extra_undeclared_or_unbound_lifecycle_rejected(change):
    selected = lifecycle()
    change(selected)
    with pytest.raises(ValueError):
        validate_lifecycle(selected, base_horizon=48, visit_expression=lambda node: None)


def test_maximum_exposure_counts_each_component_extension():
    child = dict(exit=dict(horizon_bars=48), lifecycle=lifecycle())
    assert maximum_horizon(child) == 96
    plain = dict(exit=dict(horizon_bars=48), lifecycle=empty_lifecycle())
    assert maximum_horizon(plain) == 48
    assert maximum_horizon(dict(exit=dict(horizon_bars=48), components=[dict(program=plain), dict(program=child)])) == 96
    assert maximum_horizon(dict(exit=dict(horizon_bars=48))) == 48


def test_maximum_exposure_reserves_the_maker_fill_window():
    # The hold counts from the maker fill, which may come up to ttl bars after the planned open.
    from research.strategies.rule_lifecycle_contract import SCHEMA_V2, V2_FIELDS
    maker = dict(schema_version="maker_limit_entry_v1", offset_bps=5., ttl_bars=2, maker_fee_bps_per_side=2.)
    resting = dict(dict.fromkeys(V2_FIELDS), schema_version=SCHEMA_V2, checkpoint_features={}, maker_entry=maker)
    child = dict(exit=dict(horizon_bars=48), lifecycle=resting)
    assert maximum_horizon(child) == 50
    assert maximum_horizon(dict(exit=dict(horizon_bars=48), components=[dict(program=child)])) == 50


def test_portfolio_loss_policy_equal_and_detached_from_components():
    components = [dict(program=dict(lifecycle=lifecycle())), dict(program=dict(lifecycle=lifecycle()))]
    selected = portfolio_loss_policy(components)
    assert selected == policy()
    selected["loss_count"] = 3
    assert portfolio_loss_policy(components) == policy()
    components[-1]["program"]["lifecycle"]["loss_pause"]["loss_count"] = 3
    with pytest.raises(ValueError, match="one closed-loss"): portfolio_loss_policy(components)
    with pytest.raises(ValueError): portfolio_loss_policy([])


def input_arrays():
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    clock = pd.Series(index + pd.Timedelta(3600, unit="s"), index=index)
    eligible = pd.Series([True, False, True, True], index=index)
    expressions = {"oi6": pd.Series([.01, .02, np.nan, .03], index=index),
                   "shock": pd.Series([1, 2, 3, np.inf], index=index)}
    return index, clock, eligible, expressions


def test_numeric_values_do_not_bypass_missing_availability_and_json_is_strict():
    index, clock, eligible, expressions = input_arrays()
    original = copy.deepcopy(expressions)
    result = checkpoint_inputs(lifecycle(), index=index, decision_clock=clock, eligible=eligible, expressions=expressions)
    assert result[index[0].isoformat()]["oi6"]["value"] == .01
    assert result[index[1].isoformat()]["oi6"]["value"] is None
    assert result[index[2].isoformat()]["oi6"]["value"] is None
    assert result[index[3].isoformat()]["shock"]["value"] is None
    assert all(set(measurements) == {"oi6", "shock"} for measurements in result.values())
    json.dumps(result, allow_nan=False)
    for key in expressions: pd.testing.assert_series_equal(expressions[key], original[key])


def test_nullable_numeric_measurement_is_unavailable_not_an_error_or_zero():
    index, clock, eligible, expressions = input_arrays()
    expressions["oi6"] = expressions["oi6"].astype("Float64")
    result = checkpoint_inputs(lifecycle(), index=index, decision_clock=clock, eligible=eligible, expressions=expressions)
    assert result[index[2].isoformat()]["oi6"]["value"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kind", ["missing_key", "different_index", "different_clock", "not_bool", "naive_clock",
    "early_clock", "reversed_clock", "nonnumeric", "bool_feature"])
def test_bad_clock_or_feature_contract_rejected(kind):
    index, clock, eligible, expressions = input_arrays()
    if kind == "missing_key": expressions.pop("shock")
    elif kind == "different_index": expressions["shock"] = expressions["shock"].iloc[:-1]
    elif kind == "different_clock": clock = clock.iloc[:-1]
    elif kind == "not_bool":
        eligible = eligible.astype(object)
        eligible.iloc[0] = None
    elif kind == "naive_clock": clock = clock.dt.tz_localize(None)
    elif kind == "early_clock": clock.iloc[0] -= pd.Timedelta(1, unit="s")
    elif kind == "reversed_clock": clock.iloc[0] = clock.iloc[-1] + pd.Timedelta(3600, unit="s")
    elif kind == "nonnumeric": expressions["shock"] = pd.Series("pretend", index=index)
    else: expressions["shock"] = pd.Series(True, index=index)
    with pytest.raises(ValueError):
        checkpoint_inputs(lifecycle(), index=index, decision_clock=clock, eligible=eligible, expressions=expressions)
