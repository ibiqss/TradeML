"""Software evidence only; these tests do not compute/admit a market strategy."""
import copy

import numpy as np
import pandas as pd
import pytest

from research.strategies import rule_primitives as production
from research.validation.rule_primitives_reference import reference_node


def rolling(op, bars=7, min_periods=3):
    return dict(op=op, arg={"field": "x"}, bars=bars, min_periods=min_periods)


def compare(node, values):
    production.validate_node(node, lambda child: None)
    index = pd.date_range("2024-01-01", periods=len(next(iter(values.values()))), freq="h", tz="UTC")
    actual = production.evaluate_node(node, lambda child: pd.Series(values[child["field"]], index=index))
    expected = reference_node(node, lambda child: np.asarray(values[child["field"]], dtype=float))
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-10, atol=1e-10, equal_nan=True)
    return actual


@pytest.mark.parametrize("op", sorted(production.ROLLING))
@pytest.mark.parametrize("bars,min_periods", [(1, 1), (7, 1), (7, 3), (7, 7), (240, 120)])
def test_pandas_and_independent_scalar_every_row_with_ties_and_gaps(op, bars, min_periods):
    generator = np.random.default_rng(240120)
    values = generator.integers(-5, 6, size=320).astype(float)
    values[[0, 1, 39, 51, 250]] = [np.nan, np.inf, -np.inf, np.nan, np.nan]
    compare(rolling(op, bars, min_periods), {"x": values})


def test_rank_is_current_past_window_percentile_with_average_ties():
    actual = compare(rolling("rolling_rank", 3, 2), {"x": [2, 2, 1, 2, np.nan, 5]})
    np.testing.assert_allclose(actual, [np.nan, .75, 1/3, 5/6, np.nan, 1], equal_nan=True)


@pytest.mark.parametrize("op", sorted(production.ROLLING))
def test_every_prefix_unchanged_and_future_mutation_does_not_change_past(op):
    values = np.array([2, 2, 1, 4, np.nan, 5, 6, -2, 3, 3, 8, -4], dtype=float)
    node = rolling(op, 4, 2)
    full = compare(node, {"x": values})
    for end in range(1, len(values)+1):
        prefix = compare(node, {"x": values[:end]})
        np.testing.assert_allclose(prefix, full.iloc[:end], rtol=1e-10, atol=1e-10, equal_nan=True)
        poisoned = values.copy()
        poisoned[end:] = 1e9
        mutation = compare(node, {"x": poisoned})
        np.testing.assert_allclose(mutation.iloc[:end], full.iloc[:end], rtol=1e-10, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("op", sorted(production.ROWS))
@pytest.mark.parametrize("minimum", [1, 2, 3])
def test_cross_series_min_count_is_explicit(op, minimum):
    node = dict(op=op, args=[{"field": key} for key in ("btc", "eth", "sol")], min_count=minimum)
    compare(node, {"btc": [0, np.nan, 3, 7], "eth": [np.nan, 2, np.inf, 1], "sol": [1, np.nan, 3, 4]})


def test_clip_preserves_unknown_and_bounds_only_finite_values():
    actual = compare(dict(op="clip", arg={"field": "x"}, lower=-1, upper=1),
                     {"x": [-2, -.2, 0, 2, np.nan, np.inf, -np.inf]})
    np.testing.assert_allclose(actual, [-1, -.2, 0, 1, np.nan, np.nan, np.nan], equal_nan=True)


@pytest.mark.parametrize("key,value", [("bars", 0), ("bars", True), ("bars", 10_001),
    ("min_periods", 0), ("min_periods", True), ("min_periods", 8), ("min_periods", 1.5),
    ("extra", 0)])
def test_rolling_invalid_or_unpinned_options_rejected(key, value):
    node = rolling("rolling_rank")
    node[key] = value
    with pytest.raises(ValueError): production.validate_node(node, lambda child: None)


@pytest.mark.parametrize("node", [
    {"op": []},
    {"op": "rolling_rank", "arg": {"field": "x"}, "bars": 7},
    {"op": "clip", "arg": {"field": "x"}, "lower": True, "upper": 1},
    {"op": "clip", "arg": {"field": "x"}, "lower": 2, "upper": 1},
    {"op": "clip", "arg": {"field": "x"}, "lower": 0, "upper": float("inf")},
    {"op": "row_median", "args": [], "min_count": 1},
    {"op": "row_max", "args": [{"field": "x"}], "min_count": 2},
    {"op": "row_max", "args": [{"field": "x"}]*17, "min_count": 1},
])
def test_malformed_extensions_fail_closed(node):
    with pytest.raises(ValueError): production.validate_node(node, lambda child: None)


def test_history_retains_full_window_not_only_min_periods():
    node = rolling("rolling_rank", 240, 120)
    assert production.history_requirement(node, lambda child: 13) == 252
    assert production.history_requirement(node, lambda child: None) is None
    row = dict(op="row_median", args=[{"field": "x"}, {"field": "y"}], min_count=1)
    assert production.history_requirement(row, lambda child: {"x": 24, "y": 48}[child["field"]]) == 48
    assert production.history_requirement(row, lambda child: None) is None


def test_children_are_validated_without_hiding_from_parent_graph_budget():
    node = dict(op="row_max", args=[{"field": "x"}, {"field": "y"}], min_count=1)
    visited = []
    production.validate_node(node, visited.append)
    assert visited == node["args"]
    original = copy.deepcopy(node)
    compare(node, {"x": [1, 2], "y": [2, 1]})
    assert node == original


def test_coalesce_is_ordered_finite_same_row_not_time_backfill():
    node = dict(op="coalesce",args=[dict(field="primary"),dict(field="fallback")])
    actual = compare(node,{"primary":[2,np.nan,np.inf,-np.inf,0,np.nan],
                           "fallback":[1,3,4,np.nan,9,np.nan]})
    np.testing.assert_allclose(actual,[2,3,4,np.nan,0,np.nan],equal_nan=True)
    for end in range(1,len(actual)+1):
        prefix = compare(node,{"primary":[2,np.nan,np.inf,-np.inf,0,np.nan][:end],
                              "fallback":[1,3,4,np.nan,9,np.nan][:end]})
        np.testing.assert_allclose(prefix,actual.iloc[:end],equal_nan=True)
    assert production.history_requirement(node,lambda child: {"primary":24,"fallback":6}[child["field"]]) == 24
    assert production.history_requirement(node,lambda child: None) is None


@pytest.mark.parametrize("node",[
    dict(op="coalesce",args=[]),dict(op="coalesce",args=[dict(field="x")]*17),
    dict(op="coalesce",args=[dict(field="x")],min_count=1),
    dict(op="coalesce",arg=dict(field="x")),
])
def test_coalesce_requires_explicit_bounded_operand_order(node):
    with pytest.raises(ValueError): production.validate_node(node,lambda child: None)
