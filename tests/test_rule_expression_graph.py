import copy

import numpy as np
import pandas as pd
import pytest

from research.strategies.rule_expression_graph import ExpressionGraph
from research.validation.rule_expression_reference import ReferenceExpressions


def field(name): return dict(field=name)
def feature(name): return dict(feature=name)
def unary(op, arg, bars): return dict(op=op, arg=arg, bars=bars)
def binary(op, left, right): return dict(op=op, left=left, right=right)


def graph():
    return dict(
        prev_close=unary("lag", field("close"), 1),
        true_range=dict(op="row_max", args=[binary("subtract", field("high"), field("low")),
            dict(op="abs", arg=binary("subtract", field("high"), feature("prev_close"))),
            dict(op="abs", arg=binary("subtract", field("low"), feature("prev_close")))], min_count=1),
        atr14=unary("rolling_mean", feature("true_range"), 14),
        atr_pct=binary("divide", feature("atr14"), field("close")),
        atr_rank=dict(op="rolling_rank", arg=feature("atr_pct"), bars=240, min_periods=120),
        shock=binary("divide", feature("true_range"), unary("lag", feature("atr14"), 1)),
        volume_mean=dict(op="rolling_mean", arg=field("volume"), bars=20, min_periods=5),
        rvol=binary("divide", field("volume"), feature("volume_mean")),
        low48=unary("lag", unary("rolling_min", field("low"), 48), 1),
        high48=unary("lag", unary("rolling_max", field("high"), 48), 1),
        range48=dict(op="clip", arg=binary("divide", binary("subtract", field("close"), feature("low48")),
            binary("subtract", feature("high48"), feature("low48"))), lower=0, upper=1),
        ema24=unary("ema", field("close"), 24),
        slope12=unary("pct_change", feature("ema24"), 12),
        peer24=dict(op="row_median", args=[unary("pct_change", field(key), 24)
                                            for key in ("btc_close", "eth_close", "sol_close")], min_count=1),
    )


def raw(n=400):
    rng = np.random.default_rng(48)
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100*np.exp(np.cumsum(rng.normal(0, .004, n)))
    prior = np.r_[close[0], close[:-1]]
    value = pd.DataFrame(dict(close=close, high=np.maximum(prior, close)+.5,
        low=np.minimum(prior, close)-.5, volume=rng.uniform(50, 300, n),
        btc_close=close*1.02, eth_close=close*.4, sol_close=close*.2), index=index)
    return value


def test_full_nested_core_math_matches_independent_scalar_values():
    data = raw()
    selected = graph()
    actual, oracle = ExpressionGraph(selected, data, list(data)), ReferenceExpressions(selected, data)
    for name in selected:
        np.testing.assert_allclose(actual.evaluate(feature(name)), oracle.evaluate(feature(name)),
                                   rtol=1e-10, atol=1e-10, equal_nan=True)
    # One prior close for true range + 13 ATR history + 239 rank history.
    assert actual.history(feature("atr_rank")) == 253
    assert actual.history(feature("slope12")) is None
    assert actual.history(feature("peer24")) == 24


def test_true_range_shock_does_not_silently_become_high_minus_low_shock():
    data = raw(30)
    data.loc[data.index[20], ["close", "high", "low"]] = [140, 141, 139]
    selected = graph()
    actual = ExpressionGraph(selected, data, list(data))
    true_range = actual.evaluate(feature("true_range"))
    assert true_range.iloc[20] > data.high.iloc[20]-data.low.iloc[20]
    expected = true_range.iloc[20]/true_range.rolling(14).mean().shift(1).iloc[20]
    assert actual.evaluate(feature("shock")).iloc[20] == pytest.approx(expected)


def test_prefix_and_future_poison_preserve_every_earlier_feature_value():
    data, selected = raw(300), graph()
    full = ExpressionGraph(selected, data, list(data))
    for end in (1, 5, 13, 14, 24, 36, 48, 132, 133, 239, 240, 252, 300):
        prefix = ExpressionGraph(selected, data.iloc[:end], list(data))
        poisoned = data.copy()
        poisoned.iloc[end:] *= 1000
        mutated = ExpressionGraph(selected, poisoned, list(data))
        for name in selected:
            np.testing.assert_allclose(prefix.evaluate(feature(name)), full.evaluate(feature(name)).iloc[:end],
                                       rtol=1e-10, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(mutated.evaluate(feature(name)).iloc[:end], full.evaluate(feature(name)).iloc[:end],
                                       rtol=1e-10, atol=1e-10, equal_nan=True)


def test_graph_snapshot_is_detached_from_mutable_definition_and_source_frame():
    data, selected = raw(), graph()
    original = copy.deepcopy(selected)
    actual = ExpressionGraph(selected, data, list(data))
    before = actual.evaluate(feature("atr_rank")).copy()
    selected["atr_rank"]["bars"] = -240
    detached = actual.features
    detached["atr_rank"]["bars"] = -240
    data.iloc[:] = 0
    assert actual.features == original
    pd.testing.assert_series_equal(actual.evaluate(feature("atr_rank")), before)


def test_returned_series_cannot_mutate_cached_feature_values():
    data, selected = raw(), graph()
    actual = ExpressionGraph(selected, data, list(data))
    before = actual.evaluate(feature("atr_rank")).copy()
    returned = actual.evaluate(feature("atr_rank"))
    returned.iloc[:] = 0
    pd.testing.assert_series_equal(actual.evaluate(feature("atr_rank")), before)


def test_independent_oracle_also_detaches_definitions_frames_and_cached_arrays():
    data, selected = raw(), graph()
    oracle = ReferenceExpressions(selected, data)
    before = oracle.evaluate(feature("atr_rank")).copy()
    selected["atr_rank"]["bars"] = -240
    data.iloc[:] = 0
    returned = oracle.evaluate(feature("atr_rank"))
    returned[:] = 0
    np.testing.assert_array_equal(oracle.evaluate(feature("atr_rank")), before)


@pytest.mark.parametrize("bad", [
    dict(op="lag", arg=field("close"), bars=-1),
    dict(op="lag", arg=field("close"), bars=True),
    dict(op="rolling_rank", arg=field("close"), bars=10, min_periods=11),
    dict(op="ema", arg=field("close"), bars=0),
    dict(op="rolling_mean", arg=field("close"), bars=3, ignored=True),
    dict(field="undeclared"),
    dict(value=True),
    dict(op=[]),
])
def test_unvalidated_public_expression_cannot_bypass_bounds_or_lookahead(bad):
    data = raw()
    actual = ExpressionGraph({}, data, list(data))
    with pytest.raises(ValueError): actual.evaluate(bad)
    with pytest.raises(ValueError): actual.history(bad)


def test_unknown_cycle_overdepth_and_expansion_bomb_rejected():
    data = raw()
    with pytest.raises(ValueError, match="cyclic"):
        ExpressionGraph(dict(a=feature("b"), b=feature("a")), data, list(data))
    with pytest.raises(ValueError, match="unknown"):
        ExpressionGraph(dict(a=feature("missing")), data, list(data))
    node = field("close")
    for _ in range(33): node = dict(op="abs", arg=node)
    with pytest.raises(ValueError, match="bounded"):
        ExpressionGraph(dict(a=node), data, list(data))
    features = dict(f0=field("close"))
    for i in range(1, 13): features[f"f{i}"] = binary("add", feature(f"f{i-1}"), feature(f"f{i-1}"))
    with pytest.raises(ValueError, match="bounded"):
        ExpressionGraph(features, data, list(data))
