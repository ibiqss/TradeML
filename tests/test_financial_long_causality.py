import copy
from dataclasses import replace

import pandas as pd
import pytest

from research.validation.financial_long_causality import stream_frames
from research.validation.long_reference import generate_reference_long_signal_masks
from analysis.strategy_factory.registered_short_raw_reference import prepare_registered_short_raw_reference
from tests.test_registered_short_raw_reference import _synthetic_captured_tables


def recipe(tables):
    config = dict(range_floor=.1, ret_floor=-.1, ema_gate=True, slope_floor=-.1, flow_floor=-.1,
        rvol_floor=.1, peer_floor=-.1, candle="mild_upper_failure", vol="expansion", context="none")
    source = dict(scope=dict(scope_start=tables["BTC"].ohlcv.index[0].isoformat()), results=[dict(mechanism_research=dict(
        choices={s: dict(base_config=config, rule=dict(prior_shift=2, return48_max=.1, prior_range48_max=.95, oi6_max=.1)) for s in tables}))])
    gates = dict(results=[dict(gates=[dict(scope="ALL", mode="and", conditions=[
        dict(feature="signal_oi6", operator="ge", threshold=.02), dict(feature="signal_return6", operator="le", threshold=-.01)])])])
    return source, gates


@pytest.mark.parametrize("native", [False, True])
def test_single_row_raw_stream_matches_all_batch_masks_and_context(native):
    tables = _synthetic_captured_tables(include_native_oi=native)
    source, gates = recipe(tables)
    full = prepare_registered_short_raw_reference(tables)
    expected = generate_reference_long_signal_masks(full, source, gates)
    actual = stream_frames(tables, source, gates)
    for s in tables:
        pd.testing.assert_series_equal(actual[s].setup, expected[s], check_names=False)
        pd.testing.assert_series_equal(actual[s].context_available, full[s].context_available, check_names=False)


def test_later_raw_corrections_cannot_change_earlier_stream_decisions():
    tables = _synthetic_captured_tables(include_native_oi=False)
    source, gates = recipe(tables)
    expected = stream_frames(tables, source, gates)
    altered = copy.deepcopy(tables)
    for s, table in altered.items():
        table.ohlcv.loc[table.ohlcv.index[500:], ["open", "high", "low", "close"]] *= 2
        table.flow.loc[table.flow.index[500:], "agg_large_delta_quote_10k"] *= -1
    actual = stream_frames(altered, source, gates)
    for s in tables:
        pd.testing.assert_frame_equal(actual[s].iloc[:500], expected[s].iloc[:500])


def test_missing_minute55_is_not_replaced_by_older_oi():
    tables = _synthetic_captured_tables(include_native_oi=False)
    source, gates = recipe(tables)
    table = tables["BTC"]
    stamp = table.ohlcv.index[500]+pd.Timedelta(minutes=55)
    tables["BTC"] = replace(table, oi_metrics_5m=table.oi_metrics_5m.loc[table.oi_metrics_5m.create_time != stamp])
    actual = stream_frames(tables, source, gates)
    assert not actual["BTC"].context_available.iloc[500]


def test_unsupported_stream_recipe_fails_closed():
    tables = _synthetic_captured_tables(include_native_oi=False)
    source, gates = recipe(tables)
    source["results"][0]["mechanism_research"]["choices"]["BTC"]["rule"]["tomorrow_return_min"] = .01
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        stream_frames(tables, source, gates)
