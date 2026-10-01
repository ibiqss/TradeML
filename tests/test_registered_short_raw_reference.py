from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import contextual_regime_research as production_asset
from analysis.strategy_factory import regime_mechanism_search as production_context
from analysis.strategy_factory import research_experiment as production_regimes
from analysis.strategy_factory.registered_short_raw_reference import (
    ShortRawReferenceTables,
    assert_short_reference_feature_parity,
    prepare_registered_short_raw_reference,
)
from analysis.strategy_factory.registered_long_input_adapter import (
    _validate_context_availability_for_hourly_decisions,
    _validate_oi_metric_value_availability,
    _validate_oi_observations,
)


SYMBOLS = ("BTC", "ETH", "SOL")


def _synthetic_captured_tables(*, include_native_oi: bool) -> dict[str, ShortRawReferenceTables]:
    rows = 900
    index = pd.date_range("2025-01-01", periods=rows, freq="1h", tz="UTC")
    elapsed = np.arange(rows, dtype=float)
    tables: dict[str, ShortRawReferenceTables] = {}
    for offset, symbol in enumerate(SYMBOLS):
        rng = np.random.default_rng(20260928 + offset)
        phase = 0.47 * offset
        volatility = np.select(
            [elapsed < 300, elapsed < 600],
            [0.00008, 0.0012],
            default=0.00035,
        )
        drift = np.select(
            [elapsed < 300, elapsed < 600],
            [0.0, 0.0007],
            default=0.00005 * np.sin(elapsed / 17.0 + phase),
        )
        log_returns = drift + rng.normal(0.0, volatility)
        close = (100.0 + 25.0 * offset) * np.exp(np.cumsum(log_returns))
        open_ = np.r_[close[0], close[:-1]]
        wick = close * (0.0003 + rng.uniform(0.00005, 0.0003, rows))
        candles = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close) + wick,
                "low": np.minimum(open_, close) - wick,
                "close": close,
                "volume": rng.lognormal(5.4, 0.25, rows),
                "delta_ratio": 0.15 * np.sin(elapsed / 8.0 + phase),
            },
            index=index,
        )

        flow = pd.DataFrame(
            {
                "agg_trade_quote_volume": 1_000_000.0 + 40_000.0 * np.cos(elapsed / 9.0 + phase),
                "agg_large_buy_quote_10k": 220_000.0 + 20_000.0 * np.sin(elapsed / 11.0 + phase),
                "agg_large_sell_quote_10k": 190_000.0 + 15_000.0 * np.cos(elapsed / 13.0 + phase),
                "agg_large_delta_quote_10k": 30_000.0 * np.sin(elapsed / 7.0 + phase),
                "agg_large_buy_quote_50k": 80_000.0 + 8_000.0 * np.sin(elapsed / 15.0 + phase),
                "agg_large_sell_quote_50k": 70_000.0 + 7_000.0 * np.cos(elapsed / 17.0 + phase),
                "agg_large_delta_quote_50k": 10_000.0 * np.sin(elapsed / 19.0 + phase),
            },
            index=index,
        )

        metrics_index = pd.date_range(
            index[0] - pd.Timedelta("5min"),
            index[-1] + pd.Timedelta("55min"),
            freq="5min",
        )
        metric_step = np.arange(len(metrics_index), dtype=float)
        oi_metrics = pd.DataFrame(
            {
                "create_time": metrics_index,
                "sum_open_interest": 2_000.0 + metric_step * 0.015 + 12.0 * np.sin(metric_step / 23.0 + phase),
            }
        )

        funding_index = pd.date_range(
            index[0], index[-1] + pd.Timedelta("8h"), freq="8h"
        )
        funding = pd.DataFrame(
            {
                "timestamp": funding_index,
                "funding_rate": 0.0001 + 0.00003 * np.sin(np.arange(len(funding_index)) / 4.0 + phase),
            }
        )

        native_oi = None
        if include_native_oi:
            native_oi = pd.DataFrame(
                {
                    "timestamp": index,
                    "open_interest": 3_000.0 + elapsed * 0.025 + 9.0 * np.sin(elapsed / 21.0 + phase),
                }
            )
        tables[symbol] = ShortRawReferenceTables(
            ohlcv=candles,
            flow=flow,
            oi_metrics_5m=oi_metrics,
            funding=funding,
            native_oi=native_oi,
        )
    return tables


def _production_prepare(
    tables: dict[str, ShortRawReferenceTables],
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        source = tables[symbol]
        metrics = source.oi_metrics_5m.copy()
        _validate_oi_observations(
            metrics, symbol=symbol, input_kind="oi_metrics_5m", adapter="SHORT"
        )
        base = production_asset._fast_asset_frame_from_frames(
            source.ohlcv, source.flow, symbol
        )
        metrics_clock = pd.DatetimeIndex(
            pd.to_datetime(
                metrics["create_time"] if "create_time" in metrics else metrics["timestamp"],
                utc=True,
            )
        )
        oi_source_available = _validate_context_availability_for_hourly_decisions(
            "oi_metrics_5m",
            pd.DataFrame(
                {
                    "timestamp": metrics_clock,
                    "available_at": metrics_clock,
                    "decision_at": metrics_clock,
                }
            ),
            base.index,
        )
        oi_source_available &= _validate_oi_metric_value_availability(
            metrics,
            pd.DataFrame(
                {
                    "timestamp": metrics_clock,
                    "available_at": metrics_clock,
                    "decision_at": metrics_clock,
                }
            ),
            base.index,
        )
        metrics_for_join = metrics.loc[
            metrics_clock.minute == 55
        ].copy()
        frame = production_context._join_context_from_tables(
            base,
            symbol,
            metrics_5m=metrics_for_join,
            open_interest_1h=source.native_oi,
            funding=source.funding,
            allow_derived_oi=True,
        )
        oi_features_ready = frame[
            ["open_interest", "oi_pct_6", "oi_pct_24"]
        ].notna().all(axis=1)
        frame["context_available"] = (
            oi_source_available.reindex(frame.index).fillna(False)
            & oi_features_ready
        ).astype(bool)
        regime_table = production_regimes.classify_regimes(frame, timeframe="1h")
        for column in ("efficiency_96", "atr_14", "atr_rank_240", "shock_ratio"):
            frame[column] = regime_table[column]
        frame["regime_id"] = regime_table["regime_id"]
        frame.attrs["_contract_regime_table"] = regime_table
        frames[symbol] = frame

    returns = pd.DataFrame(
        {symbol: frames[symbol]["close"].pct_change(24) for symbol in SYMBOLS}
    )
    basket = returns.median(axis=1, skipna=True)
    for symbol in SYMBOLS:
        frames[symbol]["peer_basket_return_24"] = basket
        frames[symbol]["relative_strength_24"] = returns[symbol] - basket
    return frames


@pytest.mark.parametrize("include_native_oi", [False, True])
def test_raw_short_reference_matches_production_prepared_feature_frames(include_native_oi):
    tables = _synthetic_captured_tables(include_native_oi=include_native_oi)
    independent = prepare_registered_short_raw_reference(tables)
    production = _production_prepare(tables)

    assert_short_reference_feature_parity(independent, production)
    expected_index = tables["BTC"].ohlcv.index
    for symbol in SYMBOLS:
        assert independent[symbol].index.equals(expected_index)
        assert independent[symbol]["regime_id"].isin(
            {"SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION", "UNKNOWN"}
        ).all()
        # Candidate labels survive preparation in the full clock; callers own
        # regime selection and do not get a filtered/incomplete frame here.
        assert independent[symbol]["regime_id"].isin(
            {"SIDEWAYS_LOWVOL", "TRANSITION"}
        ).any()


@pytest.mark.parametrize("gap_kind", ["interior", "final"])
def test_raw_short_reference_preserves_missing_oi_as_unavailable_features(gap_kind):
    tables = _synthetic_captured_tables(include_native_oi=False)
    broken = dict(tables)
    btc = tables["BTC"]
    metrics = btc.oi_metrics_5m.copy()
    metric_clock = pd.DatetimeIndex(pd.to_datetime(metrics["create_time"], utc=True))
    if gap_kind == "interior":
        missing_close = btc.ohlcv.index[300] + pd.Timedelta(minutes=55)
        metrics = metrics.loc[metric_clock != missing_close]
        assert (metric_clock == btc.ohlcv.index[300] + pd.Timedelta(minutes=50)).any()
    else:
        missing_close = btc.ohlcv.index[-1] + pd.Timedelta(minutes=55)
        metrics = metrics.loc[
            (metric_clock <= missing_close) & (metric_clock != missing_close)
        ]
    broken["BTC"] = ShortRawReferenceTables(
        ohlcv=btc.ohlcv,
        flow=btc.flow,
        oi_metrics_5m=metrics,
        funding=btc.funding,
    )

    independent = prepare_registered_short_raw_reference(broken)["BTC"]

    assert pd.isna(independent.loc[btc.ohlcv.index[300 if gap_kind == "interior" else -1], "open_interest"])
    if gap_kind == "interior":
        gap_open = btc.ohlcv.index[300]
        assert pd.isna(independent.loc[gap_open, "oi_pct_6"])
        assert pd.isna(independent.loc[gap_open + pd.Timedelta(hours=6), "oi_pct_6"])
        assert pd.isna(independent.loc[gap_open + pd.Timedelta(hours=24), "oi_pct_24"])


def test_missing_five_minute_oi_blocks_context_even_when_native_hourly_oi_fills_features():
    tables = _synthetic_captured_tables(include_native_oi=True)
    broken = dict(tables)
    btc = tables["BTC"]
    gap_open = btc.ohlcv.index[300]
    missing_close = gap_open + pd.Timedelta(minutes=55)
    metric_clock = pd.DatetimeIndex(pd.to_datetime(btc.oi_metrics_5m["create_time"], utc=True))
    metrics = btc.oi_metrics_5m.loc[metric_clock != missing_close]
    broken["BTC"] = ShortRawReferenceTables(
        ohlcv=btc.ohlcv,
        flow=btc.flow,
        oi_metrics_5m=metrics,
        funding=btc.funding,
        native_oi=btc.native_oi,
    )

    independent = prepare_registered_short_raw_reference(broken)
    production = _production_prepare(broken)
    assert_short_reference_feature_parity(independent, production)

    assert independent["BTC"].loc[gap_open, "open_interest"] > 0.0
    assert pd.notna(independent["BTC"].loc[gap_open, "oi_pct_6"])
    assert pd.notna(independent["BTC"].loc[gap_open, "oi_pct_24"])
    assert not independent["BTC"].loc[gap_open, "context_available"]


@pytest.mark.parametrize("bad_value", ["zero", "infinity", "missing"])
def test_invalid_final_oi_value_blocks_context_even_when_native_oi_fills_features(bad_value):
    tables = _synthetic_captured_tables(include_native_oi=True)
    broken = dict(tables)
    btc = tables["BTC"]
    gap_open = btc.ohlcv.index[300]
    close_stamp = gap_open + pd.Timedelta(minutes=55)
    metrics = btc.oi_metrics_5m.copy()
    metric_clock = pd.DatetimeIndex(pd.to_datetime(metrics["create_time"], utc=True))
    position = int(np.flatnonzero(metric_clock == close_stamp)[0])
    if bad_value == "zero":
        metrics.loc[position, "sum_open_interest"] = 0.0
    elif bad_value == "infinity":
        metrics.loc[position, "sum_open_interest"] = np.inf
    else:
        metrics.loc[position, "sum_open_interest"] = np.nan
    broken["BTC"] = ShortRawReferenceTables(
        ohlcv=btc.ohlcv,
        flow=btc.flow,
        oi_metrics_5m=metrics,
        funding=btc.funding,
        native_oi=btc.native_oi,
    )

    independent = prepare_registered_short_raw_reference(broken)
    production = _production_prepare(broken)
    assert_short_reference_feature_parity(independent, production)

    assert pd.notna(independent["BTC"].loc[gap_open, "open_interest"])
    assert pd.notna(independent["BTC"].loc[gap_open, "oi_pct_6"])
    assert pd.notna(independent["BTC"].loc[gap_open, "oi_pct_24"])
    assert not independent["BTC"].loc[gap_open, "context_available"]


def test_raw_short_reference_accepts_funding_event_covering_final_hour_without_future_event():
    tables = _synthetic_captured_tables(include_native_oi=True)
    truncated: dict[str, ShortRawReferenceTables] = {}
    for symbol, source in tables.items():
        hourly = source.ohlcv.iloc[:888].copy()
        flow = source.flow.reindex(hourly.index).copy()
        metrics = source.oi_metrics_5m.copy()
        metrics_clock = pd.DatetimeIndex(pd.to_datetime(metrics["create_time"], utc=True))
        metrics = metrics.loc[metrics_clock <= hourly.index[-1] + pd.Timedelta(minutes=55)]
        funding_clock = pd.DatetimeIndex(pd.to_datetime(source.funding["timestamp"], utc=True))
        funding = source.funding.loc[funding_clock <= hourly.index[-1].floor("8h")].copy()
        native_clock = pd.DatetimeIndex(
            pd.to_datetime(source.native_oi["timestamp"], utc=True)
        )
        native_oi = source.native_oi.loc[native_clock.isin(hourly.index)].copy()
        truncated[symbol] = ShortRawReferenceTables(
            ohlcv=hourly,
            flow=flow,
            oi_metrics_5m=metrics,
            funding=funding,
            native_oi=native_oi,
        )

    final_open = truncated["BTC"].ohlcv.index[-1]
    final_funding_event = pd.Timestamp(truncated["BTC"].funding["timestamp"].iloc[-1])
    assert final_open.hour == 23
    assert final_funding_event == final_open - pd.Timedelta("7h")
    assert final_funding_event < final_open

    frames = prepare_registered_short_raw_reference(truncated)

    assert frames["BTC"].index[-1] == final_open


@pytest.mark.parametrize("mutated_input", ["flow_delta", "regime_id"])
def test_independent_comparison_detects_production_only_preparation_mutation(
    monkeypatch, mutated_input
):
    tables = _synthetic_captured_tables(include_native_oi=True)
    independent = prepare_registered_short_raw_reference(tables)

    if mutated_input == "flow_delta":
        original = production_context._join_context_from_tables

        def changed_join(*args, **kwargs):
            frame = original(*args, **kwargs)
            frame["flow_delta"] = frame["flow_delta"] + 0.025
            return frame

        monkeypatch.setattr(production_context, "_join_context_from_tables", changed_join)
    else:
        original = production_regimes.classify_regimes

        def changed_regimes(frame, *, timeframe="1h"):
            table = original(frame, timeframe=timeframe)
            position = int(np.flatnonzero(table["features_ready"].to_numpy())[0])
            old = table.iloc[position]["regime_id"]
            table.iloc[position, table.columns.get_loc("regime_id")] = (
                "TRANSITION" if old != "TRANSITION" else "SIDEWAYS_LOWVOL"
            )
            return table

        monkeypatch.setattr(production_regimes, "classify_regimes", changed_regimes)

    production = _production_prepare(tables)
    with pytest.raises(AssertionError, match=mutated_input):
        assert_short_reference_feature_parity(independent, production)


def test_raw_short_reference_rejects_misaligned_flow_clock():
    tables = _synthetic_captured_tables(include_native_oi=False)
    broken = dict(tables)
    flow = tables["BTC"].flow.copy()
    flow.index = flow.index + pd.Timedelta("1min")
    broken["BTC"] = ShortRawReferenceTables(
        ohlcv=tables["BTC"].ohlcv,
        flow=flow,
        oi_metrics_5m=tables["BTC"].oi_metrics_5m,
        funding=tables["BTC"].funding,
    )

    with pytest.raises(ValueError, match="flow timestamps are not aligned"):
        prepare_registered_short_raw_reference(broken)
