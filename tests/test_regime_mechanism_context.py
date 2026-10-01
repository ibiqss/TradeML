from __future__ import annotations

import pandas as pd
import pytest

from analysis.strategy_factory.regime_mechanism_search import _join_context, _join_context_from_tables


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 10.0, 10.0],
            "range": [2.0, 2.0, 2.0],
            "atr14": [2.0, 2.0, 2.0],
            "delta_ratio": [0.0, 0.0, 0.0],
            "agg_large_delta_quote_10k": [0.0, 0.0, 0.0],
            "agg_trade_quote_volume": [100.0, 100.0, 100.0],
            "agg_large_sell_quote_10k": [0.0, 0.0, 0.0],
            "agg_large_buy_quote_50k": [0.0, 0.0, 0.0],
            "agg_large_sell_quote_50k": [0.0, 0.0, 0.0],
            "large_delta_ratio_10k": [0.0, 0.0, 0.0],
            "taker_buy_ratio": [0.5, 0.5, 0.5],
            "close_location": [0.5, 0.5, 0.5],
            "rvol20": [1.0, 1.0, 1.0],
        },
        index=idx,
    )


def test_historical_metrics_5m_fill_sparse_compact_1h_tail(tmp_path):
    metrics_idx = pd.date_range("2025-12-31 23:55", periods=4, freq="5min", tz="UTC")
    pd.DataFrame(
        {"create_time": metrics_idx, "sum_open_interest": [10.0, 11.0, 12.0, 13.0]}
    ).to_parquet(tmp_path / "BTCUSDT_metrics_5m.parquet", index=False)
    pd.DataFrame(
        {"timestamp": [pd.Timestamp("2026-01-01 00:00", tz="UTC"), pd.Timestamp("2026-01-01 01:00", tz="UTC")], "sum_open_interest": [98.0, 99.0]}
    ).to_parquet(tmp_path / "BTCUSDT_open_interest_1h.parquet", index=False)

    enriched = _join_context(_frame(), "BTC", tmp_path, allow_derived_oi=True)

    assert enriched.attrs["oi_source"] == "historical_metrics_5m_resampled+direct_1h"
    assert enriched["open_interest"].iloc[:2].notna().all()
    # The compact tail is preferred where it has a matching timestamp; the
    # historical archive supplies the preceding hour instead of NaN.
    assert float(enriched.loc[pd.Timestamp("2026-01-01 00:00", tz="UTC"), "open_interest"]) == 98.0
    assert float(enriched.loc[pd.Timestamp("2026-01-01 01:00", tz="UTC"), "open_interest"]) == 99.0


def test_derived_oi_remains_opt_in(tmp_path):
    metrics_idx = pd.date_range("2025-12-31 23:55", periods=2, freq="5min", tz="UTC")
    pd.DataFrame(
        {"create_time": metrics_idx, "sum_open_interest": [10.0, 11.0]}
    ).to_parquet(tmp_path / "BTCUSDT_metrics_5m.parquet", index=False)

    enriched = _join_context(_frame(), "BTC", tmp_path, allow_derived_oi=False)

    assert enriched.attrs["oi_source"] == "unavailable"
    assert enriched["open_interest"].isna().all()


@pytest.mark.parametrize("allow_derived_oi", [True, False])
def test_loaded_context_tables_match_path_wrapper_without_rereading(tmp_path, monkeypatch, allow_derived_oi):
    metrics = pd.DataFrame(
        {
            "create_time": pd.date_range("2025-12-31 23:55", periods=15, freq="5min", tz="UTC"),
            "sum_open_interest": range(10, 25),
        }
    )
    native_oi = pd.DataFrame(
        {
            # Deliberate gap at 01:00 lets the independent assertions prove
            # whether historical 5m OI is actually used as a fallback.
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"]
            ),
            "sum_open_interest": [98.0, 100.0],
        }
    )
    funding = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-12-31 23:00", periods=4, freq="1h", tz="UTC"),
            "funding_rate": [0.001, 0.002, 0.003, 0.004],
        }
    )
    metrics.to_parquet(tmp_path / "BTCUSDT_metrics_5m.parquet", index=False)
    native_oi.to_parquet(tmp_path / "BTCUSDT_open_interest_1h.parquet", index=False)
    funding.to_parquet(tmp_path / "BTCUSDT_funding.parquet", index=False)

    expected = _join_context(_frame(), "BTC", tmp_path, allow_derived_oi=allow_derived_oi)
    loaded_metrics = pd.read_parquet(tmp_path / "BTCUSDT_metrics_5m.parquet")
    loaded_native_oi = pd.read_parquet(tmp_path / "BTCUSDT_open_interest_1h.parquet")
    loaded_funding = pd.read_parquet(tmp_path / "BTCUSDT_funding.parquet")

    def reject_path_read(*args, **kwargs):
        raise AssertionError("in-memory context helper attempted a parquet read")

    monkeypatch.setattr(pd, "read_parquet", reject_path_read)
    actual = _join_context_from_tables(
        _frame(),
        "BTC",
        metrics_5m=loaded_metrics,
        open_interest_1h=loaded_native_oi,
        funding=loaded_funding,
        allow_derived_oi=allow_derived_oi,
    )

    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
    assert float(actual.loc[pd.Timestamp("2026-01-01 00:00", tz="UTC"), "open_interest"]) == 98.0
    assert float(actual.loc[pd.Timestamp("2026-01-01 02:00", tz="UTC"), "open_interest"]) == 100.0
    at_gap = actual.loc[pd.Timestamp("2026-01-01 01:00", tz="UTC"), "open_interest"]
    if allow_derived_oi:
        # The final 5m OI sample in the 01:00 hour is independently known to be 24.
        assert float(at_gap) == 24.0
    else:
        assert pd.isna(at_gap)
