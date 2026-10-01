from __future__ import annotations

import pandas as pd
import pytest

from analysis.strategy_factory.three_reference_validation import load_reference, scenario_rows


def test_s4_models_partial_fill_quantity_and_account_pnl() -> None:
    raw = pd.DataFrame([{
        "symbol": "BTC",
        "side": "SHORT",
        "signal_time": pd.Timestamp("2026-01-01T00:00:00Z"),
        "entry_time": pd.Timestamp("2026-01-01T01:00:00Z"),
        "exit_time": pd.Timestamp("2026-01-01T02:00:00Z"),
        "entry_price": 100.0,
        "exit_price": 99.0,
        "gross_return_bps": 100.0,
        "net_return_bps": 80.0,
    }])
    scenario = {
        "id": "S4_TAIL_200",
        "latency_5m_bars": 0,
        "funding": False,
        "minimum_round_trip_cost_bps": 200.0,
        "partial_fill_fraction": 0.5,
    }

    result = scenario_rows(raw, "SHORT_TEST", None, scenario, {"BTC": pd.DataFrame()}, {"BTC": ([], [])})
    row = result.iloc[0]

    assert row["fill_fraction"] == 0.5
    assert row["entry_fill_fraction"] == 1.0
    assert row["exit_fill_fraction"] == 0.5
    assert row["residual_close_fraction"] == 0.5
    assert row["filled_notional_usdt"] == 5000.0
    assert row["residual_notional_usdt"] == 5000.0
    assert row["gross_filled_bps"] + row["gross_residual_bps"] == row["gross_return_bps"]
    assert row["account_pnl_usdt"] == row["net_return_bps"]
    assert row["partial_fill_model"] == "forced_residual_close_at_source_exit"


def test_slippage_uses_declared_notional_for_each_fill_leg() -> None:
    raw = pd.DataFrame([{
        "symbol": "BTC",
        "side": "LONG",
        "signal_time": pd.Timestamp("2026-01-01T00:00:00Z"),
        "entry_time": pd.Timestamp("2026-01-01T01:00:00Z"),
        "exit_time": pd.Timestamp("2026-01-01T02:00:00Z"),
        "entry_price": 100.0,
        "exit_price": 101.0,
        "gross_return_bps": 100.0,
        "net_return_bps": 80.0,
    }])
    context_index = pd.date_range("2026-01-01T00:55:00Z", periods=2, freq="5min")
    context = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [100.1, 101.1],
            "low": [99.9, 100.9],
            "close": [100.0, 101.0],
            "quote_volume": [1000.0, 1000.0],
            "atr14_bps": [10.0, 10.0],
            "range_bps": [20.0, 20.0],
        },
        index=context_index,
    )
    base = {
        "id": "S2_OPERATIONAL_P75",
        "latency_5m_bars": 0,
        "funding": False,
        "minimum_round_trip_cost_bps": 0.0,
        "partial_fill_fraction": 0.5,
    }

    small = scenario_rows(raw, "NOTIONAL_TEST", None, {**base, "notional_usdt": 100.0}, {"BTC": context}, {"BTC": ([], [])}).iloc[0]
    large = scenario_rows(raw, "NOTIONAL_TEST", None, {**base, "notional_usdt": 10_000.0}, {"BTC": context}, {"BTC": ([], [])}).iloc[0]

    assert large["entry_slippage_bps"] > small["entry_slippage_bps"]
    assert large["exit_slippage_bps"] > small["exit_slippage_bps"]


def test_load_reference_rejects_invalid_trade_chronology(tmp_path, monkeypatch) -> None:
    import analysis.strategy_factory.three_reference_validation as validation

    source = tmp_path / "reference.csv"
    pd.DataFrame([{
        "scenario": "raw_reference",
        "symbol": "BTC",
        "signal_time": "2024-08-23T02:00:00Z",
        "entry_time": "2024-08-23T01:00:00Z",
        "exit_time": "2024-08-23T03:00:00Z",
        "entry_price": 100.0,
        "exit_price": 99.0,
        "net_return_bps": 90.0,
    }]).to_csv(source, index=False)
    monkeypatch.setattr(validation, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="chronology"):
        load_reference(
            "TEST_REFERENCE",
            {"source": source.name, "source_format": "long_parent_readiness_csv", "side": "LONG"},
        )


def test_load_reference_rejects_source_outside_project_root(tmp_path, monkeypatch) -> None:
    import analysis.strategy_factory.three_reference_validation as validation

    outside = tmp_path.parent / "outside_reference.csv"
    pd.DataFrame([{
        "scenario": "raw_reference",
        "symbol": "BTC",
        "signal_time": "2024-08-23T00:00:00Z",
        "entry_time": "2024-08-23T01:00:00Z",
        "exit_time": "2024-08-23T02:00:00Z",
        "entry_price": 100.0,
        "exit_price": 101.0,
        "net_return_bps": 90.0,
    }]).to_csv(outside, index=False)
    monkeypatch.setattr(validation, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="escapes project root"):
        load_reference(
            "TEST_REFERENCE",
            {"source": str(outside), "source_format": "long_parent_readiness_csv", "side": "LONG"},
        )


@pytest.mark.parametrize("loader", ["load_5m", "load_funding"])
def test_context_loaders_reject_unsorted_source_instead_of_normalizing(tmp_path, monkeypatch, loader) -> None:
    import analysis.strategy_factory.three_reference_validation as validation

    historical = tmp_path / "data" / "historical"
    funding = tmp_path / "data" / "futures_context"
    historical.mkdir(parents=True)
    funding.mkdir(parents=True)
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="5min")
    if loader == "load_5m":
        frame = pd.DataFrame({
            "timestamp": [timestamps[1], timestamps[0], timestamps[2]],
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
            "quote_volume": [1000.0, 1000.0, 1000.0],
        })
        frame.to_parquet(historical / "BTCUSDT_5m.parquet", index=False)
        call = lambda: validation.load_5m("BTC")
    else:
        frame = pd.DataFrame({
            "timestamp": [timestamps[1], timestamps[0], timestamps[2]],
            "funding_rate": [0.001, 0.001, 0.001],
        })
        frame.to_parquet(funding / "BTCUSDT_funding.parquet", index=False)
        call = lambda: validation.load_funding("BTC")
    monkeypatch.setattr(validation, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="not sorted"):
        call()


def test_5m_loader_rejects_ohlc_envelope_violation(tmp_path, monkeypatch) -> None:
    import analysis.strategy_factory.three_reference_validation as validation

    historical = tmp_path / "data" / "historical"
    historical.mkdir(parents=True)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01T00:00:00Z", periods=2, freq="5min"),
        "open": [100.0, 100.0],
        "high": [99.0, 101.0],
        "low": [98.0, 99.0],
        "close": [99.0, 100.0],
        "quote_volume": [1000.0, 1000.0],
    })
    frame.to_parquet(historical / "BTCUSDT_5m.parquet", index=False)
    monkeypatch.setattr(validation, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="OHLC envelope"):
        validation.load_5m("BTC")
