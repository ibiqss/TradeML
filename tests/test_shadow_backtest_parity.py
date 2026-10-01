import pandas as pd

from live_trading.core.shadow_parity import ShadowParityIndex


def _ledger(tmp_path):
    path = tmp_path / "trades.parquet"
    pd.DataFrame(
        [
            {
                "signal_time": pd.Timestamp("2026-01-01T10:00:00Z"),
                "entry_time": pd.Timestamp("2026-01-01T11:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-04T11:00:00Z"),
                "symbol": "ETH",
                "side": "SHORT",
                "variant": "eth_upper_weak_unfiltered",
                "entry_price": 100.0,
                "exit_price": 95.0,
                "net_return_bps": 480.0,
                "gross_return_bps": 500.0,
                "pnl_pct_initial": 4.8,
                "mfe_bps": 600.0,
                "mae_bps": 100.0,
                "holding_bars": 72,
                "exit_reason": "MAX_TIME",
            },
            {
                "signal_time": pd.Timestamp("2026-01-08T10:00:00Z"),
                "entry_time": pd.Timestamp("2026-01-08T11:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-11T11:00:00Z"),
                "symbol": "ETH",
                "side": "SHORT",
                "variant": "eth_upper_weak_unfiltered",
                "entry_price": 110.0,
                "exit_price": 112.0,
                "net_return_bps": -200.0,
                "gross_return_bps": -180.0,
                "pnl_pct_initial": -2.0,
                "mfe_bps": 80.0,
                "mae_bps": 300.0,
                "holding_bars": 72,
                "exit_reason": "MAX_TIME",
            },
        ]
    ).to_parquet(path, index=False)
    return path


def test_exact_reference_uses_runtime_variant_alias_and_timestamp(tmp_path):
    index = ShadowParityIndex(_ledger(tmp_path))
    result = index.reference_for(
        candidate_id="REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
        symbol="ETH/USDT",
        side="SHORT",
        variant="ETH_upper_range_weak_close_short_delay7",
        signal_time="2026-01-01T10:00:00+00:00",
        exit_bars=72,
    )
    assert result["status"] == "EXACT_MATCH"
    assert result["entry_price"] == 100.0
    assert result["net_return_bps"] == 480.0


def test_out_of_sample_reference_is_distribution_only_not_fake_exact_match(tmp_path):
    index = ShadowParityIndex(_ledger(tmp_path))
    result = index.reference_for(
        candidate_id="REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
        symbol="ETH/USDT",
        side="SHORT",
        variant="ETH_upper_range_weak_close_short_delay7",
        signal_time="2026-08-11T20:00:00+00:00",
        exit_bars=72,
    )
    assert result["status"] == "DISTRIBUTION_ONLY"
    assert result["match_count"] == 2
    assert result["historical"]["win_rate"] == 0.5


def test_strict_runtime_parity_rejects_ledger_without_candidate_lineage(tmp_path):
    index = ShadowParityIndex(_ledger(tmp_path))
    result = index.reference_for(
        candidate_id="CURRENT_BUNDLE",
        symbol="ETH/USDT",
        side="SHORT",
        variant="eth_upper_weak_unfiltered",
        signal_time="2026-01-01T10:00:00+00:00",
        exit_bars=72,
        strict_lineage=True,
    )
    assert result["status"] == "NON_COMPARABLE"
    assert result["reason"] == "candidate_id_missing_in_ledger"


def test_candidate_ledger_normalizes_production_scenario_and_horizon_aliases(tmp_path):
    path = tmp_path / "candidate_trades.parquet"
    pd.DataFrame(
        [
            {
                "signal_time": "2026-08-01T10:00:00Z",
                "entry_time": "2026-08-01T11:00:00Z",
                "exit_time": "2026-08-03T11:00:00Z",
                "symbol": "BTC",
                "side": "SHORT",
                "entry_price": 100.0,
                "exit_price": 98.0,
                "net_return_bps": 180.0,
                "gross_return_bps": 200.0,
                "cost_bps": 20.0,
                "bars_held": 48,
                "candidate_id": "FROZEN_CANDIDATE",
                "candidate_version": "frozen_v1",
                "scenario_id": "RAW_REFERENCE_FIXED20_BPS",
            }
        ]
    ).to_parquet(path, index=False)

    result = ShadowParityIndex(path).reference_for(
        candidate_id="FROZEN_CANDIDATE",
        symbol="BTCUSDT",
        side="SHORT",
        variant=None,
        signal_time="2026-08-01T10:00:00Z",
        exit_bars=48,
        candidate_version="frozen_v1",
        scenario_id="RAW_REFERENCE_FIXED20_BPS",
        strict_lineage=True,
    )

    assert result["status"] == "EXACT_MATCH"
    assert result["holding_bars"] == 48
    assert result["scenario"] == "RAW_REFERENCE_FIXED20_BPS"


def test_closed_comparison_normalizes_paper_notional_before_pnl_delta():
    result = ShadowParityIndex.compare_closed(
        {
            "status": "EXACT_MATCH",
            "entry_price": 100.0,
            "exit_price": 95.0,
            "net_return_bps": 480.0,
            "holding_bars": 72,
        },
        actual_entry_price=100.1,
        actual_exit_price=95.5,
        actual_pnl_pct=4.0,
        actual_notional_multiple=1.0,
        actual_bars_held=72,
    )
    assert result["status"] == "EXACT_MATCH"
    assert result["entry_delta_bps"] == 10.0
    assert result["horizon_delta_bars"] == 0
    assert result["actual_net_return_bps"] == 400.0
    assert result["pnl_delta_bps"] == -80.0
    assert result["sign_agreement"] is True


def test_distribution_uses_canonical_recent_scenario_without_stress_duplicates(tmp_path):
    path = tmp_path / "scenarios.parquet"
    rows = []
    for scenario, extra in [
        ("filtered_3x_equal_variant_no_compound", 0.0),
        ("filtered_3x_equal_variant_extra_20bps", 20.0),
    ]:
        for day, net in [("2026-06-01", 100.0 - extra), ("2026-08-01", 200.0 - extra)]:
            rows.append(
                {
                    "signal_time": pd.Timestamp(f"{day}T10:00:00Z"),
                    "entry_time": pd.Timestamp(f"{day}T11:00:00Z"),
                    "exit_time": pd.Timestamp(f"{day}T14:00:00Z"),
                    "symbol": "ETH",
                    "side": "SHORT",
                    "variant": "eth_upper_weak_unfiltered",
                    "entry_price": 100.0,
                    "exit_price": 99.0,
                    "net_return_bps": net,
                    "holding_bars": 72,
                }
            )
    frame = pd.DataFrame(rows)
    frame["scenario"] = [
        "filtered_3x_equal_variant_no_compound",
        "filtered_3x_equal_variant_no_compound",
        "filtered_3x_equal_variant_extra_20bps",
        "filtered_3x_equal_variant_extra_20bps",
    ]
    frame.to_parquet(path, index=False)

    result = ShadowParityIndex(path, reference_window_days=180).reference_for(
        candidate_id="candidate",
        symbol="ETH",
        side="SHORT",
        variant="eth_upper_weak_unfiltered",
        signal_time="2026-08-11T10:00:00Z",
        exit_bars=72,
    )

    assert result["status"] == "DISTRIBUTION_ONLY"
    assert result["match_count"] == 2
    assert result["historical"]["win_rate"] == 1.0
    assert result["historical"]["net_return_bps"]["mean"] == 150.0
