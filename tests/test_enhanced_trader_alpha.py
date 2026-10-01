from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.strategy_factory.alpha_allocator import allocate_decisions
from analysis.strategy_factory.alpha_features import build_alpha_frame, build_cross_asset_frames
from analysis.strategy_factory.alpha_families import evaluate_all_families
from analysis.strategy_factory.blueprint import load_blueprints, validate_blueprint
from analysis.strategy_factory.context_contracts import get_context_contract
from analysis.strategy_factory.one_hour_price_action_discovery import (
    _feature_horizon_report,
    _future_path_labels,
    feature_specs_for_family,
)
from analysis.strategy_factory.research_window import resolve_research_window
from analysis.strategy_factory.shadow_bundle import build_parity_report, build_shadow_bundle
from analysis.strategy_factory.sleeve_inventory import build_sleeve_inventory
from analysis.strategy_factory.one_hour_setup_5m_timing_lab import merge_closed_hour_context
from analysis.strategy_factory.feature_edge_profile_lab import FeatureSpec, build_signal
from analysis.strategy_factory.event_driven_sweep_pullback_lab import _prior_levels, _triple_barrier
from analysis.strategy_factory.event_driven_sweep_pullback_5m_lab import _minute_trigger


def _raw_frame(rows: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=rows, freq="h")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, rows)))
    open_price = close * (1.0 + rng.normal(0.0, 0.002, rows))
    high = np.maximum(open_price, close) * (1.0 + rng.uniform(0.001, 0.012, rows))
    low = np.minimum(open_price, close) * (1.0 - rng.uniform(0.001, 0.012, rows))
    return pd.DataFrame(
        {
            "timestamp": index,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(1000, 5000, rows),
            "taker_buy_volume": rng.uniform(400, 3000, rows),
            "quote_volume": close * rng.uniform(1000, 5000, rows),
            "taker_buy_quote_volume": close * rng.uniform(400, 3000, rows),
            "num_trades": rng.integers(100, 1000, rows),
        }
    )


def test_common_features_and_all_families_are_causal_and_contract_compatible():
    raw = _raw_frame()
    built = build_alpha_frame(raw, symbol="BTC", timeframe="1h", micro_dir="missing", futures_dir="missing")
    mutated = raw.copy()
    mutated.loc[mutated.index[-1], "high"] *= 1.50
    mutated.loc[mutated.index[-1], "close"] *= 1.30
    rebuilt = build_alpha_frame(mutated, symbol="BTC", timeframe="1h", micro_dir="missing", futures_dir="missing")
    comparable = ["prior_high_20", "prior_low_20", "range_position_20", "volatility_change", "sweep_low_reclaim", "prior_day_high", "prior_day_low"]
    pd.testing.assert_frame_equal(built[comparable].iloc[:-1], rebuilt[comparable].iloc[:-1], check_dtype=False)

    frames = {"BTC": built, "ETH": build_alpha_frame(_raw_frame(seed=8), symbol="ETH", timeframe="1h", micro_dir="missing", futures_dir="missing"), "SOL": build_alpha_frame(_raw_frame(seed=9), symbol="SOL", timeframe="1h", micro_dir="missing", futures_dir="missing")}
    decisions = evaluate_all_families(built, symbol="BTC", timeframe="1h", peer_frames=frames)
    assert set(decisions) == {"trend_continuation", "volatility_expansion", "liquidity_reversal", "balance_rotation", "relative_strength"}
    for family, decision in decisions.items():
        assert {"family", "action", "side", "confidence", "invalidation_price", "stop_distance_pct"}.issubset(decision.columns)
        assert set(decision["action"].dropna().unique()).issubset({"WATCH", "ENTER", "EXIT", "INVALID"})
        assert decision["family"].eq(family).all()


def test_5m_context_uses_causal_1h_premium_basis_fallback(tmp_path):
    raw = _raw_frame(rows=320).copy()
    raw["timestamp"] = pd.date_range("2024-01-01", periods=len(raw), freq="5min")
    futures = tmp_path / "futures"
    micro = tmp_path / "micro"
    futures.mkdir()
    micro.mkdir()
    context_index = pd.date_range("2024-01-01", periods=30, freq="h")
    pd.DataFrame({"timestamp": context_index, "premium_index_close": 0.001}).to_parquet(
        futures / "BTCUSDT_premium_index_1h.parquet", index=False
    )
    pd.DataFrame({"timestamp": context_index, "close": 101.0}).to_parquet(
        futures / "BTCUSDT_mark_price_1h.parquet", index=False
    )
    pd.DataFrame({"timestamp": context_index, "close": 100.0}).to_parquet(
        futures / "BTCUSDT_index_price_1h.parquet", index=False
    )

    built = build_alpha_frame(raw, symbol="BTC", timeframe="5m", micro_dir=micro, futures_dir=futures)

    assert built["premium_index_close"].notna().any()
    assert built["basis_pct"].notna().any()


def test_5m_trigger_context_uses_only_previous_closed_1h_candle():
    hours = pd.date_range("2026-01-01 09:00", periods=3, freq="h")
    hour_frame = pd.DataFrame(
        {
            "prior_low_20": [90.0, 91.0, 92.0],
            "prior_high_20": [110.0, 111.0, 112.0],
            "atr_14": [2.0, 2.0, 2.0],
            "close": [100.0, 101.0, 102.0],
            "relative_strength_24": [0.0, 0.1, 0.2],
            "peer_basket_return_24": [0.0, 0.01, 0.02],
            "ema_50": [99.0, 100.0, 101.0],
            "ema_50_slope_12_pct": [0.0, 0.01, 0.01],
        },
        index=hours,
    )
    minute_index = pd.to_datetime(["2026-01-01 09:55", "2026-01-01 10:05", "2026-01-01 11:05"])
    minute_frame = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=minute_index)

    merged = merge_closed_hour_context(minute_frame, hour_frame)

    assert pd.isna(merged.loc[pd.Timestamp("2026-01-01 09:55"), "ctx_prior_low_20"])
    assert merged.loc[pd.Timestamp("2026-01-01 10:05"), "ctx_prior_low_20"] == 90.0
    assert merged.loc[pd.Timestamp("2026-01-01 11:05"), "ctx_prior_low_20"] == 91.0


def test_feature_edge_profile_threshold_excludes_current_candle_from_percentile():
    index = pd.date_range("2026-01-01", periods=8, freq="h")
    frame = pd.DataFrame({"impulse_signed_atr": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.3, 0.7]}, index=index)
    spec = FeatureSpec("impulse", "impulse_signed_atr", "test", "continuation", quantile=0.75, window=4)

    signal = build_signal(frame, spec, "LONG")

    # At index 6 the causal p75 of [2, 3, 0, 1] is 2.25, so 2.3 is a signal.
    # If the current candle were included in its own threshold, p75 would be
    # 2.825 and this event would incorrectly disappear.
    assert bool(signal.loc[index[6]]) is True


def test_one_hour_discovery_uses_forward_labels_and_walk_forward_thresholds():
    frame = build_alpha_frame(_raw_frame(rows=360), symbol="BTC", timeframe="1h", micro_dir="missing", futures_dir="missing")
    labels = _future_path_labels(frame, horizon=8)
    assert labels["forward_return_bps"].iloc[-8:].isna().all()

    report = _feature_horizon_report(
        frame,
        labels,
        feature_spec={"id": "close", "column": "close", "group": "price"},
        horizon=8,
        symbol="BTC",
        permutations=3,
    )
    assert report["holdout_events"] > 30
    assert len(report["long"]["walk_forward"]) == 5
    assert all("train_events" in window and "test_events" in window for window in report["long"]["walk_forward"])


def test_one_hour_discovery_keeps_capped_discrete_context_features():
    frame = build_alpha_frame(_raw_frame(rows=360), symbol="BTC", timeframe="1h", micro_dir="missing", futures_dir="missing")
    frame["funding_rate"] = np.resize(np.array([0.0, 0.00005, 0.0001]), len(frame))
    report = _feature_horizon_report(
        frame,
        _future_path_labels(frame, horizon=8),
        feature_spec={"id": "funding_rate", "column": "funding_rate", "group": "positioning"},
        horizon=8,
        symbol="BTC",
        permutations=3,
    )
    assert report.get("status", "OK") == "OK"
    assert len(report["train_quantile_edges"]) >= 2


def test_primary_research_window_is_common_latest_730_days():
    btc_index = pd.date_range("2024-01-01", periods=20_000, freq="h")
    eth_index = pd.date_range("2024-01-01", periods=19_900, freq="h")
    frames = {
        "BTC": pd.DataFrame({"close": 1.0}, index=btc_index),
        "ETH": pd.DataFrame({"close": 1.0}, index=eth_index),
    }
    sliced, metadata = resolve_research_window(frames)

    assert metadata["mode"] == "rolling_common_window"
    assert metadata["lookback_days"] == 730
    assert metadata["end"] == eth_index[-1]
    assert metadata["start"] == eth_index[-1] - pd.Timedelta(days=730)
    assert sliced["BTC"].index.min() == metadata["start"]
    assert sliced["ETH"].index.max() == metadata["end"]


def test_family_discovery_uses_only_contract_features():
    contract = get_context_contract("trend_continuation")
    selected = {spec["id"] for spec in feature_specs_for_family("trend_continuation")}

    assert selected == set(contract.feature_ids)
    assert "funding_rate" in selected
    assert "sweep_low_reclaim" not in selected


def test_allocator_respects_conflicts_correlation_and_liquidation_buffer():
    decisions = pd.DataFrame(
        [
            {"family": "trend_continuation", "symbol": "BTC", "side": "LONG", "action": "ENTER", "confidence": 0.95, "stop_distance_pct": 0.02},
            {"family": "balance_rotation", "symbol": "BTC", "side": "SHORT", "action": "ENTER", "confidence": 0.90, "stop_distance_pct": 0.02},
            {"family": "relative_strength", "symbol": "ETH", "side": "LONG", "action": "ENTER", "confidence": 0.80, "stop_distance_pct": 0.02},
            {"family": "liquidity_reversal", "symbol": "SOL", "side": "LONG", "action": "ENTER", "confidence": 0.70, "stop_distance_pct": 0.02},
            {"family": "volatility_expansion", "symbol": "XRP", "side": "LONG", "action": "ENTER", "confidence": 0.99, "stop_distance_pct": 0.06},
        ]
    )
    corr = pd.DataFrame([[1.0, 0.9, 0.9], [0.9, 1.0, 0.9], [0.9, 0.9, 1.0]], index=["BTC", "ETH", "SOL"], columns=["BTC", "ETH", "SOL"])
    result = allocate_decisions(decisions, correlation=corr)
    assert result.total_risk_fraction <= 0.0075 + 1e-12
    assert result.total_risk_charge_fraction <= 0.0075 + 1e-12
    assert not ((result.accepted["symbol"] == "BTC") & (result.accepted["side"] == "SHORT")).any()
    assert (result.rejected["rejected_reason"] == "LIQUIDATION_BUFFER_BELOW_INVALIDATION").any()
    assert len(result.accepted[result.accepted["symbol"].isin(["BTC", "ETH", "SOL"])]) <= 2


def test_active_blueprints_are_complete_and_research_only():
    root = Path(__file__).resolve().parents[1] / "analysis" / "strategy_factory" / "blueprints"
    required = {
        "long_69k_parent_core_v1",
        "short_sideways_feature_guard_v2",
        "short_transition_targeted_causal_ranker_v2",
    }
    blueprints = {item["id"]: item for item in load_blueprints(root)}
    assert required.issubset(blueprints)
    for blueprint_id in required:
        blueprint = blueprints[blueprint_id]
        assert validate_blueprint(blueprint).complete
        assert blueprint["research_only"] is True
        assert blueprint.get("live_promotion", False) is False
        assert blueprint.get("strategy_candidate_generation", False) is False


def test_shadow_bundle_is_research_only_and_parity_is_exact():
    bundle = build_shadow_bundle()
    assert bundle["research_only"] is True
    assert bundle["live_promotion"] is False
    assert bundle["real_orders"] is False
    decisions = pd.DataFrame(
        [{"timestamp": "2026-01-01T00:00:00Z", "symbol": "BTC", "timeframe": "1h", "family": "trend_continuation", "side": "LONG", "action": "ENTER", "invalidation_price": 100.0}]
    )
    parity = build_parity_report(decisions, decisions.copy())
    assert parity["parity_pass"] is True
    assert parity["mismatch_count"] == 0


def test_parity_rejects_duplicate_or_missing_decision_fields():
    decisions = pd.DataFrame([
        {"timestamp": "2026-01-01T00:00:00Z", "symbol": "BTC", "timeframe": "1h", "family": "trend_continuation", "side": "LONG", "action": "ENTER", "invalidation_price": 100.0},
    ])
    duplicate = pd.concat([decisions, decisions], ignore_index=True)
    duplicate_report = build_parity_report(duplicate, decisions)
    assert duplicate_report["parity_pass"] is False
    assert any(item.get("reason") == "INVALID_INPUT" for item in duplicate_report["mismatches"])

    missing = decisions.drop(columns=["action"])
    missing_report = build_parity_report(missing, decisions)
    assert missing_report["parity_pass"] is False
    assert any(item.get("column") == "action" for item in missing_report["mismatches"])


def test_frozen_sleeve_inventory_reports_coverage_without_mutation(tmp_path):
    registry = tmp_path / "shadow_paper_candidate_registry.json"
    registry.write_text(
        json.dumps(
            {
                "candidates": [
                    {"sleeve": sleeve, "candidate_id": f"candidate-{index}"}
                    for index, sleeve in enumerate(
                        ["sideways_long", "sideways_short", "high_vol_long", "high_vol_short"],
                        start=1,
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    inventory = build_sleeve_inventory(registry)
    assert inventory["frozen_registry_mutated"] is False
    assert inventory["candidate_count"] == 4
    assert "relative_strength" in inventory["coverage_gaps"]


def test_event_sweep_levels_are_prior_only_and_triple_barrier_is_conservative():
    index = pd.date_range("2026-01-01", periods=40, freq="h")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 100.5,
            "low": 99.5,
            "close": 100.0,
        },
        index=index,
    )
    frame.loc[index[24], ["high", "low", "close"]] = [100.2, 98.0, 99.8]
    prior_low, prior_high = _prior_levels(frame)
    assert prior_low.iloc[24] == 99.5
    assert prior_high.iloc[24] == 100.5
    frame.loc[index[24], "low"] = 50.0
    assert prior_low.iloc[24] == 99.5

    barrier_frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [100.0, 101.2, 100.0],
            "low": [100.0, 99.0, 100.0],
            "close": [100.0, 100.0, 100.0],
        },
        index=pd.date_range("2026-02-01", periods=3, freq="h"),
    )
    event = {"event_id": "synthetic", "side": "LONG", "trigger_position": 0, "trigger_atr": 1.0, "sweep_extreme": 99.5}
    trade = _triple_barrier(barrier_frame, event, target_rr=1.0, max_time_bars=2, cost_bps=20.0)
    assert trade is not None
    assert trade["exit_reason"] == "STOP"
    assert trade["exit_price"] == trade["stop_price"]


def test_event_5m_relay_starts_only_after_the_closed_1h_trigger():
    index = pd.date_range("2026-02-01", periods=25, freq="5min")
    minute = pd.DataFrame(
        {"open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "delta_ratio": 0.1},
        index=index,
    )
    minute.loc[pd.Timestamp("2026-02-01 00:55"), ["high", "close"]] = [101.0, 100.8]
    minute.loc[pd.Timestamp("2026-02-01 01:10"), ["high", "close"]] = [101.0, 100.8]
    event = {"event_id": "relay", "side": "LONG", "trigger_time": "2026-02-01T00:00:00", "trigger_high": 100.5, "trigger_low": 99.5}

    relayed = _minute_trigger(minute, pd.DataFrame(), event)

    assert relayed is not None
    assert relayed["minute_trigger_time"] == "2026-02-01T01:10:00"
