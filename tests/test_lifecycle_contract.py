from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.lifecycle_contract import (
    AddAllocationRule,
    DeRiskRule,
    ExtensionRule,
    LegSpec,
    PortfolioCandidate,
    allocate_add,
    path_state,
    replay_long_leg,
    select_portfolio_candidates,
)
from analysis.strategy_factory.lifecycle_reference import replay_fixed_long_reference


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
        index=pd.date_range("2026-01-01", periods=len(rows), freq="5min", tz="UTC"),
    )


def test_stop_gap_fills_at_open_not_stop_price() -> None:
    frame = _frame([
        (100.0, 101.0, 99.5, 100.5),
        (93.0, 95.0, 92.0, 94.0),
        (94.0, 95.0, 93.0, 94.0),
    ])
    result = replay_long_leg(frame, entry_index=0, spec=LegSpec("add1", 1, hard_stop_bps=600.0))
    assert result.status == "CLOSED"
    assert result.exit_reason == "HARD_STOP_GAP"
    assert result.exit_price == 93.0


def test_discretionary_exit_uses_next_open_after_closed_horizon() -> None:
    frame = _frame([
        (100.0, 101.0, 99.0, 100.5),
        (101.0, 102.0, 100.0, 101.5),
        (103.0, 104.0, 102.0, 103.5),
    ])
    result = replay_long_leg(frame, entry_index=0, spec=LegSpec("parent", 2, hard_stop_bps=5000.0))
    assert result.status == "CLOSED"
    assert result.exit_reason == "MAX_TIME"
    assert result.exit_index == 2
    assert result.exit_price == 103.0


def test_extension_uses_closed_path_and_keeps_leg_open() -> None:
    frame = _frame([
        (100.0, 100.5, 99.7, 100.2),
        (101.0, 102.0, 100.8, 101.8),
        (102.0, 103.0, 101.8, 102.8),
        (104.0, 105.0, 103.8, 104.8),
        (105.0, 106.0, 104.8, 105.8),
    ])
    spec = LegSpec(
        "parent",
        max_horizon_bars=2,
        hard_stop_bps=5000.0,
        extension_rule=ExtensionRule(extension_bars=1, min_return_bps=1.0, max_bars_since_high=1, min_efficiency=0.0),
        max_extensions=1,
    )
    result = replay_long_leg(frame, entry_index=0, spec=spec)
    assert result.status == "CLOSED"
    assert result.extension_count == 1
    assert result.exit_index == 3
    assert result.exit_reason == "MAX_TIME"


def test_derisk_is_scheduled_after_close_not_same_bar_peak() -> None:
    frame = _frame([
        (100.0, 100.5, 99.5, 100.0),
        (101.0, 105.0, 100.8, 101.0),
        (101.5, 101.6, 100.5, 100.8),
        (100.0, 100.3, 99.8, 100.0),
        (100.0, 100.1, 99.5, 99.8),
        (99.0, 99.5, 98.5, 99.0),
    ])
    spec = LegSpec(
        "add1",
        max_horizon_bars=5,
        hard_stop_bps=5000.0,
        de_risk_rule=DeRiskRule(enabled=True, activation_mfe_bps=300.0, stale_bars=1, giveback_fraction=0.50, max_recent_momentum_bps=0.0, reduce_fraction=0.5),
    )
    result = replay_long_leg(frame, entry_index=0, spec=spec)
    partials = list(result.partial_exits)
    assert len(partials) == 1
    assert partials[0]["execution_index"] > partials[0]["decision_index"]


def test_add_sizing_blocks_losing_parent_and_caps_overlay_risk() -> None:
    positive = _frame([
        (100.0, 100.5, 99.5, 100.0),
        (101.0, 102.0, 100.5, 101.5),
        (102.0, 103.0, 101.5, 102.5),
    ])
    state = path_state(positive, entry_index=0, index=2)
    rule = AddAllocationRule(overlay_risk_budget_pct=0.025, add_stop_bps=1000.0, cost_buffer_bps=40.0)
    allowed = allocate_add(state, parent_notional_usd=800.0, parent_wallet_usd=100.0, rule=rule)
    assert allowed.eligible is True
    assert allowed.risk_fraction <= 0.025 + 1e-12

    losing = _frame([
        (100.0, 100.5, 99.5, 100.0),
        (99.0, 99.5, 98.8, 99.2),
        (98.8, 99.1, 98.0, 98.5),
    ])
    denied = allocate_add(path_state(losing, entry_index=0, index=2), parent_notional_usd=800.0, parent_wallet_usd=100.0, rule=rule)
    assert denied.eligible is False
    assert denied.reason == "PARENT_NOT_POSITIVE"


def test_portfolio_selector_prefers_edge_per_risk_and_respects_correlation_cap() -> None:
    result = select_portfolio_candidates(
        [
            PortfolioCandidate("btc", "BTC", "LONG", 0.04, 4.0, "crypto_beta"),
            PortfolioCandidate("eth", "ETH", "LONG", 0.04, 8.0, "crypto_beta"),
            PortfolioCandidate("sol", "SOL", "LONG", 0.03, 3.0, "sol"),
        ],
        global_risk_cap=0.07,
    )
    assert [item.candidate_id for item in result.accepted] == ["eth", "sol"]
    assert result.total_risk_fraction == 0.07
    assert any(item["candidate_id"] == "btc" and item["reason"] == "CORRELATION_GROUP_CAP" for item in result.rejected)


def test_independent_reference_matches_fixed_contract() -> None:
    frame = _frame([
        (100.0, 101.0, 99.5, 100.5),
        (101.0, 102.0, 100.0, 101.5),
        (103.0, 104.0, 102.0, 103.5),
    ])
    contract = replay_long_leg(frame, entry_index=0, spec=LegSpec("add1", 2, hard_stop_bps=500.0))
    reference = replay_fixed_long_reference(frame, entry_index=0, horizon_bars=2, hard_stop_bps=500.0, fees_bps=20.0)
    assert contract.exit_index == reference["exit_index"]
    assert contract.exit_reason == reference["exit_reason"]
    assert contract.net_return_bps == reference["net_return_bps"]
