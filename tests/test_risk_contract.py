from analysis.strategy_factory.risk_contract import (
    DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    apply_risk_sizing,
    size_for_stop,
)
from analysis.strategy_factory.leveraged_exit_grid import _score


def test_size_for_stop_caps_wallet_risk_at_fifty_bps():
    result = size_for_stop(entry_price=100.0, stop_price=94.0, leverage_cap=10.0)
    assert result["valid"] is True
    assert result["notional_multiple"] < 1.0
    assert abs(float(result["risk_loss_bps"]) + 50.0) < 1e-6


def test_active_research_profile_is_five_percent_wallet_risk():
    assert DEFAULT_RESEARCH_RISK_BUDGET_PCT == 0.05
    result = size_for_stop(
        entry_price=100.0,
        stop_price=94.0,
        leverage_cap=10.0,
        risk_budget_pct=DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    )
    assert result["notional_multiple"] < 1.0
    assert abs(float(result["risk_loss_bps"]) + 500.0) < 1e-6


def test_realized_gap_loss_is_reported_as_budget_breach():
    rows, metrics, gates = apply_risk_sizing(
        [{"entry_price": 100.0, "initial_stop_price": 94.0, "net_return_bps": -1000.0}],
        leverage=10.0,
        risk_budget_pct=0.05,
    )
    assert rows[0]["risk_budget_breach"] is True
    assert metrics["risk_budget_breach_count"] == 1
    assert gates["risk_budget"]["status"] == "FAIL"


def test_missing_stop_is_a_hard_risk_budget_failure():
    rows, metrics, gates = apply_risk_sizing(
        [{"symbol": "SOL", "entry_price": 100.0, "net_return_bps": 100.0}],
        leverage=10.0,
    )
    assert len(rows) == 1
    assert metrics["missing_stop_count"] == 1
    assert gates["risk_budget"]["status"] == "FAIL"
    assert gates["liquidation_safety"]["status"] == "FAIL"


def test_wide_stop_fails_conservative_ten_x_safety_ceiling():
    _, metrics, gates = apply_risk_sizing(
        [{"symbol": "SOL", "entry_price": 100.0, "initial_stop_price": 92.0, "net_return_bps": 100.0}],
        leverage=10.0,
    )
    assert metrics["max_stop_pct"] == 0.08
    assert gates["risk_budget"]["status"] == "PASS"
    assert gates["liquidation_safety"]["status"] == "FAIL"


def test_safe_stop_and_positive_wallet_return_pass():
    _, metrics, gates = apply_risk_sizing(
        [
            {"symbol": "SOL", "entry_price": 100.0, "initial_stop_price": 97.0, "net_return_bps": 250.0},
            {"symbol": "SOL", "entry_price": 100.0, "initial_stop_price": 97.0, "net_return_bps": -20.0},
        ],
        leverage=10.0,
    )
    assert metrics["full"]["net_return_bps"] > 0
    assert gates["risk_budget"]["status"] == "PASS"
    assert gates["liquidation_safety"]["status"] == "PASS"
    assert gates["risk_performance"]["status"] == "PASS"


def test_leveraged_grid_score_reads_nested_risk_summary():
    result = {
        "metrics": {
            "leverage": 10.0,
            "horizon_bars": 12,
            "risk_sized_recent_120d": {"full": {"net_return_bps": 300.0}},
            "risk_sized_holdout_54d": {"full": {"net_return_bps": 200.0}},
            "risk_sized_stress_30bps": {"full": {"net_return_bps": 100.0}},
            "risk_sized_full": {"full": {"max_dd_bps": 150.0}},
        }
    }
    assert _score(result) > 0
