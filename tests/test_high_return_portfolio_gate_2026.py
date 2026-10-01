import pandas as pd

from analysis.strategy_factory.high_return_portfolio_gate_2026 import (
    calendar_summary,
    classify,
    monte_carlo_drawdown,
    random_order_diagnostic,
)


def _ledger() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_time": pd.to_datetime(["2026-01-01", "2026-04-01", "2026-04-02"]),
            "portfolio_return_pct": [20.0, -5.0, 30.0],
        }
    )


def test_calendar_summary_splits_q1_q2() -> None:
    result = calendar_summary(_ledger())

    assert result["q1"]["trades"] == 1
    assert result["q2"]["trades"] == 2


def test_monte_carlo_drawdown_reports_quantiles() -> None:
    result = monte_carlo_drawdown(_ledger(), runs=10, seed=1)

    assert result["runs"] == 10
    assert "p95" in result["max_drawdown_pct"]


def test_random_order_diagnostic_is_not_hard_gate() -> None:
    ledger = _ledger()

    result = random_order_diagnostic(ledger, runs=10, seed=1)

    assert result["runs"] == 10
    assert result["status"] == "DIAGNOSTIC_ONLY_NOT_A_HARD_GATE"


def test_classify_passes_clean_candidate() -> None:
    summary = {
        "trades": 40,
        "compounded_return_pct": 250.0,
        "max_drawdown_pct": 20.0,
        "monte_carlo_order_risk": {"max_drawdown_pct": {"p95": 30.0}},
        "calendar": {
            "q1": {"compounded_return_pct": 10.0},
            "q2": {"compounded_return_pct": 10.0},
        },
    }
    decision, failed = classify(summary)

    assert decision == "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY"
    assert failed == []


def test_classify_fails_drawdown() -> None:
    summary = {
        "trades": 40,
        "compounded_return_pct": 250.0,
        "max_drawdown_pct": 50.0,
        "monte_carlo_order_risk": {"max_drawdown_pct": {"p95": 30.0}},
        "calendar": {
            "q1": {"compounded_return_pct": 10.0},
            "q2": {"compounded_return_pct": 10.0},
        },
    }

    decision, failed = classify(summary)

    assert decision == "PORTFOLIO_RESEARCH_MORE"
    assert "drawdown_gt_40" in failed
