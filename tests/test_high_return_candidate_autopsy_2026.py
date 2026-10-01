import pandas as pd

from analysis.strategy_factory.high_return_candidate_autopsy_2026 import (
    quarter_label,
    session_label,
    summarize_group,
    summarize_returns,
)


def test_session_label_uses_utc_hour_buckets() -> None:
    assert session_label(pd.Timestamp("2026-01-01 02:00")) == "Asia"
    assert session_label(pd.Timestamp("2026-01-01 10:00")) == "Europe"
    assert session_label(pd.Timestamp("2026-01-01 20:00")) == "US"


def test_quarter_label_for_2026_regime() -> None:
    assert quarter_label(pd.Timestamp("2026-03-31 23:00")) == "q1"
    assert quarter_label(pd.Timestamp("2026-04-01 00:00")) == "q2"
    assert quarter_label(pd.Timestamp("2026-07-01 00:00")) == "q3_to_date"


def test_summarize_returns_reports_pf_and_drawdown() -> None:
    summary = summarize_returns(pd.Series([10.0, -5.0, 20.0]))

    assert summary["trades"] == 3
    assert summary["profit_factor"] == 6.0
    assert summary["max_drawdown_pct"] > 0.0


def test_summarize_group_orders_by_loss_sum() -> None:
    trades = pd.DataFrame(
        {
            "symbol": ["BTC", "BTC", "ETH"],
            "portfolio_return_pct": [-10.0, 5.0, -1.0],
            "mae_bps": [100.0, 50.0, 20.0],
            "mfe_bps": [10.0, 80.0, 30.0],
        }
    )

    rows = summarize_group(trades, "symbol")

    assert rows[0]["group"] == "BTC"
    assert rows[0]["loss_sum_pct"] == -10.0
