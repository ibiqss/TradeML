import pandas as pd

from analysis.strategy_factory.high_return_sleeve_dedup_2026 import (
    combined_single_slot_ledger,
    overlap_ratio,
    summarize_overlay_ledger,
    trade_set_hash,
)


def _ledger() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_time": pd.to_datetime(["2026-01-01 00:00", "2026-01-02 00:00"]),
            "exit_time": pd.to_datetime(["2026-01-01 10:00", "2026-01-02 10:00"]),
            "symbol": ["BTC", "ETH"],
            "component": ["a", "b"],
            "portfolio_return_pct": [10.0, -2.0],
        }
    )


def test_trade_set_hash_is_order_insensitive() -> None:
    ledger = _ledger()

    assert trade_set_hash(ledger) == trade_set_hash(ledger.iloc[::-1].reset_index(drop=True))


def test_overlap_ratio_identical_is_one() -> None:
    ledger = _ledger()

    assert overlap_ratio(ledger, ledger.copy()) == 1.0


def test_summarize_overlay_ledger_uses_portfolio_returns() -> None:
    summary = summarize_overlay_ledger(_ledger())

    assert summary["trades"] == 2
    assert summary["compounded_return_pct"] > 0.0


def test_combined_single_slot_deduplicates_same_trade() -> None:
    ledger = _ledger()
    sleeves = [
        {"sleeve_id": "a", "ledger": ledger},
        {"sleeve_id": "b", "ledger": ledger.copy()},
    ]

    combined = combined_single_slot_ledger(sleeves)

    assert len(combined) == len(ledger)
