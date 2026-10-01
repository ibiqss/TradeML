import pandas as pd

from analysis.strategy_factory.high_return_repair_gauntlet_2026 import (
    add_filter_context,
    filter_trades,
    keep_mask_for_filter,
)


def _sample_trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_time": pd.to_datetime(
                ["2026-01-01 02:00", "2026-01-01 10:00", "2026-01-01 20:00"]
            ),
            "symbol": ["BTC", "ETH", "SOL"],
            "component": ["a", "b", "a"],
        }
    )


def test_add_filter_context_adds_session_and_quarter() -> None:
    out = add_filter_context(_sample_trades())

    assert out["session"].tolist() == ["Asia", "Europe", "US"]
    assert out["quarter"].tolist() == ["q1", "q1", "q1"]


def test_keep_mask_for_session_veto() -> None:
    trades = add_filter_context(_sample_trades())

    assert keep_mask_for_filter(trades, "veto_session::Asia").tolist() == [False, True, True]


def test_filter_trades_for_symbol_veto() -> None:
    out = filter_trades(_sample_trades(), "veto_symbol::ETH")

    assert out["symbol"].tolist() == ["BTC", "SOL"]


def test_filter_trades_for_component_veto() -> None:
    out = filter_trades(_sample_trades(), "veto_component::a")

    assert out["symbol"].tolist() == ["ETH"]
