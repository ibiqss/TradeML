from __future__ import annotations

from tools.independent_backtest_surface import _load_catalog, _load_trades


def test_69k_fill_surface_uses_canonical_raw_parent() -> None:
    surface = next(item for item in _load_catalog() if item.strategy_id == "LONG_FROZEN_CORE_69K")
    assert surface.source_kind == "canonical_raw_parent_csv"
    assert "asymmetric_pyramid" not in surface.source_path.name
    trades = _load_trades(surface)
    assert len(trades) == 250
    assert abs(sum(item.source_net_bps for item in trades) - 69255.74988684748) <= 1e-6


def test_69k_historical_exit_fill_is_not_derived_from_net_return() -> None:
    surface = next(item for item in _load_catalog() if item.strategy_id == "LONG_FROZEN_CORE_69K")
    trade = _load_trades(surface)[0]
    gross_from_price = trade.gross_bps
    assert abs(gross_from_price - (trade.source_net_bps + trade.exact_cost_bps)) <= 1e-6
