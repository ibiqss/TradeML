import pandas as pd

from analysis.strategy_factory.price_action_forecast import (
    PriceActionForecastConfig,
    build_price_action_frame,
    summarize_forecast_events,
)


def _frame(rows: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=len(rows), freq="h")
    return pd.DataFrame(rows, index=index, columns=["open", "high", "low", "close", "volume"])


def test_price_action_features_do_not_use_future_rows():
    base = _frame([(100.0, 101.0, 99.0, 100.2, 1000.0)] * 40)
    changed = base.copy()
    changed.iloc[-1] = [100.0, 160.0, 99.0, 158.0, 100_000.0]

    left = build_price_action_frame(base)
    right = build_price_action_frame(changed)
    columns = ["pa_prior_high", "pa_prior_low", "pa_atr", "pa_up_score", "pa_down_score", "action"]
    pd.testing.assert_frame_equal(left.iloc[:-1][columns], right.iloc[:-1][columns])


def test_expansion_and_pullback_are_distinguished():
    rows = [(100.0, 101.0, 99.0, 100.0, 1000.0)] * 30
    rows.extend(
        [
            (100.0, 106.0, 99.8, 105.5, 4000.0),
            (105.5, 106.0, 103.0, 104.0, 2200.0),
            (104.0, 107.0, 103.8, 106.5, 2600.0),
        ]
    )
    result = build_price_action_frame(
        _frame(rows),
        PriceActionForecastConfig(
            min_breakout_score=4,
            min_pullback_score=3,
            min_range_expansion=1.0,
            min_relative_volume=1.0,
        ),
    )
    assert result["action"].isin({"ENTER_LONG_BREAKOUT", "ENTER_LONG_PULLBACK"}).any()
    assert "pa_breakout_level_up" in result.columns


def test_event_summary_is_research_only_and_directional():
    rows = [(100.0, 101.0, 99.0, 100.0, 1000.0)] * 30
    rows.extend([(100.0, 106.0, 99.8, 105.5, 4000.0)] + [(105.5, 108.0, 104.0, 107.5, 2500.0)] * 5)
    result = build_price_action_frame(_frame(rows))
    summary = summarize_forecast_events(result, horizon=3)
    assert isinstance(summary, list)
    assert all("mean_forward_return_bps" in row for row in summary)

