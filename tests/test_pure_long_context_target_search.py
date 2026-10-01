import pandas as pd

from analysis.strategy_factory.pure_long_context_target_search import _join_asof


def test_join_asof_normalizes_precision_and_timezone_without_future_values():
    left_index = pd.DatetimeIndex([
        "2026-01-01T00:00:00.123456Z",
        "2026-01-01T01:00:00.123456Z",
        "2026-01-01T02:00:00.123456Z",
    ]).as_unit("us")
    right_index = pd.date_range(
        "2025-12-31 23:30:00.123456",
        periods=2,
        freq="5h",
        tz="Europe/Istanbul",
    ).as_unit("ms")
    left = pd.DataFrame({"close": [10.0, 20.0, 30.0]}, index=left_index)
    right = pd.DataFrame({"context": [1.0, 2.0]}, index=right_index)

    result = _join_asof(left, right, ["context"])

    assert result["context"].tolist() == [1.0, 1.0, 2.0]
    assert result.index.equals(left_index)
