"""Receipt-vs-close checks must hold for engine clocks in any datetime64 unit."""
import pandas as pd
import pytest

from research.execution.rule_lifecycle_inputs import _close_nanoseconds, _utc_nanoseconds


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_close_nanoseconds_ignore_the_index_unit(unit):
    index = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC").as_unit(unit)
    closes = _close_nanoseconds(index)
    expected = pd.date_range("2024-01-01 01:00", periods=3, freq="h", tz="UTC").as_unit("ns").asi8
    assert list(closes) == list(expected)
    early = _utc_nanoseconds(["2024-01-01T00:59:59+00:00"], "receipt")
    assert (early < closes[:1]).all()  # a receipt before the close is detected for every unit
