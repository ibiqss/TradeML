import hashlib

import pandas as pd
import pytest

from analysis.optimized_backtest import OptimizedBacktest
from data.candle_clock import HISTORICAL_AVAILABILITY_BASIS, validate_candle_clock
from data.historical_loader import load_historical_ohlcv, read_historical_table
from data.historical_schema import OUTPUT_COLUMNS


def _naive_times(*values):
    return pd.DatetimeIndex(pd.to_datetime(values))


def _indexed_frame(opens):
    index = _naive_times(*opens)
    return pd.DataFrame(
        {
            "open": [100.0] * len(index),
            "high": [101.0] * len(index),
            "low": [99.0] * len(index),
            "close": [100.0] * len(index),
            "volume": [1.0] * len(index),
        },
        index=index,
    )


def _historical_frame(opens):
    rows = []
    for opened in opens:
        row = {column: 0.0 for column in OUTPUT_COLUMNS if column != "timestamp"}
        row.update(
            {
                "timestamp": opened,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 2.0,
                "quote_volume": 200.0,
                "num_trades": 1,
                "taker_buy_volume": 1.0,
                "taker_buy_quote_volume": 100.0,
                "taker_sell_volume": 1.0,
                "taker_sell_quote_volume": 100.0,
                "taker_buy_ratio": 0.5,
                "delta_volume": 0.0,
                "delta_ratio": 0.0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def test_naive_historical_timestamps_are_adapted_to_utc_without_receipt_claim():
    raw = pd.DataFrame(
        {"timestamp": ["2026-01-01 00:00:00", "2026-01-01 01:00:00"]}
    )

    clock = validate_candle_clock(raw, "1h")

    assert str(clock.bar_open_utc.tz) == "UTC"
    assert str(clock.bar_close_utc.tz) == "UTC"
    assert clock.bar_open_utc[0] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert clock.bar_close_utc[0] == pd.Timestamp("2026-01-01T01:00:00Z")
    assert clock.availability_basis == HISTORICAL_AVAILABILITY_BASIS
    assert clock.observed_available_at_utc is None


def test_observed_availability_cannot_precede_bar_close():
    raw = pd.DataFrame({"timestamp": ["2026-01-01 00:00:00"]})

    exact_close = validate_candle_clock(
        raw,
        "1h",
        observed_available_at=["2026-01-01 01:00:00+00:00"],
    )
    assert exact_close.observed_available_at_utc[0] == exact_close.bar_close_utc[0]

    with pytest.raises(ValueError, match="precede bar_close_utc"):
        validate_candle_clock(
            raw,
            "1h",
            observed_available_at=["2026-01-01 00:59:59+00:00"],
        )


@pytest.mark.parametrize(
    "observed",
    [
        ["2026-01-01 01:00:00"],
        pd.DatetimeIndex(["2026-01-01 01:00:00"]),
    ],
)
def test_naive_receipt_time_is_not_promoted_to_observed_utc(observed):
    raw = pd.DataFrame({"timestamp": ["2026-01-01 00:00:00"]})

    with pytest.raises(ValueError, match="timezone-aware; naive receipt time is not evidence"):
        validate_candle_clock(raw, "1h", observed_available_at=observed)


def test_numeric_epoch_receipt_time_remains_an_unambiguous_observation():
    raw = pd.DataFrame({"timestamp": ["2026-01-01 00:00:00"]})
    observed_close_ms = int(pd.Timestamp("2026-01-01T01:00:00Z").timestamp() * 1000)

    clock = validate_candle_clock(raw, "1h", observed_available_at=[observed_close_ms])

    assert clock.observed_available_at_utc[0] == pd.Timestamp("2026-01-01T01:00:00Z")


@pytest.mark.parametrize(
    ("opens", "message"),
    [
        (["2026-01-01 01:00", "2026-01-01 00:00"], "out of order"),
        (["2026-01-01 00:00", "2026-01-01 00:00"], "duplicates"),
        (["2026-01-01 00:00", "2026-01-01 02:00"], "continuity"),
    ],
)
def test_validator_rejects_raw_order_duplicates_and_gaps(opens, message):
    raw = pd.DataFrame({"timestamp": opens})

    with pytest.raises(ValueError, match=message):
        validate_candle_clock(raw, "1h")


def test_validator_rejects_regular_but_off_grid_hourly_opens():
    raw = pd.DataFrame(
        {"timestamp": ["2026-01-01 00:30", "2026-01-01 01:30"]}
    )

    with pytest.raises(ValueError, match="not aligned"):
        validate_candle_clock(raw, "1h")


def test_backtest_cutoff_accepts_close_equal_and_rejects_future_close():
    frame = _indexed_frame(["2026-01-01 00:00", "2026-01-01 01:00"])
    backtest = OptimizedBacktest()

    result = backtest.run(
        frame,
        decision_at=pd.Timestamp("2026-01-01T02:00:00Z"),
    )
    assert result["error"] == "No trades"

    with pytest.raises(ValueError, match="close after decision_at"):
        backtest.run(
            frame,
            as_of=pd.Timestamp("2026-01-01T01:00:00Z"),
        )


def test_strict_historical_loader_cutoff_and_default_output(tmp_path):
    source = _historical_frame(
        [pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-01-01 01:00")]
    )
    source.to_csv(tmp_path / "SOLUSDT_1h.csv", index=False)

    accepted = load_historical_ohlcv(
        "SOL",
        tmp_path,
        "1h",
        decision_at=pd.Timestamp("2026-01-01T02:00:00Z"),
    )
    assert len(accepted) == 2
    assert accepted.attrs["availability_basis"] == HISTORICAL_AVAILABILITY_BASIS
    assert accepted.attrs["observed_available_at"] is None

    with pytest.raises(ValueError, match="close after decision_at"):
        load_historical_ohlcv(
            "SOL",
            tmp_path,
            "1h",
            as_of=pd.Timestamp("2026-01-01T01:00:00Z"),
        )

    legacy = load_historical_ohlcv("SOL", tmp_path, "1h")
    assert len(legacy) == 2
    assert list(legacy.columns) == [column for column in OUTPUT_COLUMNS if column != "timestamp"]
    assert legacy.index.tz is None


def test_historical_loader_preserves_explicit_observed_availability(tmp_path):
    source = _historical_frame([pd.Timestamp("2026-01-01 00:00")])
    source["received_at"] = ["2026-01-01T01:00:00+00:00"]
    source.to_csv(tmp_path / "SOLUSDT_1h.csv", index=False)

    loaded = load_historical_ohlcv(
        "SOL",
        tmp_path,
        "1h",
        decision_at=pd.Timestamp("2026-01-01T02:00:00Z"),
        observed_available_at_column="received_at",
    )

    assert loaded.attrs["availability_basis"] == "observed-receipt"
    observed = loaded.attrs["observed_available_at"]
    assert observed == ("2026-01-01T01:00:00+00:00",)
    # DataFrame attrs participate in equality checks inside pandas concat;
    # metadata must not carry a Series/array with ambiguous truth semantics.
    concatenated = pd.concat([loaded, loaded.copy()])
    assert len(concatenated) == 2
    assert concatenated.attrs["observed_available_at"] == observed


def test_historical_loader_does_not_upgrade_naive_receipt_column(tmp_path):
    source = _historical_frame([pd.Timestamp("2026-01-01 00:00")])
    source["received_at"] = ["2026-01-01 01:00:00"]
    source.to_csv(tmp_path / "SOLUSDT_1h.csv", index=False)

    with pytest.raises(ValueError, match="timezone-aware; naive receipt time is not evidence"):
        load_historical_ohlcv(
            "SOL",
            tmp_path,
            "1h",
            observed_available_at_column="received_at",
        )


def test_historical_loader_parses_the_hash_verified_bytes_not_a_reopened_path(tmp_path):
    source = _historical_frame([pd.Timestamp("2026-01-01 00:00")])
    original_bytes = source.to_csv(index=False).encode("utf-8")
    path = tmp_path / "SOLUSDT_1h.csv"
    path.write_bytes(original_bytes)
    mutated = source.copy()
    mutated["close"] = 999.0
    path.write_bytes(mutated.to_csv(index=False).encode("utf-8"))

    loaded = read_historical_table(
        path,
        timeframe="1h",
        verified_bytes=original_bytes,
        expected_sha256=hashlib.sha256(original_bytes).hexdigest(),
    )

    assert loaded.loc[0, "close"] == 100.0


def test_historical_loader_rejects_mismatched_verified_bytes(tmp_path):
    path = tmp_path / "SOLUSDT_1h.csv"
    source = _historical_frame([pd.Timestamp("2026-01-01 00:00")])
    raw = source.to_csv(index=False).encode("utf-8")
    path.write_bytes(raw)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_historical_table(
            path,
            timeframe="1h",
            verified_bytes=raw,
            expected_sha256="0" * 64,
        )


def test_backtest_without_cutoff_keeps_legacy_behavior():
    frame = _indexed_frame(["2026-01-01 00:00", "2026-01-01 01:00"])

    result = OptimizedBacktest().run(frame)

    assert result["error"] == "No trades"


@pytest.mark.parametrize(
    ("opens", "message"),
    [
        (["2026-01-01 01:00", "2026-01-01 00:00"], "out of order"),
        (["2026-01-01 00:00", "2026-01-01 02:00"], "continuity"),
    ],
)
def test_backtest_without_cutoff_rejects_invalid_raw_clock(opens, message):
    with pytest.raises(ValueError, match=message):
        OptimizedBacktest().run(_indexed_frame(opens))
