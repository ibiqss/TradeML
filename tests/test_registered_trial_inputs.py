import hashlib
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from analysis.strategy_factory import registered_trial_inputs as registered_inputs
from data.historical_schema import OUTPUT_COLUMNS


def _frame(opens, *, received_at=None):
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
        if received_at is not None:
            row["received_at"] = received_at
        rows.append(row)
    columns = [*OUTPUT_COLUMNS]
    if received_at is not None:
        columns.append("received_at")
    return pd.DataFrame(rows, columns=columns)


def _put_csv(root, relative, frame):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = frame.to_csv(index=False).encode("utf-8")
    path.write_bytes(raw)
    reference = {
        "path": relative.replace("\\", "/"),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "role": "data",
    }
    return path, raw, reference


def _times(*values):
    return [pd.Timestamp(value) for value in values]


def _context_frame(timestamps, *, symbols=None, available_at=None):
    frame = pd.DataFrame({"event_at": timestamps, "value": range(len(timestamps))})
    if symbols is not None:
        frame["symbol"] = symbols
    if available_at is not None:
        frame["available_at"] = available_at
    return frame


def _put_context_csv(root, relative, frame):
    return _put_csv(root, relative, frame)


def test_verified_refs_expose_captured_bytes_and_require_exact_reference(tmp_path):
    _, raw, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )

    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    assert inputs.verified_inputs[0].reference == reference
    assert inputs.verified_inputs[0].verified_bytes == raw
    assert inputs.require(reference) is inputs.verified_inputs[0]
    with pytest.raises(ValueError, match="exact registered input"):
        inputs.require({"path": reference["path"], "sha256": reference["sha256"]})


def test_tampered_registered_hash_is_rejected(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    reference["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registered_inputs.verify_registered_inputs(tmp_path, [reference])


@pytest.mark.parametrize("relative", ["../outside.csv", "C:/outside.csv"])
def test_traversal_and_absolute_paths_are_rejected(tmp_path, relative):
    reference = {"path": relative, "sha256": "0" * 64}

    with pytest.raises(ValueError, match="root-relative|malformed|escapes root"):
        registered_inputs.verify_registered_inputs(tmp_path, [reference])


def test_symlink_to_file_outside_root_is_rejected(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.csv"
    outside.write_text("not an input", encoding="utf-8")
    link = tmp_path / "linked.csv"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"file symlinks are unavailable: {exc}")
    reference = {
        "path": link.name,
        "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
    }

    with pytest.raises(ValueError, match="symlink|unsafe|escapes root"):
        registered_inputs.verify_registered_inputs(tmp_path, [reference])


@pytest.mark.parametrize(
    ("references", "message"),
    [
        ("duplicate", "duplicate registered input path"),
        ("conflict", "conflicting SHA-256"),
    ],
)
def test_duplicate_or_conflicting_path_refs_are_rejected(tmp_path, references, message):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    second = dict(reference)
    if references == "conflict":
        second["sha256"] = "0" * 64

    with pytest.raises(ValueError, match=message):
        registered_inputs.verify_registered_inputs(tmp_path, [reference, second])


@pytest.mark.parametrize(
    ("opens", "message"),
    [
        (["2026-01-01T01:00:00", "2026-01-01T00:00:00"], "out of order"),
        (["2026-01-01T00:00:00", "2026-01-01T02:00:00"], "continuity"),
    ],
)
def test_strict_ohlcv_loader_rejects_unordered_or_gapped_data(tmp_path, opens, message):
    _, _, reference = _put_csv(tmp_path, "data/SOLUSDT_1h.csv", _frame(_times(*opens)))
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match=message):
        inputs.load_ohlcv(reference, timeframe="1h", naive_timezone="UTC")


def test_ohlcv_loader_requires_explicit_policy_for_legacy_naive_timestamps(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="explicit naive_timezone='UTC' policy"):
        inputs.load_ohlcv(reference, timeframe="1h")

    loaded = inputs.load_ohlcv(reference, timeframe="1h", naive_timezone="UTC")
    assert loaded.loc[0, "timestamp"] == pd.Timestamp("2026-01-01T00:00:00")


def test_strict_ohlcv_loader_rejects_future_unclosed_candles(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="close after decision_at"):
        inputs.load_ohlcv(
            reference,
            timeframe="1h",
            naive_timezone="UTC",
            decision_at="2026-01-01T00:30:00Z",
        )


def test_strict_ohlcv_loader_rejects_observed_availability_after_decision(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(
            _times("2026-01-01T00:00:00"),
            received_at="2026-01-01T02:00:00Z",
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="received after decision_at"):
        inputs.load_ohlcv(
            reference,
            timeframe="1h",
            naive_timezone="UTC",
            decision_at="2026-01-01T01:30:00Z",
            observed_available_at_column="received_at",
        )


def test_strict_ohlcv_loader_rejects_observed_availability_before_candle_close(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(
            _times("2026-01-01T00:00:00"),
            received_at="2026-01-01T00:59:00Z",
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="precede bar_close_utc"):
        inputs.load_ohlcv(
            reference,
            timeframe="1h",
            naive_timezone="UTC",
            observed_available_at_column="received_at",
        )


def test_loader_passes_captured_bytes_and_hash_to_strict_historical_reader(
    tmp_path, monkeypatch
):
    _, raw, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])
    observed = {}

    def fake_reader(path, **kwargs):
        observed["path"] = path
        observed.update(kwargs)
        frame = pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-01T00:00:00")]})
        frame.attrs["observed_available_at"] = [pd.Timestamp("2026-01-01T00:30:00Z")]
        return frame

    monkeypatch.setattr(registered_inputs, "read_historical_table", fake_reader)

    inputs.load_ohlcv(
        reference,
        timeframe="1h",
        naive_timezone="UTC",
        decision_at="2026-01-01T01:00:00Z",
        observed_available_at_column="received_at",
    )

    assert observed["path"] == inputs.verified_inputs[0].path
    assert observed["strict"] is True
    assert observed["timeframe"] == "1h"
    assert observed["decision_at"] == "2026-01-01T01:00:00Z"
    assert observed["observed_available_at_column"] == "received_at"
    assert observed["verified_bytes"] == raw
    assert observed["expected_sha256"] == reference["sha256"]


def test_exact_half_open_scope_returns_continuous_expected_candles(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(
            _times(
                "2026-01-01T00:00:00",
                "2026-01-01T01:00:00",
                "2026-01-01T02:00:00",
                "2026-01-01T03:00:00",
            )
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    loaded = inputs.load_ohlcv(
        reference,
        timeframe="1h",
        naive_timezone="UTC",
        scope_start="2026-01-01T01:00:00Z",
        scope_end="2026-01-01T03:00:00Z",
    )

    assert loaded["timestamp"].tolist() == _times(
        "2026-01-01T01:00:00", "2026-01-01T02:00:00"
    )


def test_encoded_ohlcv_symbol_must_match_expected_symbol(tmp_path):
    _, _, reference = _put_csv(
        tmp_path,
        "data/SOLUSDT_1h.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="path symbol"):
        inputs.load_ohlcv(
            reference, timeframe="1h", naive_timezone="UTC", expected_symbol="ETH"
        )


@pytest.mark.parametrize("declared_symbol", [None, "SOL"])
def test_expected_symbol_requires_verifiable_reference_identity(tmp_path, declared_symbol):
    _, _, reference = _put_csv(
        tmp_path,
        "data/opaque-history.csv",
        _frame(_times("2026-01-01T00:00:00")),
    )
    if declared_symbol is not None:
        reference["symbol"] = declared_symbol
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    if declared_symbol is None:
        with pytest.raises(ValueError, match="symbol cannot be verified"):
            inputs.load_ohlcv(
                reference,
                timeframe="1h",
                naive_timezone="UTC",
                expected_symbol="SOL",
            )
    else:
        loaded = inputs.load_ohlcv(
            reference,
            timeframe="1h",
            naive_timezone="UTC",
            expected_symbol="SOL",
        )
        assert len(loaded) == 1


def test_context_loader_reads_captured_csv_bytes_without_rereading_path(tmp_path):
    path, raw, reference = _put_context_csv(
        tmp_path,
        "context/SOLUSDT_market.csv",
        _context_frame(_times("2026-01-01T00:00:00Z"), symbols=["SOL"]),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])
    path.write_text(
        "event_at,value,symbol\n2026-01-02T00:00:00Z,9,ETH\n",
        encoding="utf-8",
    )

    result = inputs.load_context_table(reference, timestamp_column="event_at", expected_symbol="SOLUSDT")

    assert result.frame["event_at"].tolist() == _times("2026-01-01T00:00:00Z")
    assert result.point_in_time_status == "UNKNOWN"
    assert result.point_in_time_eligible is False
    assert inputs.verified_inputs[0].verified_bytes == raw
    with pytest.raises(FrozenInstanceError):
        result.point_in_time_status = "VERIFIED"


def test_context_loader_reads_parquet_from_captured_bytes(tmp_path):
    path = tmp_path / "context.parquet"
    original = _context_frame(
        _times("2026-01-01T00:00:00Z"),
        symbols=["SOL"],
    )
    original.to_parquet(path, index=False)
    raw = path.read_bytes()
    reference = {
        "path": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    _context_frame(
        _times("2026-01-02T00:00:00Z"),
        symbols=["ETH"],
    ).to_parquet(path, index=False)

    result = inputs.load_context_table(reference, timestamp_column="event_at")
    assert result.frame.loc[0, "event_at"] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert result.frame.loc[0, "symbol"] == "SOL"


def test_context_loader_parses_quoted_multiline_csv_records(tmp_path):
    frame = pd.DataFrame(
        {
            "event_at": ["2026-01-01T00:00:00Z"],
            "symbol": ["SOL"],
            "note": ["first line\nsecond line"],
        }
    )
    _, _, reference = _put_context_csv(tmp_path, "context/SOLUSDT_notes.csv", frame)
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    result = inputs.load_context_table(reference, timestamp_column="event_at")

    assert result.frame.loc[0, "note"] == "first line\nsecond line"


def test_context_loader_normalizes_nondefault_parquet_index_without_shifting_columns(tmp_path):
    path = tmp_path / "context.parquet"
    frame = pd.DataFrame(
        {
            "event_at": pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
            "symbol": ["SOL"],
            "value": [7],
        },
        index=pd.Index([42], name="source_row"),
    )
    frame.to_parquet(path, index=True)
    raw = path.read_bytes()
    reference = {"path": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        expected_symbol="SOL",
    )

    assert result.frame.loc[0, "event_at"] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert result.frame.loc[0, "symbol"] == "SOL"
    assert result.frame.loc[0, "value"] == 7
    assert result.frame.index.equals(pd.RangeIndex(1))


def test_context_loader_rejects_non_csv_and_non_parquet_suffix(tmp_path):
    path = tmp_path / "context.json"
    raw = b"{}"
    path.write_bytes(raw)
    reference = {
        "path": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="CSV or Parquet"):
        inputs.load_context_table(reference, timestamp_column="event_at")


@pytest.mark.parametrize(
    ("raw_csv", "message"),
    [
        ("event_at,event_at\n2026-01-01T00:00:00Z,2026-01-01T00:00:00Z\n", "duplicate columns"),
        ("value\n1\n", "missing 'event_at'"),
        ("event_at,value\n,1\n", "missing or invalid event_at"),
        ("event_at,value\nnot-a-time,1\n", "missing or invalid event_at"),
        ("event_at,value\n2026-01-01T00:00:00Z\n", "row width differs"),
        ("event_at,value\n2026-01-01T00:00:00Z,2026-01-02T00:00:00Z,7\n", "row width differs"),
    ],
)
def test_context_loader_rejects_duplicate_missing_and_invalid_columns_or_timestamps(
    tmp_path, raw_csv, message
):
    path = tmp_path / "context.csv"
    path.write_text(raw_csv, encoding="utf-8")
    raw = path.read_bytes()
    reference = {
        "path": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match=message):
        inputs.load_context_table(reference, timestamp_column="event_at")


def test_context_loader_rejects_row_symbols_conflicting_with_symbol_path(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context/SOLUSDT_context.csv",
        _context_frame(_times("2026-01-01T00:00:00Z"), symbols=["ETH"]),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="symbol column does not match"):
        inputs.load_context_table(reference, timestamp_column="event_at")


@pytest.mark.parametrize(
    ("timestamps", "message"),
    [
        (["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"], "duplicate event_at"),
        (["2026-01-01T01:00:00Z", "2026-01-01T00:00:00Z"], "out of order event_at"),
    ],
)
def test_context_loader_rejects_duplicate_or_out_of_order_timestamps(
    tmp_path, timestamps, message
):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context.csv",
        _context_frame(_times(*timestamps)),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match=message):
        inputs.load_context_table(reference, timestamp_column="event_at")


def test_context_loader_requires_explicit_timezone_for_naive_timestamps(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context.csv",
        _context_frame(["2026-01-01T00:00:00"]),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="timezone-naive"):
        inputs.load_context_table(reference, timestamp_column="event_at")

    result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        naive_timezone="UTC",
    )
    assert result.frame.loc[0, "event_at"] == pd.Timestamp("2026-01-01T00:00:00Z")


@pytest.mark.parametrize(
    ("relative", "reference_symbol", "row_symbol", "expected", "message"),
    [
        ("context/SOLUSDT_ticks.csv", None, "SOL", "SOLUSDT", None),
        ("context/SOLUSDT_ticks.csv", None, "ETH", "SOL", "column does not match"),
        ("context/ETHUSDT_ticks.csv", "SOL", "SOL", None, "path symbol"),
    ],
)
def test_context_loader_checks_symbols_across_column_reference_and_path(
    tmp_path, relative, reference_symbol, row_symbol, expected, message
):
    _, _, reference = _put_context_csv(
        tmp_path,
        relative,
        _context_frame(_times("2026-01-01T00:00:00Z"), symbols=[row_symbol]),
    )
    if reference_symbol is not None:
        reference["symbol"] = reference_symbol
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    if message is not None:
        with pytest.raises(ValueError, match=message):
            inputs.load_context_table(
                reference,
                timestamp_column="event_at",
                expected_symbol=expected,
            )
    else:
        result = inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            expected_symbol=expected,
        )
        assert len(result.frame) == 1


def test_context_loader_applies_half_open_scope_and_exact_delta(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context.csv",
        _context_frame(
            _times(
                "2026-01-01T00:00:00Z",
                "2026-01-01T01:00:00Z",
                "2026-01-01T02:00:00Z",
                "2026-01-01T03:00:00Z",
            )
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        scope_start="2026-01-01T01:00:00Z",
        scope_end="2026-01-01T03:00:00Z",
        expected_delta="1h",
    )
    assert result.frame["event_at"].tolist() == _times(
        "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"
    )


def test_context_loader_rejects_scope_gap_and_requires_both_scope_bounds(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context.csv",
        _context_frame(
            _times("2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z")
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="exact scope continuity"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            scope_start="2026-01-01T00:00:00Z",
            scope_end="2026-01-01T03:00:00Z",
            expected_delta="1h",
        )
    with pytest.raises(ValueError, match="provided together"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            scope_start="2026-01-01T00:00:00Z",
        )


def test_context_loader_distinguishes_unknown_from_verified_availability(tmp_path):
    _, _, unknown_reference = _put_context_csv(
        tmp_path,
        "context/unknown.csv",
        _context_frame(_times("2026-01-01T00:00:00Z")),
    )
    unknown_inputs = registered_inputs.verify_registered_inputs(tmp_path, [unknown_reference])
    unknown = unknown_inputs.load_context_table(
        unknown_reference,
        timestamp_column="event_at",
        decision_at="2026-01-01T01:00:00Z",
    )
    assert unknown.point_in_time_status == "UNKNOWN"
    assert unknown.point_in_time_eligible is False
    assert unknown.available_at is None
    assert unknown.decision_at is not None
    assert unknown.decision_at.iloc[0] == pd.Timestamp("2026-01-01T01:00:00Z")
    with pytest.raises(ValueError, match="not point-in-time eligible"):
        unknown_inputs.load_context_table(
            unknown_reference,
            timestamp_column="event_at",
            require_point_in_time=True,
        )

    _, _, known_reference = _put_context_csv(
        tmp_path,
        "context/known.csv",
        _context_frame(
            _times("2026-01-01T00:00:00Z"),
            available_at=["2026-01-01T00:30:00Z"],
        ),
    )
    known_inputs = registered_inputs.verify_registered_inputs(tmp_path, [known_reference])
    known = known_inputs.load_context_table(
        known_reference,
        timestamp_column="event_at",
        availability_column="available_at",
        decision_at="2026-01-01T01:00:00Z",
        require_point_in_time=True,
    )
    assert known.point_in_time_status == "VERIFIED"
    assert known.point_in_time_eligible is True


def test_context_loader_validates_declared_availability_and_decision_cutoff(tmp_path):
    _, _, missing_column_reference = _put_context_csv(
        tmp_path,
        "context/missing-availability.csv",
        _context_frame(_times("2026-01-01T00:00:00Z")),
    )
    missing_inputs = registered_inputs.verify_registered_inputs(
        tmp_path, [missing_column_reference]
    )
    with pytest.raises(ValueError, match="missing 'available_at'"):
        missing_inputs.load_context_table(
            missing_column_reference,
            timestamp_column="event_at",
            availability_column="available_at",
        )

    _, _, future_reference = _put_context_csv(
        tmp_path,
        "context/future.csv",
        _context_frame(
            _times("2026-01-01T00:00:00Z"),
            available_at=["2026-01-01T02:00:00Z"],
        ),
    )
    future_inputs = registered_inputs.verify_registered_inputs(tmp_path, [future_reference])
    with pytest.raises(ValueError, match="after decision_at"):
        future_inputs.load_context_table(
            future_reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at="2026-01-01T01:00:00Z",
        )


def test_context_loader_never_uses_a_later_scalar_cutoff_for_multiple_rows(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context/multiple.csv",
        _context_frame(
            _times("2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"),
            available_at=["2026-01-01T00:30:00Z", "2026-01-01T00:40:00Z"],
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    scalar_result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        availability_column="available_at",
        decision_at="2026-01-01T01:00:00Z",
    )
    assert scalar_result.point_in_time_status == "NOT_CHECKED"
    assert scalar_result.point_in_time_eligible is False
    with pytest.raises(ValueError, match="not point-in-time eligible"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at="2026-01-01T01:00:00Z",
            scope_start="2026-01-01T00:00:00Z",
            scope_end="2026-01-01T00:05:00Z",
            require_point_in_time=True,
        )

    # The first value became available after its own decision, despite being
    # available before the later row's decision and the scalar final cutoff.
    with pytest.raises(ValueError, match="after decision_at for its row"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at=["2026-01-01T00:20:00Z", "2026-01-01T00:50:00Z"],
        )


def test_context_loader_accepts_row_aligned_series_and_decision_clock_column(tmp_path):
    frame = _context_frame(
        _times("2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"),
        available_at=["2026-01-01T00:20:00Z", "2026-01-01T00:40:00Z"],
    )
    frame["decision_clock"] = ["2026-01-01T00:30:00Z", "2026-01-01T00:50:00Z"]
    _, _, reference = _put_context_csv(tmp_path, "context/decisions.csv", frame)
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    series_result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        availability_column="available_at",
        decision_at=pd.Series(frame["decision_clock"].tolist()),
    )
    column_result = inputs.load_context_table(
        reference,
        timestamp_column="event_at",
        availability_column="available_at",
        decision_at="decision_clock",
        require_point_in_time=True,
    )
    assert series_result.point_in_time_eligible is True
    assert series_result.available_at.tolist() == list(
        pd.to_datetime(frame["available_at"], utc=True)
    )
    assert series_result.decision_at.tolist() == list(
        pd.to_datetime(frame["decision_clock"], utc=True)
    )
    assert column_result.point_in_time_status == "VERIFIED"


def test_context_loader_checks_each_declared_decision_clock_row(tmp_path):
    frame = _context_frame(
        _times("2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"),
        available_at=["2026-01-01T00:40:00Z", "2026-01-01T00:40:00Z"],
    )
    frame["decision_at"] = [
        "2026-01-01T00:30:00Z",
        "2026-01-01T00:50:00Z",
    ]
    _, _, reference = _put_context_csv(tmp_path, "context/row-decisions.csv", frame)
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="after decision_at for its row"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at="decision_at",
        )


def test_context_loader_requires_timezone_policy_for_availability_values(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context.csv",
        _context_frame(
            ["2026-01-01T00:00:00Z"],
            available_at=["2026-01-01T00:30:00"],
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="missing or invalid available_at"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at="2026-01-01T01:00:00Z",
        )


def test_context_loader_rejects_misaligned_per_row_decision_series(tmp_path):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context/decisions.csv",
        _context_frame(
            _times("2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"),
            available_at=["2026-01-01T00:20:00Z", "2026-01-01T00:40:00Z"],
        ),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="row-aligned"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            availability_column="available_at",
            decision_at=pd.Series(
                ["2026-01-01T00:30:00Z", "2026-01-01T00:50:00Z"],
                index=[1, 2],
            ),
        )


@pytest.mark.parametrize(
    "naive_stamp",
    ["2026-03-08T02:30:00", "2026-11-01T01:30:00"],
)
def test_context_loader_rejects_nonexistent_or_ambiguous_local_timestamps(tmp_path, naive_stamp):
    _, _, reference = _put_context_csv(
        tmp_path,
        "context/local-time.csv",
        _context_frame([naive_stamp]),
    )
    inputs = registered_inputs.verify_registered_inputs(tmp_path, [reference])

    with pytest.raises(ValueError, match="missing or invalid event_at"):
        inputs.load_context_table(
            reference,
            timestamp_column="event_at",
            naive_timezone="America/New_York",
        )
