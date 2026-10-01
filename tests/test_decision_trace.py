from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from analysis.pipeline_contracts import (
    EXECUTABLE_SOURCE_ROLES,
    DecisionRecord,
    StrategyIdentity,
    canonical_hash,
)
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.decision_trace import (
    AVAILABILITY_BASIS,
    OBSERVED_AVAILABILITY_BASIS,
    _observed_availability_for_trace,
    bind_decision_trace,
    deserialize_decision_trace,
)


def _bars(start: str, count: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=count, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "open": 100.0,
            "high": 103.0,
            "low": 98.0,
            "close": 102.0,
            "volume": 100.0,
            "setup": 0.0,
            "oi6": 0.01,
            "shock": 1.0,
        },
        index=index,
    )


def _identity() -> StrategyIdentity:
    return StrategyIdentity(
        candidate_id="trace_candidate",
        candidate_version="v1",
        blueprint_hash="a" * 64,
        execution_profile_hash="b" * 64,
        parameter_hash="c" * 64,
        executable_sources={
            role: f"{index:x}" * 64
            for index, role in enumerate(EXECUTABLE_SOURCE_ROLES, start=1)
        },
    )


def _copy_result(result: dict) -> dict:
    copied = dict(result)
    copied["decisions"] = [dict(row) for row in result["decisions"]]
    return copied


def _serialized_trace() -> dict:
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    return bind_decision_trace(
        run_engine(frames, horizon=1), frames, _identity()
    ).to_dict()


def _reseal_record(record: dict) -> None:
    record["decision_hash"] = canonical_hash(
        {key: value for key, value in record.items() if key != "decision_hash"}
    )


def _reseal_trace(trace: dict) -> None:
    trace["trace_hash"] = canonical_hash(
        {key: trace[key] for key in ("schema_version", "strategy_identity", "engine_input_hash", "rows")}
    )


def test_real_engine_trace_binds_every_staggered_symbol_bar_with_assumed_provenance():
    btc = _bars("2025-01-01 00:00", 6)
    eth = _bars("2025-01-01 02:00", 4)
    btc.loc[btc.index[0], "setup"] = 1.0
    eth.loc[eth.index[1], "setup"] = 1.0
    frames = {"BTCUSDT": btc, "ETHUSDT": eth}
    engine_result = run_engine(frames, horizon=2)

    bound = bind_decision_trace(engine_result, frames, _identity())
    repeated = bind_decision_trace(engine_result, frames, _identity())

    assert len(bound.records) == len(btc) + len(eth)
    assert all(isinstance(record, DecisionRecord) for record in bound.records)
    assert [(row.record.symbol, row.record.bar_open) for row in bound.rows] == sorted(
        (row.record.symbol, row.record.bar_open) for row in bound.rows
    )
    assert {row.record.bar_open for row in bound.rows if row.record.symbol == "ETHUSDT"} == {
        stamp.isoformat() for stamp in eth.index
    }
    assert all(record.candidate_id == "trace_candidate" for record in bound.records)
    assert all(
        record.strategy_identity_hash == bound.strategy_identity.identity_hash
        for record in bound.records
    )
    assert all(record.available_at is None for record in bound.records)
    assert bound.availability_basis == AVAILABILITY_BASIS
    assert all(row.availability_basis == AVAILABILITY_BASIS for row in bound.rows)
    assert bound.trace_hash == repeated.trace_hash
    assert bound.to_dict() == repeated.to_dict()
    assert "scientific_gate" not in bound.to_dict()


@pytest.mark.parametrize("mutation, message", [
    ("missing", "decision_count"),
    ("duplicate", "duplicates_key"),
    ("extra", "decision_count"),
    ("malformed", "fields_invalid"),
])
def test_trace_rejects_missing_duplicate_extra_and_malformed_rows(mutation, message):
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = run_engine(frames, horizon=2)
    tampered = _copy_result(result)
    if mutation == "missing":
        tampered["decisions"].pop()
    elif mutation == "duplicate":
        tampered["decisions"][-1] = dict(tampered["decisions"][0])
    elif mutation == "extra":
        tampered["decisions"].append(dict(tampered["decisions"][0]))
    else:
        tampered["decisions"][0].pop("setup")

    with pytest.raises(ValueError, match=message):
        bind_decision_trace(tampered, frames, _identity())


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("bar_close", "2025-01-01T00:30:00+00:00", "bar_close_is_not_one_hour"),
        ("decision_at", "2025-01-01T02:00:00+00:00", "decision_at_must_equal_bar_close"),
        ("availability_basis", "observed-late", "availability_basis_must_be_bar_close_assumed"),
        ("available_at", "2025-01-01T01:00:05+00:00", "fields_invalid"),
        ("decision", "NO_SIGNAL", "setup_true_must_be_SIGNAL"),
    ],
)
def test_trace_rejects_timestamp_provenance_and_verdict_tampering(field, value, message):
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    frames["BTCUSDT"].loc[frames["BTCUSDT"].index[0], "setup"] = 1.0
    result = _copy_result(run_engine(frames, horizon=2))
    result["decisions"][0][field] = value

    with pytest.raises(ValueError, match=message):
        bind_decision_trace(result, frames, _identity())


def test_trace_rejects_setup_changed_after_engine_run():
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = _copy_result(run_engine(frames, horizon=2))
    result["decisions"][0].update(setup=True, decision="SIGNAL", reason="scheduled")

    with pytest.raises(ValueError, match="setup_does_not_match_input"):
        bind_decision_trace(result, frames, _identity())


def test_trace_binds_context_blocks_for_setup_and_no_setup_rows():
    frame = _bars("2025-01-01", 4)
    frame.loc[frame.index[1], "setup"] = 1.0
    frame["context_available"] = [False, False, True, True]
    frames = {"BTCUSDT": frame}
    result = run_engine(frames, horizon=2)

    assert [row["decision"] for row in result["decisions"]] == [
        "BLOCKED", "BLOCKED", "NO_SIGNAL", "NO_SIGNAL"
    ]
    assert [row["reason"] for row in result["decisions"][:2]] == [
        "required_context_unavailable", "required_context_unavailable"
    ]
    bound = bind_decision_trace(result, frames, _identity())
    assert [row.record.reason for row in bound.rows] == [
        "required_context_unavailable",
        "required_context_unavailable",
        "setup_false",
        "setup_false",
    ]
    assert all(row.record.available_at is None for row in bound.rows)

    tampered = _copy_result(result)
    tampered["decisions"][0]["reason"] = "setup_false"
    with pytest.raises(ValueError, match="context_unavailable_must_be_BLOCKED"):
        bind_decision_trace(tampered, frames, _identity())

    tampered = _copy_result(result)
    tampered["decisions"][1]["decision"] = "NO_SIGNAL"
    tampered["decisions"][1]["reason"] = "setup_false"
    with pytest.raises(ValueError, match="context_unavailable_must_be_BLOCKED"):
        bind_decision_trace(tampered, frames, _identity())


def test_trace_replay_rejects_changed_context_availability_mask():
    frame = _bars("2025-01-01", 4)
    frame.loc[frame.index[0], "setup"] = 1.0
    frame["context_available"] = [False, True, True, True]
    frames = {"BTCUSDT": frame}
    result = run_engine(frames, horizon=2)

    changed = {"BTCUSDT": frame.copy()}
    changed["BTCUSDT"].loc[changed["BTCUSDT"].index[0], "context_available"] = True
    with pytest.raises(ValueError, match="engine_input_hash_does_not_match_frames"):
        bind_decision_trace(result, changed, _identity())


def test_trace_does_not_accept_fabricated_context_availability_on_decision_row():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    result = _copy_result(run_engine(frames, horizon=1))
    result["decisions"][0]["context_available"] = False

    with pytest.raises(ValueError, match="fields_invalid"):
        bind_decision_trace(result, frames, _identity())


@pytest.mark.parametrize("column,value", [("close", 101.0), ("shock", 2.0)])
def test_trace_rejects_changed_price_or_context_after_engine_run(column, value):
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = run_engine(frames, horizon=2)
    changed = {"BTCUSDT": frames["BTCUSDT"].copy()}
    changed["BTCUSDT"].loc[changed["BTCUSDT"].index[1], column] = value
    with pytest.raises(ValueError, match="engine_input_hash_does_not_match_frames"):
        bind_decision_trace(result, changed, _identity())


def test_trace_rejects_missing_engine_input_hash():
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = dict(run_engine(frames, horizon=2))
    result.pop("engine_input_hash")
    with pytest.raises(ValueError, match="engine_input_hash_missing"):
        bind_decision_trace(result, frames, _identity())


def test_trace_hash_changes_when_consumed_prices_change_but_decisions_do_not():
    original = _bars("2025-01-01", 6)
    original.loc[original.index[0], "setup"] = 1
    changed = original.copy()
    changed["close"] = 101.0
    original_frames = {"BTCUSDT": original}
    changed_frames = {"BTCUSDT": changed}
    first_result = run_engine(original_frames, horizon=2)
    second_result = run_engine(changed_frames, horizon=2)
    first = bind_decision_trace(first_result, original_frames, _identity())
    second = bind_decision_trace(second_result, changed_frames, _identity())

    assert [row.record.to_dict() for row in first.rows] == [
        row.record.to_dict() for row in second.rows
    ]
    assert first_result["trades"][0]["net_return_bps"] != second_result["trades"][0]["net_return_bps"]
    assert first.engine_input_hash != second.engine_input_hash
    assert first.trace_hash != second.trace_hash
    assert first.to_dict()["engine_input_hash"] == first_result["engine_input_hash"]


def test_trace_rejects_future_or_unclosed_input_candles():
    # run_engine accepts replay timestamps; the binder must reject a candle
    # whose assumed close has not occurred yet.
    start = pd.Timestamp.now(tz="UTC").floor("h")
    frames = {"BTCUSDT": _bars(start.isoformat(), 2)}
    result = run_engine(frames, horizon=1)

    with pytest.raises(ValueError, match="future or not-yet-closed"):
        bind_decision_trace(result, frames, _identity())


def test_trace_rejects_noncontiguous_input_clock_even_with_matching_result_count():
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = run_engine(frames, horizon=2)
    gapped = {"BTCUSDT": frames["BTCUSDT"].drop(frames["BTCUSDT"].index[1])}

    with pytest.raises(ValueError, match="candle gap"):
        bind_decision_trace(result, gapped, _identity())


def test_trace_validates_identity_and_does_not_infer_late_source_availability():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    result = run_engine(frames, horizon=1)
    serialized_identity = _identity().to_dict()
    serialized_identity["candidate_version"] = "tampered"

    with pytest.raises(ValueError, match="identity_hash_mismatch"):
        bind_decision_trace(result, frames, serialized_identity)

    bound = bind_decision_trace(result, frames, _identity())
    assert all(record.available_at is None for record in bound.records)
    assert all(row.availability_basis == "bar-close-assumed" for row in bound.rows)


def test_trace_binds_explicit_observed_availability_and_changes_trace_hash():
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = run_engine(frames, horizon=2)
    observed = pd.Series(
        frames["BTCUSDT"].index + pd.Timedelta(hours=1),
        index=frames["BTCUSDT"].index,
    )

    assumed = bind_decision_trace(result, frames, _identity())
    bound = bind_decision_trace(
        result,
        frames,
        _identity(),
        observed_available_at={"BTCUSDT": observed},
    )

    assert bound.availability_basis == OBSERVED_AVAILABILITY_BASIS
    assert all(row.availability_basis == OBSERVED_AVAILABILITY_BASIS for row in bound.rows)
    assert all(
        record.available_at == record.bar_close
        for record in bound.records
    )
    assert all(record.decision_at == record.bar_close for record in bound.records)
    assert bound.trace_hash != assumed.trace_hash


def test_trace_availability_adapter_preserves_assumed_and_rejects_partial_clocks():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    entirely_unknown = pd.Series(
        pd.NaT, index=frames["BTCUSDT"].index, dtype="datetime64[ns, UTC]"
    )
    with pytest.raises(ValueError, match="requires observed source availability"):
        _observed_availability_for_trace(frames, {"BTCUSDT": entirely_unknown})
    assert _observed_availability_for_trace(
        frames,
        {"BTCUSDT": entirely_unknown},
        unknown_ohlcv_availability="bar_close_assumed_diagnostic_only",
    ) is None
    with pytest.raises(ValueError, match="requires observed source availability"):
        _observed_availability_for_trace(frames, None)

    partial = entirely_unknown.copy()
    partial.iloc[0] = frames["BTCUSDT"].index[0] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="complete_or_entirely_unknown"):
        _observed_availability_for_trace(frames, {"BTCUSDT": partial})

    result = run_engine(frames, horizon=2)
    assumed_trace = bind_decision_trace(
        result,
        frames,
        _identity(),
        observed_available_at=_observed_availability_for_trace(
            frames,
            {"BTCUSDT": entirely_unknown},
            unknown_ohlcv_availability="bar_close_assumed_diagnostic_only",
        ),
    )
    assert assumed_trace.availability_basis == "bar-close-assumed"
    assert all(record.available_at is None for record in assumed_trace.records)


def test_trace_availability_adapter_rejects_unknown_policy():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    unknown = pd.Series(pd.NaT, index=frames["BTCUSDT"].index, dtype="datetime64[ns, UTC]")
    with pytest.raises(ValueError, match="policy is unsupported"):
        _observed_availability_for_trace(
            frames,
            {"BTCUSDT": unknown},
            unknown_ohlcv_availability="allow_unknown",
        )


def test_trace_availability_adapter_rejects_mixed_symbol_scope_under_diagnostic_policy():
    frames = {
        symbol: _bars("2025-01-01", 3)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    }
    clocks = {
        symbol: pd.Series(
            frames[symbol].index + pd.Timedelta(hours=1),
            index=frames[symbol].index,
        )
        for symbol in frames
    }
    clocks["ETHUSDT"] = pd.Series(
        pd.NaT,
        index=frames["ETHUSDT"].index,
        dtype="datetime64[ns, UTC]",
    )
    clocks["SOLUSDT"] = pd.Series(
        pd.NaT,
        index=frames["SOLUSDT"].index,
        dtype="datetime64[ns, UTC]",
    )

    with pytest.raises(ValueError, match="complete_or_entirely_unknown"):
        _observed_availability_for_trace(
            frames,
            clocks,
            unknown_ohlcv_availability="bar_close_assumed_diagnostic_only",
        )


def test_trace_rejects_observed_receipt_after_close_time_decision():
    frames = {"BTCUSDT": _bars("2025-01-01", 4)}
    result = run_engine(frames, horizon=2)
    observed = pd.Series(
        frames["BTCUSDT"].index + pd.Timedelta(hours=1, seconds=5),
        index=frames["BTCUSDT"].index,
    )

    with pytest.raises(ValueError, match="observed_available_at_after_decision_at"):
        bind_decision_trace(
            result,
            frames,
            _identity(),
            observed_available_at={"BTCUSDT": observed},
        )


def test_trace_rejects_submicrosecond_receipt_instead_of_rounding_it_early():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    result = run_engine(frames, horizon=1)
    observed = pd.Series(
        [
            "2025-01-01T01:00:00.000000001+00:00",
            "2025-01-01T02:00:00+00:00",
            "2025-01-01T03:00:00+00:00",
        ],
        index=frames["BTCUSDT"].index,
    )

    with pytest.raises(ValueError, match="submicrosecond_timestamp_precision_unsupported"):
        bind_decision_trace(
            result,
            frames,
            _identity(),
            observed_available_at={"BTCUSDT": observed},
        )


def test_trace_requires_complete_observed_availability_clock():
    frames = {"BTCUSDT": _bars("2025-01-01", 3)}
    result = run_engine(frames, horizon=1)

    with pytest.raises(ValueError, match="cover_exactly_all_engine_symbols"):
        bind_decision_trace(result, frames, _identity(), observed_available_at={})


def test_deserialize_trace_valid_round_trip_and_expected_hashes():
    payload = _serialized_trace()

    verified = deserialize_decision_trace(
        payload,
        expected_strategy_identity_hash=payload["strategy_identity"]["identity_hash"],
        expected_engine_input_hash=payload["engine_input_hash"],
    )

    assert verified.to_dict() == payload
    assert verified.strategy_identity.identity_hash == payload["strategy_identity"]["identity_hash"]
    assert all(isinstance(row.record, DecisionRecord) for row in verified.rows)


def test_deserialize_trace_rejects_stale_trace_hash():
    payload = _serialized_trace()
    payload["trace_hash"] = "0" * 64

    with pytest.raises(ValueError, match="decision_trace_hash_mismatch"):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize("mutation, message", [
    ("row", "decision_record_hash_mismatch"),
    ("identity", "strategy_identity_hash_mismatch"),
])
def test_deserialize_trace_rejects_changed_rows_or_identity(mutation, message):
    payload = _serialized_trace()
    if mutation == "row":
        payload["rows"][0]["record"]["reason"] = "changed"
    else:
        payload["strategy_identity"]["candidate_version"] = "changed"

    with pytest.raises(ValueError, match=message):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize("mutation, message", [
    ("duplicate", "unique_and_deterministically_ordered"),
    ("unsorted", "unique_and_deterministically_ordered"),
])
def test_deserialize_trace_rejects_duplicate_or_unsorted_rows(mutation, message):
    payload = _serialized_trace()
    if mutation == "duplicate":
        payload["rows"][1] = deepcopy(payload["rows"][0])
    else:
        payload["rows"].reverse()
    _reseal_trace(payload)

    with pytest.raises(ValueError, match=message):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize("location, mutation", [
    ("top", "extra"),
    ("top", "missing"),
    ("row", "extra"),
    ("row", "missing"),
])
def test_deserialize_trace_rejects_extra_or_missing_fields(location, mutation):
    payload = _serialized_trace()
    target = payload if location == "top" else payload["rows"][0]
    if mutation == "extra":
        target["unexpected"] = True
    else:
        target.pop("trace_hash" if location == "top" else "setup")

    with pytest.raises(ValueError, match="payload_fields_invalid"):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("bar_open", "not-a-timestamp", "bar_open_must_be_utc_aware_timestamp_text"),
        ("decision", "MAYBE", "decision_must_be_SIGNAL_NO_SIGNAL_or_BLOCKED"),
    ],
)
def test_deserialize_trace_rejects_malformed_timestamp_or_decision(field, value, message):
    payload = _serialized_trace()
    record = payload["rows"][0]["record"]
    record[field] = value
    _reseal_record(record)
    _reseal_trace(payload)

    with pytest.raises(ValueError, match=message):
        deserialize_decision_trace(payload)


def test_deserialize_trace_rejects_setup_decision_inconsistency_after_resealing():
    payload = _serialized_trace()
    payload["rows"][0]["setup"] = True
    _reseal_trace(payload)

    with pytest.raises(ValueError, match="setup_true_must_be_SIGNAL_or_BLOCKED"):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize("field, value", [("candidate_id", "other"), ("timeframe", "5m")])
def test_deserialize_trace_rejects_record_identity_or_timeframe_mismatch(field, value):
    payload = _serialized_trace()
    record = payload["rows"][0]["record"]
    record[field] = value
    _reseal_record(record)
    _reseal_trace(payload)

    with pytest.raises(ValueError, match="record_identity_or_timeframe_mismatch"):
        deserialize_decision_trace(payload)


@pytest.mark.parametrize(
    "expected_hashes, message",
    [
        ({"expected_strategy_identity_hash": "f" * 64}, "expected_strategy_identity_hash_mismatch"),
        ({"expected_engine_input_hash": "e" * 64}, "expected_engine_input_hash_mismatch"),
    ],
)
def test_deserialize_trace_rejects_wrong_expected_hashes(expected_hashes, message):
    with pytest.raises(ValueError, match=message):
        deserialize_decision_trace(_serialized_trace(), **expected_hashes)
