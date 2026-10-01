from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from live_trading.core.reference_decision_evidence import encode
from analysis.strategy_factory.three_reference_source_lineage import (
    CANDIDATE_IDS,
    PROVENANCE_SCHEMA_VERSION,
    SnapshotPayloadError,
    build_report,
    decode_snapshot_payload,
    open_snapshot_db_readonly,
    read_snapshots,
    run_diagnostic,
    feature_group,
    write_report_new,
)


STAMP = pd.Timestamp("2026-09-18T10:00:00Z")
DECISION = "2026-09-18T11:00:01+00:00"


def _captured_frame(*, oi: float = 123.5, funding: float = 0.001) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "open": [10.0],
            "close": [11.0],
            "flow_delta": [0.25],
            "open_interest": [oi],
            "funding_rate": [funding],
            "regime_id": [1],
            "decision_available_at": [DECISION],
            "source_context_policy": ["live_asof_v1"],
            "ohlcv_available_at": ["2026-09-18T11:00:00.100Z"],
            "flow_available_at": ["2026-09-18T11:00:00.200Z"],
            "oi_available_at": ["2026-09-18T10:59:50Z"],
            "funding_available_at": ["2026-09-18T08:00:00Z"],
        },
        index=pd.DatetimeIndex([STAMP]),
    )
    return frame


def _contract(*, oi_unit: str | None = "BASE_QUANTITY", oi_source: str | None = "LIVE_SNAPSHOT") -> dict:
    contract = {
        "schema_version": "three_reference_features_v1",
        "available_at": "2026-09-18T11:00:00+00:00",
        "decision_available_at": DECISION,
        "feature_schema_hashes": {candidate: f"hash-{i}" for i, candidate in enumerate(CANDIDATE_IDS)},
        "source_health": {
            "ohlcv": "fresh",
            "aggtrade_large_flow": "fresh",
            "oi": "fresh",
            "funding": "fresh",
        },
        "sources": {"oi": {"unit": oi_unit, "source": oi_source}},
    }
    return contract


def _database(path: Path, frame: pd.DataFrame | None = None, *, contract: dict | None = None) -> tuple[str, pd.DataFrame]:
    frame = frame if frame is not None else _captured_frame()
    envelope = encode(frame)
    envelope["feature_contract"] = contract if contract is not None else _contract()
    candle_time = frame.index[-1].isoformat()
    snapshot_id = "runtime:BTCUSDT:20260918T100000Z"
    connection = sqlite3.connect(path)
    connection.execute(
        """CREATE TABLE candle_input_snapshots (
        snapshot_id TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, symbol TEXT NOT NULL,
        candle_time TEXT NOT NULL, input_hash TEXT NOT NULL, payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL)"""
    )
    connection.execute(
        "INSERT INTO candle_input_snapshots VALUES(?,?,?,?,?,?,?)",
        (snapshot_id, "runtime", "BTCUSDT", candle_time, envelope["sha256"],
         json.dumps(envelope, sort_keys=True, separators=(",", ":")), DECISION),
    )
    connection.commit()
    connection.close()
    return envelope["sha256"], frame


def _local_frame(captured: pd.DataFrame, **changes) -> pd.DataFrame:
    local = captured.copy()
    for key, value in changes.items():
        local.loc[STAMP, key] = value
    return local


def _provenance(*, unit: str = "BASE_QUANTITY", source: str = "LIVE_SNAPSHOT", receipt: str = DECISION) -> dict:
    sources = {
        "ohlcv": {"event_time": "2026-09-18T11:00:00Z", "first_received_at": "2026-09-18T11:00:00.100Z"},
        "flow": {"event_time": "2026-09-18T11:00:00Z", "first_received_at": "2026-09-18T11:00:00.200Z"},
        "oi": {"event_time": "2026-09-18T10:55:00Z", "first_received_at": "2026-09-18T10:59:50Z", "unit": unit, "source": source},
        "funding": {"event_time": "2026-09-18T08:00:00Z", "first_received_at": "2026-09-18T08:00:00Z"},
    }
    # Allow an exact input to move just before the decision timestamp while
    # retaining receipts strictly at or before the per-hour cutoff.
    sources["funding"]["first_received_at"] = min(sources["funding"]["first_received_at"], receipt)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "asof_verified": True,
        "decision_available_at": DECISION,
        "sources": sources,
    }


def _record(
    db_path: Path,
    local: pd.DataFrame,
    proof: dict | None,
    *,
    captured: pd.DataFrame | None = None,
    contract: dict | None = None,
) -> dict:
    _database(db_path, frame=captured, contract=contract)
    provenance = {("BTCUSDT", STAMP.isoformat()): proof} if proof is not None else None
    return run_diagnostic(
        db_path,
        {"BTCUSDT": local},
        local_provenance=provenance,
        start=STAMP,
        end=STAMP + timedelta(hours=1),
    )["records"][0]


def test_corrupt_snapshot_sha_or_input_hash_is_rejected(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    _, frame = _database(db_path)
    connection = sqlite3.connect(db_path)
    payload = json.loads(connection.execute("SELECT payload_json FROM candle_input_snapshots").fetchone()[0])
    payload["data"] = payload["data"][:-4] + "AAAA"
    connection.execute("UPDATE candle_input_snapshots SET payload_json=?", (json.dumps(payload),))
    connection.commit()
    connection.close()

    with pytest.raises(SnapshotPayloadError, match="failed verification"):
        read_snapshots(db_path)

    valid = encode(frame)
    with pytest.raises(SnapshotPayloadError, match="input_hash does not match"):
        decode_snapshot_payload(
            valid,
            input_hash="0" * 64,
            snapshot_id="corrupt-row",
            symbol="BTCUSDT",
            candle_time=STAMP,
        )


def test_missingness_difference_is_reported_and_not_hidden_by_null_coercion(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    _, captured = _database(db_path, contract=_contract(oi_unit=None, oi_source=None))
    local = _local_frame(captured, flow_delta=float("nan"))
    proof = _provenance()
    # The captured OI source is absent in this fixture, so final status must
    # remain non-comparable even though the value diff itself is actionable.
    record = run_diagnostic(
        db_path,
        {"BTCUSDT": local},
        local_provenance={("BTCUSDT", STAMP.isoformat()): proof},
    )["records"][0]
    assert record["feature_value_status"] == "MISMATCH"
    assert record["first_differing_feature"]["feature"] == "flow_delta"
    assert record["first_differing_feature"]["reason"] == "missingness"
    assert record["first_differing_feature"]["group"] == "flow"
    assert record["missingness_difference_count"] == 1
    assert record["status"] == "NON_COMPARABLE"
    assert "OI_SOURCE_OR_UNIT_METADATA_UNKNOWN" in record["comparability_reasons"]


def test_numeric_tolerance_is_deterministic_for_exact_timestamp_match(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    captured = _captured_frame()
    local = _local_frame(captured, close=11.0 + 5e-13)
    record = _record(db_path, local, _provenance(), captured=captured)
    assert record["feature_value_status"] == "MATCH"
    assert record["differing_feature_count"] == 0
    assert record["status"] == "NON_COMPARABLE"
    assert record["unbound_provenance_assertions_consistent"] is True
    assert "RAW_SOURCE_RECONSTRUCTION_NOT_PERFORMED" in record["comparability_reasons"]
    assert "HASH_BOUND_SOURCE_PROVENANCE_MISSING" in record["comparability_reasons"]


def test_unhashed_feature_contract_cannot_promote_value_match_to_pass(tmp_path):
    captured = _captured_frame()
    first_db = tmp_path / "first.sqlite3"
    second_db = tmp_path / "second.sqlite3"
    first_hash, _ = _database(first_db, captured, contract=_contract())
    altered = _contract()
    altered["source_health"] = {
        "ohlcv": "fresh",
        "aggtrade_large_flow": "fresh",
        "oi": "fresh",
        "funding": "fresh",
    }
    altered["feature_schema_hashes"] = {
        candidate: "attacker-controlled" for candidate in CANDIDATE_IDS
    }
    second_hash, _ = _database(second_db, captured, contract=altered)
    assert first_hash == second_hash  # frame hash does not bind feature_contract

    proof = _provenance()
    report = run_diagnostic(
        second_db,
        {"BTCUSDT": captured.copy()},
        local_provenance={("BTCUSDT", STAMP.isoformat()): proof},
    )
    assert report["status"] == "NON_COMPARABLE"
    assert all(row["status"] == "NON_COMPARABLE" for row in report["records"])
    assert all(
        "HASH_BOUND_SOURCE_PROVENANCE_MISSING" in row["comparability_reasons"]
        for row in report["records"]
    )


def test_feature_family_labels_do_not_misclassify_arbitrary_names_as_oi():
    assert feature_group("point") == "other"
    assert feature_group("join_key") == "other"
    assert feature_group("agg_large_buy_quote_50k") == "flow"


def test_oi_unit_and_source_mismatch_are_exposed_even_when_values_match(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    captured = _captured_frame()
    local = _local_frame(captured)
    proof = _provenance(unit="CONTRACT_NOTIONAL", source="HISTORICAL_METRICS_5M")
    record = _record(db_path, local, proof, captured=captured)
    assert record["feature_value_status"] == "MATCH"
    assert record["oi_lineage"]["status"] == "MISMATCH"
    assert set(record["oi_lineage"]["mismatch_fields"]) == {"unit", "source"}
    # Different OI semantics make the raw values non-comparable, not a
    # strategy/data PASS or an ordinary feature-value mismatch.
    assert record["status"] == "NON_COMPARABLE"
    assert record["first_differing_feature"]["feature"] == "__oi_source_metadata__"


@pytest.mark.parametrize(
    ("source", "field", "value", "reason"),
    [
        ("oi", "event_time", "2026-09-18T11:00:02Z", "LOCAL_OI_EVENT_AFTER_CANDLE_CLOSE"),
        ("flow", "first_received_at", "2026-09-18T11:00:02Z", "LOCAL_FLOW_RECEIPT_AFTER_DECISION"),
    ],
)
def test_future_event_or_receipt_forces_non_comparable(tmp_path, source, field, value, reason):
    db_path = tmp_path / "runtime.sqlite3"
    captured = _captured_frame()
    local = _local_frame(captured)
    proof = _provenance()
    proof["sources"][source][field] = value
    record = _record(db_path, local, proof, captured=captured)
    assert record["feature_value_status"] == "MATCH"
    assert record["status"] == "NON_COMPARABLE"
    assert reason in record["comparability_reasons"]


def test_missing_receipt_bounded_provenance_is_non_comparable_not_pass(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    captured = _captured_frame()
    record = _record(db_path, _local_frame(captured), None, captured=captured)
    assert record["feature_value_status"] == "MATCH"
    assert record["status"] == "NON_COMPARABLE"
    assert "LOCAL_RECEIPT_BOUNDED_PROVENANCE_MISSING" in record["comparability_reasons"]


def test_missing_captured_receipt_fields_are_non_comparable(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    captured = _captured_frame().drop(columns=["flow_available_at"])
    local = captured.copy()
    _database(db_path, frame=captured)
    proof = _provenance()
    record = run_diagnostic(
        db_path,
        {"BTCUSDT": local},
        local_provenance={("BTCUSDT", STAMP.isoformat()): proof},
    )["records"][0]
    assert record["status"] == "NON_COMPARABLE"
    assert record["captured_causality_status"] == "NON_COMPARABLE"
    assert "CAPTURED_FLOW_RECEIPT_MISSING" in record["comparability_reasons"]


def test_output_refuses_to_overwrite_existing_artifact(tmp_path):
    target = tmp_path / "evidence.json"
    target.write_text('{"user_file":true}\n', encoding="utf-8")
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_report_new(target, {"status": "PASS"})
    assert target.read_bytes() == before


def test_sqlite_reader_is_read_only_and_does_not_modify_input(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    _, frame = _database(db_path)
    before = db_path.read_bytes()
    with open_snapshot_db_readonly(db_path) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM candle_input_snapshots")
    snapshots = read_snapshots(db_path)
    assert len(snapshots) == 1
    assert snapshots[0].frame.iloc[-1]["close"] == frame.iloc[-1]["close"]
    assert db_path.read_bytes() == before


def test_report_disclaims_raw_reconstruction_and_scientific_validity(tmp_path):
    db_path = tmp_path / "runtime.sqlite3"
    _, frame = _database(db_path)
    report = build_report(read_snapshots(db_path), {"BTC": frame})
    assert report["status"] == "NON_COMPARABLE"
    assert report["claim_limits"]["raw_source_reconstruction"] == "NOT_PERFORMED"
    assert report["claim_limits"]["scientific_status"] == "NOT_VALIDATED"
    assert report["claim_limits"]["economic_status"] == "NOT_VALIDATED"
    assert len(report["records"]) == 3
    assert {row["candidate_id"] for row in report["records"]} == set(CANDIDATE_IDS)
