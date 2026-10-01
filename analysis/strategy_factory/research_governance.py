"""Registered research plans and evidence-bound reports, not another backtester.

This boundary validates provenance/completeness. It never claims to prove the
truth of arbitrary producer code, never runs orders, and never promotes live.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import types
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STORE = "analysis/research_protocol/registrations"
CHECKS = {
    "causality": "prefix_invariance_and_outcome_availability",
    "data_coverage": "source_level_continuity",
    "ledger_arithmetic": "price_fill_cost_reconciliation",
    "minimum_closed_trades": "minimum_closed_trade_count",
    "full_pf": "full_sample_profit_factor",
    "recent_positive": "recent_120d_positive_net_bps",
    "holdout_positive": "holdout_positive_net_bps",
    "stress_positive": "cost_stress_positive_net_bps",
    "max_drawdown": "maximum_drawdown_below_threshold",
    "walk_forward": "purged_rolling_refit",
    "monte_carlo": "calendar_block_path_preserving",
    "timing_controls": "same_scope_shifted_random_latency",
    "cost_stress": "frozen_cost_scenarios",
    "independent_signal": "separate_signal_implementation",
    "portfolio_risk": "synchronous_mark_to_market_overlap",
    "random_p90_beaten": "same_lifecycle_randomized_signal_control",
}
BLUEPRINT_FIELDS = ("market_mechanism", "setup", "trigger", "confirmation", "invalidation", "exit_model", "risk_model", "validation_gates")
PASS_EVIDENCE_MARKERS = {
    "causality": ("real_prefix_decisions_checked", "source_seed", "prefix_checks"),
    "data_coverage": ("inputs", "scope", "boundary"),
    "ledger_arithmetic": ("ledger", "ledger_path", "rows", "max_abs_price_error_bps"),
    "walk_forward": ("folds", "windows", "refit_folds"),
    "monte_carlo": ("runs", "seed", "paths", "p05_final_bps", "max_drawdown_p95"),
    "timing_controls": ("scenarios", "required_scenarios", "latency_map", "control_comparison"),
    "cost_stress": ("scenarios", "required_scenarios", "source_artifacts"),
    "independent_signal": ("implementation", "generated_event_count", "parity_comparison", "source_read_guard"),
    "portfolio_risk": ("portfolio", "overlap", "mark_to_market", "max_drawdown"),
    "minimum_closed_trades": ("trade_count", "required"),
    "full_pf": ("profit_factor", "threshold"),
    "recent_positive": ("net_bps", "window"),
    "holdout_positive": ("net_bps", "window"),
    "stress_positive": ("net_bps", "window"),
    "max_drawdown": ("max_drawdown_bps", "threshold_bps"),
    "random_p90_beaten": ("actual_net_bps", "p90_net_bps", "runs", "seed"),
}
IDENTITY_KEYS = ("candidate_id", "candidate_version", "registration_hash")
ROW_VALUE_KEYS = ("net_bps", "net_return_bps", "pnl_bps", "return_bps", "profit_bps", "pnl")
CANONICAL_PERFORMANCE_THRESHOLDS = {
    "minimum_closed_trades": 80,
    "full_pf": 1.20,
}
COST_STRESS_SCENARIO_ROSTER = (
    "S1_ACCOUNT_REALISTIC",
    "S2_OPERATIONAL_P75",
    "S3_HOSTILE_100",
    "S4_TAIL_200",
)
# This is the protocol-level scenario contract.  Producers may persist richer
# calibration details, but they cannot rename a scenario or silently weaken
# its latency/funding/cost floor and fill semantics.
COST_STRESS_SCENARIO_DEFINITIONS = {
    "S1_ACCOUNT_REALISTIC": {
        "latency_5m_bars": 0,
        "funding": True,
        "minimum_round_trip_cost_bps": 0.0,
        "partial_fill_fraction": 1.0,
        "fee_bps_per_side": 5.0,
        "slippage_required": True,
    },
    "S2_OPERATIONAL_P75": {
        "latency_5m_bars": 3,
        "funding": True,
        "minimum_round_trip_cost_bps": 0.0,
        "partial_fill_fraction": 1.0,
        "fee_bps_per_side": 5.0,
        "slippage_required": True,
    },
    "S3_HOSTILE_100": {
        "latency_5m_bars": 1,
        "funding": True,
        "minimum_round_trip_cost_bps": 100.0,
        "partial_fill_fraction": 1.0,
        "fee_bps_per_side": 5.0,
        "slippage_required": True,
    },
    "S4_TAIL_200": {
        "latency_5m_bars": 2,
        "funding": True,
        "minimum_round_trip_cost_bps": 200.0,
        "partial_fill_fraction": 0.5,
        "fee_bps_per_side": 5.0,
        "slippage_required": True,
    },
}
COST_STRESS_EXPECTED_SOURCE_SELECTORS = {
    "LONG_FROZEN_CORE_69K": {"format": "csv", "scenario": "raw_reference"},
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": {
        "format": "canonical_validation",
        "experiment_id": "short_70k_causal_ranker_SIDEWAYS_LOWVOL_96",
    },
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": {
        "format": "canonical_validation",
        "experiment_id": "short_70k_causal_ranker_TRANSITION_96",
    },
}
COST_STRESS_EXPECTED_SOURCE_PATHS = {
    "LONG_FROZEN_CORE_69K": "archive/strategy_surface_overflow_20260903/long_69k_parent_execution_readiness_ledger_20260831.csv",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
}
TIMING_SCENARIO_ROLES = {"base", "shifted", "random"}
EVENT_TIME_KEYS = (
    "signal_available_at",
    "signal_time",
    "decision_time",
    "test_time",
    "event_time",
    "timestamp",
    "time",
    "entry_time",
)
EVENT_ID_KEYS = ("trade_id", "event_id", "signal_id", "id")
EVENT_MARKER_KEYS = ("signal", "is_signal", "selected", "accepted", "decision", "triggered")
MASK_VALUE_KEYS = ("mask", "values", "signal_mask", "signals", "bits")



def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _normalized_root(root: Path) -> Path:
    from analysis.strategy_factory.trial_receipts import _root_directory

    return _root_directory(Path(root))


def _read_verified_bytes(root: Path, ref: dict, label: str) -> tuple[Path, bytes]:
    """Read the exact artifact bytes whose digest was verified under root."""
    from analysis.strategy_factory.trial_receipts import _root_verified_bytes

    if not isinstance(ref, dict):
        raise ValueError("explicit artifact reference required")
    relative = ref.get("path")
    if isinstance(relative, str):
        relative = relative.replace("\\", "/")
    return _root_verified_bytes(
        Path(root),
        {"path": relative, "sha256": ref.get("sha256")},
        label=label,
    )


def _parse_json_bytes(raw: bytes, label: str) -> Any:
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"non-finite JSON value: {value}")

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} is malformed JSON") from exc


def resolve(root: Path, name: str) -> Path:
    root_path = _normalized_root(root)
    path = (root_path / name).resolve()
    if not path.is_relative_to(root_path):
        raise ValueError("artifact outside project root")
    if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in path.parts):
        raise ValueError("secret file is not research evidence")
    return path


def reference(root: Path, ref: dict) -> Path:
    path, _ = _read_verified_bytes(root, ref, "research artifact")
    return path


def _registered_path_key(value: Any) -> str:
    """Normalize root-relative refs with the project's Windows path rules.

    Registrations are portable JSON but this workspace/runtime uses Windows
    path semantics.  Treat slash, backslash, and case aliases as one file when
    enforcing exact artifact-to-input cardinality.
    """
    if not isinstance(value, str):
        return ""
    return os.path.normcase(os.path.normpath(value.replace("\\", "/")))


def _read_verified_json(root: Path, ref: dict) -> dict:
    """Read one root-contained artifact through a handle-bound digest check."""
    _, raw = _read_verified_bytes(root, ref, "verified research artifact")
    value = _parse_json_bytes(raw, "verified research artifact")
    if not isinstance(value, dict):
        raise ValueError("verified research artifact must be a JSON object")
    return value


def _finite_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(float(value))


def _evidence_time(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} requires an ISO-8601 timestamp")
    try:
        return instant(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} has an invalid timestamp") from exc


def _path_points(path: Any, label: str) -> list[dict[str, Any]]:
    """Return typed mark-to-market points from one persisted path."""

    if isinstance(path, dict):
        path = path.get("points") or path.get("mark_to_market")
    if not isinstance(path, list) or len(path) < 2 or any(not isinstance(point, dict) for point in path):
        raise ValueError(f"{label} requires at least two typed mark-to-market points")
    points: list[dict[str, Any]] = []
    previous: datetime | None = None
    for index, point in enumerate(path):
        stamp = point.get("time", point.get("timestamp"))
        current = _evidence_time(stamp, f"{label}[{index}]")
        equity = point.get("equity", point.get("equity_bps"))
        if not _finite_number(equity):
            raise ValueError(f"{label}[{index}] requires finite equity")
        if previous is not None and current <= previous:
            raise ValueError(f"{label} timestamps must be strictly increasing")
        exposure = point.get("exposure_pct")
        positions = point.get("open_positions", point.get("positions"))
        if exposure is not None and not _finite_number(exposure):
            raise ValueError(f"{label}[{index}] exposure must be finite")
        if positions is not None and type(positions) is not int:
            raise ValueError(f"{label}[{index}] positions must be an integer")
        points.append(point)
        previous = current
    return points


def _read_structured_artifact(root: Path, ref: dict, label: str) -> tuple[Path, dict[str, Any]]:
    """Load a referenced JSON artifact after verifying its immutable ref.

    A hash proves that the bytes are unchanged; it does not prove that the
    bytes are the artifact the evidence claims to use.  The PASS validators
    therefore use this helper for role-specific evidence rather than treating
    an arbitrary project JSON file as a measurement.
    """

    path, raw = _read_verified_bytes(root, ref, label)
    if path.suffix.lower() != ".json":
        raise ValueError(f"{label} must be a structured JSON artifact")
    try:
        payload = _parse_json_bytes(raw, label)
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must be a JSON object")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not readable structured evidence") from exc
    return path, payload


def _check_embedded_identity(
    payload: dict[str, Any], evidence: dict[str, Any], label: str, *, required: bool = False
) -> None:
    """Reject a referenced artifact that declares a different research run.

    The report-level evidence envelope is identity checked by ``validate_report``.
    For nested artifacts used by quantitative checks, that is not sufficient:
    an otherwise valid hash can point at a result from another candidate or
    registration.  Those callers set ``required=True`` so all three identity
    fields must be present in both objects.
    """

    for key in IDENTITY_KEYS:
        if required and (
            not isinstance(evidence.get(key), str)
            or not evidence[key].strip()
            or not isinstance(payload.get(key), str)
            or not payload[key].strip()
        ):
            raise ValueError(f"{label} requires identity-bound artifact: {key}")
        if key in payload and payload.get(key) != evidence.get(key):
            raise ValueError(f"{label} identity mismatch: {key}")


def _identity_artifact(root: Path, ref: dict[str, Any], evidence: dict[str, Any], label: str) -> dict[str, Any]:
    """Read a nested JSON artifact and require it to belong to this run."""

    _, payload = _read_structured_artifact(root, ref, label)
    _check_embedded_identity(payload, evidence, label, required=True)
    return payload


def _declared_artifact(value: Any) -> bool:
    return isinstance(value, dict) and "path" in value and "sha256" in value


def _first_artifact(value: Any, keys: tuple[str, ...]) -> dict[str, Any] | None:
    for key in keys:
        candidate = value.get(key) if isinstance(value, dict) else None
        if _declared_artifact(candidate):
            return candidate
    if isinstance(value, dict):
        for container_name in ("artifacts", "artifact_refs", "references"):
            container = value.get(container_name)
            if not isinstance(container, dict):
                continue
            for key in keys:
                candidate = container.get(key)
                if _declared_artifact(candidate):
                    return candidate
    return None


def _require_evidence_identity(evidence: dict[str, Any], label: str) -> None:
    for key in IDENTITY_KEYS:
        if not isinstance(evidence.get(key), str) or not evidence[key].strip():
            raise ValueError(f"{label} requires identity-bound evidence: {key}")


def _finite_measurement(value: Any, label: str) -> float:
    if not _finite_number(value):
        raise ValueError(f"{label} requires a finite numeric measurement")
    return float(value)


def _row_measurement(row: Any, label: str) -> float:
    if _finite_number(row):
        return float(row)
    if not isinstance(row, dict):
        raise ValueError(f"{label} contains a malformed persisted row")
    measurements: list[float] = []
    for key in ROW_VALUE_KEYS:
        if key in row:
            measurements.append(_finite_measurement(row[key], f"{label}.{key}"))
    metrics = row.get("metrics")
    if isinstance(metrics, dict):
        for key in ROW_VALUE_KEYS:
            if key in metrics:
                measurements.append(_finite_measurement(metrics[key], f"{label}.metrics.{key}"))
    if not measurements:
        raise ValueError(f"{label} requires a persisted net-bps value")
    if any(
        not math.isclose(value, measurements[0], rel_tol=1e-9, abs_tol=1e-6)
        for value in measurements[1:]
    ):
        raise ValueError(f"{label} contains conflicting persisted net-bps aliases")
    return measurements[0]


def _mtm_return_measurement(row: Any, label: str) -> float:
    """Read a bar-level MTM return, never a closed-trade net alias."""

    if not isinstance(row, dict) or "mtm_return_bps" not in row:
        raise ValueError(f"{label} requires an explicit mtm_return_bps field")
    return _finite_measurement(row["mtm_return_bps"], f"{label}.mtm_return_bps")


def _persisted_rows(payload: dict[str, Any], label: str, keys: tuple[str, ...] = ("rows", "trades", "events")) -> list[Any]:
    for key in keys:
        if key in payload:
            rows = payload[key]
            if not isinstance(rows, list):
                raise ValueError(f"{label} requires a persisted row list")
            return rows
    raise ValueError(f"{label} requires persisted rows")


def _rows_summary(rows: list[Any], label: str) -> tuple[int, float]:
    values = [_row_measurement(row, f"{label}[{index}]") for index, row in enumerate(rows)]
    return len(values), math.fsum(values)


def _assert_close(actual: Any, expected: float, label: str) -> None:
    if not _finite_number(actual) or not math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"{label} disagrees with persisted rows")


def _quantile(values: list[float], probability: float, label: str = "quantile") -> float:
    if not values:
        raise ValueError(f"{label} requires non-empty persisted values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _timeline_from_value(value: Any, label: str) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        value = value.get("timeline") or value.get("points") or value.get("path") or value.get("rows")
    return _path_points(value, label)


def _equity_summary(points: list[dict[str, Any]], label: str) -> tuple[float, float]:
    equities = [float(point.get("equity", point.get("equity_bps"))) for point in points]
    peak = equities[0]
    max_drawdown = 0.0
    for equity in equities:
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return equities[-1] - equities[0], max_drawdown


def _validate_data_input_content(
    root: Path, item: dict[str, Any], context: dict[str, Any] | None = None
) -> set[str]:
    """Require source-shaped coverage metadata, not a generic JSON envelope."""

    path, raw = _read_verified_bytes(root, item, "data_coverage input")
    suffix = path.suffix.lower()
    # Only formats whose rows and timestamps are read below are accepted.
    # ``.feather`` and ``.jsonl`` used to fall through this function after
    # hash/metadata checks, allowing a non-data blob plus forged counters to
    # satisfy data_coverage.
    if suffix not in {".parquet", ".csv", ".json"}:
        raise ValueError("data_coverage input is not a supported data artifact")
    payload: dict[str, Any] | None = None
    tabular_frame = None
    scope = None
    expected_symbols: list[str] = []
    symbol_values: list[str] | None = None
    if isinstance(context, dict):
        plan = context.get("plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("scope"), dict):
            raise ValueError("data_coverage PASS requires the registered plan scope")
        scope = plan["scope"]
        raw_symbols = scope.get("symbols")
        if not isinstance(raw_symbols, list) or not raw_symbols or any(
            not isinstance(symbol, str) or not symbol.strip() for symbol in raw_symbols
        ):
            raise ValueError("data_coverage registered plan must declare symbols")
        expected_symbols = [symbol.strip().upper() for symbol in raw_symbols]
    if suffix == ".json":
        try:
            payload = _parse_json_bytes(raw, "data_coverage JSON input")
            if not isinstance(payload, dict):
                raise ValueError("data_coverage JSON input must be an object")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("data_coverage JSON input is not readable data evidence") from exc
        kind = str(payload.get("artifact_kind", "")).lower()
        if kind not in {"data_snapshot", "historical_data", "data_coverage_input"}:
            raise ValueError("data_coverage input content missing data artifact marker")
        records = next(
            (payload.get(key) for key in ("records", "observations", "data") if key in payload),
            None,
        )
        if not isinstance(records, list) or not records or any(not isinstance(row, dict) for row in records):
            raise ValueError("data_coverage JSON input requires persisted market records; metadata is insufficient")
        if type(item.get("rows")) is not int or len(records) != item["rows"]:
            raise ValueError("data_coverage JSON input content row count mismatch")
        try:
            import pandas as pd
            tabular_frame = pd.DataFrame.from_records(records)
        except (ImportError, TypeError, ValueError) as exc:
            raise ValueError("data_coverage JSON input records are not tabular") from exc
        role = str(item.get("role", "")).lower()
        columns = {str(column).strip().lower() for column in tabular_frame.columns}
        if "timestamp" not in columns:
            raise ValueError("data_coverage JSON input requires timestamp records")
        if role == "data" and not {"open", "high", "low", "close"}.issubset(columns):
            raise ValueError("data_coverage JSON price input requires OHLC records")
        if role == "context" and not (
            {"open", "high", "low", "close"} & columns
            or {"funding_rate", "mark_price"} & columns
        ):
            raise ValueError("data_coverage JSON context input lacks market records")
        tabular_frame.columns = [str(column).strip().lower() for column in tabular_frame.columns]
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
            import pandas as pd
            import pyarrow as pa
            schema = parquet.read_schema(pa.BufferReader(raw))
            metadata = parquet.read_metadata(pa.BufferReader(raw))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError("data_coverage parquet input is not readable") from exc
        columns = {str(column).strip().lower() for column in schema.names}
        if "timestamp" not in columns:
            raise ValueError("data_coverage parquet input requires timestamp column")
        role = str(item.get("role", "")).lower()
        if role == "data" and not {"open", "high", "low", "close"}.issubset(columns):
            raise ValueError("data_coverage price input requires OHLC columns")
        if role == "context" and not ({"open", "high", "low", "close"} & columns or {"funding_rate", "mark_price"} & columns):
            raise ValueError("data_coverage context input lacks market columns")
        if int(metadata.num_rows) != int(item.get("rows")):
            raise ValueError("data_coverage parquet row count mismatch")
        tabular_columns = ["timestamp"]
        tabular_columns.extend(
            column for column in ("open", "high", "low", "close", "funding_rate", "mark_price")
            if column in columns
        )
        if "symbol" in columns:
            tabular_columns.append("symbol")
        tabular_frame = pd.read_parquet(io.BytesIO(raw), columns=tabular_columns)
    elif suffix == ".csv":
        try:
            import pandas as pd
            tabular_frame = pd.read_csv(io.BytesIO(raw))
            header = [str(column) for column in tabular_frame.columns]
            actual_rows = int(len(tabular_frame))
        except (ImportError, OSError, IndexError, UnicodeError, csv.Error, ValueError) as exc:
            raise ValueError("data_coverage CSV input is not readable") from exc
        columns = {item.strip().lower() for item in header}
        if "timestamp" not in columns or not ({"open", "high", "low", "close"} & columns or {"funding_rate", "mark_price"} & columns):
            raise ValueError("data_coverage CSV input lacks market columns")
        if type(item.get("rows")) is not int or actual_rows != item["rows"]:
            raise ValueError("data_coverage CSV input row count mismatch")
        # CSV headers are case-insensitive for the shape check, but normalize
        # the frame so the common content checks can use canonical names.
        tabular_frame.columns = [str(column).strip().lower() for column in tabular_frame.columns]
    if tabular_frame is not None:
        import pandas as pd
        timestamps = pd.to_datetime(tabular_frame["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("data_coverage tabular input requires valid sorted timestamps")
        role = str(item.get("role", "")).lower()
        if "symbol" in tabular_frame.columns:
            symbol_values = [str(value).strip().upper() for value in tabular_frame["symbol"]]
            if any(not value or value == "NAN" for value in symbol_values):
                raise ValueError("data_coverage input contains a missing symbol")
        else:
            filename = path.name.upper()
            filename_symbols = [
                symbol for symbol in expected_symbols
                if filename.startswith(symbol) or filename.startswith(f"{symbol}USDT")
            ]
            if len(filename_symbols) == 1:
                symbol_values = [filename_symbols[0]] * len(tabular_frame)
        if symbol_values is not None:
            canonical_symbols: list[str] = []
            for value in symbol_values:
                matches = [
                    symbol for symbol in expected_symbols
                    if value in {symbol, f"{symbol}USDT"}
                ]
                if len(matches) != 1:
                    raise ValueError("data_coverage input contains an unregistered or ambiguous symbol")
                canonical_symbols.append(matches[0])
            symbol_values = canonical_symbols
            if "symbol" not in tabular_frame.columns:
                filename = path.name.upper()
                path_symbols = [
                    symbol for symbol in expected_symbols
                    if filename.startswith(symbol) or filename.startswith(f"{symbol}USDT")
                ]
                if len(path_symbols) != 1:
                    raise ValueError("data_coverage input cannot be bound to one registered symbol")
                if set(symbol_values) != set(path_symbols):
                    raise ValueError("data_coverage input symbol disagrees with its registered artifact path")
            symbol_series = pd.Series(symbol_values, index=tabular_frame.index)
            duplicate_timestamps = int(
                pd.DataFrame({"timestamp": timestamps, "symbol": symbol_series})
                .duplicated(["timestamp", "symbol"]).sum()
            )
            if not timestamps.groupby(symbol_series, sort=False).apply(lambda values: values.is_monotonic_increasing).all():
                raise ValueError("data_coverage timestamps must be sorted within each symbol")
        else:
            duplicate_timestamps = int(timestamps.duplicated().sum())
            if not timestamps.is_monotonic_increasing:
                raise ValueError("data_coverage tabular input requires valid sorted timestamps")
        if duplicate_timestamps != item.get("duplicate_timestamps"):
            raise ValueError("data_coverage duplicate timestamp count disagrees with content")
        if duplicate_timestamps != 0:
            raise ValueError("data_coverage input contains duplicate timestamps")
        start = pd.Timestamp(scope.get("start")) if isinstance(context, dict) else None
        end = pd.Timestamp(scope.get("end")) if isinstance(context, dict) else None
        scoped_timestamps = (
            timestamps[(timestamps >= start) & (timestamps <= end)]
            if start is not None and end is not None
            else timestamps
        )
        value_frame = tabular_frame
        numeric_columns = [
            column for column in ("open", "high", "low", "close", "funding_rate", "mark_price")
            if column in value_frame.columns
        ]
        numeric_source = value_frame[numeric_columns]
        numeric = numeric_source.apply(pd.to_numeric, errors="coerce")
        source_missing = numeric_source.isna()
        if (numeric.isna() & ~source_missing).any().any():
            raise ValueError("data_coverage input contains non-finite market values")
        scoped_numeric = numeric.loc[scoped_timestamps.index]
        if scoped_numeric.isna().any().any():
            raise ValueError("data_coverage input contains non-finite market values")
        if role == "data":
            required_ohlc = ("open", "high", "low", "close")
            if not set(required_ohlc).issubset(numeric.columns):
                raise ValueError("CAPABILITY_REQUIRED: data_coverage cannot prove usable OHLC for this input")
            ohlc = numeric.loc[scoped_timestamps.index, list(required_ohlc)]
            if ohlc.empty or ohlc.isna().any().any() or not bool(
                ohlc.map(lambda value: math.isfinite(float(value)) and float(value) > 0.0).all().all()
            ):
                raise ValueError("data_coverage registered data input has missing or unusable in-scope OHLC")
        provided_numeric = numeric.where(~source_missing)
        finite = provided_numeric.map(lambda value: pd.isna(value) or math.isfinite(value))
        if not bool(finite.all().all()):
            raise ValueError("data_coverage input contains non-finite market values")
        price_columns = [column for column in ("open", "high", "low", "close", "mark_price") if column in numeric]
        if price_columns and (numeric[price_columns] <= 0).any().any():
            raise ValueError("data_coverage input contains non-positive market prices")
        if {"high", "low"}.issubset(numeric.columns) and (numeric["high"] < numeric["low"]).any():
            raise ValueError("data_coverage input contains high/low inversions")
        if {"open", "high", "low", "close"}.issubset(numeric.columns):
            candle_high = numeric[["open", "close"]].max(axis=1)
            candle_low = numeric[["open", "close"]].min(axis=1)
            if (numeric["high"] < candle_high).any() or (numeric["low"] > candle_low).any():
                raise ValueError("data_coverage input contains OHLC envelope violations")
        if start is not None and end is not None:
            if type(item.get("scope_rows")) is not int or item["scope_rows"] != len(scoped_timestamps):
                raise ValueError("data_coverage scope row count disagrees with tabular content")
            role = str(item.get("role", "")).lower()
            if role == "data":
                frequency = {
                    "1h": pd.Timedelta(hours=1),
                    "5m": pd.Timedelta(minutes=5),
                }.get(
                    scope.get("timeframe") if isinstance(scope, dict) else None
                )
            elif "_5m" in path.name:
                frequency = pd.Timedelta(minutes=5)
            elif "_1h" in path.name:
                frequency = pd.Timedelta(hours=1)
            elif isinstance(payload, dict) and payload.get("timeframe") in {"1h", "5m"}:
                frequency = {
                    "1h": pd.Timedelta(hours=1),
                    "5m": pd.Timedelta(minutes=5),
                }[payload["timeframe"]]
            else:
                frequency = None
            expected_grid = pd.date_range(start, end, freq=frequency) if frequency is not None else None
            if frequency is not None and role == "data" and symbol_values is not None:
                symbol_series = pd.Series(symbol_values, index=tabular_frame.index)
                actual_gaps = 0
                actual_extras = 0
                for symbol in sorted(set(symbol_values)):
                    symbol_index = pd.DatetimeIndex(
                        scoped_timestamps.loc[symbol_series.eq(symbol)]
                    )
                    actual_gaps += int(expected_grid.difference(symbol_index).size)
                    actual_extras += int(symbol_index.difference(expected_grid).size)
                if item.get("grid_gaps") != actual_gaps:
                    raise ValueError("data_coverage grid gap count disagrees with per-symbol content")
                if "grid_extras" in item and item.get("grid_extras") != actual_extras:
                    raise ValueError("data_coverage grid extra count disagrees with per-symbol content")
            elif frequency is not None:
                scoped_index = pd.DatetimeIndex(scoped_timestamps)
                actual_gaps = int(expected_grid.difference(scoped_index).size)
                actual_extras = int(scoped_index.difference(expected_grid).size)
                if item.get("grid_gaps") != actual_gaps:
                    raise ValueError("data_coverage grid gap count disagrees with content")
                if "grid_extras" in item and item.get("grid_extras") != actual_extras:
                    raise ValueError("data_coverage grid extra count disagrees with content")
            elif "funding" in path.name.lower() and (timestamps.iloc[0] > start or timestamps.iloc[-1] < end):
                raise ValueError("data_coverage registered funding input does not cover the registered scope")
    for key in ("rows", "scope_rows"):
        value = item.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"data_coverage input requires positive typed {key}")
    if item["scope_rows"] > item["rows"]:
        raise ValueError("data_coverage scope_rows cannot exceed source rows")
    for key in ("duplicate_timestamps", "grid_gaps"):
        value = item.get(key)
        if type(value) is not int or value != 0:
            raise ValueError(f"data_coverage input requires zero {key}")
    for key in ("grid_extras",):
        if key in item and (type(item.get(key)) is not int or item[key] != 0):
            raise ValueError(f"data_coverage input requires zero {key}")
    if isinstance(context, dict):
        plan = context.get("plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("scope"), dict):
            raise ValueError("data_coverage PASS requires the registered plan scope")
        scope = plan["scope"]
        registered = [
            candidate
            for candidate in plan.get("inputs", [])
            if isinstance(candidate, dict)
            and candidate.get("path") == item.get("path")
            and candidate.get("sha256") == item.get("sha256")
            and candidate.get("role") == item.get("role")
        ]
        if len(registered) != 1:
            raise ValueError("data_coverage input is not one of the registered data/context artifacts")
        expected_symbols = scope.get("symbols")
        expected_timeframe = scope.get("timeframe")
        if (
            not isinstance(expected_symbols, list)
            or not expected_symbols
            or any(not isinstance(symbol, str) or not symbol.strip() for symbol in expected_symbols)
            or not isinstance(expected_timeframe, str)
            or not expected_timeframe.strip()
        ):
            raise ValueError("data_coverage registered plan must declare symbols and timeframe")
        if suffix in {".json", ".jsonl"}:
            if not isinstance(payload, dict):
                raise ValueError("data_coverage registered JSON input requires a metadata object")
            declared_scope = payload.get("scope")
            declared_symbols = payload.get("symbols")
            declared_timeframe = payload.get("timeframe")
            if (
                not isinstance(declared_scope, dict)
                or declared_scope.get("start") != scope.get("start")
                or declared_scope.get("end") != scope.get("end")
                or declared_symbols != scope.get("symbols")
                or declared_timeframe != scope.get("timeframe")
            ):
                raise ValueError("data_coverage registered JSON input scope/symbol/timeframe mismatch")
        else:
            try:
                import pandas as pd
                timestamps = pd.to_datetime(
                    tabular_frame["timestamp"], utc=True, errors="coerce"
                ).dropna().sort_values()
            except (ImportError, KeyError, TypeError, ValueError) as exc:
                raise ValueError("data_coverage registered input timestamps are unreadable") from exc
            if timestamps.empty:
                raise ValueError("data_coverage registered input has no typed timestamps")
            start = pd.Timestamp(scope.get("start"))
            end = pd.Timestamp(scope.get("end"))
            scoped = timestamps[(timestamps >= start) & (timestamps <= end)]
            if type(item.get("scope_rows")) is not int or item["scope_rows"] != len(scoped):
                raise ValueError("data_coverage scope row count disagrees with registered timestamps")
            if "_5m" in path.name:
                frequency = pd.Timedelta(minutes=5)
            elif "_1h" in path.name:
                frequency = pd.Timedelta(hours=1)
            else:
                frequency = None
            if frequency is not None:
                expected_grid = pd.date_range(start, end, freq=frequency)
                if pd.DatetimeIndex(scoped).difference(expected_grid).size or expected_grid.difference(pd.DatetimeIndex(scoped)).size:
                    raise ValueError("data_coverage registered input does not cover the registered bar grid")
            elif "funding" in path.name.lower():
                if timestamps.iloc[0] > start or timestamps.iloc[-1] < end:
                    raise ValueError("data_coverage registered funding input does not cover the registered scope")
            path_symbols = [
                str(symbol).upper() for symbol in scope.get("symbols", [])
                if path.name.upper().startswith(str(symbol).upper())
                or path.name.upper().startswith(str(symbol).upper() + "USDT")
            ]
            if path_symbols and symbol_values is not None and len(path_symbols) == 1 and not set(symbol_values).issubset(set(path_symbols)):
                raise ValueError("data_coverage registered input symbol does not match its artifact path")
            if role == "context" and not path_symbols and symbol_values is None:
                raise ValueError("data_coverage registered input symbol does not match the plan scope")
    if str(item.get("role", "")).lower() != "data":
        return set()
    if symbol_values is None:
        filename = path.name.upper()
        inferred = [
            symbol for symbol in expected_symbols
            if filename.startswith(symbol) or filename.startswith(f"{symbol}USDT")
        ]
        if len(inferred) != 1:
            raise ValueError("CAPABILITY_REQUIRED: data_coverage input has no verifiable plan-symbol identity")
        symbol_values = [inferred[0]]
    observed_symbols = set(symbol_values)
    path_symbols = [
        symbol for symbol in expected_symbols
        if path.name.upper().startswith(symbol) or path.name.upper().startswith(f"{symbol}USDT")
    ]
    if len(path_symbols) == 1 and not observed_symbols.issubset(set(path_symbols)):
        raise ValueError("data_coverage row symbol disagrees with its registered artifact path")
    if not observed_symbols:
        raise ValueError("CAPABILITY_REQUIRED: data_coverage input proves no registered symbols")
    return observed_symbols


def _ledger_artifact_row_count(root: Path, ref: dict[str, Any]) -> int:
    """Read the persisted ledger shape used by the arithmetic evidence."""

    path, raw = _read_verified_bytes(root, ref, "ledger_arithmetic ledger artifact")
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as parquet
            return int(parquet.read_metadata(pa.BufferReader(raw)).num_rows)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError("ledger_arithmetic ledger artifact is not readable") from exc
    if path.suffix.lower() == ".json":
        try:
            payload = _parse_json_bytes(raw, "ledger_arithmetic ledger artifact")
            if not isinstance(payload, dict):
                raise ValueError("ledger_arithmetic ledger artifact must be an object")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("ledger_arithmetic ledger artifact is not readable") from exc
        rows = payload.get("trades", payload.get("rows"))
        if not isinstance(rows, list):
            raise ValueError("ledger_arithmetic ledger artifact requires a persisted trade row list")
        return len(rows)
    raise ValueError("ledger_arithmetic ledger artifact must be JSON or parquet")


def _read_tabular_artifact(root: Path, ref: dict[str, Any], label: str) -> tuple[Path, list[dict[str, Any]]]:
    """Read a persisted event/scenario artifact after verifying its ref."""

    path, raw = _read_verified_bytes(root, ref, label)
    try:
        if path.suffix.lower() == ".parquet":
            import pandas as pd
            rows = pd.read_parquet(io.BytesIO(raw)).to_dict(orient="records")
        elif path.suffix.lower() == ".csv":
            import pandas as pd
            rows = pd.read_csv(io.BytesIO(raw)).to_dict(orient="records")
        elif path.suffix.lower() == ".json":
            payload = _parse_json_bytes(raw, label)
            if isinstance(payload, list):
                rows = payload
            else:
                rows = None
                for key in ("rows", "trades", "events", "scenarios"):
                    if isinstance(payload.get(key), list):
                        rows = payload[key]
                        break
                if rows is None:
                    raise ValueError(f"{label} requires a persisted row list")
        else:
            raise ValueError(f"{label} must be parquet, CSV, or JSON tabular data")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not readable tabular evidence") from exc
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{label} requires a list of object rows")
    return path, rows


def _row_value(row: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _consistent_row_value(
    row: dict[str, Any], aliases: tuple[str, ...], label: str, *, timestamp: bool = False, numeric: bool = False
) -> Any:
    """Resolve schema aliases only when duplicate fields carry the same value."""

    values = [(key, row[key]) for key in aliases if key in row and row[key] is not None]
    if not values:
        return None
    if len(values) == 1:
        return values[0][1]
    if timestamp:
        normalised = []
        for key, value in values:
            stamp_value = value.isoformat() if hasattr(value, "isoformat") else str(value)
            normalised.append(_evidence_time(stamp_value, f"{label}.{key}").isoformat())
        if len(set(normalised)) != 1:
            raise ValueError(f"{label} contains conflicting timestamp aliases")
    elif numeric:
        if any(not _finite_number(value) for _, value in values):
            raise ValueError(f"{label} contains a non-finite numeric alias")
        if not all(math.isclose(float(values[0][1]), float(value), rel_tol=1e-9, abs_tol=1e-6) for _, value in values[1:]):
            raise ValueError(f"{label} contains conflicting numeric aliases")
    else:
        if len({str(value).upper() for _, value in values}) != 1:
            raise ValueError(f"{label} contains conflicting aliases")
    return values[0][1]


def _normalise_event_rows(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Reduce long/short event schemas to a comparable canonical key."""

    normalised: dict[tuple[str, str], dict[str, Any]] = {}
    aliases = {
        "signal_time": ("signal_time", "signal_available_at"),
        "entry_time": ("entry_time", "actual_entry_time", "parent_entry_time"),
        "outcome_time": ("outcome_available_at", "actual_exit_time", "exit_time", "parent_exit_time"),
        "entry_price": ("entry_price", "actual_entry_price", "parent_entry_price"),
        "exit_price": ("exit_price", "actual_exit_price", "parent_exit_price"),
        "net_bps": ("net_return_bps", "parent_net_return_bps", "source_net_bps", "net_bps"),
    }
    for index, row in enumerate(rows):
        symbol = _consistent_row_value(row, ("symbol", "asset"), f"{label}[{index}].symbol")
        signal_time = _consistent_row_value(
            row, aliases["signal_time"], f"{label}[{index}].signal_time", timestamp=True
        )
        if symbol is None or signal_time is None:
            raise ValueError(f"{label}[{index}] requires symbol and signal timestamp")
        try:
            stamp_value = signal_time.isoformat() if hasattr(signal_time, "isoformat") else str(signal_time)
            stamp = _evidence_time(stamp_value, f"{label}[{index}].signal_time").isoformat()
        except ValueError as exc:
            raise ValueError(f"{label}[{index}] has an invalid signal timestamp") from exc
        canonical: dict[str, Any] = {"symbol": str(symbol).upper(), "signal_time": stamp}
        for field in ("entry_time", "outcome_time"):
            value = _consistent_row_value(row, aliases[field], f"{label}[{index}].{field}", timestamp=True)
            if value is None:
                raise ValueError(f"{label}[{index}] requires {field}")
            stamp_value = value.isoformat() if hasattr(value, "isoformat") else str(value)
            canonical[field] = _evidence_time(stamp_value, f"{label}[{index}].{field}").isoformat()
        net = _consistent_row_value(row, aliases["net_bps"], f"{label}[{index}].net_bps", numeric=True)
        if net is None or not _finite_number(net):
            raise ValueError(f"{label}[{index}] requires finite net bps")
        canonical["net_bps"] = float(net)
        for field in ("entry_price", "exit_price"):
            value = _consistent_row_value(row, aliases[field], f"{label}[{index}].{field}", numeric=True)
            if value is not None:
                if not _finite_number(value):
                    raise ValueError(f"{label}[{index}] contains invalid {field}")
                canonical[field] = float(value)
        for field in ("candidate_id", "candidate_version", "regime", "timeframe", "side", "scenario_id", "engine"):
            value = row.get(field)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{label}[{index}] has invalid {field} identity")
                normalized_value = value.strip()
                if field in {"candidate_id", "regime", "side"}:
                    normalized_value = normalized_value.upper()
                elif field == "timeframe":
                    normalized_value = normalized_value.lower()
                canonical[field] = normalized_value
        key = (canonical["symbol"], canonical["signal_time"])
        if key in normalised:
            raise ValueError(f"{label} contains duplicate event key: {key}")
        normalised[key] = canonical
    return normalised


def _validate_signal_comparison_artifacts(evidence: dict[str, Any], root: Path, generated_count: int) -> None:
    comparison_ref = evidence.get("comparison_artifact")
    if not _declared_artifact(comparison_ref):
        raise ValueError("independent_signal PASS requires hashed comparison_artifact")
    _, comparison = _read_structured_artifact(root, comparison_ref, "independent_signal comparison artifact")
    _check_embedded_identity(comparison, evidence, "independent_signal comparison artifact", required=True)
    source_ref = _first_artifact(comparison, ("source_artifact", "input_artifact", "baseline_artifact"))
    generated_ref = _first_artifact(comparison, ("generated_artifact", "output_artifact", "events_artifact"))
    if source_ref is None or generated_ref is None:
        raise ValueError("independent_signal comparison artifact requires hashed source and generated artifacts")
    _, source_rows = _read_tabular_artifact(root, source_ref, "independent_signal comparison source")
    _, generated_rows = _read_tabular_artifact(root, generated_ref, "independent_signal generated events")
    expected = _normalise_event_rows(source_rows, "independent_signal comparison source")
    actual = _normalise_event_rows(generated_rows, "independent_signal generated events")
    for label, rows in (("source", expected), ("generated", actual)):
        for row in rows.values():
            for field in ("candidate_id", "candidate_version"):
                expected_identity = evidence.get(field)
                if not isinstance(expected_identity, str) or row.get(field) != (
                    expected_identity.upper() if field == "candidate_id" else expected_identity
                ):
                    raise ValueError(
                        f"independent_signal {label} event is not bound to registered {field}"
                    )
    mismatches: list[tuple[Any, ...]] = []
    for key in sorted(set(expected) | set(actual)):
        left, right = expected.get(key), actual.get(key)
        if left is None or right is None:
            mismatches.append((key, "presence"))
            continue
        for field in (
            "entry_time", "outcome_time", "net_bps", "entry_price", "exit_price",
            "candidate_id", "candidate_version", "regime", "timeframe", "side",
            "scenario_id", "engine",
        ):
            if field not in left or field not in right:
                if field in left or field in right:
                    mismatches.append((key, field))
            elif isinstance(left[field], float):
                if not math.isclose(left[field], right[field], rel_tol=1e-9, abs_tol=1e-6):
                    mismatches.append((key, field))
            elif left[field] != right[field]:
                mismatches.append((key, field))
    expected_net = math.fsum(row["net_bps"] for row in expected.values())
    actual_net = math.fsum(row["net_bps"] for row in actual.values())
    if generated_count != len(actual) or len(expected) != len(source_rows):
        raise ValueError("independent_signal generated event count disagrees with persisted artifacts")
    if comparison.get("expected_count") != len(expected) or comparison.get("actual_count") != len(actual):
        raise ValueError("independent_signal comparison counts disagree with persisted artifacts")
    if comparison.get("mismatch_count") != len(mismatches) or mismatches:
        raise ValueError("independent_signal comparison artifact contains event mismatches")
    if not _finite_number(comparison.get("expected_net_bps")) or not math.isclose(float(comparison["expected_net_bps"]), expected_net, abs_tol=1e-6):
        raise ValueError("independent_signal expected net disagrees with persisted source events")
    if not _finite_number(comparison.get("actual_net_bps")) or not math.isclose(float(comparison["actual_net_bps"]), actual_net, abs_tol=1e-6):
        raise ValueError("independent_signal actual net disagrees with persisted generated events")
    if comparison.get("status") != "PASS":
        raise ValueError("independent_signal comparison artifact must report PASS")


def _validate_mask_snapshot(
    snapshot: Any,
    label: str,
    *,
    expected_start: datetime | None = None,
    expected_end: datetime | None = None,
    bar_seconds: int | None = None,
) -> None:
    if not isinstance(snapshot, dict):
        raise ValueError(f"{label} is malformed")
    rows = snapshot.get("rows")
    true_count = snapshot.get("true_count")
    decisions = snapshot.get("decisions")
    if type(rows) is not int or rows <= 0 or type(true_count) is not int or not isinstance(decisions, list) or len(decisions) != rows:
        raise ValueError(f"{label} requires persisted typed decisions")
    lines: list[str] = []
    counted = 0
    previous: datetime | None = None
    for index, decision in enumerate(decisions):
        if not isinstance(decision, dict) or not isinstance(decision.get("signal"), bool):
            raise ValueError(f"{label}[{index}] requires a boolean signal decision")
        stamp_value = decision.get("time", decision.get("timestamp"))
        current = _evidence_time(stamp_value, f"{label}[{index}].time")
        if previous is not None and current <= previous:
            raise ValueError(f"{label} decision timestamps must be strictly increasing")
        lines.append(f"{current.isoformat()}|{int(decision['signal'])}")
        counted += int(decision["signal"])
        previous = current
    if expected_start is not None or expected_end is not None:
        if expected_start is None or expected_end is None:
            raise ValueError(f"{label} requires a complete registered mask scope")
        snapshot_start = _evidence_time(snapshot.get("scope_start"), f"{label}.scope_start")
        snapshot_end = _evidence_time(snapshot.get("scope_end"), f"{label}.scope_end")
        if snapshot_start != expected_start or snapshot_end != expected_end:
            raise ValueError(f"{label} scope does not match the registered validation window")
        decision_times = [
            _evidence_time(item.get("time", item.get("timestamp")), f"{label}[{index}].time")
            for index, item in enumerate(decisions)
        ]
        if decision_times[0] != expected_start or decision_times[-1] >= expected_end:
            raise ValueError(f"{label} does not cover the registered validation window")
        if bar_seconds is not None:
            expected_rows = int((expected_end - expected_start).total_seconds() / bar_seconds)
            if expected_rows <= 0 or len(decisions) != expected_rows:
                raise ValueError(f"{label} row count does not cover the registered bar grid")
            expected_times = [expected_start + timedelta(seconds=bar_seconds * index) for index in range(expected_rows)]
            if decision_times != expected_times:
                raise ValueError(f"{label} timestamps do not match the registered bar grid")
    if counted != true_count or hashlib.sha256("\n".join(lines).encode()).hexdigest() != snapshot.get("sha256"):
        raise ValueError(f"{label} persisted hash/count disagrees with decisions")


def _validate_selected_short_independent_signal(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    implementation_source_ref: dict[str, Any],
    implementation_name: str,
) -> None:
    """Run the pinned SHORT reference generator over captured market inputs.

    The reference implementation is a fixed, separately maintained module;
    no report-provided code is imported or executed. Its source must be a
    hash-verified code input in the immutable registration. The result is
    compared against the selected trial's persisted all-candle decision trace.
    """
    selected = context.get("v2_selected_context")
    plan = context.get("plan")
    if not isinstance(selected, dict) or not isinstance(plan, dict):
        raise ValueError(
            "CAPABILITY_REQUIRED: independent_signal requires a selected v2 trial and registered raw inputs"
        )
    if not _is_registered_short_execution_plan(plan):
        raise ValueError(
            "CAPABILITY_REQUIRED: independent_signal reference replay currently supports registered SHORT H96 only"
        )

    source_path = "analysis/strategy_factory/registered_short_signal_reference.py"
    references = plan.get("inputs")
    source_refs = [
        reference
        for reference in references
        if isinstance(reference, dict)
        and reference.get("role") == "code"
        and reference.get("path") == source_path
    ] if isinstance(references, list) else []
    if (
        len(source_refs) != 1
        or source_refs[0].get("role") != "code"
        or source_refs[0].get("path") != implementation_source_ref.get("path")
        or source_refs[0].get("sha256") != implementation_source_ref.get("sha256")
    ):
        raise ValueError(
            "CAPABILITY_REQUIRED: the independent SHORT reference source must be uniquely pinned by registration"
        )

    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs

    captured_inputs = verify_registered_inputs(root, references)
    captured_source = captured_inputs.require(source_refs[0])
    live_source_path = (root / source_path).resolve(strict=True)
    try:
        live_source_path.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError("independent SHORT reference source escaped the project root") from exc
    live_source = live_source_path.read_bytes()
    trusted_source_path = Path(__file__).resolve().parent / Path(source_path).name
    try:
        trusted_source = trusted_source_path.read_bytes()
    except OSError as exc:
        raise ValueError(
            "independent SHORT trusted reference implementation is unavailable"
        ) from exc
    if captured_source.verified_bytes != trusted_source:
        raise ValueError(
            "independent SHORT reference source does not match the validator-pinned trusted implementation"
        )
    if (
        hashlib.sha256(captured_source.verified_bytes).hexdigest() != source_refs[0].get("sha256")
        or captured_source.verified_bytes != live_source
        or hashlib.sha256(live_source).hexdigest() != source_refs[0].get("sha256")
        or implementation_name
        != "analysis.strategy_factory.registered_short_signal_reference.generate_reference_short_signal_masks"
    ):
        raise ValueError("independent SHORT reference source drifted or implementation identity mismatched")

    identity = plan.get("strategy_identity")
    registration = selected.get("registration")
    result_ref = selected.get("selected_result_ref")
    result = selected.get("selected_result")
    receipt = selected.get("selected_receipt")
    if (
        not isinstance(identity, dict)
        or not isinstance(registration, dict)
        or not isinstance(result_ref, dict)
        or not isinstance(result, dict)
        or not isinstance(receipt, dict)
        or result_ref.get("sha256") != selected.get("selected_result_sha256")
        or selected.get("selected_result_sha256") != evidence.get("selected_result_sha256")
        or receipt.get("receipt_hash") != selected.get("selected_receipt_hash")
        or receipt.get("trial_id") != selected.get("selected_trial_id")
        or receipt.get("strategy_identity_hash") != identity.get("identity_hash")
    ):
        raise ValueError("independent_signal selected result/receipt provenance is malformed")
    expected_binding = {
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "experiment_id": plan.get("experiment_id"),
        "registration_hash": registration.get("registration_hash"),
        "strategy_identity_hash": identity.get("identity_hash"),
        "selected_trial_id": selected.get("selected_trial_id"),
        "selected_receipt_hash": receipt.get("receipt_hash"),
        "selected_result_sha256": result_ref.get("sha256"),
    }
    if any(evidence.get(key) != value for key, value in expected_binding.items()):
        raise ValueError("independent_signal evidence differs from the selected registered trial")
    persisted_result = _read_verified_json(root, result_ref)
    if persisted_result != result:
        raise ValueError("independent_signal selected result differs from its verified artifact")

    execution_artifacts = result.get("execution_artifacts")
    if not isinstance(execution_artifacts, dict):
        raise ValueError("independent_signal selected SHORT trial has no execution artifacts")
    execution_ref = execution_artifacts.get("execution")
    trace_ref = execution_artifacts.get("decision_trace")
    if (
        not isinstance(execution_ref, dict)
        or not isinstance(trace_ref, dict)
        or selected.get("selected_execution_ref") != execution_ref
    ):
        raise ValueError("independent_signal selected SHORT execution/trace references are malformed")

    from analysis.strategy_factory.registered_short_execution import (
        validate_registered_short_execution_artifacts,
    )

    validate_registered_short_execution_artifacts(root, result, receipt, plan)
    execution = _read_verified_json(root, execution_ref)
    trace_payload = _read_verified_json(root, trace_ref)
    from analysis.strategy_factory.decision_trace import deserialize_decision_trace

    trace = deserialize_decision_trace(
        trace_payload,
        expected_strategy_identity_hash=identity.get("identity_hash"),
        expected_engine_input_hash=execution.get("engine_input_hash"),
    )

    from analysis.strategy_factory.registered_long_input_adapter import (
        _find_ref,
        _load_context,
        _registered_market_scope,
        _validate_context_availability_for_hourly_decisions,
        _validate_oi_metric_value_availability,
        _validate_oi_observations,
    )
    from analysis.strategy_factory.registered_short_raw_reference import (
        SYMBOLS as SHORT_RAW_SYMBOLS,
        ShortRawReferenceTables,
        prepare_registered_short_raw_reference,
    )
    from analysis.strategy_factory.registered_short_input_adapter import (
        SHORT_CANDIDATE_REGIMES,
        _json_payload,
        _preregistered_quantiles,
        _quantile_source_ref,
        _registered_embargo,
    )
    # Execute precisely the bytes already captured and hash-verified above.
    # Loading by path here would reopen a TOCTOU window and could consult stale
    # bytecode even though the registered source bytes passed verification.
    reference_module = types.ModuleType(
        "_tradebotu_registered_short_signal_reference_pinned"
    )
    reference_module.__file__ = str(live_source_path)
    try:
        compiled_reference = compile(
            captured_source.verified_bytes,
            str(live_source_path),
            "exec",
        )
        exec(compiled_reference, reference_module.__dict__)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("independent SHORT pinned reference source cannot be compiled") from exc
    generate_reference_short_signal_masks = getattr(
        reference_module, "generate_reference_short_signal_masks", None
    )
    if not callable(generate_reference_short_signal_masks):
        raise ValueError("independent SHORT reference implementation entry point is missing")

    candidate = (plan.get("candidate_id"), plan.get("candidate_version"))
    regime_id = SHORT_CANDIDATE_REGIMES.get(candidate)
    if not isinstance(regime_id, str):
        raise ValueError("independent_signal selected SHORT candidate has no registered regime")
    market_scope = _registered_market_scope(plan, captured_inputs, adapter="SHORT")
    # Build the oracle's complete-history frames exclusively from the exact
    # hash-verified raw inputs captured above.  The production market-frame
    # and generator-frame builders are intentionally not used on this path.
    import pandas as pd

    raw_tables: dict[str, ShortRawReferenceTables] = {}
    verified_oi_context_available: dict[str, pd.Series] = {}
    for symbol in SHORT_RAW_SYMBOLS:
        ohlcv_ref = _find_ref(
            market_scope.refs, input_kind="ohlcv_1h", symbol=symbol, adapter="SHORT"
        )
        flow_ref = _find_ref(
            market_scope.refs, input_kind="flow_1h", symbol=symbol, adapter="SHORT"
        )
        metrics_ref = _find_ref(
            market_scope.refs, input_kind="oi_metrics_5m", symbol=symbol, adapter="SHORT"
        )
        native_ref = _find_ref(
            market_scope.refs,
            input_kind="oi_1h",
            symbol=symbol,
            required=False,
            adapter="SHORT",
        )
        funding_ref = _find_ref(
            market_scope.refs, input_kind="funding", symbol=symbol, adapter="SHORT"
        )
        if any(
            reference is None
            for reference in (ohlcv_ref, flow_ref, metrics_ref, funding_ref)
        ):
            raise ValueError(
                f"CAPABILITY_REQUIRED: independent SHORT {symbol} raw table references are incomplete"
            )

        ohlcv = captured_inputs.load_ohlcv(
            ohlcv_ref,
            timeframe="1h",
            naive_timezone=market_scope.naive_timezone,
            expected_symbol=symbol,
            observed_available_at_column=ohlcv_ref.get("availability_column"),
        )
        observed_available = ohlcv.attrs.get("observed_available_at")
        if observed_available is None:
            raise ValueError(
                f"CAPABILITY_REQUIRED: independent SHORT {symbol} OHLCV lacks observed availability"
            )
        if "timestamp" in ohlcv.columns:
            ohlcv = ohlcv.set_index("timestamp")
        ohlcv.index = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        if (
            not ohlcv.index.is_unique
            or not ohlcv.index.is_monotonic_increasing
            or len(observed_available) != len(ohlcv.index)
        ):
            raise ValueError(f"independent SHORT {symbol} OHLCV clock/availability is malformed")
        available_clock = pd.DatetimeIndex(pd.to_datetime(observed_available, utc=True))
        if available_clock.hasnans or (
            available_clock > ohlcv.index + pd.Timedelta(hours=1)
        ).any():
            raise ValueError(
                f"independent SHORT {symbol} OHLCV availability is missing or after candle close"
            )

        flow, _, flow_clocks = _load_context(
            captured_inputs,
            flow_ref,
            input_kind="flow_1h",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter="SHORT",
        )
        flow_index = pd.DatetimeIndex(flow["timestamp"])
        context_start = max(ohlcv.index[0], flow_index[0])
        context_end = min(ohlcv.index[-1], flow_index[-1], market_scope.expected_scope[-1])
        context_clock = pd.date_range(context_start, context_end, freq="1h")
        if (
            context_end < market_scope.expected_scope[-1]
            or not ohlcv.index[(ohlcv.index >= context_start) & (ohlcv.index <= context_end)].equals(context_clock)
            or not flow_index[(flow_index >= context_start) & (flow_index <= context_end)].equals(context_clock)
            or not market_scope.expected_scope.isin(context_clock).all()
        ):
            raise ValueError("independent SHORT raw history does not provide a complete shared context clock")
        ohlcv = ohlcv.loc[context_clock].copy()
        flow = flow.loc[(flow_index >= context_start) & (flow_index <= context_end)].copy()
        metrics, _, metrics_clocks = _load_context(
            captured_inputs,
            metrics_ref,
            input_kind="oi_metrics_5m",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter="SHORT",
        )
        _validate_oi_observations(
            metrics, symbol=symbol, input_kind="oi_metrics_5m", adapter="SHORT"
        )
        funding, _, funding_clocks = _load_context(
            captured_inputs,
            funding_ref,
            input_kind="funding",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            consumed_start=context_clock[0],
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter="SHORT",
        )
        for input_kind, source_clocks in (
            ("flow_1h", flow_clocks),
            ("oi_metrics_5m", metrics_clocks),
            ("funding", funding_clocks),
        ):
            context_available = _validate_context_availability_for_hourly_decisions(
                input_kind, source_clocks, ohlcv.index
            )
            if input_kind == "oi_metrics_5m":
                context_available &= _validate_oi_metric_value_availability(
                    metrics, source_clocks, ohlcv.index
                )
                verified_oi_context_available[symbol] = context_available
        funding_delta = pd.Timedelta("8h")
        if (
            pd.Timestamp(funding["timestamp"].iloc[0]) > ohlcv.index[0]
            or pd.Timestamp(funding["timestamp"].iloc[-1]) + funding_delta
            <= ohlcv.index[-1]
        ):
            raise ValueError(
                f"independent SHORT {symbol} funding does not bracket the hourly source clock"
            )

        native_oi = None
        if native_ref is not None:
            native_oi, _, native_clocks = _load_context(
                captured_inputs,
                native_ref,
                input_kind="oi_1h",
                symbol=symbol,
                naive_timezone=market_scope.naive_timezone,
                scope_start=market_scope.scope_start,
                scope_end=market_scope.scope_end,
                unknown_context_availability=market_scope.unknown_context_availability,
                adapter="SHORT",
            )
            _validate_context_availability_for_hourly_decisions(
                "oi_1h", native_clocks, ohlcv.index
            )
            _validate_oi_observations(
                native_oi,
                symbol=symbol,
                input_kind="oi_1h",
                allow_missing=True,
                adapter="SHORT",
            )

        raw_tables[symbol] = ShortRawReferenceTables(
            ohlcv=ohlcv,
            flow=flow,
            oi_metrics_5m=metrics,
            funding=funding,
            native_oi=native_oi,
        )

    independent_frames = prepare_registered_short_raw_reference(raw_tables)
    for symbol, frame in independent_frames.items():
        source_available = verified_oi_context_available[symbol].reindex(frame.index).fillna(False)
        features_ready = frame[["open_interest", "oi_pct_6", "oi_pct_24"]].notna().all(axis=1)
        expected_context_available = (source_available & features_ready).astype(bool)
        if not frame["context_available"].equals(expected_context_available):
            raise ValueError(
                f"independent SHORT {symbol} OI context availability differs from verified source clocks"
            )
    common_start = max(frame.index[0] for frame in independent_frames.values())
    generator_index = pd.date_range(
        common_start,
        market_scope.scope_end,
        freq="1h",
        inclusive="left",
    )
    if generator_index.empty or not market_scope.expected_scope.isin(generator_index).all():
        raise ValueError(
            "independent SHORT raw history does not cover the exact registered scope"
        )
    generator_frames: dict[str, pd.DataFrame] = {}
    for symbol in SHORT_RAW_SYMBOLS:
        source_frame = independent_frames[symbol]
        if not source_frame.index.is_unique or not source_frame.index.is_monotonic_increasing:
            raise ValueError(f"independent SHORT {symbol} raw clock is duplicate or unordered")
        selected_frame = source_frame.reindex(generator_index).copy()
        if selected_frame["close"].isna().any():
            raise ValueError(f"independent SHORT {symbol} raw history has an hourly gap")
        generator_frames[symbol] = selected_frame

    source_ref = _quantile_source_ref(references)
    source_payload = _json_payload(
        captured_inputs, source_ref, "quantile source", adapter="SHORT"
    )
    quantiles = _preregistered_quantiles(source_payload, regime_id=regime_id)
    reference_masks = generate_reference_short_signal_masks(
        generator_frames,
        regime_id=regime_id,
        quantiles=quantiles,
        embargo_bars=_registered_embargo(plan),
        final_inference_policy=plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete"),
    )

    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, dict) or not isinstance(split, dict):
        raise ValueError("independent_signal registered scope/split is malformed")
    scope_start = _evidence_time(scope.get("start"), "independent_signal scope start")
    scope_end = _evidence_time(scope.get("end"), "independent_signal scope end")
    expected_index = market_scope.expected_scope
    expected_keys = {
        (symbol, stamp.isoformat())
        for symbol in scope.get("symbols", [])
        for stamp in expected_index
    }
    trace_masks: dict[str, dict[str, bool]] = {symbol: {} for symbol in scope.get("symbols", [])}
    for row in trace.rows:
        key = (row.record.symbol, row.record.bar_open)
        if row.record.symbol not in trace_masks or key[1] in trace_masks[row.record.symbol]:
            raise ValueError("independent_signal selected decision trace contains unknown or duplicate bars")
        trace_masks[row.record.symbol][key[1]] = row.setup
    if {
        (symbol, stamp)
        for symbol, decisions in trace_masks.items()
        for stamp in decisions
    } != expected_keys:
        raise ValueError("independent_signal selected trace does not cover every registered candle")

    full_true_count = 0
    for symbol in sorted(trace_masks):
        mask = reference_masks.get(symbol)
        if mask is None or not expected_index.isin(mask.index).all():
            raise ValueError(f"independent_signal oracle omitted registered bars for {symbol}")
        expected_values = mask.reindex(expected_index).astype(bool).tolist()
        actual_values = [trace_masks[symbol][stamp.isoformat()] for stamp in expected_index]
        if expected_values != actual_values:
            mismatch_count = sum(left != right for left, right in zip(expected_values, actual_values, strict=True))
            raise ValueError(
                f"independent_signal raw-mask parity failed for {symbol}: {mismatch_count} mismatches"
            )
        full_true_count += sum(expected_values)

    mask_comparison = evidence.get("signal_mask_comparison")
    by_symbol = mask_comparison.get("by_symbol") if isinstance(mask_comparison, dict) else None
    if not isinstance(by_symbol, dict) or set(by_symbol) != set(trace_masks):
        raise ValueError("independent_signal mask evidence does not cover the selected trace symbols")
    evaluation_start = _evidence_time(
        split.get("evaluation_start", scope.get("start")),
        "independent_signal evaluation start",
    )
    if not scope_start <= evaluation_start < scope_end:
        raise ValueError("independent_signal evaluation window is outside its registered scope")
    for symbol, detail in by_symbol.items():
        if not isinstance(detail, dict):
            raise ValueError("independent_signal per-symbol mask evidence is malformed")
        expected_snapshot, actual_snapshot = detail.get("expected"), detail.get("actual")
        for snapshot, mask_is_reference in (
            (expected_snapshot, True),
            (actual_snapshot, False),
        ):
            if not isinstance(snapshot, dict):
                raise ValueError("independent_signal mask snapshot is malformed")
            decisions = snapshot.get("decisions")
            if not isinstance(decisions, list):
                raise ValueError("independent_signal mask snapshot decisions are missing")
            expected_decisions = [
                (stamp.to_pydatetime(), bool(reference_masks[symbol].loc[stamp]))
                if mask_is_reference
                else (stamp.to_pydatetime(), trace_masks[symbol][stamp.isoformat()])
                for stamp in expected_index
                if evaluation_start <= stamp.to_pydatetime() < scope_end
            ]
            observed_decisions = [
                (
                    _evidence_time(
                        decision.get("time", decision.get("timestamp")),
                        f"independent_signal {symbol} snapshot time",
                    ),
                    decision.get("signal"),
                )
                for decision in decisions
                if isinstance(decision, dict)
            ]
            if observed_decisions != expected_decisions:
                raise ValueError(
                    f"independent_signal {symbol} mask snapshot is not derived from the registered raw replay"
                )

    if full_true_count <= 0:
        raise ValueError("independent_signal oracle emitted no registered setup decisions")


def _validate_causality_evidence(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None,
) -> None:
    """Validate complete persisted prefix masks and outcome availability.

    A causality PASS is only meaningful when the validator can inspect every
    registered decision bar and the exact prefix comparison, not just a
    counter saying that a few checkpoints were sampled.  The mask and receipt
    artifacts are immutable, identity-bound JSON objects so metadata in the
    outer evidence envelope cannot stand in for their contents.
    """

    if not isinstance(context, dict) or not isinstance(context.get("plan"), dict):
        raise ValueError("causality PASS requires the registered plan context")
    plan = context["plan"]
    scope = plan.get("scope")
    if not isinstance(scope, dict):
        raise ValueError("causality PASS requires the registered plan scope")
    symbols = scope.get("symbols")
    if not isinstance(symbols, list) or not symbols or any(not isinstance(symbol, str) or not symbol.strip() for symbol in symbols):
        raise ValueError("causality PASS requires registered symbols")
    expected_start = _evidence_time(scope.get("start"), "causality registered scope.start")
    expected_end = _evidence_time(scope.get("end"), "causality registered scope.end")
    bar_seconds = _plan_bar_seconds(plan, "causality")
    source_seed = evidence.get("source_seed")
    if not _declared_artifact(source_seed):
        raise ValueError("causality PASS requires a hashed source seed reference")
    source_seed_path = reference(root, source_seed)
    registered_inputs = context.get("plan", {}).get("inputs")
    if not isinstance(registered_inputs, list) or not any(
        _declared_artifact(item)
        and _artifact_ref_equal(root, item, source_seed)
        and item.get("role") in {"data", "context"}
        for item in registered_inputs
    ):
        raise ValueError("causality source seed is not a registered data/context input")
    registered_ledger_ref = context.get("registered_ledger_ref")
    if not _declared_artifact(registered_ledger_ref):
        raise ValueError("CAPABILITY_REQUIRED: causality requires the exact registered outcome ledger")
    registered_ledger_rows = _ledger_rows(root, registered_ledger_ref, "causality registered outcome ledger")
    ledger_by_id: dict[str, dict[str, Any]] = {}
    ledger_by_signal: dict[tuple[str, datetime], str] = {}
    for index, row in enumerate(registered_ledger_rows):
        if not isinstance(row, dict):
            raise ValueError("causality registered ledger contains a malformed row")
        trade_id = _row_trade_id(row, f"causality registered ledger[{index}]")
        symbol_value = row.get("symbol")
        if not isinstance(symbol_value, str) or not symbol_value.strip():
            raise ValueError("causality registered ledger row requires a symbol")
        symbol = symbol_value.strip().upper()
        signal_keys = ("signal_time", "signal_available_at", "decision_time")
        if not any(key in row and row[key] not in (None, "") for key in signal_keys):
            raise ValueError("CAPABILITY_REQUIRED: registered ledger has no exact signal-time identity")
        signal_time = _row_time_from_keys(row, signal_keys, f"causality registered ledger[{index}] signal")
        if trade_id in ledger_by_id or (symbol, signal_time) in ledger_by_signal:
            raise ValueError("causality registered ledger contains duplicate signal/trade identities")
        ledger_by_id[trade_id] = row
        ledger_by_signal[(symbol, signal_time)] = trade_id

    prefix_checks = evidence.get("prefix_checks")
    if not isinstance(prefix_checks, list) or not prefix_checks:
        raise ValueError("causality PASS requires persisted prefix checks")
    expected_symbol_set = {symbol.upper() for symbol in symbols}
    checks_by_symbol: dict[str, list[int]] = {}
    expected_signal_keys: set[tuple[str, datetime]] = set()
    total_checked = 0
    full_by_symbol: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for index, item in enumerate(prefix_checks):
        if not isinstance(item, dict):
            raise ValueError(f"causality prefix check {index} is malformed")
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or symbol.upper() not in expected_symbol_set:
            raise ValueError("causality prefix check has an unregistered symbol")
        symbol = symbol.upper()
        prefix_bars = item.get("prefix_bars")
        if type(prefix_bars) is not int or prefix_bars <= 0:
            raise ValueError("causality prefix check requires positive prefix_bars")
        full_ref = item.get("full_signal_mask")
        prefix_ref = item.get("prefix_signal_mask")
        if not _declared_artifact(full_ref) or not _declared_artifact(prefix_ref):
            raise ValueError("causality prefix check requires hashed full and prefix mask artifacts")
        full = _identity_artifact(root, full_ref, evidence, f"causality full mask {symbol}")
        prefix = _identity_artifact(root, prefix_ref, evidence, f"causality prefix mask {symbol}")
        full_source = full.get("source_seed")
        prefix_source = prefix.get("source_seed")
        if not _declared_artifact(full_source) or not _artifact_ref_equal(root, full_source, source_seed):
            raise ValueError("causality full mask is not bound to the registered source seed")
        if not _declared_artifact(prefix_source) or not _artifact_ref_equal(root, prefix_source, source_seed):
            raise ValueError("causality prefix mask is not bound to the registered source seed")
        if source_seed_path in {reference(root, full_ref), reference(root, prefix_ref)}:
            raise ValueError("causality source seed cannot also be a mask artifact")
        if full.get("symbol") != symbol or prefix.get("symbol") != symbol:
            raise ValueError("causality mask artifact is not bound to its registered symbol")
        _validate_mask_snapshot(
            full,
            f"causality full mask {symbol}",
            expected_start=expected_start,
            expected_end=expected_end,
            bar_seconds=bar_seconds,
        )
        _validate_mask_snapshot(prefix, f"causality prefix mask {symbol}")
        full_decisions = full["decisions"]
        prefix_decisions = prefix["decisions"]
        if prefix_bars >= len(full_decisions) or len(prefix_decisions) != prefix_bars:
            raise ValueError("causality prefix mask must be shorter than the full mask")
        full_start = _evidence_time(full.get("scope_start"), f"causality full mask {symbol}.scope_start")
        prefix_start = _evidence_time(prefix.get("scope_start"), f"causality prefix mask {symbol}.scope_start")
        if full_start != expected_start or prefix_start != expected_start:
            raise ValueError("causality prefix and full masks must share the registered start")
        prefix_end = _evidence_time(prefix.get("scope_end"), f"causality prefix mask {symbol}.scope_end")
        expected_prefix_end = _evidence_time(
            prefix_decisions[-1].get("time", prefix_decisions[-1].get("timestamp")),
            f"causality prefix mask {symbol} final decision",
        ) + timedelta(seconds=bar_seconds)
        if prefix_end != expected_prefix_end:
            raise ValueError("causality prefix mask scope_end disagrees with its decision grid")
        for offset, (full_decision, prefix_decision) in enumerate(zip(full_decisions[:prefix_bars], prefix_decisions)):
            full_key = (
                _evidence_time(full_decision.get("time", full_decision.get("timestamp")), f"causality full mask {symbol}[{offset}].time"),
                bool(full_decision["signal"]),
            )
            prefix_key = (
                _evidence_time(prefix_decision.get("time", prefix_decision.get("timestamp")), f"causality prefix mask {symbol}[{offset}].time"),
                bool(prefix_decision["signal"]),
            )
            if full_key != prefix_key:
                raise ValueError("causality prefix decision mask disagrees with the full run")
        previous_prefixes = checks_by_symbol.setdefault(symbol, [])
        if prefix_bars in previous_prefixes:
            raise ValueError("causality prefix checks require unique checkpoints per symbol")
        previous_prefixes.append(prefix_bars)
        if symbol not in full_by_symbol:
            full_by_symbol[symbol] = (full_decisions, full)
            for decision in full_decisions:
                stamp = _evidence_time(decision.get("time", decision.get("timestamp")), f"causality full mask {symbol} decision")
                if decision["signal"]:
                    expected_signal_keys.add((symbol, stamp))
        elif full_by_symbol[symbol][0] != full_decisions:
            raise ValueError("causality prefix checks for a symbol use different full masks")
        total_checked += prefix_bars

    if set(checks_by_symbol) != expected_symbol_set:
        raise ValueError("causality prefix checks must cover every registered symbol")
    if any(len(checkpoints) < 2 for checkpoints in checks_by_symbol.values()):
        raise ValueError("causality PASS requires at least two distinct prefix checkpoints per symbol")
    checked = evidence.get("real_prefix_decisions_checked")
    if type(checked) is not int or checked != total_checked or checked <= 0:
        raise ValueError("causality prefix decision count disagrees with persisted prefix masks")
    if not expected_signal_keys:
        raise ValueError("causality PASS requires at least one persisted signal decision")

    receipt_ref = evidence.get("outcome_availability_artifact")
    if not _declared_artifact(receipt_ref):
        raise ValueError("causality PASS requires a hashed outcome availability artifact")
    receipt = _identity_artifact(root, receipt_ref, evidence, "causality outcome availability")
    if receipt.get("status") != "PASS" or receipt.get("historical_receipt_proven") is not True:
        raise ValueError("causality outcome availability artifact must prove historical receipt")
    receipt_source = receipt.get("source_seed")
    if not _declared_artifact(receipt_source) or not _artifact_ref_equal(root, receipt_source, source_seed):
        raise ValueError("causality outcome availability is not bound to the registered source seed")
    receipt_ledger = _first_artifact(
        receipt, ("source_ledger_artifact", "registered_ledger_artifact", "ledger_artifact")
    )
    if not _declared_artifact(receipt_ledger) or not _artifact_ref_equal(
        root, receipt_ledger, registered_ledger_ref
    ):
        raise ValueError("causality outcome availability is not bound to the exact registered ledger")
    rows = receipt.get("rows")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("causality outcome availability requires typed persisted rows")
    if receipt.get("outcome_count") != len(rows) or len(rows) != len(expected_signal_keys):
        raise ValueError("causality outcome availability does not cover every persisted signal")
    seen_outcomes: set[tuple[str, datetime]] = set()
    for index, row in enumerate(rows):
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(f"causality outcome row {index} requires a symbol")
        symbol = symbol.upper()
        signal_time = _row_time_from_keys(row, ("signal_available_at", "signal_time", "decision_time"), f"causality outcome row[{index}] signal")
        outcome_time = _row_time_from_keys(row, ("outcome_available_at", "outcome_time", "exit_time"), f"causality outcome row[{index}] outcome")
        if outcome_time <= signal_time:
            raise ValueError("causality outcome availability must be strictly later than its signal")
        key = (symbol, signal_time)
        if key in seen_outcomes or key not in expected_signal_keys:
            raise ValueError("causality outcome rows do not match persisted signal decisions")
        trade_id = _row_trade_id(row, f"causality outcome row[{index}]")
        ledger_row = ledger_by_id.get(trade_id)
        if ledger_row is None or ledger_by_signal.get(key) != trade_id:
            raise ValueError("causality outcome row is not the matching registered signal/trade identity")
        ledger_outcome = _row_time_from_keys(
            ledger_row,
            ("outcome_available_at", "exit_time", "close_time"),
            f"causality registered ledger[{trade_id}] outcome",
        )
        if ledger_outcome != outcome_time:
            raise ValueError("causality outcome availability disagrees with the registered ledger")
        seen_outcomes.add(key)
    if seen_outcomes != expected_signal_keys:
        raise ValueError("causality outcome availability is incomplete")


def _prediction_rows(payload: dict[str, Any], label: str) -> list[dict[str, Any]]:
    """Load and validate the persisted scalar predictions for one refit."""

    rows = payload.get("prediction_rows", payload.get("predictions"))
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{label} requires persisted prediction rows")
    normalized: list[dict[str, Any]] = []
    previous: datetime | None = None
    digest_lines: list[str] = []
    for index, row in enumerate(rows):
        stamp = _row_time_from_keys(row, ("timestamp", "time", "test_time"), f"{label}[{index}] timestamp")
        value = row.get("prediction", row.get("value"))
        if not _finite_number(value):
            raise ValueError(f"{label}[{index}] requires a finite scalar prediction")
        if previous is not None and stamp <= previous:
            raise ValueError(f"{label} prediction timestamps must be strictly increasing")
        normalized.append({"time": stamp, "prediction": float(value)})
        digest_lines.append(f"{stamp.isoformat()}|{format(float(value), '.17g')}")
        previous = stamp
    computed_hash = hashlib.sha256("\n".join(digest_lines).encode()).hexdigest()
    if payload.get("prediction_count") != len(normalized):
        raise ValueError(f"{label} prediction count disagrees with persisted rows")
    if payload.get("prediction_hash") != computed_hash:
        raise ValueError(f"{label} prediction hash disagrees with persisted rows")
    return normalized


def _validate_refit_artifact(
    payload: dict[str, Any],
    fold: dict[str, Any],
    *,
    label: str,
    bar_seconds: int,
) -> None:
    """Require content-bearing refit evidence, not a model-name placeholder."""

    for key in ("train_features_hash", "train_targets_hash"):
        if not isinstance(payload.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", payload[key]):
            raise ValueError(f"{label} requires a valid {key}")
    if type(payload.get("train_rows")) is not int or payload["train_rows"] != fold["train_rows"] or payload["train_rows"] <= 0:
        raise ValueError(f"{label} train row count disagrees with the fold")
    if type(payload.get("test_rows")) is not int or payload["test_rows"] <= 0:
        raise ValueError(f"{label} requires a positive test row count")
    predictions = _prediction_rows(payload, label)
    if len(predictions) != payload["test_rows"]:
        raise ValueError(f"{label} prediction rows disagree with the persisted test count")
    if "test_rows" in fold and type(fold["test_rows"]) is int and fold["test_rows"] != len(predictions):
        raise ValueError(f"{label} prediction rows disagree with the fold test count")
    test_start = _evidence_time(fold["test_start"], f"{label} fold test_start")
    test_end = _evidence_time(fold["test_end"], f"{label} fold test_end")
    for row in predictions:
        if not test_start <= row["time"] < test_end:
            raise ValueError(f"{label} prediction is outside the fold test window")
    max_outcome = _evidence_time(payload.get("max_training_outcome"), f"{label} max_training_outcome")
    embargo_boundary = test_start - timedelta(seconds=int(fold.get("embargo_bars", 0)) * bar_seconds)
    if max_outcome >= embargo_boundary:
        raise ValueError(f"{label} training outcome crosses the fold embargo boundary")


def instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("timezone required")
    return stamp


def _performance_artifact_ref(evidence: dict[str, Any]) -> dict[str, Any] | None:
    ref = _first_artifact(
        evidence,
        (
            "measurement_artifact",
            "summary_artifact",
            "metrics_artifact",
            "performance_artifact",
            "source_artifact",
            "rows_artifact",
            "trade_artifact",
            "ledger_artifact",
            "window_artifact",
            "artifact",
            "source",
        ),
    )
    if ref is not None:
        return ref
    artifacts = evidence.get("artifacts")
    if isinstance(artifacts, dict):
        return _first_artifact(
            artifacts,
            ("measurement", "summary", "metrics", "performance", "source", "result"),
        )
    return None


def _performance_rows(payload: dict[str, Any], name: str) -> list[Any]:
    window_name = {
        "recent_positive": "recent_120d",
        "holdout_positive": "holdout",
        "stress_positive": "stress",
    }.get(name)
    containers: list[dict[str, Any]] = [payload]
    if window_name:
        for key in (window_name, "metrics", "summary"):
            value = payload.get(key)
            if isinstance(value, dict):
                if key == "metrics" and isinstance(value.get(window_name), dict):
                    containers.insert(0, value[window_name])
                elif key != "metrics":
                    containers.insert(0, value)
    for container in containers:
        for key in ("rows", "trades", "events", "trade_rows", "closed_trades"):
            if key in container:
                rows = container[key]
                if not isinstance(rows, list):
                    raise ValueError(f"{name} performance artifact requires persisted rows")
                return rows
    raise ValueError(f"{name} performance artifact requires persisted rows")


def _performance_summary(rows: list[Any], name: str) -> tuple[int, float, float, float]:
    count, net_bps = _rows_summary(rows, f"{name} performance rows")
    values = [_row_measurement(row, f"{name} performance rows[{index}]") for index, row in enumerate(rows)]
    winners = math.fsum(value for value in values if value > 0.0)
    losers = math.fsum(value for value in values if value < 0.0)
    profit_factor = winners / abs(losers) if losers else math.inf
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return count, net_bps, profit_factor, max_drawdown


def _artifact_ref_equal(root: Path, left: Any, right: Any) -> bool:
    """Compare two immutable references by their resolved artifact identity."""

    if not _declared_artifact(left) or not _declared_artifact(right):
        return False
    try:
        left_path = reference(root, left)
        right_path = reference(root, right)
    except (OSError, TypeError, ValueError):
        return False
    return left_path == right_path and left.get("sha256") == right.get("sha256")


def _artifact_rows(root: Path, ref: dict[str, Any], label: str) -> tuple[Path, dict[str, Any] | None, list[Any]]:
    """Read a persisted row artifact in one of the supported evidence formats."""

    path, raw = _read_verified_bytes(root, ref, label)
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = _parse_json_bytes(raw, label)
        if not isinstance(payload, (dict, list)):
            raise ValueError(f"{label} must be a JSON object or row list")
        rows = _persisted_rows(payload, label, ("events", "event_rows", "generated_events", "signal_events", "trades", "rows", "records"))
        return path, payload, rows
    if suffix == ".jsonl":
        try:
            text = raw.decode("utf-8")
            rows = [_parse_json_bytes(line.encode("utf-8"), label) for line in text.splitlines() if line.strip()]
        except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"{label} is not readable JSONL evidence") from exc
        return path, None, rows
    if suffix == ".csv":
        try:
            text = raw.decode("utf-8-sig")
            rows = list(csv.DictReader(io.StringIO(text, newline="")))
        except (UnicodeError, csv.Error) as exc:
            raise ValueError(f"{label} is not readable CSV evidence") from exc
        return path, None, rows
    if suffix == ".parquet":
        try:
            import pandas as pd
            rows = pd.read_parquet(io.BytesIO(raw)).to_dict("records")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{label} is not readable parquet evidence") from exc
        return path, None, rows
    raise ValueError(f"{label} must be JSON, JSONL, CSV, or parquet evidence")


def _ledger_rows(root: Path, ref: dict[str, Any], label: str) -> list[Any]:
    """Load the registered ledger rows for report-level performance binding."""

    path, raw = _read_verified_bytes(root, ref, label)
    if path.suffix.lower() == ".json":
        payload = _parse_json_bytes(raw, label)
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must be a JSON object")
        rows = payload.get("trades", payload.get("rows"))
        if not isinstance(rows, list):
            raise ValueError(f"{label} requires a persisted trade row list")
        return rows
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
            rows = pd.read_parquet(io.BytesIO(raw)).to_dict("records")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{label} is not readable parquet evidence") from exc
        return rows
    raise ValueError(f"{label} must be JSON or parquet evidence")


def _validate_ledger_arithmetic_evidence(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None = None,
) -> None:
    """Recompute the persisted ledger arithmetic before accepting PASS.

    A row count and two declared error counters are not arithmetic evidence.
    This validator deliberately stays on the persisted, hash-bound ledger and
    checks the complete price -> gross -> costs -> net identity row by row.
    """

    ledger_ref = _first_artifact(evidence, ("ledger_artifact", "ledger_file", "trade_artifact", "ledger"))
    if not _declared_artifact(ledger_ref):
        raise ValueError("ledger_arithmetic PASS requires a hashed persisted ledger")
    ledger_path = reference(root, ledger_ref)
    rows = _ledger_rows(root, ledger_ref, "ledger_arithmetic persisted ledger")
    if not rows:
        raise ValueError("ledger_arithmetic PASS requires non-empty persisted trade rows")
    if type(evidence.get("rows")) is not int or evidence["rows"] != len(rows):
        raise ValueError("ledger_arithmetic evidence row count disagrees with persisted ledger")
    if "ledger_path" in evidence:
        declared_path = evidence.get("ledger_path")
        if not isinstance(declared_path, str) or resolve(root, declared_path) != ledger_path:
            raise ValueError("ledger_arithmetic evidence ledger_path disagrees with persisted ledger")

    if isinstance(context, dict):
        registered_ref = context.get("registered_ledger_ref")
        if not _declared_artifact(registered_ref) or not _artifact_ref_equal(root, ledger_ref, registered_ref):
            raise ValueError("ledger_arithmetic PASS ledger is not the registered report ledger")
        plan = context.get("plan")
        if not isinstance(plan, dict):
            raise ValueError("ledger_arithmetic PASS requires the registered plan")
    else:
        plan = None

    seen_ids: set[str] = set()
    price_errors: list[float] = []
    cost_errors: list[float] = []
    for index, row in enumerate(rows):
        label = f"ledger_arithmetic row[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{label} is not a typed trade row")
        trade_id = row.get("trade_id")
        if not isinstance(trade_id, str) or not trade_id.strip() or trade_id in seen_ids:
            raise ValueError(f"{label} requires a unique trade_id")
        seen_ids.add(trade_id)
        if plan is not None:
            for key in ("candidate_id", "candidate_version"):
                if row.get(key) != plan.get(key) or row.get(key) != evidence.get(key):
                    raise ValueError(f"{label} identity mismatch: {key}")
            scope = plan.get("scope")
            if not isinstance(scope, dict):
                raise ValueError("ledger_arithmetic PASS requires the registered plan scope")
            if row.get("symbol") not in scope.get("symbols", []) or row.get("regime") not in scope.get("regimes", []):
                raise ValueError(f"{label} is outside the registered scope")
            if row.get("timeframe") != scope.get("timeframe"):
                raise ValueError(f"{label} timeframe disagrees with the registered scope")
        side = row.get("side")
        if side not in {"LONG", "SHORT"}:
            raise ValueError(f"{label} requires LONG or SHORT side")
        entry = row.get("entry_price")
        exit_ = row.get("exit_price")
        gross = row.get("gross_return_bps")
        net = row.get("net_return_bps")
        fee = row.get("fee_bps")
        slippage = row.get("slippage_bps")
        funding = row.get("funding_pnl_bps")
        values = (entry, exit_, gross, net, fee, slippage, funding)
        if any(not _finite_number(value) for value in values):
            raise ValueError(f"{label} contains missing/non-finite price or cost fields")
        entry_value, exit_value, gross_value, net_value, fee_value, slippage_value, funding_value = map(float, values)
        if entry_value <= 0.0 or exit_value <= 0.0 or fee_value < 0.0 or slippage_value < 0.0:
            raise ValueError(f"{label} contains invalid price or negative execution cost")
        expected_gross = (1.0 if side == "LONG" else -1.0) * (exit_value / entry_value - 1.0) * 10000.0
        expected_net = expected_gross - fee_value - slippage_value + funding_value
        price_errors.append(abs(gross_value - expected_gross))
        cost_errors.append(abs((gross_value + funding_value - net_value) - (fee_value + slippage_value)))
        if not math.isclose(gross_value, expected_gross, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"{label} gross return disagrees with entry/exit prices")
        if not math.isclose(net_value, expected_net, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"{label} net return disagrees with persisted costs")
        signal_time = _row_time(row, f"{label}.signal")
        entry_time = _row_time_from_keys(row, ("entry_time",), f"{label}.entry")
        outcome_time = _row_time_from_keys(row, ("outcome_available_at", "exit_time"), f"{label}.outcome")
        if not signal_time <= entry_time <= outcome_time:
            raise ValueError(f"{label} contains invalid signal/entry/outcome chronology")

    for key, actual in (
        ("max_abs_price_error_bps", max(price_errors)),
        ("max_abs_cost_error_bps", max(cost_errors)),
    ):
        declared = evidence.get(key)
        if not _finite_number(declared) or not math.isclose(float(declared), actual, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"ledger_arithmetic {key} disagrees with persisted reconciliation")


def _row_time(row: Any, label: str) -> datetime:
    if not isinstance(row, dict):
        raise ValueError(f"{label} requires a typed persisted row")
    for key in EVENT_TIME_KEYS:
        if key in row and row[key] not in (None, ""):
            value = row[key]
            if isinstance(value, datetime):
                current = value
            elif hasattr(value, "to_pydatetime"):
                current = value.to_pydatetime()
            elif isinstance(value, str):
                return _evidence_time(value, f"{label}.{key}")
            else:
                raise ValueError(f"{label}.{key} requires an ISO-8601 timestamp")
            if current.tzinfo is None:
                raise ValueError(f"{label}.{key} requires a timezone")
            return current.astimezone(timezone.utc)
    raise ValueError(f"{label} requires a typed event timestamp")


def _row_time_from_keys(row: Any, keys: tuple[str, ...], label: str) -> datetime:
    """Read a specifically named timestamp without falling back to signal time."""

    if not isinstance(row, dict):
        raise ValueError(f"{label} requires a typed persisted row")
    for key in keys:
        if key not in row or row[key] in (None, ""):
            continue
        value = row[key]
        if isinstance(value, datetime):
            current = value
        elif hasattr(value, "to_pydatetime"):
            current = value.to_pydatetime()
        elif isinstance(value, str):
            return _evidence_time(value, f"{label}.{key}")
        else:
            raise ValueError(f"{label}.{key} requires an ISO-8601 timestamp")
        if current.tzinfo is None:
            raise ValueError(f"{label}.{key} requires a timezone")
        return current.astimezone(timezone.utc)
    raise ValueError(f"{label} requires one of: {', '.join(keys)}")


def _row_trade_id(row: Any, label: str) -> str:
    if not isinstance(row, dict):
        raise ValueError(f"{label} requires a typed persisted row")
    for key in EVENT_ID_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if type(value) is int and value >= 0:
            return str(value)
    raise ValueError(f"{label} requires a typed trade/event identity")


def _event_marker(row: dict[str, Any], label: str) -> Any:
    for key in EVENT_MARKER_KEYS:
        if key in row:
            if type(row[key]) is not bool:
                raise ValueError(f"{label}.{key} must be boolean")
            return row[key]
    for key in ("event_type", "event", "side"):
        if key in row:
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"{label}.{key} must be a non-empty string")
            return row[key].strip().upper()
    return None


def _event_rows(root: Path, ref: dict[str, Any], label: str) -> tuple[Path, dict[str, Any] | None, list[dict[str, Any]]]:
    """Load source/generated events and reject scalar or summary-only artifacts."""

    path, payload, raw_rows = _artifact_rows(root, ref, label)
    if not raw_rows or any(not isinstance(row, dict) for row in raw_rows):
        raise ValueError(f"{label} requires non-empty typed event rows")
    rows: list[dict[str, Any]] = []
    identities: set[str] = set()
    for index, row in enumerate(raw_rows):
        current = dict(row)
        _row_time(current, f"{label}[{index}]")
        event_id = None
        for key in EVENT_ID_KEYS:
            value = current.get(key)
            if isinstance(value, str) and value.strip():
                event_id = value.strip()
                break
            if type(value) is int and value >= 0:
                event_id = str(value)
                break
        marker = _event_marker(current, f"{label}[{index}]")
        if event_id is None and marker is None:
            raise ValueError(f"{label}[{index}] requires an event identity or typed signal marker")
        if event_id is None:
            symbol = current.get("symbol", "")
            if not isinstance(symbol, str):
                raise ValueError(f"{label}[{index}].symbol must be a string")
            event_id = f"{_row_time(current, f'{label}[{index}]').isoformat()}|{symbol.upper()}|{marker}"
        if event_id in identities:
            raise ValueError(f"{label} contains duplicate event identities")
        identities.add(event_id)
        for key in ROW_VALUE_KEYS + ("parent_net_return_bps", "parent_net_bps"):
            if key in current:
                _finite_measurement(current[key], f"{label}[{index}].{key}")
        rows.append(current)
    return path, payload, rows


def _event_signature(row: dict[str, Any], label: str) -> tuple[str, dict[str, Any]]:
    """Return a stable, typed event signature for source/generated parity."""

    identity = _row_trade_id(row, label) if any(key in row for key in EVENT_ID_KEYS) else None
    stamp = _row_time(row, label).isoformat()
    symbol = row.get("symbol")
    if symbol is not None and not isinstance(symbol, str):
        raise ValueError(f"{label}.symbol must be a string")
    signature: dict[str, Any] = {"timestamp": stamp, "symbol": symbol.upper() if symbol else None}
    if identity is not None:
        signature["event_id"] = identity
    marker = _event_marker(row, label)
    if marker is not None:
        signature["marker"] = marker
    for key in (
        "side", "event_type", "parent_entry_time", "parent_exit_time", "parent_exit_reason",
        "signal_index", "entry_index", "exit_index", "scheduled_exit_index",
        "parent_entry_price", "parent_net_return_bps", "net_bps", "net_return_bps",
    ):
        if key in row:
            value = row[key]
            if type(value) in {int, float}:
                value = float(value)
            signature[key] = value
    return (identity or f"{stamp}|{signature['symbol'] or ''}|{marker!s}"), signature


def _event_parity_mismatch_count(source_rows: list[dict[str, Any]], generated_rows: list[dict[str, Any]], label: str) -> int:
    source_by_id = dict(_event_signature(row, f"{label} source[{index}]") for index, row in enumerate(source_rows))
    generated_by_id = dict(_event_signature(row, f"{label} generated[{index}]") for index, row in enumerate(generated_rows))
    mismatches = 0
    for event_id in set(source_by_id) | set(generated_by_id):
        if source_by_id.get(event_id) != generated_by_id.get(event_id):
            mismatches += 1
    return mismatches


def _mask_values(value: Any, root: Path, evidence: dict[str, Any], label: str) -> list[bool]:
    """Read mask content from a raw list or an immutable artifact reference."""

    payload: Any = value
    path: Path | None = None
    if _declared_artifact(value):
        path, raw = _read_verified_bytes(root, value, label)
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = _parse_json_bytes(raw, label)
            if isinstance(payload, dict):
                _check_embedded_identity(payload, evidence, label, required=True)
        elif suffix == ".jsonl":
            try:
                text = raw.decode("utf-8")
                payload = [_parse_json_bytes(line.encode("utf-8"), label) for line in text.splitlines() if line.strip()]
            except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{label} is not readable JSONL mask evidence") from exc
        elif suffix == ".csv":
            try:
                text = raw.decode("utf-8-sig")
                payload = list(csv.DictReader(io.StringIO(text, newline="")))
            except (UnicodeError, csv.Error) as exc:
                raise ValueError(f"{label} is not readable CSV mask evidence") from exc
        elif suffix == ".parquet":
            try:
                import pandas as pd
                payload = pd.read_parquet(io.BytesIO(raw)).to_dict("records")
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{label} is not readable parquet mask evidence") from exc
        else:
            raise ValueError(f"{label} must be JSON, JSONL, CSV, or parquet mask evidence")
    if isinstance(payload, dict):
        selected = None
        for key in MASK_VALUE_KEYS:
            if key in payload:
                selected = payload[key]
                break
        if selected is None and isinstance(payload.get("rows"), list):
            selected = payload["rows"]
        payload = selected
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{label} requires non-empty persisted mask content")
    values: list[bool] = []
    for index, item in enumerate(payload):
        if type(item) is bool:
            values.append(item)
            continue
        if isinstance(item, dict):
            marker = None
            for key in EVENT_MARKER_KEYS:
                if key in item:
                    marker = item[key]
                    break
            if type(marker) is not bool:
                raise ValueError(f"{label}[{index}] requires a boolean mask value")
            values.append(marker)
            continue
        raise ValueError(f"{label}[{index}] requires a boolean mask value")
    return values


def _mask_snapshot_content(snapshot: Any, root: Path, evidence: dict[str, Any], label: str) -> tuple[list[bool], dict[str, Any]]:
    if _declared_artifact(snapshot):
        values = _mask_values(snapshot, root, evidence, label)
        metadata = {}
    elif isinstance(snapshot, dict):
        ref = _first_artifact(snapshot, ("artifact", "artifact_ref", "mask_artifact", "ref", "source_artifact"))
        if ref is None:
            raw = next((snapshot[key] for key in MASK_VALUE_KEYS if key in snapshot), None)
            if raw is None and isinstance(snapshot.get("content"), list):
                raw = snapshot["content"]
            values = _mask_values(raw, root, evidence, label)
        else:
            values = _mask_values(ref, root, evidence, label)
        metadata = snapshot
    else:
        values = _mask_values(snapshot, root, evidence, label)
        metadata = {}
    if "rows" in metadata and (type(metadata["rows"]) is not int or metadata["rows"] != len(values)):
        raise ValueError(f"{label} row count disagrees with mask content")
    if "true_count" in metadata and (type(metadata["true_count"]) is not int or metadata["true_count"] != sum(values)):
        raise ValueError(f"{label} true count disagrees with mask content")
    return values, metadata


def _registered_window(context: dict[str, Any], name: str) -> tuple[datetime, datetime, str]:
    plan = context.get("plan")
    if not isinstance(plan, dict):
        raise ValueError(f"{name} PASS requires registered plan window identity")
    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, dict) or not isinstance(split, dict):
        raise ValueError(f"{name} PASS requires registered scope/window identity")
    scope_start = _evidence_time(scope.get("start"), f"{name} registered scope.start")
    scope_end = _evidence_time(scope.get("end"), f"{name} registered scope.end")
    if name == "recent_positive":
        evaluation_start = _evidence_time(split.get("evaluation_start"), f"{name} registered evaluation_start")
        # A recent window may not reach back into the training slice.  If the
        # plan's evaluation begins inside the last 120 days, trim the window
        # at evaluation_start so training PnL cannot make this gate green.
        start = max(scope_start, scope_end - timedelta(days=120), evaluation_start)
        window_id = "recent_120d"
    elif name == "holdout_positive":
        start = _evidence_time(split.get("holdout_start"), f"{name} registered holdout_start")
        window_id = "holdout"
    elif name == "stress_positive" or (
        plan.get("schema_version") == "research_plan_v2"
        and name in {"minimum_closed_trades", "full_pf"}
    ):
        start = _evidence_time(split.get("evaluation_start"), f"{name} registered evaluation_start")
        window_id = "evaluation"
    else:
        start = scope_start
        window_id = "full_scope"
    if not start < scope_end:
        raise ValueError(f"{name} registered window is not positive")
    return start, scope_end, window_id


def _registered_named_window(
    context: dict[str, Any], label: str, window_id: Any
) -> tuple[datetime, datetime, str]:
    """Resolve a named window from the immutable plan, never from evidence alone."""

    plan = context.get("plan")
    if not isinstance(plan, dict):
        raise ValueError(f"{label} requires registered plan window identity")
    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, dict) or not isinstance(split, dict):
        raise ValueError(f"{label} requires registered scope/window identity")
    scope_start = _evidence_time(scope.get("start"), f"{label} registered scope.start")
    scope_end = _evidence_time(scope.get("end"), f"{label} registered scope.end")
    evaluation_start = _evidence_time(split.get("evaluation_start"), f"{label} registered evaluation_start")
    holdout_start = _evidence_time(split.get("holdout_start"), f"{label} registered holdout_start")
    windows = {
        "full_scope": (scope_start, scope_end),
        "evaluation": (evaluation_start, scope_end),
        "holdout": (holdout_start, scope_end),
        "recent_120d": (
            max(scope_start, scope_end - timedelta(days=120), evaluation_start),
            scope_end,
        ),
    }
    if not isinstance(window_id, str) or window_id not in windows:
        raise ValueError(f"{label} requires a named window declared by the registered plan")
    start, end = windows[window_id]
    if not start < end:
        raise ValueError(f"{label} registered window is not positive")
    return start, end, window_id


def _plan_bar_seconds(plan: dict[str, Any], label: str) -> int:
    scope = plan.get("scope")
    timeframe = scope.get("timeframe") if isinstance(scope, dict) else None
    bar_seconds = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}.get(timeframe)
    if bar_seconds is None:
        raise ValueError(f"{label} requires a registered supported timeframe")
    return bar_seconds


def _registered_performance_time(
    row: dict[str, Any], plan: dict[str, Any], ledger: Any, label: str
) -> datetime:
    """Use one cohort clock for reporting and its persisted evidence validator.

    The native v1 LONG/SHORT ledgers label signal_time with candle OPEN.
    Their explicit schema permits deriving nominal candle-close availability;
    that derivation is not proof of historically observed data receipt time.
    Generic ledgers retain their explicit event clock, without an assumed shift.
    """
    if not isinstance(row, dict):
        raise ValueError(f"{label} requires a typed persisted row")
    native = isinstance(ledger, dict) and (
        ledger.get("artifact_kind"), ledger.get("schema_version")
    ) in {
        ("registered_long_trade_ledger", "registered_long_trade_ledger_v1"),
        ("registered_short_trade_ledger", "registered_short_trade_ledger_v1"),
    }
    if native:
        nominal_close = _row_time_from_keys(row, ("signal_time",), label) + timedelta(
            seconds=_plan_bar_seconds(plan, label)
        )
        if row.get("signal_available_at") not in (None, ""):
            explicit = _row_time_from_keys(row, ("signal_available_at",), label)
            if explicit < nominal_close:
                raise ValueError(f"{label} signal availability precedes candle close")
            return explicit
        return nominal_close
    return _row_time(row, label)


STRESS_MODEL_FORMULA = "registered_gross_plus_funding_minus_registered_fee_slippage_minus_additional_cost_v1"


def _stress_model(evidence: dict[str, Any], payload: dict[str, Any], label: str) -> dict[str, Any]:
    """Return the only accepted stress transformation contract."""

    declared = evidence.get("stress_model")
    persisted = payload.get("stress_model")
    if not isinstance(declared, dict) or not isinstance(persisted, dict):
        raise ValueError(f"{label} PASS requires a persisted stress transformation")
    if declared != persisted:
        raise ValueError(f"{label} stress transformation disagrees with its performance artifact")
    if set(declared) != {"formula", "additional_cost_bps"}:
        raise ValueError(f"{label} stress transformation has an unsupported shape")
    if declared.get("formula") != STRESS_MODEL_FORMULA:
        raise ValueError(f"{label} uses an unregistered stress transformation")
    additional_cost = declared.get("additional_cost_bps")
    if not _finite_number(additional_cost) or float(additional_cost) <= 0.0:
        raise ValueError(f"{label} stress transformation requires positive additional cost")
    return declared


def _expected_stressed_measurement(row: dict[str, Any], model: dict[str, Any], label: str) -> float:
    """Recompute stressed net from persisted gross/cost components."""

    values: dict[str, float] = {}
    for target, aliases in {
        "gross": ("gross_return_bps", "gross_bps"),
        "fee": ("fee_bps", "fees_bps"),
        "slippage": ("slippage_bps", "slip_bps"),
        "funding": ("funding_pnl_bps", "funding_bps"),
    }.items():
        raw = _row_value(row, aliases)
        if not _finite_number(raw):
            raise ValueError(f"{label} requires persisted {target} bps for stress recomputation")
        values[target] = float(raw)
    if values["fee"] < 0.0 or values["slippage"] < 0.0:
        raise ValueError(f"{label} contains negative persisted execution cost")
    return values["gross"] + values["funding"] - values["fee"] - values["slippage"] - float(model["additional_cost_bps"])


def _validate_performance_binding(
    name: str,
    evidence: dict[str, Any],
    payload: dict[str, Any],
    rows: list[Any] | None,
    root: Path,
    context: dict[str, Any],
    artifact_path: Path,
    timeline_points: list[dict[str, Any]] | None = None,
) -> None:
    """Bind a performance claim to the report's registered ledger and window."""

    registered_ledger_ref = context.get("registered_ledger_ref")
    if not _declared_artifact(registered_ledger_ref):
        raise ValueError(f"{name} PASS requires the registered ledger identity")
    source_ref = _first_artifact(
        evidence, ("source_artifact", "source_input_artifact", "input_artifact", "ledger_artifact", "data_artifact")
    )
    if not _declared_artifact(source_ref) or not _artifact_ref_equal(root, source_ref, registered_ledger_ref):
        raise ValueError(f"{name} PASS source artifact is not the registered ledger")
    payload_source = _first_artifact(
        payload, ("source_artifact", "source_input_artifact", "input_artifact", "ledger_artifact", "data_artifact")
    )
    if payload_source is None or not _artifact_ref_equal(root, payload_source, registered_ledger_ref):
        raise ValueError(f"{name} PASS performance artifact is not bound to the registered ledger")

    stress_model = _stress_model(evidence, payload, name) if name == "stress_positive" else None
    if stress_model is not None:
        plan = context.get("plan")
        execution = plan.get("execution") if isinstance(plan, dict) else None
        if isinstance(execution, dict) and "stress_additional_cost_bps" in execution:
            planned_cost = execution.get("stress_additional_cost_bps")
            if not _finite_number(planned_cost) or float(planned_cost) <= 0.0:
                raise ValueError(f"{name} registered stress cost is invalid")
            if not math.isclose(
                float(stress_model["additional_cost_bps"]),
                float(planned_cost),
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):
                raise ValueError(f"{name} stress cost disagrees with the registered execution profile")
        else:
            raise ValueError(f"{name} PASS requires a registered stress cost")

    window = evidence.get("window")
    if not isinstance(window, dict):
        raise ValueError(f"{name} PASS requires registered window identity")
    expected_start, expected_end, expected_id = _registered_window(context, name)
    if window.get("window_id", window.get("id")) not in (None, expected_id):
        raise ValueError(f"{name} PASS window identity does not match the registered window")
    actual_start = _evidence_time(window.get("start"), f"{name} window.start")
    actual_end = _evidence_time(window.get("end"), f"{name} window.end")
    if actual_start != expected_start or actual_end != expected_end:
        raise ValueError(f"{name} PASS window is outside the registered window")
    for key in ("window", "window_identity", "evaluation_window"):
        nested = payload.get(key)
        if nested is not None:
            if not isinstance(nested, dict):
                raise ValueError(f"{name} performance artifact contains malformed window identity")
            nested_start = _evidence_time(nested.get("start"), f"{name} persisted window.start")
            nested_end = _evidence_time(nested.get("end"), f"{name} persisted window.end")
            if nested_start != expected_start or nested_end != expected_end:
                raise ValueError(f"{name} performance artifact window is outside the registered window")

    if rows is None:
        valuation_ref = _first_artifact(
            payload, ("valuation_rows_artifact", "timeline_source_artifact", "mark_to_market_source_artifact")
        )
        if not _declared_artifact(valuation_ref):
            raise ValueError(f"{name} PASS requires an identity-bound valuation source artifact")
        valuation_path, _, valuation_rows = _artifact_rows(root, valuation_ref, f"{name} valuation source")
        if valuation_path == artifact_path or not _artifact_ref_equal(root, valuation_ref, registered_ledger_ref):
            raise ValueError(f"{name} valuation source is not the registered ledger")
        rows = valuation_rows
    registered_rows = _ledger_rows(root, registered_ledger_ref, f"{name} registered ledger")
    ledger_path, ledger_raw = _read_verified_bytes(root, registered_ledger_ref, f"{name} registered ledger")
    ledger_payload = _parse_json_bytes(ledger_raw, name) if ledger_path.suffix.lower() == ".json" else None
    ledger_by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(registered_rows):
        if not isinstance(row, dict):
            raise ValueError(f"{name} registered ledger contains a malformed row")
        trade_id = _row_trade_id(row, f"{name} registered ledger[{index}]")
        if trade_id in ledger_by_id:
            raise ValueError(f"{name} registered ledger contains duplicate trade identities")
        signal_time = _registered_performance_time(
            row, context["plan"], ledger_payload, f"{name} registered ledger[{index}]"
        )
        if not expected_start <= signal_time < expected_end:
            continue
        ledger_by_id[trade_id] = row
    seen: set[str] = set()
    for index, row in enumerate(rows):
        trade_id = _row_trade_id(row, f"{name} performance row[{index}]")
        if trade_id in seen:
            raise ValueError(f"{name} performance artifact contains duplicate trade identities")
        seen.add(trade_id)
        registered = ledger_by_id.get(trade_id)
        if registered is None:
            raise ValueError(f"{name} performance row is outside the registered window or ledger")
        if _registered_performance_time(row, context["plan"], ledger_payload, name) != _registered_performance_time(
            registered, context["plan"], ledger_payload, name
        ):
            raise ValueError(f"{name} performance timestamp disagrees with the registered ledger")
        measured = _row_measurement(row, f"{name} performance row[{index}]")
        expected_measurement = (
            _expected_stressed_measurement(registered, stress_model, f"{name} registered ledger row[{trade_id}]")
            if stress_model is not None
            else _row_measurement(registered, f"{name} registered ledger row[{trade_id}]")
        )
        if not math.isclose(measured, expected_measurement, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"{name} performance row disagrees with the registered ledger")
    if seen != set(ledger_by_id):
        raise ValueError(f"{name} performance artifact does not cover the registered window exactly")
    if timeline_points is not None:
        ordered_rows = sorted(rows, key=lambda row: _row_time(row, f"{name} valuation row"))
        if len(timeline_points) != len(ordered_rows) + 1:
            raise ValueError(f"{name} mark-to-market timeline does not cover every registered valuation row")
        previous_equity = float(timeline_points[0].get("equity", timeline_points[0].get("equity_bps")))
        for index, row in enumerate(ordered_rows):
            point = timeline_points[index + 1]
            point_time = instant(point.get("time", point.get("timestamp")))
            row_time = _row_time(row, f"{name} valuation row[{index}]")
            if point_time != row_time:
                raise ValueError(f"{name} mark-to-market timeline timestamp disagrees with the registered ledger")
            equity = float(point.get("equity", point.get("equity_bps")))
            expected_delta = _row_measurement(row, f"{name} valuation row[{index}]")
            if not math.isclose(equity - previous_equity, expected_delta, rel_tol=1e-9, abs_tol=1e-6):
                raise ValueError(f"{name} mark-to-market timeline disagrees with the registered valuation rows")
            previous_equity = equity


def _validate_mark_to_market_binding(
    payload: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
) -> dict[tuple[datetime, str | None], float]:
    """Require a bar-level mark source instead of trade-outcome increments."""

    if payload.get("artifact_kind") != "mark_to_market_timeline" or payload.get("valuation_basis") != "bar_level_mark_to_market":
        raise ValueError("max_drawdown requires a bar-level mark-to-market timeline artifact")
    source_ref = payload.get("mark_to_market_source_artifact")
    if not _declared_artifact(source_ref):
        raise ValueError("max_drawdown requires an identity-bound mark-to-market source artifact")
    plan = context.get("plan")
    inputs = plan.get("inputs") if isinstance(plan, dict) else None
    registered_ledger_ref = context.get("registered_ledger_ref")
    if not isinstance(inputs, list) or not any(
        _declared_artifact(item)
        and _artifact_ref_equal(root, item, source_ref)
        and item.get("role") in {"data", "context"}
        for item in inputs
    ):
        raise ValueError("max_drawdown mark source is not pinned by a registered data/context input")
    if _declared_artifact(registered_ledger_ref) and _artifact_ref_equal(root, source_ref, registered_ledger_ref):
        raise ValueError("max_drawdown mark source cannot be the trade outcome ledger")
    source_path, source_rows = _read_tabular_artifact(root, source_ref, "max_drawdown mark source")
    if not source_rows:
        raise ValueError("max_drawdown mark source is empty")
    scope = plan.get("scope") if isinstance(plan, dict) else None
    scope_symbols = scope.get("symbols") if isinstance(scope, dict) else None
    source_prices: dict[tuple[datetime, str | None], float] = {}
    previous_source_stamp: dict[str | None, datetime] = {}
    for index, row in enumerate(source_rows):
        stamp = _row_time_from_keys(row, ("timestamp", "time", "mark_time"), f"max_drawdown mark source[{index}]")
        symbol = row.get("symbol")
        if symbol is not None and (not isinstance(symbol, str) or not symbol.strip()):
            raise ValueError("max_drawdown mark source symbol is malformed")
        symbol = symbol.strip() if isinstance(symbol, str) else None
        price_rows: list[tuple[str | None, list[tuple[str, Any]]]] = []
        if symbol is not None:
            price_rows.append((symbol, [
                (key, row[key]) for key in ("mark_price", "close", "price")
                if key in row and row[key] is not None
            ]))
        else:
            common = [
                (key, row[key]) for key in ("mark_price", "close", "price")
                if key in row and row[key] is not None
            ]
            if common:
                price_rows.append((None, common))
            if isinstance(scope_symbols, list):
                for scoped_symbol in scope_symbols:
                    wide = [
                        (key, row[key]) for key in (
                            scoped_symbol,
                            f"{scoped_symbol}_mark_price",
                            f"{scoped_symbol}_close",
                            f"{scoped_symbol}_price",
                        ) if key in row and row[key] is not None
                    ]
                    if wide:
                        price_rows.append((str(scoped_symbol), wide))
        if not price_rows:
            raise ValueError("max_drawdown mark source requires a positive persisted market price")
        for price_symbol, price_values in price_rows:
            if any(not _finite_number(value) or float(value) <= 0.0 for _, value in price_values):
                raise ValueError("max_drawdown mark source requires a positive persisted market price")
            source_price = float(price_values[0][1])
            if any(
                not math.isclose(source_price, float(value), rel_tol=1e-9, abs_tol=1e-8)
                for _, value in price_values[1:]
            ):
                raise ValueError("max_drawdown mark source contains conflicting price aliases")
            key = (stamp, price_symbol)
            if key in source_prices:
                raise ValueError("max_drawdown mark source contains duplicate timestamp/symbol rows")
            previous = previous_source_stamp.get(price_symbol)
            if previous is not None and stamp <= previous:
                raise ValueError("max_drawdown mark source timestamps must be strictly increasing per symbol")
            source_prices[key] = source_price
            previous_source_stamp[price_symbol] = stamp
    source_prices_by_time: dict[datetime, list[tuple[str | None, float]]] = {}
    for (stamp, symbol), price in source_prices.items():
        source_prices_by_time.setdefault(stamp, []).append((symbol, price))
    for index, point in enumerate(points):
        stamp = instant(point.get("time", point.get("timestamp")))
        mark_price = point.get("mark_price")
        if mark_price is not None:
            if not _finite_number(mark_price) or float(mark_price) <= 0.0:
                raise ValueError("max_drawdown timeline mark price must be positive and finite")
            source_stamp = point.get("source_timestamp", point.get("mark_time", point.get("time", point.get("timestamp"))))
            if not isinstance(source_stamp, str) or _evidence_time(source_stamp, f"max_drawdown timeline[{index}].source_timestamp") != stamp:
                raise ValueError("max_drawdown timeline mark timestamp disagrees with the source bar")
            symbol = point.get("symbol")
            candidates = [
                (source_symbol, value)
                for source_symbol, value in source_prices_by_time.get(stamp, [])
                if symbol is None or source_symbol == symbol or source_symbol is None
            ]
            if len(candidates) != 1:
                raise ValueError("max_drawdown timeline mark cannot be resolved to exactly one pinned symbol price")
            if not math.isclose(float(mark_price), candidates[0][1], rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError("max_drawdown timeline mark price disagrees with the source bar")
    if payload.get("source_artifact") is not None and _declared_artifact(registered_ledger_ref):
        if not _artifact_ref_equal(root, payload["source_artifact"], registered_ledger_ref):
            raise ValueError("max_drawdown outcome source is not the registered ledger")
    return source_prices


def _validate_drawdown_reconstruction(
    payload: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
    source_prices: dict[tuple[datetime, str | None], float],
) -> None:
    """Rebuild a full-scope equity path from registered marks and closed trades."""

    plan = context.get("plan")
    scope = plan.get("scope") if isinstance(plan, dict) else None
    execution = plan.get("execution") if isinstance(plan, dict) else None
    if not isinstance(scope, dict) or not isinstance(execution, dict):
        raise ValueError("CAPABILITY_REQUIRED: max_drawdown requires registered scope and execution sizing")
    ledger_ref = context.get("registered_ledger_ref")
    source_ledger_ref = _first_artifact(
        payload,
        ("source_ledger_artifact", "registered_ledger_artifact", "ledger_artifact", "source_artifact"),
    )
    if not _declared_artifact(ledger_ref) or not _declared_artifact(source_ledger_ref) or not _artifact_ref_equal(
        root, source_ledger_ref, ledger_ref
    ):
        raise ValueError("CAPABILITY_REQUIRED: max_drawdown timeline is not bound to the exact registered ledger")
    initial_equity = execution.get("portfolio_initial_equity_usd")
    if not _finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError("CAPABILITY_REQUIRED: max_drawdown requires preregistered positive initial equity")
    symbols = scope.get("symbols")
    if not isinstance(symbols, list) or not symbols or any(not isinstance(item, str) for item in symbols):
        raise ValueError("max_drawdown registered symbols are malformed")
    canonical_symbols = [item.strip().upper() for item in symbols]
    bar_seconds = _plan_bar_seconds(plan, "max_drawdown")
    start = _evidence_time(scope.get("start"), "max_drawdown registered scope.start")
    end = _evidence_time(scope.get("end"), "max_drawdown registered scope.end")
    duration = (end - start).total_seconds()
    if duration < 0 or duration % bar_seconds:
        raise ValueError("max_drawdown registered scope does not align to its full bar grid")
    expected_times = [
        start + timedelta(seconds=bar_seconds * index)
        for index in range(int(duration / bar_seconds) + 1)
    ]
    if len(points) != len(expected_times):
        raise ValueError("CAPABILITY_REQUIRED: max_drawdown timeline does not cover the full registered bar grid")

    prices_by_time: dict[datetime, dict[str | None, float]] = {}
    for (stamp, symbol), price in source_prices.items():
        prices_by_time.setdefault(stamp, {})[symbol] = price
    marks_by_time: dict[datetime, dict[str, float]] = {}
    for index, (point, stamp) in enumerate(zip(points, expected_times, strict=True)):
        point_time = _evidence_time(point.get("time", point.get("timestamp")), f"max_drawdown timeline[{index}]")
        if point_time != stamp:
            raise ValueError("max_drawdown timeline timestamps disagree with the full registered grid")
        raw_marks = point.get("mark_prices", point.get("marks"))
        if not isinstance(raw_marks, dict):
            symbol = point.get("symbol")
            if len(canonical_symbols) == 1 and symbol in (None, canonical_symbols[0]):
                raw_marks = {canonical_symbols[0]: point.get("mark_price")}
            else:
                raise ValueError("CAPABILITY_REQUIRED: max_drawdown needs a mark for every symbol at every bar")
        marks: dict[str, float] = {}
        for symbol in canonical_symbols:
            raw_price = raw_marks.get(symbol, raw_marks.get(f"{symbol}USDT"))
            source_matches = [
                prices_by_time.get(stamp, {}).get(source_symbol)
                for source_symbol in (symbol, f"{symbol}USDT", None)
                if source_symbol in prices_by_time.get(stamp, {})
            ]
            if len(source_matches) != 1:
                raise ValueError("CAPABILITY_REQUIRED: registered mark source lacks a unique full-grid symbol price")
            if not _finite_number(raw_price) or float(raw_price) <= 0.0 or not math.isclose(
                float(raw_price), source_matches[0], rel_tol=1e-9, abs_tol=1e-8
            ):
                raise ValueError("max_drawdown timeline marks disagree with registered market prices")
            marks[symbol] = float(raw_price)
        marks_by_time[stamp] = marks

    ledger_rows = _ledger_rows(root, ledger_ref, "max_drawdown registered ledger")
    if not ledger_rows:
        raise ValueError("CAPABILITY_REQUIRED: max_drawdown cannot reconstruct an empty or absent trade ledger")
    trades: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(ledger_rows):
        label = f"max_drawdown registered ledger[{index}]"
        if not isinstance(row, dict):
            raise ValueError("max_drawdown registered ledger contains a malformed row")
        trade_id = _row_trade_id(row, label)
        if trade_id in seen_ids:
            raise ValueError("max_drawdown registered ledger contains duplicate trade identities")
        seen_ids.add(trade_id)
        symbol_value = row.get("symbol")
        symbol = str(symbol_value).strip().upper() if isinstance(symbol_value, str) else ""
        if symbol.endswith("USDT"):
            symbol = symbol[:-4]
        side = row.get("side")
        entry_time = _row_time_from_keys(row, ("actual_entry_time", "entry_time"), f"{label}.entry")
        exit_time = _row_time_from_keys(
            row, ("actual_exit_time", "exit_time", "outcome_available_at"), f"{label}.exit"
        )
        entry_price = row.get("entry_price")
        quantity = row.get("quantity", row.get("qty"))
        notional = row.get("notional_usdt", row.get("entry_notional_usdt"))
        if not _finite_number(notional) and _finite_number(quantity) and _finite_number(entry_price):
            notional = float(quantity) * float(entry_price)
        net_bps = _row_measurement(row, label)
        if (
            symbol not in canonical_symbols
            or side not in {"LONG", "SHORT"}
            or entry_time < start
            or exit_time > end
            or exit_time <= entry_time
            or not _finite_number(entry_price)
            or float(entry_price) <= 0.0
            or not _finite_number(notional)
            or float(notional) <= 0.0
        ):
            raise ValueError("CAPABILITY_REQUIRED: registered drawdown ledger lacks complete sized trade rows")
        trades.append({
            "symbol": symbol,
            "side": side,
            "entry_time": entry_time,
            "exit_time": exit_time,
            "entry_price": float(entry_price),
            "notional": float(notional),
            "net_bps": net_bps,
        })

    for index, (point, stamp) in enumerate(zip(points, expected_times, strict=True)):
        if "equity_bps" not in point or not _finite_number(point.get("equity_bps")):
            raise ValueError("CAPABILITY_REQUIRED: max_drawdown path must persist equity_bps for reconstruction")
        pnl_usd = 0.0
        marks = marks_by_time[stamp]
        for trade in trades:
            if stamp >= trade["exit_time"]:
                pnl_usd += trade["net_bps"] * trade["notional"] / 10000.0
            elif stamp >= trade["entry_time"]:
                direction = 1.0 if trade["side"] == "LONG" else -1.0
                pnl_usd += direction * (
                    marks[trade["symbol"]] / trade["entry_price"] - 1.0
                ) * trade["notional"]
        expected_equity_bps = pnl_usd / float(initial_equity) * 10000.0
        if not math.isclose(
            float(point["equity_bps"]), expected_equity_bps, rel_tol=1e-9, abs_tol=1e-6
        ):
            raise ValueError(f"max_drawdown timeline equity[{index}] disagrees with registered marks and ledger")


def _validate_portfolio_binding(
    overlap_artifact: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
    portfolio: dict[str, Any],
) -> None:
    """Bind a portfolio MTM artifact to the registered ledger and full plan grid."""

    registered_ledger_ref = context.get("registered_ledger_ref")
    if not _declared_artifact(registered_ledger_ref):
        raise ValueError("portfolio_risk PASS requires the registered report ledger")
    source_ref = _first_artifact(
        overlap_artifact,
        ("source_ledger_artifact", "registered_ledger_artifact", "ledger_artifact", "source_artifact"),
    )
    if not _declared_artifact(source_ref) or not _artifact_ref_equal(root, source_ref, registered_ledger_ref):
        raise ValueError("portfolio_risk mark-to-market artifact is not bound to the registered ledger")
    plan = context.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("scope"), dict):
        raise ValueError("portfolio_risk PASS requires the registered plan scope")
    scope = plan["scope"]
    start = _evidence_time(scope.get("start"), "portfolio_risk registered scope.start")
    end = _evidence_time(scope.get("end"), "portfolio_risk registered scope.end")
    execution = plan.get("execution")
    registered_initial_equity = execution.get("portfolio_initial_equity_usd") if isinstance(execution, dict) else None
    if not _finite_number(registered_initial_equity) or float(registered_initial_equity) <= 0.0:
        raise ValueError("portfolio_risk requires positive preregistered portfolio_initial_equity_usd")
    registered_rows = _ledger_rows(root, registered_ledger_ref, "portfolio_risk registered ledger")
    if not registered_rows:
        raise ValueError("portfolio_risk registered ledger is empty")
    for index, row in enumerate(registered_rows):
        stamp = _row_time(row, f"portfolio_risk registered ledger[{index}]")
        if not start <= stamp <= end:
            raise ValueError("portfolio_risk registered ledger is outside the registered plan scope")
    declared_scope = overlap_artifact.get("scope") or overlap_artifact.get("window")
    if not isinstance(declared_scope, dict):
        raise ValueError("portfolio_risk mark-to-market artifact requires the registered scope")
    if (
        _evidence_time(declared_scope.get("start"), "portfolio_risk artifact scope.start") != start
        or _evidence_time(declared_scope.get("end"), "portfolio_risk artifact scope.end") != end
    ):
        raise ValueError("portfolio_risk mark-to-market artifact scope disagrees with the registered plan")
    if not points or instant(points[0].get("time", points[0].get("timestamp"))) != start or instant(
        points[-1].get("time", points[-1].get("timestamp"))
    ) != end:
        raise ValueError("portfolio_risk mark-to-market timeline does not cover the registered plan scope")
    bar_seconds = _plan_bar_seconds(plan, "portfolio_risk")
    expected_rows = int((end - start).total_seconds() / bar_seconds) + 1
    if expected_rows < 2 or len(points) != expected_rows:
        raise ValueError("portfolio_risk mark-to-market timeline does not cover the registered bar grid")
    expected_times = [start + timedelta(seconds=bar_seconds * index) for index in range(expected_rows)]
    actual_times = [instant(point.get("time", point.get("timestamp"))) for point in points]
    if actual_times != expected_times:
        raise ValueError("portfolio_risk mark-to-market timestamps do not match the registered bar grid")
    mark_time_set = set(actual_times)
    if overlap_artifact.get("artifact_kind") != "mark_to_market_timeline" or overlap_artifact.get("valuation_basis") != "bar_level_mark_to_market":
        raise ValueError("portfolio_risk requires a bar-level mark-to-market artifact")
    if not _declared_artifact(overlap_artifact.get("mark_to_market_source_artifact")):
        raise ValueError("portfolio_risk requires an identity-bound market mark source")
    source_prices = _validate_mark_to_market_binding(overlap_artifact, root, context, points)

    # A hash-bound ledger and a flat equity line are not a portfolio replay.
    # Reconcile the persisted wallet path to sized fills and per-bar position
    # marks so a losing ledger cannot be hidden behind zero exposure.
    initial_equity = portfolio.get("initial_equity", overlap_artifact.get("initial_equity"))
    if not _finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError("portfolio_risk requires a positive persisted initial equity")
    initial_equity = float(initial_equity)
    if not math.isclose(initial_equity, float(registered_initial_equity), rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("portfolio_risk initial equity disagrees with the registered plan")
    if not math.isclose(float(points[0].get("equity", points[0].get("equity_bps"))), initial_equity, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("portfolio_risk initial equity disagrees with the mark-to-market timeline")
    sized: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(registered_rows):
        trade_id = _row_trade_id(row, f"portfolio_risk registered ledger[{index}]")
        if trade_id in sized:
            raise ValueError("portfolio_risk registered ledger contains duplicate trade identifiers")
        required_fields = (
            "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price", "quantity",
            "entry_fee_usd", "exit_fee_usd", "funding_pnl_usd",
        )
        if any(key not in row for key in required_fields):
            raise ValueError("portfolio_risk requires position-level sized fills and funding evidence")
        if row["side"] not in {"LONG", "SHORT"} or not isinstance(row["symbol"], str) or not row["symbol"].strip():
            raise ValueError("portfolio_risk registered position identity is malformed")
        numeric_positive = ("entry_price", "exit_price", "quantity")
        numeric_nonnegative = ("entry_fee_usd", "exit_fee_usd")
        if any(not _finite_number(row.get(key)) or float(row[key]) <= 0.0 for key in numeric_positive):
            raise ValueError("portfolio_risk registered position contains invalid fill sizing")
        if any(not _finite_number(row.get(key)) or float(row[key]) < 0.0 for key in numeric_nonnegative):
            raise ValueError("portfolio_risk registered position contains invalid execution costs")
        if not _finite_number(row.get("funding_pnl_usd")):
            raise ValueError("portfolio_risk registered position requires finite funding PnL")
        entry_time = _row_time_from_keys(row, ("actual_entry_time", "entry_time"), f"portfolio_risk {trade_id} entry")
        exit_time = _row_time_from_keys(row, ("actual_exit_time", "exit_time", "outcome_available_at"), f"portfolio_risk {trade_id} exit")
        if not start <= entry_time < exit_time <= end:
            raise ValueError("portfolio_risk position interval is outside the registered scope")
        direction = 1.0 if row["side"] == "LONG" else -1.0
        realized = (
            direction * float(row["quantity"]) * (float(row["exit_price"]) - float(row["entry_price"]))
            - float(row["entry_fee_usd"])
            - float(row["exit_fee_usd"])
            + float(row["funding_pnl_usd"])
        )
        sized[trade_id] = {**row, "_entry_time": entry_time, "_exit_time": exit_time, "_direction": direction, "_realized": realized}
    expected_realized = math.fsum(item["_realized"] for item in sized.values())
    declared_realized = overlap_artifact.get("realized_pnl_usd", portfolio.get("realized_pnl_usd"))
    if not _finite_number(declared_realized) or not math.isclose(float(declared_realized), expected_realized, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("portfolio_risk realized PnL disagrees with sized fills")
    funding_ref = overlap_artifact.get("funding_events_artifact")
    inputs = plan.get("inputs") if isinstance(plan, dict) else None
    if not _declared_artifact(funding_ref) or not isinstance(inputs, list) or not any(
        _declared_artifact(item)
        and _artifact_ref_equal(root, item, funding_ref)
        and item.get("role") in {"data", "context"}
        for item in inputs
    ):
        raise ValueError("portfolio_risk requires a pinned timestamped funding artifact, including an explicit empty event list")
    _, funding_rows = _read_tabular_artifact(root, funding_ref, "portfolio_risk funding events")
    funding_events: list[dict[str, Any]] = []
    funding_by_trade: dict[str, float] = {}
    seen_funding: set[tuple[str, datetime]] = set()
    for index, event in enumerate(funding_rows):
        trade_id = _row_trade_id(event, f"portfolio_risk funding event[{index}]")
        row = sized.get(trade_id)
        if row is None:
            raise ValueError("portfolio_risk funding event references an unknown position")
        stamp = _row_time_from_keys(event, ("time", "timestamp", "funding_time"), f"portfolio_risk funding event[{index}]")
        amount = event.get("cash_delta_usd")
        if not _finite_number(amount):
            raise ValueError("portfolio_risk funding event requires finite cash_delta_usd")
        if not row["_entry_time"] < stamp <= row["_exit_time"]:
            raise ValueError("portfolio_risk funding event is outside the position interval")
        if stamp not in mark_time_set:
            raise ValueError("portfolio_risk funding event is outside the registered mark grid")
        key = (trade_id, stamp)
        if key in seen_funding:
            raise ValueError("portfolio_risk funding events contain duplicate trade/timestamp rows")
        seen_funding.add(key)
        funding_by_trade[trade_id] = funding_by_trade.get(trade_id, 0.0) + float(amount)
        funding_events.append({"trade_id": trade_id, "time": stamp, "cash_delta_usd": float(amount)})
    for trade_id, row in sized.items():
        if not math.isclose(
            funding_by_trade.get(trade_id, 0.0),
            float(row["funding_pnl_usd"]),
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise ValueError("portfolio_risk timestamped funding does not reconcile to the registered ledger")
    for index, point in enumerate(points):
        stamp = instant(point.get("time", point.get("timestamp")))
        raw_marks = point.get("position_marks")
        if not isinstance(raw_marks, list) or any(not isinstance(mark, dict) for mark in raw_marks):
            raise ValueError("portfolio_risk requires position marks on every timeline row")
        marks_by_id: dict[str, dict[str, Any]] = {}
        for mark in raw_marks:
            trade_id = mark.get("trade_id")
            if not isinstance(trade_id, str) or trade_id in marks_by_id or trade_id not in sized:
                raise ValueError("portfolio_risk position mark identity is malformed")
            if not _finite_number(mark.get("mark_price")) or float(mark["mark_price"]) <= 0.0:
                raise ValueError("portfolio_risk position mark price is invalid")
            if not _finite_number(mark.get("quantity")) or not math.isclose(float(mark["quantity"]), float(sized[trade_id]["quantity"]), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("portfolio_risk position mark quantity disagrees with the ledger")
            symbol = mark.get("symbol", sized[trade_id]["symbol"])
            if symbol != sized[trade_id]["symbol"]:
                raise ValueError("portfolio_risk position mark symbol disagrees with the ledger")
            market_price = source_prices.get((stamp, symbol))
            if market_price is None:
                scope_symbols = scope.get("symbols") if isinstance(scope, dict) else None
                if isinstance(scope_symbols, list) and len(scope_symbols) == 1:
                    market_price = source_prices.get((stamp, None))
            if market_price is None or not math.isclose(
                float(mark["mark_price"]), market_price, rel_tol=1e-9, abs_tol=1e-8
            ):
                raise ValueError("portfolio_risk position mark price disagrees with the pinned symbol source")
            marks_by_id[trade_id] = mark
        active = {
            trade_id: row
            for trade_id, row in sized.items()
            if row["_entry_time"] <= stamp < row["_exit_time"]
        }
        if set(marks_by_id) != set(active):
            raise ValueError("portfolio_risk position marks do not match open positions")
        if point.get("open_positions", point.get("positions")) != len(active):
            raise ValueError("portfolio_risk open position count disagrees with sized fills")
        wallet = initial_equity
        for row in sized.values():
            if row["_entry_time"] <= stamp:
                wallet -= float(row["entry_fee_usd"])
            if row["_exit_time"] <= stamp:
                wallet += (
                    row["_direction"] * float(row["quantity"])
                    * (float(row["exit_price"]) - float(row["entry_price"]))
                    - float(row["exit_fee_usd"])
                )
        wallet += math.fsum(
            event["cash_delta_usd"] for event in funding_events if event["time"] <= stamp
        )
        unrealized = math.fsum(
            row["_direction"] * float(row["quantity"]) * (float(marks_by_id[trade_id]["mark_price"]) - float(row["entry_price"]))
            for trade_id, row in active.items()
        )
        expected_equity = wallet + unrealized
        actual_equity = float(point.get("equity", point.get("equity_bps")))
        if not math.isclose(actual_equity, expected_equity, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("portfolio_risk equity disagrees with position marks and sized fills")
        if "wallet" in point and (
            not _finite_number(point["wallet"])
            or not math.isclose(float(point["wallet"]), wallet, rel_tol=1e-9, abs_tol=1e-6)
        ):
            raise ValueError("portfolio_risk wallet path disagrees with timestamped cash flows")
    final_equity = float(points[-1].get("equity", points[-1].get("equity_bps")))
    if not math.isclose(final_equity, initial_equity + expected_realized, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("portfolio_risk final equity disagrees with realized sized-fill PnL")


def _validate_portfolio_risk_replay(
    evidence: dict[str, Any],
    overlap_artifact: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
) -> None:
    """Re-run the registered sized-fill portfolio risk model from pinned inputs."""

    plan = context.get("plan")
    execution = plan.get("execution") if isinstance(plan, dict) else None
    risk_limits = execution.get("portfolio_risk_limits") if isinstance(execution, dict) else None
    if not isinstance(risk_limits, dict):
        raise ValueError("portfolio_risk PASS requires complete preregistered portfolio_risk_limits")
    ledger_ref = context.get("registered_ledger_ref")
    if not _declared_artifact(ledger_ref):
        raise ValueError("portfolio_risk replay requires the registered sized-fill ledger")
    ledger_rows = _ledger_rows(root, ledger_ref, "portfolio_risk replay ledger")
    if not ledger_rows:
        raise ValueError("portfolio_risk replay ledger is empty")
    scope = plan.get("scope")
    symbols = scope.get("symbols") if isinstance(scope, dict) else None
    if not isinstance(symbols, list) or not symbols:
        raise ValueError("portfolio_risk replay requires registered symbols")

    replay_trades: list[dict[str, Any]] = []
    by_trade_id: dict[str, dict[str, Any]] = {}
    required_fill_fields = (
        "candidate_id", "symbol", "side", "entry_price", "exit_price", "quantity",
        "leverage", "stop_price", "entry_fee_usd", "exit_fee_usd", "close_cost_reserve_usd",
    )
    for index, source in enumerate(ledger_rows):
        label = f"portfolio_risk replay ledger[{index}]"
        if any(key not in source for key in required_fill_fields):
            raise ValueError("portfolio_risk replay requires candidate-bound fills, leverage, stop and close-cost reserve")
        if source.get("candidate_id") != plan.get("candidate_id"):
            raise ValueError("portfolio_risk replay ledger contains a different candidate")
        trade_id = _row_trade_id(source, label)
        if trade_id in by_trade_id:
            raise ValueError("portfolio_risk replay ledger contains duplicate trade identifiers")
        entry_value = source.get("actual_entry_time", source.get("entry_time"))
        exit_value = source.get("actual_exit_time", source.get("exit_time", source.get("outcome_available_at")))
        if entry_value is None or exit_value is None:
            raise ValueError("portfolio_risk replay fills require actual entry and exit times")
        trade = {
            **source,
            "trade_id": trade_id,
            "entry_time": entry_value,
            "exit_time": exit_value,
        }
        replay_trades.append(trade)
        by_trade_id[trade_id] = trade

    mark_ref = overlap_artifact.get("mark_to_market_source_artifact")
    if not _declared_artifact(mark_ref):
        raise ValueError("portfolio_risk replay requires a pinned market mark source")
    source_prices = _validate_mark_to_market_binding(overlap_artifact, root, context, points)
    import pandas as pd

    bar_seconds = _plan_bar_seconds(plan, "portfolio_risk replay")
    start = _evidence_time(scope.get("start"), "portfolio_risk replay scope.start")
    end = _evidence_time(scope.get("end"), "portfolio_risk replay scope.end")
    expected_times = [
        start + timedelta(seconds=bar_seconds * index)
        for index in range(int((end - start).total_seconds() / bar_seconds) + 1)
    ]
    mark_columns: dict[str, list[float]] = {}
    for symbol in symbols:
        values: list[float] = []
        for stamp in expected_times:
            price = source_prices.get((stamp, symbol))
            if price is None and len(symbols) == 1:
                price = source_prices.get((stamp, None))
            if not _finite_number(price) or float(price) <= 0.0:
                raise ValueError("portfolio_risk replay market source lacks a complete symbol mark grid")
            values.append(float(price))
        mark_columns[symbol] = values
    mark_index = pd.DatetimeIndex([pd.Timestamp(stamp.isoformat()).tz_convert("UTC") for stamp in expected_times])
    marks = pd.DataFrame(mark_columns, index=mark_index)

    schedule_ref = risk_limits.get("expected_funding_schedule_artifact")
    _, schedule_rows = _read_tabular_artifact(root, schedule_ref, "portfolio_risk expected funding schedule")
    schedule: dict[tuple[str, datetime], float] = {}
    for index, row in enumerate(schedule_rows):
        symbol = row.get("symbol")
        stamp = _row_time_from_keys(row, ("time", "timestamp", "funding_time"), f"portfolio_risk expected funding schedule[{index}]")
        rate = row.get("funding_rate")
        if not isinstance(symbol, str) or not _finite_number(rate):
            raise ValueError("portfolio_risk expected funding schedule has malformed rows")
        key = (symbol, stamp)
        if key in schedule:
            raise ValueError("portfolio_risk expected funding schedule contains duplicate events")
        schedule[key] = float(rate)

    expected_funding: list[dict[str, Any]] = []
    expected_cash_delta: dict[tuple[str, datetime], float] = {}
    for trade_id, trade in by_trade_id.items():
        entry = _row_time_from_keys(trade, ("entry_time",), f"portfolio_risk {trade_id} entry")
        exit_ = _row_time_from_keys(trade, ("exit_time",), f"portfolio_risk {trade_id} exit")
        for (symbol, stamp), funding_rate in schedule.items():
            if symbol != trade["symbol"] or not entry < stamp <= exit_:
                continue
            expected_funding.append({"trade_id": trade_id, "time": stamp.isoformat()})
            mark_price = source_prices.get((stamp, symbol))
            if mark_price is None and len(symbols) == 1:
                mark_price = source_prices.get((stamp, None))
            direction = 1.0 if trade["side"] == "LONG" else -1.0
            expected_cash_delta[(trade_id, stamp)] = (
                -direction * float(trade["quantity"]) * float(mark_price) * funding_rate
            )

    actual_funding_ref = overlap_artifact.get("funding_events_artifact")
    if not _declared_artifact(actual_funding_ref):
        raise ValueError("portfolio_risk replay requires timestamped actual funding events")
    _, actual_funding = _read_tabular_artifact(root, actual_funding_ref, "portfolio_risk actual funding events")
    actual_by_key: dict[tuple[str, datetime], dict[str, Any]] = {}
    for index, event in enumerate(actual_funding):
        trade_id = _row_trade_id(event, f"portfolio_risk actual funding[{index}]")
        stamp = _row_time_from_keys(event, ("time", "timestamp", "funding_time"), f"portfolio_risk actual funding[{index}]")
        key = (trade_id, stamp)
        if key in actual_by_key:
            raise ValueError("portfolio_risk actual funding contains duplicate trade/timestamp events")
        actual_by_key[key] = event
    if set(actual_by_key) != set(expected_cash_delta):
        raise ValueError("portfolio_risk actual funding coverage disagrees with the registered funding schedule")
    for key, expected_amount in expected_cash_delta.items():
        actual_amount = actual_by_key[key].get("cash_delta_usd")
        if not _finite_number(actual_amount) or not math.isclose(
            float(actual_amount), expected_amount, rel_tol=1e-9, abs_tol=1e-6
        ):
            raise ValueError("portfolio_risk actual funding amount disagrees with the registered rate and mark")

    timeframe = scope.get("timeframe")
    frequency = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1d"}.get(timeframe)
    if frequency is None:
        raise ValueError("portfolio_risk replay has unsupported registered mark cadence")
    from analysis.strategy_factory.portfolio_mtm import replay_sized_fills

    replay = replay_sized_fills(
        replay_trades,
        marks,
        actual_funding,
        initial_equity=float(execution["portfolio_initial_equity_usd"]),
        maintenance_rates=risk_limits["maintenance_rates"],
        expected_funding_events=expected_funding,
        max_dd_pct=float(risk_limits["max_drawdown_pct"]),
        max_margin_pct=float(risk_limits["max_margin_pct"]),
        max_maintenance_utilization_pct=float(risk_limits["max_maintenance_utilization_pct"]),
        max_gross_exposure_pct=float(risk_limits["max_gross_exposure_pct"]),
        global_risk_pct=float(risk_limits["global_risk_pct"]),
        symbol_risk_pct=float(risk_limits["symbol_risk_pct"]),
        direction_risk_pct=float(risk_limits["direction_risk_pct"]),
        max_funding_debit_pct=float(risk_limits["max_funding_debit_pct"]),
        frequency=frequency,
    )
    if replay.get("status") != "PASS" or replay.get("violations") or replay.get("rejected"):
        raise ValueError("portfolio_risk PASS contradicts the registered risk replay violations or rejected fills")

    persisted_event_path = overlap_artifact.get("event_path")
    replay_event_path = replay.get("event_path")
    if not isinstance(persisted_event_path, list) or len(persisted_event_path) != len(replay_event_path):
        raise ValueError("portfolio_risk requires the complete persisted lifecycle event path")

    def compare_path_rows(persisted: Any, computed: Any, label: str) -> None:
        if not isinstance(persisted, dict) or not isinstance(computed, dict):
            raise ValueError(f"{label} row is malformed")
        persisted_time = _row_time_from_keys(persisted, ("time", "timestamp"), f"{label} persisted time")
        computed_time = _row_time_from_keys(computed, ("time", "timestamp"), f"{label} replay time")
        if persisted_time != computed_time or persisted.get("stage") != computed.get("stage"):
            raise ValueError(f"{label} timestamp/stage disagrees with the risk replay")
        for key in (
            "wallet", "equity", "margin", "maintenance", "open_risk", "drawdown_pct",
            "exposure_pct", "gross_exposure_pct", "maintenance_utilization_pct",
            "cumulative_funding_debit_pct", "open_positions",
        ):
            if key not in persisted or key not in computed:
                raise ValueError(f"{label} missing replayed metric: {key}")
            if key == "open_positions":
                if type(persisted[key]) is not int or persisted[key] != computed[key]:
                    raise ValueError(f"{label} open position count disagrees with the risk replay")
            else:
                _assert_close(persisted[key], computed[key], f"{label} {key}")
        persisted_marks = persisted.get("position_marks")
        computed_marks = computed.get("position_marks")
        if not isinstance(persisted_marks, list) or not isinstance(computed_marks, list) or len(persisted_marks) != len(computed_marks):
            raise ValueError(f"{label} position marks disagree with the risk replay")
        persisted_by_id = {mark.get("trade_id"): mark for mark in persisted_marks if isinstance(mark, dict)}
        computed_by_id = {mark.get("trade_id"): mark for mark in computed_marks if isinstance(mark, dict)}
        if len(persisted_by_id) != len(persisted_marks) or set(persisted_by_id) != set(computed_by_id):
            raise ValueError(f"{label} position mark identities disagree with the risk replay")
        for trade_id, mark in computed_by_id.items():
            submitted = persisted_by_id[trade_id]
            for key in ("symbol", "side"):
                if submitted.get(key) != mark.get(key):
                    raise ValueError(f"{label} position mark {key} disagrees with the risk replay")
            for key in ("quantity", "mark_price"):
                if key not in submitted:
                    raise ValueError(f"{label} position mark lacks {key}")
                _assert_close(submitted[key], mark[key], f"{label} position mark {key}")

    timeline = overlap_artifact.get("timeline") or overlap_artifact.get("path") or overlap_artifact.get("mark_to_market")
    if not isinstance(timeline, list) or len(timeline) != len(replay.get("path", [])):
        raise ValueError("portfolio_risk canonical MTM path is incomplete")
    for index, (submitted, computed) in enumerate(zip(timeline, replay["path"])):
        compare_path_rows(submitted, computed, f"portfolio_risk canonical path[{index}]")
    for index, (submitted, computed) in enumerate(zip(persisted_event_path, replay_event_path)):
        compare_path_rows(submitted, computed, f"portfolio_risk lifecycle path[{index}]")

    for key in (
        "status", "initial_equity", "final_equity", "realized_pnl_usd",
        "max_drawdown_pct", "max_bar_end_drawdown_pct",
    ):
        if key not in overlap_artifact:
            raise ValueError(f"portfolio_risk artifact lacks replay summary: {key}")
        if key == "status":
            if overlap_artifact[key] != replay[key]:
                raise ValueError("portfolio_risk replay status disagrees with persisted artifact")
        else:
            _assert_close(overlap_artifact[key], replay[key], f"portfolio_risk replay {key}")
    for key in ("rejected", "violations"):
        if overlap_artifact.get(key) != replay.get(key):
            raise ValueError(f"portfolio_risk replay {key} disagree with persisted artifact")
    risk_summary = evidence.get("portfolio")
    if not isinstance(risk_summary, dict):
        raise ValueError("portfolio_risk PASS requires recomputed risk summary")
    summary_keys = {
        "max_drawdown_pct": "max_drawdown_pct",
        "max_bar_end_drawdown_pct": "max_bar_end_drawdown_pct",
        "max_margin_pct": "max_margin_pct",
        "max_gross_exposure_pct": "max_gross_exposure_pct",
        "max_maintenance_utilization_pct": "max_maintenance_utilization_pct",
        "max_open_risk_pct": "max_open_risk_pct",
        "max_funding_debit_pct": "max_funding_debit_pct",
    }
    for evidence_key, replay_key in summary_keys.items():
        if not _finite_number(replay.get(replay_key)) or not _finite_number(risk_summary.get(evidence_key)):
            raise ValueError(f"portfolio_risk PASS requires finite replay measurement: {evidence_key}")
        _assert_close(risk_summary[evidence_key], replay[replay_key], f"portfolio_risk {evidence_key}")


def _indexed_artifact(
    collection: Any,
    index: int,
    label: str,
    index_keys: tuple[str, ...],
    total: int,
) -> dict[str, Any] | None:
    """Resolve a list artifact only when its index is explicit and bounded."""

    if not isinstance(collection, list):
        return None
    if len(collection) != total:
        raise ValueError(f"{label} list must contain exactly one artifact per fold")
    item = collection[index]
    ref = item if _declared_artifact(item) else _first_artifact(item, ("artifact", "artifact_ref", "ref"))
    if not _declared_artifact(ref):
        raise ValueError(f"{label} list contains a malformed artifact")
    explicit_index = next((item.get(key) for key in index_keys if isinstance(item, dict) and key in item), None)
    if type(explicit_index) is not int or explicit_index != index:
        raise ValueError(f"{label} list requires explicit enumerated indices")
    return ref


def _validate_performance_gate(
    name: str,
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None = None,
) -> None:
    """Bind performance gates to immutable rows rather than copied metadata."""

    artifact_ref = _performance_artifact_ref(evidence)
    if not _declared_artifact(artifact_ref):
        raise ValueError(f"{name} PASS requires an identity-bound performance artifact")
    artifact_path, payload = _read_structured_artifact(root, artifact_ref, f"{name} performance artifact")
    _check_embedded_identity(payload, evidence, f"{name} performance artifact", required=True)
    source_ref = _first_artifact(
        evidence, ("source_artifact", "source_input_artifact", "input_artifact", "ledger_artifact", "data_artifact")
    )
    if not _declared_artifact(source_ref):
        raise ValueError(f"{name} PASS requires a hashed source input artifact")
    source_path = reference(root, source_ref)
    if source_path == artifact_path:
        raise ValueError(f"{name} source input artifact must be distinct from its measurement artifact")
    if name == "minimum_closed_trades":
        rows = _performance_rows(payload, name)
        if context is not None:
            _validate_performance_binding(name, evidence, payload, rows, root, context, artifact_path)
        count = len(rows)
        if evidence.get("trade_count") != count:
            raise ValueError("minimum_closed_trades evidence count disagrees with persisted rows")
        if type(evidence.get("required")) is not int or evidence["required"] < CANONICAL_PERFORMANCE_THRESHOLDS[name]:
            raise ValueError("minimum_closed_trades PASS requires the canonical threshold of at least 80")
        if count < evidence["required"]:
            raise ValueError("minimum_closed_trades PASS measured count is below the declared threshold")
        expected = payload.get("trade_count", payload.get("closed_trade_count"))
        if expected is not None and (type(expected) is not int or expected != count):
            raise ValueError("minimum_closed_trades artifact count disagrees with persisted rows")
        return
    if name == "max_drawdown":
        timeline = payload.get("timeline") or payload.get("mark_to_market") or payload.get("path")
        if timeline is None:
            raise ValueError("max_drawdown PASS requires a persisted mark-to-market timeline")
        points = _timeline_from_value(timeline, "max_drawdown performance timeline")
        if context is not None:
            source_prices = _validate_mark_to_market_binding(payload, root, context, points)
            _validate_drawdown_reconstruction(payload, root, context, points, source_prices)
        _, max_drawdown = _equity_summary(points, "max_drawdown performance timeline")
        _assert_close(evidence.get("max_drawdown_bps"), max_drawdown, "max_drawdown bps")
        threshold = evidence.get("threshold_bps")
        if not _finite_number(threshold) or float(threshold) < 0.0:
            raise ValueError("max_drawdown PASS requires a non-negative finite threshold")
        if max_drawdown > float(threshold) + 1e-6:
            raise ValueError("max_drawdown PASS measured drawdown exceeds the declared threshold")
        if "max_drawdown_bps" in payload:
            _assert_close(payload["max_drawdown_bps"], max_drawdown, "max_drawdown persisted bps")
        return
    rows = _performance_rows(payload, name)
    if context is not None:
        _validate_performance_binding(name, evidence, payload, rows, root, context, artifact_path)
    count, net_bps, profit_factor, max_drawdown = _performance_summary(rows, name)

    if name == "full_pf":
        if not _finite_number(evidence.get("profit_factor")) or not math.isfinite(profit_factor):
            raise ValueError("full_pf PASS requires a finite persisted profit factor")
        if not _finite_number(evidence.get("threshold")) or evidence["threshold"] < CANONICAL_PERFORMANCE_THRESHOLDS[name]:
            raise ValueError("full_pf PASS requires the canonical threshold of at least 1.20")
        if profit_factor + 1e-12 < float(evidence["threshold"]):
            raise ValueError("full_pf PASS measured profit factor is below the declared threshold")
        _assert_close(evidence["profit_factor"], profit_factor, "full_pf profit factor")
        if "profit_factor" in payload:
            _assert_close(payload["profit_factor"], profit_factor, "full_pf persisted profit factor")
    elif name in {"recent_positive", "holdout_positive", "stress_positive"}:
        if name == "stress_positive":
            stress_model = _stress_model(evidence, payload, name)
            for index, row in enumerate(rows):
                expected_stressed = _expected_stressed_measurement(
                    row, stress_model, f"{name} performance row[{index}]"
                )
                if not math.isclose(
                    _row_measurement(row, f"{name} performance row[{index}]"),
                    expected_stressed,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                ):
                    raise ValueError(f"{name} performance row is not the declared stressed net")
        if evidence.get("trade_count") != count:
            raise ValueError(f"{name} evidence count disagrees with persisted rows")
        _assert_close(evidence.get("net_bps"), net_bps, f"{name} net bps")
        if net_bps <= 0.0:
            raise ValueError(f"{name} PASS measured net bps is not positive")
        for key in ("net_bps", "net_return_bps", "total_pnl_bps"):
            if key in payload:
                _assert_close(payload[key], net_bps, f"{name} persisted net bps")
    declared_count = payload.get("trade_count", payload.get("closed_trade_count"))
    if declared_count is not None and type(declared_count) is not int:
        raise ValueError(f"{name} performance artifact contains an invalid trade count")


def _assert_non_overlapping_lifecycle(
    rows: list[Any], label: str, *, bar_seconds: int
) -> None:
    """Recompute lifecycle occupancy from candle-open-labelled fills.

    A close labelled with the same candle-open timestamp as entry still occupies
    that candle; its exclusive boundary is the next bar, not the label itself.
    """

    if type(bar_seconds) is not int or bar_seconds <= 0:
        raise ValueError(f"{label} requires a positive registered bar interval")
    by_symbol: dict[str, list[tuple[datetime, datetime]]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{index}] must be a persisted trade object")
        symbol = row.get("symbol", row.get("asset"))
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(f"{label}[{index}] requires a symbol for lifecycle validation")
        entry = _row_time_from_keys(
            row, ("actual_entry_time", "entry_time", "execution_time"), f"{label}[{index}] entry"
        )
        exit_time = _row_time_from_keys(
            row, ("actual_exit_time", "exit_time", "close_time"), f"{label}[{index}] exit"
        )
        if exit_time < entry:
            raise ValueError(f"{label}[{index}] has an invalid lifecycle interval")
        occupied_until = exit_time + timedelta(seconds=bar_seconds)
        by_symbol.setdefault(symbol.strip().upper(), []).append((entry, occupied_until))
    for symbol, intervals in by_symbol.items():
        intervals.sort()
        if any(previous_exit > entry for (_, previous_exit), (entry, _) in zip(intervals, intervals[1:])):
            raise ValueError(f"{label} violates first-signal-wins non-overlap for {symbol}")


_SELECTED_RAW_CONTROL_REPLAY_FIELDS = frozenset({
    "artifact_kind",
    "schema_version",
    "experiment_id",
    "candidate_id",
    "candidate_version",
    "strategy_identity_hash",
    "registration_hash",
    "plan_contract_hash",
    "selected_trial_id",
    "selected_receipt_hash",
    "selected_result_sha256",
    "selected_execution_sha256",
    "engine_input_hash",
    "decision_count",
    "trial_seed",
    "source_window_id",
    "implementation_artifact",
    "frames_serializer_artifact",
    "raw_control_payload",
})

_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD = "selected_raw_control_successor_artifact"
_SELECTED_RAW_CONTROL_SUCCESSOR_FIELDS = frozenset({
    "artifact_kind",
    "schema_version",
    "source_report_artifact",
    "source_report_hash",
    "raw_control_replay_artifact",
    "registration",
    "registration_hash",
    "strategy_identity_hash",
    "winner_provenance",
})

_SELECTED_WALK_FORWARD_REPLAY_FIELD = "selected_trial_walk_forward_replay_artifact"
_SELECTED_WALK_FORWARD_MANIFEST_FIELDS = frozenset({
    "artifact_kind",
    "schema_version",
    "status",
    "validation_status",
    "reason",
    "experiment_id",
    "candidate_id",
    "candidate_version",
    "strategy_identity_hash",
    "registration_hash",
    "selected_trial_id",
    "selected_receipt_hash",
    "selected_result_sha256",
    "fold_schedule_sha256",
    "registration_artifact",
    "report_sha256",
    "source_replay_artifact",
    "source_replay_sha256",
    "folds",
})


def _verified_registered_module(root: Path, plan: dict, relative: str, module_name: str):
    """Load a module only when its on-disk bytes equal its unique plan pin."""
    import importlib

    inputs = plan.get("inputs")
    matches = [
        item for item in inputs
        if isinstance(item, dict)
        and item.get("role") == "code"
        and _registered_path_key(item.get("path")) == _registered_path_key(relative)
    ] if isinstance(inputs, list) else []
    if len(matches) != 1:
        raise ValueError(f"raw-control replay requires one registered code artifact: {relative}")
    ref = matches[0]
    _, source = _read_verified_bytes(root, ref, f"registered raw-control code {relative}")
    module = importlib.import_module(module_name)
    module_path = Path(getattr(module, "__file__", "")).resolve(strict=True)
    try:
        loaded_source = module_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"registered raw-control code could not be read: {relative}") from exc
    if loaded_source != source or hashlib.sha256(source).hexdigest() != ref.get("sha256"):
        raise ValueError(f"loaded raw-control code differs from the registered hash: {relative}")
    return module


def _selected_raw_control_replay(
    evidence: dict[str, Any], root: Path, context: dict[str, Any],
    *, require_research_more: bool = True,
) -> dict[str, Any]:
    """Verify and recompute the selected trial's one registered raw replay."""
    selected = context.get("v2_selected_context")
    plan = context.get("plan")
    if not isinstance(selected, dict) or not isinstance(plan, dict):
        raise ValueError("raw-control PASS requires v2 selected-trial provenance")
    contract = plan.get("raw_control_replay")
    if not isinstance(contract, dict):
        raise ValueError("raw-control PASS requires the registered raw_control_replay contract")
    artifact_ref = evidence.get("raw_control_replay_artifact")
    if not isinstance(artifact_ref, dict) or set(artifact_ref) != {"path", "sha256"}:
        raise ValueError("raw-control PASS requires raw_control_replay_artifact")
    cache = selected.get("raw_control_cache")
    if not isinstance(cache, dict):
        raise ValueError("v2 selected-trial raw-control cache is malformed")
    cache_key = artifact_ref.get("sha256")
    if isinstance(cache_key, str) and cache_key in cache:
        return cache[cache_key]

    wrapper = _read_verified_json(root, artifact_ref)
    if not isinstance(wrapper, dict) or set(wrapper) != _SELECTED_RAW_CONTROL_REPLAY_FIELDS:
        raise ValueError("selected raw-control replay artifact has an unsupported field set")
    identity = plan.get("strategy_identity")
    receipt = selected.get("selected_receipt")
    result = selected.get("selected_result")
    result_ref = selected.get("selected_result_ref")
    execution_ref = selected.get("selected_execution_ref")
    execution_artifacts = result.get("execution_artifacts") if isinstance(result, dict) else None
    if (
        not isinstance(identity, dict)
        or not isinstance(receipt, dict)
        or not isinstance(result, dict)
        or not isinstance(result_ref, dict)
        or not isinstance(execution_ref, dict)
        or not isinstance(execution_artifacts, dict)
        or set(execution_artifacts) != {
            "execution",
            "decision_trace",
            "ledger",
            "engine_frames_snapshot",
            "portfolio_diagnostic",
        }
    ):
        raise ValueError("selected trial has no complete registered execution and frame snapshot")
    _validate_registered_portfolio_diagnostic(root, result, receipt, plan)
    snapshot_ref = execution_artifacts.get("engine_frames_snapshot")
    if not isinstance(snapshot_ref, dict) or set(snapshot_ref) != {"path", "sha256"}:
        raise ValueError("selected execution has no registered engine_frames_snapshot")
    execution_ref_from_result = execution_artifacts.get("execution")
    if execution_ref_from_result != execution_ref:
        raise ValueError("selected execution reference differs from its result artifact")
    execution = _read_verified_json(root, execution_ref)
    expected_inputs = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan.get("inputs", []) if isinstance(item, dict)),
        key=lambda item: (item["path"], item["sha256"]),
    )
    identity_fields = {
        "experiment_id": plan.get("experiment_id"),
        "trial_id": selected.get("selected_trial_id"),
        "receipt_hash": selected.get("selected_receipt_hash"),
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity.get("identity_hash"),
    }
    if (
        (require_research_more and result.get("status") != "RESEARCH_MORE")
        or result.get("status") not in {"PASS", "FAIL", "RESEARCH_MORE"}
        or receipt.get("trial_id") != selected.get("selected_trial_id")
        or receipt.get("receipt_hash") != selected.get("selected_receipt_hash")
        or result_ref.get("sha256") != selected.get("selected_result_sha256")
        or execution_ref.get("sha256") != selected.get("selected_execution_sha256")
        or execution.get("execution_hash")
        != digest({key: value for key, value in execution.items() if key != "execution_hash"})
        or any(execution.get(key) != value for key, value in identity_fields.items())
        or execution.get("input_artifacts") != expected_inputs
        or execution.get("decision_trace_artifact") != execution_artifacts.get("decision_trace")
        or execution.get("ledger_artifact") != execution_artifacts.get("ledger")
        or execution.get("engine_frames_snapshot_artifact") != snapshot_ref
    ):
        raise ValueError("selected raw-control replay execution binding is stale or mismatched")

    wrapper_bindings = {
        "artifact_kind": "registered_selected_trial_raw_control_replay",
        "schema_version": "selected_trial_raw_control_replay_v1",
        "experiment_id": plan.get("experiment_id"),
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity.get("identity_hash"),
        "registration_hash": selected.get("registration_hash"),
        "selected_trial_id": selected.get("selected_trial_id"),
        "selected_receipt_hash": selected.get("selected_receipt_hash"),
        "selected_result_sha256": selected.get("selected_result_sha256"),
        "selected_execution_sha256": selected.get("selected_execution_sha256"),
        "engine_input_hash": execution.get("engine_input_hash"),
        "decision_count": execution.get("decision_count"),
        "source_window_id": contract.get("source_window_id"),
        "implementation_artifact": contract.get("implementation_artifact"),
        "frames_serializer_artifact": contract.get("frames_serializer_artifact"),
    }
    if any(wrapper.get(key) != value for key, value in wrapper_bindings.items()):
        raise ValueError("selected raw-control replay wrapper does not match the selected execution and plan")
    trial_specs = _trial_specs_by_id(plan)
    selected_spec = trial_specs.get(selected.get("selected_trial_id")) if trial_specs else None
    if (
        not isinstance(selected_spec, dict)
        or type(selected_spec.get("seed")) is not int
        or wrapper.get("trial_seed") != selected_spec.get("seed")
        or type(wrapper.get("decision_count")) is not int
        or wrapper["decision_count"] <= 0
    ):
        raise ValueError("selected raw-control replay trial seed or decision count is invalid")

    execution_kind = execution.get("artifact_kind")
    if execution_kind == "registered_long_execution":
        if not _is_registered_long_execution_plan(plan):
            raise ValueError("selected LONG raw-control replay has no registered adapter identity")
        adapter = _verified_registered_module(
            root, plan, "analysis/strategy_factory/registered_long_execution.py",
            "analysis.strategy_factory.registered_long_execution",
        )
        expected_contract, engine_config = adapter._execution_contract(plan, selected_spec)
        expected_schema = adapter.LONG_REGISTERED_EXECUTION_VERSION
    elif execution_kind == "registered_short_execution":
        if not _is_registered_short_execution_plan(plan):
            raise ValueError("selected SHORT raw-control replay has no registered adapter identity")
        adapter = _verified_registered_module(
            root, plan, "analysis/strategy_factory/registered_short_execution.py",
            "analysis.strategy_factory.registered_short_execution",
        )
        expected_contract, engine_config = adapter._execution_contract(plan, selected_spec)
        expected_schema = adapter.SHORT_REGISTERED_EXECUTION_VERSION
    else:
        raise ValueError("selected raw-control replay requires a registered LONG or SHORT execution")
    if (
        execution.get("schema_version") != expected_schema
        or execution.get("execution_version", expected_schema) != expected_schema
        or execution.get("execution_contract") != expected_contract
    ):
        raise ValueError("selected raw-control execution contract differs from its registered trial")

    helper = _verified_registered_module(
        root, plan, "analysis/strategy_factory/registered_control_replay.py",
        "analysis.strategy_factory.registered_control_replay",
    )
    codec = _verified_registered_module(
        root, plan, "analysis/strategy_factory/registered_control_frames.py",
        "analysis.strategy_factory.registered_control_frames",
    )
    engine = _verified_registered_module(
        root, plan, "analysis/strategy_factory/backtrader_reference_strategy.py",
        "analysis.strategy_factory.backtrader_reference_strategy",
    )
    _, snapshot_bytes = _read_verified_bytes(root, snapshot_ref, "selected engine_frames_snapshot")
    frames = codec.deserialize_engine_frames(snapshot_bytes)
    engine_input_hash = engine.hash_engine_inputs(frames)
    decision_count = sum(len(frame) for frame in frames.values())
    if (
        engine_input_hash != execution.get("engine_input_hash")
        or engine_input_hash != wrapper.get("engine_input_hash")
        or decision_count != execution.get("decision_count")
        or decision_count != wrapper.get("decision_count")
    ):
        raise ValueError("selected engine frame snapshot does not match its execution hash/count")

    plan_contract_hash = helper._canonical_hash(contract)
    if wrapper.get("plan_contract_hash") != plan_contract_hash:
        raise ValueError("selected raw-control replay plan hash differs from its registered contract")
    setup_counts = helper.available_setup_counts_by_symbol(frames)
    _eligible_indices, eligible_counts = helper._eligible_clock(frames, engine_config)
    recomputed_payload = helper.replay_registered_controls(
        frames,
        engine_config,
        contract["seed"],
        contract["extra_latency_bars"],
        contract["random_runs"],
    )
    persisted_payload = wrapper.get("raw_control_payload")
    if (
        not isinstance(persisted_payload, dict)
        or digest(recomputed_payload) != digest(persisted_payload)
    ):
        raise ValueError("selected raw-control payload differs from deterministic frame replay")
    validated_payload = dict(persisted_payload)
    validated_payload.update({
        "source_window_id": wrapper["source_window_id"],
        "plan_contract_hash": wrapper["plan_contract_hash"],
        "implementation_artifact": wrapper["implementation_artifact"],
        "frames_serializer_artifact": wrapper["frames_serializer_artifact"],
        "trial_seed": wrapper["trial_seed"],
    })
    helper.validate_control_replay_payload(
        validated_payload,
        contract,
        expected_engine_config=engine_config,
        actual_engine_input_hash=engine_input_hash,
        decision_count=decision_count,
        setup_counts_by_symbol=setup_counts,
        trusted_eligible_bar_counts_by_symbol=eligible_counts,
        trial_seed=selected_spec["seed"],
        plan_contract_hash=plan_contract_hash,
    )
    base_trades = recomputed_payload["base"]["result"]["trades"]
    base_count, base_net = _raw_control_trades_summary(base_trades, "raw-control base trades")
    random_nets = []
    random_counts = []
    for run_index, run in enumerate(recomputed_payload["random_runs"]):
        count, net = _raw_control_trades_summary(
            run["result"]["trades"], f"raw-control random run {run_index} trades"
        )
        random_counts.append(count)
        random_nets.append(net)
    p90_net = _quantile(random_nets, 0.90, "raw-control random net returns")
    shifted_count, shifted_net = _raw_control_trades_summary(
        recomputed_payload["shifted_entry"]["result"]["trades"],
        "raw-control shifted-entry trades",
    )
    computed = {
        "artifact_sha256": cache_key,
        "contract": contract,
        "payload": recomputed_payload,
        "setup_count": sum(setup_counts.values()),
        "base_trade_count": base_count,
        "base_net_bps": base_net,
        "shifted_trade_count": shifted_count,
        "shifted_net_bps": shifted_net,
        "random_trade_counts": random_counts,
        "random_net_bps": random_nets,
        "random_p90_bps": p90_net,
    }
    if isinstance(cache_key, str):
        cache[cache_key] = computed
    return computed


def _validate_selected_raw_control_successor(
    report: dict[str, Any],
    root: Path,
    *,
    plan: dict[str, Any],
    registration_value: dict[str, Any],
    selected_context: dict[str, Any] | None,
) -> None:
    """Validate a successor report's immutable source and recomputed replay."""
    if not isinstance(selected_context, dict):
        raise ValueError("selected raw-control successor requires a train-only winner")
    evidence_ref = report.get(_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD)
    if not isinstance(evidence_ref, dict) or set(evidence_ref) != {"path", "sha256"}:
        raise ValueError("selected raw-control successor requires its evidence artifact reference")
    evidence = _read_verified_json(root, evidence_ref)
    if (
        not isinstance(evidence, dict)
        or set(evidence) != _SELECTED_RAW_CONTROL_SUCCESSOR_FIELDS
        or evidence.get("artifact_kind") != "selected_trial_raw_control_successor_evidence"
        or evidence.get("schema_version") != "selected_trial_raw_control_successor_v1"
    ):
        raise ValueError("selected raw-control successor evidence has an unsupported contract")

    source_ref = evidence.get("source_report_artifact")
    replay_ref = evidence.get("raw_control_replay_artifact")
    if (
        not isinstance(source_ref, dict) or set(source_ref) != {"path", "sha256"}
        or not isinstance(replay_ref, dict) or set(replay_ref) != {"path", "sha256"}
    ):
        raise ValueError("selected raw-control successor must pin its source report and replay")
    source_path, source_bytes = _read_verified_bytes(root, source_ref, "successor source report")
    source_report = _parse_json_bytes(source_bytes, "successor source report")
    if not isinstance(source_report, dict):
        raise ValueError("selected raw-control successor source report must be an object")
    if _SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in source_report:
        raise ValueError("selected raw-control successor must refer to a first v2 report")
    source_hash = digest(source_report)
    if evidence.get("source_report_hash") != source_hash:
        raise ValueError("selected raw-control successor source report hash mismatch")
    if (
        source_report.get("schema_version") != "research_report_v2"
        or source_report.get("registration") != report.get("registration")
    ):
        raise ValueError("selected raw-control successor source report identity mismatch")

    detached_successor = dict(report)
    detached_successor.pop(_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD)
    if detached_successor != source_report:
        raise ValueError("selected raw-control successor changed fields beyond its evidence reference")
    source_validation = _validate_report_v2(source_report, root)
    if source_validation.get("report_hash") != source_hash:
        raise ValueError("selected raw-control successor source report did not revalidate")

    identity = plan.get("strategy_identity")
    expected_winner = {
        "selected_trial_id": selected_context.get("selected_trial_id"),
        "selected_receipt_hash": selected_context.get("selected_receipt_hash"),
        "selected_result_sha256": selected_context.get("selected_result_sha256"),
    }
    if (
        source_report.get("selected_trial_id") != expected_winner["selected_trial_id"]
        or evidence.get("registration") != report.get("registration")
        or evidence.get("registration_hash") != registration_value.get("registration_hash")
        or evidence.get("strategy_identity_hash") != (identity or {}).get("identity_hash")
        or evidence.get("winner_provenance") != expected_winner
    ):
        raise ValueError("selected raw-control successor winner or registration provenance mismatch")

    expected_directory = (
        Path("analysis/research_protocol/selected_raw_control_successors_v1")
        / str(plan.get("experiment_id"))
        / str(source_ref["sha256"])
        / str(replay_ref["sha256"])
    )
    if evidence_ref.get("path") != (expected_directory / "successor_evidence.json").as_posix():
        raise ValueError("selected raw-control successor evidence is not at its deterministic path")

    # The manifest is only a reference envelope. Independently reopen the
    # pinned frame snapshot and recompute the replay before accepting it.
    _selected_raw_control_replay(
        {"raw_control_replay_artifact": replay_ref},
        root,
        {"plan": plan, "v2_selected_context": selected_context},
        require_research_more=False,
    )


def _raw_control_trades_summary(trades: Any, label: str) -> tuple[int, float]:
    if not isinstance(trades, list):
        raise ValueError(f"{label} must be a persisted trade list")
    values = []
    for index, trade in enumerate(trades):
        if not isinstance(trade, dict) or not _finite_number(trade.get("net_return_bps")):
            raise ValueError(f"{label}[{index}] requires finite net_return_bps")
        values.append(float(trade["net_return_bps"]))
    return len(values), math.fsum(values)


def _validate_v2_raw_control_gate(
    name: str,
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None,
) -> None:
    _require_evidence_identity(evidence, f"{name} PASS")
    if not isinstance(context, dict):
        raise ValueError(f"{name} PASS requires v2 selected-trial context")
    replay = _selected_raw_control_replay(evidence, root, context)
    contract = replay["contract"]
    if name == "random_p90_beaten":
        if type(evidence.get("runs")) is not int or evidence["runs"] != contract["random_runs"]:
            raise ValueError("random_p90_beaten runs must equal the registered raw-control contract")
        if type(evidence.get("seed")) is not int or evidence["seed"] != contract["seed"]:
            raise ValueError("random_p90_beaten seed must equal the registered raw-control contract")
        if evidence.get("lifecycle") != "first_signal_wins_non_overlapping":
            raise ValueError("random_p90_beaten PASS requires the production lifecycle")
        expected_count = replay["setup_count"]
        for key in ("real_event_count", "random_event_count"):
            if type(evidence.get(key)) is not int or evidence[key] != expected_count or expected_count <= 0:
                raise ValueError("random_p90_beaten event counts must equal setup counts in the verified frame snapshot")
        if not _finite_number(evidence.get("actual_net_bps")) or not _finite_number(evidence.get("p90_net_bps")):
            raise ValueError("random_p90_beaten PASS requires finite actual and p90 returns")
        _assert_close(evidence["actual_net_bps"], replay["base_net_bps"], "random_p90_beaten recomputed actual net")
        _assert_close(evidence["p90_net_bps"], replay["random_p90_bps"], "random_p90_beaten recomputed p90")
        if replay["base_net_bps"] <= replay["random_p90_bps"]:
            raise ValueError("random_p90_beaten PASS does not strictly beat the recomputed p90 null")
        return

    scenarios = evidence.get("scenarios")
    required = evidence.get("required_scenarios")
    expected_scenarios = {"base", "shifted_entry"}
    if (
        not isinstance(scenarios, dict)
        or set(scenarios) != expected_scenarios
        or not isinstance(required, list)
        or len(required) != len(expected_scenarios)
        or set(required) != expected_scenarios
    ):
        raise ValueError("timing_controls PASS requires exact base and shifted_entry summaries")
    summaries = {
        "base": (replay["base_trade_count"], replay["base_net_bps"], replay["payload"]["base"]["engine_config"]["delay"]),
        "shifted_entry": (
            replay["shifted_trade_count"],
            replay["shifted_net_bps"],
            replay["payload"]["shifted_entry"]["engine_config"]["delay"],
        ),
    }
    for scenario_id, (trade_count, net_bps, latency_bars) in summaries.items():
        summary = scenarios[scenario_id]
        if not isinstance(summary, dict):
            raise ValueError(f"timing_controls {scenario_id} summary must be an object")
        if any(key in summary for key in (
            "rows", "trades", "trade_rows", "closed_trades", "events", "artifact",
            "scenario_artifact", "rows_artifact", "result_artifact",
        )):
            raise ValueError("timing_controls cannot use caller-claimed scenario rows or artifacts")
        if type(summary.get("trade_count")) is not int or summary["trade_count"] != trade_count:
            raise ValueError(f"timing_controls {scenario_id} trade count disagrees with raw replay")
        _assert_close(summary.get("net_bps"), net_bps, f"timing_controls {scenario_id} net bps")
        if type(summary.get("latency_bars")) is not int or summary["latency_bars"] != latency_bars:
            raise ValueError(f"timing_controls {scenario_id} latency disagrees with raw replay")
        if type(summary.get("non_comparable_count")) is not int or summary["non_comparable_count"] != 0:
            raise ValueError(f"timing_controls {scenario_id} must be fully comparable")
        for key in ("net_return_bps", "pnl_bps"):
            if key in summary:
                _assert_close(summary[key], net_bps, f"timing_controls {scenario_id} {key}")
    if replay["base_net_bps"] <= replay["shifted_net_bps"]:
        raise ValueError("timing_controls base net must strictly exceed shifted-entry net")
    if replay["base_net_bps"] <= replay["random_p90_bps"]:
        raise ValueError("timing_controls base net must strictly exceed the recomputed random p90")


def _validate_random_artifact(
    evidence: dict[str, Any],
    root: Path,
    runs: int,
    seed: int,
    context: dict[str, Any] | None = None,
) -> None:
    """Recompute the real/null comparison from one identity-bound artifact."""

    artifact_ref = _first_artifact(
        evidence,
        (
            "random_artifact",
            "null_artifact",
            "random_results_artifact",
            "results_artifact",
            "source_artifact",
            "artifact",
            "source",
        ),
    )
    if artifact_ref is None:
        artifacts = evidence.get("artifacts")
        if isinstance(artifacts, dict):
            artifact_ref = _first_artifact(artifacts, ("random", "null", "results", "source"))
    if not _declared_artifact(artifact_ref):
        raise ValueError("random_p90_beaten PASS requires identity-bound persisted null artifact")
    payload = _identity_artifact(root, artifact_ref, evidence, "random_p90_beaten null artifact")
    registered_ledger_ref = context.get("registered_ledger_ref") if isinstance(context, dict) else None
    if isinstance(context, dict):
        if not _declared_artifact(registered_ledger_ref):
            raise ValueError("random_p90_beaten PASS requires the registered report ledger")
        # The aggregate/null artifact is not allowed to smuggle in its own
        # real sample.  The actual sample must explicitly point at the same
        # immutable ledger used by the report-level gate.
        actual_source_ref = _first_artifact(
            payload,
            (
                "actual_source_artifact",
                "real_source_artifact",
                "source_ledger_artifact",
                "registered_ledger_artifact",
            ),
        )
        if not _declared_artifact(actual_source_ref) or not _artifact_ref_equal(
            root, actual_source_ref, registered_ledger_ref
        ):
            raise ValueError("random_p90_beaten actual sample is not the registered report ledger")
        registered_rows = _ledger_rows(root, registered_ledger_ref, "random_p90_beaten registered ledger")
    else:
        registered_rows = None
    for key, expected in (("runs", runs), ("seed", seed), ("lifecycle", "first_signal_wins_non_overlapping")):
        if payload.get(key) != expected:
            raise ValueError(f"random_p90_beaten null artifact disagrees with {key}")
    for key in ("real_event_count", "random_event_count"):
        if type(payload.get(key)) is not int or payload[key] <= 0:
            raise ValueError(f"random_p90_beaten null artifact requires typed {key}")
        if payload[key] != evidence.get(key):
            raise ValueError(f"random_p90_beaten null artifact disagrees with {key}")
    if payload["real_event_count"] != payload["random_event_count"]:
        raise ValueError("random_p90_beaten null artifact has unequal real/random event counts")

    actual_rows: list[Any] | None = None
    for key in ("actual_rows", "real_rows", "actual_trades", "real_trades"):
        if key in payload:
            if not isinstance(payload[key], list):
                raise ValueError("random_p90_beaten null artifact requires persisted actual rows")
            actual_rows = payload[key]
            break
    if actual_rows is None:
        raise ValueError("random_p90_beaten PASS requires persisted actual rows")
    if registered_rows is not None:
        if len(actual_rows) != len(registered_rows):
            raise ValueError("random_p90_beaten actual rows disagree with the registered ledger")

        def event_key(row: Any, label: str) -> str:
            if not isinstance(row, dict):
                raise ValueError(f"{label} requires a typed persisted row")
            for key in EVENT_ID_KEYS:
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    return "id:" + value.strip()
                if type(value) is int and value >= 0:
                    return "id:" + str(value)
            symbol = row.get("symbol", row.get("asset"))
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError(f"{label} requires a symbol or trade identity")
            return "event:" + symbol.strip().upper() + "|" + _row_time(row, label).isoformat()

        actual_by_key = {
            event_key(row, f"random_p90_beaten actual rows[{index}]"): row
            for index, row in enumerate(actual_rows)
        }
        registered_by_key = {
            event_key(row, f"random_p90_beaten registered ledger[{index}]"): row
            for index, row in enumerate(registered_rows)
        }
        if len(actual_by_key) != len(actual_rows) or len(registered_by_key) != len(registered_rows):
            raise ValueError("random_p90_beaten actual sample contains duplicate event identities")
        if set(actual_by_key) != set(registered_by_key):
            raise ValueError("random_p90_beaten actual sample identities disagree with the registered ledger")
        for key, actual_row in actual_by_key.items():
            registered_row = registered_by_key[key]
            _assert_close(
                _row_measurement(actual_row, f"random_p90_beaten actual row {key}"),
                _row_measurement(registered_row, f"random_p90_beaten registered row {key}"),
                f"random_p90_beaten actual row {key}",
            )
            actual_symbol = actual_row.get("symbol", actual_row.get("asset"))
            registered_symbol = registered_row.get("symbol", registered_row.get("asset"))
            if (
                not isinstance(actual_symbol, str)
                or not isinstance(registered_symbol, str)
                or actual_symbol.strip().upper() != registered_symbol.strip().upper()
            ):
                raise ValueError("random_p90_beaten actual sample symbol disagrees with the registered ledger")
            for label, aliases in (
                ("entry", ("actual_entry_time", "entry_time", "execution_time")),
                ("exit", ("actual_exit_time", "exit_time", "close_time")),
            ):
                actual_time = _row_time_from_keys(
                    actual_row, aliases, f"random_p90_beaten actual row {key} {label}"
                )
                registered_time = _row_time_from_keys(
                    registered_row, aliases, f"random_p90_beaten registered row {key} {label}"
                )
                if actual_time != registered_time:
                    raise ValueError("random_p90_beaten actual sample execution timestamps disagree with the registered ledger")
        plan = context.get("plan")
        if not isinstance(plan, dict):
            raise ValueError("random_p90_beaten PASS requires the registered plan")
        lifecycle_bar_seconds = _plan_bar_seconds(plan, "random_p90_beaten")
        if registered_rows is not None:
            _assert_non_overlapping_lifecycle(
                registered_rows,
                "random_p90_beaten registered ledger",
                bar_seconds=lifecycle_bar_seconds,
            )
        universe_ref = _first_artifact(
            payload, ("random_universe_artifact", "source_universe_artifact", "universe_artifact")
        )
        if not _declared_artifact(universe_ref):
            raise ValueError("random_p90_beaten PASS requires a hashed random universe artifact")
        plan_inputs = plan.get("inputs")
        if not isinstance(plan_inputs, list) or not any(
            _declared_artifact(item) and _artifact_ref_equal(root, item, universe_ref)
            for item in plan_inputs
        ):
            raise ValueError("random_p90_beaten universe is not a registered plan input")
        _, universe_rows = _read_tabular_artifact(root, universe_ref, "random_p90_beaten random universe")
        if not universe_rows:
            raise ValueError("random_p90_beaten random universe is empty")
        if type(payload.get("random_universe_count")) is not int or payload["random_universe_count"] != len(universe_rows):
            raise ValueError("random_p90_beaten random universe count disagrees with persisted rows")
        universe_ids: list[str] = []
        universe_values: list[float] = []
        for index, row in enumerate(universe_rows):
            if not isinstance(row, dict):
                raise ValueError(f"random_p90_beaten random universe row[{index}] is malformed")
            event_id = next(
                (
                    "id:" + str(row[key]).strip()
                    for key in EVENT_ID_KEYS
                    if isinstance(row.get(key), (str, int)) and not isinstance(row.get(key), bool) and str(row[key]).strip()
                ),
                None,
            )
            if event_id is None:
                symbol = row.get("symbol", row.get("asset"))
                if not isinstance(symbol, str) or not symbol.strip():
                    raise ValueError(f"random_p90_beaten random universe row[{index}] requires an event identity")
                event_id = "event:" + symbol.strip().upper() + "|" + _row_time(row, f"random_p90_beaten random universe row[{index}]").isoformat()
            if event_id in universe_ids:
                raise ValueError("random_p90_beaten random universe contains duplicate event identities")
            universe_ids.append(event_id)
            universe_values.append(_row_measurement(row, f"random_p90_beaten random universe row[{index}]"))
        if payload.get("randomization_method") != "python_random_sample_without_replacement_v1":
            raise ValueError("random_p90_beaten requires the registered seeded sampling method")
        rng = random.Random(seed)
        expected_indices: list[list[int]] = []
        sample_count = payload["random_event_count"]
        if sample_count > len(universe_rows):
            raise ValueError("random_p90_beaten random event count exceeds the random universe")
        for _ in range(runs):
            expected_indices.append(rng.sample(range(len(universe_rows)), sample_count))
    else:
        universe_ids = []
        universe_values = []
        expected_indices = []
    actual_count, actual_net = _rows_summary(actual_rows, "random_p90_beaten actual rows")
    if actual_count != payload["real_event_count"]:
        raise ValueError("random_p90_beaten actual rows disagree with real event count")
    if "actual_net_bps" in payload:
        _assert_close(payload["actual_net_bps"], actual_net, "random_p90_beaten persisted actual net")

    random_values: list[float] | None = None
    random_results: list[Any] | None = None
    for key in ("random_results", "random_rows", "runs_data"):
        value = payload.get(key)
        if isinstance(value, list):
            random_results = value
            break
    if random_results is None:
        raise ValueError("random_p90_beaten PASS requires structured per-run null results")
    if len(random_results) != runs:
        raise ValueError("random_p90_beaten PASS requires one persisted null result per run")
    random_values = []
    run_ids: set[str] = set()
    for index, item in enumerate(random_results):
        if not isinstance(item, dict):
            raise ValueError("random_p90_beaten null results require per-run objects")
        if isinstance(context, dict):
            if item.get("run_index") != index:
                raise ValueError("random_p90_beaten null results require explicit run indices")
            sampled = item.get("sampled_source_indices")
            if sampled != expected_indices[index]:
                raise ValueError("random_p90_beaten sampled source indices cannot be reproduced from the registered seed")
            if item.get("sampled_source_ids") != [universe_ids[source_index] for source_index in sampled]:
                raise ValueError("random_p90_beaten sampled source identities disagree with the sampled indices")
            _assert_non_overlapping_lifecycle(
                [universe_rows[source_index] for source_index in sampled],
                f"random_p90_beaten null run {index} sampled lifecycle",
                bar_seconds=lifecycle_bar_seconds,
            )
            expected_random_net = math.fsum(universe_values[source_index] for source_index in sampled)
            _assert_close(item.get("net_bps"), expected_random_net, f"random_p90_beaten null run {index} net")
        run_id = item.get("run_id", item.get("replicate_id"))
        if isinstance(run_id, bool) or not isinstance(run_id, (int, str)) or not str(run_id).strip():
            raise ValueError("random_p90_beaten null results require a typed unique run_id")
        normalized_run_id = str(run_id)
        if normalized_run_id in run_ids:
            raise ValueError("random_p90_beaten null results require unique run_id values")
        run_ids.add(normalized_run_id)
        if item.get("lifecycle") != payload["lifecycle"]:
            raise ValueError("random_p90_beaten null result lifecycle mismatch")
        event_count = item.get("event_count", item.get("random_event_count"))
        if type(event_count) is not int or event_count != payload["random_event_count"]:
            raise ValueError("random_p90_beaten null result event count mismatch")
        random_values.append(_row_measurement(item, f"random_p90_beaten null rows[{index}]"))
    if random_values is None or len(random_values) != runs:
        raise ValueError("random_p90_beaten PASS requires one persisted null result per run")
    p90_net = _quantile(random_values, 0.90, "random_p90_beaten null returns")
    if "p90_net_bps" in payload:
        _assert_close(payload["p90_net_bps"], p90_net, "random_p90_beaten persisted p90")
    _assert_close(evidence["actual_net_bps"], actual_net, "random_p90_beaten actual net")
    _assert_close(evidence["p90_net_bps"], p90_net, "random_p90_beaten p90")
    # Sampling measured event returns can validate the null arithmetic and
    # lifecycle, but it cannot prove that the null entries were generated from
    # eligible raw bars or that their fills/PnL were replayed by the execution
    # engine. Do not award a strategy-level random-control PASS until that
    # registered raw-market simulation is part of the verifier.
    raise ValueError(
        "random_p90_beaten PASS requires raw-bar random signal generation and execution replay"
    )


def _scenario_trade_key(row: dict[str, Any], label: str) -> str:
    """Build a stable source-trade identity for a cost scenario row."""

    for key in EVENT_ID_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if type(value) is int and value >= 0:
            return str(value)
    symbol = row.get("symbol", row.get("asset"))
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"{label} requires a symbol or trade identity")
    return f"{symbol.strip().upper()}|{_row_time(row, label).isoformat()}"


def _validate_cost_scenario_arithmetic(
    row: dict[str, Any], label: str, definition: dict[str, Any]
) -> None:
    """Recompute scenario net from the persisted fill and cost components."""

    required = (
        "gross_return_bps",
        "entry_fee_bps",
        "exit_fee_bps",
        "entry_slippage_bps",
        "exit_slippage_bps",
        "funding_pnl_bps",
        "minimum_round_trip_cost_bps",
        "net_return_bps",
        "side",
        "entry_price",
        "exit_price",
        "fill_fraction",
        "latency_5m_bars",
        "funding_enabled",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"{label} is missing cost arithmetic fields: {', '.join(missing)}")
    values: dict[str, float] = {}
    numeric_required = set(required) - {"side", "latency_5m_bars", "funding_enabled"}
    for key in numeric_required:
        if not _finite_number(row.get(key)):
            raise ValueError(f"{label}.{key} must be a finite number")
        values[key] = float(row[key])
    if any(values[key] < 0.0 for key in ("entry_fee_bps", "exit_fee_bps", "entry_slippage_bps", "exit_slippage_bps", "minimum_round_trip_cost_bps")):
        raise ValueError(f"{label} contains a negative execution cost")
    side = row.get("side")
    if side not in {"LONG", "SHORT"}:
        raise ValueError(f"{label}.side must be LONG or SHORT")
    if not _finite_number(row.get("entry_price")) or not _finite_number(row.get("exit_price")):
        raise ValueError(f"{label} requires finite fill prices")
    entry_price = float(row["entry_price"])
    exit_price = float(row["exit_price"])
    if entry_price <= 0.0 or exit_price <= 0.0:
        raise ValueError(f"{label} requires positive fill prices")
    direction = 1.0 if side == "LONG" else -1.0
    physical_gross = direction * (exit_price / entry_price - 1.0) * 10000.0
    if not math.isclose(values["gross_return_bps"], physical_gross, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"{label} gross return disagrees with persisted fill prices")
    fill_fraction = row.get("fill_fraction")
    if not _finite_number(fill_fraction) or not math.isclose(
        float(fill_fraction), float(definition["partial_fill_fraction"]), rel_tol=1e-9, abs_tol=1e-9
    ):
        raise ValueError(f"{label} fill fraction disagrees with the registered scenario")
    if row.get("latency_5m_bars") != definition["latency_5m_bars"]:
        raise ValueError(f"{label} latency disagrees with the registered scenario")
    if row.get("funding_enabled") is not definition["funding"]:
        raise ValueError(f"{label} funding mode disagrees with the registered scenario")
    if not math.isclose(
        values["minimum_round_trip_cost_bps"], float(definition["minimum_round_trip_cost_bps"]), rel_tol=1e-9, abs_tol=1e-6
    ):
        raise ValueError(f"{label} minimum cost disagrees with the registered scenario")
    if not math.isclose(values["entry_fee_bps"], float(definition["fee_bps_per_side"]), rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"{label} entry fee disagrees with the registered scenario")
    expected_exit_fee = float(definition["fee_bps_per_side"]) * exit_price / entry_price
    if not math.isclose(values["exit_fee_bps"], expected_exit_fee, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"{label} exit fee disagrees with the registered scenario")
    if definition["slippage_required"] and (values["entry_slippage_bps"] <= 0.0 or values["exit_slippage_bps"] <= 0.0):
        raise ValueError(f"{label} requires positive causal slippage costs")
    if definition["funding"] and row.get("funding_covered") is not True:
        raise ValueError(f"{label} requires covered historical funding")
    execution = (
        values["entry_fee_bps"]
        + values["exit_fee_bps"]
        + values["entry_slippage_bps"]
        + values["exit_slippage_bps"]
    )
    stress_extra = max(0.0, values["minimum_round_trip_cost_bps"] - execution)
    expected = values["gross_return_bps"] - execution - stress_extra + values["funding_pnl_bps"]
    _assert_close(values["net_return_bps"], expected, f"{label} net return")
    if "stress_extra_bps" in row:
        _assert_close(row["stress_extra_bps"], stress_extra, f"{label} stress extra")


def _validate_cost_scenario_source_bindings(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None,
    source_artifacts: dict[str, Any],
    selected_source_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
    required: list[str],
) -> None:
    """Recompute scenario fills, slippage, and funding from registered tables."""

    plan = context.get("plan") if isinstance(context, dict) else None
    inputs = plan.get("inputs") if isinstance(plan, dict) else None
    execution = plan.get("execution") if isinstance(plan, dict) else None
    if not isinstance(plan, dict) or not isinstance(inputs, list) or not isinstance(execution, dict):
        raise ValueError("CAPABILITY_REQUIRED: cost_stress requires registered raw execution inputs")

    lineage_ref = source_artifacts.get("lineage")
    snapshot_ref = source_artifacts.get("cost_snapshot")
    profile_ref = source_artifacts.get("execution_profile")
    if not all(_declared_artifact(ref) for ref in (lineage_ref, snapshot_ref, profile_ref)):
        raise ValueError("CAPABILITY_REQUIRED: cost_stress requires lineage, cost snapshot, and execution profile artifacts")
    if not any(
        _declared_artifact(item)
        and _artifact_ref_equal(root, item, profile_ref)
        and item.get("role") == "execution"
        for item in inputs
    ):
        raise ValueError("cost_stress execution profile is not the exact registered profile")
    _, lineage = _read_structured_artifact(root, lineage_ref, "cost_stress source lineage")
    _, snapshot = _read_structured_artifact(root, snapshot_ref, "cost_stress execution cost snapshot")
    _, profile = _read_structured_artifact(root, profile_ref, "cost_stress registered execution profile")
    if snapshot.get("slippage_calibration") != "causal_5m_range_participation_v1":
        raise ValueError("CAPABILITY_REQUIRED: cost_stress slippage calibration is not independently reconstructable")
    if profile.get("schema_version") != "five_strategy_execution_stress_profile_v2":
        raise ValueError("CAPABILITY_REQUIRED: cost_stress execution profile schema is unsupported")
    notional = next(
        (
            owner[key]
            for owner in (execution, profile)
            for key in ("cost_stress_notional_usdt", "scenario_notional_usdt", "notional_usdt")
            if key in owner
        ),
        None,
    )
    if not _finite_number(notional) or float(notional) <= 0.0:
        raise ValueError("CAPABILITY_REQUIRED: cost_stress has no preregistered scenario notional")
    notional = float(notional)

    def registered_table_ref(value: Any, label: str) -> dict[str, Any]:
        if not _declared_artifact(value):
            raise ValueError(f"CAPABILITY_REQUIRED: {label} source reference is missing")
        if not any(
            _declared_artifact(item)
            and item.get("role") in {"data", "context"}
            and _artifact_ref_equal(root, item, value)
            for item in inputs
        ):
            raise ValueError(f"{label} source is not pinned by registered data/context inputs")
        return value

    context_refs = lineage.get("context_5m")
    funding_refs = lineage.get("funding")
    if not isinstance(context_refs, dict) or not isinstance(funding_refs, dict):
        raise ValueError("CAPABILITY_REQUIRED: cost_stress lineage lacks registered 5m/funding tables")

    source_by_key: dict[str, dict[str, Any]] = {}
    for index, trade in enumerate(selected_source_rows):
        if not isinstance(trade, dict):
            raise ValueError("cost_stress source trades contain a malformed row")
        key = _scenario_trade_key(trade, f"cost_stress selected source[{index}]")
        if key in source_by_key:
            raise ValueError("cost_stress selected source contains duplicate trade identities")
        source_by_key[key] = trade

    import bisect

    bars_by_symbol: dict[str, list[tuple[datetime, dict[str, Any]]]] = {}
    bar_times_by_symbol: dict[str, list[datetime]] = {}
    bars_by_time_by_symbol: dict[str, dict[datetime, dict[str, Any]]] = {}
    funding_by_symbol: dict[str, list[tuple[datetime, float]]] = {}
    used_symbols = {
        str(row.get("symbol", "")).strip().upper().removesuffix("USDT")
        for row in selected_source_rows
        if isinstance(row, dict)
    }
    if not used_symbols or any(not symbol for symbol in used_symbols):
        raise ValueError("cost_stress selected trades lack registered symbols")
    for symbol in sorted(used_symbols):
        context_entry = context_refs.get(symbol)
        funding_entry = funding_refs.get(symbol)
        market_ref = registered_table_ref(context_entry, f"cost_stress {symbol} 5m context")
        funding_ref = registered_table_ref(funding_entry, f"cost_stress {symbol} funding")
        _, market_rows = _read_tabular_artifact(root, market_ref, f"cost_stress {symbol} 5m context")
        _, funding_rows = _read_tabular_artifact(root, funding_ref, f"cost_stress {symbol} funding")
        if not market_rows or not funding_rows:
            raise ValueError("CAPABILITY_REQUIRED: cost_stress raw context/funding table is empty")

        bars: list[tuple[datetime, dict[str, Any]]] = []
        previous_time: datetime | None = None
        previous_close: float | None = None
        ranges: list[float] = []
        for index, raw_row in enumerate(market_rows):
            stamp = _row_time_from_keys(raw_row, ("timestamp", "time"), f"cost_stress {symbol} 5m[{index}]")
            values = {key: raw_row.get(key) for key in ("open", "high", "low", "close", "quote_volume")}
            if any(not _finite_number(value) for value in values.values()):
                raise ValueError("CAPABILITY_REQUIRED: cost_stress 5m source lacks finite OHLCV/quote_volume")
            bar = {key: float(value) for key, value in values.items()}
            if min(bar["open"], bar["high"], bar["low"], bar["close"]) <= 0.0 or bar["quote_volume"] < 0.0:
                raise ValueError("cost_stress 5m source contains invalid market values")
            if bar["high"] < max(bar["open"], bar["close"]) or bar["low"] > min(bar["open"], bar["close"]):
                raise ValueError("cost_stress 5m source violates its OHLC envelope")
            if previous_time is not None and stamp - previous_time != timedelta(minutes=5):
                raise ValueError("CAPABILITY_REQUIRED: cost_stress slippage source has a 5m continuity gap")
            true_range = max(
                bar["high"] - bar["low"],
                abs(bar["high"] - previous_close) if previous_close is not None else 0.0,
                abs(bar["low"] - previous_close) if previous_close is not None else 0.0,
            )
            ranges.append(true_range)
            sample = ranges[-14:]
            atr = math.fsum(sample) / len(sample) / bar["close"] * 10000.0 if len(sample) >= 3 else None
            bar["atr14_bps"] = atr
            bar["range_bps"] = (bar["high"] - bar["low"]) / bar["close"] * 10000.0
            bars.append((stamp, bar))
            previous_time = stamp
            previous_close = bar["close"]
        bars_by_symbol[symbol] = bars
        bar_times_by_symbol[symbol] = [stamp for stamp, _ in bars]
        bars_by_time_by_symbol[symbol] = {stamp: bar for stamp, bar in bars}

        funding: list[tuple[datetime, float]] = []
        previous_funding_time: datetime | None = None
        for index, raw_row in enumerate(funding_rows):
            stamp = _row_time_from_keys(raw_row, ("timestamp", "time", "funding_time"), f"cost_stress {symbol} funding[{index}]")
            rate = _row_value(raw_row, ("funding_rate", "rate"))
            if not _finite_number(rate) or (previous_funding_time is not None and stamp <= previous_funding_time):
                raise ValueError("cost_stress funding source has invalid rates or timestamps")
            funding.append((stamp, float(rate)))
            previous_funding_time = stamp
        funding_by_symbol[symbol] = funding

    def bar_at_or_before(symbol: str, stamp: datetime) -> tuple[datetime, dict[str, Any]]:
        bars = bars_by_symbol[symbol]
        index = bisect.bisect_right(bar_times_by_symbol[symbol], stamp) - 1
        if index < 0:
            raise ValueError("CAPABILITY_REQUIRED: cost_stress has no prior registered 5m slippage bar")
        return bars[index]

    def slip_at(symbol: str, fill_time: datetime, amount: float, p75: bool) -> float:
        mark_time = fill_time - timedelta(minutes=5)
        bar_time, bar = bar_at_or_before(symbol, mark_time)
        if bar_time > mark_time or bar.get("atr14_bps") is None or bar["quote_volume"] < 0.0:
            raise ValueError("CAPABILITY_REQUIRED: cost_stress cannot recompute slippage from registered 5m bars")
        value = 1.0 + 0.08 * float(bar["atr14_bps"]) + 0.05 * float(bar["range_bps"])
        value += 2500.0 * max(amount, 0.0) / max(float(bar["quote_volume"]), 1.0)
        return max(value * (1.35 if p75 else 1.0), 1.0)

    for index, row in enumerate(scenario_rows):
        if row.get("status") != "OK":
            continue
        label = f"cost_stress scenario source row[{index}]"
        key = _scenario_trade_key(row, label)
        source = source_by_key.get(key)
        if source is None:
            raise ValueError("cost_stress scenario row is not bound to a selected registered trade")
        symbol = str(source.get("symbol", "")).strip().upper().removesuffix("USDT")
        if str(row.get("symbol", "")).strip().upper().removesuffix("USDT") != symbol or row.get("side") != source.get("side"):
            raise ValueError("cost_stress scenario symbol/side disagrees with the registered source trade")
        source_signal = _row_time(source, f"{label} registered source signal")
        scenario_signal = _row_time_from_keys(row, ("signal_time", "signal_available_at"), f"{label} signal")
        if scenario_signal != source_signal:
            raise ValueError("cost_stress scenario signal identity disagrees with the registered source trade")
        source_entry = _row_time_from_keys(source, ("actual_entry_time", "entry_time"), f"{label} source entry")
        source_exit = _row_time_from_keys(source, ("actual_exit_time", "exit_time"), f"{label} source exit")
        planned_entry = _row_time_from_keys(row, ("planned_entry_time",), f"{label} planned entry")
        planned_exit = _row_time_from_keys(row, ("planned_exit_time",), f"{label} planned exit")
        if planned_entry != source_entry or planned_exit != source_exit:
            raise ValueError("cost_stress planned trade times disagree with the registered source trade")
        if "net_return_bps" not in source and "net_bps" not in source:
            raise ValueError("CAPABILITY_REQUIRED: registered source trades lack a source net measurement")
        _assert_close(row.get("source_net_return_bps"), _row_measurement(source, label), f"{label} source net")

        scenario_id = row.get("scenario_id")
        definition = COST_STRESS_SCENARIO_DEFINITIONS.get(scenario_id)
        if not isinstance(definition, dict):
            raise ValueError("cost_stress scenario row uses an unknown registered scenario")
        latency = int(definition["latency_5m_bars"])
        expected_entry_time = source_entry + timedelta(minutes=5 * latency)
        expected_exit_time = source_exit + timedelta(minutes=5 * latency)
        if row.get("stop_triggered") is True:
            raise ValueError("CAPABILITY_REQUIRED: cost_stress protective-stop fills require an independently replayable stop path")
        entry_bar = bars_by_time_by_symbol[symbol].get(expected_entry_time) if latency else None
        exit_bar = bars_by_time_by_symbol[symbol].get(expected_exit_time) if latency else None
        if row.get("stop_triggered") is not False:
            raise ValueError("CAPABILITY_REQUIRED: cost_stress stop outcome is not independently bound")
        expected_entry_price = (
            float(entry_bar["open"]) if latency and entry_bar is not None else _row_value(source, ("entry_price",))
        )
        expected_exit_price = (
            float(exit_bar["open"]) if latency and exit_bar is not None else _row_value(source, ("exit_price",))
        )
        actual_entry_time = _row_time_from_keys(row, ("actual_entry_time",), f"{label} actual entry")
        actual_exit_time = _row_time_from_keys(row, ("actual_exit_time",), f"{label} actual exit")
        if (
            expected_entry_price is None or expected_exit_price is None
            or actual_entry_time != expected_entry_time or actual_exit_time != expected_exit_time
            or not math.isclose(float(row.get("entry_price")), float(expected_entry_price), rel_tol=1e-9, abs_tol=1e-8)
            or not math.isclose(float(row.get("exit_price")), float(expected_exit_price), rel_tol=1e-9, abs_tol=1e-8)
        ):
            raise ValueError("cost_stress scenario fills disagree with the registered trade and 5m bars")

        fill_fraction = float(definition["partial_fill_fraction"])
        p75 = scenario_id == "S2_OPERATIONAL_P75"
        expected_entry_slip = slip_at(symbol, actual_entry_time, notional, p75)
        exit_filled = slip_at(symbol, actual_exit_time, notional * fill_fraction, p75)
        residual_fraction = 1.0 - fill_fraction
        exit_residual = slip_at(symbol, actual_exit_time, notional * residual_fraction, p75) if residual_fraction else 0.0
        expected_exit_slip = fill_fraction * exit_filled + residual_fraction * exit_residual
        _assert_close(row.get("entry_slippage_bps"), expected_entry_slip, f"{label} entry slippage")
        _assert_close(row.get("exit_slippage_bps"), expected_exit_slip, f"{label} exit slippage")

        funding = funding_by_symbol[symbol]
        rates = [rate for stamp, rate in funding if actual_entry_time < stamp <= actual_exit_time]
        expected_funding = -(1.0 if row["side"] == "LONG" else -1.0) * math.fsum(rates) * 10000.0
        left = bisect.bisect_right([item[0] for item in funding], actual_entry_time)
        right = bisect.bisect_right([item[0] for item in funding], actual_exit_time)
        surrounding = funding[max(0, left - 1):min(len(funding), right + 1)]
        gap_ok = all(
            following[0] - previous[0] <= timedelta(hours=8, seconds=1)
            for previous, following in zip(surrounding, surrounding[1:])
        )
        funding_covered = bool(
            funding
            and funding[0][0] <= actual_entry_time
            and funding[-1][0] >= actual_exit_time
            and gap_ok
        )
        if row.get("funding_covered") is not funding_covered:
            raise ValueError("cost_stress funding coverage assertion disagrees with registered funding events")
        _assert_close(row.get("funding_pnl_bps"), expected_funding, f"{label} funding PnL")


def _validate_cost_stress_artifacts(
    evidence: dict[str, Any],
    root: Path,
    scenarios: dict[str, Any],
    required: list[str],
    context: dict[str, Any] | None = None,
) -> None:
    """Recompute the frozen S1-S4 roster from its persisted scenario ledger."""

    if tuple(required) != COST_STRESS_SCENARIO_ROSTER:
        raise ValueError("cost_stress PASS requires the fixed S1-S4 scenario roster")
    definitions = evidence.get("scenario_definitions")
    if definitions != COST_STRESS_SCENARIO_DEFINITIONS:
        raise ValueError("cost_stress PASS requires the registered S1-S4 scenario definitions")
    source_artifacts = evidence.get("source_artifacts")
    if not isinstance(source_artifacts, dict) or not source_artifacts:
        raise ValueError("cost_stress PASS requires hashed source artifacts")
    scenario_ref = source_artifacts.get("scenario_ledger")
    if not _declared_artifact(scenario_ref):
        raise ValueError("cost_stress PASS requires a hashed scenario ledger artifact")
    source_trade_ref = source_artifacts.get("source_trade_artifact")
    selector = evidence.get("source_selector")
    if not _declared_artifact(source_trade_ref) or not isinstance(selector, dict):
        raise ValueError("cost_stress PASS requires a registered source-trade selector")
    registered_ledger_ref = context.get("registered_ledger_ref") if isinstance(context, dict) else None
    if not _declared_artifact(registered_ledger_ref) or not _artifact_ref_equal(
        root, source_trade_ref, registered_ledger_ref
    ):
        raise ValueError("cost_stress source trades are not the exact registered report ledger")
    candidate_id = evidence.get("candidate_id")
    expected_selector = COST_STRESS_EXPECTED_SOURCE_SELECTORS.get(candidate_id)
    if expected_selector is not None and selector != expected_selector:
        raise ValueError("cost_stress source selector is not the registered candidate selector")
    for name, artifact in source_artifacts.items():
        if not _declared_artifact(artifact):
            raise ValueError(f"cost_stress PASS source artifact is missing: {name}")
        reference(root, artifact)

    _, rows = _read_tabular_artifact(root, scenario_ref, "cost_stress scenario ledger")
    if not rows:
        raise ValueError("cost_stress PASS requires a non-empty scenario ledger")
    expected_keys: set[str] | None = None
    for scenario_id in required:
        scenario_rows = [
            row for row in rows
            if isinstance(row, dict) and row.get("candidate_id") == evidence.get("candidate_id")
            and row.get("scenario_id") == scenario_id
        ]
        if not scenario_rows:
            raise ValueError(f"cost_stress PASS scenario ledger is missing {scenario_id}")
        keys: set[str] = set()
        evaluated: list[dict[str, Any]] = []
        for index, row in enumerate(scenario_rows):
            if not isinstance(row.get("status"), str):
                raise ValueError(f"cost_stress {scenario_id} row[{index}] requires a typed status")
            key = _scenario_trade_key(row, f"cost_stress {scenario_id} row[{index}]")
            if key in keys:
                raise ValueError(f"cost_stress {scenario_id} contains duplicate source trade identities")
            keys.add(key)
            if row["status"] == "OK":
                _validate_cost_scenario_arithmetic(
                    row,
                    f"cost_stress {scenario_id} row[{index}]",
                    COST_STRESS_SCENARIO_DEFINITIONS[scenario_id],
                )
                evaluated.append(row)
            elif row["status"] not in {"NON_COMPARABLE", "SKIPPED"}:
                raise ValueError(f"cost_stress {scenario_id} contains an unknown row status")
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError("cost_stress scenarios do not cover the same source trades")
        result = scenarios[scenario_id]
        net_bps = math.fsum(_row_measurement(row, f"cost_stress {scenario_id} evaluated row") for row in evaluated)
        computed = {
            "total_rows": len(scenario_rows),
            "source_trade_count": len(keys),
            "evaluated_trade_count": len(evaluated),
            "non_comparable_count": len(scenario_rows) - len(evaluated),
            "net_bps": net_bps,
        }
        for key in ("total_rows", "source_trade_count", "evaluated_trade_count", "non_comparable_count"):
            if type(result.get(key)) is not int or result[key] != computed[key]:
                raise ValueError(f"cost_stress {scenario_id} {key} disagrees with persisted scenario rows")
        if type(result.get("trade_count")) is not int or result["trade_count"] != computed["evaluated_trade_count"]:
            raise ValueError(f"cost_stress {scenario_id} trade count disagrees with persisted scenario rows")
        if "ledger_trade_count" in result and (
            type(result["ledger_trade_count"]) is not int
            or result["ledger_trade_count"] != computed["evaluated_trade_count"]
        ):
            raise ValueError(f"cost_stress {scenario_id} ledger trade count disagrees with persisted scenario rows")
        if result.get("ledger_reconciled") is not True:
            raise ValueError(f"cost_stress {scenario_id} ledger reconciliation is not proven")
        if result.get("coverage_valid") is not True or computed["non_comparable_count"] != 0:
            raise ValueError(f"cost_stress {scenario_id} persisted scenario coverage is incomplete")
        if result.get("status") != "PASS" or net_bps <= 0.0:
            raise ValueError(f"cost_stress {scenario_id} PASS requires positive persisted net bps")
        _assert_close(result.get("net_bps"), net_bps, f"cost_stress {scenario_id} net bps")
        if "ledger_net_bps" in result:
            _assert_close(result["ledger_net_bps"], net_bps, f"cost_stress {scenario_id} ledger net bps")

    source_path = reference(root, source_trade_ref)
    expected_source_path = COST_STRESS_EXPECTED_SOURCE_PATHS.get(candidate_id)
    if expected_source_path is not None and source_path.relative_to(root.resolve()).as_posix() != expected_source_path:
        raise ValueError("cost_stress source artifact path is not the registered candidate source")
    if isinstance(context, dict):
        plan = context.get("plan")
        registered_refs: list[dict[str, Any]] = []
        if isinstance(plan, dict):
            baseline = plan.get("baseline")
            if _declared_artifact(baseline):
                registered_refs.append(baseline)
            inputs = plan.get("inputs")
            if isinstance(inputs, list):
                registered_refs.extend(item for item in inputs if _declared_artifact(item))
        if not registered_refs or not any(
            reference(root, item) == source_path and item.get("sha256") == source_trade_ref.get("sha256")
            for item in registered_refs
        ):
            raise ValueError("cost_stress source artifact is not pinned by the registered plan")
    source_format = selector.get("format")
    if source_format == "csv":
        source_rows = _read_tabular_artifact(root, source_trade_ref, "cost_stress registered source ledger")[1]
        selected = [row for row in source_rows if row.get("scenario") == selector.get("scenario", "raw_reference")]
    elif source_format == "canonical_validation":
        if source_path.suffix.lower() != ".json":
            raise ValueError("cost_stress canonical source selector requires JSON")
        _, source_payload = _read_structured_artifact(root, source_trade_ref, "cost_stress registered source ledger")
        experiment_id = selector.get("experiment_id")
        matches = [
            item for item in source_payload.get("canonical_validation", [])
            if isinstance(item, dict) and isinstance(item.get("spec"), dict)
            and item["spec"].get("experiment_id") == experiment_id
        ]
        if len(matches) != 1 or not isinstance(matches[0].get("trades"), list):
            raise ValueError("cost_stress registered source selector is not unique")
        selected = matches[0]["trades"]
    else:
        raise ValueError("cost_stress registered source selector has an unsupported format")
    if not selected:
        raise ValueError("cost_stress registered source selector produced no source trades")
    source_keys: set[str] = set()
    source_values: dict[str, float] = {}
    for index, row in enumerate(selected):
        if not isinstance(row, dict):
            raise ValueError("cost_stress registered source ledger contains a malformed trade")
        key = _scenario_trade_key(row, f"cost_stress registered source trade[{index}]")
        if key in source_keys:
            raise ValueError("cost_stress registered source ledger contains duplicate trade identities")
        source_keys.add(key)
        if not any(value_key in row for value_key in ROW_VALUE_KEYS):
            raise ValueError("CAPABILITY_REQUIRED: cost_stress source trade lacks a recomputable net measurement")
        source_values[key] = _row_measurement(row, f"cost_stress registered source trade[{index}]")
    if expected_keys != source_keys:
        raise ValueError("cost_stress scenario ledger does not match the registered source ledger")
    for scenario_id in required:
        scenario_rows = [
            row for row in rows
            if isinstance(row, dict)
            and row.get("candidate_id") == evidence.get("candidate_id")
            and row.get("scenario_id") == scenario_id
            and row.get("status") == "OK"
        ]
        for index, row in enumerate(scenario_rows):
            key = _scenario_trade_key(row, f"cost_stress {scenario_id} source row[{index}]")
            if key not in source_values or "source_net_return_bps" not in row:
                raise ValueError(f"cost_stress {scenario_id} row[{index}] is missing source net binding")
            _assert_close(
                row["source_net_return_bps"],
                source_values[key],
                f"cost_stress {scenario_id} row[{index}] source net",
            )
    _validate_cost_scenario_source_bindings(
        evidence,
        root,
        context,
        source_artifacts,
        selected,
        [
            row for row in rows
            if isinstance(row, dict) and row.get("candidate_id") == evidence.get("candidate_id")
        ],
        required,
    )


def _validate_monte_carlo_derivation(
    evidence: dict[str, Any],
    root: Path,
    path_points: list[list[dict[str, Any]]],
    path_payloads: list[dict[str, Any]],
    runs: int,
    context: dict[str, Any] | None = None,
) -> None:
    """Verify each simulated path is derived from persisted source returns."""

    if not isinstance(context, dict):
        raise ValueError("monte_carlo PASS requires registered plan and ledger context")

    derivation: Any = evidence.get("derivation")
    if derivation is None and len(path_payloads) == 1:
        derivation = path_payloads[0].get("derivation")
    if not isinstance(derivation, dict):
        raise ValueError("monte_carlo PASS requires a persisted path derivation receipt")
    if derivation.get("sampling_algorithm") != "python_random_calendar_block_v1":
        raise ValueError("monte_carlo derivation requires the registered seeded sampling algorithm")
    derivation_seed = derivation.get("seed", derivation.get("random_seed"))
    if type(derivation_seed) is not int or derivation_seed != evidence.get("seed"):
        raise ValueError("monte_carlo derivation seed disagrees with the evidence seed")
    if derivation.get("block_length_bars") != evidence.get("block_length_bars"):
        raise ValueError("monte_carlo derivation block length disagrees with the evidence")
    planned_window_id: str | None = None
    planned_path_length: int | None = None
    if isinstance(context, dict):
        plan = context.get("plan")
        if not isinstance(plan, dict):
            raise ValueError("monte_carlo PASS requires the registered plan")
        plan_seed = plan.get("seed")
        if type(plan_seed) is not int or evidence.get("seed") != plan_seed:
            raise ValueError("monte_carlo seed is not the registered plan seed")
        execution = plan.get("execution")
        if not isinstance(execution, dict):
            raise ValueError("monte_carlo PASS requires registered execution parameters")
        plan_runs = execution.get("monte_carlo_runs")
        plan_block_length = execution.get("monte_carlo_block_length_bars")
        planned_path_length = execution.get("monte_carlo_path_length_bars")
        if type(plan_runs) is not int or plan_runs <= 0:
            raise ValueError("registered plan is missing monte_carlo_runs")
        if type(plan_block_length) is not int or plan_block_length < 1:
            raise ValueError("registered plan is missing monte_carlo_block_length_bars")
        if type(planned_path_length) is not int or planned_path_length < 1:
            raise ValueError("registered plan is missing monte_carlo_path_length_bars")
        if runs != plan_runs:
            raise ValueError("monte_carlo runs disagree with the registered plan")
        if evidence.get("block_length_bars") != plan_block_length:
            raise ValueError("monte_carlo block length disagrees with the registered plan")
        source_bar_seconds = _plan_bar_seconds(plan, "monte_carlo")
        planned_window_id = execution.get("monte_carlo_source_window_id", "full_scope")
        if not isinstance(planned_window_id, str):
            raise ValueError("registered plan has an invalid monte_carlo source window")
        expected_start, expected_end, _ = _registered_named_window(context, "monte_carlo", planned_window_id)
        source_scope = derivation.get("source_scope")
        if not isinstance(source_scope, dict):
            raise ValueError("monte_carlo derivation requires the registered source scope")
        declared_window_id = source_scope.get("window_id", source_scope.get("id"))
        if declared_window_id != planned_window_id:
            raise ValueError("monte_carlo source window is not the registered plan window")
        declared_start = _evidence_time(source_scope.get("start"), "monte_carlo source scope.start")
        declared_end = _evidence_time(source_scope.get("end"), "monte_carlo source scope.end")
        if declared_start != expected_start or declared_end != expected_end:
            raise ValueError("monte_carlo source scope is outside the registered plan window")
    else:
        source_bar_seconds = None
    source_ref = _first_artifact(
        derivation, ("source_returns_artifact", "source_artifact", "input_artifact")
    )
    if not _declared_artifact(source_ref):
        raise ValueError("monte_carlo derivation requires a hashed source returns artifact")
    source_ledger_ref = _first_artifact(
        derivation, ("source_ledger_artifact", "registered_source_artifact", "ledger_artifact")
    )
    if not _declared_artifact(source_ledger_ref):
        raise ValueError("monte_carlo derivation requires a registered source-ledger artifact")
    source_mtm_ref = _first_artifact(
        derivation, ("source_mtm_artifact", "mark_to_market_source_artifact", "mtm_artifact")
    )
    if not _declared_artifact(source_mtm_ref):
        raise ValueError("monte_carlo derivation requires an identity-bound MTM source artifact")
    registered_ledger_ref = context.get("registered_ledger_ref") if isinstance(context, dict) else None
    if isinstance(context, dict) and not _declared_artifact(registered_ledger_ref):
        raise ValueError("monte_carlo PASS requires the registered report ledger")
    if _declared_artifact(registered_ledger_ref):
        if reference(root, source_ledger_ref) != reference(root, registered_ledger_ref):
            raise ValueError("monte_carlo source-ledger artifact is not the registered report ledger")
    source_path, source_payload, source_rows = _artifact_rows(root, source_ref, "monte_carlo source returns")
    if not isinstance(source_payload, dict) or source_payload.get("artifact_kind") != "mark_to_market_returns":
        raise ValueError("monte_carlo source returns must be an explicit mark_to_market_returns artifact")
    source_payload_mtm_ref = _first_artifact(
        source_payload, ("source_mtm_artifact", "mark_to_market_source_artifact", "mtm_artifact")
    )
    if not _declared_artifact(source_payload_mtm_ref) or not _artifact_ref_equal(root, source_payload_mtm_ref, source_mtm_ref):
        raise ValueError("monte_carlo source returns are not bound to their MTM source artifact")
    ledger_path, ledger_rows = _read_tabular_artifact(root, source_ledger_ref, "monte_carlo source ledger")
    if source_path == ledger_path:
        raise ValueError("monte_carlo source returns must be a derived artifact distinct from the source ledger")
    mtm_path, mtm_payload = _read_structured_artifact(root, source_mtm_ref, "monte_carlo MTM source")
    if mtm_path in {source_path, ledger_path}:
        raise ValueError("monte_carlo MTM source must be distinct from the source returns and ledger")
    if mtm_payload.get("artifact_kind") != "mark_to_market_timeline":
        raise ValueError("monte_carlo MTM source must be a mark_to_market_timeline artifact")
    mtm_ledger_ref = _first_artifact(mtm_payload, ("source_ledger_artifact", "registered_ledger_artifact", "ledger_artifact"))
    if not _declared_artifact(mtm_ledger_ref) or not _artifact_ref_equal(root, mtm_ledger_ref, source_ledger_ref):
        raise ValueError("monte_carlo MTM source is not bound to the source ledger")
    mtm_points = _timeline_from_value(mtm_payload, "monte_carlo MTM source timeline")
    if isinstance(context, dict):
        # The MTM timeline is an output, not a market source.  Without this
        # second binding a producer can fabricate favorable equity marks and
        # still obtain a deterministic Monte Carlo PASS from them.
        if mtm_payload.get("valuation_basis") != "bar_level_mark_to_market":
            raise ValueError("monte_carlo MTM source requires bar-level mark-to-market valuation")
        _validate_mark_to_market_binding(mtm_payload, root, context, mtm_points)
        portfolio = mtm_payload.get("portfolio")
        if not isinstance(portfolio, dict):
            raise ValueError("monte_carlo PASS requires a reconciled sized-portfolio valuation")
        _validate_portfolio_binding(mtm_payload, root, context, mtm_points, portfolio)
    path_ref = _first_artifact(
        evidence, ("paths_artifact", "path_results_artifact", "simulation_artifact", "results_artifact")
    )
    if path_ref is not None and reference(root, path_ref) == source_path:
        raise ValueError("monte_carlo source returns must be distinct from path results")
    if not source_rows:
        raise ValueError("monte_carlo derivation requires non-empty source returns")
    declared_source_bar_seconds = derivation.get("source_bar_seconds")
    if type(declared_source_bar_seconds) is not int or declared_source_bar_seconds <= 0:
        raise ValueError("monte_carlo derivation requires a positive source bar cadence")
    if source_bar_seconds is not None and declared_source_bar_seconds != source_bar_seconds:
        raise ValueError("monte_carlo source cadence disagrees with the registered plan")
    source_bar_seconds = declared_source_bar_seconds
    if any(any(key in row for key in EVENT_ID_KEYS) for row in source_rows):
        raise ValueError("monte_carlo source returns cannot be closed-trade rows")
    if len(mtm_points) != len(source_rows) + 1:
        raise ValueError("monte_carlo full-scope MTM timeline must contain one point per return plus its origin")
    mtm_times = [instant(point.get("time", point.get("timestamp"))) for point in mtm_points]
    mtm_deltas = [
        float(mtm_points[index].get("equity", mtm_points[index].get("equity_bps")))
        - float(mtm_points[index - 1].get("equity", mtm_points[index - 1].get("equity_bps")))
        for index in range(1, len(mtm_points))
    ]
    if any(
        (current - previous).total_seconds() != source_bar_seconds
        for previous, current in zip(mtm_times, mtm_times[1:])
    ):
        raise ValueError("monte_carlo MTM source does not have the registered bar cadence")
    source_initial_equity = float(mtm_points[0].get("equity", mtm_points[0].get("equity_bps")))
    portfolio = mtm_payload.get("portfolio")
    portfolio_initial_equity = portfolio.get("initial_equity") if isinstance(portfolio, dict) else None
    if (
        not _finite_number(portfolio_initial_equity)
        or float(portfolio_initial_equity) <= 0.0
        or not math.isclose(source_initial_equity, float(portfolio_initial_equity), rel_tol=1e-9, abs_tol=1e-6)
    ):
        raise ValueError("monte_carlo MTM origin is not the reconciled portfolio equity")
    if derivation.get("source_return_unit") != "initial_equity_bps":
        raise ValueError("monte_carlo source returns must use initial-equity basis points")
    if not _finite_number(derivation.get("source_initial_equity")) or not math.isclose(
        float(derivation["source_initial_equity"]),
        float(portfolio_initial_equity),
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        raise ValueError("monte_carlo derivation initial equity disagrees with the registered portfolio")
    if planned_path_length is not None:
        if any(len(points) - 1 != planned_path_length for points in path_points):
            raise ValueError("monte_carlo path horizon disagrees with the registered plan")
        if source_bar_seconds is None:
            raise ValueError("monte_carlo registered cadence is unavailable")
        grid_times = [
            instant(point.get("time", point.get("timestamp")))
            for point in path_points[0]
        ]
        if len(grid_times) != planned_path_length + 1 or any(
            (current - previous).total_seconds() != source_bar_seconds
            for previous, current in zip(grid_times, grid_times[1:])
        ):
            raise ValueError("monte_carlo path horizon does not match the registered bar cadence")
    full_source_values: list[float] = []
    full_source_times: list[datetime] = []
    previous_time: datetime | None = None
    for index, row in enumerate(source_rows):
        current = _row_time(row, f"monte_carlo source returns[{index}]")
        if previous_time is not None and current <= previous_time:
            raise ValueError("monte_carlo source return timestamps must be strictly increasing")
        if current != mtm_times[index]:
            raise ValueError("monte_carlo source return timestamp disagrees with the MTM source timeline")
        value = _mtm_return_measurement(row, f"monte_carlo source returns[{index}]")
        expected_value = mtm_deltas[index] / float(portfolio_initial_equity) * 10_000.0
        if not math.isclose(value, expected_value, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("monte_carlo source return disagrees with the MTM source timeline")
        full_source_values.append(value)
        full_source_times.append(current)
        previous_time = current
    if isinstance(context, dict):
        source_scope = derivation.get("source_scope")
        if not isinstance(source_scope, dict):
            raise ValueError("monte_carlo derivation requires the registered source scope")
        source_window_start = _evidence_time(source_scope.get("start"), "monte_carlo source scope.start")
        source_window_end = _evidence_time(source_scope.get("end"), "monte_carlo source scope.end")
        plan_scope = context["plan"].get("scope")
        if not isinstance(plan_scope, dict):
            raise ValueError("monte_carlo requires the registered full portfolio scope")
        full_scope_start = _evidence_time(plan_scope.get("start"), "monte_carlo registered scope.start")
        full_scope_end = _evidence_time(plan_scope.get("end"), "monte_carlo registered scope.end")
        mtm_declared_scope = mtm_payload.get("scope")
        if not isinstance(mtm_declared_scope, dict) or _evidence_time(mtm_declared_scope.get("start"), "monte_carlo MTM scope.start") != full_scope_start or _evidence_time(mtm_declared_scope.get("end"), "monte_carlo MTM scope.end") != full_scope_end:
            raise ValueError("monte_carlo MTM source must cover the full registered portfolio scope")
        if mtm_times[0] != full_scope_start or mtm_times[-1] != full_scope_end:
            raise ValueError("monte_carlo MTM source does not cover the full registered portfolio scope")
        if source_window_start != expected_start or source_window_end != expected_end:
            raise ValueError("monte_carlo source returns do not declare the registered sampling window")
        if expected_start not in mtm_times or expected_end not in mtm_times:
            raise ValueError("monte_carlo registered source window is not aligned to the full MTM bar grid")
    else:
        raise ValueError("monte_carlo PASS requires registered full-scope context")
    start_index = mtm_times.index(expected_start)
    end_index = mtm_times.index(expected_end)
    source_times = full_source_times[start_index:end_index]
    source_values = full_source_values[start_index:end_index]
    if (
        not source_times
        or source_times[0] != expected_start
        or source_times[-1] != expected_end - timedelta(seconds=source_bar_seconds)
    ):
        raise ValueError("monte_carlo selected window lacks a complete source-return bar grid")
    if type(derivation.get("source_row_count")) is not int or derivation["source_row_count"] != len(source_values):
        raise ValueError("monte_carlo derivation source row count disagrees with the registered source window")
    if len(source_times) > 1 and any(
        (current - previous).total_seconds() != source_bar_seconds
        for previous, current in zip(source_times, source_times[1:])
    ):
        raise ValueError("monte_carlo source returns do not have the registered bar cadence")
    sampled = derivation.get("sampled_source_indices")
    if not isinstance(sampled, list) or len(sampled) != runs:
        raise ValueError("monte_carlo derivation requires one sampled index list per path")
    rng = random.Random(evidence["seed"])
    expected_sampled: list[list[int]] = []
    for points in path_points:
        sample_length = len(points) - 1
        if sample_length < 1:
            raise ValueError("monte_carlo paths must contain at least one sampled return")
        indices: list[int] = []
        remaining = sample_length
        while remaining:
            width = min(int(evidence["block_length_bars"]), remaining)
            max_start = len(source_values) - width
            if max_start < 0:
                raise ValueError("monte_carlo source returns are shorter than a sampled block")
            start = rng.randrange(max_start + 1)
            indices.extend(range(start, start + width))
            remaining -= width
        expected_sampled.append(indices)
    if sampled != expected_sampled:
        raise ValueError("monte_carlo sampled indices cannot be reproduced from the registered seed")
    for path_index, indices in enumerate(sampled):
        if not isinstance(indices, list) or not indices or any(type(item) is not int for item in indices):
            raise ValueError("monte_carlo derivation contains malformed sampled source indices")
        if any(item < 0 or item >= len(source_values) for item in indices):
            raise ValueError("monte_carlo derivation references an outside source return")
        for offset in range(len(indices)):
            if offset and offset % evidence["block_length_bars"] != 0 and indices[offset] != indices[offset - 1] + 1:
                raise ValueError("monte_carlo derivation breaks a calendar block")
        points = path_points[path_index]
        path_initial_equity = float(points[0].get("equity", points[0].get("equity_bps")))
        if not math.isclose(path_initial_equity, 0.0, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("monte_carlo path origin must be zero cumulative basis points")
        deltas = [
            float(points[offset].get("equity", points[offset].get("equity_bps")))
            - float(points[offset - 1].get("equity", points[offset - 1].get("equity_bps")))
            for offset in range(1, len(points))
        ]
        if len(deltas) != len(indices) or any(
            not math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-6)
            for left, right in zip(deltas, (source_values[index] for index in indices))
        ):
            raise ValueError("monte_carlo path returns disagree with sampled source returns")


def _walk_forward_capability_required(reason: str) -> None:
    raise ValueError(
        "CAPABILITY_REQUIRED: registered_raw_input_fold_execution_replay_v1; "
        f"{reason}"
    )


def _selected_walk_forward_replay(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    report_folds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recompute supported SHORT folds and bind persisted evidence and summaries."""
    selected = context.get("v2_selected_context")
    plan = context.get("plan")
    replay_ref = evidence.get(_SELECTED_WALK_FORWARD_REPLAY_FIELD)
    if not isinstance(replay_ref, dict) or set(replay_ref) != {"path", "sha256"}:
        _walk_forward_capability_required(
            "the selected trial has no persisted replay manifest"
        )
    if not isinstance(selected, dict) or not isinstance(plan, dict):
        _walk_forward_capability_required("v2 selected-trial provenance is unavailable")
    if not (_is_registered_short_execution_plan(plan) or (
        _is_registered_long_execution_plan(plan)
        and plan.get("walk_forward_schedule", {}).get("method") == "fixed_rule_forward_raw_execution_v1"
        and plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1"
    )):
        _walk_forward_capability_required(
            "only the registered SHORT H96 fold-refit adapter is supported"
        )

    registration = selected.get("registration")
    registration_ref = selected.get("registration_ref")
    trial_spec = selected.get("trial_spec")
    receipt = selected.get("selected_receipt")
    selected_result = selected.get("selected_result")
    result_ref = selected.get("selected_result_ref")
    if (
        not isinstance(registration, dict)
        or not isinstance(registration_ref, dict)
        or set(registration_ref) != {"path", "sha256"}
        or not isinstance(plan.get("inputs"), list)
        or not plan["inputs"]
        or registration.get("schema_version") != "research_registration_v2"
        or registration.get("plan") != plan
        or registration.get("registration_hash") != selected.get("registration_hash")
        or registration.get("registration_hash") != evidence.get("registration_hash")
        or not isinstance(trial_spec, dict)
        or not isinstance(receipt, dict)
        or not isinstance(selected_result, dict)
        or not isinstance(result_ref, dict)
        or set(result_ref) != {"path", "sha256"}
    ):
        raise ValueError("selected walk-forward registration or trial context is malformed")

    trial_specs = _trial_specs_by_id(plan)
    registered_spec = (
        trial_specs.get(selected.get("selected_trial_id"))
        if trial_specs is not None
        else None
    )
    selected_trial_id = selected.get("selected_trial_id")
    if (
        not isinstance(registered_spec, dict)
        or registered_spec != trial_spec
        or trial_spec.get("trial_id") != selected_trial_id
        or receipt.get("trial_id") != selected_trial_id
        or receipt.get("receipt_hash") != selected.get("selected_receipt_hash")
        or receipt.get("parameter_hash") != trial_spec.get("trial_config_hash")
        or receipt.get("strategy_identity_hash")
        != plan.get("strategy_identity", {}).get("identity_hash")
        or result_ref.get("sha256") != selected.get("selected_result_sha256")
        or selected.get("selected_result_sha256") != evidence.get("selected_result_sha256")
        or selected.get("selected_receipt_hash") != evidence.get("selected_receipt_hash")
    ):
        raise ValueError("selected walk-forward winner differs from its registered trial")
    persisted_result = _read_verified_json(root, result_ref)
    if (
        persisted_result != selected_result
        or persisted_result.get("trial_id") != selected_trial_id
        or persisted_result.get("receipt_hash") != receipt.get("receipt_hash")
        or persisted_result.get("parameter_hash") != receipt.get("parameter_hash")
    ):
        raise ValueError("selected walk-forward result differs from its verified receipt")

    manifest = _read_verified_json(root, replay_ref)
    if not isinstance(manifest, dict) or set(manifest) != _SELECTED_WALK_FORWARD_MANIFEST_FIELDS:
        raise ValueError("selected walk-forward replay manifest has an unsupported field set")
    if manifest.get("status") == "CAPABILITY_REQUIRED":
        _walk_forward_capability_required(
            "the persisted selected-trial replay is capability required"
        )
    identity = plan.get("strategy_identity")
    schedule = plan.get("walk_forward_schedule")
    schedule_hash = schedule.get("schedule_sha256") if isinstance(schedule, dict) else None
    expected_manifest_bindings = {
        "artifact_kind": "registered_selected_trial_walk_forward_replay",
        "schema_version": "selected_trial_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        "experiment_id": plan.get("experiment_id"),
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity.get("identity_hash") if isinstance(identity, dict) else None,
        "registration_hash": registration.get("registration_hash"),
        "selected_trial_id": selected_trial_id,
        "selected_receipt_hash": receipt.get("receipt_hash"),
        "selected_result_sha256": result_ref.get("sha256"),
        "fold_schedule_sha256": schedule_hash,
        "registration_artifact": registration_ref,
    }
    if any(manifest.get(key) != value for key, value in expected_manifest_bindings.items()):
        raise ValueError("selected walk-forward replay manifest binding mismatch")
    if (
        not isinstance(manifest.get("report_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["report_sha256"])
        or not isinstance(manifest.get("reason"), str)
        or not isinstance(manifest.get("folds"), list)
    ):
        raise ValueError("selected walk-forward replay manifest is malformed")
    source_ref = manifest.get("source_replay_artifact")
    if (
        not isinstance(source_ref, dict)
        or set(source_ref) != {"path", "sha256"}
        or not isinstance(manifest.get("source_replay_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["source_replay_sha256"])
    ):
        raise ValueError("selected walk-forward source replay reference is malformed")

    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward

    captured_inputs = verify_registered_inputs(root, plan["inputs"])
    replay_function = walk_forward.replay_registered_walk_forward_folds
    replay_kwargs = {}
    if plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
        replay_function = walk_forward.replay_registered_forward_isolated
        replay_kwargs = {"project_root": root}
    recomputed = replay_function(
        registration,
        trial_spec,
        receipt,
        result_ref,
        captured_inputs,
        **replay_kwargs,
    )
    if not isinstance(recomputed, dict):
        raise ValueError("registered SHORT walk-forward recomputation returned malformed output")
    if recomputed.get("status") != "EXECUTED":
        _walk_forward_capability_required(
            "the registered SHORT fold schedule is unsupported by its refit adapter"
        )
    walk_forward.validate_registered_walk_forward_replay(recomputed, plan)
    if plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
        if recomputed.get("continuous_execution", {}).get("lifecycle_status") != "COMPLETE":
            raise ValueError("NON_COMPARABLE: continuous forward lifecycle/runoff is incomplete")

    source_replay = _read_verified_json(root, source_ref)
    recomputed_source_hash = digest(recomputed)
    if (
        source_replay != recomputed
        or manifest.get("source_replay_sha256") != recomputed_source_hash
        or digest(source_replay) != recomputed_source_hash
        or manifest.get("reason") != recomputed.get("reason")
    ):
        raise ValueError("persisted selected walk-forward source replay differs from recomputation")

    from analysis.strategy_factory.temporal_validation import WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS

    recomputed_folds = recomputed.get("folds")
    persisted_folds = manifest.get("folds")
    if (
        not isinstance(recomputed_folds, list)
        or len(recomputed_folds) != len(persisted_folds)
        or len(recomputed_folds) != len(report_folds)
    ):
        raise ValueError("selected walk-forward manifest fold count differs from recomputation")
    binding_keys = (
        "candidate_id", "candidate_version", "strategy_identity_hash",
        "registration_hash", "selected_trial_id", "selected_receipt_hash",
        "selected_result_sha256", "fold_schedule_sha256", "raw_input_hashes",
        "fold_id", "symbol", "train_start", "train_end_exclusive",
        "test_start", "test_end_exclusive",
    )
    summaries: list[dict[str, Any]] = []
    seen_paths = {_registered_path_key(replay_ref.get("path"))}

    def register_persisted_reference(reference: Any, label: str) -> dict[str, Any]:
        if (
            not isinstance(reference, dict)
            or set(reference) != {"path", "sha256"}
            or not isinstance(reference.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])
        ):
            raise ValueError(f"{label} reference is malformed")
        path_key = _registered_path_key(reference.get("path"))
        if not path_key or path_key in seen_paths:
            raise ValueError("selected walk-forward replay contains duplicate artifact paths")
        seen_paths.add(path_key)
        return reference

    register_persisted_reference(source_ref, "selected walk-forward source replay")
    for fold_index, (computed_fold, manifest_fold) in enumerate(
        zip(recomputed_folds, persisted_folds, strict=True)
    ):
        if not isinstance(computed_fold, dict) or not isinstance(manifest_fold, dict):
            raise ValueError("selected walk-forward replay contains a malformed fold")
        expected_binding = {key: computed_fold.get(key) for key in binding_keys}
        if (
            set(manifest_fold) != {
                "fold_id", "symbol", "status", "binding", "refit_evidence_sha256",
                "artifacts", "artifact_payload_sha256",
            }
            or manifest_fold.get("fold_id") != computed_fold.get("fold_id")
            or manifest_fold.get("symbol") != computed_fold.get("symbol")
            or manifest_fold.get("status") != computed_fold.get("status")
            or manifest_fold.get("binding") != expected_binding
            or manifest_fold.get("refit_evidence_sha256")
            != computed_fold.get("refit_evidence_sha256")
        ):
            raise ValueError(f"selected walk-forward manifest fold[{fold_index}] differs from recomputation")
        computed_artifacts = computed_fold.get("artifacts")
        artifact_refs = manifest_fold.get("artifacts")
        artifact_hashes = manifest_fold.get("artifact_payload_sha256")
        if (
            not isinstance(computed_artifacts, dict)
            or set(computed_artifacts) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)
            or not isinstance(artifact_refs, dict)
            or set(artifact_refs) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)
            or not isinstance(artifact_hashes, dict)
            or set(artifact_hashes) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)
        ):
            raise ValueError(f"selected walk-forward manifest fold[{fold_index}] artifact roster mismatch")
        for artifact_name in WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS:
            expected_payload = computed_artifacts[artifact_name]
            if (
                not isinstance(expected_payload, dict)
                or expected_payload.get("artifact_sha256")
                != digest({key: value for key, value in expected_payload.items() if key != "artifact_sha256"})
            ):
                raise ValueError(f"recomputed walk-forward {artifact_name} hash is invalid")
            if artifact_hashes.get(artifact_name) != expected_payload.get("artifact_sha256"):
                raise ValueError(
                    f"selected walk-forward manifest {artifact_name} hash differs from recomputation"
                )
            artifact_ref = register_persisted_reference(
                artifact_refs[artifact_name],
                f"selected walk-forward {artifact_name}",
            )
            persisted_payload = _read_verified_json(root, artifact_ref)
            if persisted_payload != expected_payload:
                raise ValueError(
                    f"persisted selected walk-forward fold[{fold_index}] {artifact_name} "
                    "differs from recomputation"
                )

        ledger = computed_artifacts["trade_ledger"]
        ledger_rows = ledger.get("rows")
        if not isinstance(ledger_rows, list):
            raise ValueError("recomputed walk-forward trade ledger requires persisted rows")
        trade_count, net_bps = _rows_summary(
            ledger_rows, f"recomputed walk-forward fold[{fold_index}] trades"
        )
        report_fold = report_folds[fold_index]
        if (
            report_fold.get("fold_id") != computed_fold.get("fold_id")
            or report_fold.get("symbol", "").upper() != str(computed_fold.get("symbol", "")).upper()
            or report_fold.get("trades") != trade_count
            or "net_bps" not in report_fold
        ):
            raise ValueError(
                f"walk_forward report fold[{fold_index}] trade summary differs from recomputed output"
            )
        try:
            _assert_close(
                report_fold["net_bps"],
                net_bps,
                f"walk_forward report fold[{fold_index}] net bps",
            )
        except ValueError as exc:
            raise ValueError(
                f"walk_forward report fold[{fold_index}] trade summary differs from recomputed output"
            ) from exc
        summaries.append({
            "fold_id": computed_fold["fold_id"],
            "symbol": computed_fold["symbol"],
            "trades": trade_count,
            "net_bps": net_bps,
        })
    return summaries


def _forward_evidence_method(plan: dict) -> str:
    if plan.get("walk_forward_schedule", {}).get("method") == "fixed_rule_forward_raw_execution_v1":
        return "fixed_rule_forward_execution"
    return CHECKS["walk_forward"]


def _validate_continuous_forward_gate(evidence, root, context):
    """Accept computed continuous evidence, not per-fold flat summaries."""
    from analysis.strategy_factory.temporal_validation import normalize_walk_forward_schedule, walk_forward_schedule_hash

    _require_evidence_identity(evidence, "continuous forward gate")
    plan = context["plan"]
    _validate_walk_forward_schedule_plan(plan)
    schedule = normalize_walk_forward_schedule(plan["walk_forward_schedule"])
    if evidence.get("method") != _forward_evidence_method(plan):
        raise ValueError("continuous forward evidence method differs from registered strategy")
    if evidence.get("fold_schedule_sha256") != walk_forward_schedule_hash(schedule):
        raise ValueError("continuous forward evidence schedule hash mismatch")
    folds = evidence.get("folds")
    if not isinstance(folds, list) or len(folds) != len(schedule["folds"]):
        raise ValueError("continuous forward evidence must cover every scheduled fold")
    is_fixed = schedule["method"] == "fixed_rule_forward_raw_execution_v1"
    expected_refits = 0 if is_fixed else len(folds)
    if type(evidence.get("windows")) is not int or evidence["windows"] != len(folds) or type(
        evidence.get("refit_folds")
    ) is not int or evidence["refit_folds"] != expected_refits:
        raise ValueError("continuous forward refit/window counts must distinguish fixed rules from fitted models")
    for key in ("purge_bars", "embargo_bars", "label_horizon_bars", "timeframe"):
        if evidence.get(key) != schedule[key]:
            raise ValueError(f"continuous forward evidence schedule mismatch: {key}")
    for index, (fold, expected) in enumerate(zip(folds, schedule["folds"], strict=True)):
        if not isinstance(fold, dict) or type(fold.get("fold_index")) is not int or fold["fold_index"] != index:
            raise ValueError("continuous forward folds require exact enumeration")
        if type(fold.get("trades")) is not int or fold["trades"] < 0:
            raise ValueError("continuous forward folds require typed trade counts")
        for key in ("fold_id", "symbol", "train_start", "train_end_exclusive", "test_start", "test_end_exclusive"):
            if key in {"fold_id", "symbol"}:
                equal = fold.get(key) == expected[key]
            else:
                equal = _evidence_time(fold.get(key), key) == _evidence_time(expected[key], key)
            if not equal:
                raise ValueError(f"continuous forward fold boundary mismatch: {key}")
    summaries = _selected_walk_forward_replay(evidence, root, context, folds)
    total = math.fsum(row["net_bps"] for row in summaries)
    _assert_close(evidence.get("aggregate_oos_net_bps"), total, "continuous forward aggregate net")
    minimum = plan["execution"].get("walk_forward_min_net_bps")
    if not _finite_number(minimum) or minimum < 0:
        raise ValueError("continuous forward gate requires a preregistered non-negative net threshold")
    expected_status = "PASS" if total > minimum else "FAIL"
    if evidence.get("status") != expected_status:
        raise ValueError("continuous forward performance status disagrees with computed OOS threshold")


def _validate_pass_evidence(
    name: str,
    evidence: dict[str, Any],
    root: Path,
    *,
    context: dict[str, Any] | None = None,
    expected_status: str = "PASS",
) -> None:
    """Require a method-specific evidence body before accepting PASS metadata.

    Governance does not execute arbitrary producer code or independently
    recreate every research method.  It can, however, reject the more basic
    and dangerous failure mode where a PASS file contains only the copied
    identity envelope.  The producer must persist at least one non-empty
    measurement/input block named for the declared method.
    """
    markers = PASS_EVIDENCE_MARKERS[name]
    present = [
        key for key in markers
        if key in evidence and evidence.get(key) not in (None, "", [], {}, False, 0)
    ]
    if not present:
        raise ValueError(f"PASS evidence body missing method-specific measurements: {name}")
    if name == "walk_forward" and isinstance(context, dict) and context.get("plan", {}).get(
        "execution", {}
    ).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
        _validate_continuous_forward_gate(evidence, root, context)
        return
    if name in {"random_p90_beaten", "timing_controls"} and isinstance(context, dict) and isinstance(
        context.get("v2_selected_context"), dict
    ):
        _validate_v2_raw_control_gate(name, evidence, root, context)
        return
    if name in {"minimum_closed_trades", "full_pf", "recent_positive", "holdout_positive", "stress_positive", "max_drawdown"}:
        _validate_performance_gate(name, evidence, root, context)
    if name == "causality":
        checked = evidence.get("real_prefix_decisions_checked")
        if type(checked) is not int or checked <= 0:
            raise ValueError("causality PASS requires positive typed prefix decision count")
        if evidence.get("historical_receipt_proven") is not True:
            raise ValueError("causality PASS cannot claim outcome availability without historical receipt proof")
        _validate_causality_evidence(evidence, root, context)
    if name == "data_coverage":
        inputs = evidence.get("inputs")
        if not isinstance(inputs, list) or not inputs or any(not isinstance(item, dict) for item in inputs):
            raise ValueError("data_coverage PASS requires typed input coverage records")
        if evidence.get("failed_inputs") not in ([], None):
            raise ValueError("data_coverage PASS contains failed inputs")
        if isinstance(context, dict):
            plan = context["plan"]
            plan_scope = plan.get("scope")
            declared_scope = evidence.get("scope")
            if not isinstance(plan_scope, dict) or not isinstance(declared_scope, dict):
                raise ValueError("data_coverage PASS requires an evidence scope bound to the registered plan")
            for key in ("start", "end", "symbols", "timeframe"):
                if declared_scope.get(key) != plan_scope.get(key):
                    raise ValueError("data_coverage evidence scope disagrees with the registered plan")
            plan_inputs = plan.get("inputs")
            registered_inputs = [
                candidate for candidate in plan_inputs
                if isinstance(candidate, dict) and candidate.get("role") in {"data", "context"}
            ] if isinstance(plan_inputs, list) else []
            if not registered_inputs:
                raise ValueError("data_coverage PASS requires registered data/context inputs")
            registered_keys = [
                (candidate.get("path"), candidate.get("sha256"), candidate.get("role"))
                for candidate in registered_inputs
            ]
            if any(len(key) != 3 or not all(isinstance(value, str) and value for value in key) for key in registered_keys):
                raise ValueError("data_coverage registered data/context input identity is incomplete")
            if len(set(registered_keys)) != len(registered_keys):
                raise ValueError("data_coverage registered data/context inputs contain duplicates")
            observed_keys = [
                (item.get("path"), item.get("sha256"), item.get("role"))
                for item in inputs
            ]
            if any(
                len(key) != 3 or not all(isinstance(value, str) and value for value in key)
                for key in observed_keys
            ):
                raise ValueError("data_coverage input evidence identity is incomplete")
            if len(set(observed_keys)) != len(observed_keys):
                raise ValueError("data_coverage PASS contains duplicate data/context input evidence")
            if set(observed_keys) != set(registered_keys):
                raise ValueError("data_coverage PASS must cover every registered data/context input exactly once")
        covered_data_symbols: set[str] = set()
        for item in inputs:
            if item.get("status") != "PASS":
                raise ValueError("data_coverage PASS contains an input without PASS status")
            covered_data_symbols.update(_validate_data_input_content(root, item, context))
        if isinstance(context, dict):
            expected_data_symbols = {
                str(symbol).strip().upper()
                for symbol in context["plan"]["scope"].get("symbols", [])
            }
            if covered_data_symbols != expected_data_symbols:
                raise ValueError(
                    "CAPABILITY_REQUIRED: data_coverage must prove usable OHLC for every registered symbol"
                )
    if name == "ledger_arithmetic":
        rows = evidence.get("rows")
        if type(rows) is not int or rows < 0:
            raise ValueError("ledger_arithmetic PASS requires a typed non-negative reconciled row count")
        ledger_ref = _first_artifact(evidence, ("ledger_artifact", "ledger_file", "trade_artifact"))
        if not _declared_artifact(ledger_ref):
            raise ValueError("ledger_arithmetic PASS requires a hashed ledger artifact")
        if _ledger_artifact_row_count(root, ledger_ref) != rows:
            raise ValueError("ledger_arithmetic evidence row count disagrees with persisted ledger")
        for key in ("max_abs_price_error_bps", "max_abs_cost_error_bps"):
            value = evidence.get(key)
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
                raise ValueError(f"ledger_arithmetic PASS requires finite {key}")
        # The row count/error counters are only declarations.  The actual
        # price -> gross -> cost -> net reconciliation must run on the
        # hash-bound ledger before this check can be accepted as PASS.
        _validate_ledger_arithmetic_evidence(evidence, root, context)
    if name == "walk_forward":
        _require_evidence_identity(evidence, "walk_forward PASS")
        folds = evidence.get("folds")
        if not isinstance(folds, list) or not folds:
            raise ValueError("walk_forward PASS requires non-empty typed refit folds")
        for count_key in ("windows", "refit_folds"):
            count = evidence.get(count_key)
            if type(count) is not int or count <= 0 or count != len(folds):
                raise ValueError(f"walk_forward PASS {count_key} must equal the persisted fold count")
        fold_artifacts = evidence.get("fold_artifacts")
        refit_artifacts = evidence.get("refit_artifacts")
        if isinstance(fold_artifacts, list) and len(fold_artifacts) != len(folds):
            raise ValueError("walk_forward fold_artifacts list must contain exactly one artifact per fold")
        if isinstance(refit_artifacts, list) and len(refit_artifacts) != len(folds):
            raise ValueError("walk_forward refit_artifacts list must contain exactly one artifact per fold")
        purge = evidence.get("purge_bars")
        embargo = evidence.get("embargo_bars")
        if type(purge) is not int or purge < 0 or type(embargo) is not int or embargo < 0:
            raise ValueError("walk_forward PASS requires typed purge and embargo bars")
        if type(evidence.get("label_horizon_bars")) is not int or evidence["label_horizon_bars"] < 1:
            raise ValueError("walk_forward PASS requires a positive label horizon")
        timeframe = evidence.get("timeframe")
        registered_plan: dict[str, Any] | None = None
        registered_scope: dict[str, Any] | None = None
        registered_split: dict[str, Any] | None = None
        registered_execution: dict[str, Any] | None = None
        if isinstance(context, dict):
            registered_plan = context.get("plan")
            if not isinstance(registered_plan, dict):
                raise ValueError("walk_forward PASS requires the registered plan context")
            registered_scope = registered_plan.get("scope")
            registered_split = registered_plan.get("split")
            registered_execution = registered_plan.get("execution")
            if not all(isinstance(value, dict) for value in (registered_scope, registered_split, registered_execution)):
                raise ValueError("walk_forward PASS requires registered scope/split/execution metadata")
            registered_timeframe = registered_scope.get("timeframe")
            if timeframe != registered_timeframe:
                raise ValueError("walk_forward timeframe disagrees with the registered plan")
            registered_bar_seconds = {"1h": 3600, "5m": 300}.get(registered_timeframe)
            if registered_bar_seconds is None:
                raise ValueError("walk_forward registered timeframe is unsupported")
            registered_purge = registered_split.get("purge_bars")
            registered_embargo = registered_split.get("embargo_bars")
            registered_horizon = registered_execution.get("max_label_horizon_bars")
            if (
                type(registered_purge) is not int
                or type(registered_embargo) is not int
                or type(registered_horizon) is not int
                or purge != registered_purge
                or embargo != registered_embargo
                or evidence["label_horizon_bars"] != registered_horizon
            ):
                raise ValueError("walk_forward purge/embargo/horizon disagree with the registered plan")
        bar_seconds = evidence.get("bar_interval_seconds")
        if bar_seconds is None:
            bar_seconds = {"1h": 3600, "5m": 300}.get(timeframe, 3600)
        if type(bar_seconds) is not int or bar_seconds <= 0:
            raise ValueError("walk_forward PASS requires a positive bar interval")
        if registered_scope is not None and bar_seconds != {"1h": 3600, "5m": 300}.get(registered_scope.get("timeframe")):
            raise ValueError("walk_forward bar interval disagrees with the registered plan")
        registered_symbols = {
            symbol.upper()
            for symbol in (registered_scope or {}).get("symbols", [])
            if isinstance(symbol, str) and symbol.strip()
        }
        registered_start = (
            _evidence_time(registered_scope["start"], "walk_forward registered scope.start")
            if registered_scope is not None
            else None
        )
        registered_end = (
            _evidence_time(registered_scope["end"], "walk_forward registered scope.end")
            if registered_scope is not None
            else None
        )
        evaluation_start = (
            _evidence_time(registered_split["evaluation_start"], "walk_forward registered evaluation_start")
            if registered_split is not None
            else None
        )
        holdout_start = (
            _evidence_time(registered_split["holdout_start"], "walk_forward registered holdout_start")
            if registered_split is not None and registered_split.get("holdout_start") is not None
            else None
        )
        windows: dict[str, list[tuple[datetime, datetime]]] = {}
        refit_ids: set[str] = set()
        fold_ids: set[str] = set()
        fold_net_returns: list[float] = []
        for fold_index, fold in enumerate(folds):
            if not isinstance(fold, dict):
                raise ValueError("walk_forward PASS contains a malformed fold")
            declared_fold_index = fold.get("fold_index", fold.get("index"))
            if type(declared_fold_index) is not int or declared_fold_index != fold_index:
                raise ValueError("walk_forward PASS requires explicit enumerated fold indices")
            if type(fold.get("train_rows")) is not int or fold["train_rows"] <= 0:
                raise ValueError("walk_forward PASS requires positive train row counts")
            if type(fold.get("trades")) is not int or fold["trades"] < 0:
                raise ValueError("walk_forward PASS requires typed fold trade counts")
            train_start = _evidence_time(fold.get("train_start"), "walk_forward train_start")
            train_end = _evidence_time(fold.get("train_end"), "walk_forward train_end")
            test_start = _evidence_time(fold.get("test_start"), "walk_forward test_start")
            test_end = _evidence_time(fold.get("test_end"), "walk_forward test_end")
            if not train_start < train_end <= test_start < test_end:
                raise ValueError("walk_forward PASS contains non-chronological train/test bounds")
            fold_symbol = fold.get("symbol")
            if not isinstance(fold_symbol, str) or not fold_symbol.strip():
                raise ValueError("walk_forward PASS requires an explicit fold symbol")
            fold_symbol = fold_symbol.upper()
            if registered_scope is not None and fold_symbol not in registered_symbols and fold_symbol != "__ALL__":
                raise ValueError("walk_forward fold symbol is outside the registered scope")
            if registered_start is not None and (
                train_start < registered_start
                or test_start < (evaluation_start or registered_start)
                or test_end > (holdout_start or registered_end)
                or test_end > registered_end
            ):
                raise ValueError("walk_forward fold is outside the registered evaluation/holdout scope")
            fold_purge = fold.get("purge_bars", purge)
            fold_embargo = fold.get("embargo_bars", embargo)
            if type(fold_purge) is not int or fold_purge < evidence["label_horizon_bars"]:
                raise ValueError("walk_forward PASS purge is shorter than the label horizon")
            if type(fold_embargo) is not int or fold_embargo < 0:
                raise ValueError("walk_forward PASS contains invalid fold embargo")
            if registered_split is not None and (fold_purge != purge or fold_embargo != embargo):
                raise ValueError("walk_forward fold purge/embargo disagree with the registered plan")
            gap_seconds = (test_start - train_end).total_seconds()
            required_gap_seconds = (fold_purge + fold_embargo) * bar_seconds
            if gap_seconds <= 0:
                raise ValueError("walk_forward PASS requires a non-zero purge/embargo temporal gap")
            if gap_seconds + 1e-9 < required_gap_seconds:
                raise ValueError("walk_forward PASS temporal gap is shorter than purge and embargo")
            refit = fold.get("refit") or fold.get("refit_evidence")
            if not isinstance(refit, dict) or refit.get("status") != "PASS":
                raise ValueError("walk_forward PASS requires explicit refit evidence")
            refit_id = refit.get("model_hash") or refit.get("refit_id") or refit.get("model_id")
            if not isinstance(refit_id, str) or not refit_id.strip() or refit_id in refit_ids:
                raise ValueError("walk_forward PASS requires unique refit identities")
            fold_id = fold.get("fold_id", fold.get("id"))
            if fold_id is not None:
                if not isinstance(fold_id, str) or not fold_id.strip() or fold_id in fold_ids:
                    raise ValueError("walk_forward PASS requires unique fold identities")
                fold_ids.add(fold_id)

            result_ref = _first_artifact(
                fold, ("result_artifact", "fold_artifact", "artifact", "rows_artifact", "test_artifact")
            )
            if result_ref is None:
                if isinstance(fold_artifacts, list):
                    result_ref = _indexed_artifact(
                        fold_artifacts,
                        fold_index,
                        "walk_forward fold_artifacts",
                        ("fold_index", "index"),
                        len(folds),
                    )
                elif isinstance(fold_artifacts, dict):
                    fold_key = fold.get("fold_id", fold.get("id", str(fold_index)))
                    result_ref = fold_artifacts.get(str(fold_key))
            if not _declared_artifact(result_ref):
                raise ValueError("walk_forward PASS requires identity-bound fold result artifacts")
            result = _identity_artifact(root, result_ref, evidence, "walk_forward fold result artifact")
            if result.get("status") not in (None, "PASS"):
                raise ValueError("walk_forward fold result artifact must report PASS")
            for key in ("candidate_id", "candidate_version", "registration_hash"):
                if result.get(key) != evidence[key]:
                    raise ValueError(f"walk_forward fold result artifact identity mismatch: {key}")
            if "fold_id" in result and "fold_id" in fold and result["fold_id"] != fold["fold_id"]:
                raise ValueError("walk_forward fold result artifact identity mismatch: fold_id")
            for key in ("train_rows",):
                if key in result:
                    if type(result[key]) is not int or result[key] <= 0 or result[key] != fold[key]:
                        raise ValueError("walk_forward fold result artifact disagrees with train rows")
            result_rows = _persisted_rows(
                result, "walk_forward fold result artifact", ("test_rows", "test_trades", "rows", "trades", "events")
            )
            previous_test_time: datetime | None = None
            for row_index, row in enumerate(result_rows):
                test_time = _row_time(row, f"walk_forward fold {fold_index} test row[{row_index}]")
                if not test_start <= test_time < test_end:
                    raise ValueError("walk_forward test row is outside its test window")
                if previous_test_time is not None and test_time <= previous_test_time:
                    raise ValueError("walk_forward test rows must be strictly chronological")
                previous_test_time = test_time
            result_trade_count, result_net_bps = _rows_summary(result_rows, "walk_forward fold result rows")
            if fold["trades"] != result_trade_count:
                raise ValueError("walk_forward fold result artifact disagrees with fold trade count")
            for key in ("trades", "trade_count"):
                if key in result and (type(result[key]) is not int or result[key] != result_trade_count):
                    raise ValueError("walk_forward fold result artifact disagrees with persisted trade rows")
            for key in ("net_bps", "net_return_bps", "pnl_bps"):
                if key in result:
                    _assert_close(result[key], result_net_bps, "walk_forward fold result net bps")
            if "net_bps" in fold:
                _assert_close(fold["net_bps"], result_net_bps, "walk_forward fold net bps")
            fold_net_returns.append(result_net_bps)

            refit_ref = _first_artifact(refit, ("artifact", "refit_artifact", "evidence"))
            if refit_ref is None:
                if isinstance(refit_artifacts, list):
                    refit_ref = _indexed_artifact(
                        refit_artifacts,
                        fold_index,
                        "walk_forward refit_artifacts",
                        ("refit_index", "fold_index", "index"),
                        len(folds),
                    )
                elif isinstance(refit_artifacts, dict):
                    refit_ref = refit_artifacts.get(refit_id) or refit_artifacts.get(str(fold_index))
            if not _declared_artifact(refit_ref):
                raise ValueError("walk_forward PASS requires identity-bound refit artifacts")
            refit_payload = _identity_artifact(root, refit_ref, evidence, "walk_forward refit artifact")
            if refit_payload.get("status") not in (None, "PASS"):
                raise ValueError("walk_forward refit artifact must report PASS")
            persisted_refit_id = refit_payload.get("model_hash") or refit_payload.get("refit_id") or refit_payload.get("model_id")
            if persisted_refit_id != refit_id:
                raise ValueError("walk_forward refit artifact identity mismatch")
            _validate_refit_artifact(
                refit_payload,
                fold,
                label=f"walk_forward refit artifact {fold_index}",
                bar_seconds=bar_seconds,
            )
            refit_ids.add(refit_id)
            symbol = str(fold.get("symbol", "__all__"))
            windows.setdefault(symbol, []).append((test_start, test_end))
        for values in windows.values():
            values.sort()
            if any(previous_end > current_start for (_, previous_end), (current_start, _) in zip(values, values[1:])):
                raise ValueError("walk_forward PASS contains overlapping test windows")
        aggregate_oos_net_bps = math.fsum(fold_net_returns)
        declared_oos_net = evidence.get("aggregate_oos_net_bps")
        if declared_oos_net is not None:
            _assert_close(declared_oos_net, aggregate_oos_net_bps, "walk_forward aggregate OOS net")
        minimum_oos_net = 0.0
        plan = context.get("plan") if isinstance(context, dict) else None
        execution = plan.get("execution") if isinstance(plan, dict) else None
        if isinstance(context, dict) and (
            not isinstance(execution, dict) or "walk_forward_min_net_bps" not in execution
        ):
            raise ValueError("walk_forward PASS requires a preregistered net-return threshold")
        if isinstance(execution, dict):
            minimum_oos_net = execution["walk_forward_min_net_bps"]
            if not _finite_number(minimum_oos_net) or float(minimum_oos_net) < 0.0:
                raise ValueError("walk_forward requires a finite preregistered non-negative net-return threshold")
            minimum_oos_net = float(minimum_oos_net)
        if aggregate_oos_net_bps <= minimum_oos_net:
            raise ValueError("walk_forward OOS net return does not exceed its acceptance threshold")
        # Lock the report's fold boundaries to the immutable schedule before
        # checking replay capability. A submitted schedule/hash is provenance,
        # not proof that an adapter executed those raw windows.
        if registered_plan is not None:
            from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash

            schedule = registered_plan.get("walk_forward_schedule")
            if not isinstance(schedule, dict):
                raise ValueError(
                    "CAPABILITY_REQUIRED: end-to-end replay from registered raw inputs requires "
                    "an immutable walk_forward_schedule in the registered plan"
                )
            schedule_hash = schedule.get("schedule_sha256")
            if (
                not isinstance(schedule_hash, str)
                or walk_forward_schedule_hash(schedule) != schedule_hash
                or evidence.get("fold_schedule_sha256") != schedule_hash
            ):
                raise ValueError("walk_forward evidence does not match the registered fold schedule hash")
            scheduled_folds = schedule["folds"]
            if len(scheduled_folds) != len(folds):
                raise ValueError("walk_forward evidence fold count differs from the registered schedule")
            for fold_index, (fold, scheduled) in enumerate(zip(folds, scheduled_folds, strict=True)):
                expected = {
                    "fold_id": scheduled["fold_id"],
                    "symbol": scheduled["symbol"],
                    "scheduled_train_start": scheduled["train_start"],
                    "scheduled_train_end_exclusive": scheduled["train_end_exclusive"],
                    "test_start": scheduled["test_start"],
                    "test_end": scheduled["test_end_exclusive"],
                }
                for key, value in expected.items():
                    actual = fold.get(key)
                    if key in {"scheduled_train_start", "scheduled_train_end_exclusive", "test_start", "test_end"}:
                        actual = _evidence_time(actual, f"walk_forward fold[{fold_index}].{key}").isoformat()
                        value = _evidence_time(value, f"registered walk_forward fold[{fold_index}].{key}").isoformat()
                    if actual != value:
                        raise ValueError(
                            f"walk_forward fold[{fold_index}] {key} differs from the registered schedule"
                        )

        if not isinstance(context, dict):
            _walk_forward_capability_required("registered selected-trial context is unavailable")
        if isinstance(context.get("v2_selected_context"), dict):
            _walk_forward_capability_required(
                "legacy flat-fold evidence is diagnostic only; a newly registered continuous lifecycle is required"
            )
        _selected_walk_forward_replay(evidence, root, context, folds)
    if name == "monte_carlo":
        _require_evidence_identity(evidence, "monte_carlo PASS")
        runs = evidence.get("runs")
        seed = evidence.get("seed")
        if type(runs) is not int or runs <= 0 or type(seed) is not int:
            raise ValueError("monte_carlo PASS requires positive runs and an integer seed")
        if evidence.get("resampling_unit") != "calendar_block" or type(evidence.get("block_length_bars")) is not int or evidence["block_length_bars"] < 1:
            raise ValueError("monte_carlo PASS requires persisted path results with calendar-block resampling metadata")

        path_points: list[list[dict[str, Any]]] = []
        path_payloads: list[dict[str, Any]] = []
        path_artifacts = evidence.get("path_artifacts")
        paths_ref = _first_artifact(
            evidence,
            (
                "paths_artifact",
                "path_results_artifact",
                "simulation_artifact",
                "results_artifact",
                "monte_carlo_artifact",
                "source_artifact",
                "artifact",
                "source",
            ),
        )
        if "paths" in evidence and isinstance(evidence["paths"], list) and not all(
            _declared_artifact(ref) for ref in evidence["paths"]
        ):
            raise ValueError("monte_carlo PASS requires inline paths to be artifact references")
        if isinstance(path_artifacts, list):
            if len(path_artifacts) != runs or any(not _declared_artifact(ref) for ref in path_artifacts):
                raise ValueError("monte_carlo PASS requires one identity-bound path artifact per run")
            for index, path_ref in enumerate(path_artifacts):
                payload = _identity_artifact(root, path_ref, evidence, f"monte_carlo path artifact {index}")
                for key in ("runs", "seed", "resampling_unit", "block_length_bars"):
                    if key in payload and payload[key] != evidence[key]:
                        raise ValueError(f"monte_carlo path artifact disagrees with {key}")
                path_payloads.append(payload)
                raw_path = payload.get("points") or payload.get("path") or payload.get("mark_to_market")
                path_points.append(_timeline_from_value(raw_path, f"monte_carlo path {index}"))
        elif paths_ref is not None:
            payload = _identity_artifact(root, paths_ref, evidence, "monte_carlo paths artifact")
            for key in ("runs", "seed", "resampling_unit", "block_length_bars"):
                if key in payload and payload[key] != evidence[key]:
                    raise ValueError(f"monte_carlo paths artifact disagrees with {key}")
            raw_paths = payload.get("paths") or payload.get("path_results") or payload.get("runs_results")
            if not isinstance(raw_paths, list) or len(raw_paths) != runs:
                raise ValueError("monte_carlo PASS requires persisted path results: one path per run")
            path_payloads.append(payload)
            for index, path in enumerate(raw_paths):
                path_points.append(_timeline_from_value(path, f"monte_carlo path {index}"))
        elif isinstance(evidence.get("paths"), list) and all(_declared_artifact(ref) for ref in evidence["paths"]):
            if len(evidence["paths"]) != runs:
                raise ValueError("monte_carlo PASS requires persisted path results: one path per run")
            for index, path_ref in enumerate(evidence["paths"]):
                payload = _identity_artifact(root, path_ref, evidence, f"monte_carlo path artifact {index}")
                path_payloads.append(payload)
                raw_path = payload.get("points") or payload.get("path") or payload.get("mark_to_market")
                path_points.append(_timeline_from_value(raw_path, f"monte_carlo path {index}"))
        else:
            raise ValueError("monte_carlo PASS requires identity-bound persisted path artifacts")

        grid_ref = _first_artifact(
            evidence, ("mark_to_market_grid_artifact", "grid_artifact", "mark_to_market_artifact", "mark_to_market_grid")
        )
        grid_value: Any = None
        if grid_ref is not None:
            grid_payload = _identity_artifact(root, grid_ref, evidence, "monte_carlo mark-to-market grid artifact")
            if grid_payload.get("status") not in (None, "PASS"):
                raise ValueError("monte_carlo mark-to-market grid artifact must report PASS")
            grid_value = grid_payload
        elif path_payloads and isinstance(path_payloads[0].get("mark_to_market_grid"), (dict, list)):
            grid_value = path_payloads[0]["mark_to_market_grid"]
        if grid_value is None:
            raise ValueError("monte_carlo PASS requires an identity-bound mark-to-market grid artifact")
        try:
            grid_points = _timeline_from_value(grid_value, "monte_carlo mark-to-market grid")
        except ValueError as exc:
            raise ValueError(f"monte_carlo PASS requires persisted path results with a mark-to-market grid: {exc}") from exc
        grid_times = [instant(point.get("time", point.get("timestamp"))) for point in grid_points]
        for index, path in enumerate(path_points):
            try:
                path_times = [instant(point.get("time", point.get("timestamp"))) for point in path]
                if path_times != grid_times:
                    raise ValueError("path timestamps disagree with the mark-to-market grid")
            except ValueError as exc:
                raise ValueError(f"monte_carlo PASS requires persisted path results: {exc}") from exc
        _validate_monte_carlo_derivation(evidence, root, path_points, path_payloads, runs, context=context)
        finals: list[float] = []
        drawdowns: list[float] = []
        for index, points in enumerate(path_points):
            final_bps, max_drawdown = _equity_summary(points, f"monte_carlo path {index}")
            finals.append(final_bps)
            drawdowns.append(max_drawdown)
            payload = path_payloads[index] if len(path_payloads) == runs else {}
            for key, computed in (("final_bps", final_bps), ("net_bps", final_bps), ("max_drawdown_bps", max_drawdown)):
                if key in payload:
                    _assert_close(payload[key], computed, f"monte_carlo path {index} {key}")
        if not _finite_number(evidence.get("p05_final_bps")) or not _finite_number(evidence.get("max_drawdown_p95")):
            raise ValueError("monte_carlo PASS requires recomputable p05 final and p95 drawdown summaries")
        _assert_close(evidence["p05_final_bps"], _quantile(finals, 0.05, "monte_carlo final returns"), "monte_carlo p05 final")
        _assert_close(evidence["max_drawdown_p95"], _quantile(drawdowns, 0.95, "monte_carlo drawdowns"), "monte_carlo p95 drawdown")
        if "ruin_probability" in evidence:
            threshold = evidence.get("ruin_threshold_bps")
            if not _finite_number(threshold) or not 0.0 <= float(evidence["ruin_probability"]) <= 1.0:
                raise ValueError("monte_carlo PASS requires a finite ruin threshold and probability")
            ruined = 0
            for points in path_points:
                baseline = float(points[0].get("equity", points[0].get("equity_bps")))
                if min(float(point.get("equity", point.get("equity_bps"))) - baseline for point in points) <= float(threshold):
                    ruined += 1
            _assert_close(evidence["ruin_probability"], ruined / runs, "monte_carlo ruin probability")
        plan = context.get("plan") if isinstance(context, dict) else None
        execution = plan.get("execution") if isinstance(plan, dict) else None
        max_drawdown_p95_limit = (
            execution.get("monte_carlo_max_drawdown_p95_bps")
            if isinstance(execution, dict)
            else None
        )
        if not _finite_number(max_drawdown_p95_limit) or float(max_drawdown_p95_limit) < 0.0:
            raise ValueError("monte_carlo requires a preregistered non-negative p95 drawdown limit")
        economically_accepted = (
            float(evidence["p05_final_bps"]) > 0.0
            and float(evidence["max_drawdown_p95"]) <= float(max_drawdown_p95_limit) + 1e-9
        )
        if expected_status == "PASS" and not economically_accepted:
            raise ValueError("monte_carlo economic gate failed: p05 must be positive and p95 drawdown within the registered limit")
        if expected_status == "FAIL" and economically_accepted:
            raise ValueError("monte_carlo FAIL contradicts the registered p05/drawdown acceptance limits")
    if name == "timing_controls":
        _require_evidence_identity(evidence, "timing_controls PASS")
        scenarios = evidence.get("scenarios")
        required = evidence.get("required_scenarios")
        if not isinstance(scenarios, dict) or not scenarios:
            raise ValueError("timing_controls PASS requires typed scenario results")
        if not isinstance(required, list) or len(required) < 2 or any(not isinstance(item, str) or not item for item in required):
            raise ValueError("timing_controls PASS requires a non-empty scenario roster")
        if any(item not in scenarios or not isinstance(scenarios[item], dict) for item in required):
            raise ValueError("timing_controls PASS contains a missing or malformed scenario")
        if len(set(required)) != len(required):
            raise ValueError("timing_controls PASS requires unique scenario identities")
        comparison_ref = _first_artifact(
            evidence, ("control_comparison_artifact", "comparison_artifact", "control_artifact")
        )
        if comparison_ref is None and _declared_artifact(evidence.get("control_comparison")):
            comparison_ref = evidence["control_comparison"]
        if comparison_ref is None:
            raise ValueError("timing_controls PASS requires an identity-bound control comparison artifact")
        comparison = _identity_artifact(root, comparison_ref, evidence, "timing_controls control comparison artifact")
        if comparison.get("status") != "PASS":
            raise ValueError("timing_controls control comparison artifact must report PASS")
        compared = comparison.get("required_scenarios") or comparison.get("scenarios") or comparison.get("scenario_ids")
        if isinstance(compared, dict):
            compared = list(compared)
        if compared is not None and (not isinstance(compared, list) or set(compared) != set(required)):
            raise ValueError("timing_controls control comparison artifact has incomplete scenario coverage")
        masks: set[str] = set()
        roles: dict[str, str] = {}
        scenario_trade_ids: dict[str, list[str]] = {}
        scenario_rows_by_id: dict[str, list[dict[str, Any]]] = {}
        scenario_derivations: dict[str, dict[str, Any]] = {}
        for item in required:
            result = scenarios[item]
            role = result.get("control_kind", result.get("role", result.get("scenario_role")))
            if role not in TIMING_SCENARIO_ROLES or role in roles:
                raise ValueError("timing_controls PASS requires one uniquely typed base, shifted, and random scenario")
            roles[role] = item
            if type(result.get("latency_bars")) is not int or result["latency_bars"] < 0:
                raise ValueError("timing_controls PASS requires typed latency bars")
            if type(result.get("non_comparable_count", 0)) is not int or result.get("non_comparable_count", 0) != 0:
                raise ValueError("timing_controls PASS requires complete comparable scenarios")

            scenario_ref = _first_artifact(
                result, ("artifact", "scenario_artifact", "rows_artifact", "result_artifact")
            )
            if scenario_ref is None:
                scenario_artifacts = evidence.get("scenario_artifacts")
                if isinstance(scenario_artifacts, dict):
                    scenario_ref = scenario_artifacts.get(item)
            if not _declared_artifact(scenario_ref):
                raise ValueError("timing_controls PASS requires identity-bound scenario artifacts")
            scenario = _identity_artifact(root, scenario_ref, evidence, f"timing_controls {item} scenario artifact")
            if scenario.get("status") not in (None, "PASS"):
                raise ValueError(f"timing_controls {item} scenario artifact must report PASS")
            if scenario.get("scenario_id") != item:
                raise ValueError(f"timing_controls {item} scenario artifact identity mismatch: scenario_id")
            if type(scenario.get("latency_bars")) is not int or scenario["latency_bars"] != result["latency_bars"]:
                raise ValueError(f"timing_controls {item} scenario artifact disagrees with latency")
            rows = _persisted_rows(
                scenario,
                f"timing_controls {item} scenario artifact",
                ("rows", "trades", "trade_rows", "closed_trades", "events"),
            )
            row_ids = [_row_trade_id(row, f"timing_controls {item} row[{index}]") for index, row in enumerate(rows)]
            if len(set(row_ids)) != len(row_ids):
                raise ValueError(f"timing_controls {item} scenario rows contain duplicate trade identities")
            for index, row in enumerate(rows):
                _row_time(row, f"timing_controls {item} row[{index}]")
            trade_ids_sha256 = hashlib.sha256("\n".join(row_ids).encode()).hexdigest()
            if result.get("trade_ids_sha256") != trade_ids_sha256 or scenario.get("trade_ids_sha256") != trade_ids_sha256:
                raise ValueError(f"timing_controls {item} scenario trade identity hash disagrees with rows")
            derivation_ref = _first_artifact(scenario, ("derivation_artifact", "transformation_artifact"))
            if not _declared_artifact(derivation_ref):
                raise ValueError(f"timing_controls {item} requires a persisted timing derivation artifact")
            derivation = _identity_artifact(root, derivation_ref, evidence, f"timing_controls {item} derivation artifact")
            if derivation.get("status") != "PASS" or derivation.get("scenario_id") != item or derivation.get("control_kind") != role:
                raise ValueError(f"timing_controls {item} derivation artifact is not identity-bound")
            source_ids = derivation.get("source_trade_ids")
            target_ids = derivation.get("target_trade_ids")
            if (
                not isinstance(source_ids, list) or not source_ids or any(not isinstance(value, str) or not value for value in source_ids)
                or len(set(source_ids)) != len(source_ids)
                or not isinstance(target_ids, list) or target_ids != row_ids
            ):
                raise ValueError(f"timing_controls {item} derivation artifact has incomplete trade identity coverage")
            if derivation.get("target_trade_ids_sha256") != trade_ids_sha256:
                raise ValueError(f"timing_controls {item} derivation artifact target identity hash disagrees")
            scenario_trade_ids[item] = row_ids
            scenario_rows_by_id[item] = rows
            scenario_derivations[item] = derivation
            for row_index, row in enumerate(rows):
                execution_time = _row_time_from_keys(
                    row,
                    ("actual_entry_time", "entry_time", "execution_time"),
                    f"timing_controls {item} row[{row_index}] execution",
                )
                outcome_time = _row_time_from_keys(
                    row,
                    ("actual_exit_time", "exit_time", "outcome_time"),
                    f"timing_controls {item} row[{row_index}] outcome",
                )
                if outcome_time < execution_time:
                    raise ValueError(f"timing_controls {item} trade closes before entry")
            trade_count, net_bps = _rows_summary(rows, f"timing_controls {item} scenario rows")
            if type(result.get("trade_count")) is not int or result["trade_count"] != trade_count:
                raise ValueError(f"timing_controls {item} scenario summary disagrees with persisted rows")
            if not _finite_number(result.get("net_bps")):
                raise ValueError("timing_controls PASS requires finite scenario returns")
            _assert_close(result["net_bps"], net_bps, f"timing_controls {item} scenario net bps")
            for key in ("trade_count", "net_bps", "net_return_bps", "pnl_bps"):
                if key in scenario:
                    if key == "trade_count":
                        if type(scenario[key]) is not int or scenario[key] != trade_count:
                            raise ValueError(f"timing_controls {item} persisted trade count disagrees with rows")
                    else:
                        _assert_close(scenario[key], net_bps, f"timing_controls {item} persisted {key}")
            if type(scenario.get("non_comparable_count", 0)) is not int or scenario.get("non_comparable_count", 0) != result.get("non_comparable_count", 0):
                raise ValueError(f"timing_controls {item} persisted comparable count disagrees with evidence")
            if scenario.get("non_comparable_count", 0) != 0:
                raise ValueError(f"timing_controls {item} persisted scenario is not fully comparable")
            mask_hash = scenario.get("signal_mask_sha256")
            if not isinstance(mask_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", mask_hash):
                raise ValueError("timing_controls PASS requires a persisted signal-mask identity")
            if result.get("signal_mask_sha256") != mask_hash:
                raise ValueError("timing_controls scenario summary disagrees with persisted signal-mask identity")
            masks.add(mask_hash)
        if set(roles) != TIMING_SCENARIO_ROLES:
            raise ValueError("timing_controls PASS requires base, shifted, and random scenarios")
        comparisons = comparison.get("comparisons")
        if isinstance(comparisons, dict):
            comparisons = [dict(value, scenario_id=key) if isinstance(value, dict) else value for key, value in comparisons.items()]
        if not isinstance(comparisons, list) or len(comparisons) != len(required) or any(not isinstance(item, dict) for item in comparisons):
            raise ValueError("timing_controls PASS requires persisted per-scenario comparisons")
        by_scenario = {item.get("scenario_id"): item for item in comparisons}
        if set(by_scenario) != set(required):
            raise ValueError("timing_controls control comparisons have incomplete scenario coverage")
        base_id = roles["base"]
        if comparison.get("base_scenario_id") != base_id:
            raise ValueError("timing_controls control comparison has no persisted base scenario identity")
        if comparison.get("comparison_basis") != "persisted_scenario_rows":
            raise ValueError("timing_controls control comparison is not based on persisted scenario rows")
        base_net_bps = scenarios[base_id]["net_bps"]
        for scenario_id, item in by_scenario.items():
            if type(item.get("trade_count")) is not int or item["trade_count"] != scenarios[scenario_id]["trade_count"]:
                raise ValueError("timing_controls control comparison disagrees with persisted trade counts")
            _assert_close(item.get("net_bps"), scenarios[scenario_id]["net_bps"], "timing_controls comparison net bps")
            _assert_close(item.get("base_net_bps"), base_net_bps, "timing_controls comparison base net bps")
            if item.get("trade_ids_sha256") != hashlib.sha256("\n".join(scenario_trade_ids[scenario_id]).encode()).hexdigest():
                raise ValueError("timing_controls comparison trade identity hash disagrees")
            if "delta_vs_base_bps" not in item:
                raise ValueError("timing_controls control comparison requires delta versus base")
            _assert_close(item["delta_vs_base_bps"], scenarios[scenario_id]["net_bps"] - base_net_bps, "timing_controls comparison delta")
            if scenario_id != base_id and scenarios[scenario_id]["net_bps"] > base_net_bps + 1e-6:
                raise ValueError("timing_controls PASS is contradicted by a better shifted/random scenario")
        base_ids = scenario_trade_ids[base_id]
        bar_seconds = evidence.get("bar_seconds")
        if type(bar_seconds) is not int or bar_seconds <= 0:
            raise ValueError("timing_controls PASS requires a positive bar_seconds contract")
        timing_seed = evidence.get("random_seed", evidence.get("seed"))
        if type(timing_seed) is not int:
            raise ValueError("timing_controls PASS requires a typed randomization seed contract")
        base_rows_by_id = {
            _row_trade_id(row, f"timing_controls {base_id} base row"): row
            for row in scenario_rows_by_id[base_id]
        }
        base_execution_times = {
            trade_id: _row_time_from_keys(row, ("actual_entry_time", "entry_time", "execution_time"), f"timing_controls {base_id} {trade_id} execution")
            for trade_id, row in base_rows_by_id.items()
        }
        if isinstance(context, dict):
            plan = context.get("plan")
            registered_ledger_ref = context.get("registered_ledger_ref")
            if not isinstance(plan, dict):
                raise ValueError("timing_controls PASS requires the registered plan")
            if not _declared_artifact(registered_ledger_ref):
                raise ValueError("timing_controls PASS requires the registered report ledger")
            plan_seed = plan.get("seed")
            if type(plan_seed) is not int or timing_seed != plan_seed:
                raise ValueError("timing_controls randomization seed is not the registered plan seed")
            plan_bar_seconds = _plan_bar_seconds(plan, "timing_controls")
            if bar_seconds != plan_bar_seconds:
                raise ValueError("timing_controls bar cadence disagrees with the registered plan")
            execution = plan.get("execution")
            if not isinstance(execution, dict) or type(execution.get("entry_latency_bars")) is not int or execution["entry_latency_bars"] < 0:
                raise ValueError("registered plan is missing entry_latency_bars for timing controls")
            if scenarios[base_id]["latency_bars"] != execution["entry_latency_bars"]:
                raise ValueError("timing_controls base latency disagrees with the registered execution profile")
            planned_window_id = execution.get("timing_source_window_id", "full_scope")
            expected_start, expected_end, _ = _registered_named_window(
                context, "timing_controls", planned_window_id
            )
            for scenario_id, scenario_rows in scenario_rows_by_id.items():
                for row_index, row in enumerate(scenario_rows):
                    exit_time = _row_time_from_keys(
                        row,
                        ("actual_exit_time", "exit_time", "outcome_time"),
                        f"timing_controls {scenario_id} row[{row_index}] actual exit",
                    )
                    available_at = _row_time_from_keys(
                        row,
                        ("outcome_available_at",),
                        f"timing_controls {scenario_id} row[{row_index}] outcome availability",
                    )
                    if available_at < exit_time:
                        raise ValueError("timing_controls outcome availability precedes actual exit")
                    if not expected_start <= available_at <= expected_end:
                        raise ValueError("timing_controls scenario outcome availability is outside the registered scope")
            timing_scope = evidence.get("timing_scope")
            if not isinstance(timing_scope, dict):
                raise ValueError("timing_controls PASS requires the registered timing scope")
            if timing_scope.get("window_id", timing_scope.get("id")) != planned_window_id:
                raise ValueError("timing_controls scope is not the registered plan window")
            declared_start = _evidence_time(timing_scope.get("start"), "timing_controls scope.start")
            declared_end = _evidence_time(timing_scope.get("end"), "timing_controls scope.end")
            if declared_start != expected_start or declared_end != expected_end:
                raise ValueError("timing_controls scope is outside the registered plan window")
            registered_rows = _ledger_rows(root, registered_ledger_ref, "timing_controls registered ledger")
            registered_by_id: dict[str, dict[str, Any]] = {}
            for index, row in enumerate(registered_rows):
                if not isinstance(row, dict):
                    raise ValueError("timing_controls registered ledger contains a malformed row")
                trade_id = _row_trade_id(row, f"timing_controls registered ledger[{index}]")
                if trade_id in registered_by_id:
                    raise ValueError("timing_controls registered ledger contains duplicate trade identities")
                signal_time = _row_time(row, f"timing_controls registered ledger[{index}]")
                execution_time = _row_time_from_keys(
                    row,
                    ("actual_entry_time", "entry_time", "execution_time"),
                    f"timing_controls registered {trade_id} execution",
                )
                exit_time = _row_time_from_keys(
                    row,
                    ("actual_exit_time", "exit_time", "outcome_time"),
                    f"timing_controls registered {trade_id} actual exit",
                )
                outcome_time = _row_time_from_keys(
                    row,
                    ("outcome_available_at",),
                    f"timing_controls registered {trade_id} outcome availability",
                )
                if signal_time > execution_time:
                    raise ValueError("timing_controls registered execution precedes signal availability")
                if exit_time < execution_time:
                    raise ValueError("timing_controls registered trade closes before entry")
                if outcome_time < exit_time:
                    raise ValueError("timing_controls registered outcome availability precedes actual exit")
                if expected_start <= signal_time < expected_end:
                    if not expected_start <= execution_time < expected_end or not expected_start <= outcome_time <= expected_end:
                        raise ValueError("timing_controls registered execution/outcome is outside the registered scope")
                    registered_by_id[trade_id] = row
            if set(base_rows_by_id) != set(registered_by_id):
                raise ValueError("timing_controls base scenario does not cover the registered execution ledger exactly")
            for trade_id, base_row in base_rows_by_id.items():
                registered_row = registered_by_id[trade_id]
                if _row_time(base_row, f"timing_controls base {trade_id} signal") != _row_time(
                    registered_row, f"timing_controls registered {trade_id} signal"
                ):
                    raise ValueError("timing_controls base signal time disagrees with the registered ledger")
                registered_time = _row_time_from_keys(
                    registered_row,
                    ("actual_entry_time", "entry_time", "execution_time"),
                    f"timing_controls registered {trade_id} execution",
                )
                if base_execution_times[trade_id] != registered_time:
                    raise ValueError("timing_controls base execution time disagrees with the registered ledger")
                if not math.isclose(
                    _row_measurement(base_row, f"timing_controls base {trade_id}"),
                    _row_measurement(registered_row, f"timing_controls registered {trade_id}"),
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                ):
                    raise ValueError("timing_controls base return disagrees with the registered ledger")
            for scenario_id, scenario_rows in scenario_rows_by_id.items():
                for row_index, row in enumerate(scenario_rows):
                    execution_time = _row_time_from_keys(
                        row,
                        ("actual_entry_time", "entry_time", "execution_time"),
                        f"timing_controls {scenario_id} row[{row_index}] execution",
                    )
                    outcome_time = _row_time_from_keys(
                        row,
                        ("actual_exit_time", "outcome_available_at", "exit_time", "outcome_time"),
                        f"timing_controls {scenario_id} row[{row_index}] outcome",
                    )
                    if not expected_start <= execution_time < expected_end or not expected_start <= outcome_time <= expected_end:
                        raise ValueError(f"timing_controls {scenario_id} execution/outcome is outside the registered scope")
        for role, scenario_id in roles.items():
            derivation = scenario_derivations[scenario_id]
            if scenario_trade_ids[scenario_id] != base_ids:
                raise ValueError(f"timing_controls {role} scenario does not preserve base trade identities")
            if role == "base":
                if derivation.get("source_scenario_id") != base_id or derivation.get("source_trade_ids") != base_ids:
                    raise ValueError("timing_controls base derivation is not an identity transform")
                if derivation.get("transform_kind") != "identity":
                    raise ValueError("timing_controls base derivation lacks an explicit identity transform")
                if derivation.get("source_execution_times") != derivation.get("target_execution_times"):
                    raise ValueError("timing_controls base derivation changes execution timestamps")
            else:
                if derivation.get("source_scenario_id") != base_id or derivation.get("source_trade_ids") != base_ids:
                    raise ValueError(f"timing_controls {role} derivation is not bound to the base scenario")
                if role == "shifted":
                    if scenarios[scenario_id]["latency_bars"] <= 0 or derivation.get("latency_bars") != scenarios[scenario_id]["latency_bars"]:
                        raise ValueError("timing_controls shifted derivation lacks the declared latency transform")
                    if derivation.get("transform_kind") != "exact_entry_time_shift" or derivation.get("bar_seconds") != bar_seconds:
                        raise ValueError("timing_controls shifted derivation lacks an explicit time transformation")
                    source_times = derivation.get("source_execution_times")
                    target_times = derivation.get("target_execution_times")
                    if not isinstance(source_times, list) or not isinstance(target_times, list) or len(source_times) != len(base_ids) or len(target_times) != len(base_ids):
                        raise ValueError("timing_controls shifted derivation lacks complete execution timestamps")
                    shifted_rows = scenario_rows_by_id[scenario_id]
                    for index, trade_id in enumerate(base_ids):
                        source_time = _row_time_from_keys(base_rows_by_id[trade_id], ("actual_entry_time", "entry_time", "execution_time"), f"timing_controls base {trade_id} execution")
                        target_time = _row_time_from_keys(shifted_rows[index], ("actual_entry_time", "entry_time", "execution_time"), f"timing_controls shifted {trade_id} execution")
                        expected_time = source_time + timedelta(seconds=scenarios[scenario_id]["latency_bars"] * bar_seconds)
                        if target_time != expected_time or source_times[index] != source_time.isoformat() or target_times[index] != target_time.isoformat():
                            raise ValueError("timing_controls shifted scenario is not the declared entry-time transformation")
                if role == "random":
                    if type(derivation.get("random_seed")) is not int or derivation.get("random_seed") != timing_seed or not isinstance(derivation.get("randomization_method"), str) or not derivation["randomization_method"].strip():
                        raise ValueError("timing_controls random derivation lacks a typed seeded randomization receipt")
                    if derivation.get("randomization_method") != "python_random_permutation_v1":
                        raise ValueError("timing_controls random derivation uses an unregistered randomization algorithm")
                    permutation = derivation.get("random_permutation")
                    randomized_ids = derivation.get("randomized_source_trade_ids")
                    if not isinstance(permutation, list) or len(permutation) != len(base_ids) or any(type(value) is not int for value in permutation) or sorted(permutation) != list(range(len(base_ids))):
                        raise ValueError("timing_controls random derivation requires a complete source permutation")
                    expected_permutation = list(range(len(base_ids)))
                    random.Random(derivation["random_seed"]).shuffle(expected_permutation)
                    if permutation != expected_permutation:
                        raise ValueError("timing_controls random permutation cannot be reproduced from its seed")
                    if len(base_ids) > 1 and permutation == list(range(len(base_ids))):
                        raise ValueError("timing_controls random scenario is an identity/no-op permutation")
                    if not isinstance(randomized_ids, list) or randomized_ids != [base_ids[index] for index in permutation]:
                        raise ValueError("timing_controls random derivation source identities disagree with its permutation")
                    randomized_times = derivation.get("randomized_source_execution_times")
                    if not isinstance(randomized_times, list) or len(randomized_times) != len(base_ids):
                        raise ValueError("timing_controls random derivation lacks execution-time mapping")
                    random_rows = scenario_rows_by_id[scenario_id]
                    if [row.get("randomized_source_trade_id") for row in random_rows] != randomized_ids:
                        raise ValueError("timing_controls random scenario rows lack the persisted randomization mapping")
                    for index, source_trade_id in enumerate(randomized_ids):
                        source_time = base_execution_times[source_trade_id]
                        target_time = _row_time_from_keys(random_rows[index], ("actual_entry_time", "entry_time", "execution_time"), f"timing_controls random {base_ids[index]} execution")
                        if target_time != source_time or randomized_times[index] != source_time.isoformat():
                            raise ValueError("timing_controls random scenario execution times disagree with its permutation")
        if len(masks) != 1:
            raise ValueError("timing_controls PASS scenarios do not share one signal-mask identity")
        latencies = [scenarios[item]["latency_bars"] for item in required]
        if 0 not in latencies or not any(value > 0 for value in latencies):
            raise ValueError("timing_controls PASS requires base and non-zero latency scenarios")
        # Timestamp transformations and self-reported scenario returns do not
        # establish the fills/exits/PnL that a delayed or randomized entry
        # would produce. The current evidence contract carries no registered
        # candle replay binding for those scenarios, so it cannot award PASS.
        raise ValueError(
            "timing_controls PASS requires an end-to-end raw-price replay for each transformed scenario"
        )
    if name == "portfolio_risk":
        _require_evidence_identity(evidence, "portfolio_risk PASS")
        portfolio = evidence.get("portfolio")
        overlap = evidence.get("overlap") or evidence.get("mark_to_market")
        if not isinstance(portfolio, dict) or not portfolio:
            raise ValueError("portfolio_risk PASS requires a typed portfolio result")
        if not isinstance(overlap, dict) or not overlap:
            raise ValueError("portfolio_risk PASS requires typed overlap results")
        overlap_ref = _first_artifact(
            evidence, ("overlap_artifact", "portfolio_artifact", "mark_to_market_artifact", "timeline_artifact")
        )
        if not _declared_artifact(overlap_ref):
            raise ValueError("portfolio_risk PASS requires an identity-bound mark-to-market artifact")
        overlap_artifact = _identity_artifact(root, overlap_ref, evidence, "portfolio_risk mark-to-market artifact")
        persisted_timeline = overlap_artifact.get("timeline") or overlap_artifact.get("path") or overlap_artifact.get("mark_to_market")
        if not isinstance(persisted_timeline, list) or not persisted_timeline:
            raise ValueError("portfolio_risk PASS requires a persisted mark-to-market timeline")
        numeric_measurements = [
            portfolio.get(key)
            for key in (
                "max_drawdown_bps", "max_drawdown_pct", "max_bar_end_drawdown_pct",
                "max_equity_at_risk_pct", "peak_exposure_pct",
            )
            if key in portfolio
        ]
        if not numeric_measurements or any(type(value) not in {int, float} or not math.isfinite(value) for value in numeric_measurements):
            raise ValueError("portfolio_risk PASS requires finite portfolio risk measurements")
        timeline = persisted_timeline
        points = _path_points(timeline, "portfolio_risk mark-to-market timeline")
        if context is not None:
            _validate_portfolio_binding(overlap_artifact, root, context, points, portfolio)
        inline_timeline = overlap.get("timeline") or overlap.get("path") or portfolio.get("timeline")
        if inline_timeline is not None:
            inline_points = _path_points(inline_timeline, "portfolio_risk inline mark-to-market timeline")
            if len(inline_points) != len(points) or any(
                instant(left.get("time", left.get("timestamp"))) != instant(right.get("time", right.get("timestamp")))
                or float(left.get("equity", left.get("equity_bps"))) != float(right.get("equity", right.get("equity_bps")))
                for left, right in zip(points, inline_points)
            ):
                raise ValueError("portfolio_risk contains conflicting persisted and inline timelines")
        if any(
            not isinstance(point.get("open_positions", point.get("positions")), int)
            or point.get("open_positions", point.get("positions")) < 0
            or not _finite_number(point.get("exposure_pct"))
            or point.get("exposure_pct") < 0
            for point in points
        ):
            raise ValueError("portfolio_risk PASS requires complete position marks on every timeline row")
        if "timeline" in overlap and "timeline" in portfolio:
            portfolio_points = _path_points(portfolio["timeline"], "portfolio_risk portfolio timeline")
            if len(portfolio_points) != len(points) or any(
                instant(left.get("time", left.get("timestamp"))) != instant(right.get("time", right.get("timestamp")))
                or float(left.get("equity", left.get("equity_bps"))) != float(right.get("equity", right.get("equity_bps")))
                for left, right in zip(points, portfolio_points)
            ):
                raise ValueError("portfolio_risk contains conflicting mark-to-market timelines")
        coverage = overlap_artifact.get("coverage") or overlap.get("coverage") or portfolio.get("coverage")
        if not isinstance(coverage, dict):
            raise ValueError("portfolio_risk PASS requires typed position coverage")
        for key in ("grid_rows", "positions_marked", "expected_positions"):
            if type(coverage.get(key)) is not int or coverage[key] < 0:
                raise ValueError("portfolio_risk PASS requires typed position coverage")
        if (
            coverage["grid_rows"] <= 0
            or coverage["grid_rows"] != len(points)
            or coverage["expected_positions"] <= 0
            or coverage["positions_marked"] != coverage["expected_positions"]
            or coverage.get("coverage_valid", True) is not True
        ):
            raise ValueError("portfolio_risk PASS contains incomplete position coverage")
        for key in ("missing_positions", "missing_rows", "unmarked_rows"):
            if key in coverage and (type(coverage[key]) is not int or coverage[key] != 0):
                raise ValueError("portfolio_risk PASS contains incomplete position coverage")

        _, computed_drawdown_bps = _equity_summary(points, "portfolio_risk mark-to-market timeline")
        if not any(key in portfolio for key in (
            "max_drawdown_bps", "max_drawdown_pct", "max_bar_end_drawdown_pct"
        )):
            raise ValueError("portfolio_risk PASS requires a timeline-derived drawdown measurement")
        if "max_drawdown_bps" in portfolio:
            if portfolio["max_drawdown_bps"] < 0:
                raise ValueError("portfolio_risk PASS requires non-negative drawdown")
            _assert_close(portfolio["max_drawdown_bps"], computed_drawdown_bps, "portfolio_risk max drawdown")
        if "max_drawdown_pct" in portfolio:
            if portfolio["max_drawdown_pct"] < 0:
                raise ValueError("portfolio_risk PASS requires non-negative drawdown")
            # max_drawdown_pct is the maximum lifecycle-stage drawdown and is
            # recomputed from the detailed event path by the sized-fill replay.
            # Canonical bar-end drawdown is a distinct, separately named metric.
        if "max_bar_end_drawdown_pct" in portfolio:
            equities = [float(point.get("equity", point.get("equity_bps"))) for point in points]
            peak = equities[0]
            computed_pct = 0.0
            for equity in equities:
                peak = max(peak, equity)
                if peak <= 0:
                    raise ValueError("portfolio_risk cannot derive percentage drawdown from non-positive equity")
                computed_pct = max(computed_pct, (peak - equity) / peak * 100.0)
            if portfolio["max_bar_end_drawdown_pct"] < 0:
                raise ValueError("portfolio_risk PASS requires non-negative bar-end drawdown")
            _assert_close(
                portfolio["max_bar_end_drawdown_pct"], computed_pct,
                "portfolio_risk bar-end percentage drawdown",
            )
        for index, point in enumerate(points):
            if "drawdown_bps" in point:
                peak = max(float(item.get("equity", item.get("equity_bps"))) for item in points[: index + 1])
                _assert_close(point["drawdown_bps"], peak - float(point.get("equity", point.get("equity_bps"))), "portfolio_risk point drawdown")
            if index and "equity_delta_bps" in point:
                previous = float(points[index - 1].get("equity", points[index - 1].get("equity_bps")))
                current = float(point.get("equity", point.get("equity_bps")))
                _assert_close(point["equity_delta_bps"], current - previous, "portfolio_risk timeline equity delta")
        if context is None:
            raise ValueError(
                "portfolio_risk PASS requires the registered plan and inputs for an end-to-end sized-fill risk replay"
            )
        _validate_portfolio_risk_replay(evidence, overlap_artifact, root, context, points)
    if name == "minimum_closed_trades":
        if type(evidence.get("trade_count")) is not int or evidence["trade_count"] < 0:
            raise ValueError("minimum_closed_trades PASS requires a typed trade count")
        if type(evidence.get("required")) is not int or evidence["required"] < CANONICAL_PERFORMANCE_THRESHOLDS[name]:
            raise ValueError("minimum_closed_trades PASS requires the canonical threshold of at least 80")
        if evidence["trade_count"] < evidence["required"]:
            raise ValueError("minimum_closed_trades PASS is below its declared threshold")
    if name == "full_pf":
        if not _finite_number(evidence.get("profit_factor")) or not _finite_number(evidence.get("threshold")):
            raise ValueError("full_pf PASS requires finite PF and threshold")
        if evidence["threshold"] < CANONICAL_PERFORMANCE_THRESHOLDS[name]:
            raise ValueError("full_pf PASS requires the canonical threshold of at least 1.20")
        if evidence["profit_factor"] < evidence["threshold"]:
            raise ValueError("full_pf PASS is below its declared threshold")
    if name in {"recent_positive", "holdout_positive", "stress_positive"}:
        if not _finite_number(evidence.get("net_bps")) or evidence["net_bps"] <= 0:
            raise ValueError(f"{name} PASS requires positive finite net bps")
        if type(evidence.get("trade_count")) is not int or evidence["trade_count"] <= 0:
            raise ValueError(f"{name} PASS requires a positive typed trade count")
        window = evidence.get("window")
        if not isinstance(window, dict):
            raise ValueError(f"{name} PASS requires an explicit calendar window")
        start = _evidence_time(window.get("start"), f"{name} window.start")
        end = _evidence_time(window.get("end"), f"{name} window.end")
        if not start < end:
            raise ValueError(f"{name} PASS requires a positive calendar window")
        if window.get("overlaps_holdout") is True and name != "holdout_positive":
            raise ValueError(f"{name} PASS window overlaps the holdout")
    if name == "max_drawdown":
        if not _finite_number(evidence.get("max_drawdown_bps")) or evidence["max_drawdown_bps"] < 0:
            raise ValueError("max_drawdown PASS requires finite non-negative drawdown")
        if not _finite_number(evidence.get("threshold_bps")) or evidence["threshold_bps"] < 0:
            raise ValueError("max_drawdown PASS requires a finite drawdown threshold")
        if evidence["max_drawdown_bps"] > evidence["threshold_bps"]:
            raise ValueError("max_drawdown PASS exceeds its declared threshold")
    if name == "random_p90_beaten":
        _require_evidence_identity(evidence, "random_p90_beaten PASS")
        if not all(_finite_number(evidence.get(key)) for key in ("actual_net_bps", "p90_net_bps")):
            raise ValueError("random_p90_beaten PASS requires finite actual and p90 returns")
        if evidence["actual_net_bps"] <= evidence["p90_net_bps"]:
            raise ValueError("random_p90_beaten PASS does not beat the p90 null")
        if type(evidence.get("runs")) is not int or evidence["runs"] <= 0 or type(evidence.get("seed")) is not int:
            raise ValueError("random_p90_beaten PASS requires typed runs and seed")
        if evidence.get("lifecycle") != "first_signal_wins_non_overlapping":
            raise ValueError("random_p90_beaten PASS requires the production lifecycle")
        for key in ("real_event_count", "random_event_count"):
            if type(evidence.get(key)) is not int or evidence[key] <= 0:
                raise ValueError("random_p90_beaten PASS requires typed event counts")
        if evidence["random_event_count"] != evidence["real_event_count"]:
            raise ValueError("random_p90_beaten PASS requires equal real/random event counts")
        _validate_random_artifact(
            evidence,
            root,
            evidence["runs"],
            evidence["seed"],
            context=context,
        )
    if name == "cost_stress":
        scenarios = evidence.get("scenarios")
        required = evidence.get("required_scenarios")
        if not isinstance(scenarios, dict) or not isinstance(required, list) or not required:
            raise ValueError("cost_stress PASS requires required scenario results")
        if any(scenario not in scenarios for scenario in required):
            raise ValueError("cost_stress PASS is missing a required scenario")
        for scenario in required:
            result = scenarios[scenario]
            if not isinstance(result, dict) or result.get("status") != "PASS":
                raise ValueError("cost_stress PASS contains a failed or malformed scenario")
            if type(result.get("trade_count")) is not int or result["trade_count"] < 0:
                raise ValueError("cost_stress PASS requires typed scenario trade counts")
            if type(result.get("net_bps")) not in {int, float} or not math.isfinite(result["net_bps"]):
                raise ValueError("cost_stress PASS requires finite scenario returns")
            source_count = result.get("source_trade_count")
            total_count = result.get("total_rows")
            evaluated_count = result.get("evaluated_trade_count")
            non_comparable_count = result.get("non_comparable_count")
            if (
                type(source_count) is not int
                or source_count <= 0
                or type(total_count) is not int
                or total_count != source_count
                or type(evaluated_count) is not int
                or evaluated_count != source_count
                or type(non_comparable_count) is not int
                or non_comparable_count != 0
                or result.get("coverage_valid") is not True
            ):
                raise ValueError("cost_stress PASS requires complete source-trade coverage")
        source_artifacts = evidence.get("source_artifacts")
        if not isinstance(source_artifacts, dict) or not source_artifacts:
            raise ValueError("cost_stress PASS requires hashed source artifacts")
        _validate_cost_stress_artifacts(evidence, root, scenarios, required, context=context)
    if name == "independent_signal":
        if evidence.get("source_read_guard") != "PASS" or evidence.get("parity_comparison") != "PASS":
            raise ValueError("independent_signal PASS requires source-read and parity PASS evidence")
        generated = evidence.get("generated_event_count")
        if type(generated) is not int or generated <= 0:
            raise ValueError("independent_signal PASS requires positive generated event count")
        implementation_ref = evidence.get("implementation_artifact")
        comparison_ref = evidence.get("comparison_artifact")
        if not isinstance(implementation_ref, dict):
            raise ValueError("independent_signal PASS requires hashed implementation_artifact")
        if not isinstance(comparison_ref, dict):
            raise ValueError("independent_signal PASS requires hashed comparison_artifact")
        implementation_path, implementation = _read_structured_artifact(
            root, implementation_ref, "independent_signal implementation artifact"
        )
        _check_embedded_identity(implementation, evidence, "independent_signal implementation artifact", required=True)
        implementation_source_ref = _first_artifact(
            implementation, ("implementation_source", "source_artifact", "source_code_artifact")
        )
        if implementation_source_ref is None:
            raise ValueError("independent_signal implementation artifact requires a hashed source artifact")
        implementation_source_path = reference(root, implementation_source_ref)
        if implementation_source_path == implementation_path:
            raise ValueError("independent_signal implementation source must be distinct from its report")
        if implementation_source_path.suffix.lower() not in {".py", ".pyw", ".ipynb"}:
            raise ValueError("independent_signal implementation source must be executable source")
        implementation_name = next(
            (
                implementation.get(key)
                for key in ("implementation", "implementation_path", "signal_implementation")
                if isinstance(implementation.get(key), str) and implementation.get(key).strip()
            ),
            None,
        )
        if implementation_name is None:
            raise ValueError("independent_signal implementation artifact content missing implementation")
        if "source_read_guard" in implementation and implementation.get("source_read_guard") != "PASS":
            raise ValueError("independent_signal implementation artifact source-read guard failed")
        implementation_events = implementation.get("generated_event_count")
        if implementation_events is not None and (type(implementation_events) is not int or implementation_events <= 0):
            raise ValueError("independent_signal implementation artifact event count invalid")
        if implementation_events is not None and implementation_events != generated:
            raise ValueError("independent_signal implementation artifact event count mismatch")
        comparison_path, comparison = _read_structured_artifact(
            root, comparison_ref, "independent_signal comparison artifact"
        )
        _check_embedded_identity(comparison, evidence, "independent_signal comparison artifact", required=True)
        comparison_source_ref = _first_artifact(comparison, ("source_artifact", "input_artifact", "baseline_artifact"))
        comparison_generated_ref = _first_artifact(comparison, ("generated_artifact", "output_artifact", "events_artifact"))
        if comparison_source_ref is None or comparison_generated_ref is None:
            raise ValueError("independent_signal comparison artifact requires hashed source and generated artifacts")
        comparison_source_path = reference(root, comparison_source_ref)
        comparison_generated_path = reference(root, comparison_generated_ref)
        if comparison_source_path == comparison_generated_path:
            raise ValueError("independent_signal comparison source and generated artifacts must be distinct")
        if comparison_source_path == comparison_path or comparison_generated_path == comparison_path:
            raise ValueError("independent_signal comparison inputs must be distinct from its report")
        if comparison.get("status") != "PASS":
            raise ValueError("independent_signal comparison artifact must report PASS")
        for artifact in (evidence, implementation, comparison):
            if any(
                artifact.get(key) == "same_implementation_reproducibility"
                for key in ("evidence_kind", "provenance_kind", "validation_kind")
            ) or artifact.get("independent_signal_implementation") is False:
                raise ValueError("same-implementation provenance cannot satisfy independent_signal")
        _validate_signal_comparison_artifacts(evidence, root, generated)
        count_keys = ("expected_count", "actual_count", "mismatch_count")
        return_keys = ("expected_net_bps", "actual_net_bps")
        typed_counts = all(type(comparison.get(key)) is int for key in count_keys)
        typed_returns = all(
            type(comparison.get(key)) in {int, float} and math.isfinite(comparison[key])
            for key in return_keys
        )
        if any(key in comparison for key in count_keys) and not typed_counts:
            raise ValueError("independent_signal comparison artifact contains malformed parity counts")
        if any(key in comparison for key in return_keys) and not typed_returns:
            raise ValueError("independent_signal comparison artifact contains malformed parity returns")
        if not typed_counts and not typed_returns:
            raise ValueError("independent_signal comparison artifact content missing parity measurements")
        if typed_counts and (
            comparison["expected_count"] < 0
            or comparison["actual_count"] < 0
            or comparison["mismatch_count"] < 0
            or comparison["mismatch_count"] > max(comparison["expected_count"], comparison["actual_count"])
            or comparison["expected_count"] != comparison["actual_count"]
            or comparison["expected_count"] != generated
        ):
            raise ValueError("independent_signal comparison artifact contains inconsistent parity counts")
        if comparison.get("mismatch_count") is not None and comparison.get("mismatch_count") != 0:
            raise ValueError("independent_signal comparison artifact contains mismatches")
        if typed_returns and not math.isclose(
            comparison["expected_net_bps"], comparison["actual_net_bps"], abs_tol=1e-6
        ):
            raise ValueError("independent_signal comparison artifact contains inconsistent parity returns")
        mask_comparison = evidence.get("signal_mask_comparison")
        if not isinstance(mask_comparison, dict) or mask_comparison.get("status") != "PASS":
            raise ValueError("independent_signal PASS requires full signal-mask parity")
        if type(mask_comparison.get("mismatch_count")) is not int or mask_comparison["mismatch_count"] != 0:
            raise ValueError("independent_signal full signal-mask comparison contains mismatches")
        by_symbol = mask_comparison.get("by_symbol")
        if not isinstance(by_symbol, dict) or not by_symbol:
            raise ValueError("independent_signal full signal-mask comparison requires symbol details")
        expected_start = expected_end = None
        expected_bar_seconds = None
        if isinstance(context, dict):
            plan = context.get("plan")
            scope = plan.get("scope") if isinstance(plan, dict) else None
            split = plan.get("split") if isinstance(plan, dict) else None
            mask_scope = evidence.get("mask_scope")
            if not isinstance(scope, dict) or not isinstance(split, dict) or not isinstance(mask_scope, dict):
                raise ValueError("independent_signal full signal-mask comparison requires registered scope metadata")
            expected_start = _evidence_time(
                split.get("evaluation_start", scope.get("start")),
                "independent_signal registered mask start",
            )
            expected_end = _evidence_time(scope.get("end"), "independent_signal registered mask end")
            declared_start = _evidence_time(mask_scope.get("start"), "independent_signal mask_scope.start")
            declared_end = _evidence_time(mask_scope.get("end"), "independent_signal mask_scope.end")
            if declared_start != expected_start or declared_end != expected_end:
                raise ValueError("independent_signal mask scope does not match the registered validation window")
            expected_symbols = scope.get("symbols")
            if not isinstance(expected_symbols, list) or set(by_symbol) != set(expected_symbols):
                raise ValueError("independent_signal full signal-mask comparison does not cover registered symbols")
            if mask_scope.get("symbols") is not None and set(mask_scope.get("symbols", [])) != set(expected_symbols):
                raise ValueError("independent_signal mask scope symbols do not match the registered scope")
            if mask_scope.get("timeframe") != scope.get("timeframe"):
                raise ValueError("independent_signal mask scope timeframe does not match the registered scope")
            expected_bar_seconds = {"1h": 3600, "5m": 300}.get(scope.get("timeframe"))
        for symbol, detail in by_symbol.items():
            if not isinstance(symbol, str) or not isinstance(detail, dict):
                raise ValueError("independent_signal full signal-mask comparison is malformed")
            expected = detail.get("expected")
            actual = detail.get("actual")
            if not isinstance(expected, dict) or not isinstance(actual, dict):
                raise ValueError("independent_signal full signal-mask comparison lacks hashes")
            if expected.get("symbol") != symbol or actual.get("symbol") != symbol:
                raise ValueError("independent_signal signal-mask artifact is not bound to its symbol")
            for snapshot in (expected, actual):
                _validate_mask_snapshot(
                    snapshot,
                    f"independent_signal full signal-mask comparison {symbol}",
                    expected_start=expected_start,
                    expected_end=expected_end,
                    bar_seconds=expected_bar_seconds,
                )
                if expected["rows"] != actual["rows"] or expected["sha256"] != actual["sha256"] or expected.get("true_count") != actual.get("true_count"):
                    raise ValueError("independent_signal full signal-mask comparison is not equal")
        selected_context = (
            context.get("v2_selected_context")
            if isinstance(context, dict)
            else None
        )
        if isinstance(selected_context, dict):
            _validate_selected_short_independent_signal(
                evidence,
                root,
                context,
                implementation_source_ref,
                implementation_name,
            )
            return
        # Legacy and unselected reports cannot claim that their artifacts were
        # produced by executing an independent implementation on registered
        # raw inputs.
        raise ValueError(
            "independent_signal PASS requires executing a distinct signal implementation "
            "over registered raw inputs"
        )


def _validate_portfolio_risk_limits_plan(
    plan: dict[str, Any],
    root: Path,
) -> None:
    """Validate the optional preregistered sized-fill risk model contract."""

    execution = plan.get("execution")
    limits = execution.get("portfolio_risk_limits") if isinstance(execution, dict) else None
    if limits is None:
        return
    required = {
        "model",
        "maintenance_rates",
        "max_drawdown_pct",
        "max_margin_pct",
        "max_maintenance_utilization_pct",
        "max_gross_exposure_pct",
        "global_risk_pct",
        "symbol_risk_pct",
        "direction_risk_pct",
        "max_funding_debit_pct",
        "expected_funding_schedule_artifact",
    }
    if not isinstance(limits, dict) or set(limits) != required:
        raise ValueError("portfolio_risk_limits must provide the complete registered risk contract")
    if limits.get("model") != "explicit_cross_margin_maintenance_rates_v1":
        raise ValueError("portfolio_risk_limits uses an unsupported maintenance model")
    scope = plan.get("scope")
    symbols = scope.get("symbols") if isinstance(scope, dict) else None
    if not isinstance(symbols, list) or not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("portfolio_risk_limits requires unique registered plan symbols")
    rates = limits.get("maintenance_rates")
    if not isinstance(rates, dict) or set(rates) != set(symbols):
        raise ValueError("portfolio_risk_limits maintenance rates must exactly cover plan symbols")
    if any(not _finite_number(rate) or not 0.0 < float(rate) < 1.0 for rate in rates.values()):
        raise ValueError("portfolio_risk_limits maintenance rates must be finite fractions between zero and one")
    for key in (
        "max_drawdown_pct",
        "max_margin_pct",
        "global_risk_pct",
        "symbol_risk_pct",
        "direction_risk_pct",
    ):
        value = limits.get(key)
        if not _finite_number(value) or not 0.0 < float(value) <= 100.0:
            raise ValueError(f"portfolio_risk_limits.{key} must be in (0, 100]")
    maintenance_cap = limits.get("max_maintenance_utilization_pct")
    if not _finite_number(maintenance_cap) or not 0.0 < float(maintenance_cap) < 100.0:
        raise ValueError("portfolio_risk_limits.max_maintenance_utilization_pct must be in (0, 100)")
    gross_cap = limits.get("max_gross_exposure_pct")
    if not _finite_number(gross_cap) or float(gross_cap) <= 0.0:
        raise ValueError("portfolio_risk_limits.max_gross_exposure_pct must be positive and finite")
    funding_cap = limits.get("max_funding_debit_pct")
    if not _finite_number(funding_cap) or float(funding_cap) < 0.0:
        raise ValueError("portfolio_risk_limits.max_funding_debit_pct must be non-negative and finite")
    initial_equity = execution.get("portfolio_initial_equity_usd")
    if not _finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError("portfolio_risk_limits require positive preregistered portfolio_initial_equity_usd")

    schedule_ref = limits.get("expected_funding_schedule_artifact")
    inputs = plan.get("inputs")
    if not _declared_artifact(schedule_ref) or not isinstance(inputs, list) or not any(
        _declared_artifact(item)
        and _artifact_ref_equal(root, item, schedule_ref)
        and item.get("role") in {"data", "context"}
        for item in inputs
    ):
        raise ValueError("portfolio_risk_limits funding schedule must be a registered data/context input")
    _, schedule_rows = _read_tabular_artifact(root, schedule_ref, "portfolio_risk expected funding schedule")
    bar_seconds = _plan_bar_seconds(plan, "portfolio_risk_limits")
    scope_start = _evidence_time(scope.get("start"), "portfolio_risk scope.start")
    scope_end = _evidence_time(scope.get("end"), "portfolio_risk scope.end")
    seen: set[tuple[str, datetime]] = set()
    for index, row in enumerate(schedule_rows):
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or symbol not in symbols:
            raise ValueError(f"portfolio_risk funding schedule row[{index}] has an unregistered symbol")
        stamp = _row_time_from_keys(row, ("time", "timestamp", "funding_time"), f"portfolio_risk funding schedule[{index}]")
        if not scope_start < stamp <= scope_end or (stamp - scope_start).total_seconds() % bar_seconds:
            raise ValueError(f"portfolio_risk funding schedule row[{index}] is outside the registered mark grid")
        rate = row.get("funding_rate")
        if not _finite_number(rate):
            raise ValueError(f"portfolio_risk funding schedule row[{index}] requires finite funding_rate")
        key = (symbol, stamp)
        if key in seen:
            raise ValueError("portfolio_risk funding schedule contains duplicate symbol/timestamp events")
        seen.add(key)


def _validate_walk_forward_schedule_plan(plan: dict[str, Any]) -> None:
    """Validate the immutable raw-replay fold schedule when a plan declares one."""
    schedule = plan.get("walk_forward_schedule")
    policy = plan.get("execution", {}).get("walk_forward_lifecycle")
    if policy is not None and policy != "continuous_shared_engine_v1":
        raise ValueError("unsupported walk_forward_lifecycle policy")
    if schedule is None:
        if policy is not None:
            raise ValueError("continuous walk-forward lifecycle requires a registered schedule")
        return
    from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash

    required_fields = {
        "schema_version", "method", "timeframe", "purge_bars", "embargo_bars",
        "label_horizon_bars", "folds", "schedule_sha256",
    }
    if not isinstance(schedule, dict) or set(schedule) != required_fields:
        raise ValueError("walk_forward_schedule must contain the complete registered schedule contract")
    claimed_hash = schedule.get("schedule_sha256")
    if not isinstance(claimed_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_hash):
        raise ValueError("walk_forward_schedule.schedule_sha256 must be a lowercase SHA-256 digest")
    if walk_forward_schedule_hash(schedule) != claimed_hash:
        raise ValueError("walk_forward_schedule.schedule_sha256 mismatch")
    fixed = schedule["method"] == "fixed_rule_forward_raw_execution_v1"
    if fixed and (policy != "continuous_shared_engine_v1" or not _is_registered_long_execution_plan(plan)):
        raise ValueError("fixed-rule forward requires the registered LONG continuous lifecycle")
    if policy is not None:
        if not (
            _is_registered_long_execution_plan(plan) if fixed else _is_registered_short_execution_plan(plan)
        ):
            raise ValueError("continuous forward method does not match a registered candidate adapter")
        if {f["symbol"] for f in schedule["folds"]} != set(plan["scope"]["symbols"]):
            raise ValueError("continuous forward schedule must cover every scope symbol")
        minimum = plan["execution"].get("walk_forward_min_net_bps")
        if not _finite_number(minimum) or minimum < 0:
            raise ValueError("continuous forward requires a preregistered non-negative net threshold")
        for relative in ("analysis/strategy_factory/registered_walk_forward_execution.py",
                         "analysis/strategy_factory/temporal_validation.py"):
            matches = [ref for ref in plan["inputs"] if ref.get("role") == "code" and
                       str(ref.get("path", "")).replace("\\", "/") == relative]
            if len(matches) != 1:
                raise ValueError(f"continuous forward source must be uniquely pinned: {relative}")

    scope = plan["scope"]
    split = plan["split"]
    execution = plan["execution"]
    if schedule["timeframe"] != scope["timeframe"]:
        raise ValueError("walk_forward_schedule timeframe disagrees with registered scope")
    if (
        schedule["purge_bars"] != split["purge_bars"]
        or schedule["embargo_bars"] != split["embargo_bars"]
        or schedule["label_horizon_bars"] != execution["max_label_horizon_bars"]
    ):
        raise ValueError("walk_forward_schedule purge/embargo/horizon disagree with the registered plan")

    scope_start = _evidence_time(scope["start"], "walk_forward_schedule scope.start")
    scope_end = _evidence_time(scope["end"], "walk_forward_schedule scope.end")
    evaluation_start = _evidence_time(split["evaluation_start"], "walk_forward_schedule evaluation_start")
    holdout_start = _evidence_time(split["holdout_start"], "walk_forward_schedule holdout_start")
    symbols = {value.upper() for value in scope["symbols"]}
    for index, fold in enumerate(schedule["folds"]):
        train_start = _evidence_time(fold["train_start"], f"walk_forward_schedule fold[{index}].train_start")
        train_end = _evidence_time(
            fold["train_end_exclusive"], f"walk_forward_schedule fold[{index}].train_end_exclusive"
        )
        test_start = _evidence_time(fold["test_start"], f"walk_forward_schedule fold[{index}].test_start")
        test_end = _evidence_time(
            fold["test_end_exclusive"], f"walk_forward_schedule fold[{index}].test_end_exclusive"
        )
        if fold["symbol"] not in symbols:
            raise ValueError(f"walk_forward_schedule fold[{index}] symbol is outside registered scope")
        if (
            train_start < scope_start or train_end > scope_end
            or test_start < evaluation_start or test_end > holdout_start
            or test_end > scope_end
        ):
            raise ValueError(f"walk_forward_schedule fold[{index}] is outside evaluation/holdout scope")


def _validate_plan_v1(
    plan: dict,
    root: Path,
    *,
    allow_fixed_candidate_selection: bool = False,
) -> None:
    if not isinstance(plan, dict):
        raise ValueError("research plan must be a JSON object")
    if plan.get("schema_version") != "research_plan_v1":
        raise ValueError("research_plan_v1 required")
    for field in ("experiment_id", "candidate_id", "candidate_version", "question", "hypothesis", "falsification", "change_scope", "baseline", "blueprint", "inputs", "scope", "split", "execution", "selection"):
        if not plan.get(field):
            raise ValueError(f"missing plan field: {field}")
    if not isinstance(plan["change_scope"], list) or not plan["change_scope"]:
        raise ValueError("change_scope must be a non-empty list")
    if not isinstance(plan["baseline"], dict) or not isinstance(plan["blueprint"], dict):
        raise ValueError("baseline and blueprint artifact references must be objects")
    if not isinstance(plan["inputs"], list) or not plan["inputs"] or any(not isinstance(ref, dict) for ref in plan["inputs"]):
        raise ValueError("inputs must be a non-empty list of artifact references")
    if any(not isinstance(plan[key], dict) for key in ("scope", "split", "execution", "selection")):
        raise ValueError("scope/split/execution/selection must be objects")
    if not re.fullmatch(r"[a-z0-9_\-]{1,100}", plan["experiment_id"]):
        raise ValueError("invalid experiment_id")
    if not set(plan["change_scope"]).issubset({"validation", "entry", "exit", "risk", "mechanism", "data"}):
        raise ValueError("unrecognized change scope")
    blueprint = _read_verified_json(root, plan["blueprint"])
    if any(not blueprint.get(key) for key in BLUEPRINT_FIELDS):
        raise ValueError("complete blueprint required")
    reference(root, plan["baseline"])
    portfolio_source_contracts = {
        "mark_price": ("registered_mark_price_rows_v1", {"data"}),
        "actual_funding": ("registered_actual_funding_events_v1", {"data", "context"}),
        "expected_funding_schedule": (
            "registered_expected_funding_schedule_rows_v1", {"data", "context"}
        ),
    }
    portfolio_source_metadata_fields = {
        "portfolio_source_kind", "portfolio_source_schema", "portfolio_source_availability"
    }
    for ref in plan["inputs"]:
        if ref.get("role") not in {"data", "context", "code", "execution", "catalog"}:
            raise ValueError("explicit input role required")
        reference(root, ref)
        if portfolio_source_metadata_fields.intersection(ref):
            if not portfolio_source_metadata_fields.issubset(ref):
                raise ValueError("portfolio source metadata requires kind, schema, and availability")
            source_kind = ref.get("portfolio_source_kind")
            contract = portfolio_source_contracts.get(source_kind)
            if contract is None or ref.get("portfolio_source_schema") != contract[0]:
                raise ValueError("registered portfolio source kind/schema is unsupported")
            if ref.get("role") not in contract[1]:
                raise ValueError("registered portfolio source role is not allowed for its source kind")
            if ref.get("portfolio_source_availability") not in {"available", "unavailable"}:
                raise ValueError("registered portfolio source availability must be explicit")
            if Path(ref["path"]).suffix.lower() != ".json":
                raise ValueError("registered portfolio source schema requires canonical JSON input")
    if not {"data", "code", "execution", "catalog"}.issubset({ref["role"] for ref in plan["inputs"]}):
        raise ValueError("data/code/execution/catalog snapshots required")
    scope, split, execution, selection = (plan[key] for key in ("scope", "split", "execution", "selection"))
    for value, minimum in ((execution.get("max_label_horizon_bars"), 1), (execution.get("entry_latency_bars"), 0), (split.get("purge_bars"), 0), (split.get("embargo_bars"), 0)):
        if type(value) is not int or value < minimum:
            raise ValueError("horizon/latency/purge/embargo require valid integer bar counts")
    if (
        not isinstance(scope.get("symbols"), list)
        or not scope["symbols"]
        or any(not isinstance(value, str) or not value for value in scope["symbols"])
        or not isinstance(scope.get("regimes"), list)
        or not scope["regimes"]
        or any(not isinstance(value, str) or not value for value in scope["regimes"])
        or scope.get("timeframe") not in {"1h", "5m"}
    ):
        raise ValueError("explicit symbols/regimes/timeframe required")
    if not (instant(scope["start"]) < instant(split["train_end"]) <= instant(split["evaluation_start"]) <= instant(split["holdout_start"]) < instant(scope["end"])):
        raise ValueError("invalid chronological split")
    if type(split.get("holdout_previously_seen")) is not bool:
        raise ValueError("holdout exposure must be declared")
    if int(split["purge_bars"]) < int(execution["max_label_horizon_bars"]) + int(execution["entry_latency_bars"]) or int(split["embargo_bars"]) < 0:
        raise ValueError("purge shorter than forward information horizon")
    _validate_walk_forward_schedule_plan(plan)
    for key in ("profile_id", "fee_model", "slippage_model", "funding_model", "return_basis"):
        if not execution.get(key):
            raise ValueError(f"missing execution field: {key}")
    if "walk_forward_min_net_bps" in execution and (
        not _finite_number(execution["walk_forward_min_net_bps"])
        or float(execution["walk_forward_min_net_bps"]) < 0.0
    ):
        raise ValueError("walk_forward_min_net_bps must be finite and non-negative")
    for value in (execution.get("profile_hash"), selection.get("parameter_hash")):
        if not re.fullmatch(r"[0-9a-f]{64}", str(value or "")):
            raise ValueError("execution profile and parameter hashes required")
    if execution["return_basis"] != "unlevered_fixed_notional_bps":
        raise ValueError("raw research return basis must be unlevered_fixed_notional_bps")
    if "portfolio_initial_equity_usd" in execution and execution["portfolio_initial_equity_usd"] is not None and (
        not _finite_number(execution["portfolio_initial_equity_usd"])
        or float(execution["portfolio_initial_equity_usd"]) <= 0.0
    ):
        raise ValueError("portfolio_initial_equity_usd must be positive and finite when declared")
    _validate_portfolio_risk_limits_plan(plan, root)
    if not allow_fixed_candidate_selection and (
        selection.get("threshold_source") != "train_only"
        or not selection.get("objective")
        or type(selection.get("max_trials")) is not int
        or selection["max_trials"] < 1
    ):
        raise ValueError("train-only objective and positive integer trial budget required")
    if type(plan.get("seed")) is not int:
        raise ValueError("explicit integer seed required")
    digest(plan)  # reject NaN/Infinity anywhere in the plan


def _trial_specs_by_id(plan: dict) -> dict[str, dict] | None:
    """Validate and index the optional immutable per-trial v2 roster."""
    if "trial_specs" not in plan:
        return None
    selection = plan.get("selection")
    max_trials = selection.get("max_trials") if isinstance(selection, dict) else None
    specs = plan.get("trial_specs")
    if type(max_trials) is not int or max_trials < 1 or not isinstance(specs, list) or len(specs) != max_trials:
        raise ValueError("v2 trial_specs must contain exactly selection.max_trials rows")

    by_id: dict[str, dict] = {}

    def validate_json_value(value: Any, label: str) -> None:
        if value is None or type(value) in {str, bool, int}:
            return
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError(f"{label} contains a non-finite number")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                validate_json_value(item, f"{label}[{index}]")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"{label} object keys must be strings")
                validate_json_value(item, f"{label}.{key}")
            return
        raise ValueError(f"{label} must contain only finite JSON values")

    for index, row in enumerate(specs):
        if not isinstance(row, dict) or set(row) != {
            "trial_id", "parameters", "seed", "trial_config_hash"
        }:
            raise ValueError(f"v2 trial_specs[{index}] must have exactly the registered fields")
        trial_id = row.get("trial_id")
        if (
            not isinstance(trial_id, str)
            or not trial_id.strip()
            or len(trial_id) > 256
            or any(ord(character) < 32 or ord(character) == 127 for character in trial_id)
        ):
            raise ValueError(f"v2 trial_specs[{index}].trial_id must be safe non-empty text")
        if trial_id in by_id:
            raise ValueError("v2 trial_specs trial_id values must be unique")
        parameters = row.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError(f"v2 trial_specs[{index}].parameters must be a JSON object")
        validate_json_value(parameters, f"v2 trial_specs[{index}].parameters")
        seed = row.get("seed")
        if type(seed) is not int:
            raise ValueError(f"v2 trial_specs[{index}].seed must be an integer")
        expected_hash = digest({"parameters": parameters, "seed": seed})
        config_hash = row.get("trial_config_hash")
        if not isinstance(config_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", config_hash):
            raise ValueError(f"v2 trial_specs[{index}].trial_config_hash must be a lowercase SHA-256 digest")
        if config_hash != expected_hash:
            raise ValueError(f"v2 trial_specs[{index}].trial_config_hash mismatch")
        by_id[trial_id] = row
    return by_id


def _is_registered_long_execution_plan(plan: dict) -> bool:
    """Return whether a plan uses the narrowly versioned registered LONG lane."""
    if not isinstance(plan, dict) or plan.get("candidate_id") != "LONG_FROZEN_CORE_69K":
        return False
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    return plan.get("candidate_version") == LONG_REGISTERED_EXECUTION_VERSION


def _is_registered_short_execution_plan(plan: dict) -> bool:
    """Return whether a plan uses one of the narrowly versioned registered SHORT lanes."""
    return (
        isinstance(plan, dict)
        and plan.get("candidate_id") in (
            "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
            "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        )
        and plan.get("candidate_version") == "short_h96_rolling_raw_v1"
    )


_FIXED_CANDIDATE_EXPERIMENT_MODE = "fixed_candidate_prospective_observation"
_FIXED_CANDIDATE_SOURCE_PATHS = {
    "signal": "live_trading/strategies/three_reference.py",
    "entry": "live_trading/core/entry_schedule.py",
    "suppression": "live_trading/core/research_paper.py",
    "exit": "live_trading/core/reference_exit.py",
    "sizing": "live_trading/core/reference_portfolio.py",
    "risk": "live_trading/core/reference_portfolio.py",
}


def _validate_fixed_candidate_plan_v2(plan: dict, root: Path) -> None:
    if plan.get("experiment_mode") != _FIXED_CANDIDATE_EXPERIMENT_MODE:
        raise ValueError("unsupported research_plan_v2 experiment_mode")
    if "validation_mode" in plan:
        raise ValueError("fixed-candidate plan must use experiment_mode")
    if "trial_specs" in plan:
        raise ValueError("fixed-candidate observation cannot declare trial_specs")
    if plan.get("change_scope") != ["validation"]:
        raise ValueError("fixed-candidate observation may change validation only")

    _validate_plan_v1(
        {**plan, "schema_version": "research_plan_v1"},
        root,
        allow_fixed_candidate_selection=True,
    )
    selection = plan["selection"]
    if set(selection) != {"mode", "objective", "threshold_source", "max_trials", "parameter_hash"}:
        raise ValueError("fixed-candidate selection fields are invalid")
    if (
        selection.get("mode") != "none"
        or selection.get("objective") != "fixed_candidate_observation"
        or selection.get("threshold_source") != "not_applicable"
        or type(selection.get("max_trials")) is not int
        or selection["max_trials"] != 1
    ):
        raise ValueError("fixed-candidate observation selection contract is invalid")

    observation = plan.get("forward_observation_contract")
    if not isinstance(observation, dict):
        raise ValueError("fixed-candidate forward observation contract required")
    if observation.get("frozen_model_refit") is not False:
        raise ValueError("fixed-candidate observation must explicitly forbid model refit")
    if observation.get("signal_entry_exit_risk_changes") is not False:
        raise ValueError("fixed-candidate observation must explicitly freeze strategy rules")
    if observation.get("future_capture_hashes_in_registration") is not False:
        raise ValueError("future capture hashes cannot be present in a pre-registration")
    deployed_recipe = observation.get("deployed_recipe")
    if not isinstance(deployed_recipe, dict) or set(deployed_recipe) != {"path", "sha256"}:
        raise ValueError("fixed-candidate deployed recipe reference required")
    if selection.get("parameter_hash") != deployed_recipe.get("sha256"):
        raise ValueError("fixed-candidate parameter hash must match the deployed recipe")
    recipe_inputs = [
        ref for ref in plan["inputs"]
        if ref.get("role") in {"code", "execution"}
        and ref.get("path") == deployed_recipe.get("path")
        and ref.get("sha256") == deployed_recipe.get("sha256")
    ]
    if len(recipe_inputs) != 1:
        raise ValueError("fixed-candidate deployed recipe is not an exact registered input")

    identity = plan.get("strategy_identity")
    if not isinstance(identity, dict):
        raise ValueError("v2 strategy_identity object required")
    from analysis.pipeline_contracts import StrategyIdentity

    StrategyIdentity.from_dict(identity)
    claimed_hash = identity.get("identity_hash")
    if not isinstance(claimed_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_hash):
        raise ValueError("v2 strategy_identity.identity_hash required")
    if claimed_hash != digest({key: value for key, value in identity.items() if key != "identity_hash"}):
        raise ValueError("v2 strategy_identity hash mismatch")
    if identity.get("candidate_id") != plan["candidate_id"]:
        raise ValueError("v2 strategy_identity candidate_id mismatch")
    if identity.get("candidate_version") != plan["candidate_version"]:
        raise ValueError("v2 strategy_identity candidate_version mismatch")
    if identity.get("blueprint_hash") != digest(_read_verified_json(root, plan["blueprint"])):
        raise ValueError("v2 strategy_identity blueprint hash mismatch")
    if identity.get("execution_profile_hash") != plan["execution"]["profile_hash"]:
        raise ValueError("v2 strategy_identity execution profile hash mismatch")
    if identity.get("parameter_hash") != selection["parameter_hash"]:
        raise ValueError("v2 strategy_identity parameter hash mismatch")

    source_artifacts = plan.get("executable_source_artifacts")
    if not isinstance(source_artifacts, dict) or set(source_artifacts) != set(_FIXED_CANDIDATE_SOURCE_PATHS):
        raise ValueError("fixed-candidate executable source artifact roles are invalid")
    identity_sources = identity["executable_sources"]
    for role, expected_path in _FIXED_CANDIDATE_SOURCE_PATHS.items():
        source_ref = source_artifacts.get(role)
        if (
            not isinstance(source_ref, dict)
            or set(source_ref) != {"path", "sha256"}
            or source_ref.get("path") != expected_path
        ):
            raise ValueError(f"fixed-candidate executable source reference mismatch: {role}")
        matching_inputs = [
            ref for ref in plan["inputs"]
            if ref.get("role") == "code" and ref.get("path") == expected_path
        ]
        if len(matching_inputs) != 1 or source_ref != {
            "path": matching_inputs[0]["path"],
            "sha256": matching_inputs[0]["sha256"],
        }:
            raise ValueError(f"fixed-candidate executable source is not its exact code input: {role}")
        if identity_sources.get(role) != source_ref["sha256"]:
            raise ValueError(f"fixed-candidate StrategyIdentity source hash mismatch: {role}")

    if plan.get("candidate_family") != plan.get("candidate_id"):
        raise ValueError("fixed-candidate candidate_family must equal candidate_id")
    periods = plan.get("evaluated_periods")
    if not isinstance(periods, list) or len(periods) != 1:
        raise ValueError("fixed-candidate observation requires exactly one evaluated period")
    period = periods[0]
    if not isinstance(period, dict) or set(period) != {"period_id", "start", "end", "previously_seen"}:
        raise ValueError("fixed-candidate evaluated period fields are invalid")
    if period.get("period_id") != "prospective_observation" or period.get("previously_seen") is not False:
        raise ValueError("fixed-candidate prospective period identity/exposure is invalid")
    period_start = _evidence_time(period.get("start"), "fixed-candidate period.start")
    period_end = _evidence_time(period.get("end"), "fixed-candidate period.end")
    expected_start = _evidence_time(observation.get("observation_start"), "observation_start")
    expected_end = _evidence_time(
        observation.get("observation_end_exclusive"), "observation_end_exclusive"
    )
    if period_start != expected_start or period_end != expected_end or period_start >= period_end:
        raise ValueError("fixed-candidate period must match the prospective observation window")
    split = plan.get("split")
    scope = plan.get("scope")
    if not isinstance(split, dict) or not isinstance(scope, dict):
        raise ValueError("fixed-candidate split and scope contracts are required")
    train_end = _evidence_time(split.get("train_end"), "fixed-candidate split.train_end")
    evaluation_start = _evidence_time(
        split.get("evaluation_start"), "fixed-candidate split.evaluation_start"
    )
    holdout_start = _evidence_time(
        split.get("holdout_start"), "fixed-candidate split.holdout_start"
    )
    scope_start = _evidence_time(scope.get("start"), "fixed-candidate scope.start")
    scope_end = _evidence_time(scope.get("end"), "fixed-candidate scope.end")
    if train_end != expected_start or evaluation_start != expected_start:
        raise ValueError("fixed-candidate split must start at the prospective observation boundary")
    if holdout_start != _evidence_time(
        observation.get("prospective_holdout_start"), "prospective_holdout_start"
    ):
        raise ValueError("fixed-candidate split holdout conflicts with observation contract")
    if not expected_start < holdout_start < expected_end:
        raise ValueError("fixed-candidate holdout must fall inside the prospective window")
    if scope_start != expected_start - timedelta(hours=1) or scope_end != expected_end:
        raise ValueError("fixed-candidate scope must match the prospective window and one-hour warm-up")
    if plan.get("split", {}).get("holdout_previously_seen") is not False:
        raise ValueError("fixed-candidate observation cannot be previously seen")
    digest(plan)


def _validate_raw_control_replay_plan_v2(plan: dict, root: Path) -> None:
    """Validate the optional raw-control replay contract on v2 plans."""
    if "raw_control_replay" not in plan:
        return

    replay = plan["raw_control_replay"]
    fields = {
        "schema_version",
        "extra_latency_bars",
        "random_runs",
        "seed",
        "sampling_algorithm",
        "source_window_id",
        "implementation_artifact",
        "frames_serializer_artifact",
    }
    if not isinstance(replay, dict) or set(replay) != fields:
        raise ValueError("raw_control_replay must contain exactly the registered fields")
    if replay.get("schema_version") != "registered_raw_control_replay_plan_v1":
        raise ValueError("raw_control_replay schema_version is unsupported")
    for field, maximum in (("extra_latency_bars", 24), ("random_runs", 1000)):
        value = replay.get(field)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"raw_control_replay.{field} must be an exact integer from 1 to {maximum}")
    if type(replay.get("seed")) is not int:
        raise ValueError("raw_control_replay.seed must be an exact integer")
    if replay.get("sampling_algorithm") != "sha256_ranked_raw_bar_clock_without_replacement_v1":
        raise ValueError("raw_control_replay.sampling_algorithm is unsupported")
    implementation_artifact = replay.get("implementation_artifact")
    if not isinstance(implementation_artifact, dict) or set(implementation_artifact) != {"path", "sha256"}:
        raise ValueError("raw_control_replay.implementation_artifact must contain exactly path and sha256")
    if implementation_artifact.get("path") != "analysis/strategy_factory/registered_control_replay.py":
        raise ValueError("raw_control_replay implementation must use the registered static helper path")
    reference(root, implementation_artifact)
    inputs = plan.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("raw_control_replay requires registered plan inputs")
    implementation_path_key = _registered_path_key(implementation_artifact["path"])
    matching_code_inputs = [
        ref for ref in inputs
        if isinstance(ref, dict)
        and ref.get("role") == "code"
        and _registered_path_key(ref.get("path")) == implementation_path_key
        and ref.get("sha256") == implementation_artifact["sha256"]
    ]
    if len(matching_code_inputs) != 1:
        raise ValueError(
            "raw_control_replay.implementation_artifact must match exactly one registered code input"
        )
    serializer_artifact = replay.get("frames_serializer_artifact")
    if (
        not isinstance(serializer_artifact, dict)
        or set(serializer_artifact) != {"path", "sha256"}
        or serializer_artifact.get("path") != "analysis/strategy_factory/registered_control_frames.py"
    ):
        raise ValueError("raw_control_replay.frames_serializer_artifact must pin the registered frame codec")
    reference(root, serializer_artifact)
    serializer_path_key = _registered_path_key(serializer_artifact["path"])
    matching_serializer_inputs = [
        ref for ref in inputs
        if isinstance(ref, dict)
        and ref.get("role") == "code"
        and _registered_path_key(ref.get("path")) == serializer_path_key
        and ref.get("sha256") == serializer_artifact["sha256"]
    ]
    if len(matching_serializer_inputs) != 1:
        raise ValueError(
            "raw_control_replay.frames_serializer_artifact must match exactly one registered code input"
        )
    source_window_id = replay.get("source_window_id")
    if (
        not isinstance(source_window_id, str)
        or not source_window_id.strip()
        or len(source_window_id) > 256
        or any(ord(character) < 32 or ord(character) == 127 for character in source_window_id)
    ):
        raise ValueError("raw_control_replay.source_window_id must be safe non-empty text")

    execution = plan.get("execution")
    if not isinstance(execution, dict) or "timing_source_window_id" not in execution:
        raise ValueError("raw_control_replay requires explicit execution.timing_source_window_id")
    if execution["timing_source_window_id"] != source_window_id:
        raise ValueError("raw_control_replay.source_window_id must match execution.timing_source_window_id")
    if source_window_id != "full_scope":
        raise ValueError("raw_control_replay currently supports only the complete prepared frame scope")


def validate_plan(plan: dict, root: Path) -> None:
    """Validate one version of the registered plan, without upgrading v1."""
    if not isinstance(plan, dict):
        raise ValueError("research plan must be a JSON object")
    version = plan.get("schema_version")
    if version == "research_plan_v1":
        if plan.get("execution", {}).get("walk_forward_lifecycle") is not None:
            raise ValueError("continuous forward lifecycle requires research_plan_v2")
        _validate_plan_v1(plan, root)
        return
    if version != "research_plan_v2":
        raise ValueError("research_plan_v1 or research_plan_v2 required")
    _validate_raw_control_replay_plan_v2(plan, root)
    registered_long = _is_registered_long_execution_plan(plan)
    registered_short = _is_registered_short_execution_plan(plan)
    if registered_long and _trial_specs_by_id(plan) is None:
        raise ValueError(
            "registered LONG plan requires a valid non-empty preregistered trial_specs roster"
        )
    if registered_short and _trial_specs_by_id(plan) is None:
        raise ValueError(
            "registered SHORT plan requires a valid non-empty preregistered trial_specs roster"
        )
    if "experiment_mode" in plan:
        _validate_fixed_candidate_plan_v2(plan, root)
        return
    _validate_plan_v1({**plan, "schema_version": "research_plan_v1"}, root)
    identity = plan.get("strategy_identity")
    if not isinstance(identity, dict):
        raise ValueError("v2 strategy_identity object required")
    from analysis.pipeline_contracts import StrategyIdentity
    StrategyIdentity.from_dict(identity)
    claimed_hash = identity.get("identity_hash")
    if not isinstance(claimed_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_hash):
        raise ValueError("v2 strategy_identity.identity_hash required")
    if claimed_hash != digest({key: value for key, value in identity.items() if key != "identity_hash"}):
        raise ValueError("v2 strategy_identity hash mismatch")
    for key in ("candidate_id", "candidate_version"):
        if identity.get(key) != plan[key]:
            raise ValueError(f"v2 strategy_identity {key} mismatch")
    if identity.get("blueprint_hash") != digest(_read_verified_json(root, plan["blueprint"])):
        raise ValueError("v2 strategy_identity blueprint hash mismatch")
    if identity.get("execution_profile_hash") != plan["execution"]["profile_hash"]:
        raise ValueError("v2 strategy_identity execution profile hash mismatch")
    if identity.get("parameter_hash") != plan["selection"]["parameter_hash"]:
        raise ValueError("v2 strategy_identity parameter hash mismatch")
    sources = identity.get("executable_sources")
    if not isinstance(sources, dict):
        raise ValueError("v2 strategy_identity requires executable source roles")
    source_artifacts = plan.get("executable_source_artifacts")
    if not isinstance(source_artifacts, dict) or set(source_artifacts) != set(sources):
        raise ValueError("v2 executable source artifact roles must exactly match StrategyIdentity")
    for role, source_ref in source_artifacts.items():
        if not isinstance(source_ref, dict) or set(source_ref) != {"path", "sha256"}:
            raise ValueError(f"v2 executable source artifact reference is invalid: {role}")
        # Apply the same root/path/content checks used for ordinary plan inputs,
        # then bind the role to one exact registered code or execution input.
        reference(root, source_ref)
        source_path_key = _registered_path_key(source_ref["path"])
        matching_inputs = [
            ref for ref in plan["inputs"]
            if ref.get("role") in {"code", "execution"}
            and _registered_path_key(ref.get("path")) == source_path_key
            and ref.get("sha256") == source_ref["sha256"]
        ]
        if len(matching_inputs) != 1:
            raise ValueError(
                f"v2 executable source artifact is not exactly one registered code/execution input: {role}"
            )
        if source_ref["sha256"] != sources[role]:
            raise ValueError(f"v2 StrategyIdentity source hash mismatch: {role}")
    family = plan.get("candidate_family")
    if not isinstance(family, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", family):
        raise ValueError("v2 candidate_family required")
    periods = plan.get("evaluated_periods")
    if not isinstance(periods, list) or not periods:
        raise ValueError("v2 evaluated_periods required")
    period_ids: set[str] = set()
    holdout_start = _evidence_time(plan["split"]["holdout_start"], "v2 split.holdout_start")
    scope_end = _evidence_time(plan["scope"]["end"], "v2 scope.end")
    for period in periods:
        if not isinstance(period, dict) or not isinstance(period.get("period_id"), str) or not period["period_id"]:
            raise ValueError("v2 evaluated_period requires period_id")
        if period["period_id"] in period_ids:
            raise ValueError("v2 evaluated_period ids must be unique")
        period_ids.add(period["period_id"])
        period_start = _evidence_time(period.get("start"), "v2 evaluated_period.start")
        period_end = _evidence_time(period.get("end"), "v2 evaluated_period.end")
        if period_start >= period_end:
            raise ValueError("v2 evaluated_period is not chronological")
        if type(period.get("previously_seen")) is not bool:
            raise ValueError("v2 evaluated_period must declare prior exposure")
        if (period["previously_seen"] and not plan["split"]["holdout_previously_seen"]
                and period_start < scope_end and period_end > holdout_start):
            raise ValueError("v2 holdout exposure contradicts previously seen evaluated period")
    selection = plan["selection"]
    if (selection.get("metric") != "train_score" or selection.get("score_formula") != "sum_net_bps"
            or selection.get("direction") not in {"max", "min"}
            or selection.get("tie_breaker") != "lexicographic_trial_id"):
        raise ValueError("v2 train-only score formula/metric/direction/tie-breaker required")
    expected_objective = "maximize_train_score" if selection["direction"] == "max" else "minimize_train_score"
    if selection.get("objective") != expected_objective:
        raise ValueError("v2 selection objective disagrees with train-only direction")
    if not registered_long:
        _trial_specs_by_id(plan)
    digest(plan)


def register(plan: dict, root: Path = ROOT) -> Path:
    validate_plan(plan, root)
    folder = root / STORE / plan["experiment_id"]
    target = folder / "registration.json"
    # Historical v1 registrations remain readable and idempotently verifiable,
    # but no caller-selected root may create a fresh v1 identity. Tests seed
    # historical fixtures explicitly instead of bypassing this boundary.
    if plan["schema_version"] == "research_plan_v1" and not target.exists():
        raise ValueError("CAPABILITY_REQUIRED: research_plan_v1 is read-only; register research_plan_v2")
    if target.exists():
        existing = registration(root, target)
        if existing.get("plan_hash") != digest(plan) or existing.get("registration_hash") != digest({k: v for k, v in existing.items() if k != "registration_hash"}):
            raise ValueError("registered experiment is immutable; use a new experiment/version")
        return target
    observation = plan.get("forward_observation_contract")
    if plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE:
        observation_start = _evidence_time(
            observation.get("observation_start"), "observation_start"
        )
        if observation_start <= datetime.now(timezone.utc):
            raise ValueError("fixed-candidate prospective start must be strictly after registration time")
    folder.mkdir(parents=True, exist_ok=True)
    # Recheck at the persisted registration timestamp so crossing the boundary
    # during filesystem setup cannot mint a late prospective registration.
    registered_at = datetime.now(timezone.utc)
    if (
        plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE
        and _evidence_time(observation.get("observation_start"), "observation_start") <= registered_at
    ):
        try:
            folder.rmdir()
        except OSError:
            pass
        raise ValueError("fixed-candidate prospective start must be strictly after registration time")
    registration_version = (
        "research_registration_v2" if plan["schema_version"] == "research_plan_v2"
        else "research_registration_v1"
    )
    value = {"schema_version": registration_version, "registered_at": registered_at.isoformat(), "plan_hash": digest(plan), "plan": plan}
    value["registration_hash"] = digest(value)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return target


def registration(root: Path, path: Path, *, verified_value: dict | None = None) -> dict:
    root_path = _normalized_root(root)
    try:
        input_path = Path(path).resolve(strict=True)
        relative = input_path.relative_to(root_path).as_posix()
    except (OSError, ValueError) as exc:
        raise ValueError("registration must come from canonical store") from exc
    path_hash = file_hash(input_path)
    _, raw = _read_verified_bytes(
        root_path,
        {"path": relative, "sha256": path_hash},
        "research registration",
    )
    value = _parse_json_bytes(raw, "research registration")
    if not isinstance(value, dict):
        raise ValueError("research registration must be a JSON object")
    if verified_value is not None and verified_value != value:
        raise ValueError("supplied registration value differs from verified on-disk contents")
    if value.get("schema_version") not in {"research_registration_v1", "research_registration_v2"}:
        raise ValueError("unknown research registration version")
    if value.get("plan", {}).get("schema_version") != value["schema_version"].replace("registration", "plan"):
        raise ValueError("research registration/plan schema mismatch")
    if value.get("registration_hash") != digest({k: v for k, v in value.items() if k != "registration_hash"}) or value.get("plan_hash") != digest(value["plan"]):
        raise ValueError("registration hash mismatch")
    plan = value["plan"]
    if plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE:
        registered_at = _evidence_time(value.get("registered_at"), "registration time")
        observation_start = _evidence_time(
            plan.get("forward_observation_contract", {}).get("observation_start"),
            "observation_start",
        )
        if registered_at >= observation_start:
            raise ValueError("registration must precede prospective observation start")
    expected = root_path / STORE / value["plan"]["experiment_id"] / "registration.json"
    try:
        canonical_path = Path(path).resolve(strict=True)
    except OSError as exc:
        raise ValueError("registration must come from canonical store") from exc
    if canonical_path != expected:
        raise ValueError("registration must come from canonical store")
    validate_plan(value["plan"], root)
    return value


def _validate_report_v1(
    report: dict,
    root: Path = ROOT,
    *,
    allow_v2_registration: bool = False,
    v2_selected_context: dict[str, Any] | None = None,
) -> dict:
    """Fail-closed report contract. PASS evidence still requires code review."""
    if not isinstance(report, dict):
        raise ValueError("research report must be a JSON object")
    if report.get("schema_version") != "research_report_v1":
        raise ValueError("research_report_v1 required")
    if not isinstance(report.get("registration"), dict):
        raise ValueError("report registration artifact reference required")
    reg_path, reg_raw = _read_verified_bytes(root, report["registration"], "report registration")
    reg_value = _parse_json_bytes(reg_raw, "report registration")
    if not isinstance(reg_value, dict):
        raise ValueError("report registration must be a JSON object")
    reg = registration(root, reg_path, verified_value=reg_value)
    if reg.get("schema_version") == "research_registration_v2" and not allow_v2_registration:
        raise ValueError("v2 registration requires research_report_v2")
    plan = reg["plan"]
    for key in ("candidate_id", "candidate_version", "experiment_id"):
        if report.get(key) != plan[key]:
            raise ValueError(f"report identity drift: {key}")
    if not (instant(reg["registered_at"]) <= instant(report["started_at"]) <= instant(report["finished_at"])):
        raise ValueError("run precedes registration or has invalid chronology")
    if report.get("training_pnl_included_in_headline") is not False:
        raise ValueError("training PnL cannot enter headline performance")
    if not isinstance(report.get("conclusion"), str) or not report["conclusion"].strip():
        raise ValueError("written conclusion required, including failures")
    trials = report.get("trials")
    if not isinstance(trials, list) or not trials or any(not isinstance(trial, dict) for trial in trials):
        raise ValueError("typed trial outcomes required")
    if len(trials) > plan["selection"]["max_trials"]:
        raise ValueError("trial budget violated or attempts missing")
    trial_ids = [trial.get("trial_id") for trial in trials]
    if any(not isinstance(trial_id, str) or not trial_id for trial_id in trial_ids):
        raise ValueError("trial identities required")
    if len(set(trial_ids)) != len(trial_ids) or report.get("selected_trial_id") not in trial_ids:
        raise ValueError("unique trial identities and explicit selected trial required")
    for trial in trials:
        if trial.get("status") not in {"PASS", "FAIL", "ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"}:
            raise ValueError("all trial outcomes must be explicit")
        if not isinstance(trial.get("artifact"), dict):
            raise ValueError("trial artifact reference required")
        reference(root, trial["artifact"])
    report_artifacts = report.get("artifacts")
    if not isinstance(report_artifacts, dict):
        raise ValueError("report artifacts object required")
    verified_report_artifacts: dict[str, tuple[Path, bytes]] = {}
    for role in ("ledger", "baseline_comparison", "environment", "human_report"):
        if not isinstance(report_artifacts.get(role), dict):
            raise ValueError(f"report artifact reference required: {role}")
        verified_report_artifacts[role] = _read_verified_bytes(
            root, report_artifacts[role], f"report {role} artifact"
        )
    windows = report.get("metrics", {})
    if not isinstance(windows, dict) or set(windows) != {"train_diagnostic", "evaluation", "holdout", "recent_120d"}:
        raise ValueError("separate train/evaluation/holdout/recent metrics required")
    for window, metrics in windows.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"metric window must be an object: {window}")
        if metrics.get("return_basis") != "unlevered_fixed_notional_bps" or type(metrics.get("trade_count")) is not int or metrics["trade_count"] < 0:
            raise ValueError(f"invalid metric units/count: {window}")
        for key in ("net_bps", "gross_winner_bps", "gross_loser_bps", "max_dd_bps"):
            if type(metrics.get(key)) not in {int, float} or not math.isfinite(metrics[key]):
                raise ValueError(f"non-finite/missing metric: {window}.{key}")
        if metrics["gross_winner_bps"] < 0 or metrics["gross_loser_bps"] > 0 or metrics["max_dd_bps"] < 0:
            raise ValueError("invalid gain/loss/DD sign")
    checks = report.get("checks", {})
    if not isinstance(checks, dict) or set(checks) != set(CHECKS) or any(not isinstance(checks[name], dict) for name in CHECKS):
        raise ValueError("fixed check matrix required; metadata is not a gate")
    unresolved = []
    performance_context = {
        "plan": plan,
        "registered_ledger_ref": report["artifacts"]["ledger"],
    }
    if v2_selected_context is not None:
        performance_context["v2_selected_context"] = v2_selected_context
    for name, expected_method in CHECKS.items():
        if name == "walk_forward" and plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
            expected_method = _forward_evidence_method(plan)
        check = checks[name]
        status = check.get("status")
        if status not in {"PASS", "FAIL", "NOT_VALIDATED", "NON_COMPARABLE"}:
            raise ValueError(f"unknown check status: {name}")
        validate_monte_carlo_failure = name == "monte_carlo" and status == "FAIL"
        validate_forward_failure = name == "walk_forward" and status == "FAIL" and plan.get(
            "execution", {}
        ).get("walk_forward_lifecycle") == "continuous_shared_engine_v1"
        if status == "PASS" or validate_monte_carlo_failure or validate_forward_failure:
            if not isinstance(check.get("evidence"), dict):
                raise ValueError(f"{status} check requires evidence reference: {name}")
            evidence = _read_verified_json(root, check["evidence"])
            expected = {"check_id": name, "method": expected_method, "status": status, "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"], "registration_hash": reg["registration_hash"]}
            if any(evidence.get(key) != value for key, value in expected.items()):
                raise ValueError(f"evidence method/identity/status mismatch: {name}")
            _validate_pass_evidence(name, evidence, root, context=performance_context, expected_status=status)
            if status == "FAIL":
                if not isinstance(check.get("reason"), str) or not check["reason"].strip():
                    raise ValueError(f"failed check needs reason: {name}")
                unresolved.append(name)
        else:
            if not isinstance(check.get("reason"), str) or not check["reason"].strip():
                raise ValueError(f"unresolved check needs reason: {name}")
            unresolved.append(name)
    if plan["split"]["holdout_previously_seen"]:
        unresolved.append("fresh_untouched_holdout_missing")
    reconciliation = {"status": "NOT_VALIDATED"}
    if checks["ledger_arithmetic"]["status"] == "PASS":
        from analysis.strategy_factory.ledger_reconciliation import reconcile_ledger
        ledger_path, ledger_bytes = verified_report_artifacts["ledger"]
        reconciliation = reconcile_ledger(
            ledger_path,
            plan,
            windows,
            report.get("ledger_dimensions", {}),
            verified_bytes=ledger_bytes,
        )
    digest(report)
    return {"status": "REPORT_CONTRACT_PASS", "ledger_reconciliation": reconciliation, "research_status": "RESEARCH_MORE" if unresolved else "EVIDENCE_REVIEW_REQUIRED", "unresolved": unresolved, "registration_hash": reg["registration_hash"], "report_hash": digest(report), "live_eligibility": "BLOCKED", "warning": "Arithmetic reconciliation is not proof of alpha or independent signal correctness; no automatic quality or shadow approval."}


def _validated_train_score(
    root: Path,
    artifact_ref: dict,
    *,
    trial_id: str,
    receipt_hash: str,
    strategy_identity_hash: str,
    train_start: datetime,
    train_end: datetime,
    engine_trade_rows: list[dict[str, Any]] | None = None,
) -> float:
    """Recompute a v2 selection score from bounded training trade observations."""
    payload = _read_verified_json(root, artifact_ref)
    expected = {
        "artifact_kind": "train_observations",
        "trial_id": trial_id,
        "receipt_hash": receipt_hash,
        "strategy_identity_hash": strategy_identity_hash,
        "score_formula": "sum_net_bps",
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("v2 train observations are not bound to the selected receipt and formula")
    if (_evidence_time(payload.get("window_start"), "v2 train window start") != train_start
            or _evidence_time(payload.get("window_end"), "v2 train window end") != train_end):
        raise ValueError("v2 train observation window differs from the registered training interval")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("v2 train observations require a row list")
    seen: set[str] = set()
    measurements: list[float] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("v2 train observation row is malformed")
        event_id = row.get("event_id", row.get("trade_id"))
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            raise ValueError("v2 train observations require unique event identities")
        seen.add(event_id)
        aggregate_cost = "total_cost_bps" in row
        if aggregate_cost:
            signal_time = _evidence_time(row.get("signal_time"), f"v2 train row[{index}] signal_time")
            signal = signal_time + timedelta(hours=1)
            if "signal_available_at" in row and _evidence_time(
                row["signal_available_at"], f"v2 train row[{index}] signal_available_at"
            ) != signal:
                raise ValueError("v2 aggregate-cost train signal availability must be signal_time plus one hour")
        else:
            signal = _evidence_time(row.get("signal_available_at"), f"v2 train row[{index}] signal")
        outcome = _evidence_time(row.get("outcome_available_at"), f"v2 train row[{index}] outcome")
        if not (train_start <= signal <= outcome <= train_end):
            raise ValueError("v2 selection observation uses evaluation/holdout or unavailable outcome")
        if aggregate_cost:
            required_fields = ("gross_return_bps", "total_cost_bps", "funding_pnl_bps", "net_return_bps")
            net_field = "net_return_bps"
            if row.get("funding_status") != "NOT_MODELED":
                raise ValueError("v2 aggregate-cost train observations require funding_status=NOT_MODELED")
            if not _finite_number(row.get("total_cost_bps")) or row["total_cost_bps"] < 0:
                raise ValueError("v2 aggregate-cost train observation has invalid total_cost_bps")
            if row["funding_pnl_bps"] != 0:
                raise ValueError("v2 aggregate-cost diagnostic observations must use zero modeled funding")
        else:
            required_fields = ("gross_return_bps", "fee_bps", "slippage_bps", "funding_pnl_bps", "net_bps")
            net_field = "net_bps"
        for field in required_fields:
            if not _finite_number(row.get(field)):
                raise ValueError(f"v2 train observation has invalid {field}")
        if aggregate_cost:
            expected_net = row["gross_return_bps"] - row["total_cost_bps"] + row["funding_pnl_bps"]
        else:
            if row["fee_bps"] < 0 or row["slippage_bps"] < 0:
                raise ValueError("v2 train observation costs must be nonnegative")
            expected_net = row["gross_return_bps"] - row["fee_bps"] - row["slippage_bps"] + row["funding_pnl_bps"]
        if not math.isclose(float(row[net_field]), float(expected_net), rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("v2 train observation arithmetic mismatch")
        if aggregate_cost and (not isinstance(row.get("trade_id"), str) or row["trade_id"] != event_id):
            raise ValueError("v2 aggregate-cost train observations require the engine trade_id")
        measurements.append(float(row[net_field]))

    if any(isinstance(row, dict) and "total_cost_bps" in row for row in rows):
        if engine_trade_rows is None:
            raise ValueError("v2 aggregate-cost train observations require registered engine trade rows")
        expected_rows: dict[str, dict[str, Any]] = {}
        for index, engine_row in enumerate(engine_trade_rows):
            if not isinstance(engine_row, dict):
                raise ValueError("registered engine trade row is malformed")
            trade_id = engine_row.get("trade_id")
            if not isinstance(trade_id, str) or not trade_id or trade_id in expected_rows:
                raise ValueError("registered engine trade rows require unique trade_id values")
            signal_time = _evidence_time(engine_row.get("signal_time"), f"registered engine trade[{index}] signal_time")
            available_at = signal_time + timedelta(hours=1)
            outcome = _evidence_time(
                engine_row.get("outcome_available_at"),
                f"registered engine trade[{index}] outcome_available_at",
            )
            if outcome < available_at:
                raise ValueError("registered engine trade outcome precedes closed-candle availability")
            if available_at >= train_start and outcome <= train_end:
                expected_rows[trade_id] = {
                    "signal_time": signal_time,
                    "signal_available_at": available_at,
                    "outcome_available_at": outcome,
                    "gross_return_bps": engine_row.get("gross_return_bps"),
                    "total_cost_bps": engine_row.get(
                        "cost_bps", engine_row.get("aggregate_round_trip_cost_bps")
                    ),
                    "net_return_bps": engine_row.get("net_return_bps"),
                    "funding_status": engine_row.get("funding_status"),
                }
        observed_by_id = {
            row["trade_id"]: row for row in rows
            if isinstance(row, dict) and isinstance(row.get("trade_id"), str)
        }
        if len(observed_by_id) != len(rows) or set(observed_by_id) != set(expected_rows):
            raise ValueError("v2 aggregate-cost observations do not cover the eligible engine trades exactly")
        for trade_id, expected in expected_rows.items():
            row = observed_by_id[trade_id]
            if (
                _evidence_time(row.get("signal_time"), f"v2 train {trade_id} signal_time")
                != expected["signal_time"]
                or _evidence_time(row.get("outcome_available_at"), f"v2 train {trade_id} outcome")
                != expected["outcome_available_at"]
                or row.get("funding_status") != expected["funding_status"]
                or expected["funding_status"] != "NOT_MODELED"
            ):
                raise ValueError("v2 aggregate-cost observations disagree with registered engine trade timing/funding")
            for field in ("gross_return_bps", "total_cost_bps", "net_return_bps"):
                _assert_close(row.get(field), expected[field], f"v2 aggregate-cost train {trade_id} {field}")
    return math.fsum(measurements)


def _registered_train_engine_rows(
    root: Path, result: dict, receipt: dict, plan: dict
) -> list[dict[str, Any]]:
    """Read the selected result's identity-bound execution ledger for train scoring."""
    artifacts = result.get("execution_artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("v2 aggregate-cost train observations require execution artifacts")
    execution_ref = artifacts.get("execution")
    ledger_ref = artifacts.get("ledger")
    if not isinstance(execution_ref, dict) or not isinstance(ledger_ref, dict):
        raise ValueError("v2 aggregate-cost train observations require execution and ledger artifacts")
    execution = _read_verified_json(root, execution_ref)
    ledger = _read_verified_json(root, ledger_ref)
    identity = plan.get("strategy_identity", {})
    expected = {
        "experiment_id": plan.get("experiment_id"),
        "trial_id": receipt.get("trial_id"),
        "receipt_hash": receipt.get("receipt_hash"),
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity.get("identity_hash") if isinstance(identity, dict) else None,
    }
    if (
        execution.get("execution_hash")
        != digest({key: value for key, value in execution.items() if key != "execution_hash"})
        or execution.get("ledger_artifact") != ledger_ref
        or any(execution.get(key) != value for key, value in expected.items())
        or any(ledger.get(key) != value for key, value in expected.items())
        or ledger.get("ledger_hash")
        != digest({key: value for key, value in ledger.items() if key != "ledger_hash"})
    ):
        raise ValueError("v2 train execution ledger is not bound to its receipt and strategy identity")
    rows = ledger.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("v2 train execution ledger requires typed trade rows")
    return rows


def _validate_trial_spec_result(
    root: Path,
    result: dict,
    receipt: dict,
    plan: dict,
    *,
    trial_specs_by_id: dict[str, dict] | None = None,
) -> None:
    """Apply the v2 per-trial result contract when an immutable roster exists."""
    if trial_specs_by_id is None:
        trial_specs_by_id = _trial_specs_by_id(plan)
    if trial_specs_by_id is None:
        return

    trial_id = receipt.get("trial_id")
    spec = trial_specs_by_id.get(trial_id) if isinstance(trial_id, str) else None
    if spec is None or receipt.get("parameter_hash") != spec["trial_config_hash"]:
        raise ValueError("v2 durable receipt does not match its registered trial configuration")
    if result.get("trial_id") != trial_id or result.get("parameter_hash") != receipt.get("parameter_hash"):
        raise ValueError("v2 trial result parameter_hash does not match its durable receipt")
    if result.get("score_window") != "train_only":
        raise ValueError("v2 trial result score_window must be train_only")

    status = result.get("status")
    score = result.get("train_score")
    observations_ref = result.get("train_observations_artifact")
    completed_research_more = status == "RESEARCH_MORE" and result.get("finished_at") is not None
    if status in {"PASS", "FAIL"} or completed_research_more:
        if not _finite_number(score):
            raise ValueError("completed v2 trial requires a finite train_score")
        if not isinstance(observations_ref, dict):
            raise ValueError("completed v2 trial result requires a train-observations artifact")
        if completed_research_more:
            started_at = _evidence_time(result.get("started_at"), "completed RESEARCH_MORE started_at")
            finished_at = _evidence_time(result.get("finished_at"), "completed RESEARCH_MORE finished_at")
            claimed_at = _evidence_time(receipt.get("claimed_at"), "completed RESEARCH_MORE claim")
            if not claimed_at <= started_at <= finished_at:
                raise ValueError("completed RESEARCH_MORE execution has invalid chronology")
        identity = plan.get("strategy_identity")
        scope = plan.get("scope")
        split = plan.get("split")
        if not isinstance(identity, dict) or not isinstance(scope, dict) or not isinstance(split, dict):
            raise ValueError("v2 trial result cannot validate train observations without registered identity and window")
        observation_payload = _read_verified_json(root, observations_ref)
        observation_rows = observation_payload.get("rows") if isinstance(observation_payload, dict) else None
        engine_trade_rows = None
        if isinstance(observation_rows, list) and any(
            isinstance(row, dict) and "total_cost_bps" in row for row in observation_rows
        ):
            engine_trade_rows = _registered_train_engine_rows(root, result, receipt, plan)
        derived_score = _validated_train_score(
            root,
            observations_ref,
            trial_id=trial_id,
            receipt_hash=receipt.get("receipt_hash"),
            strategy_identity_hash=identity.get("identity_hash"),
            train_start=_evidence_time(scope.get("start"), "v2 registered train start"),
            train_end=_evidence_time(split.get("train_end"), "v2 registered train end"),
            engine_trade_rows=engine_trade_rows,
        )
        if not math.isclose(float(score), derived_score, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("v2 trial result train_score disagrees with registered observations")
    elif status in {"ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"}:
        if score is not None:
            raise ValueError("incomplete v2 trial result cannot have a train_score")
        if result.get("finished_at") is not None:
            raise ValueError("incomplete v2 trial result cannot have finished_at")
        reason = result.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("incomplete v2 trial result requires an explicit reason")
        if observations_ref is not None:
            raise ValueError("incomplete v2 trial result cannot have train observations")
    else:
        raise ValueError("v2 trial result status is unsupported")


def _registered_portfolio_snapshot_inputs(
    root: Path,
    plan: dict[str, Any],
    execution: dict[str, Any],
) -> dict[str, Any]:
    """Return only execution snapshots bound to exact registered input bytes."""
    bundle = execution.get("portfolio_diagnostic_snapshots")
    if bundle is None:
        return {}
    if not isinstance(bundle, dict) or set(bundle) - {
        "marks", "funding", "expected_funding_schedule"
    }:
        raise ValueError("registered portfolio snapshot bundle is malformed")

    schemas = {
        "marks": ("registered_portfolio_mark_snapshot_v1", {"data"}),
        "funding": ("registered_portfolio_funding_snapshot_v1", {"data", "context"}),
        "expected_funding_schedule": (
            "registered_portfolio_funding_schedule_snapshot_v1", {"data", "context"}
        ),
    }
    identity = plan.get("strategy_identity")
    identity_hash = identity.get("identity_hash") if isinstance(identity, dict) else None
    engine_input_hash = execution.get("engine_input_hash")
    if not isinstance(identity_hash, str) or not isinstance(engine_input_hash, str):
        raise ValueError("registered portfolio snapshots require strategy and engine identity")

    inputs = plan.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("registered portfolio snapshots require registered plan inputs")
    verified: dict[str, dict[str, Any]] = {}
    source_bytes_by_ref: dict[tuple[str, str], bytes] = {}
    for label, snapshot in bundle.items():
        if snapshot is None:
            continue
        schema, allowed_roles = schemas[label]
        required = {
            "schema_version", "strategy_identity_hash", "engine_input_hash",
            "source_artifacts", "rows", "snapshot_sha256",
        }
        if not isinstance(snapshot, dict) or set(snapshot) != required:
            raise ValueError(f"registered portfolio {label} snapshot is malformed")
        if snapshot.get("schema_version") != schema:
            raise ValueError(f"registered portfolio {label} snapshot schema mismatch")
        if snapshot.get("strategy_identity_hash") != identity_hash:
            raise ValueError(f"registered portfolio {label} snapshot strategy identity mismatch")
        if snapshot.get("engine_input_hash") != engine_input_hash:
            raise ValueError(f"registered portfolio {label} snapshot engine input mismatch")
        if snapshot.get("snapshot_sha256") != digest(
            {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
        ):
            raise ValueError(f"registered portfolio {label} snapshot hash mismatch")
        sources = snapshot.get("source_artifacts")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"registered portfolio {label} snapshot has no pinned sources")
        seen: set[tuple[str, str]] = set()
        for source in sources:
            if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
                raise ValueError(f"registered portfolio {label} snapshot source is malformed")
            key = (source.get("path"), source.get("sha256"))
            if key in seen:
                raise ValueError(f"registered portfolio {label} snapshot source is duplicated")
            seen.add(key)
            matches = [
                item for item in inputs
                if isinstance(item, dict)
                and item.get("role") in allowed_roles
                and item.get("path") == key[0]
                and item.get("sha256") == key[1]
            ]
            if len(matches) != 1:
                raise ValueError(f"registered portfolio {label} snapshot source is not uniquely pinned")
            _, source_bytes = _read_verified_bytes(
                root, matches[0], f"registered portfolio {label} snapshot source"
            )
            source_bytes_by_ref[key] = source_bytes

        if label == "expected_funding_schedule":
            execution_plan = plan.get("execution")
            limits = execution_plan.get("portfolio_risk_limits") if isinstance(execution_plan, dict) else None
            schedule_ref = limits.get("expected_funding_schedule_artifact") if isinstance(limits, dict) else None
            if not isinstance(schedule_ref, dict) or not any(
                source.get("path") == schedule_ref.get("path")
                and source.get("sha256") == schedule_ref.get("sha256")
                for source in sources
            ):
                raise ValueError("registered portfolio schedule snapshot is not bound to the registered schedule")
        verified[label] = snapshot
    return {
        "mark_snapshot": verified.get("marks"),
        "funding_snapshot": verified.get("funding"),
        "expected_funding_schedule": verified.get("expected_funding_schedule"),
        "registered_source_bytes": source_bytes_by_ref,
    }


def _validate_registered_portfolio_diagnostic(
    root: Path,
    result: dict,
    receipt: dict,
    plan: dict,
) -> None:
    """Rebuild and compare the raw-execution portfolio diagnostic artifact."""
    artifacts = result.get("execution_artifacts")
    required_execution_keys = {"execution", "decision_trace", "ledger"}
    if not isinstance(artifacts, dict) or not required_execution_keys.issubset(artifacts):
        raise ValueError("registered raw execution is missing its execution evidence artifacts")
    if "portfolio_diagnostic" not in artifacts:
        raise ValueError("registered raw execution is missing its portfolio diagnostic evidence artifact")
    expected_keys = {"execution", "decision_trace", "ledger", "portfolio_diagnostic"}
    if "raw_control_replay" in plan:
        expected_keys.add("engine_frames_snapshot")
    if not isinstance(artifacts, dict) or set(artifacts) != expected_keys:
        raise ValueError("registered raw execution requires its exact portfolio diagnostic artifact roster")

    experiment_id = plan.get("experiment_id")
    receipt_hash = receipt.get("receipt_hash")
    if not isinstance(experiment_id, str) or not experiment_id or not isinstance(receipt_hash, str):
        raise ValueError("registered portfolio diagnostic requires experiment and receipt identity")
    expected_path = (
        Path("analysis/research_protocol/trial_results_v2")
        / experiment_id
        / receipt_hash
        / "portfolio_diagnostic.json"
    ).as_posix()
    diagnostic_ref = artifacts.get("portfolio_diagnostic")
    if not isinstance(diagnostic_ref, dict) or diagnostic_ref.get("path") != expected_path:
        raise ValueError("registered portfolio diagnostic reference is not receipt-bound")

    execution_ref = artifacts.get("execution")
    ledger_ref = artifacts.get("ledger")
    execution = _read_verified_json(root, execution_ref)
    ledger = _read_verified_json(root, ledger_ref)
    from analysis.strategy_factory.registered_portfolio_execution import (
        build_registered_portfolio_execution_evidence,
    )

    snapshot_inputs = _registered_portfolio_snapshot_inputs(root, plan, execution)
    expected = build_registered_portfolio_execution_evidence(
        plan,
        receipt,
        execution,
        ledger,
        execution_artifact_ref=execution_ref,
        ledger_artifact_ref=ledger_ref,
        **snapshot_inputs,
    )
    diagnostic = _read_verified_json(root, diagnostic_ref)
    if diagnostic != expected:
        raise ValueError("registered portfolio diagnostic differs from recomputed evidence")


def validate_registered_trial_result(
    root: Path,
    result: dict,
    receipt: dict,
    plan: dict,
) -> None:
    """Validate a terminal artifact at the receipt-store publication boundary."""
    is_registered_long = _is_registered_long_execution_plan(plan)
    is_registered_short = _is_registered_short_execution_plan(plan)

    status = result.get("status")
    if is_registered_long:
        if _trial_specs_by_id(plan) is None:
            raise ValueError(
                "registered LONG result requires a valid non-empty preregistered trial_specs roster"
        )
        if status == "RESEARCH_MORE":
            _validate_trial_spec_result(root, result, receipt, plan)
            _validate_registered_portfolio_diagnostic(root, result, receipt, plan)
            from analysis.strategy_factory.registered_long_execution import (
                validate_registered_long_execution_artifacts,
            )

            execution_result = result
            if result.get("finished_at") is not None:
                execution_result = dict(result)
                execution_result["train_score"] = None
                execution_result.pop("train_observations_artifact", None)
            execution_result = dict(execution_result)
            execution_result["execution_artifacts"] = {
                key: value
                for key, value in result["execution_artifacts"].items()
                if key != "portfolio_diagnostic"
            }
            validate_registered_long_execution_artifacts(root, execution_result, receipt, plan)
        elif status in {"ERROR", "CAPABILITY_REQUIRED"}:
            _validate_trial_spec_result(root, result, receipt, plan)
            reason = result.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("registered LONG incomplete execution requires an explicit reason")
            if result.get("train_score") is not None:
                raise ValueError("registered LONG incomplete execution cannot have a train_score")
            if result.get("train_observations_artifact") is not None or "execution_artifacts" in result:
                raise ValueError("registered LONG incomplete execution cannot have execution artifacts")
        elif status in {"PASS", "FAIL"}:
            raise ValueError("registered LONG diagnostic execution cannot have PASS/FAIL status")
        else:
            raise ValueError("registered LONG execution result status is unsupported")
        return

    if is_registered_short:
        if _trial_specs_by_id(plan) is None:
            raise ValueError(
                "registered SHORT result requires a valid non-empty preregistered trial_specs roster"
        )
        if status == "RESEARCH_MORE":
            _validate_trial_spec_result(root, result, receipt, plan)
            _validate_registered_portfolio_diagnostic(root, result, receipt, plan)
            from analysis.strategy_factory.registered_short_execution import (
                validate_registered_short_execution_artifacts,
            )

            execution_result = result
            if result.get("finished_at") is not None:
                execution_result = dict(result)
                execution_result["train_score"] = None
                execution_result.pop("train_observations_artifact", None)
            execution_result = dict(execution_result)
            execution_result["execution_artifacts"] = {
                key: value
                for key, value in result["execution_artifacts"].items()
                if key != "portfolio_diagnostic"
            }
            validate_registered_short_execution_artifacts(root, execution_result, receipt, plan)
        elif status in {"ERROR", "CAPABILITY_REQUIRED"}:
            _validate_trial_spec_result(root, result, receipt, plan)
            if result.get("train_observations_artifact") is not None or "execution_artifacts" in result:
                raise ValueError("registered SHORT incomplete execution cannot have execution artifacts")
        elif status in {"PASS", "FAIL"}:
            raise ValueError("registered SHORT diagnostic execution cannot have PASS/FAIL status")
        else:
            raise ValueError("registered SHORT execution result status is unsupported")
        return

    _validate_trial_spec_result(root, result, receipt, plan)
    if "execution_artifacts" in result:
        raise ValueError("registered execution artifacts cannot be attached to another candidate")


def _validate_fixed_candidate_report_v2(
    report: dict,
    root: Path,
    reg: dict,
    sealed: dict,
) -> dict:
    """Validate a single prospective observation through the v2 report contract."""
    plan = reg["plan"]
    identity_hash = plan["strategy_identity"]["identity_hash"]
    for key, expected in (
        ("experiment_id", plan["experiment_id"]),
        ("candidate_id", plan["candidate_id"]),
        ("candidate_version", plan["candidate_version"]),
        ("strategy_identity_hash", identity_hash),
        ("candidate_family", plan["candidate_family"]),
        ("evaluated_periods", plan["evaluated_periods"]),
    ):
        if report.get(key) != expected:
            raise ValueError(f"fixed-candidate report identity drift: {key}")
    if sealed.get("terminal") is not True:
        raise ValueError("fixed-candidate report requires a terminal execution seal")
    if report.get("trial_execution_seal_hash") != sealed.get("seal_hash"):
        raise ValueError("fixed-candidate report does not match the sealed trial execution set")

    claimed = sealed.get("receipts")
    outcomes = sealed.get("outcomes")
    trials = report.get("trials")
    if (
        not isinstance(claimed, list) or len(claimed) != 1
        or not isinstance(outcomes, list) or len(outcomes) != 1
        or not isinstance(trials, list) or len(trials) != 1
    ):
        raise ValueError(
            "fixed-candidate report requires exactly one claimed receipt, sealed outcome, and trial"
        )
    receipt = claimed[0]
    outcome = outcomes[0]
    trial = trials[0]
    if not isinstance(receipt, dict) or not isinstance(outcome, dict) or not isinstance(trial, dict):
        raise ValueError("fixed-candidate receipt, outcome, and trial must be objects")
    trial_id = receipt.get("trial_id")
    if not isinstance(trial_id, str) or not trial_id or trial.get("trial_id") != trial_id:
        raise ValueError("fixed-candidate report trial does not match its sole receipt")
    if report.get("selected_trial_id") != trial_id:
        raise ValueError("fixed-candidate selected_trial_id may only identify the sole accounting trial")
    if trial.get("status") != "OBSERVATION_COMPLETE":
        raise ValueError("fixed-candidate trial status must be OBSERVATION_COMPLETE")
    if "train_score" in trial or "train_observations_artifact" in trial:
        raise ValueError("fixed-candidate report cannot contain train_score or train observations")

    from analysis.strategy_factory.trial_receipts import verify_trial_receipt

    verify_trial_receipt(root, reg, trial.get("receipt"))
    if trial.get("receipt") != receipt:
        raise ValueError("fixed-candidate trial receipt differs from its sealed receipt")
    result_ref = trial.get("artifact")
    if not isinstance(result_ref, dict):
        raise ValueError("fixed-candidate trial result artifact reference required")
    if any(
        outcome.get(key) != expected
        for key, expected in (
            ("trial_id", trial_id),
            ("receipt_hash", receipt.get("receipt_hash")),
            ("status", "OBSERVATION_COMPLETE"),
            ("started_at", trial.get("started_at")),
            ("finished_at", trial.get("finished_at")),
            ("result_artifact", result_ref),
        )
    ):
        raise ValueError("fixed-candidate report trial does not match its sealed terminal outcome")

    observation = plan["forward_observation_contract"]
    observation_start = _evidence_time(
        observation.get("observation_start"), "fixed-candidate observation_start"
    )
    observation_end = _evidence_time(
        observation.get("observation_end_exclusive"), "fixed-candidate observation_end_exclusive"
    )
    claim_time = _evidence_time(receipt.get("claimed_at"), "fixed-candidate receipt claimed_at")
    trial_start = _evidence_time(trial.get("started_at"), "fixed-candidate trial started_at")
    trial_end = _evidence_time(trial.get("finished_at"), "fixed-candidate trial finished_at")
    report_end = _evidence_time(report.get("finished_at"), "fixed-candidate report finished_at")
    if not (claim_time <= trial_start < observation_start < observation_end <= trial_end <= report_end):
        raise ValueError("fixed-candidate trial timing does not satisfy the preregistered observation window")

    result_artifact = _read_verified_json(root, result_ref)
    expected_result = {
        "artifact_kind": "trial_result",
        "trial_id": trial_id,
        "receipt_hash": receipt["receipt_hash"],
        "status": "OBSERVATION_COMPLETE",
        "started_at": trial.get("started_at"),
        "finished_at": trial.get("finished_at"),
    }
    if any(result_artifact.get(key) != value for key, value in expected_result.items()):
        raise ValueError("fixed-candidate trial result disagrees with its sealed receipt or timing")
    if "train_score" in result_artifact or "train_observations_artifact" in result_artifact:
        raise ValueError("fixed-candidate trial result cannot contain train_score or train observations")

    report_artifacts = report.get("artifacts")
    ledger_ref = report_artifacts.get("ledger") if isinstance(report_artifacts, dict) else None
    if not isinstance(ledger_ref, dict) or not isinstance(result_artifact.get("ledger_artifact"), dict):
        raise ValueError("fixed-candidate trial result and report must bind a ledger artifact")
    if not _artifact_ref_equal(root, ledger_ref, result_artifact["ledger_artifact"]):
        raise ValueError("fixed-candidate trial result ledger differs from the report ledger")
    observation_metrics = report.get("metrics")
    if (
        not isinstance(observation_metrics, dict)
        or set(observation_metrics) != {"evaluation", "holdout", "recent_120d"}
    ):
        raise ValueError("fixed-candidate observation report must not declare train metrics")

    capture_ref = result_artifact.get("forward_capture_evidence_artifact")
    if not isinstance(capture_ref, dict):
        raise ValueError("fixed-candidate trial result requires forward capture evidence")
    _read_verified_json(root, capture_ref)
    forward_observation = report.get("forward_observation")
    if (
        not isinstance(forward_observation, dict)
        or forward_observation.get("forward_capture_evidence_artifact") != capture_ref
        or not isinstance(forward_observation.get("ledger_artifact"), dict)
        or not _artifact_ref_equal(root, forward_observation["ledger_artifact"], ledger_ref)
    ):
        raise ValueError(
            "fixed-candidate forward-observation summary must bind its capture and ledger artifacts"
        )

    selected_provenance = {
        "selected_trial_id": trial_id,
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_ref.get("sha256"),
    }
    checks = report.get("checks")
    if isinstance(checks, dict):
        for name, check in checks.items():
            if isinstance(check, dict) and check.get("status") == "PASS":
                evidence = _read_verified_json(root, check.get("evidence"))
                if evidence.get("experiment_id") != plan["experiment_id"]:
                    raise ValueError(f"fixed-candidate PASS evidence is not bound to its experiment: {name}")
                if evidence.get("strategy_identity_hash") != identity_hash:
                    raise ValueError(f"fixed-candidate PASS evidence is not bound to strategy identity: {name}")
                if any(evidence.get(key) != value for key, value in selected_provenance.items()):
                    raise ValueError(f"fixed-candidate PASS evidence is not bound to its sole trial: {name}")
                if evidence.get("forward_capture_evidence_artifact") != capture_ref:
                    raise ValueError(f"fixed-candidate PASS evidence is not bound to forward capture evidence: {name}")

    # The helper owns the semantic DB/ledger checks. Its import stays lazy so
    # ordinary v2 reports do not depend on forward-capture validation.
    from analysis.strategy_factory import three_reference_forward_evidence

    three_reference_forward_evidence.validate_forward_capture_evidence(
        root,
        capture_ref,
        registration=reg,
        ledger_ref=report["artifacts"]["ledger"],
    )

    # v1's content validator accepts a completed PASS trial. Normalize only a
    # detached shape for that shared validator; the source report and returned
    # research status continue to describe prospective observation accounting.
    # Its legacy metric shape has a required train_diagnostic slot, so populate
    # that slot only on this temporary detached object; it is not report data.
    legacy_shape = dict(report, schema_version="research_report_v1")
    legacy_shape["trials"] = [{**trial, "status": "PASS"}]
    legacy_shape["metrics"] = {
        **observation_metrics,
        "train_diagnostic": {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": 0,
            "net_bps": 0.0,
            "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0,
            "max_dd_bps": 0.0,
        },
    }
    result = _validate_report_v1(legacy_shape, root, allow_v2_registration=True)
    result["report_hash"] = digest(report)
    result["schema_version"] = "research_report_v2"
    result["strategy_identity_hash"] = identity_hash
    result["trial_receipt_hashes"] = [receipt["receipt_hash"]]
    result["trial_execution_seal_hash"] = sealed["seal_hash"]
    result["observation_status"] = "COMPLETE"
    result["training_metrics_status"] = "NOT_APPLICABLE"
    result["shadow_observation_allowed"] = False
    result["live_eligibility"] = "BLOCKED"
    result["warning"] = (
        "A valid prospective observation report contract does not grant shadow observation "
        "permission, quality acceptance, or live eligibility."
    )
    return result


def _validate_report_v2(report: dict, root: Path) -> dict:
    """Bind every trial result to an earlier durable claim and train-only selection."""
    if "forward_evidence_parent_report" in report:
        parent = _read_verified_json(root, report["forward_evidence_parent_report"])
        if not isinstance(parent, dict) or "forward_evidence_parent_report" in parent:
            raise ValueError("forward successor requires a base research report")
        parent_validation = validate_report(parent, root)
        if parent_validation.get("report_hash") != digest(parent):
            raise ValueError("forward successor parent was not attested")
        unchanged = {key: value for key, value in parent.items() if key not in {"checks", "artifacts"}}
        if any(report.get(key) != value for key, value in unchanged.items()) or set(report) != set(parent) | {"forward_evidence_parent_report"}:
            raise ValueError("forward successor may change only its gate and human summary")
        if {k: v for k, v in report.get("checks", {}).items() if k != "walk_forward"} != {
            k: v for k, v in parent.get("checks", {}).items() if k != "walk_forward"
        } or {k: v for k, v in report.get("artifacts", {}).items() if k != "human_report"} != {
            k: v for k, v in parent.get("artifacts", {}).items() if k != "human_report"
        }:
            raise ValueError("forward successor cannot change unrelated evidence")
    if not isinstance(report.get("registration"), dict):
        raise ValueError("v2 report registration artifact reference required")
    reg_path, reg_raw = _read_verified_bytes(root, report["registration"], "v2 report registration")
    reg_value = _parse_json_bytes(reg_raw, "v2 report registration")
    if not isinstance(reg_value, dict):
        raise ValueError("v2 report registration must be a JSON object")
    reg = registration(root, reg_path, verified_value=reg_value)
    if reg.get("schema_version") != "research_registration_v2":
        raise ValueError("v2 report requires a v2 registration")
    plan = reg["plan"]
    identity_hash = plan["strategy_identity"]["identity_hash"]
    for key, expected in (
        ("strategy_identity_hash", identity_hash),
        ("candidate_family", plan["candidate_family"]),
        ("evaluated_periods", plan["evaluated_periods"]),
    ):
        if report.get(key) != expected:
            raise ValueError(f"v2 report identity drift: {key}")

    from analysis.strategy_factory.trial_receipts import get_sealed_trial_receipts, verify_trial_receipt
    sealed = get_sealed_trial_receipts(root, reg)
    if plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE:
        if _SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in report:
            raise ValueError("selected raw-control successor does not support fixed-candidate observation reports")
        return _validate_fixed_candidate_report_v2(report, root, reg, sealed)
    trial_specs_by_id = _trial_specs_by_id(plan)
    if sealed.get("terminal") is not True:
        raise ValueError("v2 report requires a terminal execution seal; legacy claim-only seals are read-only")
    if report.get("trial_execution_seal_hash") != sealed["seal_hash"]:
        raise ValueError("v2 report does not match the sealed trial execution set")
    claimed = sealed["receipts"]
    outcomes = sealed.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("v2 execution seal requires terminal outcomes")
    trials = report.get("trials")
    if not isinstance(trials, list) or not trials or not claimed:
        raise ValueError("v2 report requires all durable trial claims")
    claimed_by_id = {item["trial_id"]: item for item in claimed}
    outcome_by_id = {
        item["trial_id"]: item for item in outcomes if isinstance(item, dict)
    }
    if len(claimed_by_id) != len(claimed):
        raise ValueError("v2 durable trial claims contain duplicate IDs")
    if len(outcome_by_id) != len(outcomes) or set(outcome_by_id) != set(claimed_by_id):
        raise ValueError("v2 execution seal does not contain exactly one terminal outcome per claim")
    reported_ids = [item.get("trial_id") for item in trials if isinstance(item, dict)]
    if (len(reported_ids) != len(trials)
            or any(not isinstance(trial_id, str) or not trial_id for trial_id in reported_ids)
            or set(reported_ids) != set(claimed_by_id)
            or len(set(reported_ids)) != len(reported_ids)):
        raise ValueError("v2 report hides, repeats, or invents a claimed trial")
    if trial_specs_by_id is not None and any(
        trial_id not in trial_specs_by_id for trial_id in reported_ids
    ):
        raise ValueError("v2 report includes a trial outside its preregistered trial_specs roster")

    scored: list[tuple[float, str]] = []
    trial_results: dict[str, tuple[dict, dict]] = {}
    incomplete_trial_ids: list[tuple[str, str]] = []
    train_start = _evidence_time(plan["scope"]["start"], "v2 registered train start")
    train_end = _evidence_time(plan["split"]["train_end"], "v2 registered train end")
    for trial in trials:
        trial_id = trial["trial_id"]
        receipt = trial.get("receipt")
        if not isinstance(receipt, dict):
            raise ValueError("v2 trial requires its durable receipt")
        verify_trial_receipt(root, reg, receipt)
        if receipt != claimed_by_id[trial_id]:
            raise ValueError("v2 trial receipt does not match the claimed trial")
        outcome = outcome_by_id[trial_id]
        if (
            outcome.get("receipt_hash") != receipt.get("receipt_hash")
            or outcome.get("status") != trial.get("status")
            or outcome.get("started_at") != trial.get("started_at")
            or outcome.get("finished_at") != trial.get("finished_at")
            or outcome.get("result_artifact") != trial.get("artifact")
        ):
            raise ValueError("v2 report trial does not match its sealed terminal outcome")
        for key, expected in (
            ("strategy_identity_hash", identity_hash),
            ("candidate_family", plan["candidate_family"]),
            ("evaluated_periods", [period["period_id"] for period in plan["evaluated_periods"]]),
        ):
            if receipt.get(key) != expected:
                raise ValueError(f"v2 trial receipt {key} drift")
        status = trial.get("status")
        trial_start = _evidence_time(trial.get("started_at"), f"v2 trial {trial_id} started_at")
        claim_time = _evidence_time(receipt["claimed_at"], f"v2 trial {trial_id} claim")
        report_finished = _evidence_time(report.get("finished_at"), "v2 report finished_at")
        finished_at = trial.get("finished_at")
        completed_research_more = status == "RESEARCH_MORE" and finished_at is not None
        if status in {"PASS", "FAIL"} or completed_research_more:
            if finished_at is None:
                raise ValueError("completed v2 trial requires finished_at")
            trial_end = _evidence_time(finished_at, f"v2 trial {trial_id} finished_at")
            if not (claim_time <= trial_start <= trial_end <= report_finished):
                raise ValueError("v2 trial execution must follow its claim and precede the report")
        elif status in {"ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"}:
            if finished_at is not None:
                raise ValueError("v2 incomplete trial must not claim a completed fit")
            if not (claim_time <= trial_start <= report_finished):
                raise ValueError("v2 incomplete trial execution must follow its claim and precede the report")
            incomplete_trial_ids.append((trial_id, status))
        else:
            raise ValueError("v2 trial status is unsupported")
        result_ref = trial.get("artifact")
        if not isinstance(result_ref, dict):
            raise ValueError("v2 trial result artifact required")
        result = _read_verified_json(root, result_ref)
        _validate_trial_spec_result(
            root, result, receipt, plan, trial_specs_by_id=trial_specs_by_id
        )
        expected_result = {
            "artifact_kind": "trial_result",
            "trial_id": trial_id,
            "receipt_hash": receipt["receipt_hash"],
            "status": trial.get("status"),
            "started_at": trial.get("started_at"),
            "finished_at": finished_at,
            "train_score": trial.get("train_score"),
            "reason": trial.get("reason"),
            "score_window": "train_only",
        }
        if any(result.get(key) != expected for key, expected in expected_result.items()):
            raise ValueError("v2 trial result artifact disagrees with its receipt, timing, or train score")
        trial_results[trial_id] = (result, result_ref)
        score = trial.get("train_score")
        observations_ref = trial.get("train_observations_artifact")
        result_observations_ref = result.get("train_observations_artifact")
        if status in {"PASS", "FAIL"} or completed_research_more:
            if not _finite_number(score):
                if status in {"PASS", "FAIL"}:
                    raise ValueError(
                        "completed v2 PASS/FAIL trial requires a train-only selection score"
                    )
                raise ValueError(
                    "completed v2 RESEARCH_MORE trial requires a train-only selection score"
                )
            if not isinstance(observations_ref, dict) or result_observations_ref != observations_ref:
                raise ValueError("v2 trial score lacks a bound train observation artifact")
            observation_payload = _read_verified_json(root, observations_ref)
            observation_rows = observation_payload.get("rows") if isinstance(observation_payload, dict) else None
            engine_trade_rows = None
            if isinstance(observation_rows, list) and any(
                isinstance(row, dict) and "total_cost_bps" in row for row in observation_rows
            ):
                engine_trade_rows = _registered_train_engine_rows(root, result, receipt, plan)
            derived_score = _validated_train_score(
                root, observations_ref, trial_id=trial_id,
                receipt_hash=receipt["receipt_hash"], strategy_identity_hash=identity_hash,
                train_start=train_start, train_end=train_end,
                engine_trade_rows=engine_trade_rows,
            )
            if not math.isclose(float(score), derived_score, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError("v2 trial train score disagrees with registered observations")
            scored.append((float(score), trial_id))
        else:
            reason = trial.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("incomplete v2 trial requires an explicit reason")
            if score is not None:
                raise ValueError("incomplete v2 trial cannot have a train score")
            if observations_ref is not None or result_observations_ref is not None:
                raise ValueError("incomplete v2 trial cannot have train observations")

    direction = plan["selection"]["direction"]
    ordered = sorted(scored, key=(lambda pair: (-pair[0], pair[1])) if direction == "max" else (lambda pair: (pair[0], pair[1])))
    expected_winner = ordered[0][1] if ordered else None
    if report.get("selected_trial_id") != expected_winner:
        raise ValueError("v2 selected trial is not the deterministic train-only winner")
    if expected_winner is not None:
        selected_result, selected_result_ref = trial_results[expected_winner]
        selected_receipt = claimed_by_id[expected_winner]
        ledger_ref = report.get("artifacts", {}).get("ledger")
        selected_execution_artifacts = selected_result.get("execution_artifacts")
        selected_ledger_ref = selected_result.get("ledger_artifact")
        if not isinstance(selected_ledger_ref, dict) and isinstance(selected_execution_artifacts, dict):
            selected_ledger_ref = selected_execution_artifacts.get("ledger")
        if (not isinstance(ledger_ref, dict)
                or not isinstance(selected_ledger_ref, dict)
                or not _artifact_ref_equal(root, ledger_ref, selected_ledger_ref)):
            raise ValueError("v2 headline ledger is not bound to the selected trial result")
        reference(root, ledger_ref)
        selected_provenance = {
            "selected_trial_id": expected_winner,
            "selected_receipt_hash": selected_receipt["receipt_hash"],
            "selected_result_sha256": selected_result_ref["sha256"],
        }
    else:
        selected_provenance = None
    for name, check in report.get("checks", {}).items():
        if isinstance(check, dict) and check.get("status") == "PASS":
            if selected_provenance is None:
                raise ValueError("v2 PASS evidence requires a selected trial")
            evidence = _read_verified_json(root, check.get("evidence"))
            if evidence.get("strategy_identity_hash") != identity_hash:
                raise ValueError(f"v2 PASS evidence is not bound to strategy identity: {name}")
            if any(evidence.get(key) != value for key, value in selected_provenance.items()):
                raise ValueError(f"v2 PASS evidence is not bound to the selected trial: {name}")

    # Reuse the single legacy evidence/content validator; the v2 layer adds
    # identity, pre-run claims and selection checks rather than a second gate.
    legacy_shape = dict(report, schema_version="research_report_v1")
    # v2 keeps train-only trial observations/score outside report-level
    # economics. The shared v1 validator has a required train_diagnostic slot;
    # populate that slot only on this detached compatibility shape so the
    # authoritative v2 report remains train-metric-free.
    legacy_shape["metrics"] = {
        **report.get("metrics", {}),
        "train_diagnostic": {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": 0,
            "net_bps": 0.0,
            "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0,
            "max_dd_bps": 0.0,
        },
    }
    if expected_winner is None:
        legacy_shape["selected_trial_id"] = reported_ids[0]
    selected_execution_artifacts = (
        selected_result.get("execution_artifacts")
        if expected_winner is not None and isinstance(selected_result, dict)
        else None
    )
    selected_execution_ref = (
        selected_execution_artifacts.get("execution")
        if isinstance(selected_execution_artifacts, dict)
        else None
    )
    v2_selected_context = None if expected_winner is None else {
        "selected_trial_id": expected_winner,
        "selected_receipt_hash": selected_receipt["receipt_hash"],
        "selected_result_sha256": selected_result_ref["sha256"],
        "selected_result_ref": selected_result_ref,
        "selected_execution_ref": selected_execution_ref,
        "selected_execution_sha256": (
            selected_execution_ref.get("sha256")
            if isinstance(selected_execution_ref, dict)
            else None
        ),
        "selected_result": selected_result,
        "selected_receipt": selected_receipt,
        "registration_hash": reg["registration_hash"],
        "registration": reg,
        "registration_ref": dict(report["registration"]),
        "trial_spec": (
            trial_specs_by_id.get(expected_winner)
            if trial_specs_by_id is not None
            else None
        ),
        "raw_control_cache": {},
    }
    result = _validate_report_v1(
        legacy_shape,
        root,
        allow_v2_registration=True,
        v2_selected_context=v2_selected_context,
    )
    result["report_hash"] = digest(report)
    if expected_winner is None:
        result["research_status"] = "RESEARCH_MORE"
        result["unresolved"] = [*result["unresolved"], "no_train_eligible_trial"]
    if expected_winner is not None and selected_result.get("status") == "RESEARCH_MORE":
        result["research_status"] = "RESEARCH_MORE"
        result["unresolved"] = [*result["unresolved"], "selected_trial_execution_research_more"]
    if incomplete_trial_ids:
        result["research_status"] = "RESEARCH_MORE"
        result["unresolved"] = [
            *result["unresolved"],
            *(f"trial_{trial_id}_{status.lower()}" for trial_id, status in incomplete_trial_ids),
        ]
    result["schema_version"] = "research_report_v2"
    result["strategy_identity_hash"] = identity_hash
    result["selected_trial_id"] = expected_winner
    result["trial_receipt_hashes"] = [item["receipt_hash"] for item in claimed]
    result["trial_execution_seal_hash"] = sealed["seal_hash"]
    if _SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in report:
        _validate_selected_raw_control_successor(
            report,
            root,
            plan=plan,
            registration_value=reg,
            selected_context=v2_selected_context,
        )
    return result


def validate_report(report: dict, root: Path = ROOT) -> dict:
    if not isinstance(report, dict):
        raise ValueError("research report must be a JSON object")
    if report.get("schema_version") == "research_report_v2":
        return _validate_report_v2(report, root)
    return _validate_report_v1(report, root)


def finalize_selected_trial_raw_control_successor(
    project_root: str | Path,
    registration_reference: dict[str, Any],
    source_report_reference: dict[str, Any],
) -> dict[str, Any]:
    """Replay the validated train-only winner and publish a separate successor.

    The source report is read through its hash-pinned artifact reference and is
    never modified. The successor adds only a reference to immutable evidence;
    it does not change any research gate status.
    """
    root = Path(project_root).resolve(strict=True)
    if not isinstance(registration_reference, dict) or set(registration_reference) != {"path", "sha256"}:
        raise ValueError("selected raw-control workflow requires a registration artifact reference")
    if not isinstance(source_report_reference, dict) or set(source_report_reference) != {"path", "sha256"}:
        raise ValueError("selected raw-control workflow requires a hash-pinned source report")
    source_path, source_bytes = _read_verified_bytes(
        root, source_report_reference, "selected raw-control source report"
    )
    source_report = _parse_json_bytes(source_bytes, "selected raw-control source report")
    if not isinstance(source_report, dict):
        raise ValueError("selected raw-control source report must be a JSON object")
    if source_report.get("schema_version") != "research_report_v2":
        raise ValueError("selected raw-control workflow requires an immutable research_report_v2")
    if _SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in source_report:
        raise ValueError("selected raw-control workflow requires a first v2 report, not a successor")
    if source_report.get("registration") != registration_reference:
        raise ValueError("selected raw-control source report uses a different registration reference")

    source_ref = {
        "path": source_path.relative_to(root).as_posix(),
        "sha256": source_report_reference["sha256"],
    }
    validated_source = validate_report(source_report, root)
    if validated_source.get("report_hash") != digest(source_report):
        raise ValueError("v2 validator did not attest the hash-pinned source report")
    winner_id = validated_source.get("selected_trial_id")
    if not isinstance(winner_id, str) or not winner_id:
        raise ValueError("selected raw-control workflow requires a train-only winner")
    winner_trial = next(
        (item for item in source_report.get("trials", [])
         if isinstance(item, dict) and item.get("trial_id") == winner_id),
        None,
    )
    if not isinstance(winner_trial, dict) or not isinstance(winner_trial.get("receipt"), dict):
        raise ValueError("validated train-only winner has no receipt provenance")
    result_ref = winner_trial.get("artifact")
    if not isinstance(result_ref, dict) or not isinstance(result_ref.get("sha256"), str):
        raise ValueError("validated train-only winner has no immutable result reference")
    winner_provenance = {
        "selected_trial_id": winner_id,
        "selected_receipt_hash": winner_trial["receipt"].get("receipt_hash"),
        "selected_result_sha256": result_ref["sha256"],
    }
    if not all(isinstance(value, str) and value for value in winner_provenance.values()):
        raise ValueError("validated train-only winner provenance is incomplete")

    from analysis.strategy_factory import registered_trial_runner

    registration_value = registered_trial_runner._canonical_registration(root, registration_reference)
    if registration_value.get("registration_hash") != validated_source.get("registration_hash"):
        raise ValueError("source report registration hash differs from its canonical registration")
    replay_ref = registered_trial_runner.run_selected_trial_control_replay(
        root, registration_reference, source_report
    )

    # Re-read the original pinned bytes after replay to detect replacement of
    # the source artifact during the workflow.
    _, source_bytes_after = _read_verified_bytes(
        root, source_ref, "selected raw-control source report after replay"
    )
    if source_bytes_after != source_bytes:
        raise ValueError("selected raw-control source report changed during replay")

    experiment_id = registration_value["plan"]["experiment_id"]
    output_directory = (
        Path("analysis/research_protocol/selected_raw_control_successors_v1")
        / experiment_id
        / source_ref["sha256"]
        / replay_ref["sha256"]
    )
    evidence = {
        "artifact_kind": "selected_trial_raw_control_successor_evidence",
        "schema_version": "selected_trial_raw_control_successor_v1",
        "source_report_artifact": source_ref,
        "source_report_hash": digest(source_report),
        "raw_control_replay_artifact": replay_ref,
        "registration": dict(registration_reference),
        "registration_hash": registration_value["registration_hash"],
        "strategy_identity_hash": registration_value["plan"]["strategy_identity"]["identity_hash"],
        "winner_provenance": winner_provenance,
    }
    evidence_ref = registered_trial_runner._publish_json_artifact(
        root, (output_directory / "successor_evidence.json").as_posix(), evidence
    )
    successor = dict(source_report)
    successor[_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD] = evidence_ref
    successor_ref = registered_trial_runner._publish_json_artifact(
        root, (output_directory / "successor_report.json").as_posix(), successor
    )
    published_successor = _read_verified_json(root, successor_ref)
    successor_validation = validate_report(published_successor, root)
    if (
        successor_validation.get("report_hash") != digest(published_successor)
        or successor_validation.get("status") != "REPORT_CONTRACT_PASS"
    ):
        raise ValueError("selected raw-control successor did not pass v2 report contract revalidation")
    return {
        "status": "SELECTED_RAW_CONTROL_SUCCESSOR_VALID",
        "source_report_artifact": source_ref,
        "raw_control_replay_artifact": replay_ref,
        "successor_evidence_artifact": evidence_ref,
        "successor_report_artifact": successor_ref,
        "report_validation": successor_validation,
        "research_gate_statuses_changed": False,
    }


def finalize_monte_carlo_report_successor(
    project_root: str | Path,
    registration_reference: dict[str, Any],
    source_report_reference: dict[str, Any],
    monte_carlo_evidence_reference: dict[str, Any],
) -> dict[str, Any]:
    """Attach one registered Monte Carlo artifact to an immutable v2 successor."""
    source_ref: dict[str, str] | None = None
    evidence_ref: dict[str, str] | None = None
    try:
        root = Path(project_root).resolve(strict=True)
        for ref, label in (
            (registration_reference, "registration"),
            (source_report_reference, "source report"),
            (monte_carlo_evidence_reference, "Monte Carlo evidence"),
        ):
            if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
                raise ValueError(f"Monte Carlo successor requires a hash-pinned {label} reference")

        source_path, source_bytes = _read_verified_bytes(
            root, source_report_reference, "Monte Carlo source report"
        )
        source_report = _parse_json_bytes(source_bytes, "Monte Carlo source report")
        if not isinstance(source_report, dict) or source_report.get("schema_version") != "research_report_v2":
            raise ValueError("Monte Carlo successor requires a research_report_v2 source report")
        source_ref = {
            "path": source_path.relative_to(root).as_posix(),
            "sha256": source_report_reference["sha256"],
        }
        if source_report.get("registration") != registration_reference:
            raise ValueError("Monte Carlo source report uses a different registration reference")
        if _SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in source_report:
            raise ValueError("Monte Carlo successor cannot extend a selected raw-control successor")

        validated_source = validate_report(source_report, root)
        if validated_source.get("report_hash") != digest(source_report):
            raise ValueError("Monte Carlo source report did not pass hash-bound validation")

        registration_path, registration_bytes = _read_verified_bytes(
            root, registration_reference, "Monte Carlo registration"
        )
        registration_value = _parse_json_bytes(registration_bytes, "Monte Carlo registration")
        if not isinstance(registration_value, dict):
            raise ValueError("Monte Carlo registration must be a JSON object")
        reg = registration(root, registration_path, verified_value=registration_value)
        if (
            reg.get("schema_version") != "research_registration_v2"
            or reg.get("registration_hash") != validated_source.get("registration_hash")
            or reg.get("plan", {}).get("experiment_id") != source_report.get("experiment_id")
        ):
            raise ValueError("Monte Carlo report and canonical registration identity disagree")

        current_check = source_report.get("checks", {}).get("monte_carlo")
        if (
            not isinstance(current_check, dict)
            or current_check.get("status") != "NOT_VALIDATED"
            or "evidence" in current_check
        ):
            raise ValueError("Monte Carlo successor requires an unattached NOT_VALIDATED check")

        evidence_path, evidence_bytes = _read_verified_bytes(
            root, monte_carlo_evidence_reference, "registered Monte Carlo evidence"
        )
        evidence = _parse_json_bytes(evidence_bytes, "registered Monte Carlo evidence")
        if not isinstance(evidence, dict):
            raise ValueError("registered Monte Carlo evidence must be a JSON object")
        evidence_ref = {
            "path": evidence_path.relative_to(root).as_posix(),
            "sha256": monte_carlo_evidence_reference["sha256"],
        }

        plan = reg["plan"]
        expected_evidence_identity = {
            "check_id": "monte_carlo",
            "method": CHECKS["monte_carlo"],
            "candidate_id": plan["candidate_id"],
            "candidate_version": plan["candidate_version"],
            "experiment_id": plan["experiment_id"],
            "registration_hash": reg["registration_hash"],
            "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        }
        if any(evidence.get(key) != value for key, value in expected_evidence_identity.items()):
            raise ValueError("Monte Carlo evidence identity does not match the registered report")

        actual_status = evidence.get("status")
        if actual_status not in {"PASS", "FAIL", "NOT_VALIDATED"}:
            raise ValueError("Monte Carlo evidence has an unsupported status")
        selected_trial_id = validated_source.get("selected_trial_id") or source_report.get("selected_trial_id")
        selected_trials = [
            trial for trial in source_report.get("trials", [])
            if isinstance(trial, dict) and trial.get("trial_id") == selected_trial_id
        ]
        if not isinstance(selected_trial_id, str) or len(selected_trials) != 1:
            raise ValueError("Monte Carlo evidence requires one validated selected trial")
        selected_trial = selected_trials[0]
        receipt = selected_trial.get("receipt")
        result_ref = selected_trial.get("artifact")
        expected_provenance = {
            "selected_trial_id": selected_trial_id,
            "selected_receipt_hash": receipt.get("receipt_hash") if isinstance(receipt, dict) else None,
            "selected_result_sha256": result_ref.get("sha256") if isinstance(result_ref, dict) else None,
        }
        if (
            not all(isinstance(value, str) and value for value in expected_provenance.values())
            or any(evidence.get(key) != value for key, value in expected_provenance.items())
        ):
            raise ValueError("Monte Carlo evidence does not match the report's selected trial provenance")
        if plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE:
            if not isinstance(result_ref, dict):
                raise ValueError("fixed-candidate Monte Carlo evidence requires its selected result")
            selected_result = _read_verified_json(root, result_ref)
            capture_ref = selected_result.get("forward_capture_evidence_artifact")
            if not isinstance(capture_ref, dict) or evidence.get("forward_capture_evidence_artifact") != capture_ref:
                raise ValueError("Monte Carlo evidence does not match the registered forward capture")
        elif "forward_capture_evidence_artifact" in evidence:
            raise ValueError("non-prospective Monte Carlo evidence cannot claim forward capture")

        check: dict[str, Any] = {"status": actual_status, "evidence": evidence_ref}
        if actual_status == "FAIL":
            reason = evidence.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("failed Monte Carlo evidence requires its persisted reason")
            check["reason"] = reason
        elif actual_status == "NOT_VALIDATED":
            reason = evidence.get("validation_error", evidence.get("reason"))
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("NOT_VALIDATED Monte Carlo evidence requires a persisted reason")
            check["reason"] = reason

        successor = dict(source_report)
        successor_checks = dict(source_report["checks"])
        successor_checks["monte_carlo"] = check
        successor["checks"] = successor_checks
        successor_validation = validate_report(successor, root)
        if (
            successor_validation.get("report_hash") != digest(successor)
            or successor_validation.get("status") != "REPORT_CONTRACT_PASS"
        ):
            raise ValueError("Monte Carlo successor failed v2 report contract revalidation")

        # Pin both inputs again immediately before publication. Neither source
        # report nor evidence can be silently replaced during validation.
        _, source_bytes_after = _read_verified_bytes(
            root, source_ref, "Monte Carlo source report after validation"
        )
        _, evidence_bytes_after = _read_verified_bytes(
            root, evidence_ref, "registered Monte Carlo evidence after validation"
        )
        if source_bytes_after != source_bytes or evidence_bytes_after != evidence_bytes:
            raise ValueError("Monte Carlo source report or evidence changed during successor validation")

        output_directory = (
            Path("analysis/research_protocol/monte_carlo_report_successors_v1")
            / plan["experiment_id"]
            / source_ref["sha256"]
            / evidence_ref["sha256"]
        )
        from analysis.strategy_factory import registered_trial_runner

        successor_ref = registered_trial_runner._publish_json_artifact(
            root, (output_directory / "successor_report.json").as_posix(), successor
        )
        published_successor = _read_verified_json(root, successor_ref)
        if published_successor != successor:
            raise ValueError("published Monte Carlo successor differs from its validated content")
        published_validation = validate_report(published_successor, root)
        if published_validation.get("report_hash") != digest(published_successor):
            raise ValueError("published Monte Carlo successor failed report hash revalidation")
        return {
            "status": "MONTE_CARLO_REPORT_SUCCESSOR_VALID",
            "monte_carlo_status": actual_status,
            "source_report_artifact": source_ref,
            "monte_carlo_evidence_artifact": evidence_ref,
            "successor_report_artifact": successor_ref,
            "report_validation": published_validation,
            "live_eligibility": "BLOCKED",
        }
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {
            "status": "NOT_VALIDATED",
            "reason": str(exc),
            "source_report_artifact": source_ref,
            "monte_carlo_evidence_artifact": evidence_ref,
            "successor_report_artifact": None,
            "live_eligibility": "BLOCKED",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("register", "claim", "execute", "seal", "validate", "selected-raw-control", "monte-carlo-successor"),
    )
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "register":
            print(register(read(args.path)))
        elif args.action == "validate":
            print(json.dumps(validate_report(read(args.path)), indent=2))
        elif args.action == "execute":
            request = read(args.path)
            if not isinstance(request, dict) or set(request) != {"registration", "trial_id"}:
                raise ValueError("execute request must contain exactly registration and trial_id")
            from analysis.strategy_factory.registered_trial_runner import run_registered_trial

            result = run_registered_trial(ROOT, request["registration"], request["trial_id"])
            print(json.dumps(result, indent=2))
        elif args.action == "selected-raw-control":
            request = read(args.path)
            if not isinstance(request, dict) or set(request) != {"registration", "report"}:
                raise ValueError("selected-raw-control request must contain exactly registration and report")
            result = finalize_selected_trial_raw_control_successor(
                ROOT, request["registration"], request["report"]
            )
            print(json.dumps(result, indent=2))
        elif args.action == "monte-carlo-successor":
            request = read(args.path)
            if not isinstance(request, dict) or set(request) != {"registration", "report", "evidence"}:
                raise ValueError("monte-carlo-successor request must contain exactly registration, report, and evidence")
            result = finalize_monte_carlo_report_successor(
                ROOT, request["registration"], request["report"], request["evidence"]
            )
            print(json.dumps(result, indent=2))
            if result.get("status") != "MONTE_CARLO_REPORT_SUCCESSOR_VALID":
                raise SystemExit(2)
        else:
            from analysis.strategy_factory.trial_receipts import claim_trial, seal_trial_receipts
            request = read(args.path)
            registered_path, registered_raw = _read_verified_bytes(
                ROOT, request.get("registration"), "claim registration"
            )
            registered_value = _parse_json_bytes(registered_raw, "claim registration")
            if not isinstance(registered_value, dict):
                raise ValueError("claim registration must be a JSON object")
            reg = registration(ROOT, registered_path, verified_value=registered_value)
            if args.action == "claim":
                result = claim_trial(
                    ROOT, reg, request.get("trial_id"),
                    strategy_identity_hash=request.get("strategy_identity_hash"),
                    parameter_hash=request.get("parameter_hash"),
                    candidate_family=request.get("candidate_family"),
                    evaluated_periods=request.get("evaluated_periods"),
                )
            else:
                result = seal_trial_receipts(ROOT, reg)
            print(json.dumps(result, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"status": "BLOCKED_REPORT_CONTRACT", "error": str(exc), "live_eligibility": "BLOCKED"}))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
