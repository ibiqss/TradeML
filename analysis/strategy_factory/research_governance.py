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
SHADOW_FORWARD_POLICY = {
    "schema_version": "shadow_admission_policy_v1",
    "historical_checks": "all_required_pass",
    "forward_evidence": "collect_during_shadow",
    "live_approval": "separate_explicit_authority",
}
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


def _drawdown_in_initial_equity_bps(points: list[dict[str, Any]], initial_equity: Any) -> float:
    """USD drawdown and basis points are different measurements."""
    if not _finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError("drawdown bps requires positive registered initial equity")
    normalized = []
    for point in points:
        if "equity_bps" in point:
            value = point["equity_bps"]
        else:
            value = (float(point["equity"]) / float(initial_equity) - 1.0) * 10000.0
        if not _finite_number(value):
            raise ValueError("drawdown bps requires finite basis-point equity")
        normalized.append({"equity_bps": float(value)})
    return _equity_summary(normalized, "initial-equity bps")[1]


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


def _validate_selected_short_independent_signal(evidence, root, context, implementation_source_ref, implementation_name):
    """Compatibility entrypoint; the specialised validator has one implementation."""
    from research.validation.independent_signal import _validate_selected_short_independent_signal as validate
    return validate(evidence, root, context, implementation_source_ref, implementation_name)


def _validate_causality_evidence(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any] | None,
) -> None:
    from research.validation.correctness import _validate_causality_evidence as validate
    return validate(evidence, root, context)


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
    from research.validation.correctness import _validate_ledger_arithmetic_evidence as validate
    return validate(evidence, root, context)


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
    if isinstance(ledger, dict) and ledger.get("artifact_kind") == "registered_rule_economic_trade_ledger":
        return _row_time_from_keys(row, ("signal_available_at",), label)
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
        if "equity" in point:
            _assert_close(point["equity"], float(initial_equity) + pnl_usd,
                          f"max_drawdown timeline USD equity[{index}]")


def _validate_portfolio_binding(
    overlap_artifact: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
    portfolio: dict[str, Any],
) -> None:
    from research.validation.portfolio import _validate_portfolio_binding as validate
    return validate(overlap_artifact, root, context, points, portfolio)


def _validate_portfolio_risk_replay(
    evidence: dict[str, Any],
    overlap_artifact: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    points: list[dict[str, Any]],
) -> None:
    from research.validation.portfolio import _validate_portfolio_risk_replay as validate
    return validate(evidence, overlap_artifact, root, context, points)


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
        if context is None:
            raise ValueError("CAPABILITY_REQUIRED: max_drawdown bps requires registered initial-equity sizing")
        initial_equity = context.get("plan", {}).get("execution", {}).get("portfolio_initial_equity_usd")
        max_drawdown = _drawdown_in_initial_equity_bps(points, initial_equity)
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
    from research.validation.report_successor import FIELD, ARTIFACT_SCHEMA, RAW_CONTROL_ARTIFACT
    modern = RAW_CONTROL_ARTIFACT in report.get("artifacts", {})
    evidence_ref = (report["artifacts"][RAW_CONTROL_ARTIFACT] if modern
                    else report.get(_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD))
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
    if (_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in source_report
            or RAW_CONTROL_ARTIFACT in source_report.get("artifacts", {})):
        raise ValueError("selected raw-control successor must refer to a first v2 report")
    source_hash = digest(source_report)
    if evidence.get("source_report_hash") != source_hash:
        raise ValueError("selected raw-control successor source report hash mismatch")
    if (
        source_report.get("schema_version") != "research_report_v2"
        or source_report.get("registration") != report.get("registration")
    ):
        raise ValueError("selected raw-control successor source report identity mismatch")

    if modern:
        update = report.get(FIELD)
        if not isinstance(update, dict):
            raise ValueError("selected raw-control artifact requires an immutable report update chain")
        if update.get("schema_version") == ARTIFACT_SCHEMA and update.get("parent_report") != source_ref:
            raise ValueError("selected raw-control artifact source differs from its immutable parent")
        # The generic parent/delta validator protects every intervening gate
        # update; inherited raw evidence still has its original replay below.
    else:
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
    if profile.get("schema_version") not in {
        "five_strategy_execution_stress_profile_v2", "registered_execution_stress_profile_v1",
    }:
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
    from research.validation.costs import _validate_cost_stress_artifacts as validate
    return validate(evidence, root, scenarios, required, context)


def _validate_monte_carlo_derivation(
    evidence: dict[str, Any],
    root: Path,
    path_points: list[list[dict[str, Any]]],
    path_payloads: list[dict[str, Any]],
    runs: int,
    context: dict[str, Any] | None = None,
) -> None:
    from research.validation.monte_carlo import _validate_monte_carlo_derivation as validate
    return validate(evidence, root, path_points, path_payloads, runs, context)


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
    from research.validation.walk_forward import _selected_walk_forward_replay as validate
    return validate(evidence, root, context, report_folds)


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
    rule_plan = isinstance(context, dict) and context.get("plan", {}).get("execution", {}).get("adapter") == "declarative_shared_engine_v1"
    if rule_plan and name not in {"minimum_closed_trades", "full_pf", "recent_positive", "holdout_positive", "ledger_arithmetic", "independent_signal"}:
        # Exact typed measurements are recomputed from the selected raw run.
        # Never borrow a legacy native lifecycle/profile contract by metadata.
        from research.validation.rule_gates import validate_gate
        validate_gate(name, evidence, root, context)
        return
    markers = PASS_EVIDENCE_MARKERS[name]
    present = [
        key for key in markers
        if key in evidence and evidence.get(key) not in (None, "", [], {}, False, 0)
    ]
    if not present:
        raise ValueError(f"PASS evidence body missing method-specific measurements: {name}")
    if name == "independent_signal" and isinstance(context, dict) and context.get("plan", {}).get("execution", {}).get("adapter") == "declarative_shared_engine_v1":
        if evidence.get("schema_version") != "registered_rule_independent_signal_v1":
            raise ValueError("generic rules require typed full-mask oracle evidence")
        from research.validation.rule_evidence import validate_gate
        validate_gate(evidence, root, context)
        return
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
    from importlib import import_module
    validators = {'causality': 'research.validation.correctness:validate_causality_gate', 'cost_stress': 'research.validation.costs:validate_cost_stress_gate', 'data_coverage': 'research.validation.correctness:validate_data_coverage_gate', 'full_pf': 'research.validation.economics:validate_full_pf_gate', 'holdout_positive': 'research.validation.economics:validate_recent_positive_gate', 'independent_signal': 'research.validation.independent_signal:validate_independent_signal_gate', 'ledger_arithmetic': 'research.validation.correctness:validate_ledger_arithmetic_gate', 'max_drawdown': 'research.validation.economics:validate_max_drawdown_gate', 'minimum_closed_trades': 'research.validation.economics:validate_minimum_closed_trades_gate', 'monte_carlo': 'research.validation.monte_carlo:validate_monte_carlo_gate', 'portfolio_risk': 'research.validation.portfolio:validate_portfolio_risk_gate', 'random_p90_beaten': 'research.validation.controls:validate_random_p90_beaten_gate', 'recent_positive': 'research.validation.economics:validate_recent_positive_gate', 'stress_positive': 'research.validation.economics:validate_recent_positive_gate', 'timing_controls': 'research.validation.controls:validate_timing_controls_gate', 'walk_forward': 'research.validation.walk_forward:validate_walk_forward_gate'}
    module, function = validators[name].split(":")
    return getattr(import_module(module), function)(name, evidence, root, context, expected_status)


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


def validate_plan(plan: dict, root: Path, *, allow_legacy_identity: bool = False) -> None:
    if isinstance(plan, dict) and "shadow_admission_policy" in plan:
        if plan.get("schema_version") != "research_plan_v2" or plan["shadow_admission_policy"] != SHADOW_FORWARD_POLICY:
            raise ValueError("unsupported preregistered shadow admission policy")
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
    if plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1" and "profile_encoding" not in plan["execution"]:
        raise ValueError("rule execution requires its complete profile encoding")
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
        from analysis.pipeline_contracts import validate_strategy_definition_binding
        validate_strategy_definition_binding(plan, allow_legacy=allow_legacy_identity)
        return
    _validate_plan_v1({**plan, "schema_version": "research_plan_v1"}, root)
    if "profile_encoding" in plan["execution"]:
        from analysis.pipeline_contracts import NativeDiagnosticExecutionProfile
        execution = plan["execution"]
        rule_plan = execution.get("adapter") == "declarative_shared_engine_v1"
        economic_plan = (plan.get("candidate_id") == "LONG_FROZEN_CORE_69K"
                         and plan.get("candidate_version") == "long_69k_risk_overlay_v3")
        if rule_plan:
            from research.execution.rule_execution import validate_rule_plan
            validate_rule_plan(plan, root)
        elif economic_plan:
            from analysis.strategy_factory.registered_long_economic_execution import validate_economic_plan
            validate_economic_plan(plan, root)
        elif execution["profile_encoding"] != "registered_native_diagnostic_profile_v1" or not (registered_long or registered_short):
            raise ValueError("unsupported registered execution profile encoding")
        profile_ref = execution.get("profile_artifact")
        if not _declared_artifact(profile_ref) or not any(
                item.get("role") == "execution" and _artifact_ref_equal(root, item, profile_ref)
                for item in plan["inputs"]):
            raise ValueError("native diagnostic profile is not a registered execution input")
        specs = _trial_specs_by_id(plan)
        payload = _read_verified_json(root, profile_ref)
        for spec in specs.values():
            if economic_plan or rule_plan:
                continue
            parameters = spec["parameters"]
            profile = NativeDiagnosticExecutionProfile.from_contract(execution["profile_id"], parameters.get("execution_contract", {}))
            valid, errors = profile.validate()
            if not valid or payload != profile.to_dict() or digest(payload) != execution["profile_hash"]:
                raise ValueError("native diagnostic profile differs from the registered trial contract: " + ','.join(errors))
            if digest(parameters) != plan["selection"]["parameter_hash"]:
                raise ValueError("native diagnostic parameter hash differs from the registered parameters")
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
    from analysis.pipeline_contracts import validate_strategy_definition_binding
    validate_strategy_definition_binding(plan, allow_legacy=allow_legacy_identity)
    if registered_long and not allow_legacy_identity:
        from research.strategies.long_core import validate_long_recipe
        recipe_refs = {ref.get("input_kind"): ref for ref in plan["inputs"]
                       if ref.get("input_kind") in {"long_signal_source", "long_exit_gates"}}
        if set(recipe_refs) != {"long_signal_source", "long_exit_gates"}:
            raise ValueError("registered LONG requires its complete rule definition inputs")
        validate_long_recipe(_read_verified_json(root, recipe_refs["long_signal_source"]),
                             _read_verified_json(root, recipe_refs["long_exit_gates"]))
    digest(plan)


def register(plan: dict, root: Path = ROOT) -> Path:
    validate_plan(plan, root)
    from analysis.strategy_factory.trial_receipts import (
        publish_root_relative_artifact, recover_root_relative_artifact_publication,
    )
    folder = root / STORE / plan["experiment_id"]
    target = folder / "registration.json"
    relative = (Path(STORE) / plan["experiment_id"] / "registration.json").as_posix()
    recover_root_relative_artifact_publication(root, relative)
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
    if (plan.get("schema_version") == "research_plan_v2"
            and plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1"
            and "mechanism" in plan["change_scope"]):
        from research.validation.research_feasibility import require_new_mechanism_feasibility
        require_new_mechanism_feasibility(plan, root)
    observation = plan.get("forward_observation_contract")
    if plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE:
        observation_start = _evidence_time(
            observation.get("observation_start"), "observation_start"
        )
        if observation_start <= datetime.now(timezone.utc):
            raise ValueError("fixed-candidate prospective start must be strictly after registration time")
    # Recheck at the persisted registration timestamp so crossing the boundary
    # during filesystem setup cannot mint a late prospective registration.
    registered_at = datetime.now(timezone.utc)
    if (
        plan.get("experiment_mode") == _FIXED_CANDIDATE_EXPERIMENT_MODE
        and _evidence_time(observation.get("observation_start"), "observation_start") <= registered_at
    ):
        raise ValueError("fixed-candidate prospective start must be strictly after registration time")
    registration_version = (
        "research_registration_v2" if plan["schema_version"] == "research_plan_v2"
        else "research_registration_v1"
    )
    value = {"schema_version": registration_version, "registered_at": registered_at.isoformat(), "plan_hash": digest(plan), "plan": plan}
    value["registration_hash"] = digest(value)
    # Serialize before publication; neither a serializer failure nor an
    # interrupted write can expose a partial immutable registration.
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    try:
        publish_root_relative_artifact(root, relative, raw)
    except FileExistsError:
        # A concurrent registrar may win with another timestamp. Its canonical
        # plan, not our unpublished bytes, is the idempotence authority.
        existing = registration(root, target)
        if existing["plan_hash"] != digest(plan):
            raise ValueError("registered experiment is immutable; use a new experiment/version")
    registration(root, target)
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
    validate_plan(value["plan"], root, allow_legacy_identity=True)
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
        rule_plan = plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1"
        if name == "walk_forward" and plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
            expected_method = _forward_evidence_method(plan)
        if name == "walk_forward" and rule_plan:
            expected_method = "fixed_rule_forward_execution"
        check = checks[name]
        # Unresolved is not permission to carry a stale/tampered reference.
        # Content calculation is required for PASS; every declared artifact
        # still has to match its immutable bytes, whatever the gate status.
        if "evidence" in check:
            reference(root, check["evidence"])
        status = check.get("status")
        if status not in {"PASS", "FAIL", "NOT_VALIDATED", "NON_COMPARABLE"}:
            raise ValueError(f"unknown check status: {name}")
        validate_monte_carlo_failure = name == "monte_carlo" and status == "FAIL"
        validate_forward_failure = name == "walk_forward" and status == "FAIL" and plan.get(
            "execution", {}
        ).get("walk_forward_lifecycle") == "continuous_shared_engine_v1"
        generic_evidence = rule_plan and isinstance(check.get("evidence"), dict) and _read_verified_json(
            root, check["evidence"]
        ).get("schema_version") == "registered_rule_gate_measurements_v1"
        if status == "PASS" or validate_monte_carlo_failure or validate_forward_failure or generic_evidence:
            if not isinstance(check.get("evidence"), dict):
                raise ValueError(f"{status} check requires evidence reference: {name}")
            evidence = _read_verified_json(root, check["evidence"])
            expected = {"check_id": name, "method": expected_method, "status": status, "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"], "registration_hash": reg["registration_hash"]}
            if any(evidence.get(key) != value for key, value in expected.items()):
                raise ValueError(f"evidence method/identity/status mismatch: {name}")
            _validate_pass_evidence(name, evidence, root, context=performance_context, expected_status=status)
            if status != "PASS":
                if not isinstance(check.get("reason"), str) or not check["reason"].strip():
                    raise ValueError(f"failed check needs reason: {name}")
                unresolved.append(name)
        else:
            if not isinstance(check.get("reason"), str) or not check["reason"].strip():
                raise ValueError(f"unresolved check needs reason: {name}")
            unresolved.append(name)
    caveats = []
    if plan.get("execution", {}).get("profile_encoding") == "registered_native_diagnostic_profile_v1":
        unresolved.append("full_strategy_risk_policy_missing")
    if plan["split"]["holdout_previously_seen"]:
        caveats.append("fresh_untouched_holdout_missing")
        if plan.get("shadow_admission_policy") != SHADOW_FORWARD_POLICY:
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
    return {"status": "REPORT_CONTRACT_PASS", "ledger_reconciliation": reconciliation, "research_status": "RESEARCH_MORE" if unresolved else "EVIDENCE_REVIEW_REQUIRED", "unresolved": unresolved, "caveats": caveats, "registration_hash": reg["registration_hash"], "report_hash": digest(report), "live_eligibility": "BLOCKED", "warning": "Arithmetic reconciliation is not proof of alpha or independent signal correctness; no automatic quality or shadow approval."}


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
        if engine_trade_rows is not None and not aggregate_cost:
            raise ValueError("native train observations require the registered aggregate-cost schema")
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

    if engine_trade_rows is not None or any(isinstance(row, dict) and "total_cost_bps" in row for row in rows):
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
        if (_is_registered_long_execution_plan(plan) or _is_registered_short_execution_plan(plan)
                or (isinstance(observation_rows, list) and any(
                    isinstance(row, dict) and "total_cost_bps" in row for row in observation_rows))):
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
    if plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1":
        _validate_trial_spec_result(root, result, receipt, plan)
        if status == "RESEARCH_MORE":
            from research.execution.rule_execution import validate_execution
            validate_execution(root, result, receipt, plan)
            from analysis.strategy_factory.registered_trial_runner import _funded_train_observations
            ledger = _read_verified_json(root, result["execution_artifacts"]["ledger"])
            expected, score = _funded_train_observations({"plan": plan}, receipt, ledger)
            if score != result["train_score"] or _read_verified_json(root, result["train_observations_artifact"]) != expected:
                raise ValueError("rule train observations differ from the funded ledger")
        elif (status not in {"ERROR", "CAPABILITY_REQUIRED"} or "execution_artifacts" in result
                or result.get("train_score") is not None or result.get("train_observations_artifact") is not None):
            raise ValueError("rule execution cannot imply quality acceptance")
        return
    if (plan.get("candidate_id") == "LONG_FROZEN_CORE_69K"
            and plan.get("candidate_version") == "long_69k_risk_overlay_v3"):
        _validate_trial_spec_result(root, result, receipt, plan)
        if status == "RESEARCH_MORE":
            from analysis.strategy_factory.registered_long_economic_execution import validate_economic_execution_artifacts
            validate_economic_execution_artifacts(root, result, receipt, plan)
            from analysis.strategy_factory.registered_trial_runner import _funded_train_observations
            ledger = _read_verified_json(root, result["execution_artifacts"]["ledger"])
            expected, score = _funded_train_observations({"plan": plan}, receipt, ledger)
            if (score != result["train_score"]
                    or _read_verified_json(root, result["train_observations_artifact"]) != expected):
                raise ValueError("economic train observations differ from the actual funded ledger")
        elif status not in {"ERROR", "CAPABILITY_REQUIRED"} or "execution_artifacts" in result:
            raise ValueError("economic execution result cannot imply quality acceptance")
        return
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
    if "gate_evidence_update" in report:
        from research.validation.report_successor import validate_gate_update
        validate_gate_update(report, root)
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
        report_artifacts = report.get("artifacts")
        if (_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in report or (
            isinstance(report_artifacts, dict)
            and "selected_raw_control_successor" in report_artifacts
        )):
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
            if (_is_registered_long_execution_plan(plan) or _is_registered_short_execution_plan(plan)
                    or (isinstance(observation_rows, list) and any(
                        isinstance(row, dict) and "total_cost_bps" in row for row in observation_rows))):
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
    if plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1":
        diagnostic_train = report.get("metrics", {}).get("train_diagnostic")
        if not isinstance(diagnostic_train, dict):
            raise ValueError("continuous rule report requires an explicit non-headline train diagnostic")
        legacy_shape["metrics"]["train_diagnostic"] = diagnostic_train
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
    # A completed native execution is deliberately not a scientific PASS.
    # Admission is decided by the recomputed report gates above, not by
    # rewriting the immutable execution result after evidence accumulates.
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
    if (_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in report
            or "selected_raw_control_successor" in report.get("artifacts", {})):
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
    if (_SELECTED_RAW_CONTROL_SUCCESSOR_FIELD in source_report
            or "selected_raw_control_successor" in source_report.get("artifacts", {})):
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
    from research.validation.report_successor import attach_artifact_update, RAW_CONTROL_ARTIFACT
    successor = attach_artifact_update(source_report, source_ref, RAW_CONTROL_ARTIFACT, evidence_ref)
    successor_validation = validate_report(successor, root)
    successor_ref = registered_trial_runner._publish_json_artifact(
        root, (output_directory / "successor_report_v2.json").as_posix(), successor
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
        if not isinstance(current_check, dict) or current_check.get("status") not in {"PASS", "FAIL", "NOT_VALIDATED"}:
            raise ValueError("Monte Carlo successor requires a validated source check")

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

        output_directory = (
            Path("analysis/research_protocol/monte_carlo_report_successors_v2")
            / plan["experiment_id"] / source_ref["sha256"] / evidence_ref["sha256"]
        )
        from analysis.strategy_factory.registered_trial_reporting import _publish_text
        updated_checks = {**source_report["checks"], "monte_carlo": check}
        human = "\n".join([
            "# Monte Carlo report successor", "", f"Candidate: {plan['candidate_id']}; experiment: {plan['experiment_id']}",
            f"Monte Carlo: {actual_status}", "", f"Parent report: {source_ref['path']}",
            f"Monte Carlo evidence: {evidence_ref['path']}", "", "| Gate | Status |", "|---|---|",
            *[f"| {name} | {value['status']} |" for name, value in updated_checks.items()], "",
            "Publication is not shadow/live approval. Prior evidence and the immutable parent are preserved.", "",
        ])
        human_ref = _publish_text(root, (output_directory / "research_report.md").as_posix(), human)
        from research.validation.report_successor import attach_gate_update
        successor = attach_gate_update(source_report, source_ref, "monte_carlo", check,
                                       human_ref)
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
        choices=("register", "claim", "execute", "seal", "validate", "selected-raw-control", "monte-carlo-successor", "rule-preflight", "bind-rule", "rule-lock-controls", "rule-controls", "rule-gates", "rule-forward", "rule-chain"),
    )
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    from analysis.strategy_factory import frozen_dispatch
    if args.action in frozen_dispatch.REGISTERED_ACTIONS and not os.environ.get(frozen_dispatch.INSIDE_FROZEN):
        # An older registration runs on the exact source it pinned (its git tag), not on drifted main code.
        try:
            pinned = frozen_dispatch.registration_for_request(ROOT, args.action, read(args.path))
            if pinned is not None and frozen_dispatch.code_drift(ROOT, pinned):
                raise SystemExit(frozen_dispatch.dispatch(ROOT, pinned, [args.action, str(args.path.resolve())]))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(json.dumps({"status": "BLOCKED_REPORT_CONTRACT", "error": str(exc), "live_eligibility": "BLOCKED"}))
            raise SystemExit(2)
    try:
        if args.action == "rule-forward":
            from research.validation.rule_forward import publish
            request = read(args.path)
            if not isinstance(request, dict) or set(request) != {"source_report", "observer_snapshot"}:
                raise ValueError("rule-forward requires source_report and frozen observer_snapshot")
            print(json.dumps(publish(ROOT, request["source_report"], request["observer_snapshot"]), indent=2))
        elif args.action == "rule-chain":
            from analysis.strategy_factory.rule_chain import run_chain
            request = read(args.path)
            allowed = {"registration", "trial_id", "controls", "workers"}
            if not isinstance(request, dict) or not {"registration", "trial_id"} <= set(request) <= allowed:
                raise ValueError("rule-chain requires registration and trial_id, optionally controls and workers")
            print(json.dumps(run_chain(ROOT, request["registration"], request["trial_id"],
                                       controls=request.get("controls", False), workers=request.get("workers", 1)), indent=2))
        elif args.action == "rule-gates":
            from research.validation.rule_gates import publish
            request = read(args.path)
            if not isinstance(request, dict) or set(request) not in ({"source_report", "controls_artifact"}, {"source_report", "controls_artifact", "workers"}):
                raise ValueError("rule-gates requires source_report and controls_artifact (null if not run), optionally workers")
            print(json.dumps(publish(ROOT, request["source_report"], controls_ref=request["controls_artifact"], workers=request.get("workers", 1)), indent=2))
        elif args.action == "rule-controls":
            from research.validation.rule_controls import execute
            request = read(args.path)
            if not isinstance(request, dict) or set(request) not in ({"source_report"}, {"source_report", "workers"}):
                raise ValueError("rule-controls requires source_report (and optionally workers)")
            print(json.dumps(execute(ROOT, request["source_report"], workers=request.get("workers", 1)), indent=2))
        elif args.action == "rule-lock-controls":
            from analysis.strategy_factory.rule_plan import lock_rule_controls
            request = read(args.path)
            v3_keys = {"plan", "controls_version", "random_runs"}
            v3_optional = {"batch_runs", "bootstrap_runs", "mean_block_days"}
            if isinstance(request, dict) and request.get("controls_version") == 3 and v3_keys <= set(request) <= v3_keys | v3_optional:
                print(json.dumps(lock_rule_controls(request["plan"], ROOT, controls_version=3, random_runs=request["random_runs"],
                    **{key: request[key] for key in v3_optional & set(request)}), indent=2))
            elif not isinstance(request, dict) or set(request) != {"plan", "random_runs", "monte_carlo_runs"}:
                raise ValueError("rule-lock-controls requires plan, random_runs and monte_carlo_runs (v2), "
                                 "or plan, controls_version=3 and random_runs (+ batch_runs/bootstrap_runs/mean_block_days)")
            else:
                print(json.dumps(lock_rule_controls(request["plan"], ROOT,
                    random_runs=request["random_runs"], monte_carlo_runs=request["monte_carlo_runs"]), indent=2))
        elif args.action == "rule-preflight":
            from analysis.strategy_factory.rule_plan import preflight
            print(json.dumps(preflight(read(args.path), ROOT), indent=2))
        elif args.action == "bind-rule":
            from analysis.strategy_factory.rule_plan import bind_rule_plan
            request = read(args.path)
            if not isinstance(request, dict) or set(request) != {"plan", "program_artifact", "profile_artifact"}:
                raise ValueError("bind-rule requires plan, program_artifact and profile_artifact")
            print(json.dumps(bind_rule_plan(request["plan"], ROOT, request["program_artifact"], request["profile_artifact"]), indent=2))
        elif args.action == "register":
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
