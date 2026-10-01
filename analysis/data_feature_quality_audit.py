# -*- coding: utf-8 -*-
"""Data/feature quality audit for 1h research readiness.

This audit sits below strategy research. It answers: are the canonical OHLCV,
runtime features, and futures-context joins trustworthy enough to feed mechanism
diagnostics without hidden schema drift, stale data, or causal alignment issues?
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import (  # noqa: E402
    dataset_evidence,
    feature_evidence,
    file_sha256,
    futures_context_evidence,
    utc_run_id,
    write_manifest,
)
from analysis.feature_layer import REQUIRED_FEATURE_COLUMNS, build_feature_frame, build_feature_readiness_report  # noqa: E402
from analysis.futures_context_features import (  # noqa: E402
    add_futures_context,
    build_futures_context_readiness_report,
)
from analysis.microstructure_features import (  # noqa: E402
    add_microstructure_context,
    audit_microstructure_incremental_information,
    build_microstructure_readiness_report,
)
from data.futures_context import (  # noqa: E402
    coverage_report,
    load_futures_context,
    read_context_table,
    resolve_context_path,
    validate_context_frame,
)
from data.historical_schema import (  # noqa: E402
    BASE_COLUMNS,
    CANONICAL_RAW_COLUMNS,
    OUTPUT_COLUMNS,
    normalize_timestamp_series,
    validate_frame,
)
from data.historical_loader import load_historical_ohlcv, read_historical_table, resolve_historical_path  # noqa: E402
from data.microstructure import (  # noqa: E402
    aggtrade_output_path,
    coverage_report as microstructure_coverage_report,
    read_aggtrade_table,
    validate_aggtrade_frame,
)


SCHEMA_VERSION = "data_feature_quality_audit_v1"
DEFAULT_REPORT = Path("analysis/reports/data_feature_quality_report.json")


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    raw = str(timeframe).strip().lower()
    amount = int(raw[:-1])
    unit = raw[-1]
    if unit == "m":
        return pd.to_timedelta(amount, unit="min")
    if unit == "h":
        return pd.to_timedelta(amount, unit="h")
    if unit == "d":
        return pd.to_timedelta(amount, unit="D")
    raise ValueError(f"unsupported timeframe: {timeframe}")


@dataclass(frozen=True)
class Check:
    category: str
    name: str
    status: str
    detail: str


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def _check(checks: list[Check], category: str, name: str, status: str, detail: str) -> None:
    checks.append(Check(category=category, name=name, status=status, detail=detail))


def _status(checks: list[Check]) -> str:
    if any(item.status == "FAIL" for item in checks):
        return "FAIL"
    if any(item.status == "WARN" for item in checks):
        return "WARN"
    return "PASS"


def _score(checks: list[Check]) -> dict[str, Any]:
    total = max(1, len(checks))
    pass_count = sum(1 for item in checks if item.status == "PASS")
    warn_count = sum(1 for item in checks if item.status == "WARN")
    fail_count = sum(1 for item in checks if item.status == "FAIL")
    score_100 = round(((pass_count + warn_count * 0.5) / total) * 100.0, 2)
    return {
        "score_100": score_100,
        "score_10": round(score_100 / 10.0, 2),
        "status": _status(checks),
        "pass_count": pass_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
        "check_count": len(checks),
    }


def _to_naive_utc(value: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _read_historical_source_table(path: Path) -> pd.DataFrame:
    """Read stored historical data before canonical normalization.

    The canonical loader intentionally deduplicates timestamps. The quality
    audit needs the pre-normalized source so duplicate records are visible.
    """
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _raw_historical_quality(raw: pd.DataFrame, normalized: pd.DataFrame) -> dict[str, Any]:
    required_missing = [col for col in BASE_COLUMNS if col not in raw.columns]
    canonical_missing = [col for col in CANONICAL_RAW_COLUMNS if col not in raw.columns]
    timestamp_series = normalize_timestamp_series(raw["timestamp"]) if "timestamp" in raw.columns else pd.Series(dtype="datetime64[ns]")
    numeric_failures: dict[str, int] = {}
    nonfinite_values: dict[str, int] = {}
    for col in [c for c in OUTPUT_COLUMNS if c != "timestamp" and c in raw.columns]:
        original_not_null = raw[col].notna()
        coerced = pd.to_numeric(raw[col], errors="coerce")
        failures = int((original_not_null & coerced.isna()).sum())
        if failures:
            numeric_failures[col] = failures
        nonfinite = int((original_not_null & ~np.isfinite(coerced)).sum())
        if nonfinite:
            nonfinite_values[col] = nonfinite
    canonical_nulls = {
        col: int(raw[col].isna().sum())
        for col in CANONICAL_RAW_COLUMNS
        if col in raw.columns and int(raw[col].isna().sum()) > 0
    }
    return {
        "raw_rows": int(len(raw)),
        "normalized_rows": int(len(normalized)),
        "dropped_rows": int(max(len(raw) - len(normalized), 0)),
        "missing_base_columns": required_missing,
        "missing_canonical_raw_columns": canonical_missing,
        "timestamp_nat_count": int(timestamp_series.isna().sum()) if "timestamp" in raw.columns else int(len(raw)),
        "numeric_coercion_failures": numeric_failures,
        "nonfinite_numeric_values": nonfinite_values,
        "canonical_raw_nulls": canonical_nulls,
    }


def freshness_report(
    last_timestamp: pd.Timestamp,
    *,
    now: pd.Timestamp | None = None,
    expected_freq: pd.Timedelta | None = None,
    warn_after_bars: int = 3,
    fail_after_bars: int = 12,
) -> dict[str, Any]:
    current = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(timezone.utc))
    current = _to_naive_utc(current)
    expected_freq = expected_freq or pd.to_timedelta(1, unit="h")
    expected_last_closed = current.floor(expected_freq) - expected_freq
    last = _to_naive_utc(last_timestamp)
    if last > expected_last_closed and (last - expected_last_closed) <= pd.to_timedelta(1, unit="s"):
        last = expected_last_closed
    age = expected_last_closed - last
    age_bars = int(np.floor(age / expected_freq)) if age >= pd.to_timedelta(0, unit="s") else -1
    if age_bars < 0:
        status = "WARN"
        warning = "DATA_TIMESTAMP_AHEAD_OF_CLOCK"
    elif age_bars <= warn_after_bars:
        status = "PASS"
        warning = None
    elif age_bars <= fail_after_bars:
        status = "WARN"
        warning = "DATA_STALE"
    else:
        status = "FAIL"
        warning = "DATA_TOO_STALE"
    return {
        "status": status,
        "last_timestamp": last.isoformat(),
        "expected_last_closed": expected_last_closed.isoformat(),
        "age_bars": age_bars,
        "warning": warning,
    }


def _historical_section(
    symbol: str,
    data_dir: Path,
    timeframe: str,
    now: pd.Timestamp | None,
    checks: list[Check],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    raw_source = _read_historical_source_table(path)
    source_timestamps = normalize_timestamp_series(raw_source["timestamp"]) if "timestamp" in raw_source.columns else pd.Series(dtype="datetime64[ns]")
    source_duplicate_count = int(source_timestamps.duplicated().sum()) if "timestamp" in raw_source.columns else 0
    # Audits must inspect and report invalid data; runtime/backtest callers use
    # the strict loader default and fail closed instead.
    df = load_historical_ohlcv(
        symbol,
        data_dir,
        timeframe=timeframe,
        index=False,
        strict=False,
    )
    timestamps = normalize_timestamp_series(df["timestamp"])
    expected_freq = _timeframe_delta(timeframe)
    diffs = timestamps.sort_values().diff().dropna()
    gap_mask = diffs != expected_freq
    missing_bars = int(((diffs[gap_mask] / expected_freq) - 1).clip(lower=0).sum()) if len(diffs) else 0
    duplicate_count = max(source_duplicate_count, int(timestamps.duplicated().sum()))
    freshness = freshness_report(timestamps.max(), now=now, expected_freq=expected_freq)
    raw_quality = _raw_historical_quality(raw_source, df)
    canonical_errors = validate_frame(df)

    _check(checks, "historical", "file_exists", "PASS", str(path))
    _check(
        checks,
        "historical",
        "raw_source_integrity",
        "PASS"
        if raw_quality["dropped_rows"] == 0
        and not raw_quality["missing_base_columns"]
        and not raw_quality["missing_canonical_raw_columns"]
        and raw_quality["timestamp_nat_count"] == 0
        and not raw_quality["numeric_coercion_failures"]
        and not raw_quality["nonfinite_numeric_values"]
        and not raw_quality["canonical_raw_nulls"]
        else "FAIL",
        f"dropped={raw_quality['dropped_rows']}, missing_base={raw_quality['missing_base_columns']}, "
        f"missing_raw={raw_quality['missing_canonical_raw_columns']}, timestamp_nat={raw_quality['timestamp_nat_count']}, "
        f"numeric_failures={raw_quality['numeric_coercion_failures']}, "
        f"nonfinite={raw_quality['nonfinite_numeric_values']}, raw_nulls={raw_quality['canonical_raw_nulls']}",
    )
    missing_columns = [col for col in OUTPUT_COLUMNS if col not in df.columns]
    _check(checks, "historical", "canonical_schema", "PASS" if not missing_columns else "FAIL", f"missing={missing_columns}")
    _check(
        checks,
        "historical",
        "canonical_value_invariants",
        "PASS" if not canonical_errors else "FAIL",
        "canonical OHLCV values satisfy finite, range, and OHLC invariants"
        if not canonical_errors
        else f"errors={canonical_errors}",
    )
    _check(checks, "historical", "timestamp_continuity", "PASS" if missing_bars == 0 else "WARN", f"estimated_missing_bars={missing_bars}")
    _check(checks, "historical", "duplicate_timestamps", "PASS" if duplicate_count == 0 else "FAIL", f"duplicates={duplicate_count}")
    _check(checks, "historical", "freshness", freshness["status"], f"age_bars={freshness['age_bars']}, warning={freshness['warning']}")

    evidence = dataset_evidence(symbol, data_dir, timeframe)
    evidence.update(
        {
            "freshness": freshness,
            "estimated_missing_bars": missing_bars,
            "duplicate_timestamps": duplicate_count,
            "raw_source_quality": raw_quality,
        }
    )
    return df, evidence


def _feature_section(
    raw: pd.DataFrame,
    checks: list[Check],
    *,
    symbol: str,
    data_dir: Path,
    timeframe: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    features = build_feature_frame(raw)
    report = build_feature_readiness_report(raw)
    warm = features.iloc[min(240, len(features)) :]
    usable_numeric = {
        col: float(warm[col].notna().mean()) if col in warm.columns and not warm.empty else 0.0
        for col in REQUIRED_FEATURE_COLUMNS
    }
    low_usable = sorted([col for col, ratio in usable_numeric.items() if ratio < 0.80])
    duplicate_index = int(features.index.duplicated().sum())
    monotonic = bool(features.index.is_monotonic_increasing)
    feature_hash = feature_evidence(symbol, data_dir, timeframe).get("fingerprint")

    _check(checks, "features", "feature_readiness", report["status"], f"missing={report['missing_features']}, null={report['fully_null_after_warmup']}")
    _check(checks, "features", "timestamp_index_unique", "PASS" if duplicate_index == 0 else "FAIL", f"duplicates={duplicate_index}")
    _check(checks, "features", "timestamp_index_monotonic", "PASS" if monotonic else "FAIL", f"monotonic={monotonic}")
    _check(checks, "features", "usable_feature_ratio", "PASS" if not low_usable else "WARN", f"low_usable={low_usable[:20]}")

    return features, {
        **report,
        "duplicate_index_count": duplicate_index,
        "monotonic_index": monotonic,
        "usable_ratio_after_warmup": usable_numeric,
        "low_usable_features": low_usable,
        "feature_frame_fingerprint": feature_hash,
    }


def _context_age_stats(base_index: pd.Index, context: pd.DataFrame) -> dict[str, Any]:
    if context.empty:
        return {"matched_rows": 0, "eligible_rows": 0, "coverage_ratio": 0.0, "max_age_minutes": None, "p95_age_minutes": None}
    left = pd.DataFrame({"timestamp": normalize_timestamp_series(pd.Series(base_index)).to_numpy()})
    left = left.dropna(subset=["timestamp"]).sort_values("timestamp")
    right = context.reset_index(names="context_timestamp").sort_values("context_timestamp")
    right["context_timestamp"] = normalize_timestamp_series(right["context_timestamp"])
    right = right.dropna(subset=["context_timestamp"])
    if right.empty:
        return {"matched_rows": 0, "eligible_rows": int(len(left)), "coverage_ratio": 0.0, "max_age_minutes": None, "p95_age_minutes": None}
    first_context = right["context_timestamp"].min()
    left = left[left["timestamp"].ge(first_context)].copy()
    if left.empty:
        return {"matched_rows": 0, "eligible_rows": 0, "coverage_ratio": 0.0, "max_age_minutes": None, "p95_age_minutes": None}
    joined = pd.merge_asof(left, right[["context_timestamp"]], left_on="timestamp", right_on="context_timestamp", direction="backward")
    age = (joined["timestamp"] - joined["context_timestamp"]) / pd.to_timedelta(1, unit="min")
    matched = age.dropna()
    if matched.empty:
        return {"matched_rows": 0, "eligible_rows": int(len(left)), "coverage_ratio": 0.0, "max_age_minutes": None, "p95_age_minutes": None}
    return {
        "matched_rows": int(len(matched)),
        "eligible_rows": int(len(left)),
        "coverage_ratio": float(len(matched) / max(len(left), 1)),
        "max_age_minutes": float(matched.max()),
        "p95_age_minutes": float(np.percentile(matched, 95)),
    }


def _context_join_status(context: str, age_stats: dict[str, Any], *, timeframe: str) -> tuple[str, str]:
    coverage = float(age_stats.get("coverage_ratio") or 0.0)
    p95_age = age_stats.get("p95_age_minutes")
    if context == "funding":
        max_p95_age = 8 * 60
        min_coverage = 0.98
    else:
        max_p95_age = max(20.0, float(_timeframe_delta(timeframe) / pd.to_timedelta(1, unit="min")) + 5.0)
        min_coverage = 0.98
    if coverage < min_coverage:
        return "FAIL", f"coverage={coverage:.4f} below_min={min_coverage:.2f}"
    if p95_age is None or float(p95_age) > max_p95_age:
        return "FAIL", f"p95_age={p95_age} above_max={max_p95_age}"
    return "PASS", f"coverage={coverage:.4f}, p95_age={p95_age}"


def _futures_context_section(
    symbol: str,
    features: pd.DataFrame,
    context_dir: Path,
    timeframe: str,
    now: pd.Timestamp | None,
    checks: list[Check],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    evidence = futures_context_evidence(symbol, context_dir, timeframe=timeframe)
    context_reports: dict[str, Any] = {}
    contexts = (
        "funding",
        "premium_index",
        "mark_price",
        "index_price",
    )
    invalid_contexts: list[str] = []
    for context in contexts:
        info = evidence.get(context, {})
        if info.get("status") == "MISSING":
            _check(checks, "futures_context", f"{context}_exists", "WARN", "context file missing")
            context_reports[context] = info
            continue
        path = resolve_context_path(symbol, context, timeframe=timeframe, context_dir=context_dir)
        table = read_context_table(path, context, strict=False)
        errors = validate_context_frame(table, context, expected_symbol=symbol)
        if errors:
            invalid_contexts.append(context)
        coverage = coverage_report(table, context)
        freshness = freshness_report(
            normalize_timestamp_series(table["timestamp"]).max(),
            now=now,
            expected_freq=_timeframe_delta(timeframe),
            warn_after_bars=40 if context == "funding" else 3,
            fail_after_bars=32 if context == "funding" else 12,
        )
        indexed = table.set_index("timestamp").sort_index()
        age_stats = _context_age_stats(features.index, indexed)
        join_status, join_detail = _context_join_status(context, age_stats, timeframe=timeframe)
        context_reports[context] = {
            **info,
            "coverage": coverage,
            "freshness": freshness,
            "join_age": age_stats,
            "validation_errors": errors,
        }
        _check(checks, "futures_context", f"{context}_schema", "PASS" if not errors else "FAIL", f"errors={errors}")
        _check(checks, "futures_context", f"{context}_freshness", freshness["status"], f"age_bars={freshness['age_bars']}, warning={freshness['warning']}")
        _check(checks, "futures_context", f"{context}_join_coverage", join_status, join_detail)

    if invalid_contexts:
        joined = features.copy()
        readiness = build_futures_context_readiness_report(joined)
        readiness["status"] = "FAIL"
        readiness["warnings"] = sorted(
            set(readiness.get("warnings", [])) | {"INVALID_FUTURES_CONTEXT"}
        )
        _check(
            checks,
            "futures_context",
            "feature_join_readiness",
            "FAIL",
            f"invalid_contexts={invalid_contexts}",
        )
        return joined, {"contexts": context_reports, "feature_join_readiness": readiness}

    try:
        joined = add_futures_context(features, symbol=symbol, context_dir=context_dir)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        joined = features.copy()
        readiness = build_futures_context_readiness_report(joined)
        readiness["status"] = "FAIL"
        readiness["warnings"] = sorted(
            set(readiness.get("warnings", [])) | {"CONTEXT_JOIN_FAILED"}
        )
        _check(
            checks,
            "futures_context",
            "feature_join_readiness",
            "FAIL",
            f"error={type(exc).__name__}: {exc}",
        )
        return joined, {"contexts": context_reports, "feature_join_readiness": readiness}
    readiness = build_futures_context_readiness_report(joined)
    _check(checks, "futures_context", "feature_join_readiness", readiness["status"], f"warnings={readiness['warnings']}, missing={readiness['missing_features']}")
    return joined, {"contexts": context_reports, "feature_join_readiness": readiness}


def _microstructure_section(
    symbol: str,
    features: pd.DataFrame,
    microstructure_dir: Path,
    timeframe: str,
    now: pd.Timestamp | None,
    checks: list[Check],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = aggtrade_output_path(symbol, timeframe=timeframe, context_dir=microstructure_dir)
    if not path.exists():
        _check(checks, "microstructure", "aggtrades_exists", "WARN", str(path))
        joined = add_microstructure_context(features, symbol=symbol, context_dir=microstructure_dir)
        readiness = build_microstructure_readiness_report(joined)
        return joined, {"path": str(path), "status": "MISSING", "feature_join_readiness": readiness}

    table = read_aggtrade_table(path, symbol=symbol, strict=False)
    errors = validate_aggtrade_frame(table, expected_symbol=symbol)
    if errors:
        readiness = build_microstructure_readiness_report(features)
        readiness["status"] = "FAIL"
        readiness["warnings"] = sorted(
            set(readiness.get("warnings", [])) | {"INVALID_AGGTRADES"}
        )
        _check(
            checks,
            "microstructure",
            "aggtrades_schema",
            "FAIL",
            f"errors={errors}",
        )
        _check(
            checks,
            "microstructure",
            "feature_join_readiness",
            "FAIL",
            "feature join skipped because aggtrade evidence is invalid",
        )
        return features.copy(), {
            "path": str(path),
            "status": "FAIL",
            "coverage": microstructure_coverage_report(table),
            "freshness": None,
            "validation_errors": errors,
            "feature_join_readiness": readiness,
            "incremental_information": {
                "decision": "INVALID_AGGTRADES",
                "useful_incremental_features": [],
            },
        }
    coverage = microstructure_coverage_report(table)
    # Binance Data Vision aggTrade archives are daily files. Intraday bars for
    # the current UTC day are not expected to exist in the historical archive,
    # so microstructure freshness uses a daily-archive tolerance instead of the
    # live kline tolerance.
    freshness = freshness_report(
        normalize_timestamp_series(table["timestamp"]).max(),
        now=now,
        expected_freq=_timeframe_delta(timeframe),
        warn_after_bars=96,
        fail_after_bars=192,
    )
    joined = add_microstructure_context(features, symbol=symbol, context_dir=microstructure_dir)
    readiness = build_microstructure_readiness_report(joined)
    incremental = audit_microstructure_incremental_information(joined)

    _check(checks, "microstructure", "aggtrades_schema", "PASS" if not errors else "FAIL", f"errors={errors}")
    _check(checks, "microstructure", "aggtrades_freshness", freshness["status"], f"age_bars={freshness['age_bars']}, warning={freshness['warning']}")
    _check(checks, "microstructure", "feature_join_readiness", readiness["status"], f"ready_ratio={readiness['ready_ratio']:.4f}, warnings={readiness['warnings']}")
    _check(
        checks,
        "microstructure",
        "incremental_information",
        "PASS" if incremental["decision"] == "MICROSTRUCTURE_ADDS_INFORMATION" else "WARN",
        f"decision={incremental['decision']}, useful={incremental['useful_incremental_features']}",
    )
    return joined, {
        "path": str(path),
        "status": "PASS" if not errors else "FAIL",
        "coverage": coverage,
        "freshness": freshness,
        "feature_join_readiness": readiness,
        "incremental_information": incremental,
    }


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    context_dir: str | Path = "data/futures_context",
    microstructure_dir: str | Path = "data/microstructure",
    timeframe: str = "1h",
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    checks: list[Check] = []
    data_path = Path(data_dir)
    context_path = Path(context_dir)
    microstructure_path = Path(microstructure_dir)
    raw, historical = _historical_section(symbol, data_path, timeframe, now, checks)
    features, feature_report = _feature_section(raw, checks, symbol=symbol, data_dir=data_path, timeframe=timeframe)
    _joined, futures_report = _futures_context_section(symbol, features, context_path, timeframe, now, checks)
    _micro_joined, microstructure_report = _microstructure_section(symbol, features, microstructure_path, timeframe, now, checks)
    score = _score(checks)
    return {
        "schema_version": SCHEMA_VERSION,
        "report": "SOL_DATA_FEATURE_QUALITY_AUDIT",
        "generated_at_utc": utc_run_id("data_feature_quality", symbol, timeframe),
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "timestamp_semantics": {
            "bar_timestamp": "candle_open_time",
            "decision_availability": "features and kline context at timestamp t are available only after candle t closes",
            "closed_candle_only": True,
        },
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data_dir": str(data_path),
        "context_dir": str(context_path),
        "microstructure_dir": str(microstructure_path),
        "scorecard": score,
        "historical": historical,
        "features": feature_report,
        "futures_context": futures_report,
        "microstructure": microstructure_report,
        "checks": [asdict(item) for item in checks],
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "scorecard": report.get("scorecard"),
        "historical_rows": report.get("historical", {}).get("rows"),
        "historical_end": report.get("historical", {}).get("end"),
        "strategy_candidate_generation": report.get("strategy_candidate_generation"),
    }


def print_summary(report: dict[str, Any]) -> None:
    score = report["scorecard"]
    print(
        f"{report['report']} | {report['symbol']} | "
        f"score={score['score_10']}/10 | status={score['status']} | "
        f"fail={score['fail_count']} warn={score['warn_count']}"
    )
    for check in report.get("checks", []):
        if check["status"] != "PASS":
            print(f"  {check['status']} {check['category']}.{check['name']}: {check['detail']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit data and feature quality for research readiness")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--microstructure-dir", default="data/microstructure")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        symbol=args.symbol,
        data_dir=args.data_dir,
        context_dir=args.context_dir,
        microstructure_dir=args.microstructure_dir,
        timeframe=args.timeframe,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest = write_manifest(
            root=ROOT,
            run_id=utc_run_id("data_feature_quality", args.symbol, args.timeframe),
            run_type="data_feature_quality",
            symbol=args.symbol,
            timeframe=args.timeframe,
            data_dir=Path(args.data_dir),
            context_dir=Path(args.context_dir),
            script="analysis/data_feature_quality_audit.py",
            params={
                "context_dir": args.context_dir,
                "microstructure_dir": args.microstructure_dir,
                "research_only": True,
            },
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest}")
    raise SystemExit(1 if report["scorecard"]["status"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
