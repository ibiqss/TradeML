# -*- coding: utf-8 -*-
"""Create an auditable price-path ledger for the frozen 69k LONG parents.

This is a diagnostic-only adapter.  It does not select a strategy, rewrite a
signal, rank a parameter set, or create any shadow/live artifact.  Its job is
to make the 250 recorded parent trades inspectable in a single causal ledger:

* signal-to-entry path: information actually known before the N+5 fill;
* entry-to-exit path: explicitly diagnostic MFE/MAE and continuation facts;
* symbol and outcome slices, without confusing a realised close with MFE.

The source trade list remains immutable.  Any proposed entry, regime or exit
change must later replay a reconstructed parent signal against this pinned
reference; this module deliberately cannot make that change itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
VERSION = "long_69k_parent_path_audit_v2"
SELECTED_VARIANT = "canonical_raw_parent"
EXPECTED_TRADES = 250
EXPECTED_NET_BPS = 69255.74988684748

SOURCE_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260831.csv"
HISTORICAL_DIR = ROOT / "data/historical"
MICROSTRUCTURE_DIR = ROOT / "data/microstructure"
FUTURES_CONTEXT_DIR = ROOT / "data/futures_context"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_path_audit_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_69k_parent_path_audit_20260904.csv"


def _resolve_archived_artifact(path: Path) -> Path:
    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _bps(price: float, reference: float) -> float | None:
    if not math.isfinite(price) or not math.isfinite(reference) or reference <= 0.0:
        return None
    return (price / reference - 1.0) * 10000.0


def _safe_stat(series: pd.Series, operation: str) -> float | None:
    value = pd.to_numeric(series, errors="coerce").dropna()
    if value.empty:
        return None
    if operation == "mean":
        return float(value.mean())
    if operation == "median":
        return float(value.median())
    if operation == "min":
        return float(value.min())
    if operation == "max":
        return float(value.max())
    raise ValueError(f"unsupported operation: {operation}")


def _load_frame(symbol: str) -> pd.DataFrame:
    path = HISTORICAL_DIR / f"{symbol.upper()}USDT_1h.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing hourly history: {path}")
    frame = pd.read_parquet(path)
    if "timestamp" not in frame.columns:
        raise ValueError(f"timestamp column missing: {path}")
    required = {"open", "high", "low", "close", "volume"}
    absent = sorted(required - set(frame.columns))
    if absent:
        raise ValueError(f"missing OHLCV columns in {path.name}: {absent}")
    frame = frame.copy()
    frame.index = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError(f"duplicate hourly timestamps: {path}")
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["return_6h_bps"] = frame["close"].pct_change(6) * 10000.0
    frame["return_24h_bps"] = frame["close"].pct_change(24) * 10000.0
    return frame


def _attach_causal_context(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Join only signal/decision-time futures and flow context.

    The 5m metrics archive is resampled with the last observation in the
    hour, as in the project's existing 1h feature layer.  Funding is forward
    filled only from already-published funding observations.  The output is
    used for diagnosis now; a later entry replay must still consume a closed
    decision candle before filling on the following open.
    """

    result = frame.copy()
    metrics_path = FUTURES_CONTEXT_DIR / f"{symbol}USDT_metrics_5m.parquet"
    if metrics_path.exists():
        metrics = pd.read_parquet(metrics_path)
        timestamp = "create_time" if "create_time" in metrics.columns else "timestamp"
        metrics.index = pd.to_datetime(metrics[timestamp], utc=True)
        columns = [
            name for name in (
                "sum_open_interest", "count_toptrader_long_short_ratio",
                "sum_toptrader_long_short_ratio", "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ) if name in metrics.columns
        ]
        hourly = metrics[columns].apply(pd.to_numeric, errors="coerce").resample("1h").last()
        hourly = hourly.rename(columns={"sum_open_interest": "open_interest"})
        result = result.join(hourly, how="left")
    if "open_interest" not in result.columns:
        result["open_interest"] = np.nan
    result["oi_pct_6"] = result["open_interest"].pct_change(6)
    result["oi_pct_24"] = result["open_interest"].pct_change(24)

    funding_path = FUTURES_CONTEXT_DIR / f"{symbol}USDT_funding.parquet"
    if funding_path.exists():
        funding = pd.read_parquet(funding_path)
        funding.index = pd.to_datetime(funding["timestamp"], utc=True)
        result["funding_rate"] = pd.to_numeric(funding["funding_rate"], errors="coerce").reindex(result.index, method="ffill")
    else:
        result["funding_rate"] = np.nan
    funding_mean = result["funding_rate"].rolling(48, min_periods=12).mean()
    funding_std = result["funding_rate"].rolling(48, min_periods=12).std().replace(0.0, np.nan)
    result["funding_z_48"] = (result["funding_rate"] - funding_mean) / funding_std

    flow_path = MICROSTRUCTURE_DIR / f"{symbol}USDT_aggtrades_1h.parquet"
    if flow_path.exists():
        flow = pd.read_parquet(flow_path)
        flow.index = pd.to_datetime(flow["timestamp"], utc=True)
        denominator = pd.to_numeric(flow.get("agg_trade_quote_volume"), errors="coerce")
        large_delta = pd.to_numeric(flow.get("agg_large_delta_quote_10k"), errors="coerce")
        fallback = pd.to_numeric(flow.get("agg_delta_ratio"), errors="coerce")
        flow_value = (large_delta / denominator).where(denominator.abs() > 0.0, fallback).fillna(fallback)
        result["flow_delta"] = flow_value.reindex(result.index)
    else:
        result["flow_delta"] = np.nan
    flow_mean = result["flow_delta"].rolling(48, min_periods=24).mean()
    flow_std = result["flow_delta"].rolling(48, min_periods=24).std().replace(0.0, np.nan)
    result["flow_z_48"] = (result["flow_delta"] - flow_mean) / flow_std
    return result


def _add_relative_strength(frames: dict[str, pd.DataFrame]) -> None:
    """Add the coin's 24h move relative to BTC at the same closed bar."""

    btc = frames.get("BTC")
    if btc is None:
        for frame in frames.values():
            frame["relative_strength_24h_bps"] = np.nan
        return
    benchmark = pd.to_numeric(btc["return_24h_bps"], errors="coerce")
    for symbol, frame in frames.items():
        local = pd.to_numeric(frame["return_24h_bps"], errors="coerce")
        frame["relative_strength_24h_bps"] = local - benchmark.reindex(frame.index)


def _index_at(frame: pd.DataFrame, timestamp: pd.Timestamp, *, label: str) -> int:
    location = frame.index.get_indexer([timestamp])
    if len(location) != 1 or int(location[0]) < 0:
        raise ValueError(f"{label} timestamp absent from historical frame: {timestamp.isoformat()}")
    return int(location[0])


def _column_value(frame: pd.DataFrame, index: int, column: str) -> float | None:
    if column not in frame.columns or index < 0 or index >= len(frame):
        return None
    return _finite(frame.iloc[index][column])


def _return_at(frame: pd.DataFrame, index: int, entry_price: float, offset: int) -> float | None:
    target = index + int(offset)
    close = _column_value(frame, target, "close")
    return _bps(close, entry_price) if close is not None else None


CONTEXT_COLUMNS = (
    "oi_pct_6", "oi_pct_24", "funding_rate", "funding_z_48", "flow_delta", "flow_z_48",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio", "relative_strength_24h_bps",
)


def _context_snapshot(frame: pd.DataFrame, index: int, prefix: str) -> dict[str, float | None]:
    return {f"{prefix}_{name}": _column_value(frame, index, name) for name in CONTEXT_COLUMNS}


def _path_row(row: pd.Series, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    symbol = str(row["symbol"]).upper()
    frame = frames[symbol]
    signal_time = _timestamp(row["signal_time"])
    entry_time = _timestamp(row["parent_entry_time"])
    exit_time = _timestamp(row["parent_exit_time"])
    signal_index = _index_at(frame, signal_time, label="signal")
    entry_index = _index_at(frame, entry_time, label="entry")
    exit_index = _index_at(frame, exit_time, label="exit")
    if not signal_index < entry_index <= exit_index:
        raise ValueError(f"invalid trade order for {row['trade_id']}")

    entry_price = _finite(row["parent_entry_price"])
    if entry_price is None or entry_price <= 0.0:
        raise ValueError(f"invalid entry price for {row['trade_id']}")
    signal_close = _column_value(frame, signal_index, "close")
    pre_entry = frame.iloc[signal_index + 1 : entry_index]
    holding = frame.iloc[entry_index : exit_index + 1]
    if holding.empty:
        raise ValueError(f"empty holding path for {row['trade_id']}")

    high_bps = (pd.to_numeric(holding["high"], errors="coerce") / entry_price - 1.0) * 10000.0
    low_bps = (pd.to_numeric(holding["low"], errors="coerce") / entry_price - 1.0) * 10000.0
    close_bps = (pd.to_numeric(holding["close"], errors="coerce") / entry_price - 1.0) * 10000.0
    max_high_offset = int(high_bps.to_numpy(dtype=float).argmax()) if high_bps.notna().any() else None
    min_low_offset = int(low_bps.to_numpy(dtype=float).argmin()) if low_bps.notna().any() else None
    mfe = _safe_stat(high_bps, "max")
    mae = _safe_stat(low_bps, "min")
    realised = _finite(row["parent_net_return_bps"])

    # Everything in the pre-entry block ends one candle before the fill.
    # It is therefore usable in a later entry-timing replay.  Post-entry
    # fields below are labelled diagnostic only to prevent future leakage.
    pre_high = _safe_stat(pre_entry["high"] / signal_close * 10000.0 - 10000.0, "max") if signal_close else None
    pre_low = _safe_stat(pre_entry["low"] / signal_close * 10000.0 - 10000.0, "min") if signal_close else None
    prior_volume = frame.iloc[max(0, signal_index - 24) : signal_index]["volume"]
    signal_volume = _column_value(frame, signal_index, "volume")
    median_volume = _safe_stat(prior_volume, "median")
    signal_range_bps = None
    signal_high = _column_value(frame, signal_index, "high")
    signal_low = _column_value(frame, signal_index, "low")
    if signal_high is not None and signal_low is not None and signal_close is not None:
        signal_range_bps = (signal_high - signal_low) / signal_close * 10000.0

    path = {
        "trade_id": str(row["trade_id"]),
        "symbol": symbol,
        "signal_time": signal_time.isoformat(),
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "signal_index": signal_index,
        "entry_index": entry_index,
        "exit_index": exit_index,
        "entry_delay_bars": int(entry_index - signal_index),
        "holding_bars": int(exit_index - entry_index + 1),
        "holding_hours": float((exit_time - entry_time).total_seconds() / 3600.0),
        "entry_price": entry_price,
        "parent_net_return_bps": realised,
        "outcome": "WIN" if realised is not None and realised > 0 else "LOSS",
        "parent_exit_reason": str(row["parent_exit_reason"]),
        "pre_entry_signal_close": signal_close,
        "pre_entry_fill_vs_signal_close_bps": _bps(entry_price, signal_close) if signal_close is not None else None,
        "pre_entry_max_rally_bps": pre_high,
        "pre_entry_max_pullback_bps": pre_low,
        "pre_entry_last_close_bps": _bps(_column_value(frame, entry_index - 1, "close"), signal_close) if entry_index - 1 >= signal_index and signal_close is not None else None,
        "signal_return_6h_bps": _bps(signal_close, _column_value(frame, signal_index - 6, "close")) if signal_index >= 6 and signal_close is not None else None,
        "signal_return_24h_bps": _bps(signal_close, _column_value(frame, signal_index - 24, "close")) if signal_index >= 24 and signal_close is not None else None,
        "signal_range_bps": signal_range_bps,
        "signal_volume_ratio_24": (signal_volume / median_volume) if signal_volume is not None and median_volume not in (None, 0.0) else None,
        "diagnostic_mfe_bps": mfe,
        "diagnostic_mae_bps": mae,
        "diagnostic_mfe_time_bars": max_high_offset,
        "diagnostic_mae_time_bars": min_low_offset,
        "diagnostic_giveback_bps": (mfe - realised) if mfe is not None and realised is not None else None,
        "diagnostic_close_1h_bps": _return_at(frame, entry_index, entry_price, 1),
        "diagnostic_close_3h_bps": _return_at(frame, entry_index, entry_price, 3),
        "diagnostic_close_6h_bps": _return_at(frame, entry_index, entry_price, 6),
        "diagnostic_close_12h_bps": _return_at(frame, entry_index, entry_price, 12),
        "diagnostic_close_24h_bps": _return_at(frame, entry_index, entry_price, 24),
    }
    path.update(_context_snapshot(frame, signal_index, "signal"))
    # N+4 is the last fully closed decision bar before the existing N+5 open
    # fill.  This is causal for a future conditional-entry replay.
    path.update(_context_snapshot(frame, entry_index - 1, "pre_entry_decision"))
    return path


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(frame["parent_net_return_bps"], errors="coerce").dropna() if not frame.empty else pd.Series(dtype=float)
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()) if not values.empty else 0.0,
        "winner_bps": float(winners.sum()) if not winners.empty else 0.0,
        "loser_bps": float(losers.sum()) if not losers.empty else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if not losers.empty else None,
        "median_return_bps": _safe_stat(values, "median"),
        "worst_return_bps": _safe_stat(values, "min"),
    }


def _outcome_features(paths: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    columns = (
        "pre_entry_fill_vs_signal_close_bps", "pre_entry_max_rally_bps", "pre_entry_max_pullback_bps",
        "signal_return_6h_bps", "signal_return_24h_bps", "signal_range_bps", "signal_volume_ratio_24",
        "signal_oi_pct_6", "signal_oi_pct_24", "signal_funding_z_48", "signal_flow_delta", "signal_flow_z_48",
        "signal_relative_strength_24h_bps", "signal_sum_taker_long_short_vol_ratio",
        "pre_entry_decision_oi_pct_6", "pre_entry_decision_funding_z_48",
        "pre_entry_decision_flow_delta", "pre_entry_decision_flow_z_48", "pre_entry_decision_relative_strength_24h_bps",
        "diagnostic_mfe_bps", "diagnostic_mae_bps", "diagnostic_mfe_time_bars", "diagnostic_mae_time_bars",
        "diagnostic_giveback_bps", "diagnostic_close_6h_bps", "diagnostic_close_12h_bps", "diagnostic_close_24h_bps",
    )
    output: dict[str, dict[str, float | None]] = {}
    for outcome in ("WIN", "LOSS"):
        group = paths[paths["outcome"] == outcome]
        output[outcome] = {f"median_{column}": _safe_stat(group[column], "median") for column in columns}
    return output


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    source_ledger = _resolve_archived_artifact(SOURCE_LEDGER)
    ledger = pd.read_csv(source_ledger)
    required = {"trade_id", "symbol", "signal_time", "parent_entry_time", "parent_entry_price", "parent_exit_time", "parent_exit_reason", "parent_net_return_bps"}
    absent = sorted(required - set(ledger.columns))
    if absent:
        raise ValueError(f"ledger lacks columns: {absent}")
    parent = ledger.copy()
    if len(parent) != EXPECTED_TRADES or parent["trade_id"].duplicated().any():
        raise ValueError("selected source ledger is not the expected 250 unique parent trades")
    source_net = float(pd.to_numeric(parent["parent_net_return_bps"], errors="coerce").sum())
    if abs(source_net - EXPECTED_NET_BPS) > 1e-5:
        raise ValueError(f"selected source ledger net drift: {source_net}")

    frames = {
        symbol: _attach_causal_context(_load_frame(symbol), symbol)
        for symbol in sorted(parent["symbol"].astype(str).str.upper().unique())
    }
    _add_relative_strength(frames)
    paths = pd.DataFrame([_path_row(row, frames) for _, row in parent.iterrows()])
    paths = paths.sort_values(["signal_time", "symbol", "trade_id"], kind="stable").reset_index(drop=True)
    generated_net = float(pd.to_numeric(paths["parent_net_return_bps"], errors="coerce").sum())
    if abs(generated_net - EXPECTED_NET_BPS) > 1e-5:
        raise ValueError("path ledger no longer matches pinned parent net")

    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_PATH_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {
            "parent_ledger": str(source_ledger.relative_to(ROOT)).replace("\\", "/"),
            "parent_ledger_sha256": _sha256(source_ledger),
            "historical_files": {symbol: _sha256(HISTORICAL_DIR / f"{symbol}USDT_1h.parquet") for symbol in frames},
            "context_files": {
                symbol: {
                    "metrics_5m": _sha256(FUTURES_CONTEXT_DIR / f"{symbol}USDT_metrics_5m.parquet"),
                    "funding": _sha256(FUTURES_CONTEXT_DIR / f"{symbol}USDT_funding.parquet"),
                    "aggtrades_1h": _sha256(MICROSTRUCTURE_DIR / f"{symbol}USDT_aggtrades_1h.parquet"),
                }
                for symbol in frames
            },
        },
        "reference": {"selected_variant": SELECTED_VARIANT, "expected_trade_count": EXPECTED_TRADES, "expected_net_bps": EXPECTED_NET_BPS},
        "lineage_checks": {
            "source_trade_count": int(len(parent)),
            "source_net_bps": source_net,
            "path_trade_count": int(len(paths)),
            "path_net_bps": generated_net,
            "entry_delay_exact_n_plus_5": int((paths["entry_delay_bars"] == 5).sum()),
            "all_parent_exits_labeled_max_time": bool((paths["parent_exit_reason"] == "MAX_TIME").all()),
            "diagnostic_only_fields": [column for column in paths.columns if column.startswith("diagnostic_")],
        },
        "parent_summary": _summary(paths),
        "by_symbol": {symbol: _summary(group) for symbol, group in paths.groupby("symbol", sort=True)},
        "by_outcome": {outcome: _summary(paths[paths["outcome"] == outcome]) for outcome in ("WIN", "LOSS")},
        "outcome_feature_medians": _outcome_features(paths),
        "holding_hours": {
            "counts": {str(key): int(value) for key, value in paths["holding_hours"].value_counts().sort_index().items()},
            "note": "The selected ledger uses MAX_TIME for every trade but has multiple holding durations. The parent horizon decision must be promoted from a ledger outcome to an explicit executable policy.",
        },
        "decision": {
            "status": "DIAGNOSTIC_READY_NOT_A_STRATEGY_CHANGE",
            "next_step": "Use only pre_entry_* and signal_* fields for initial entry/regime hypotheses; use diagnostic_* fields solely to formulate hypotheses, never as same-trade gates.",
        },
    }
    return report, paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="report path")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="trade-path CSV path")
    args = parser.parse_args()
    report, paths = build_report()
    report_path, csv_path = Path(args.save).resolve(), Path(args.csv).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    paths.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["csv_path"] = str(csv_path.relative_to(ROOT)).replace("\\", "/") if csv_path.is_relative_to(ROOT) else str(csv_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["decision"]["status"], "summary": report["parent_summary"], "csv": report["csv_path"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
