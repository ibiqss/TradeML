# -*- coding: utf-8 -*-
"""Export a frozen strategy's complete trade/context evidence as CSV files.

Two files are written:

* a one-row-per-trade snapshot with all available signal, entry and exit
  features; and
* a one-row-per-trade-per-bar path file from signal candle through exit.

This is an evidence/export utility only.  It does not run a backtest, change a
strategy, write a candidate, or touch shadow/live state.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


DEFAULT_LEDGER = ROOT / "analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv"
DEFAULT_DIR = ROOT / "analysis/reports/trade_exports"


def _clean(value: Any) -> Any:
    """Make pandas/numpy scalars CSV-friendly without hiding missing values."""

    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        timestamp = pd.to_datetime(value, errors="coerce", utc=True)
        return None if pd.isna(timestamp) else timestamp.isoformat()
    if isinstance(value, (pd.Timedelta, np.timedelta64)):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (list, tuple, dict, set)):
        return str(value)
    # Python date objects occur in the source frame's `date` column.
    if hasattr(value, "isoformat") and not isinstance(value, (str, bytes)):
        try:
            return value.isoformat()
        except (AttributeError, ValueError):
            pass
    return value


def _feature_snapshot(frame: pd.DataFrame, position: int, prefix: str) -> dict[str, Any]:
    row = frame.iloc[int(position)]
    output: dict[str, Any] = {}
    for column, value in row.items():
        output[f"{prefix}{column}"] = _clean(value)
    timestamp = frame.index[int(position)]
    output[f"{prefix}timestamp_utc"] = _clean(timestamp)
    output[f"{prefix}frame_index"] = int(position)
    return output


def _regime_at(frame: pd.DataFrame, position: int) -> Any:
    table = frame.attrs.get("_contract_regime_table")
    if table is None or int(position) >= len(table):
        return None
    try:
        return _clean(table.iloc[int(position)].get("regime_id"))
    except (AttributeError, IndexError, KeyError):
        return None


def _oi_freshness(frame: pd.DataFrame, position: int, prefix: str) -> dict[str, Any]:
    """Expose OI availability/staleness instead of silently filling gaps."""

    timestamp = pd.to_datetime(frame.index[int(position)], utc=True)
    if "open_interest" not in frame.columns:
        return {
            f"{prefix}oi_available": False,
            f"{prefix}oi_last_observed_timestamp_utc": None,
            f"{prefix}oi_staleness_hours": None,
            f"{prefix}oi_missing_reason": "column_missing",
        }
    values = pd.to_numeric(frame["open_interest"], errors="coerce")
    available = pd.notna(values.iloc[int(position)])
    valid_index = pd.DatetimeIndex(frame.index[values.notna()]).tz_convert("UTC")
    prior = valid_index[valid_index <= timestamp]
    last_observed = prior.max() if len(prior) else None
    if available:
        reason = "available"
    elif last_observed is None:
        reason = "source_not_available_as_of_timestamp"
    else:
        reason = "source_gap_or_not_yet_ingested"
    return {
        f"{prefix}oi_available": bool(available),
        f"{prefix}oi_last_observed_timestamp_utc": _clean(last_observed),
        f"{prefix}oi_staleness_hours": (
            float(max(0.0, (timestamp - last_observed).total_seconds() / 3600.0))
            if last_observed is not None
            else None
        ),
        f"{prefix}oi_missing_reason": reason,
    }


def _trade_id(row: pd.Series) -> str:
    return f"{row['symbol']}_sig{int(row['signal_index'])}_entry{int(row['entry_index'])}_exit{int(row['exit_index'])}"


def _summary_rows(trades: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, trade in trades.iterrows():
        symbol = str(trade["symbol"]).upper()
        frame = frames[symbol]
        signal_index = int(trade["signal_index"])
        entry_index = int(trade["entry_index"])
        exit_index = int(trade["exit_index"])
        item = {str(key): _clean(value) for key, value in trade.items()}
        item["trade_id"] = _trade_id(trade)
        item["evidence_oi_source"] = frame.attrs.get("oi_source", "unknown")
        item["evidence_frame_rows"] = int(len(frame))
        # The ledger's ``regime_id`` is the strategy scope (ALL_CONTEXT for
        # this frozen candidate).  The frame attribute is the classifier label
        # before the research scope override, so name it explicitly to avoid
        # implying that the classifier and strategy scope were identical.
        item["signal_classifier_regime_id"] = _regime_at(frame, signal_index)
        item["entry_classifier_regime_id"] = _regime_at(frame, entry_index)
        item["exit_classifier_regime_id"] = _regime_at(frame, exit_index)
        item.update(_oi_freshness(frame, signal_index, "signal_"))
        item.update(_oi_freshness(frame, entry_index, "entry_"))
        item.update(_oi_freshness(frame, exit_index, "exit_"))
        item.update(_feature_snapshot(frame, signal_index, "signal_"))
        item.update(_feature_snapshot(frame, entry_index, "entry_"))
        item.update(_feature_snapshot(frame, exit_index, "exit_"))
        item["path_bar_count_inclusive"] = max(0, exit_index - signal_index + 1)
        item["path_start_timestamp_utc"] = _clean(frame.index[signal_index])
        item["path_end_timestamp_utc"] = _clean(frame.index[exit_index])
        # Explicit realised returns from the entry price make the CSV easy to
        # inspect even when the original ledger uses locale-formatted decimals.
        entry_price = float(trade["entry_price"])
        if entry_price and np.isfinite(entry_price):
            item["realised_close_return_bps_from_entry"] = float(
                (float(frame.iloc[exit_index]["close"]) / entry_price - 1.0) * 10000.0
            )
        else:
            item["realised_close_return_bps_from_entry"] = None
        rows.append(item)
    return rows


def _path_rows(trades: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, trade in trades.iterrows():
        symbol = str(trade["symbol"]).upper()
        frame = frames[symbol]
        signal_index = int(trade["signal_index"])
        entry_index = int(trade["entry_index"])
        exit_index = int(trade["exit_index"])
        trade_id = _trade_id(trade)
        entry_price = float(trade["entry_price"])
        for position in range(signal_index, min(exit_index, len(frame) - 1) + 1):
            source = frame.iloc[position]
            if position == signal_index:
                role = "signal"
            elif position == entry_index:
                role = "entry"
            elif position == exit_index:
                role = "exit"
            else:
                role = "holding"
            item: dict[str, Any] = {
                "trade_id": trade_id,
                "symbol": symbol,
                "side": _clean(trade["side"]),
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": exit_index,
                "bar_index": int(position),
                "bar_role": role,
                "bar_offset_from_signal": int(position - signal_index),
                "bar_offset_from_entry": int(position - entry_index),
                "bar_timestamp_utc": _clean(frame.index[position]),
                "bar_classifier_regime_id": _regime_at(frame, position),
                "oi_source": frame.attrs.get("oi_source", "unknown"),
            }
            item.update(_oi_freshness(frame, position, "bar_"))
            for column, value in source.items():
                item[f"bar_{column}"] = _clean(value)
            close = float(source["close"])
            high = float(source["high"])
            low = float(source["low"])
            if entry_price and np.isfinite(entry_price) and position >= entry_index:
                item["close_return_bps_from_entry"] = (close / entry_price - 1.0) * 10000.0
                item["intrabar_mfe_bps_from_entry"] = (high / entry_price - 1.0) * 10000.0
                item["intrabar_mae_bps_from_entry"] = (low / entry_price - 1.0) * 10000.0
            else:
                item["close_return_bps_from_entry"] = None
                item["intrabar_mfe_bps_from_entry"] = None
                item["intrabar_mae_bps_from_entry"] = None
            rows.append(item)
    return rows


def export(*, ledger_path: Path, output_dir: Path, scope_days: int = 730) -> dict[str, Any]:
    trades = pd.read_csv(ledger_path, decimal=",")
    if trades.empty:
        raise ValueError(f"trade ledger is empty: {ledger_path}")
    symbols = tuple(sorted({str(value).upper() for value in trades["symbol"].dropna()}))
    frames = _load_frames(
        symbols,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    missing = sorted(set(symbols) - set(frames))
    if missing:
        raise FileNotFoundError(f"missing frames for symbols: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = ledger_path.stem.replace("__raw_trades", "")
    summary_path = output_dir / f"{stem}__trade_context.csv"
    path_path = output_dir / f"{stem}__trade_context_path.csv"
    summary = pd.DataFrame(_summary_rows(trades, frames))
    path = pd.DataFrame(_path_rows(trades, frames))
    # UTF-8 with a standard comma separator keeps the export portable.  All
    # numbers use a dot decimal so pandas/Arrow and non-Turkish locales parse it
    # identically; Excel users can import with UTF-8/Comma explicitly.
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    path.to_csv(path_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    return {
        "ledger": str(ledger_path.relative_to(ROOT)).replace("\\", "/"),
        "summary_path": str(summary_path.relative_to(ROOT)).replace("\\", "/"),
        "path_path": str(path_path.relative_to(ROOT)).replace("\\", "/"),
        "trade_count": int(len(trades)),
        "path_row_count": int(len(path)),
        "summary_column_count": int(summary.shape[1]),
        "path_column_count": int(path.shape[1]),
        "symbols": list(symbols),
        "scope_days": int(scope_days),
        "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in symbols},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--output-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--scope-days", type=int, default=730)
    args = parser.parse_args()
    ledger = Path(args.ledger)
    if not ledger.is_absolute():
        ledger = ROOT / ledger
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    result = export(ledger_path=ledger, output_dir=output_dir, scope_days=max(1, int(args.scope_days)))
    print(f"Exported {result['trade_count']} trades and {result['path_row_count']} path rows")
    print(f"Summary: {result['summary_path']} ({result['summary_column_count']} columns)")
    print(f"Path: {result['path_path']} ({result['path_column_count']} columns)")
    print(f"OI sources: {result['oi_sources']}")


if __name__ == "__main__":
    main()
