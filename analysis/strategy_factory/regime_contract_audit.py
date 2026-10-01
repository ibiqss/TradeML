"""Produce a read-only coverage audit for the canonical regime contract.

This is the first artifact of a fresh strategy search. It measures whether a
regime is observable and persistent enough to support a mechanism; it never
creates a blueprint, candidate, or shadow bundle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.regime_contract import (
    DEFAULT_REGIME_CONFIG,
    REGIME_CONTRACT_VERSION,
    REGIME_IDS,
    build_regime_table,
    regime_counts,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _load_ohlcv(symbol: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{symbol.upper()}USDT_1h.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.set_index("timestamp")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def _segments(labels: pd.Series) -> dict[str, Any]:
    if labels.empty:
        return {}
    breaks = labels.ne(labels.shift()).cumsum()
    lengths = labels.groupby(breaks).size()
    names = labels.groupby(breaks).first()
    result: dict[str, Any] = {}
    for label in (*REGIME_IDS, "UNKNOWN"):
        values = lengths[names.eq(label)]
        if values.empty:
            result[label] = {"segments": 0, "bars": 0, "median_bars": None, "p90_bars": None, "max_bars": None}
            continue
        result[label] = {
            "segments": int(len(values)),
            "bars": int(values.sum()),
            "median_bars": float(values.median()),
            "p90_bars": float(values.quantile(0.90)),
            "max_bars": int(values.max()),
        }
    return result


def _transition_matrix(labels: pd.Series) -> dict[str, dict[str, int]]:
    matrix = {source: {target: 0 for target in (*REGIME_IDS, "UNKNOWN")} for source in (*REGIME_IDS, "UNKNOWN")}
    pairs = pd.DataFrame({"source": labels.shift(1), "target": labels}).dropna()
    for source, target in zip(pairs["source"], pairs["target"]):
        source = str(source)
        target = str(target)
        if source in matrix and target in matrix[source]:
            matrix[source][target] += 1
    return matrix


def _asset_audit(symbol: str, frame: pd.DataFrame, *, window_days: int) -> dict[str, Any]:
    table = build_regime_table(frame, config=DEFAULT_REGIME_CONFIG, stable=True)
    end = frame.index.max()
    start = end - pd.Timedelta(days=int(window_days))
    scoped = table.loc[table.index >= start].copy()
    counts = regime_counts(scoped)
    total = max(1, len(scoped))
    percentages = {key: round(value * 100.0 / total, 4) for key, value in counts.items()}
    raw = scoped["raw_regime_id"].astype(str)
    stable = scoped["regime_id"].astype(str)
    return {
        "symbol": symbol.upper(),
        "data_start": frame.index.min(),
        "data_end": frame.index.max(),
        "scope_start": scoped.index.min() if not scoped.empty else None,
        "scope_end": scoped.index.max() if not scoped.empty else None,
        "bars": int(len(scoped)),
        "counts": counts,
        "percentages": percentages,
        "stable_vs_raw_label_changes": int((raw != stable).sum()),
        "segments": _segments(stable),
        "transition_matrix": _transition_matrix(stable),
    }


def build_report(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    data_dir: str | Path = "data/historical",
    window_days: int = 730,
) -> dict[str, Any]:
    data_path = Path(data_dir)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    assets = [_asset_audit(symbol, _load_ohlcv(symbol, data_path), window_days=window_days) for symbol in symbols]
    return _json_safe(
        {
            "schema_version": "regime_contract_audit_v1",
            "generated_at": pd.Timestamp.now(tz="UTC"),
            "research_only": True,
            "strategy_candidate_generation": False,
            "live_promotion": False,
            "contract_version": REGIME_CONTRACT_VERSION,
            "config": DEFAULT_REGIME_CONFIG.__dict__,
            "scope": {"window_days": int(window_days), "timeframe": "1h", "symbols": list(symbols)},
            "assets": assets,
            "interpretation": {
                "stable_labels_are_execution_truth": True,
                "raw_labels_are_diagnostics_only": True,
                "unknown_bars_are_not_eligible_for_signals": True,
                "transition_is_a_first_class_state": True,
                "no_regime_is_a_strategy_pass": True,
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--window-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/regime_contract_audit_20260825_v1.json")
    args = parser.parse_args()
    report = build_report(symbols=tuple(args.symbols), data_dir=args.data_dir, window_days=args.window_days)
    target = Path(args.save)
    if not target.is_absolute():
        target = ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved={target} contract={REGIME_CONTRACT_VERSION} assets={len(report['assets'])}")


if __name__ == "__main__":
    main()
