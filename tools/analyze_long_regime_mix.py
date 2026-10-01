# -*- coding: utf-8 -*-
"""Join the frozen LONG trade ledger to the canonical regime labels.

Research-only diagnostic.  It does not change a strategy, registry, shadow
bundle, or runtime state.  The purpose is to verify which declared regime
actually contributes to the frozen 69k family before searching another slot.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import _load_frames


def run(csv_path: str | Path, save_path: str | Path) -> dict:
    trades = pd.read_csv(csv_path)
    trades["signal_time"] = pd.to_datetime(trades["signal_time"], utc=True)
    # The frozen 69k reconstruction uses the canonical parent ledger column
    # ``parent_net_return_bps`` while the older autopsy export uses
    # ``net_return_bps``.  Normalize both here so regime attribution cannot
    # silently fall back to a different source ledger.
    return_candidates = ["net_return_bps", "parent_net_return_bps"]
    return_column = next((name for name in return_candidates if name in trades.columns), None)
    if return_column is None:
        raise ValueError(f"missing return column; expected one of {return_candidates}")
    if return_column != "net_return_bps":
        trades["net_return_bps"] = pd.to_numeric(trades[return_column], errors="coerce")
    frames = _load_frames(
        ("BTC", "ETH", "SOL"),
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    regime_rows = []
    for row in trades.itertuples(index=False):
        symbol = str(row.symbol).upper()
        frame = frames[symbol]
        timestamp = pd.Timestamp(row.signal_time)
        pos = frame.index.get_indexer([timestamp], method="nearest")[0]
        if pos < 0 or abs(frame.index[pos] - timestamp) > pd.Timedelta(minutes=1):
            regime = "UNMATCHED"
            raw = "UNMATCHED"
        else:
            table = frame.attrs["_contract_regime_table"]
            regime = str(table["regime_id"].iloc[pos])
            raw = str(table["raw_regime_id"].iloc[pos])
        regime_rows.append({"regime_at_signal": regime, "raw_regime_at_signal": raw})
    joined = pd.concat([trades.reset_index(drop=True), pd.DataFrame(regime_rows)], axis=1)
    joined["net_return_bps"] = pd.to_numeric(joined["net_return_bps"], errors="coerce")
    grouped = []
    for (regime, symbol), group in joined.groupby(["regime_at_signal", "symbol"], dropna=False):
        values = group["net_return_bps"].dropna()
        winners = values[values > 0]
        losers = values[values < 0]
        grouped.append({
            "regime": str(regime),
            "symbol": str(symbol),
            "trades": int(len(values)),
            "net_bps": float(values.sum()),
            "gross_winner_bps": float(winners.sum()),
            "gross_loser_bps": float(losers.sum()),
            "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
            "win_rate": float((values > 0).mean()) if len(values) else None,
            "avg_bps": float(values.mean()) if len(values) else None,
        })
    grouped.sort(key=lambda item: item["net_bps"], reverse=True)
    regime_summary = []
    for regime, group in joined.groupby("regime_at_signal", dropna=False):
        values = group["net_return_bps"].dropna()
        winners = values[values > 0]
        losers = values[values < 0]
        regime_summary.append({
            "regime": str(regime),
            "trades": int(len(values)),
            "net_bps": float(values.sum()),
            "gross_winner_bps": float(winners.sum()),
            "gross_loser_bps": float(losers.sum()),
            "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
            "win_rate": float((values > 0).mean()) if len(values) else None,
            "avg_bps": float(values.mean()) if len(values) else None,
        })
    regime_summary.sort(key=lambda item: item["net_bps"], reverse=True)
    report = {
        "schema_version": "long_regime_mix_diagnostic_v1",
        "report": "LONG_SOURCE_LEDGER_REGIME_MIX",
        "research_only": True,
        "source_csv": str(csv_path).replace("\\", "/"),
        "source_return_column": return_column,
        "trade_count": int(len(joined)),
        "regime_summary": regime_summary,
        "regime_symbol_summary": grouped,
        "unmatched": int((joined["regime_at_signal"] == "UNMATCHED").sum()),
        "interpretation": (
            "Diagnostic only; regime attribution is not a promotion or selection gate. "
            + ("This is the frozen 250-trade post-overlay parent ledger." if return_column == "parent_net_return_bps"
               else "This is the 300-trade pre-overlay autopsy ledger; it is not the 69k parent." )
        ),
    }
    Path(save_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    joined.to_csv(Path(save_path).with_suffix(".csv"), index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="analysis/reports/long_50k_trade_autopsy_730d_20260828.csv")
    parser.add_argument("--save", default="analysis/reports/long_frozen_core_regime_mix_730d_20260902.json")
    args = parser.parse_args()
    report = run(args.csv, args.save)
    print(json.dumps({"regime_summary": report["regime_summary"], "unmatched": report["unmatched"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
