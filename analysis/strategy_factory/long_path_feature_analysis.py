# -*- coding: utf-8 -*-
"""Describe the causal feature/path split between winners and losers.

The script consumes the exact loss-aware validation report and emits a flat
trade table plus group medians.  It is diagnostic only: no future trade label
is used to create a signal or to modify the strategy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _features
from analysis.strategy_factory.regime_mechanism_search import _load_frames


FEATURES = ("range", "ret24", "close_ema", "slope", "flow", "flow_z", "rvol", "peer", "relative", "oi6", "oi24", "funding_z", "shock", "atr_rank", "compression", "loc", "upper", "lower", "body")


def _path_value(frame: pd.DataFrame, entry_index: int, exit_index: int, bars: int, entry: float) -> float | None:
    idx = entry_index + int(bars)
    if idx >= len(frame) or not np.isfinite(entry) or entry == 0:
        return None
    close = float(pd.to_numeric(frame["close"], errors="coerce").iloc[idx])
    return float((close - entry) / entry * 10000.0) if np.isfinite(close) else None


def run(*, source: str = "analysis/reports/long_loss_aware_validation_730d_20260828.json") -> dict:
    report = json.loads(Path(source).read_text(encoding="utf-8"))
    # The loss-aware shortlist is fixed; prefer the candidate with the best
    # loss-tail ratio and MC100 pass, falling back to the last entry by name.
    chosen = next((x for x in report["results"] if x.get("loss_aware", {}).get("shortlist_name") == "mc_pass_low_tail"), report["results"][-1])
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    rows: list[dict] = []
    for trade in chosen.get("trades", []):
        symbol = str(trade["symbol"]); frame = frames[symbol]
        signal_index = int(trade["signal_index"]); entry_index = int(trade["entry_index"]); exit_index = int(trade["exit_index"])
        feats = _features(frame)
        item = {"symbol": symbol, "signal_time": trade["signal_time"], "entry_time": trade.get("entry_time"), "exit_time": trade.get("exit_time"), "signal_index": signal_index, "entry_index": entry_index, "exit_index": exit_index, "net_return_bps": float(trade["net_return_bps"]), "gross_return_bps": float(trade.get("gross_return_bps", np.nan)), "outcome": "WIN" if float(trade["net_return_bps"]) > 0 else "LOSS", "mfe_bps": float(trade.get("mfe_bps", np.nan)), "mae_bps": float(trade.get("mae_bps", np.nan)), "time_to_mfe_bars": float(trade.get("time_to_mfe_bars", np.nan)), "time_to_mae_bars": float(trade.get("time_to_mae_bars", np.nan)), "bars_since_high_at_exit": float(trade.get("bars_since_high_at_exit", np.nan))}
        for key in FEATURES:
            value = feats[key].iloc[signal_index] if signal_index < len(feats[key]) else np.nan
            item[f"signal_{key}"] = float(value) if pd.notna(value) else np.nan
        entry_price = float(trade.get("entry_price", np.nan))
        for bars in (3, 6, 12, 24, 36):
            item[f"path_return_{bars}b"] = _path_value(frame, entry_index, exit_index, bars, entry_price)
        # Causal progress features at one-third and two-thirds of the horizon.
        for bars in (12, 24, 36):
            end = min(len(frame) - 1, entry_index + bars)
            high = pd.to_numeric(frame["high"], errors="coerce").iloc[entry_index:end + 1]
            low = pd.to_numeric(frame["low"], errors="coerce").iloc[entry_index:end + 1]
            item[f"path_mfe_{bars}b"] = float((high.max() - entry_price) / entry_price * 10000.0) if np.isfinite(entry_price) else np.nan
            item[f"path_mae_{bars}b"] = float((low.min() - entry_price) / entry_price * 10000.0) if np.isfinite(entry_price) else np.nan
        rows.append(item)
    table = pd.DataFrame(rows)
    numeric = [c for c in table.columns if c not in {"symbol", "signal_time", "entry_time", "exit_time", "outcome"}]
    groups = {}
    for outcome, group in table.groupby("outcome", dropna=False):
        groups[outcome] = {column: {"count": int(group[column].notna().sum()), "median": float(group[column].median()) if group[column].notna().any() else None, "p25": float(group[column].quantile(.25)) if group[column].notna().any() else None, "p75": float(group[column].quantile(.75)) if group[column].notna().any() else None} for column in numeric}
    # A descriptive univariate separation score (not a fitted model): the
    # absolute standardized median difference.  It helps prioritize research
    # features while making clear that labels are only used for diagnosis.
    separation = []
    if set(groups) >= {"WIN", "LOSS"}:
        for column in numeric:
            x = table.loc[table.outcome == "WIN", column].dropna(); y = table.loc[table.outcome == "LOSS", column].dropna()
            if len(x) >= 5 and len(y) >= 5:
                pooled = float(np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2.0))
                separation.append({"feature": column, "win_median": float(x.median()), "loss_median": float(y.median()), "median_delta_win_minus_loss": float(x.median() - y.median()), "standardized_median_delta": float((x.median() - y.median()) / pooled) if pooled > 0 else None})
    separation.sort(key=lambda x: abs(x.get("standardized_median_delta") or 0), reverse=True)
    return {"schema_version": "long_path_feature_analysis_v1", "report": "LONG_PATH_FEATURE_ANALYSIS", "research_only": True, "source_report": source, "chosen_candidate": chosen.get("loss_aware", {}).get("shortlist_name"), "trade_count": int(len(table)), "columns": list(table.columns), "group_summary": groups, "separation": separation[:40], "table": table.to_dict(orient="records"), "report_hash": canonical_hash({"source": source, "rows": rows})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="analysis/reports/long_loss_aware_validation_730d_20260828.json")
    parser.add_argument("--save", default="analysis/reports/long_path_feature_analysis_730d_20260828.json")
    parser.add_argument("--csv", default="analysis/reports/long_path_feature_analysis_730d_20260828.csv")
    args = parser.parse_args()
    report = run(source=args.source)
    Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(report["table"]).to_csv(args.csv, index=False)
    print("candidate=", report["chosen_candidate"], "trades=", report["trade_count"])
    for row in report["separation"][:15]: print(row["feature"], "win=", round(row["win_median"], 3), "loss=", round(row["loss_median"], 3), "delta=", round(row["median_delta_win_minus_loss"], 3))
    print("Saved:", args.save, args.csv)


if __name__ == "__main__":
    main()
