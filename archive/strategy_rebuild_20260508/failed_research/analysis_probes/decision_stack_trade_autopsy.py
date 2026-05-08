# -*- coding: utf-8 -*-
"""Trade-level autopsy for decision-stack backtests.

The goal is to compare winning and losing trades at their signal-time feature
snapshot. This is research-only and does not produce strategy artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.decision_stack import build_decision_frame  # noqa: E402
from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.optimized_backtest import precompute_indicators  # noqa: E402
from analysis.probes.decision_stack_backtest import (  # noqa: E402
    DEFAULT_PROFILES,
    build_signal_families,
    run_signal_backtest,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


TARGET_FAMILY = "short_only"
TARGET_PROFILE = "loose_trail_48"
NUMERIC_FEATURES = [
    "vwap_z_96",
    "close_location_pct",
    "delta_ratio",
    "taker_buy_ratio",
    "participation_score",
    "flow_strength",
    "rvol_20",
    "rvol_96",
    "atr_pct_rank_200",
    "range_expansion_ratio",
    "buy_absorption_score",
    "sell_absorption_score",
    "overextension_up_pct_50",
    "overextension_down_pct_50",
]
CATEGORICAL_FEATURES = [
    "trend_regime_bucket",
    "vwap_z_bucket",
    "delta_ratio_bucket",
    "rvol_bucket",
    "atr_regime_bucket",
    "participation_bucket",
    "flow_strength_bucket",
    "buy_absorption_bucket",
    "sell_absorption_bucket",
    "breakout_quality_bucket",
    "cvd_divergence_bucket",
    "trigger_type",
    "session_label",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 0.0
    return round(numeric, digits)


def _profit_factor(pnl: pd.Series) -> float:
    wins = pnl.loc[pnl > 0].sum()
    losses = abs(pnl.loc[pnl < 0].sum())
    if losses <= 0:
        return 999.0 if wins > 0 else 0.0
    return float(wins / losses)


def _session_label(ts: pd.Timestamp) -> str:
    hour = int(pd.Timestamp(ts).hour)
    if 0 <= hour < 8:
        return "asia"
    if 8 <= hour < 16:
        return "europe"
    return "us"


def _summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {"trades": 0}
    wins = trades.loc[trades["pnl"] > 0]
    losses = trades.loc[trades["pnl"] < 0]
    return {
        "trades": int(len(trades)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": _round(len(wins) / max(len(trades), 1) * 100.0, 2),
        "closed_trade_pnl_after_exit_fees": _round(trades["pnl"].sum(), 2),
        "profit_factor": _round(_profit_factor(trades["pnl"]), 4),
        "avg_win": _round(wins["pnl"].mean() if not wins.empty else 0.0, 2),
        "avg_loss": _round(losses["pnl"].mean() if not losses.empty else 0.0, 2),
        "reason_counts": {str(k): int(v) for k, v in trades["reason"].value_counts().to_dict().items()},
    }


def collect_autopsy_trades(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    family: str = TARGET_FAMILY,
    profile: str = TARGET_PROFILE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the target backtest and return trade rows enriched with features."""

    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    decisions = build_decision_frame(features)
    if "trend_regime_bucket" in features.columns:
        decisions = decisions.merge(features[["trend_regime_bucket"]].reset_index(), on="timestamp", how="left")

    signals = build_signal_families(decisions).get(family)
    if signals is None or signals.empty:
        return pd.DataFrame(), {"error": f"signal family not found: {family}"}

    bt_df = precompute_indicators(raw)
    result = run_signal_backtest(bt_df, signals, DEFAULT_PROFILES[profile], risk_per_trade=0.005)
    if not result or "error" in result:
        return pd.DataFrame(), {"error": None if not result else result.get("error")}

    trades = result["trades"].copy()
    if trades.empty:
        return trades, result

    trades["entry_time"] = pd.to_datetime(trades["entry_time"])
    trades["exit_time"] = pd.to_datetime(trades["exit_time"])
    trades["signal_time"] = trades["entry_time"] - pd.Timedelta(minutes=15)
    trades["outcome"] = np.where(trades["pnl"] > 0, "WIN", np.where(trades["pnl"] < 0, "LOSS", "FLAT"))
    trades["holding_bars"] = ((trades["exit_time"] - trades["entry_time"]) / pd.Timedelta(minutes=15)).astype(float)

    feature_snapshot = features.copy()
    feature_snapshot["session_label"] = [_session_label(ts) for ts in feature_snapshot.index]
    feature_cols = [col for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES if col in feature_snapshot.columns]
    enriched = trades.merge(
        feature_snapshot[feature_cols].reset_index().rename(columns={"timestamp": "signal_time"}),
        on="signal_time",
        how="left",
    )

    trigger_map = decisions.loc[decisions["entry_allowed"], ["timestamp", "side", "trigger_type"]].rename(columns={"timestamp": "signal_time"})
    enriched = enriched.merge(trigger_map, on=["signal_time", "side"], how="left", suffixes=("", "_decision"))
    if "trigger_type_decision" in enriched.columns:
        enriched["trigger_type"] = enriched["trigger_type"].fillna(enriched["trigger_type_decision"])
        enriched = enriched.drop(columns=["trigger_type_decision"])

    return enriched, result


def analyze_numeric_features(trades: pd.DataFrame) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    winners = trades.loc[trades["pnl"] > 0]
    losers = trades.loc[trades["pnl"] < 0]
    for col in NUMERIC_FEATURES:
        if col not in trades.columns:
            continue
        rows[col] = {
            "winner_mean": _round(winners[col].mean() if not winners.empty else np.nan),
            "loser_mean": _round(losers[col].mean() if not losers.empty else np.nan),
            "winner_median": _round(winners[col].median() if not winners.empty else np.nan),
            "loser_median": _round(losers[col].median() if not losers.empty else np.nan),
            "mean_diff_win_minus_loss": _round((winners[col].mean() if not winners.empty else 0.0) - (losers[col].mean() if not losers.empty else 0.0)),
        }
    return rows


def _bucket_summary(group: pd.DataFrame) -> dict[str, Any]:
    return {
        "trades": int(len(group)),
        "win_rate": _round((group["pnl"] > 0).mean() * 100.0, 2),
        "pnl": _round(group["pnl"].sum(), 2),
        "profit_factor": _round(_profit_factor(group["pnl"]), 4),
        "avg_pnl": _round(group["pnl"].mean(), 2),
        "avg_holding_bars": _round(group["holding_bars"].mean(), 2),
        "reason_counts": {str(k): int(v) for k, v in group["reason"].value_counts().to_dict().items()},
    }


def analyze_categorical_buckets(trades: pd.DataFrame, min_trades: int = 20) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for col in CATEGORICAL_FEATURES:
        if col not in trades.columns:
            continue
        buckets = {}
        for value, group in trades.groupby(col, dropna=False, sort=True):
            summary = _bucket_summary(group)
            if summary["trades"] >= min_trades:
                buckets[str(value)] = summary
        report[col] = buckets
    return report


def analyze_numeric_ranges(trades: pd.DataFrame, bins: int = 5, min_trades: int = 20) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        if col not in trades.columns or trades[col].dropna().nunique() < 2:
            continue
        tmp = trades[[col, "pnl", "reason", "holding_bars"]].dropna().copy()
        if len(tmp) < min_trades:
            continue
        try:
            tmp["bin"] = pd.qcut(tmp[col], q=bins, duplicates="drop")
        except ValueError:
            continue
        bucket_rows = {}
        for bucket, group in tmp.groupby("bin", observed=True):
            summary = _bucket_summary(group)
            if summary["trades"] >= min_trades:
                bucket_rows[str(bucket)] = summary
        if bucket_rows:
            report[col] = bucket_rows
    return report


def _top_ranges(range_report: dict[str, Any], *, reverse: bool) -> list[dict[str, Any]]:
    rows = []
    for feature, buckets in range_report.items():
        for bucket, summary in buckets.items():
            rows.append({"feature": feature, "range": bucket, **summary})
    return sorted(rows, key=lambda row: (float(row["profit_factor"]), float(row["pnl"])), reverse=reverse)[:10]


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    family: str = TARGET_FAMILY,
    profile: str = TARGET_PROFILE,
    min_trades: int = 20,
) -> dict[str, Any]:
    trades, result = collect_autopsy_trades(symbol, data_dir, family=family, profile=profile)
    return _build_report_from_trades(symbol, trades, result, family=family, profile=profile, min_trades=min_trades)


def _build_report_from_trades(
    symbol: str,
    trades: pd.DataFrame,
    result: dict[str, Any],
    *,
    family: str,
    profile: str,
    min_trades: int,
) -> dict[str, Any]:
    numeric_ranges = analyze_numeric_ranges(trades, min_trades=min_trades) if not trades.empty else {}
    categorical = analyze_categorical_buckets(trades, min_trades=min_trades) if not trades.empty else {}
    return {
        "schema_version": "decision_stack_trade_autopsy_v1",
        "report": "SOL_DECISION_STACK_TRADE_AUTOPSY_V1",
        "generated_at_utc": utc_run_id("decision_stack_trade_autopsy", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {"family": family, "profile": profile},
        "backtest_summary": _summarize_trades(trades),
        "engine_summary": {
            "total_pnl": _round(result.get("total_pnl", 0.0)) if isinstance(result, dict) else 0.0,
            "total_pnl_pct": _round(result.get("total_pnl_pct", 0.0)) if isinstance(result, dict) else 0.0,
            "max_drawdown": _round(result.get("max_drawdown", 0.0)) if isinstance(result, dict) else 0.0,
            "profit_factor": _round(result.get("profit_factor", 0.0)) if isinstance(result, dict) else 0.0,
            "accounting_note": "engine total_pnl includes entry fees/funding and is the source of truth for account equity; closed_trade_pnl_after_exit_fees is diagnostic",
        },
        "winner_vs_loser_numeric": analyze_numeric_features(trades) if not trades.empty else {},
        "categorical_buckets": categorical,
        "numeric_ranges": numeric_ranges,
        "best_numeric_ranges": _top_ranges(numeric_ranges, reverse=True),
        "worst_numeric_ranges": _top_ranges(numeric_ranges, reverse=False),
        "diagnosis": {
            "top_loss_reasons": {str(k): int(v) for k, v in trades.loc[trades["pnl"] < 0, "reason"].value_counts().head(5).to_dict().items()} if not trades.empty else {},
            "top_win_reasons": {str(k): int(v) for k, v in trades.loc[trades["pnl"] > 0, "reason"].value_counts().head(5).to_dict().items()} if not trades.empty else {},
            "note": "Use this report to propose filters; it is not a strategy candidate.",
        },
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "target": report.get("target"),
        "backtest_summary": report.get("backtest_summary"),
        "best_numeric_ranges": report.get("best_numeric_ranges", [])[:3],
        "worst_numeric_ranges": report.get("worst_numeric_ranges", [])[:3],
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = report["backtest_summary"]
    print(
        f"{report['report']} | {report['symbol']} | {report['target']['family']}::{report['target']['profile']} "
        f"trades={summary.get('trades')} PF={summary.get('profit_factor')} enginePnL={report['engine_summary'].get('total_pnl')}"
    )
    print("Best ranges:")
    for row in report.get("best_numeric_ranges", [])[:5]:
        print(f"  {row['feature']} {row['range']} PF={row['profit_factor']} pnl={row['pnl']} trades={row['trades']}")
    print("Worst ranges:")
    for row in report.get("worst_numeric_ranges", [])[:5]:
        print(f"  {row['feature']} {row['range']} PF={row['profit_factor']} pnl={row['pnl']} trades={row['trades']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build decision-stack trade autopsy report")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--family", default=TARGET_FAMILY)
    parser.add_argument("--profile", default=TARGET_PROFILE)
    parser.add_argument("--min-trades", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/decision_stack_trade_autopsy_report.json")
    parser.add_argument("--save-trades", default="analysis/reports/decision_stack_trade_autopsy_trades.parquet")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    trades, result = collect_autopsy_trades(args.symbol, args.data_dir, family=args.family, profile=args.profile)
    report = _build_report_from_trades(args.symbol, trades, result, family=args.family, profile=args.profile, min_trades=args.min_trades)

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_trades:
        trade_path = Path(args.save_trades)
        trade_path.parent.mkdir(parents=True, exist_ok=True)
        trades.to_parquet(trade_path, index=False)
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.save_trades:
        print(f"Trades: {args.save_trades}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("decision_stack_trade_autopsy", args.symbol, "15m"),
            run_type="decision_stack_trade_autopsy",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/decision_stack_trade_autopsy.py",
            params={"family": args.family, "profile": args.profile, "min_trades": args.min_trades},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
