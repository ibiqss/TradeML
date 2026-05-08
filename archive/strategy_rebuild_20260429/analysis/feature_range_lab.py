# -*- coding: utf-8 -*-
"""Feature range discovery lab for task-based SOL research.

This module maps entry-time feature values to trade outcomes. It suggests
research ranges and veto ranges, but never promotes or writes live strategy
configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.hypothesis_lab import enrich_trades_with_context  # noqa: E402
from analysis.task_indicator_lab import (  # noqa: E402
    EXIT_PROFILES,
    TASK_SPECS,
    _load_references,
    _run_backtest,
    build_task_indicator_frame,
    generate_task_signals,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


FEATURES_TO_ANALYZE = [
    "delta_ratio",
    "taker_buy_ratio",
    "participation_score",
    "flow_strength",
    "buy_absorption_score",
    "sell_absorption_score",
    "rvol_20",
    "rvol_96",
    "atr_pct_rank_200",
    "range_expansion_ratio",
    "vwap_z_96",
    "price_vs_vwap_96_pct",
    "close_location_pct",
    "overextension_up_pct_50",
    "overextension_down_pct_50",
    "sol_vs_btc_rs_96",
    "corr_btc_96",
    "btc_vol_rank",
]

SAMPLE_COLUMNS = [
    "trigger",
    "entry_time",
    "exit_time",
    "side",
    "pnl",
    "reason",
    "mae_pct",
    "mfe_pct",
    "mae_atr",
    "mfe_atr",
    "holding_bars",
    "market_type",
    "volatility_bucket",
]


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _profit_factor(pnl: pd.Series) -> float | str:
    values = pd.to_numeric(pnl, errors="coerce").dropna()
    wins = values[values > 0]
    losses = values[values < 0]
    gross_profit = float(wins.sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses.sum())) if not losses.empty else 0.0
    if gross_loss == 0 and gross_profit > 0:
        return "inf"
    if gross_loss == 0:
        return 0.0
    return _round(gross_profit / gross_loss)


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    return numeric if np.isfinite(numeric) else 0.0


def _quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    pnl = pd.to_numeric(df["pnl"], errors="coerce")
    return {
        "trades": int(len(df)),
        "long_trades": int((df["side"] == "LONG").sum()) if "side" in df else 0,
        "short_trades": int((df["side"] == "SHORT").sum()) if "side" in df else 0,
        "win_rate": _round(float((pnl > 0).mean() * 100.0)) if len(df) else 0.0,
        "pnl": _round(float(pnl.sum())) if len(df) else 0.0,
        "profit_factor": _profit_factor(pnl),
        "avg_mae_pct": _round(pd.to_numeric(df.get("mae_pct", pd.Series(dtype=float)), errors="coerce").mean()),
        "avg_mfe_pct": _round(pd.to_numeric(df.get("mfe_pct", pd.Series(dtype=float)), errors="coerce").mean()),
        "avg_mae_atr": _round(pd.to_numeric(df.get("mae_atr", pd.Series(dtype=float)), errors="coerce").mean()),
        "avg_mfe_atr": _round(pd.to_numeric(df.get("mfe_atr", pd.Series(dtype=float)), errors="coerce").mean()),
        "avg_holding_bars": _round(pd.to_numeric(df.get("holding_bars", pd.Series(dtype=float)), errors="coerce").mean()),
    }


def _range_decision(summary: dict[str, Any], min_trades: int) -> str:
    trades = int(summary.get("trades", 0) or 0)
    pf = _numeric_pf(summary.get("profit_factor", 0.0))
    pnl = float(summary.get("pnl", 0.0) or 0.0)
    if trades < int(min_trades):
        return "NOISY"
    if pf >= 1.05 and pnl > 0:
        return "PROMISING_RANGE"
    if pf < 0.80 or pnl < 0:
        return "AVOID_RANGE"
    return "MIXED"


def _load_task_report(path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    if not report_path.exists():
        return {}
    return json.loads(report_path.read_text(encoding="utf-8"))


def _best_exit_by_trigger(task_report: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in task_report.get("hypotheses", []):
        name = str(item.get("name", ""))
        profile = str(item.get("best_exit_profile", "baseline"))
        if name:
            out[name] = profile
    return out


def _entry_feature_rows(enriched: pd.DataFrame, features: pd.DataFrame, trigger: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    available_features = [col for col in FEATURES_TO_ANALYZE if col in features.columns]
    context_cols = [col for col in ["market_type", "volatility_bucket"] if col in features.columns]
    for _, trade in enriched.iterrows():
        entry_ts = pd.Timestamp(trade["entry_time"])
        if entry_ts in features.index:
            feature_ts = entry_ts
        else:
            loc = features.index.searchsorted(entry_ts)
            if loc >= len(features):
                continue
            feature_ts = pd.Timestamp(features.index[loc])
        feature_row = features.loc[feature_ts]
        row = {col: trade.get(col) for col in SAMPLE_COLUMNS if col in trade}
        row["trigger"] = trigger
        row["entry_time"] = str(entry_ts)
        row["feature_time"] = str(feature_ts)
        for col in context_cols:
            row[col] = feature_row.get(col)
        for col in available_features:
            row[col] = feature_row.get(col)
        rows.append(row)
    return pd.DataFrame(rows)


def collect_entry_samples(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    task_report_path: str | Path = "analysis/task_indicator_report.json",
) -> pd.DataFrame:
    """Collect trade-level entry feature snapshots for all task lab triggers."""

    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    task_report = _load_task_report(task_report_path)
    best_profiles = _best_exit_by_trigger(task_report)
    sample_frames: list[pd.DataFrame] = []

    for spec in TASK_SPECS:
        profile = best_profiles.get(spec.name, "baseline")
        exit_params = EXIT_PROFILES.get(profile, EXIT_PROFILES["baseline"])
        signals = generate_task_signals(features, spec, stage="S5")
        result = _run_backtest(df, signals, exit_params)
        trades = result.get("trades") if isinstance(result, dict) else None
        if not isinstance(trades, pd.DataFrame) or trades.empty:
            continue
        enriched = enrich_trades_with_context(trades, df)
        if enriched.empty:
            continue
        sample_frames.append(_entry_feature_rows(enriched, features, spec.name))

    if not sample_frames:
        cols = SAMPLE_COLUMNS + ["feature_time", *FEATURES_TO_ANALYZE]
        return pd.DataFrame(columns=list(dict.fromkeys(cols)))
    out = pd.concat(sample_frames, ignore_index=True)
    return out.replace([np.inf, -np.inf], np.nan)


def _feature_bins(series: pd.Series, bins: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    non_null = values.dropna()
    if non_null.empty:
        return pd.Series(pd.NA, index=series.index, dtype=object)
    unique_count = int(non_null.nunique())
    if unique_count <= 1:
        label = f"[{_round(non_null.iloc[0])}, {_round(non_null.iloc[0])}]"
        return pd.Series(label, index=series.index, dtype=object).where(values.notna(), pd.NA)
    q = max(1, min(int(bins), unique_count))
    try:
        cut = pd.qcut(values, q=q, duplicates="drop")
    except ValueError:
        cut = pd.cut(values, bins=q, duplicates="drop")
    labels = cut.astype(str).astype(object)
    labels.loc[values.isna()] = pd.NA
    return labels


def _analyze_one_group(df: pd.DataFrame, feature: str, bins: int, min_trades: int) -> dict[str, Any]:
    working = df.copy()
    working["_range"] = _feature_bins(working[feature], bins)
    ranges: list[dict[str, Any]] = []
    for label, group in working.dropna(subset=["_range"]).groupby("_range", sort=False):
        summary = _quality_summary(group)
        ranges.append(
            {
                "range": str(label),
                "value_min": _round(pd.to_numeric(group[feature], errors="coerce").min()),
                "value_max": _round(pd.to_numeric(group[feature], errors="coerce").max()),
                "decision": _range_decision(summary, min_trades),
                **summary,
            }
        )
    ranked_best = sorted(ranges, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), int(item["trades"])), reverse=True)
    ranked_worst = sorted(ranges, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), -int(item["trades"])))
    return {
        "feature": feature,
        "ranges": ranges,
        "best_ranges": [item for item in ranked_best if item["decision"] == "PROMISING_RANGE"][:3],
        "worst_ranges": [item for item in ranked_worst if item["decision"] == "AVOID_RANGE"][:3],
    }


def _side_splits(df: pd.DataFrame, feature: str, bins: int, min_trades: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for side in ["LONG", "SHORT"]:
        side_df = df[df["side"] == side]
        if side_df.empty:
            out[side] = {"feature": feature, "ranges": [], "best_ranges": [], "worst_ranges": []}
            continue
        out[side] = _analyze_one_group(side_df, feature, bins, min_trades)
    return out


def _filter_text(feature: str, item: dict[str, Any], side: str | None = None) -> str:
    prefix = f"{side} side + " if side else ""
    return f"{prefix}{feature} in [{item['value_min']}, {item['value_max']}]"


def _suggestions(feature_result: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    filters: list[dict[str, Any]] = []
    vetoes: list[dict[str, Any]] = []
    feature = str(feature_result["feature"])
    for item in feature_result.get("best_ranges", []):
        filters.append({"filter": _filter_text(feature, item), "feature": feature, "range": item["range"], "profit_factor": item["profit_factor"], "pnl": item["pnl"], "trades": item["trades"]})
    for item in feature_result.get("worst_ranges", []):
        vetoes.append({"veto": _filter_text(feature, item), "feature": feature, "range": item["range"], "profit_factor": item["profit_factor"], "pnl": item["pnl"], "trades": item["trades"]})
    for side, side_result in feature_result.get("side_specific_ranges", {}).items():
        for item in side_result.get("best_ranges", [])[:1]:
            filters.append({"filter": _filter_text(feature, item, side), "feature": feature, "side": side, "range": item["range"], "profit_factor": item["profit_factor"], "pnl": item["pnl"], "trades": item["trades"]})
        for item in side_result.get("worst_ranges", [])[:1]:
            vetoes.append({"veto": _filter_text(feature, item, side), "feature": feature, "side": side, "range": item["range"], "profit_factor": item["profit_factor"], "pnl": item["pnl"], "trades": item["trades"]})
    filters = sorted(filters, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), int(item["trades"])), reverse=True)[:8]
    vetoes = sorted(vetoes, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), -int(item["trades"])))[:8]
    return filters, vetoes


def analyze_feature_ranges(samples: pd.DataFrame, bins: int = 6, min_trades: int = 20) -> dict[str, Any]:
    """Analyze feature performance ranges from entry samples."""

    available_features = [col for col in FEATURES_TO_ANALYZE if col in samples.columns]
    trigger_reports: list[dict[str, Any]] = []
    if samples.empty:
        return {
            "samples": {"rows": 0, "triggers": 0},
            "features": available_features,
            "triggers": [],
        }

    for trigger, trigger_df in samples.groupby("trigger", sort=True):
        feature_results: list[dict[str, Any]] = []
        suggested_filters: list[dict[str, Any]] = []
        suggested_vetoes: list[dict[str, Any]] = []
        for feature in available_features:
            values = pd.to_numeric(trigger_df[feature], errors="coerce")
            if values.notna().sum() == 0:
                continue
            result = _analyze_one_group(trigger_df, feature, bins, min_trades)
            result["side_specific_ranges"] = _side_splits(trigger_df, feature, bins, min_trades)
            feature_results.append(result)
            filters, vetoes = _suggestions(result)
            suggested_filters.extend(filters)
            suggested_vetoes.extend(vetoes)
        suggested_filters = sorted(suggested_filters, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), int(item["trades"])), reverse=True)[:10]
        suggested_vetoes = sorted(suggested_vetoes, key=lambda item: (_numeric_pf(item["profit_factor"]), float(item["pnl"]), -int(item["trades"])))[:10]
        trigger_reports.append(
            {
                "trigger": str(trigger),
                "sample_quality": _quality_summary(trigger_df),
                "features": feature_results,
                "best_ranges": suggested_filters[:5],
                "worst_ranges": suggested_vetoes[:5],
                "suggested_filters": suggested_filters,
                "suggested_vetoes": suggested_vetoes,
            }
        )

    return {
        "samples": {
            "rows": int(len(samples)),
            "triggers": int(samples["trigger"].nunique()) if "trigger" in samples else 0,
            "start": str(pd.to_datetime(samples["entry_time"]).min()) if "entry_time" in samples and len(samples) else None,
            "end": str(pd.to_datetime(samples["entry_time"]).max()) if "entry_time" in samples and len(samples) else None,
        },
        "features": available_features,
        "triggers": trigger_reports,
    }


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    bins: int = 6,
    min_trades: int = 20,
    task_report_path: str | Path = "analysis/task_indicator_report.json",
) -> dict[str, Any]:
    samples = collect_entry_samples(symbol, data_dir, task_report_path)
    analysis = analyze_feature_ranges(samples, bins=bins, min_trades=min_trades)
    return {
        "schema_version": "feature_range_lab_v1",
        "report": "SOL_FEATURE_RANGE_DISCOVERY_V1",
        "generated_at_utc": utc_run_id("feature_range_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "source_reports": {"task_indicator_report": str(task_report_path)},
        "contract": {
            "mode": "evidence_plus_recommendation",
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "auto_filter_application": False,
        },
        "params": {"bins": int(bins), "min_trades": int(min_trades)},
        **analysis,
    }


def summarize_range_report(report: dict[str, Any]) -> dict[str, Any]:
    trigger_summaries = []
    for item in report.get("triggers", []):
        trigger_summaries.append(
            {
                "trigger": item.get("trigger"),
                "sample_trades": item.get("sample_quality", {}).get("trades"),
                "suggested_filters": len(item.get("suggested_filters", [])),
                "suggested_vetoes": len(item.get("suggested_vetoes", [])),
            }
        )
    return {
        "report": report.get("report"),
        "samples": report.get("samples"),
        "features": len(report.get("features", [])),
        "triggers": trigger_summaries,
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | samples={report['samples']['rows']}")
    for trigger in report.get("triggers", []):
        quality = trigger.get("sample_quality", {})
        best = trigger.get("suggested_filters", [])[:1]
        worst = trigger.get("suggested_vetoes", [])[:1]
        print(
            f"  {trigger['trigger']}: trades={quality.get('trades')} pf={quality.get('profit_factor')} "
            f"pnl={quality.get('pnl')} best={best[0]['filter'] if best else 'none'} "
            f"veto={worst[0]['veto'] if worst else 'none'}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature range discovery lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--task-report", default="analysis/task_indicator_report.json")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--min-trades", type=int, default=20)
    parser.add_argument("--save", default="analysis/feature_range_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, args.bins, args.min_trades, args.task_report)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("feature_range_lab", args.symbol, "15m"),
            run_type="feature_range_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/feature_range_lab.py",
            params={"symbol": args.symbol.upper(), "bins": int(args.bins), "min_trades": int(args.min_trades)},
            result=summarize_range_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
