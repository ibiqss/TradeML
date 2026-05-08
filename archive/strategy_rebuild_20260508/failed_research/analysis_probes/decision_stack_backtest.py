# -*- coding: utf-8 -*-
"""Backtest harness for the research-only decision stack.

This module tests whether decision-stack audit signals survive the existing
execution contract. It does not create strategy candidates or live configs.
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
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


DEFAULT_PROFILES: dict[str, dict[str, float | int]] = {
    "baseline": {},
    "fast_8": {"hard_stop_loss_atr": 1.6, "tp_atr_mult": 1.6, "max_bars": 8},
    "balanced_16": {"hard_stop_loss_atr": 2.0, "tp_atr_mult": 2.4, "max_bars": 16},
    "wide_24": {"hard_stop_loss_atr": 2.8, "tp_atr_mult": 2.8, "max_bars": 24},
    "runner_48": {"hard_stop_loss_atr": 2.5, "tp_atr_mult": 4.0, "max_bars": 48},
    "loose_trail_48": {
        "hard_stop_loss_atr": 2.5,
        "tp_atr_mult": 4.0,
        "max_bars": 48,
        "trailing_activation_atr": 8.0,
        "trailing_step_atr": 2.5,
    },
    "no_trail_fixed_8": {
        "hard_stop_loss_atr": 1.6,
        "tp_atr_mult": 1.6,
        "max_bars": 8,
        "trailing_activation_atr": 999.0,
    },
    "no_trail_fixed_16": {
        "hard_stop_loss_atr": 2.0,
        "tp_atr_mult": 2.4,
        "max_bars": 16,
        "trailing_activation_atr": 999.0,
    },
    "no_trail_runner_48": {
        "hard_stop_loss_atr": 2.5,
        "tp_atr_mult": 4.0,
        "max_bars": 48,
        "trailing_activation_atr": 999.0,
    },
}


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


def build_signal_families(decisions: pd.DataFrame) -> dict[str, pd.Series]:
    """Return deterministic signal families from a decision frame.

    Conflicting timestamps where both LONG and SHORT are allowed are dropped.
    """

    allowed = decisions.loc[decisions["entry_allowed"], ["timestamp", "side", "trigger_type"]].copy()
    if allowed.empty:
        return {}

    allowed["timestamp"] = pd.to_datetime(allowed["timestamp"])
    conflicts = allowed.groupby("timestamp")["side"].nunique()
    conflict_ts = set(conflicts.loc[conflicts > 1].index)
    allowed = allowed.loc[~allowed["timestamp"].isin(conflict_ts)]

    families: dict[str, pd.Series] = {}

    def _series(frame: pd.DataFrame) -> pd.Series:
        return frame.drop_duplicates("timestamp").set_index("timestamp")["side"].sort_index()

    families["all"] = _series(allowed)
    families["long_only"] = _series(allowed.loc[allowed["side"] == "LONG"])
    families["short_only"] = _series(allowed.loc[allowed["side"] == "SHORT"])

    if "trend_regime_bucket" in decisions.columns:
        trend_allowed = allowed.merge(
            decisions.loc[:, ["timestamp", "side", "trend_regime_bucket"]],
            on=["timestamp", "side"],
            how="left",
        )
        trend_only = trend_allowed.loc[trend_allowed["trend_regime_bucket"].isin(["uptrend", "downtrend"])]
        if not trend_only.empty:
            families["trend_regime_only"] = _series(trend_only)

    for name, series in list(families.items()):
        if series.empty:
            continue
        inverse = series.map({"LONG": "SHORT", "SHORT": "LONG"}).dropna()
        families[f"inverse_{name}"] = inverse

    for trigger_type, frame in allowed.groupby("trigger_type", sort=True):
        if trigger_type == "none":
            continue
        families[f"trigger::{trigger_type}"] = _series(frame)

    return {name: series for name, series in families.items() if not series.empty}


def _summarize_result(result: dict[str, Any] | None) -> dict[str, Any]:
    if not result or "error" in result:
        return {"status": "NO_TRADES", "error": None if not result else result.get("error")}
    return {
        "status": "OK",
        "total_trades": int(result.get("total_trades", 0)),
        "win_rate": _round(result.get("win_rate", 0.0), 2),
        "total_pnl": _round(result.get("total_pnl", 0.0), 2),
        "total_pnl_pct": _round(result.get("total_pnl_pct", 0.0), 2),
        "profit_factor": _round(result.get("profit_factor", 0.0), 4),
        "max_drawdown": _round(result.get("max_drawdown", 0.0), 2),
        "sharpe_ratio": _round(result.get("sharpe_ratio", 0.0), 4),
        "sortino_ratio": _round(result.get("sortino_ratio", 0.0), 4),
        "avg_holding_bars": _round(result.get("avg_holding_bars", 0.0), 2),
        "reason_counts": {str(k): int(v) for k, v in result.get("reason_counts", {}).items()},
    }


def run_signal_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    profile: dict[str, Any] | None = None,
    *,
    stress: bool = False,
    risk_per_trade: float = 0.005,
) -> dict[str, Any]:
    """Run one external-signal backtest with the existing execution engine."""

    bt = build_pipeline_backtest(profile or {}, stress=stress, risk_per_trade=risk_per_trade)
    bt._external_signals = {pd.Timestamp(ts): str(side) for ts, side in signals.dropna().items()}
    return bt.run(df)


def classify_backtest(summary: dict[str, Any], stress_summary: dict[str, Any] | None = None) -> str:
    if summary.get("status") != "OK":
        return "NO_TRADES"
    trades = int(summary.get("total_trades", 0) or 0)
    pf = float(summary.get("profit_factor", 0.0) or 0.0)
    pnl = float(summary.get("total_pnl_pct", 0.0) or 0.0)
    dd = float(summary.get("max_drawdown", 100.0) or 100.0)
    stress_pf = float((stress_summary or {}).get("profit_factor", pf) or 0.0)
    stress_pnl = float((stress_summary or {}).get("total_pnl_pct", pnl) or 0.0)

    if trades < 80:
        return "INSUFFICIENT_SAMPLE"
    if pf >= 1.15 and pnl > 0 and stress_pf >= 1.0 and stress_pnl >= -5.0 and dd <= 35.0:
        return "EDGE_CANDIDATE_FOR_VALIDATION"
    if pf >= 1.0 and pnl > 0:
        return "WEAK_EDGE_RESEARCH_MORE"
    if pf >= 0.9:
        return "EXIT_OR_COST_PROBLEM"
    return "NO_BACKTEST_EDGE"


def evaluate_families(
    df: pd.DataFrame,
    signal_families: dict[str, pd.Series],
    profiles: dict[str, dict[str, Any]] | None = None,
    *,
    risk_per_trade: float = 0.005,
) -> dict[str, Any]:
    profiles = profiles or DEFAULT_PROFILES
    family_reports: dict[str, Any] = {}

    for family_name, signals in signal_families.items():
        profile_results: dict[str, Any] = {}
        best_name = None
        best_summary: dict[str, Any] | None = None
        for profile_name, profile in profiles.items():
            result = run_signal_backtest(df, signals, profile, risk_per_trade=risk_per_trade)
            summary = _summarize_result(result)
            profile_results[profile_name] = summary
            if summary.get("status") == "OK" and (
                best_summary is None
                or float(summary.get("profit_factor", 0.0)) > float(best_summary.get("profit_factor", 0.0))
                or (
                    float(summary.get("profit_factor", 0.0)) == float(best_summary.get("profit_factor", 0.0))
                    and float(summary.get("total_pnl_pct", -999.0)) > float(best_summary.get("total_pnl_pct", -999.0))
                )
            ):
                best_name = profile_name
                best_summary = summary

        stress_summary = None
        if best_name is not None:
            stress_result = run_signal_backtest(
                df,
                signals,
                profiles[best_name],
                stress=True,
                risk_per_trade=risk_per_trade,
            )
            stress_summary = _summarize_result(stress_result)

        family_reports[family_name] = {
            "signal_count": int(len(signals)),
            "long_count": int((signals == "LONG").sum()),
            "short_count": int((signals == "SHORT").sum()),
            "best_profile": best_name,
            "best_result": best_summary or {"status": "NO_TRADES"},
            "stress_result_for_best": stress_summary,
            "classification": classify_backtest(best_summary or {}, stress_summary),
            "profiles": profile_results,
        }

    return family_reports


def _overall_decision(families: dict[str, Any]) -> str:
    classes = [row.get("classification") for row in families.values()]
    if "EDGE_CANDIDATE_FOR_VALIDATION" in classes:
        return "EDGE_FOUND_NEEDS_VALIDATION"
    if "WEAK_EDGE_RESEARCH_MORE" in classes:
        return "WEAK_EDGE_ONLY"
    if "EXIT_OR_COST_PROBLEM" in classes:
        return "NO_EDGE_BUT_NEAR_COST_BOUNDARY"
    return "NO_BACKTEST_EDGE"


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    decisions = build_decision_frame(features)
    if "trend_regime_bucket" in features.columns:
        regime = features[["trend_regime_bucket"]].reset_index()
        decisions = decisions.merge(regime, on="timestamp", how="left")
    signal_families = build_signal_families(decisions)
    df = precompute_indicators(raw)
    family_reports = evaluate_families(df, signal_families)
    return {
        "schema_version": "decision_stack_backtest_v1",
        "report": "SOL_DECISION_STACK_BACKTEST_V1",
        "generated_at_utc": utc_run_id("decision_stack_backtest", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "contract": {
            "signal_timing": "signal candle N enters no earlier than N+1 open",
            "engine": "analysis.optimized_backtest.OptimizedBacktest",
            "candidate_file": False,
            "live_config": False,
            "approved_strategy": False,
        },
        "profiles": DEFAULT_PROFILES,
        "risk_per_trade_for_probe": 0.005,
        "signal_families": family_reports,
        "overall_decision": _overall_decision(family_reports),
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    best = []
    for family, row in report.get("signal_families", {}).items():
        result = row.get("best_result", {})
        best.append(
            {
                "family": family,
                "classification": row.get("classification"),
                "best_profile": row.get("best_profile"),
                "profit_factor": result.get("profit_factor"),
                "total_pnl_pct": result.get("total_pnl_pct"),
                "total_trades": result.get("total_trades"),
            }
        )
    best = sorted(best, key=lambda x: (float(x.get("profit_factor") or 0.0), float(x.get("total_pnl_pct") or -999.0)), reverse=True)
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "overall_decision": report.get("overall_decision"),
        "best_families": best[:5],
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = summarize_report(report)
    print(f"{report['report']} | {report['symbol']} | decision={report['overall_decision']}")
    for row in summary["best_families"]:
        print(
            f"  {row['family']}: {row['classification']} profile={row['best_profile']} "
            f"PF={row['profit_factor']} PnL%={row['total_pnl_pct']} trades={row['total_trades']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest decision-stack signals without creating strategy artifacts")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/reports/decision_stack_backtest_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("decision_stack_backtest", args.symbol, "15m"),
            run_type="decision_stack_backtest",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/decision_stack_backtest.py",
            params={"symbol": args.symbol.upper(), "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
