# -*- coding: utf-8 -*-
"""Hybrid SOL hypothesis lab: structure triggers, flow confirms.

Flow metrics are intentionally not used as standalone entries here. Each
hypothesis starts from a market-structure or trend trigger, then requires
participation/taker flow to confirm the setup.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame, build_feature_readiness_report  # noqa: E402
from analysis.hypothesis_lab import (  # noqa: E402
    BASELINE_EXIT_PARAMS,
    RESEARCH_RISK_PER_TRADE,
    run_backtest,
    summarize_result,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


@dataclass(frozen=True)
class ConfirmationSpec:
    name: str
    direction: str
    trigger: str
    confirmation: str
    params: dict[str, Any]


CONFIRMATION_HYPOTHESES = [
    ConfirmationSpec(
        "trend_pullback_buy_flow_confirmed",
        "LONG",
        "EMA200/EMA50 uptrend with controlled pullback near VWAP/EMA50.",
        "Buyer pressure and participation confirm the bounce.",
        {"participation": 1.05, "delta_ratio": 0.08, "close_location": 0.58, "max_vwap_z": 1.75},
    ),
    ConfirmationSpec(
        "trend_pullback_sell_flow_confirmed",
        "SHORT",
        "EMA200/EMA50 downtrend with controlled bounce near VWAP/EMA50.",
        "Seller pressure and participation confirm rejection.",
        {"participation": 1.05, "delta_ratio": -0.08, "close_location": 0.42, "min_vwap_z": -1.75},
    ),
    ConfirmationSpec(
        "vwap_reclaim_buy_flow_confirmed",
        "LONG",
        "Close reclaims rolling VWAP from below outside a downtrend.",
        "Positive delta, strong close, and real participation confirm reclaim.",
        {"participation": 1.15, "delta_ratio": 0.10, "close_location": 0.65},
    ),
    ConfirmationSpec(
        "vwap_reject_sell_flow_confirmed",
        "SHORT",
        "Close loses rolling VWAP from above outside an uptrend.",
        "Negative delta, weak close, and real participation confirm rejection.",
        {"participation": 1.15, "delta_ratio": -0.10, "close_location": 0.35},
    ),
    ConfirmationSpec(
        "breakout_buy_participation_confirmed",
        "LONG",
        "Price breaks prior 20-bar high with trend not hostile.",
        "Breakout must have participation, positive delta, and strong close.",
        {"participation": 1.30, "delta_ratio": 0.14, "close_location": 0.72, "max_vwap_z": 2.25},
    ),
    ConfirmationSpec(
        "breakdown_sell_participation_confirmed",
        "SHORT",
        "Price breaks prior 20-bar low with trend not hostile.",
        "Breakdown must have participation, negative delta, and weak close.",
        {"participation": 1.30, "delta_ratio": -0.14, "close_location": 0.28, "min_vwap_z": -2.25},
    ),
    ConfirmationSpec(
        "support_absorption_buy_confirmed",
        "LONG",
        "Uptrend/range support area shows seller absorption.",
        "Seller flow fails near lows and candle closes back strong.",
        {"absorption": 0.55, "close_location": 0.62, "max_ema_distance": 2.5},
    ),
    ConfirmationSpec(
        "resistance_absorption_sell_confirmed",
        "SHORT",
        "Downtrend/range resistance area shows buyer absorption.",
        "Buyer flow fails near highs and candle closes back weak.",
        {"absorption": 0.55, "close_location": 0.38, "max_ema_distance": 2.5},
    ),
]


def load_ohlcv(symbol: str, data_dir: Path) -> pd.DataFrame:
    return load_historical_ohlcv(symbol, timeframe="15m", data_dir=data_dir)


def _empty_signals(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=object)


def _assign(mask: pd.Series, direction: str, index: pd.Index) -> pd.Series:
    signals = _empty_signals(index)
    signals.loc[mask.fillna(False)] = direction
    return signals


def generate_confirmation_signals(features: pd.DataFrame, spec: ConfirmationSpec) -> pd.Series:
    p = spec.params
    uptrend = features["trend_regime_bucket"] == "uptrend"
    downtrend = features["trend_regime_bucket"] == "downtrend"
    not_downtrend = features["trend_regime_bucket"].isin(["uptrend", "range"])
    not_uptrend = features["trend_regime_bucket"].isin(["downtrend", "range"])
    rising_bar = features["close"] > features["open"]
    falling_bar = features["close"] < features["open"]
    near_ema_50_long = features["low"] <= features["ema_50"] * 1.004
    near_ema_50_short = features["high"] >= features["ema_50"] * 0.996
    reclaimed_vwap = (features["close"] > features["vwap_96"]) & (features["close"].shift(1) <= features["vwap_96"].shift(1))
    lost_vwap = (features["close"] < features["vwap_96"]) & (features["close"].shift(1) >= features["vwap_96"].shift(1))

    buy_flow = (
        (features["participation_score"] >= float(p.get("participation", 1.0)))
        & (features["delta_ratio"] >= float(p.get("delta_ratio", 0.0)))
        & (features["close_location_pct"] >= float(p.get("close_location", 0.5)))
    )
    sell_flow = (
        (features["participation_score"] >= float(p.get("participation", 1.0)))
        & (features["delta_ratio"] <= float(p.get("delta_ratio", 0.0)))
        & (features["close_location_pct"] <= float(p.get("close_location", 0.5)))
    )

    if spec.name == "trend_pullback_buy_flow_confirmed":
        mask = uptrend & near_ema_50_long & rising_bar & buy_flow & (features["vwap_z_96"] <= float(p["max_vwap_z"]))
    elif spec.name == "trend_pullback_sell_flow_confirmed":
        mask = downtrend & near_ema_50_short & falling_bar & sell_flow & (features["vwap_z_96"] >= float(p["min_vwap_z"]))
    elif spec.name == "vwap_reclaim_buy_flow_confirmed":
        mask = not_downtrend & reclaimed_vwap & rising_bar & buy_flow
    elif spec.name == "vwap_reject_sell_flow_confirmed":
        mask = not_uptrend & lost_vwap & falling_bar & sell_flow
    elif spec.name == "breakout_buy_participation_confirmed":
        mask = (
            not_downtrend
            & features["breakout_up_20"]
            & buy_flow
            & (features["vwap_z_96"] <= float(p["max_vwap_z"]))
            & (features["breakout_participation_score"] >= 0.20)
        )
    elif spec.name == "breakdown_sell_participation_confirmed":
        mask = (
            not_uptrend
            & features["breakout_down_20"]
            & sell_flow
            & (features["vwap_z_96"] >= float(p["min_vwap_z"]))
            & (features["breakout_participation_score"] >= 0.20)
        )
    elif spec.name == "support_absorption_buy_confirmed":
        mask = (
            not_downtrend
            & (features["sell_absorption_score"] >= float(p["absorption"]))
            & (features["close_location_pct"] >= float(p["close_location"]))
            & (features["price_vs_ema_200_pct"].abs() <= float(p["max_ema_distance"]))
        )
    elif spec.name == "resistance_absorption_sell_confirmed":
        mask = (
            not_uptrend
            & (features["buy_absorption_score"] >= float(p["absorption"]))
            & (features["close_location_pct"] <= float(p["close_location"]))
            & (features["price_vs_ema_200_pct"].abs() <= float(p["max_ema_distance"]))
        )
    else:
        raise ValueError(f"Unknown confirmation hypothesis: {spec.name}")

    return _assign(mask, spec.direction, features.index)


def _numeric_pf(summary: dict[str, Any]) -> float:
    value = summary.get("profit_factor")
    return 0.0 if value in {None, "inf"} else float(value)


def _window_consistency(windows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [window for window in windows if "error" not in window]
    profitable = [window for window in usable if float(window.get("total_pnl_pct", 0.0)) > 0.0]
    pf_ok = [window for window in usable if _numeric_pf(window) >= 1.0]
    return {
        "usable_windows": len(usable),
        "profitable_windows": len(profitable),
        "pf_ge_1_windows": len(pf_ok),
    }


def classify_confirmation(full: dict[str, Any], windows: list[dict[str, Any]]) -> str:
    if "error" in full:
        return "REJECT"
    trades = int(full.get("total_trades", 0))
    pf = _numeric_pf(full)
    drawdown = float(full.get("max_drawdown", 999.0))
    win_rate = float(full.get("win_rate", 0.0))
    consistency = _window_consistency(windows)

    if 50 <= trades <= 600 and pf >= 1.20 and drawdown <= 20.0 and win_rate >= 40.0 and consistency["pf_ge_1_windows"] >= 4:
        return "CANDIDATE_SEED"
    if 25 <= trades <= 800 and pf >= 1.02 and drawdown <= 28.0 and consistency["pf_ge_1_windows"] >= 3:
        return "RESEARCH_MORE"
    return "REJECT"


def evaluate_confirmation(df: pd.DataFrame, features: pd.DataFrame, spec: ConfirmationSpec, windows: int) -> dict[str, Any]:
    signals = generate_confirmation_signals(features, spec)
    full = summarize_result(run_backtest(df, signals), len(df), features)
    window_results: list[dict[str, Any]] = []
    if windows > 1:
        for idx, window_index in enumerate(np.array_split(df.index, windows)):
            window_df = df.loc[window_index]
            if window_df.empty:
                continue
            window_signals = signals.loc[window_df.index]
            summary = summarize_result(run_backtest(window_df, window_signals), len(window_df), features.loc[window_df.index])
            window_results.append({"window": idx + 1, "start": str(window_df.index[0]), "end": str(window_df.index[-1]), **summary})
    return {
        "name": spec.name,
        "direction": spec.direction,
        "trigger": spec.trigger,
        "confirmation": spec.confirmation,
        "params": spec.params,
        "signals": {
            "long": int((signals == "LONG").sum()),
            "short": int((signals == "SHORT").sum()),
            "total": int(signals.notna().sum()),
        },
        "full": full,
        "windows": window_results,
        "window_consistency": _window_consistency(window_results),
        "decision": classify_confirmation(full, window_results),
    }


def build_report(symbol: str, data_dir: Path, windows: int = 6) -> dict[str, Any]:
    df = load_ohlcv(symbol, data_dir)
    features = build_feature_frame(df)
    results = [evaluate_confirmation(df, features, spec, windows) for spec in CONFIRMATION_HYPOTHESES]
    ranked = sorted(
        results,
        key=lambda item: (
            {"CANDIDATE_SEED": 2, "RESEARCH_MORE": 1, "REJECT": 0}.get(str(item["decision"]), 0),
            float(item["full"].get("score", -999.0)),
            float(item["full"].get("total_pnl_pct", -999.0)) if "error" not in item["full"] else -999.0,
        ),
        reverse=True,
    )
    return {
        "schema_version": "flow_confirmation_lab_v1",
        "report": "SOL_FLOW_CONFIRMATION_LAB_V1",
        "generated_at_utc": utc_run_id("flow_confirmation_lab_report", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "feature_readiness": build_feature_readiness_report(df),
        "exit_model": BASELINE_EXIT_PARAMS,
        "risk_model": {
            "risk_per_trade": RESEARCH_RISK_PER_TRADE,
            "note": "Research-only: structure triggers with flow confirmation; no promotion.",
        },
        "hypotheses": results,
        "ranking": [item["name"] for item in ranked],
        "decision_counts": {str(k): int(v) for k, v in pd.Series([item["decision"] for item in results]).value_counts().to_dict().items()},
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | {report['data']['start']} -> {report['data']['end']}")
    print(f"Decisions: {report['decision_counts']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for item in sorted(report["hypotheses"], key=lambda row: float(row["full"].get("score", -999.0)), reverse=True):
        full = item["full"]
        if "error" in full:
            print(f"  {item['name']}: {item['decision']} error={full['error']} signals={item['signals']['total']}")
            continue
        print(
            f"  {item['name']}: {item['decision']} trades={full['total_trades']} "
            f"pnl={full['total_pnl_pct']:+.2f}% pf={full['profit_factor']} "
            f"dd={full['max_drawdown']:.2f}% wr={full['win_rate']:.1f}% signals={item['signals']['total']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid flow-confirmation hypothesis research")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default="analysis/flow_confirmation_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, Path(args.data_dir), windows=max(1, int(args.windows)))
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest = write_manifest(
            root=ROOT,
            run_id=utc_run_id("flow_confirmation_lab", args.symbol),
            run_type="flow_confirmation_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/flow_confirmation_lab.py",
            params={"symbol": args.symbol.upper(), "windows": max(1, int(args.windows))},
            result={
                "report": report["report"],
                "ranking": report["ranking"],
                "decision_counts": report["decision_counts"],
                "feature_readiness_status": report["feature_readiness"]["status"],
            },
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest}")


if __name__ == "__main__":
    main()
