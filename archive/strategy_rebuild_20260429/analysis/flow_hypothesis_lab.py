# -*- coding: utf-8 -*-
"""SOL flow hypothesis lab.

This lab tests modern flow/participation hypotheses using the runtime feature
layer. It does not optimize parameters and does not promote strategies.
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
class FlowHypothesisSpec:
    name: str
    description: str
    params: dict[str, Any]


FLOW_HYPOTHESES = [
    FlowHypothesisSpec(
        "aggressive_buy_continuation",
        "Aggressive buyer pressure with real participation and strong close continues upward.",
        {"buy_pressure_z": 1.5, "participation": 1.2, "close_location": 0.7, "delta_ratio": 0.15},
    ),
    FlowHypothesisSpec(
        "aggressive_sell_continuation",
        "Aggressive seller pressure with real participation and weak close continues downward.",
        {"sell_pressure_z": 1.5, "participation": 1.2, "close_location": 0.3, "delta_ratio": -0.15},
    ),
    FlowHypothesisSpec(
        "aggressive_buy_absorption",
        "Aggressive buyers fail to close price high, suggesting sell absorption.",
        {"absorption": 0.75, "buy_pressure_z": 1.0, "upper_wick": 0.35, "close_location": 0.5},
    ),
    FlowHypothesisSpec(
        "aggressive_sell_absorption",
        "Aggressive sellers fail to close price low, suggesting buy absorption.",
        {"absorption": 0.75, "sell_pressure_z": 1.0, "lower_wick": 0.35, "close_location": 0.5},
    ),
    FlowHypothesisSpec(
        "participation_breakout",
        "Range breakout confirmed by participation and same-direction taker flow.",
        {"breakout_participation": 0.35, "participation": 1.2, "delta_ratio": 0.10},
    ),
    FlowHypothesisSpec(
        "fake_breakout_reversal",
        "Range breakout without participation fails back inside and reverses.",
        {"participation": 1.0, "close_mid": 0.5},
    ),
    FlowHypothesisSpec(
        "cvd_divergence_reversal",
        "Price makes a new extreme without CVD confirmation and reverses.",
        {"short_close_location": 0.6, "long_close_location": 0.4},
    ),
    FlowHypothesisSpec(
        "crowded_momentum_fade",
        "Extreme flow and VWAP overextension fade instead of continue.",
        {"flow_strength_z": 2.0, "vwap_z": 2.0, "delta_ratio": 0.25},
    ),
]


def load_ohlcv(symbol: str, data_dir: Path) -> pd.DataFrame:
    df = load_historical_ohlcv(symbol, data_dir, timeframe="15m", index=True)
    return df[~df.index.duplicated(keep="last")]


def _signals_from_masks(index: pd.Index, long_sig: pd.Series, short_sig: pd.Series) -> pd.Series:
    signals = pd.Series(index=index, dtype=object)
    signals.loc[long_sig.fillna(False)] = "LONG"
    signals.loc[short_sig.fillna(False)] = "SHORT"
    both = long_sig.fillna(False) & short_sig.fillna(False)
    if bool(both.any()):
        signals.loc[both] = np.nan
    return signals


def generate_flow_signals(features: pd.DataFrame, spec: FlowHypothesisSpec) -> pd.Series:
    p = spec.params
    if spec.name == "aggressive_buy_continuation":
        long_sig = (
            (features["buy_pressure_z_96"] > float(p["buy_pressure_z"]))
            & (features["participation_score"] > float(p["participation"]))
            & (features["close_location_pct"] > float(p["close_location"]))
            & (features["delta_ratio"] > float(p["delta_ratio"]))
        )
        return _signals_from_masks(features.index, long_sig, pd.Series(False, index=features.index))

    if spec.name == "aggressive_sell_continuation":
        short_sig = (
            (features["sell_pressure_z_96"] > float(p["sell_pressure_z"]))
            & (features["participation_score"] > float(p["participation"]))
            & (features["close_location_pct"] < float(p["close_location"]))
            & (features["delta_ratio"] < float(p["delta_ratio"]))
        )
        return _signals_from_masks(features.index, pd.Series(False, index=features.index), short_sig)

    if spec.name == "aggressive_buy_absorption":
        short_sig = (
            (features["buy_absorption_score"] > float(p["absorption"]))
            & (features["buy_pressure_z_96"] > float(p["buy_pressure_z"]))
            & (features["upper_wick_to_range"] > float(p["upper_wick"]))
            & (features["close_location_pct"] < float(p["close_location"]))
        )
        return _signals_from_masks(features.index, pd.Series(False, index=features.index), short_sig)

    if spec.name == "aggressive_sell_absorption":
        long_sig = (
            (features["sell_absorption_score"] > float(p["absorption"]))
            & (features["sell_pressure_z_96"] > float(p["sell_pressure_z"]))
            & (features["lower_wick_to_range"] > float(p["lower_wick"]))
            & (features["close_location_pct"] > float(p["close_location"]))
        )
        return _signals_from_masks(features.index, long_sig, pd.Series(False, index=features.index))

    if spec.name == "participation_breakout":
        long_sig = (
            features["breakout_up_20"]
            & (features["breakout_participation_score"] > float(p["breakout_participation"]))
            & (features["participation_score"] > float(p["participation"]))
            & (features["delta_ratio"] > float(p["delta_ratio"]))
            & (features["close_location_pct"] > 0.65)
        )
        short_sig = (
            features["breakout_down_20"]
            & (features["breakout_participation_score"] > float(p["breakout_participation"]))
            & (features["participation_score"] > float(p["participation"]))
            & (features["delta_ratio"] < -float(p["delta_ratio"]))
            & (features["close_location_pct"] < 0.35)
        )
        return _signals_from_masks(features.index, long_sig, short_sig)

    if spec.name == "fake_breakout_reversal":
        short_sig = (
            (features["fake_breakout_up_score"] > 0)
            & features["breakout_up_20"]
            & (features["participation_score"] < float(p["participation"]))
            & (features["close_location_pct"] < float(p["close_mid"]))
        )
        long_sig = (
            (features["fake_breakout_down_score"] > 0)
            & features["breakout_down_20"]
            & (features["participation_score"] < float(p["participation"]))
            & (features["close_location_pct"] > float(p["close_mid"]))
        )
        return _signals_from_masks(features.index, long_sig, short_sig)

    if spec.name == "cvd_divergence_reversal":
        short_sig = features["bearish_cvd_divergence"] & (features["close_location_pct"] < float(p["short_close_location"]))
        long_sig = features["bullish_cvd_divergence"] & (features["close_location_pct"] > float(p["long_close_location"]))
        return _signals_from_masks(features.index, long_sig, short_sig)

    if spec.name == "crowded_momentum_fade":
        short_sig = (
            (features["flow_strength_z_96"] > float(p["flow_strength_z"]))
            & (features["vwap_z_96"] > float(p["vwap_z"]))
            & (features["delta_ratio"] > float(p["delta_ratio"]))
        )
        long_sig = (
            (features["flow_strength_z_96"] > float(p["flow_strength_z"]))
            & (features["vwap_z_96"] < -float(p["vwap_z"]))
            & (features["delta_ratio"] < -float(p["delta_ratio"]))
        )
        return _signals_from_masks(features.index, long_sig, short_sig)

    raise ValueError(f"unknown flow hypothesis: {spec.name}")


def _window_consistency(windows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [w for w in windows if "error" not in w]
    positive_pnl = sum(1 for w in valid if float(w.get("total_pnl_pct", 0.0)) > 0)
    pf_above_one = sum(1 for w in valid if _numeric_pf(w.get("profit_factor", 0.0)) >= 1.0)
    return {
        "valid_windows": int(len(valid)),
        "positive_pnl_windows": int(positive_pnl),
        "pf_above_one_windows": int(pf_above_one),
    }


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 10.0
    try:
        return float(value)
    except Exception:
        return 0.0


def classify_hypothesis(full: dict[str, Any], windows: list[dict[str, Any]]) -> str:
    if "error" in full:
        return "REJECT"
    trades = int(full.get("total_trades", 0) or 0)
    pf = _numeric_pf(full.get("profit_factor", 0.0))
    drawdown = float(full.get("max_drawdown", 999.0) or 999.0)
    consistency = _window_consistency(windows)
    if trades >= 80 and pf > 1.15 and drawdown <= 25.0 and consistency["pf_above_one_windows"] >= 4:
        return "CANDIDATE_SEED"
    if trades >= 40 and pf >= 1.0 and drawdown <= 30.0 and consistency["pf_above_one_windows"] >= 3:
        return "RESEARCH_MORE"
    return "REJECT"


def _context_diagnostics(features: pd.DataFrame, signals: pd.Series) -> dict[str, Any]:
    selected = features.loc[signals.dropna().index]
    if selected.empty:
        return {}
    return {
        "by_participation_bucket": _value_counts(selected, "participation_bucket"),
        "by_flow_strength_bucket": _value_counts(selected, "flow_strength_bucket"),
        "by_buy_absorption_bucket": _value_counts(selected, "buy_absorption_bucket"),
        "by_sell_absorption_bucket": _value_counts(selected, "sell_absorption_bucket"),
        "by_breakout_quality_bucket": _value_counts(selected, "breakout_quality_bucket"),
        "by_cvd_divergence_bucket": _value_counts(selected, "cvd_divergence_bucket"),
    }


def _value_counts(df: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df[column].value_counts(dropna=False).to_dict().items()}


def evaluate_flow_hypothesis(df: pd.DataFrame, features: pd.DataFrame, spec: FlowHypothesisSpec, windows: int) -> dict[str, Any]:
    signals = generate_flow_signals(features, spec)
    full_summary = summarize_result(run_backtest(df, signals), n_bars=len(df), df=df)
    window_results: list[dict[str, Any]] = []

    if windows > 1:
        chunk = len(df) // windows
        for idx in range(windows):
            start = idx * chunk
            end = len(df) if idx == windows - 1 else (idx + 1) * chunk
            window_df = df.iloc[start:end].copy()
            window_signals = signals.loc[window_df.index]
            summary = summarize_result(run_backtest(window_df, window_signals), n_bars=len(window_df), df=window_df)
            window_results.append(
                {
                    "window": idx + 1,
                    "start": str(window_df.index[0]),
                    "end": str(window_df.index[-1]),
                    **summary,
                }
            )

    decision = classify_hypothesis(full_summary, window_results)
    return {
        "name": spec.name,
        "description": spec.description,
        "params": spec.params,
        "signals": {
            "long": int((signals == "LONG").sum()),
            "short": int((signals == "SHORT").sum()),
            "total": int(signals.notna().sum()),
        },
        "full": full_summary,
        "windows": window_results,
        "window_consistency": _window_consistency(window_results),
        "decision": decision,
        "context": _context_diagnostics(features, signals),
    }


def build_report(symbol: str, data_dir: Path, windows: int = 6) -> dict[str, Any]:
    df = load_ohlcv(symbol, data_dir)
    features = build_feature_frame(df)
    feature_readiness = build_feature_readiness_report(df)
    results = [evaluate_flow_hypothesis(df, features, spec, windows=windows) for spec in FLOW_HYPOTHESES]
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
        "schema_version": "flow_hypothesis_lab_v1",
        "report": "SOL_FLOW_HYPOTHESIS_LAB_V1",
        "generated_at_utc": utc_run_id("flow_hypothesis_lab_report", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "data": {
            "source": str((data_dir / f"{symbol.upper()}USDT_15m.parquet").resolve()),
            "start": str(df.index[0]),
            "end": str(df.index[-1]),
            "bars": int(len(df)),
        },
        "feature_readiness": feature_readiness,
        "exit_model": BASELINE_EXIT_PARAMS,
        "risk_model": {
            "risk_per_trade": RESEARCH_RISK_PER_TRADE,
            "note": "Research risk only; no optimization and no live promotion.",
        },
        "hypotheses": results,
        "ranking": [item["name"] for item in ranked],
        "decision_counts": {str(k): int(v) for k, v in pd.Series([item["decision"] for item in results]).value_counts().to_dict().items()},
    }


def write_playbook(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# SOL Flow Playbook v1",
        "",
        f"Data: {report['data']['start']} -> {report['data']['end']} ({report['data']['bars']} bars)",
        "",
        "## Ranking",
        "",
    ]
    for name in report["ranking"]:
        item = next(h for h in report["hypotheses"] if h["name"] == name)
        full = item["full"]
        if "error" in full:
            metric = f"error={full['error']}"
        else:
            metric = (
                f"trades={full['total_trades']} pf={full['profit_factor']} "
                f"pnl={full['total_pnl_pct']} dd={full['max_drawdown']}"
            )
        lines.append(f"- **{name}**: {item['decision']} | {metric}")
    lines.extend(["", "## Notes", "", "- This playbook is research-only; no strategy was promoted."])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_flow_report(report: dict[str, Any]) -> dict[str, Any]:
    ranked = report.get("ranking", [])
    best_name = ranked[0] if ranked else None
    best = next((item for item in report.get("hypotheses", []) if item.get("name") == best_name), None)
    best_full = best.get("full", {}) if isinstance(best, dict) else {}
    return {
        "report": report.get("report"),
        "ranking": ranked,
        "decision_counts": report.get("decision_counts", {}),
        "best_hypothesis": best_name,
        "best_decision": best.get("decision") if isinstance(best, dict) else None,
        "best_total_trades": best_full.get("total_trades"),
        "best_total_pnl_pct": best_full.get("total_pnl_pct"),
        "best_profit_factor": best_full.get("profit_factor"),
        "best_max_drawdown": best_full.get("max_drawdown"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"SOL_FLOW_HYPOTHESIS_LAB_V1 | {report['symbol']} | {report['data']['start']} -> {report['data']['end']}")
    print(f"Decisions: {report['decision_counts']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for name in report["ranking"]:
        item = next(h for h in report["hypotheses"] if h["name"] == name)
        full = item["full"]
        if "error" in full:
            print(f"  {name}: {item['decision']} ERROR {full['error']} signals={item['signals']['total']}")
        else:
            print(
                f"  {name}: {item['decision']} trades={full['total_trades']} "
                f"pnl={full['total_pnl_pct']:+.2f}% pf={full['profit_factor']} "
                f"dd={full['max_drawdown']:.2f}% signals={item['signals']['total']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL flow hypothesis research")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "historical"))
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default=str(ROOT / "analysis" / "flow_hypothesis_report.json"))
    parser.add_argument("--playbook", default=str(ROOT / "analysis" / "flow_playbook.md"))
    parser.add_argument("--ledger", action="store_true", help="Write an evidence manifest under analysis/runs/")
    args = parser.parse_args()

    report = build_report(args.symbol, Path(args.data_dir), windows=max(1, int(args.windows)))
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    playbook_path = Path(args.playbook)
    write_playbook(report, playbook_path)
    print_summary(report)
    print(f"Saved: {save_path}")
    print(f"Playbook: {playbook_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("flow_hypothesis_lab", args.symbol, "15m"),
            run_type="flow_hypothesis_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/flow_hypothesis_lab.py",
            params={"symbol": args.symbol.upper(), "windows": max(1, int(args.windows))},
            result=summarize_flow_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
