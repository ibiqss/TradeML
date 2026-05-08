# -*- coding: utf-8 -*-
"""Validate trade-autopsy refinement hypotheses.

This lab turns autopsy observations into frozen signal variants and reruns the
existing backtest engine. It is research-only: no strategy candidate, promotion,
or live config is produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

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
    _summarize_result,
    classify_backtest,
    run_signal_backtest,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


PROFILE_SET = {
    "loose_trail_48": DEFAULT_PROFILES["loose_trail_48"],
    "no_trail_runner_48": DEFAULT_PROFILES["no_trail_runner_48"],
    "no_trail_fixed_16": DEFAULT_PROFILES["no_trail_fixed_16"],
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


def _allowed_with_features(features: pd.DataFrame) -> pd.DataFrame:
    decisions = build_decision_frame(features)
    allowed = decisions.loc[decisions["entry_allowed"]].copy()
    feature_cols = [
        "trend_regime_bucket",
        "rvol_bucket",
        "atr_regime_bucket",
        "vwap_z_bucket",
        "close_location_pct",
        "participation_score",
        "rvol_20",
        "rvol_96",
        "sell_absorption_score",
        "buy_absorption_score",
        "atr_pct_rank_200",
    ]
    existing = [col for col in feature_cols if col in features.columns]
    enriched = allowed.merge(features[existing].reset_index(), on="timestamp", how="left")
    conflicts = enriched.groupby("timestamp")["side"].nunique()
    return enriched.loc[~enriched["timestamp"].isin(set(conflicts.loc[conflicts > 1].index))].copy()


def _series(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=object)
    return frame.drop_duplicates("timestamp").set_index("timestamp")["side"].sort_index()


def build_refinement_variants(features: pd.DataFrame) -> dict[str, pd.Series]:
    """Build frozen variants from the first all-trades autopsy."""

    allowed = _allowed_with_features(features)
    variants: dict[str, pd.Series] = {}

    def add(name: str, predicate: Callable[[pd.DataFrame], pd.Series]) -> None:
        frame = allowed.loc[predicate(allowed)].copy()
        if not frame.empty:
            variants[name] = _series(frame)

    add("all", lambda x: pd.Series(True, index=x.index))
    add("no_range", lambda x: x["trend_regime_bucket"].isin(["uptrend", "downtrend"]))
    add("no_surge", lambda x: x["rvol_bucket"] != "surge")
    add("normal_rvol_only", lambda x: x["rvol_bucket"] == "normal")
    add("short_only", lambda x: x["side"] == "SHORT")
    add("long_only", lambda x: x["side"] == "LONG")
    add("short_downtrend", lambda x: (x["side"] == "SHORT") & (x["trend_regime_bucket"] == "downtrend"))
    add("long_uptrend", lambda x: (x["side"] == "LONG") & (x["trend_regime_bucket"] == "uptrend"))
    add(
        "short_downtrend_normal_rvol",
        lambda x: (x["side"] == "SHORT")
        & (x["trend_regime_bucket"] == "downtrend")
        & (x["rvol_bucket"] == "normal"),
    )
    add(
        "all_no_range_normal_rvol",
        lambda x: x["trend_regime_bucket"].isin(["uptrend", "downtrend"]) & (x["rvol_bucket"] == "normal"),
    )
    add(
        "autopsy_short_quality_v1",
        lambda x: (x["side"] == "SHORT")
        & (x["trend_regime_bucket"] == "downtrend")
        & (x["rvol_bucket"] == "normal")
        & (x["close_location_pct"] <= 0.225)
        & (x["participation_score"].between(0.999, 1.099, inclusive="both"))
        & (x["sell_absorption_score"] <= 0.0271),
    )
    add(
        "autopsy_no_bad_bands_v1",
        lambda x: (x["trend_regime_bucket"] != "range")
        & (x["rvol_bucket"] != "surge")
        & (x["atr_pct_rank_200"] > 0.245)
        & ~x["close_location_pct"].between(0.263, 0.653, inclusive="both"),
    )
    return {name: signals for name, signals in variants.items() if len(signals) > 0}


def _best_profile_result(df: pd.DataFrame, signals: pd.Series) -> dict[str, Any]:
    profile_rows: dict[str, Any] = {}
    best_name = None
    best_summary = None
    for profile_name, profile in PROFILE_SET.items():
        result = run_signal_backtest(df, signals, profile, risk_per_trade=0.005)
        summary = _summarize_result(result)
        profile_rows[profile_name] = summary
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
        stress_summary = _summarize_result(
            run_signal_backtest(df, signals, PROFILE_SET[best_name], stress=True, risk_per_trade=0.005)
        )

    return {
        "signal_count": int(len(signals)),
        "long_count": int((signals == "LONG").sum()),
        "short_count": int((signals == "SHORT").sum()),
        "best_profile": best_name,
        "best_result": best_summary or {"status": "NO_TRADES"},
        "stress_result_for_best": stress_summary,
        "classification": classify_backtest(best_summary or {}, stress_summary),
        "profiles": profile_rows,
    }


def evaluate_variants(df: pd.DataFrame, variants: dict[str, pd.Series]) -> dict[str, Any]:
    return {name: _best_profile_result(df, signals) for name, signals in variants.items()}


def _ranked(rows: dict[str, Any]) -> list[dict[str, Any]]:
    ranked = []
    for name, row in rows.items():
        result = row.get("best_result", {})
        ranked.append(
            {
                "variant": name,
                "classification": row.get("classification"),
                "signals": row.get("signal_count"),
                "long": row.get("long_count"),
                "short": row.get("short_count"),
                "best_profile": row.get("best_profile"),
                "trades": result.get("total_trades"),
                "profit_factor": result.get("profit_factor"),
                "total_pnl_pct": result.get("total_pnl_pct"),
                "max_drawdown": result.get("max_drawdown"),
                "stress_profit_factor": (row.get("stress_result_for_best") or {}).get("profit_factor"),
                "stress_total_pnl_pct": (row.get("stress_result_for_best") or {}).get("total_pnl_pct"),
            }
        )
    return sorted(ranked, key=lambda x: (float(x.get("profit_factor") or 0.0), float(x.get("total_pnl_pct") or -999.0)), reverse=True)


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    variants = build_refinement_variants(features)
    df = precompute_indicators(raw)
    results = evaluate_variants(df, variants)
    ranked = _ranked(results)
    return {
        "schema_version": "decision_stack_refinement_lab_v1",
        "report": "SOL_DECISION_STACK_REFINEMENT_LAB_V1",
        "generated_at_utc": utc_run_id("decision_stack_refinement", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "profile_set": PROFILE_SET,
        "variant_results": results,
        "ranked_variants": ranked,
        "diagnosis": {
            "baseline": "all",
            "purpose": "validate trade-autopsy filters with the execution engine; not a strategy candidate",
            "overfit_warning": "autopsy_* variants use exact ranges from the same sample and require walk-forward validation before trust",
        },
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "best_variants": report.get("ranked_variants", [])[:5],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']}")
    for row in report.get("ranked_variants", [])[:8]:
        print(
            f"  {row['variant']}: {row['classification']} profile={row['best_profile']} "
            f"signals={row['signals']} trades={row['trades']} PF={row['profit_factor']} "
            f"PnL%={row['total_pnl_pct']} stressPF={row['stress_profit_factor']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate decision-stack autopsy refinement variants")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/reports/decision_stack_refinement_report.json")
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
            run_id=utc_run_id("decision_stack_refinement", args.symbol, "15m"),
            run_type="decision_stack_refinement",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/decision_stack_refinement_lab.py",
            params={"symbol": args.symbol.upper(), "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
