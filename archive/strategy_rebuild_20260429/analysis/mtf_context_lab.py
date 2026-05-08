# -*- coding: utf-8 -*-
"""Evaluate 1h/4h context gates on frozen 15m playbook rules."""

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
from analysis.hypothesis_lab import RESEARCH_RISK_PER_TRADE, summarize_result  # noqa: E402
from analysis.multi_timeframe_context import add_mtf_context, build_mtf_readiness_report  # noqa: E402
from analysis.playbook_validation_lab import VALIDATION_RULES, _load_playbook, _validation_slice, generate_rule_signals  # noqa: E402
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from analysis.task_indicator_lab import EXIT_PROFILES, _load_references, build_task_indicator_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


MTF_VARIANTS = ("baseline_15m", "mtf_1h_soft", "mtf_4h_soft", "mtf_1h4h_soft", "mtf_1h4h_alignment")
MIN_VALIDATION_TRADES = 30


def _numeric(value: Any, default: float = 0.0) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return default
    if not np.isfinite(numeric):
        return default
    return numeric


def _signals_dict(signals: pd.Series) -> dict[Any, str]:
    return {ts: sig for ts, sig in signals.dropna().items() if isinstance(sig, str) and sig in {"LONG", "SHORT"}}


def _run_backtest(df: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any]) -> dict[str, Any]:
    signals_dict = _signals_dict(signals)
    if len(signals_dict) < 3:
        return {"error": "not_enough_signals", "signal_count": len(signals_dict)}
    bt = build_pipeline_backtest(exit_params, risk_per_trade=RESEARCH_RISK_PER_TRADE)
    bt._external_signals = signals_dict
    result = bt.run(df)
    if result is None:
        return {"error": "backtest_none", "signal_count": len(signals_dict)}
    if isinstance(result, dict) and "error" in result:
        return {"error": result["error"], "signal_count": len(signals_dict)}
    return result


def _summary(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any]) -> dict[str, Any]:
    return summarize_result(_run_backtest(df, signals, exit_params), len(df), features)


def _window_results(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any], windows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, window_index in enumerate(np.array_split(df.index, max(1, int(windows)))):
        window_df = df.loc[window_index]
        if window_df.empty:
            continue
        summary = _summary(window_df, features.loc[window_df.index], signals.loc[window_df.index], exit_params)
        rows.append({"window": idx + 1, "start": str(window_df.index[0]), "end": str(window_df.index[-1]), **summary})
    return rows


def _opposes_side(trend: pd.Series, signals: pd.Series) -> pd.Series:
    trend = trend.fillna("neutral").astype(str)
    return ((signals == "LONG") & trend.eq("bearish")) | ((signals == "SHORT") & trend.eq("bullish"))


def _aligns_with_side(alignment: pd.Series, signals: pd.Series) -> pd.Series:
    alignment = alignment.fillna("neutral").astype(str)
    return ((signals == "LONG") & alignment.eq("bullish")) | ((signals == "SHORT") & alignment.eq("bearish"))


def apply_mtf_gate(signals: pd.Series, features: pd.DataFrame, mode: str) -> pd.Series:
    """Apply a context gate without creating new signals."""

    if mode not in MTF_VARIANTS:
        raise ValueError(f"unknown MTF mode: {mode}")
    out = signals.copy()
    if mode == "baseline_15m":
        return out

    if mode == "mtf_1h_soft":
        extreme = features.get("mtf_1h_volatility_bucket", pd.Series("normal", index=features.index)).fillna("normal").eq("extreme")
        adverse = _opposes_side(features.get("mtf_1h_trend_bucket", pd.Series("neutral", index=features.index)), out)
        out.loc[extreme | adverse] = np.nan
        return out

    if mode == "mtf_4h_soft":
        extreme = features.get("mtf_4h_volatility_bucket", pd.Series("normal", index=features.index)).fillna("normal").eq("extreme")
        adverse = _opposes_side(features.get("mtf_4h_trend_bucket", pd.Series("neutral", index=features.index)), out)
        out.loc[extreme | adverse] = np.nan
        return out

    if mode == "mtf_1h4h_soft":
        no_trade = features.get("mtf_no_trade", pd.Series(False, index=features.index)).fillna(False).astype(bool)
        one = features.get("mtf_1h_trend_bucket", pd.Series("neutral", index=features.index))
        four = features.get("mtf_4h_trend_bucket", pd.Series("neutral", index=features.index))
        both_adverse = _opposes_side(one, out) & _opposes_side(four, out)
        out.loc[no_trade | both_adverse] = np.nan
        return out

    alignment = features.get("mtf_trend_alignment", pd.Series("neutral", index=features.index))
    out.loc[~_aligns_with_side(alignment, out)] = np.nan
    return out


def _positive_windows(windows: list[dict[str, Any]]) -> int:
    return sum(1 for item in windows if "error" not in item and _numeric(item.get("total_pnl_pct")) > 0)


def _variant_decision(baseline: dict[str, Any], variant: dict[str, Any]) -> str:
    if variant["mode"] == "baseline_15m":
        return "BASELINE"
    validation = variant["validation"]
    base_validation = baseline["validation"]
    trades = int(validation.get("total_trades", 0) or 0)
    if "error" in validation or trades < MIN_VALIDATION_TRADES:
        return "MTF_REJECT"
    pf = _numeric(validation.get("profit_factor"))
    base_pf = _numeric(base_validation.get("profit_factor"))
    pnl = _numeric(validation.get("total_pnl_pct"))
    base_pnl = _numeric(base_validation.get("total_pnl_pct"))
    if pf >= base_pf + 0.05 and pnl > base_pnl and _positive_windows(variant["walk_forward"]) >= _positive_windows(baseline["walk_forward"]):
        return "MTF_IMPROVES"
    if pf < base_pf and pnl <= base_pnl:
        return "MTF_REJECT"
    return "RESEARCH_MORE"


def _variant_summary(
    df: pd.DataFrame,
    features: pd.DataFrame,
    base_signals: pd.Series,
    mode: str,
    exit_params: dict[str, Any],
    *,
    windows: int,
    holdout_ratio: float,
) -> dict[str, Any]:
    signals = apply_mtf_gate(base_signals, features, mode)
    validation_index = _validation_slice(df.index, holdout_ratio)
    validation = _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], exit_params)
    wf = _window_results(df, features, signals, exit_params, windows)
    base_count = int(base_signals.notna().sum())
    count = int(signals.notna().sum())
    return {
        "mode": mode,
        "signals": {"total": count, "validation": int(signals.loc[validation_index].notna().sum())},
        "signal_reduction_rate": round(1.0 - (count / base_count), 4) if base_count else 0.0,
        "validation": validation,
        "walk_forward": wf,
        "positive_windows": _positive_windows(wf),
    }


def evaluate_mtf_variants(
    df: pd.DataFrame,
    features: pd.DataFrame,
    rules: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    windows: int = 6,
    holdout_ratio: float = 0.30,
    exit_profile: str = "trend_runner",
) -> dict[str, Any]:
    """Compare frozen 15m rules against fixed MTF context gates."""

    exit_params = EXIT_PROFILES[exit_profile]
    rule_results: list[dict[str, Any]] = []
    for rule in rules:
        base_signals = generate_rule_signals(features, rule)
        variants = [
            _variant_summary(df, features, base_signals, mode, exit_params, windows=windows, holdout_ratio=holdout_ratio)
            for mode in MTF_VARIANTS
        ]
        baseline = next(item for item in variants if item["mode"] == "baseline_15m")
        for item in variants:
            item["decision"] = _variant_decision(baseline, item)
        best = sorted(
            variants,
            key=lambda item: (
                {"MTF_IMPROVES": 2, "RESEARCH_MORE": 1, "BASELINE": 0, "MTF_REJECT": -1}.get(item["decision"], -1),
                _numeric(item["validation"].get("profit_factor")),
                _numeric(item["validation"].get("total_pnl_pct")),
            ),
            reverse=True,
        )[0]
        rule_results.append(
            {
                "id": rule["id"],
                "playbook": rule["playbook"],
                "trigger": rule["trigger"],
                "side": rule["side"],
                "conditions": rule["conditions"],
                "exit_profile": exit_profile,
                "variants": variants,
                "best_variant": best["mode"],
                "best_decision": best["decision"],
            }
        )

    decisions = [variant["decision"] for rule in rule_results for variant in rule["variants"] if variant["decision"] != "BASELINE"]
    return {
        "rules": rule_results,
        "decision_counts": {str(key): int(value) for key, value in pd.Series(decisions).value_counts().to_dict().items()},
    }


def _load_exit_profile(playbook_report_path: str | Path) -> str:
    playbook_report = _load_playbook(playbook_report_path)
    playbook = next((item for item in playbook_report.get("playbooks", []) if item.get("name") == "short_continuation_breakdown"), {})
    candidates = list(playbook.get("exit_candidates", ["trend_runner", "fast_escape"]))
    return "trend_runner" if "trend_runner" in candidates else candidates[0]


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    playbook_report_path: str | Path = "analysis/playbook_synthesis_report.json",
    windows: int = 6,
    holdout_ratio: float = 0.30,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    features = add_mtf_context(features, df)
    exit_profile = _load_exit_profile(playbook_report_path)
    results = evaluate_mtf_variants(df, features, VALIDATION_RULES, windows=windows, holdout_ratio=holdout_ratio, exit_profile=exit_profile)
    return {
        "schema_version": "mtf_context_lab_v1",
        "report": "SOL_MTF_CONTEXT_LAB_V1",
        "generated_at_utc": utc_run_id("mtf_context_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "context_timeframes": ["1h", "4h"],
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "params": {"windows": int(windows), "holdout_ratio": float(holdout_ratio), "exit_profile": exit_profile},
        "mtf_readiness": build_mtf_readiness_report(features),
        "variants": list(MTF_VARIANTS),
        "rule_results": results["rules"],
        "decision_counts": results["decision_counts"],
    }


def summarize_mtf_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "timeframe": report.get("timeframe"),
        "context_timeframes": report.get("context_timeframes"),
        "decision_counts": report.get("decision_counts"),
        "mtf_readiness": report.get("mtf_readiness", {}).get("status"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | decisions={report['decision_counts']} | mtf={report['mtf_readiness']['status']}")
    for rule in report["rule_results"]:
        print(f"  {rule['id']}: best={rule['best_variant']} decision={rule['best_decision']}")
        for variant in rule["variants"]:
            validation = variant["validation"]
            if "error" in validation:
                print(f"    {variant['mode']}: {variant['decision']} error={validation['error']} signals={variant['signals']}")
                continue
            print(
                f"    {variant['mode']}: {variant['decision']} trades={validation['total_trades']} "
                f"pf={validation['profit_factor']} pnl={validation['total_pnl_pct']:+.2f}% "
                f"dd={validation['max_drawdown']:.2f}% reduction={variant['signal_reduction_rate']:.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 1h/4h context gates on frozen SOL playbook rules")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--playbook-report", default="analysis/playbook_synthesis_report.json")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--holdout-ratio", type=float, default=0.30)
    parser.add_argument("--save", default="analysis/mtf_context_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, playbook_report_path=args.playbook_report, windows=args.windows, holdout_ratio=args.holdout_ratio)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("mtf_context_lab", args.symbol, "15m"),
            run_type="mtf_context_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/mtf_context_lab.py",
            params={"symbol": args.symbol.upper(), "windows": int(args.windows), "holdout_ratio": float(args.holdout_ratio)},
            result=summarize_mtf_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
