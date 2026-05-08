# -*- coding: utf-8 -*-
"""Validation lab for the strongest decision-stack refinement variant.

Validates the frozen ``short_downtrend`` variant with chronological windows,
holdout, stress execution, and Monte Carlo trade-order risk. Research-only.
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

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.optimized_backtest import precompute_indicators  # noqa: E402
from analysis.probes.decision_stack_backtest import (  # noqa: E402
    DEFAULT_PROFILES,
    _summarize_result,
    run_signal_backtest,
)
from analysis.probes.decision_stack_refinement_lab import build_refinement_variants  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


TARGET_VARIANT = "short_downtrend"
TARGET_PROFILE = "loose_trail_48"
INITIAL_CAPITAL = 10_000.0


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


def collect_target_signals(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    variant: str = TARGET_VARIANT,
) -> tuple[pd.DataFrame, pd.Series]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    variants = build_refinement_variants(features)
    if variant not in variants:
        raise KeyError(f"variant not found: {variant}")
    return raw, variants[variant]


def _slice_signals(signals: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    return signals.loc[(signals.index >= start) & (signals.index <= end)]


def run_variant_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    *,
    profile: str = TARGET_PROFILE,
    stress: bool = False,
) -> dict[str, Any]:
    return run_signal_backtest(
        precompute_indicators(df),
        signals,
        DEFAULT_PROFILES[profile],
        stress=stress,
        risk_per_trade=0.005,
    )


def chronological_windows(index: pd.Index, windows: int = 6) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if len(index) == 0:
        return []
    positions = np.linspace(0, len(index), windows + 1, dtype=int)
    out = []
    for start_i, end_i in zip(positions[:-1], positions[1:]):
        if end_i <= start_i:
            continue
        out.append((pd.Timestamp(index[start_i]), pd.Timestamp(index[end_i - 1])))
    return out


def run_walk_forward_windows(
    df: pd.DataFrame,
    signals: pd.Series,
    *,
    windows: int = 6,
    profile: str = TARGET_PROFILE,
) -> list[dict[str, Any]]:
    rows = []
    for idx, (start, end) in enumerate(chronological_windows(df.index, windows), start=1):
        window_df = df.loc[(df.index >= start) & (df.index <= end)].copy()
        window_signals = _slice_signals(signals, start, end)
        result = run_variant_backtest(window_df, window_signals, profile=profile)
        summary = _summarize_result(result)
        rows.append(
            {
                "window": idx,
                "start": start,
                "end": end,
                "bars": int(len(window_df)),
                "signals": int(len(window_signals)),
                **summary,
            }
        )
    return rows


def run_holdout_split(
    df: pd.DataFrame,
    signals: pd.Series,
    *,
    holdout_ratio: float = 0.30,
    profile: str = TARGET_PROFILE,
) -> dict[str, Any]:
    split_i = int(len(df) * (1.0 - holdout_ratio))
    split_i = min(max(split_i, 1), len(df) - 1)
    first = df.iloc[:split_i].copy()
    holdout = df.iloc[split_i:].copy()
    first_signals = _slice_signals(signals, pd.Timestamp(first.index[0]), pd.Timestamp(first.index[-1]))
    holdout_signals = _slice_signals(signals, pd.Timestamp(holdout.index[0]), pd.Timestamp(holdout.index[-1]))
    first_result = _summarize_result(run_variant_backtest(first, first_signals, profile=profile))
    holdout_result = _summarize_result(run_variant_backtest(holdout, holdout_signals, profile=profile))
    first_pf = float(first_result.get("profit_factor", 0.0) or 0.0)
    holdout_pf = float(holdout_result.get("profit_factor", 0.0) or 0.0)
    return {
        "split_timestamp": pd.Timestamp(holdout.index[0]),
        "train_like": first_result,
        "holdout": holdout_result,
        "pf_retention": _round(holdout_pf / first_pf if first_pf > 0 else 0.0),
    }


def monte_carlo_trade_order(
    trades: pd.DataFrame,
    *,
    runs: int = 1000,
    seed: int = 42,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    if trades.empty or "pnl" not in trades.columns:
        return {"runs": 0, "error": "no trades"}
    pnl = trades["pnl"].astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    max_dds = []
    min_equities = []
    for _ in range(int(runs)):
        shuffled = rng.permutation(pnl)
        equity = initial_capital + np.cumsum(shuffled)
        curve = np.concatenate([[initial_capital], equity])
        peaks = np.maximum.accumulate(curve)
        dd = (peaks - curve) / np.maximum(peaks, 1e-9) * 100.0
        max_dds.append(float(dd.max()))
        min_equities.append(float(curve.min()))
    max_dds_arr = np.asarray(max_dds)
    min_equities_arr = np.asarray(min_equities)
    return {
        "runs": int(runs),
        "seed": int(seed),
        "trade_count": int(len(pnl)),
        "closed_trade_pnl_sum": _round(pnl.sum(), 2),
        "max_drawdown_p50": _round(np.percentile(max_dds_arr, 50), 2),
        "max_drawdown_p75": _round(np.percentile(max_dds_arr, 75), 2),
        "max_drawdown_p90": _round(np.percentile(max_dds_arr, 90), 2),
        "max_drawdown_p95": _round(np.percentile(max_dds_arr, 95), 2),
        "min_equity_p05": _round(np.percentile(min_equities_arr, 5), 2),
        "ruin_probability_dd_gt_25": _round(float((max_dds_arr > 25.0).mean()) * 100.0, 2),
        "ruin_probability_dd_gt_35": _round(float((max_dds_arr > 35.0).mean()) * 100.0, 2),
        "accounting_note": "Monte Carlo shuffles closed trade pnl rows; engine-level entry fees/funding are not replayed in this lightweight sequence test.",
    }


def classify_validation(full: dict[str, Any], stress: dict[str, Any], windows: list[dict[str, Any]], holdout: dict[str, Any], mc: dict[str, Any]) -> str:
    full_pf = float(full.get("profit_factor", 0.0) or 0.0)
    full_pnl = float(full.get("total_pnl_pct", 0.0) or 0.0)
    stress_pf = float(stress.get("profit_factor", 0.0) or 0.0)
    holdout_pf = float(holdout.get("holdout", {}).get("profit_factor", 0.0) or 0.0)
    positive_windows = sum(1 for row in windows if float(row.get("total_pnl_pct", 0.0) or 0.0) > 0)
    valid_windows = sum(1 for row in windows if row.get("status") == "OK")
    mc_dd95 = float(mc.get("max_drawdown_p95", 100.0) or 100.0)
    if full_pf >= 1.15 and full_pnl > 0 and stress_pf >= 1.0 and holdout_pf >= 1.0 and positive_windows >= max(3, valid_windows // 2) and mc_dd95 <= 30.0:
        return "VALIDATION_PASS_RESEARCH_ONLY"
    if full_pf >= 1.05 and stress_pf >= 1.0 and holdout_pf >= 0.95:
        return "VALIDATION_BORDERLINE"
    return "VALIDATION_FAIL"


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    variant: str = TARGET_VARIANT,
    profile: str = TARGET_PROFILE,
    windows: int = 6,
    mc_runs: int = 1000,
) -> dict[str, Any]:
    raw, signals = collect_target_signals(symbol, data_dir, variant=variant)
    full_result_raw = run_variant_backtest(raw, signals, profile=profile)
    full = _summarize_result(full_result_raw)
    stress = _summarize_result(run_variant_backtest(raw, signals, profile=profile, stress=True))
    window_rows = run_walk_forward_windows(raw, signals, windows=windows, profile=profile)
    holdout = run_holdout_split(raw, signals, profile=profile)
    trades = full_result_raw.get("trades", pd.DataFrame()) if isinstance(full_result_raw, dict) else pd.DataFrame()
    mc = monte_carlo_trade_order(trades, runs=mc_runs)
    return {
        "schema_version": "decision_stack_validation_lab_v1",
        "report": "SOL_DECISION_STACK_VALIDATION_LAB_V1",
        "generated_at_utc": utc_run_id("decision_stack_validation", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {"variant": variant, "profile": profile},
        "full_sample": full,
        "stress": stress,
        "walk_forward_windows": window_rows,
        "holdout_split": holdout,
        "monte_carlo": mc,
        "classification": classify_validation(full, stress, window_rows, holdout, mc),
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "target": report.get("target"),
        "classification": report.get("classification"),
        "full_pf": report.get("full_sample", {}).get("profit_factor"),
        "full_pnl_pct": report.get("full_sample", {}).get("total_pnl_pct"),
        "stress_pf": report.get("stress", {}).get("profit_factor"),
        "holdout_pf": report.get("holdout_split", {}).get("holdout", {}).get("profit_factor"),
        "mc_dd_p95": report.get("monte_carlo", {}).get("max_drawdown_p95"),
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = summarize_report(report)
    print(
        f"{report['report']} | {report['symbol']} | {summary['classification']} "
        f"fullPF={summary['full_pf']} stressPF={summary['stress_pf']} "
        f"holdoutPF={summary['holdout_pf']} mcDD95={summary['mc_dd_p95']}"
    )
    for row in report.get("walk_forward_windows", []):
        print(
            f"  W{row['window']}: trades={row.get('total_trades')} PF={row.get('profit_factor')} "
            f"PnL%={row.get('total_pnl_pct')} signals={row.get('signals')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate frozen decision-stack refinement variant")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--variant", default=TARGET_VARIANT)
    parser.add_argument("--profile", default=TARGET_PROFILE)
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--mc-runs", type=int, default=1000)
    parser.add_argument("--save", default="analysis/reports/decision_stack_validation_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, variant=args.variant, profile=args.profile, windows=args.windows, mc_runs=args.mc_runs)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("decision_stack_validation", args.symbol, "15m"),
            run_type="decision_stack_validation",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/decision_stack_validation_lab.py",
            params={"variant": args.variant, "profile": args.profile, "windows": args.windows, "mc_runs": args.mc_runs},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
