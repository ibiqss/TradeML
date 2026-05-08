# -*- coding: utf-8 -*-
"""Exit/risk harvest lab for the trend-pullback short weak-close family."""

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
from analysis.hypothesis_lab import BASELINE_EXIT_PARAMS, RESEARCH_RISK_PER_TRADE, summarize_result  # noqa: E402
from analysis.mtf_context_lab import apply_mtf_gate  # noqa: E402
from analysis.multi_timeframe_context import add_mtf_context  # noqa: E402
from analysis.playbook_validation_lab import VALIDATION_RULES, _validation_slice, generate_rule_signals  # noqa: E402
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from analysis.task_indicator_lab import EXIT_PROFILES, _load_references, build_task_indicator_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


TARGET_RULE_ID = "trend_pullback_short_weak_close"
TARGET_MODES = ("baseline_15m", "mtf_1h_soft", "mtf_4h_soft", "mtf_1h4h_alignment")
HORIZONS = (4, 8, 16, 32, 48)
MIN_VALIDATION_TRADES = 30


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _numeric(value: Any, default: float = 0.0) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return default
    return numeric if np.isfinite(numeric) else default


def _target_rule() -> dict[str, Any]:
    return next(rule for rule in VALIDATION_RULES if rule["id"] == TARGET_RULE_ID)


def collect_target_signals(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    """Collect only the target trend-pullback short family."""

    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    features = add_mtf_context(features, df)
    base = generate_rule_signals(features, _target_rule())
    signal_sets = {
        f"validation_rule::{TARGET_RULE_ID}": {
            "family": "validation_rule",
            "mode": "baseline_15m",
            "signals": base,
        }
    }
    for mode in TARGET_MODES:
        signal_sets[f"mtf::{TARGET_RULE_ID}::{mode}"] = {
            "family": "mtf",
            "mode": mode,
            "signals": apply_mtf_gate(base, features, mode),
        }
    return {"df": df, "features": features, "signal_sets": signal_sets}


def build_exit_profiles() -> dict[str, dict[str, Any]]:
    """Return fixed exit profiles for harvest testing."""

    trend_runner = dict(EXIT_PROFILES["trend_runner"])
    fast_escape = dict(EXIT_PROFILES["fast_escape"])
    base = dict(BASELINE_EXIT_PARAMS)
    return {
        "baseline_trend_runner": trend_runner,
        "fixed_4bar": {**base, "hard_stop_loss_atr": 3.0, "tp_atr_mult": 99.0, "max_bars": 4},
        "fixed_8bar": {**base, "hard_stop_loss_atr": 3.0, "tp_atr_mult": 99.0, "max_bars": 8},
        "fixed_16bar": {**base, "hard_stop_loss_atr": 3.0, "tp_atr_mult": 99.0, "max_bars": 16},
        "fast_tp_tight_sl": {**base, "hard_stop_loss_atr": 1.8, "tp_atr_mult": 2.0, "max_bars": 16},
        "fast_escape": fast_escape,
        "trail_after_1atr": {**base, "hard_stop_loss_atr": 2.6, "tp_atr_mult": 5.0, "trailing_activation_atr": 1.0, "trailing_step_atr": 0.8, "max_bars": 32},
        "partial_then_trail": {
            **base,
            "hard_stop_loss_atr": 2.6,
            "tp_atr_mult": 5.0,
            "trailing_activation_atr": 1.2,
            "trailing_step_atr": 0.8,
            "partial_close_pct": 1.2,
            "partial_size": 0.5,
            "max_bars": 32,
        },
        "stale_if_no_mfe": {**base, "hard_stop_loss_atr": 2.6, "tp_atr_mult": 4.0, "stale_timeout_bars": 6, "stale_min_profit": 0.0015, "max_bars": 24},
        "wide_sl_fast_time": {**base, "hard_stop_loss_atr": 3.6, "tp_atr_mult": 99.0, "max_bars": 12},
    }


def _event_rows(df: pd.DataFrame, signals: pd.Series, horizons: tuple[int, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    idx = df.index
    locs = idx.get_indexer(signals.dropna().index)
    active = list(signals.dropna().items())
    max_horizon = max(horizons)
    for (ts, side), loc in zip(active, locs):
        if side not in {"LONG", "SHORT"} or loc < 0:
            continue
        entry_loc = loc + 1
        if entry_loc + max_horizon >= len(df):
            continue
        entry_price = float(df["open"].iloc[entry_loc])
        if entry_price <= 0:
            continue
        row: dict[str, Any] = {"signal_time": ts, "entry_time": idx[entry_loc], "side": side}
        first_favorable = None
        first_adverse = None
        for step in range(0, max_horizon + 1):
            bar = df.iloc[entry_loc + step]
            if side == "LONG":
                favorable = (float(bar["high"]) / entry_price - 1.0) * 10000.0
                adverse = (1.0 - float(bar["low"]) / entry_price) * 10000.0
            else:
                favorable = (1.0 - float(bar["low"]) / entry_price) * 10000.0
                adverse = (float(bar["high"]) / entry_price - 1.0) * 10000.0
            if first_favorable is None and favorable > 0:
                first_favorable = step
            if first_adverse is None and adverse > 0:
                first_adverse = step
        for horizon in horizons:
            segment = df.iloc[entry_loc : entry_loc + int(horizon) + 1]
            if side == "LONG":
                mfe = (float(segment["high"].max()) / entry_price - 1.0) * 10000.0
                mae = (1.0 - float(segment["low"].min()) / entry_price) * 10000.0
            else:
                mfe = (1.0 - float(segment["low"].min()) / entry_price) * 10000.0
                mae = (float(segment["high"].max()) / entry_price - 1.0) * 10000.0
            row[f"mfe_bps_{horizon}"] = _round(max(0.0, mfe))
            row[f"mae_bps_{horizon}"] = _round(max(0.0, mae))
        row["first_favorable_bar"] = first_favorable
        row["first_adverse_bar"] = first_adverse
        row["favorable_before_adverse"] = bool(first_favorable is not None and (first_adverse is None or first_favorable <= first_adverse))
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_mfe_timing(df: pd.DataFrame, signals: pd.Series, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    events = _event_rows(df, signals, tuple(horizons))
    if events.empty:
        return {"sample": 0, "horizons": {}, "first_favorable_median_bar": None, "favorable_before_adverse_rate": 0.0}
    horizon_summary = {}
    for horizon in horizons:
        mfe = pd.to_numeric(events[f"mfe_bps_{horizon}"], errors="coerce")
        mae = pd.to_numeric(events[f"mae_bps_{horizon}"], errors="coerce")
        horizon_summary[str(horizon)] = {
            "avg_mfe_bps": _round(mfe.mean()),
            "avg_mae_bps": _round(mae.mean()),
            "mfe_mae_ratio": _round(float(mfe.mean() / mae.mean())) if float(mae.mean() or 0.0) > 0 else 999.0,
            "mfe_gt_mae_rate": _round(float((mfe > mae).mean() * 100.0)),
        }
    return {
        "sample": int(len(events)),
        "horizons": horizon_summary,
        "first_favorable_median_bar": _round(pd.to_numeric(events["first_favorable_bar"], errors="coerce").median()),
        "first_adverse_median_bar": _round(pd.to_numeric(events["first_adverse_bar"], errors="coerce").median()),
        "favorable_before_adverse_rate": _round(float(events["favorable_before_adverse"].mean() * 100.0)),
    }


def _run_backtest(df: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    signals_dict = {ts: sig for ts, sig in signals.dropna().items() if isinstance(sig, str) and sig in {"LONG", "SHORT"}}
    if len(signals_dict) < 3:
        return {"error": "not_enough_signals", "signal_count": len(signals_dict)}
    bt = build_pipeline_backtest(exit_params, stress=stress, risk_per_trade=RESEARCH_RISK_PER_TRADE)
    bt._external_signals = signals_dict
    result = bt.run(df)
    if result is None:
        return {"error": "backtest_none", "signal_count": len(signals_dict)}
    if isinstance(result, dict) and "error" in result:
        return {"error": result["error"], "signal_count": len(signals_dict)}
    return result


def _summary(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, params: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    summary = summarize_result(_run_backtest(df, signals, params, stress=stress), len(df), features)
    if "trades" in summary:
        summary = {k: v for k, v in summary.items() if k != "trades"}
    return summary


def _window_results(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, params: dict[str, Any], windows: int) -> list[dict[str, Any]]:
    rows = []
    for idx, window_index in enumerate(np.array_split(df.index, max(1, int(windows)))):
        window_df = df.loc[window_index]
        if window_df.empty:
            continue
        rows.append({"window": idx + 1, "start": str(window_df.index[0]), "end": str(window_df.index[-1]), **_summary(window_df, features.loc[window_df.index], signals.loc[window_df.index], params)})
    return rows


def _positive_windows(windows: list[dict[str, Any]]) -> int:
    return sum(1 for item in windows if "error" not in item and _numeric(item.get("total_pnl_pct")) > 0)


def _reason_count(summary: dict[str, Any], reason: str) -> int:
    counts = summary.get("reason_counts", {})
    return int(counts.get(reason, 0) or 0) if isinstance(counts, dict) else 0


def classify_exit_result(result: dict[str, Any], baseline: dict[str, Any]) -> str:
    validation = result.get("validation", {})
    stress = result.get("stress_validation", {})
    base_validation = baseline.get("validation", {})
    trades = int(validation.get("total_trades", 0) or 0)
    if "error" in validation or trades < MIN_VALIDATION_TRADES:
        return "REJECT_ENTRY_FAMILY"
    pf = _numeric(validation.get("profit_factor"))
    pnl = _numeric(validation.get("total_pnl_pct"))
    base_pf = _numeric(base_validation.get("profit_factor"))
    base_pnl = _numeric(base_validation.get("total_pnl_pct"))
    stress_pf = _numeric(stress.get("profit_factor"))
    improved = pf > base_pf and pnl > base_pnl
    if pf >= 1.05 and pnl > 0 and stress_pf >= 1.0 and improved:
        return "EXIT_CAN_HARVEST"
    profile = str(result.get("profile", ""))
    if profile in {"fixed_4bar", "fixed_8bar", "fixed_16bar", "wide_sl_fast_time"} and improved:
        return "TIME_DECAY_PROBLEM"
    if profile in {"partial_then_trail", "trail_after_1atr"} and improved:
        return "NEEDS_PARTIAL_OR_TRAIL"
    total = max(int(validation.get("total_trades", 0) or 0), 1)
    if (_reason_count(validation, "SL") + _reason_count(validation, "TS")) / total >= 0.45 and result.get("mfe_timing", {}).get("horizons", {}).get("16", {}).get("mfe_mae_ratio", 0) > 1.1:
        return "STOP_GEOMETRY_PROBLEM"
    if pnl <= 0:
        return "ENTRY_ONLY_NOT_TRADABLE"
    return "REJECT_ENTRY_FAMILY"


def evaluate_exit_profiles(
    df: pd.DataFrame,
    features: pd.DataFrame,
    signal_sets: dict[str, dict[str, Any]],
    profiles: dict[str, dict[str, Any]],
    windows: int = 6,
    holdout_ratio: float = 0.30,
) -> dict[str, Any]:
    validation_index = _validation_slice(df.index, holdout_ratio)
    results = []
    for signal_name, payload in signal_sets.items():
        signals = payload["signals"]
        mfe_timing = analyze_mfe_timing(df, signals)
        base_params = profiles["baseline_trend_runner"]
        baseline = {
            "profile": "baseline_trend_runner",
            "validation": _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], base_params),
            "stress_validation": _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], base_params, stress=True),
        }
        profile_results = []
        for profile_name, params in profiles.items():
            validation = _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], params)
            stress = _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], params, stress=True)
            item = {
                "profile": profile_name,
                "signals": {"total": int(signals.notna().sum()), "validation": int(signals.loc[validation_index].notna().sum())},
                "mfe_timing": mfe_timing,
                "validation": validation,
                "stress_validation": stress,
                "walk_forward": [],
                "positive_windows": 0,
            }
            item["decision"] = "BASELINE" if profile_name == "baseline_trend_runner" else classify_exit_result(item, baseline)
            if item["decision"] in {"BASELINE", "EXIT_CAN_HARVEST", "NEEDS_PARTIAL_OR_TRAIL", "TIME_DECAY_PROBLEM"}:
                wf = _window_results(df, features, signals, params, windows)
                item["walk_forward"] = wf
                item["positive_windows"] = _positive_windows(wf)
            profile_results.append(item)
        best = sorted(
            profile_results,
            key=lambda row: (
                {"EXIT_CAN_HARVEST": 4, "NEEDS_PARTIAL_OR_TRAIL": 3, "TIME_DECAY_PROBLEM": 2, "STOP_GEOMETRY_PROBLEM": 1, "BASELINE": 0, "ENTRY_ONLY_NOT_TRADABLE": -1, "REJECT_ENTRY_FAMILY": -2}.get(row["decision"], -2),
                _numeric(row["validation"].get("profit_factor")),
                _numeric(row["validation"].get("total_pnl_pct")),
            ),
            reverse=True,
        )[0]
        results.append({"signal_family": signal_name, "mode": payload.get("mode"), "profile_results": profile_results, "best_profile": best["profile"], "best_decision": best["decision"]})
    return {"signal_results": results}


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical", windows: int = 6) -> dict[str, Any]:
    collected = collect_target_signals(symbol, data_dir)
    profiles = build_exit_profiles()
    evaluated = evaluate_exit_profiles(collected["df"], collected["features"], collected["signal_sets"], profiles, windows=windows)
    decisions = [item["best_decision"] for item in evaluated["signal_results"]]
    return {
        "schema_version": "exit_harvest_lab_v1",
        "report": "SOL_EXIT_HARVEST_LAB_V1",
        "generated_at_utc": utc_run_id("exit_harvest_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_rule": TARGET_RULE_ID,
        "params": {"windows": int(windows), "profiles": list(profiles)},
        "data": {"start": str(collected["df"].index[0]), "end": str(collected["df"].index[-1]), "bars": int(len(collected["df"]))},
        "signal_results": evaluated["signal_results"],
        "decision_counts": {str(k): int(v) for k, v in pd.Series(decisions).value_counts().to_dict().items()},
        "ranking": [item["signal_family"] for item in sorted(evaluated["signal_results"], key=lambda row: row["best_decision"], reverse=True)],
    }


def summarize_exit_harvest_report(report: dict[str, Any]) -> dict[str, Any]:
    return {"report": report.get("report"), "target_rule": report.get("target_rule"), "decision_counts": report.get("decision_counts"), "ranking": report.get("ranking")}


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | target={report['target_rule']} | decisions={report['decision_counts']}")
    for item in report["signal_results"]:
        best = next(row for row in item["profile_results"] if row["profile"] == item["best_profile"])
        validation = best["validation"]
        print(
            f"  {item['signal_family']}: best={item['best_profile']} decision={item['best_decision']} "
            f"trades={validation.get('total_trades', validation.get('signal_count'))} "
            f"pf={validation.get('profit_factor', validation.get('error'))} pnl={validation.get('total_pnl_pct')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL exit/risk harvest lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default="analysis/exit_harvest_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, windows=args.windows)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("exit_harvest_lab", args.symbol, "15m"),
            run_type="exit_harvest_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/exit_harvest_lab.py",
            params={"symbol": args.symbol.upper(), "windows": int(args.windows)},
            result=summarize_exit_harvest_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
