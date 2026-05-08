# -*- coding: utf-8 -*-
"""Validate frozen playbook rules without optimizing thresholds.

The lab pressure-tests validation-ready playbook seeds with full-period,
holdout, walk-forward, stress, range-in/out, short-only baseline, and overlap
checks. It does not promote strategies or write live configuration.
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
from analysis.hypothesis_lab import RESEARCH_RISK_PER_TRADE, summarize_result  # noqa: E402
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from analysis.task_indicator_lab import EXIT_PROFILES, TASK_SPECS, _load_references, build_task_indicator_frame, generate_task_signals  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


VALIDATION_RULES = [
    {
        "id": "breakout_short_weak_close",
        "playbook": "short_continuation_breakdown",
        "trigger": "breakout_structure_retest",
        "side": "SHORT",
        "conditions": [{"feature": "close_location_pct", "op": "<=", "value": 0.2454}],
    },
    {
        "id": "breakout_short_delta_band",
        "playbook": "short_continuation_breakdown",
        "trigger": "breakout_structure_retest",
        "side": "SHORT",
        "conditions": [{"feature": "delta_ratio", "op": "between", "low": -0.3054, "high": -0.1382}],
    },
    {
        "id": "breakout_short_weak_close_and_delta",
        "playbook": "short_continuation_breakdown",
        "trigger": "breakout_structure_retest",
        "side": "SHORT",
        "conditions": [
            {"feature": "close_location_pct", "op": "<=", "value": 0.2454},
            {"feature": "delta_ratio", "op": "between", "low": -0.3054, "high": -0.1382},
        ],
    },
    {
        "id": "trend_pullback_short_weak_close",
        "playbook": "short_continuation_breakdown",
        "trigger": "trend_pullback_reaction",
        "side": "SHORT",
        "conditions": [{"feature": "close_location_pct", "op": "<=", "value": 0.1922}],
    },
]

PASSING_PF = 1.20
KILL_PF = 1.10
MIN_VALIDATION_TRADES = 30


def _spec(name: str):
    return next(spec for spec in TASK_SPECS if spec.name == name)


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 999.0
    return _round(value)


def _condition_mask(features: pd.DataFrame, condition: dict[str, Any]) -> pd.Series:
    series = pd.to_numeric(features[condition["feature"]], errors="coerce")
    op = condition["op"]
    if op == "<=":
        return series <= float(condition["value"])
    if op == ">=":
        return series >= float(condition["value"])
    if op == "between":
        return series.between(float(condition["low"]), float(condition["high"]), inclusive="both")
    raise ValueError(f"Unsupported validation condition: {condition}")


def _rule_mask(features: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    mask = pd.Series(True, index=features.index)
    for condition in rule["conditions"]:
        mask &= _condition_mask(features, condition).fillna(False)
    return mask


def generate_rule_signals(features: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    """Generate frozen-rule signals from S5 task signals."""

    base = generate_task_signals(features, _spec(rule["trigger"]), stage="S5")
    signals = base.copy()
    signals.loc[signals != rule["side"]] = np.nan
    signals.loc[~_rule_mask(features, rule)] = np.nan
    return signals


def generate_short_baseline_signals(features: pd.DataFrame, trigger: str) -> pd.Series:
    signals = generate_task_signals(features, _spec(trigger), stage="S5")
    out = signals.copy()
    out.loc[out != "SHORT"] = np.nan
    return out


def generate_range_outside_signals(features: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    baseline = generate_short_baseline_signals(features, rule["trigger"])
    out = baseline.copy()
    out.loc[_rule_mask(features, rule)] = np.nan
    return out


def _signals_dict(signals: pd.Series) -> dict[Any, str]:
    return {ts: sig for ts, sig in signals.dropna().items() if isinstance(sig, str) and sig in {"LONG", "SHORT"}}


def run_backtest(df: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    signals_dict = _signals_dict(signals)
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


def _summary(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    return summarize_result(run_backtest(df, signals, exit_params, stress=stress), len(df), features)


def _validation_slice(index: pd.Index, holdout_ratio: float = 0.30) -> pd.Index:
    start = int(len(index) * (1.0 - holdout_ratio))
    return index[start:]


def _window_results(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any], windows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, window_index in enumerate(np.array_split(df.index, max(1, int(windows)))):
        window_df = df.loc[window_index]
        if window_df.empty:
            continue
        summary = _summary(window_df, features.loc[window_df.index], signals.loc[window_df.index], exit_params)
        rows.append({"window": idx + 1, "start": str(window_df.index[0]), "end": str(window_df.index[-1]), **summary})
    return rows


def _passes(summary: dict[str, Any]) -> bool:
    if "error" in summary:
        return False
    return (
        _numeric_pf(summary.get("profit_factor")) >= PASSING_PF
        and int(summary.get("total_trades", 0) or 0) >= MIN_VALIDATION_TRADES
        and float(summary.get("total_pnl_pct", 0.0) or 0.0) > 0
    )


def _kill(summary: dict[str, Any], windows: list[dict[str, Any]]) -> bool:
    if "error" in summary:
        return True
    positive_windows = sum(1 for item in windows if "error" not in item and float(item.get("total_pnl_pct", 0.0) or 0.0) > 0)
    return (
        _numeric_pf(summary.get("profit_factor")) < KILL_PF
        or int(summary.get("total_trades", 0) or 0) < MIN_VALIDATION_TRADES
        or positive_windows < max(1, int(np.ceil(len(windows) / 2)))
    )


def _classify(validation: dict[str, Any], stress: dict[str, Any], range_inside: dict[str, Any], range_outside: dict[str, Any], windows: list[dict[str, Any]]) -> str:
    if _passes(validation) and _numeric_pf(stress.get("profit_factor")) >= 1.0 and _numeric_pf(range_inside.get("profit_factor")) > _numeric_pf(range_outside.get("profit_factor")):
        return "VALIDATION_PASS"
    if _kill(validation, windows):
        return "VALIDATION_FAIL"
    return "RESEARCH_MORE"


def _rule_overlap(signals_by_rule: dict[str, pd.Series]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ids = list(signals_by_rule)
    for i, left_id in enumerate(ids):
        left = set(signals_by_rule[left_id].dropna().index)
        for right_id in ids[i + 1 :]:
            right = set(signals_by_rule[right_id].dropna().index)
            union = left | right
            intersection = left & right
            rows.append(
                {
                    "left": left_id,
                    "right": right_id,
                    "left_count": len(left),
                    "right_count": len(right),
                    "overlap": len(intersection),
                    "jaccard": _round(len(intersection) / len(union)) if union else 0.0,
                }
            )
    return rows


def _exit_candidate_results(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_candidates: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for profile in exit_candidates:
        summary = _summary(df, features, signals, EXIT_PROFILES[profile])
        rows.append({"exit_profile": profile, "summary": summary})
    return rows


def evaluate_rule(
    df: pd.DataFrame,
    features: pd.DataFrame,
    rule: dict[str, Any],
    *,
    exit_profile: str = "trend_runner",
    exit_candidates: list[str] | None = None,
    windows: int = 6,
    holdout_ratio: float = 0.30,
) -> dict[str, Any]:
    signals = generate_rule_signals(features, rule)
    baseline_signals = generate_short_baseline_signals(features, rule["trigger"])
    outside_signals = generate_range_outside_signals(features, rule)
    exit_params = EXIT_PROFILES[exit_profile]

    full = _summary(df, features, signals, exit_params)
    validation_index = _validation_slice(df.index, holdout_ratio)
    validation = _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], exit_params)
    baseline_validation = _summary(df.loc[validation_index], features.loc[validation_index], baseline_signals.loc[validation_index], exit_params)
    range_outside_validation = _summary(df.loc[validation_index], features.loc[validation_index], outside_signals.loc[validation_index], exit_params)
    stress_validation = _summary(df.loc[validation_index], features.loc[validation_index], signals.loc[validation_index], exit_params, stress=True)
    wf = _window_results(df, features, signals, exit_params, windows)
    decision = _classify(validation, stress_validation, validation, range_outside_validation, wf)

    return {
        "id": rule["id"],
        "playbook": rule["playbook"],
        "trigger": rule["trigger"],
        "side": rule["side"],
        "conditions": rule["conditions"],
        "exit_profile": exit_profile,
        "signals": {"total": int(signals.notna().sum()), "validation": int(signals.loc[validation_index].notna().sum())},
        "full": full,
        "validation": validation,
        "walk_forward": wf,
        "stress_validation": stress_validation,
        "short_only_baseline_validation": baseline_validation,
        "range_outside_validation": range_outside_validation,
        "exit_candidate_comparison": _exit_candidate_results(df, features, signals, exit_candidates or [exit_profile]),
        "decision": decision,
        "kill_reasons": _kill_reasons(validation, stress_validation, range_outside_validation, wf),
    }


def _kill_reasons(validation: dict[str, Any], stress: dict[str, Any], outside: dict[str, Any], windows: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    if "error" in validation:
        reasons.append(str(validation["error"]))
        return reasons
    if _numeric_pf(validation.get("profit_factor")) < KILL_PF:
        reasons.append("validation_pf_below_1_10")
    if int(validation.get("total_trades", 0) or 0) < MIN_VALIDATION_TRADES:
        reasons.append("validation_trade_count_below_30")
    if float(validation.get("total_pnl_pct", 0.0) or 0.0) <= 0:
        reasons.append("validation_pnl_not_positive")
    if _numeric_pf(stress.get("profit_factor")) < 1.0:
        reasons.append("stress_pf_below_1_0")
    if _numeric_pf(validation.get("profit_factor")) <= _numeric_pf(outside.get("profit_factor")):
        reasons.append("range_inside_not_better_than_outside")
    positive_windows = sum(1 for item in windows if "error" not in item and float(item.get("total_pnl_pct", 0.0) or 0.0) > 0)
    if positive_windows < max(1, int(np.ceil(len(windows) / 2))):
        reasons.append("walk_forward_majority_not_positive")
    return reasons


def _load_playbook(path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    if not report_path.exists():
        return {}
    return json.loads(report_path.read_text(encoding="utf-8"))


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
    playbook_report = _load_playbook(playbook_report_path)
    playbook = next((item for item in playbook_report.get("playbooks", []) if item.get("name") == "short_continuation_breakdown"), {})
    exit_candidates = list(playbook.get("exit_candidates", ["trend_runner", "fast_escape"]))
    primary_exit = "trend_runner" if "trend_runner" in exit_candidates else exit_candidates[0]

    rule_results = [
        evaluate_rule(df, features, rule, exit_profile=primary_exit, exit_candidates=exit_candidates, windows=windows, holdout_ratio=holdout_ratio)
        for rule in VALIDATION_RULES
    ]
    signals_by_rule = {rule["id"]: generate_rule_signals(features, rule) for rule in VALIDATION_RULES}
    decision_counts = {str(key): int(value) for key, value in pd.Series([item["decision"] for item in rule_results]).value_counts().to_dict().items()}
    ranking = sorted(
        rule_results,
        key=lambda item: (
            {"VALIDATION_PASS": 2, "RESEARCH_MORE": 1, "VALIDATION_FAIL": 0}.get(item["decision"], 0),
            _numeric_pf(item["validation"].get("profit_factor")),
            float(item["validation"].get("total_pnl_pct", -999.0) or -999.0),
        ),
        reverse=True,
    )
    return {
        "schema_version": "playbook_validation_lab_v1",
        "report": "SOL_PLAYBOOK_VALIDATION_LAB_V1",
        "generated_at_utc": utc_run_id("playbook_validation_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_playbook_report": str(playbook_report_path),
        "playbook": "short_continuation_breakdown",
        "params": {"windows": int(windows), "holdout_ratio": float(holdout_ratio), "primary_exit_profile": primary_exit, "exit_candidates": exit_candidates},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "validation_contract": {
            "pass": {"validation_pf_min": PASSING_PF, "validation_trades_min": MIN_VALIDATION_TRADES, "validation_pnl": "positive", "stress_pf_min": 1.0, "range_inside_gt_outside": True},
            "kill": {"validation_pf_below": KILL_PF, "validation_trades_below": MIN_VALIDATION_TRADES},
            "threshold_optimization": False,
        },
        "rule_results": rule_results,
        "overlap": _rule_overlap(signals_by_rule),
        "ranking": [item["id"] for item in ranking],
        "decision_counts": decision_counts,
    }


def summarize_validation_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "playbook": report.get("playbook"),
        "ranking": report.get("ranking"),
        "decision_counts": report.get("decision_counts"),
        "best_rule": report.get("ranking", [None])[0] if report.get("ranking") else None,
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | {report['playbook']} | decisions={report['decision_counts']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for rule_id in report["ranking"]:
        item = next(row for row in report["rule_results"] if row["id"] == rule_id)
        validation = item["validation"]
        if "error" in validation:
            print(f"  {rule_id}: {item['decision']} error={validation['error']} signals={item['signals']}")
            continue
        print(
            f"  {rule_id}: {item['decision']} trades={validation['total_trades']} "
            f"pf={validation['profit_factor']} pnl={validation['total_pnl_pct']:+.2f}% "
            f"dd={validation['max_drawdown']:.2f}% kill={item['kill_reasons']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate frozen playbook rules")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--playbook-report", default="analysis/playbook_synthesis_report.json")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--holdout-ratio", type=float, default=0.30)
    parser.add_argument("--save", default="analysis/playbook_validation_report.json")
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
            run_id=utc_run_id("playbook_validation_lab", args.symbol, "15m"),
            run_type="playbook_validation_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/playbook_validation_lab.py",
            params={"symbol": args.symbol.upper(), "windows": int(args.windows), "holdout_ratio": float(args.holdout_ratio)},
            result=summarize_validation_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
