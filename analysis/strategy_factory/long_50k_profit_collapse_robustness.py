# -*- coding: utf-8 -*-
"""Robustness audit for the segmented PROFIT_COLLAPSE exit overlay.

The 69k LONG alpha is immutable.  This report does not search for a new
signal; it asks whether the one potentially useful overlay repeats without
being carried by a single historical trade.  It records contribution
concentration, a small pre-registered threshold neighborhood, trigger
frequency, and expanding walk-forward calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_recovery_failure_research import _prepare_frame, _summary_for  # noqa: E402
from analysis.strategy_factory.long_50k_segmented_exit_advantage_research import (  # noqa: E402
    _apply_policy,
    _build_decisions,
    _comparison,
    _fit_model,
    _prepare_context_frame,
    _triggered_exits,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_profit_collapse_robustness_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
BASE_POLICY = {
    "name": "profit_collapse_advantage",
    "segment": "PROFIT_COLLAPSE",
    "min_age": 12,
    "stale_min": 8,
    "profit_mfe_min": 300.0,
    "giveback_min": 0.50,
    "min_predicted_advantage": 0.0,
}


def _periods(rows: list[dict[str, Any]]) -> dict[str, pd.Timestamp]:
    times = [pd.Timestamp(row["signal_time"]) for row in rows]
    return {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lock_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }


def _fit_train_models(base: list[dict[str, Any]], frames: dict[str, dict[str, Any]], *, cutoff: pd.Timestamp) -> dict[str, Any]:
    train_rows = [row for row in base if pd.Timestamp(row["signal_time"]) < cutoff]
    decisions = _build_decisions(train_rows, frames, stress=False)
    return {segment: _fit_model(decisions, segment) for segment in ("NO_EXPANSION", "FAILED_CONTINUATION", "PROFIT_COLLAPSE")}


def _apply_with_models(raw_rows: list[dict[str, Any]], frames: dict[str, dict[str, Any]], models: dict[str, Any], policy: dict[str, Any], *, stress: bool) -> list[dict[str, Any]]:
    return [_apply_policy(row, frames[str(row["symbol"])], policy, models, stress=stress) for row in raw_rows]


def _concentration(triggered: list[dict[str, Any]]) -> dict[str, Any]:
    values = sorted(((float(row["advantage_bps"]), row) for row in triggered), key=lambda pair: pair[0], reverse=True)
    advantages = np.asarray([value for value, _row in values], dtype=float)
    positive = advantages[advantages > 0.0]
    net = float(advantages.sum()) if len(advantages) else 0.0
    positive_sum = float(positive.sum()) if len(positive) else 0.0
    def without(indexes: set[int]) -> float:
        return float(sum(value for index, value in enumerate(advantages) if index not in indexes))
    top_rows = []
    for value, row in values[:3]:
        top_rows.append({"trade_key": row["trade_key"], "symbol": row["symbol"], "signal_time": row["signal_time"], "advantage_bps": value, "baseline_net_bps": row["baseline_net_bps"], "new_net_bps": row["new_net_bps"]})
    return {
        "trigger_count": int(len(values)),
        "positive_advantage_bps": positive_sum,
        "negative_advantage_bps": float(advantages[advantages < 0.0].sum()) if len(advantages[advantages < 0.0]) else 0.0,
        "net_exit_alpha_bps": net,
        "top1_share_of_positive_advantage_pct": float(max(0.0, advantages[0]) / positive_sum * 100.0) if len(advantages) and positive_sum > 0.0 else None,
        "top3_share_of_positive_advantage_pct": float(max(0.0, advantages[:3][advantages[:3] > 0.0].sum()) / positive_sum * 100.0) if len(advantages) and positive_sum > 0.0 else None,
        "net_alpha_without_top1_bps": without({0}) if len(advantages) else 0.0,
        "net_alpha_without_top3_bps": without(set(range(min(3, len(advantages))))) if len(advantages) else 0.0,
        "top_trades": top_rows,
    }


def _summary_result(name: str, policy: dict[str, Any], base: list[dict[str, Any]], stress_base: list[dict[str, Any]], candidate: list[dict[str, Any]], candidate_stress: list[dict[str, Any]], boundaries: dict[str, pd.Timestamp]) -> dict[str, Any]:
    summary = _summary_for(candidate, boundaries)
    summary["stress"] = _summary(candidate_stress)
    triggered = _triggered_exits(base, candidate)
    comparison = _comparison(base, candidate)
    # Keep the economic decomposition explicit.  ``loss_saved -
    # winner_sacrificed`` is intentionally narrower than the actual equity
    # delta because an overlay can also improve an already-winning trade.
    deltas = []
    base_by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in base}
    for row in candidate:
        key = (str(row["symbol"]), int(row["signal_index"]))
        if key not in base_by_key:
            continue
        delta = float(row.get("net_return_bps", 0.0)) - float(base_by_key[key].get("net_return_bps", 0.0))
        deltas.append((float(base_by_key[key].get("net_return_bps", 0.0)), delta))
    comparison["total_net_delta_bps"] = float(sum(delta for _baseline, delta in deltas))
    comparison["winner_improved_bps"] = float(sum(delta for baseline, delta in deltas if baseline > 0.0 and delta > 0.0))
    comparison["winner_improved_count"] = int(sum(baseline > 0.0 and delta > 0.0 for baseline, delta in deltas))
    comparison["loser_worsened_bps"] = float(sum(delta for baseline, delta in deltas if baseline < 0.0 and delta < 0.0))
    comparison["loser_worsened_count"] = int(sum(baseline < 0.0 and delta < 0.0 for baseline, delta in deltas))
    return {"name": name, "policy": policy, "summary": summary, "comparison_vs_69k": comparison, "triggered_exits": triggered, "concentration": _concentration(triggered)}


def _threshold_neighborhood(base: list[dict[str, Any]], stress_base: list[dict[str, Any]], raw_base: list[dict[str, Any]], raw_stress: list[dict[str, Any]], frames: dict[str, dict[str, Any]], models: dict[str, Any], boundaries: dict[str, pd.Timestamp]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for mfe in (250.0, 275.0, 300.0, 325.0, 350.0):
        for giveback in (0.40, 0.50, 0.60):
            policy = {**BASE_POLICY, "name": f"mfe_{int(mfe)}_giveback_{int(giveback * 100)}", "profit_mfe_min": mfe, "giveback_min": giveback}
            candidate = _apply_with_models(raw_base, frames, models, policy, stress=False)
            candidate_stress = _apply_with_models(raw_stress, frames, models, policy, stress=True)
            candidate, _ = apply_window(candidate, OVERLAY)
            candidate_stress, _ = apply_window(candidate_stress, OVERLAY)
            output.append(_summary_result(policy["name"], policy, base, stress_base, candidate, candidate_stress, boundaries))
    return output


def _walk_forward(base: list[dict[str, Any]], stress_base: list[dict[str, Any]], raw_base: list[dict[str, Any]], raw_stress: list[dict[str, Any]], frames: dict[str, dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    ordered = sorted(base, key=lambda row: str(row["signal_time"]))
    n = len(ordered)
    cuts = [int(n * fraction) for fraction in (0.40, 0.55, 0.70, 0.85, 1.00)]
    fold_records: list[dict[str, Any]] = []
    # Each raw trade belongs to exactly one test fold.  Keep keyed replacements
    # rather than concatenating a full copy per fold (which would duplicate all
    # out-of-fold rows and inflate the equity curve).
    candidate_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    candidate_stress_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for fold, (start, end) in enumerate(zip(cuts[:-1], cuts[1:]), start=1):
        test_start = pd.Timestamp(ordered[start]["signal_time"])
        test_end = pd.Timestamp(ordered[end - 1]["signal_time"]) + pd.Timedelta(microseconds=1)
        models = _fit_train_models(base, frames, cutoff=test_start)
        def in_test(row: dict[str, Any]) -> bool:
            stamp = pd.Timestamp(row["signal_time"])
            return test_start <= stamp < test_end
        fold_base = [row for row in base if in_test(row)]
        for row in raw_base:
            if in_test(row):
                key = (str(row["symbol"]), int(row["signal_index"]))
                candidate_by_key[key] = _apply_policy(row, frames[str(row["symbol"])], policy, models, stress=False)
        for row in raw_stress:
            if in_test(row):
                key = (str(row["symbol"]), int(row["signal_index"]))
                candidate_stress_by_key[key] = _apply_policy(row, frames[str(row["symbol"])], policy, models, stress=True)
        fold_records.append({"fold": fold, "train_end": test_start.isoformat(), "test_end": test_end.isoformat(), "train_trade_count": int(sum(pd.Timestamp(row["signal_time"]) < test_start for row in base)), "test_trade_count": len(fold_base), "model_fit": models["PROFIT_COLLAPSE"] is not None})
    combined = [candidate_by_key.get((str(row["symbol"]), int(row["signal_index"])), dict(row)) for row in raw_base]
    combined_stress = [candidate_stress_by_key.get((str(row["symbol"]), int(row["signal_index"])), dict(row)) for row in raw_stress]
    candidate, _ = apply_window(combined, OVERLAY)
    candidate_stress, _ = apply_window(combined_stress, OVERLAY)
    for record in fold_records:
        start = pd.Timestamp(record["train_end"])
        end = pd.Timestamp(record["test_end"])
        base_fold = [row for row in base if start <= pd.Timestamp(row["signal_time"]) < end]
        candidate_fold = [row for row in candidate if start <= pd.Timestamp(row["signal_time"]) < end]
        # The fold-level comparison is reported on the final overlay output.
        record["baseline"] = _summary(base_fold)
        record["candidate"] = _summary(candidate_fold)
        record["exit_alpha_bps"] = float(record["candidate"]["net_return_bps"] - record["baseline"]["net_return_bps"])
        record["trigger_count"] = int(sum(str(row.get("exit_reason", "")).startswith("SEGMENTED_EXIT_ADVANTAGE_") for row in candidate_fold))
    return {"policy": policy, "folds": fold_records, "combined": _summary(candidate), "combined_stress": _summary(candidate_stress), "triggered_exits": _triggered_exits(base, candidate), "concentration": _concentration(_triggered_exits(base, candidate))}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda row: str(row["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_context_frame(frame) for symbol, frame in raw_frames.items()}
    boundaries = _periods(base)
    train_rows = [row for row in base if pd.Timestamp(row["signal_time"]) < boundaries["tune_start"]]
    train_decisions = _build_decisions(train_rows, frames, stress=False)
    models = {segment: _fit_model(train_decisions, segment) for segment in ("NO_EXPANSION", "FAILED_CONTINUATION", "PROFIT_COLLAPSE")}
    candidate = _apply_with_models(raw_base, frames, models, BASE_POLICY, stress=False)
    candidate_stress = _apply_with_models(raw_stress, frames, models, BASE_POLICY, stress=True)
    candidate, _ = apply_window(candidate, OVERLAY)
    candidate_stress, _ = apply_window(candidate_stress, OVERLAY)
    base_result = _summary_result("profit_collapse_advantage", BASE_POLICY, base, stress_base, candidate, candidate_stress, boundaries)
    neighborhood = _threshold_neighborhood(base, stress_base, raw_base, raw_stress, frames, models, boundaries)
    wf = _walk_forward(base, stress_base, raw_base, raw_stress, frames, BASE_POLICY)
    report: dict[str, Any] = {
        "schema_version": "long_50k_profit_collapse_robustness_v1",
        "report": "LONG_50K_PROFIT_COLLAPSE_ROBUSTNESS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "overlay": OVERLAY.__dict__},
        "contract": {"core_alpha_frozen": True, "entry_frozen": True, "closed_candle_only": True, "next_open_exit": True, "exit_advantage": "next-open net exit minus fixed 69k baseline net", "models_fit_on_prior_data_only": True, "base_and_stress_separate": True},
        "reference_baseline": {"base": _summary(base), "stress": _summary(stress_base), "raw_input": len(raw_base), "accepted": len(base), "skipped": base_diag["skipped_trades"], "stress_skipped": stress_diag["skipped_trades"]},
        "primary_profit_collapse": base_result,
        "threshold_neighborhood": neighborhood,
        "walk_forward": wf,
        "decision": {"status": "RESEARCH_MORE", "rule": "Do not promote unless concentration is not single-trade dominated and every forward fold has non-negative exit alpha without lockbox/stress deterioration.", "core_69k_untouched": True},
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    primary = report["primary_profit_collapse"]
    summary = primary["summary"]
    comparison = primary["comparison_vs_69k"]
    print("profit_collapse", "triggers", primary["concentration"]["trigger_count"], "full", round(summary["full"]["net_return_bps"], 2), "lock", round(summary["lockbox"]["net_return_bps"], 2), "stress", round(summary["stress"]["net_return_bps"], 2), "saved", round(comparison["loss_saved_bps"], 2), "sacrificed", round(comparison["winner_sacrificed_bps"], 2), "alpha", round(comparison["exit_alpha_bps"], 2))
    print("top1_share_positive", primary["concentration"]["top1_share_of_positive_advantage_pct"], "without_top1", primary["concentration"]["net_alpha_without_top1_bps"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
