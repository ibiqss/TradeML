# -*- coding: utf-8 -*-
"""Research-only continuation-value exits on the fixed 69k LONG alpha.

This is the second, less binary pass after the recovery-classifier probe.  The
alpha, entry and event stream remain fixed.  A small ridge model estimates the
next 12-bar return from the closed-candle state.  A position is cut only when
the estimated continuation value is sufficiently negative; a profitable
position is protected only when the same value is negative *and* the path has
meaningfully given back its peak.  At the vertical barrier a positive value can
authorize a longer horizon.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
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
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_recovery_failure_research import (  # noqa: E402
    FEATURES,
    _build_states,
    _comparison,
    _prepare_frame,
    _set_exit,
    _state_at,
    _summary_for,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_continuation_value_research_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
FORWARD_BARS = 12


@dataclass
class ReturnModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def predict(self, state: dict[str, Any]) -> float:
        values = np.asarray([float(state.get(key, np.nan)) for key in FEATURES], dtype=float)
        values = np.where(np.isfinite(values), values, self.mean)
        z = (values - self.mean) / self.scale
        return float(np.r_[1.0, z] @ self.weights)


def _future_return(frame: dict[str, Any], row: dict[str, Any], current: int, deadline: int) -> float:
    close = frame["close"]
    end = current + FORWARD_BARS
    if end > int(deadline) or end >= len(close) or not math.isfinite(close[current]) or not math.isfinite(close[end]) or close[current] == 0:
        return float("nan")
    return float((close[end] / close[current] - 1.0) * 10000.0)


def _fit_model(states: list[dict[str, Any]]) -> ReturnModel | None:
    usable = [state for state in states if math.isfinite(float(state.get("forward_return_bps", np.nan)))]
    if len(usable) < 50:
        return None
    x = np.asarray([[float(state.get(key, np.nan)) for key in FEATURES] for state in usable], dtype=float)
    med = np.nanmedian(x, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isfinite(x), x, med)
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = (x - mean) / scale
    y = np.asarray([float(state["forward_return_bps"]) for state in usable], dtype=float)
    design = np.c_[np.ones(len(z)), z]
    # Fixed ridge penalty; no hyperparameter search is performed here.
    penalty = 10.0
    gram = design.T @ design
    gram[1:, 1:] += penalty * np.eye(design.shape[1] - 1)
    try:
        weights = np.linalg.solve(gram, design.T @ y)
    except np.linalg.LinAlgError:
        return None
    return ReturnModel(mean=mean, scale=scale, weights=weights)


def _states_with_targets(rows: list[dict[str, Any]], frames: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    states = _build_states(rows, frames, include_labels=False)
    by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in rows}
    output: list[dict[str, Any]] = []
    for state in states:
        row = by_key[(str(state["symbol"]), int(state["signal_index"]))]
        frame = frames[str(row["symbol"])]
        current = int(row["entry_index"]) + int(state["age"]) - 1
        state["forward_return_bps"] = _future_return(frame, row, current, int(row["exit_index"]))
        output.append(state)
    return output


def _apply_policy(row: dict[str, Any], frame: dict[str, Any], model: ReturnModel | None, policy: dict[str, Any], *, stress: bool) -> dict[str, Any]:
    updated = dict(row)
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    entry = float(row["entry_price"])
    close = frame["close"]
    high = frame["high"]
    if model is None or deadline <= entry_index or not math.isfinite(entry) or entry <= 0:
        return updated
    peak = 0.0
    stale = 0
    for current in range(entry_index, deadline + 1):
        high_ret = (high[current] / entry - 1.0) * 10000.0 if math.isfinite(high[current]) else np.nan
        if math.isfinite(high_ret) and high_ret > peak:
            peak = high_ret
            stale = 0
        else:
            stale += 1
        age = current - entry_index + 1
        state = _state_at(frame, row, current)
        value = model.predict(state)
        current_ret = (close[current] / entry - 1.0) * 10000.0 if math.isfinite(close[current]) else np.nan

        if age >= int(policy.get("fail_arm_age", 12)) and current_ret < 0.0 and value <= float(policy.get("fail_value_max", -99999.0)):
            if float(state.get("bars_underwater", 0.0)) >= float(policy.get("min_underwater", 0.0)):
                return _set_exit(row, frame, current + 1, "CAUSAL_NEGATIVE_CONTINUATION", stress=stress)

        if policy.get("profit_protection") and age >= int(policy.get("profit_arm_age", 12)) and peak >= float(policy["profit_mfe_min"]) and stale >= int(policy["profit_stale_min"]):
            giveback = 1.0 - (max(current_ret, 0.0) / peak) if peak > 0 else 0.0
            if giveback >= float(policy["profit_giveback"]) and value <= float(policy["profit_value_max"]):
                return _set_exit(row, frame, current + 1, "CAUSAL_VALUE_PROFIT_PROTECTION", stress=stress)

    # Re-evaluate at the closed vertical barrier.  Only a 48-bar event may be
    # extended; existing 96-bar events remain untouched.
    if policy.get("extend_horizon") and int(row.get("bars_held", 0)) <= 48:
        state = _state_at(frame, row, deadline)
        value = model.predict(state)
        current_ret = (close[deadline] / entry - 1.0) * 10000.0 if math.isfinite(close[deadline]) else np.nan
        if current_ret > 0.0 and value >= float(policy["extend_value_min"]) and float(state.get("bars_since_high", 99.0)) <= float(policy["extend_stale_max"]):
            extension_deadline = deadline + int(policy.get("extend_extra_bars", 48))
            if extension_deadline < len(close):
                return _set_exit(row, frame, extension_deadline, "CAUSAL_CONTINUATION_EXTENSION", stress=stress)
    return updated


def _age_diagnostics(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    frame = pd.DataFrame(states)
    if frame.empty:
        return output
    for age, group in frame.groupby("age"):
        values = pd.to_numeric(group["forward_return_bps"], errors="coerce").dropna()
        if values.empty:
            continue
        output.append({"age": int(age), "states": int(len(values)), "mean_forward_bps": float(values.mean()), "median_forward_bps": float(values.median()), "positive_pct": float((values > 0).mean() * 100.0), "underwater_states": int((pd.to_numeric(group["close_ret_bps"], errors="coerce") < 0).sum())})
    return output


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_frame(frame) for symbol, frame in raw_frames.items()}
    times = [pd.Timestamp(row["signal_time"]) for row in base]
    boundaries = {"tune_start": times[max(1, int(len(times) * 0.60))], "lock_start": times[max(2, int(len(times) * 0.80))], "recent_start": max(times) - pd.Timedelta(days=120)}
    train_rows = [row for row in base if pd.Timestamp(row["signal_time"]) < boundaries["tune_start"]]
    train_states = _states_with_targets(train_rows, frames)
    all_states = _states_with_targets(base, frames)
    model = _fit_model(train_states)
    policies = [
        {"name": "baseline_69k"},
        {"name": "negative_ev_m40", "fail_arm_age": 12, "fail_value_max": -40.0, "min_underwater": 4.0},
        {"name": "negative_ev_m80", "fail_arm_age": 12, "fail_value_max": -80.0, "min_underwater": 4.0},
        {"name": "negative_ev_m120", "fail_arm_age": 12, "fail_value_max": -120.0, "min_underwater": 4.0},
        {"name": "profit_value_protect", "profit_protection": True, "profit_arm_age": 12, "profit_mfe_min": 300.0, "profit_stale_min": 8, "profit_giveback": 0.50, "profit_value_max": -50.0},
        {"name": "negative_ev_m80_plus_profit", "fail_arm_age": 12, "fail_value_max": -80.0, "min_underwater": 4.0, "profit_protection": True, "profit_arm_age": 12, "profit_mfe_min": 300.0, "profit_stale_min": 8, "profit_giveback": 0.50, "profit_value_max": -50.0},
        {"name": "continuation_value_router", "fail_arm_age": 12, "fail_value_max": -80.0, "min_underwater": 4.0, "profit_protection": True, "profit_arm_age": 12, "profit_mfe_min": 300.0, "profit_stale_min": 8, "profit_giveback": 0.50, "profit_value_max": -50.0, "extend_horizon": True, "extend_value_min": 40.0, "extend_stale_max": 8.0, "extend_extra_bars": 48},
    ]
    results: list[dict[str, Any]] = []
    for policy in policies:
        if policy["name"] == "baseline_69k":
            candidate, candidate_stress = base, stress_base
        else:
            changed = [_apply_policy(row, frames[str(row["symbol"])], model, policy, stress=False) for row in raw_base]
            changed_stress = [_apply_policy(row, frames[str(row["symbol"])], model, policy, stress=True) for row in raw_stress]
            candidate, _ = apply_window(changed, OVERLAY)
            candidate_stress, _ = apply_window(changed_stress, OVERLAY)
        summary = _summary_for(candidate, boundaries)
        summary["stress"] = _summary(candidate_stress)
        results.append({"name": policy["name"], "policy": policy, "summary": summary, "comparison_vs_69k": _comparison(base, candidate), "exit_counts": {"negative_continuation": int(sum(r.get("exit_reason") == "CAUSAL_NEGATIVE_CONTINUATION" for r in candidate)), "profit_protection": int(sum(r.get("exit_reason") == "CAUSAL_VALUE_PROFIT_PROTECTION" for r in candidate)), "extension": int(sum(r.get("exit_reason") == "CAUSAL_CONTINUATION_EXTENSION" for r in candidate)), "max_time": int(sum(r.get("exit_reason") == "MAX_TIME" for r in candidate))}})
    report = {
        "schema_version": "long_50k_continuation_value_research_v1",
        "report": "LONG_50K_CONTINUATION_VALUE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "reference_report": "analysis/reports/long_50k_overfit_audit_730d_20260829.json"},
        "reference_baseline": {"overlay": OVERLAY.__dict__, "base": _summary(base), "stress": _summary(stress_base), "diagnostics": {"raw_input": len(raw_base), "accepted": len(base), "skipped": base_diag["skipped_trades"], "stress_skipped": stress_diag["skipped_trades"]}},
        "contract": {"entry_unchanged": True, "closed_candle_only": True, "fill": "next open", "forward_target": "next 12-bar close return", "split": "60% train / 20% tune / 20% untouched lockbox", "overlay_recomputed_after_exit": True, "ridge_penalty": 10.0},
        "model": {"name": "ridge continuation-value model", "train_states": len(train_states), "all_states": len(all_states), "features": list(FEATURES), "age_diagnostics": _age_diagnostics(all_states)},
        "results": results,
        "interpretation": "Continuation value is a research layer, not a promotion. It is acceptable only when the untouched lockbox and stress ledger improve without a large winner sacrifice. The 69k alpha and entry remain the reference.",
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
    for item in report["results"]:
        s, c = item["summary"], item["comparison_vs_69k"]
        print(item["name"], "full", round(s["full"]["net_return_bps"], 2), "tune", round(s["tune"]["net_return_bps"], 2), "lock", round(s["lockbox"]["net_return_bps"], 2), "stress", round(s["stress"]["net_return_bps"], 2), "saved", round(c["loss_saved_bps"], 2), "sacrificed", round(c["winner_sacrificed_bps"], 2), "exits", item["exit_counts"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
