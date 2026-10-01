# -*- coding: utf-8 -*-
"""Segmented exit-advantage research for the fixed 69k LONG alpha.

This is the corrective pass after the generic invalidation screens.  The
alpha, entry, overlay and 69k baseline are immutable.  We do not ask one
classifier whether a trade is ``good`` or ``bad``.  Instead, every causal
decision point is labelled with the advantage of exiting at the next open
versus keeping the reference trade to its original exit:

    exit_advantage = net_return_if_exit_next_open - baseline_net_return

The research model is segmented by *current* MFE (known at the decision bar):

* ``NO_EXPANSION``: MFE < 100 bps; no loss exit is allowed.
* ``FAILED_CONTINUATION``: MFE >= 100 bps but not a large winner; stale-high
  and structural deterioration can trigger an exit.
* ``PROFIT_COLLAPSE``: MFE >= 300 bps; giveback plus deterioration can protect
  profits.

Future path fields are used only as labels in the train/tune/lockbox research
split.  They are never used as a live feature or as a promotion decision.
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
from analysis.strategy_factory.long_50k_recovery_failure_research import _prepare_frame, _set_exit, _state_at, _summary_for  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_segmented_exit_advantage_research_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
FEATURES = (
    "current_pnl_bps",
    "mfe_bps",
    "mae_bps",
    "bars_since_high",
    "bars_underwater",
    "momentum3_bps",
    "momentum6_bps",
    "momentum12_bps",
    "flow_mean6",
    "flow_last",
    "delta_mean6",
    "oi6",
    "oi24",
    "funding_z",
    "atr_rank",
    "range",
    "close_location",
    "shock_ratio",
    "compression",
    "peer_return24",
    "relative_strength24",
    "ema24_gap_bps",
    "range_position48",
)


@dataclass
class AdvantageModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def predict(self, state: dict[str, Any]) -> float:
        values = np.asarray([float(state.get(key, np.nan)) for key in FEATURES], dtype=float)
        values = np.where(np.isfinite(values), values, self.mean)
        z = (values - self.mean) / self.scale
        return float(np.r_[1.0, z] @ self.weights)


def _finite(frame: dict[str, Any], name: str, index: int) -> float | None:
    values = frame.get(name)
    if values is None or index < 0 or index >= len(values):
        return None
    try:
        value = float(values[index])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _prepare_context_frame(frame: pd.DataFrame) -> dict[str, Any]:
    prepared = _prepare_frame(frame)
    for name in ("peer_basket_return_24", "relative_strength_24", "range_position48", "low48_prev", "close_location", "ema24"):
        if name in frame.columns:
            prepared[name] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce")
    ema = pd.to_numeric(frame.get("ema24", pd.Series(np.nan, index=frame.index)), errors="coerce")
    prepared["ema24_gap_bps"] = ((close / ema) - 1.0).mul(10000.0).to_numpy(dtype=float)
    return prepared


def _decision_state(row: dict[str, Any], frame: dict[str, Any], current: int) -> dict[str, Any]:
    state = _state_at(frame, row, current)
    state["current_pnl_bps"] = state.get("close_ret_bps")
    state["peer_return24"] = _finite(frame, "peer_basket_return_24", current)
    state["relative_strength24"] = _finite(frame, "relative_strength_24", current)
    state["ema24_gap_bps"] = _finite(frame, "ema24_gap_bps", current)
    state["range_position48"] = _finite(frame, "range_position48", current)
    return state


def _segment(state: dict[str, Any]) -> str:
    mfe = float(state.get("mfe_bps", np.nan))
    if not math.isfinite(mfe) or mfe < 100.0:
        return "NO_EXPANSION"
    if mfe < 300.0:
        return "FAILED_CONTINUATION"
    return "PROFIT_COLLAPSE"


def _exit_net(row: dict[str, Any], frame: dict[str, Any], current: int, *, stress: bool) -> float | None:
    """Return next-open net return if the position is exited after current."""

    next_index = current + 1
    if next_index >= len(frame["open"]):
        return None
    entry = float(row["entry_price"])
    exit_price = float(frame["open"][next_index])
    if not (math.isfinite(entry) and entry > 0.0 and math.isfinite(exit_price)):
        return None
    gross = (exit_price / entry - 1.0) * 10000.0
    fees = float(row.get("fees_bps", 0.0))
    slippage = float(row.get("slippage_bps", 0.0))
    stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
    return float(gross - fees - slippage - stress_bps)


def _build_decisions(rows: list[dict[str, Any]], frames: dict[str, dict[str, Any]], *, stress: bool) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for row in rows:
        frame = frames[str(row["symbol"])]
        entry = int(row["entry_index"])
        deadline = int(row["exit_index"])
        baseline = float(row.get("net_return_bps", 0.0))
        # Ages are pre-registered checkpoints.  A live implementation could
        # evaluate every bar after 6, but keeping these checkpoints fixed
        # prevents a hidden threshold search in this diagnostic run.
        for age in (6, 12, 18, 24, 36):
            current = entry + age - 1
            if current >= deadline or current + 1 >= len(frame["open"]):
                continue
            state = _decision_state(row, frame, current)
            exit_now = _exit_net(row, frame, current, stress=stress)
            if exit_now is None:
                continue
            state.update({
                "trade_key": f"{row['symbol']}:{int(row['signal_index'])}",
                "symbol": str(row["symbol"]),
                "signal_time": str(row["signal_time"]),
                "age": age,
                "baseline_net_bps": baseline,
                "exit_now_net_bps": exit_now,
                "exit_advantage_bps": float(exit_now - baseline),
                "segment": _segment(state),
                "baseline_label": "WIN" if baseline > 0.0 else "LOSS",
            })
            decisions.append(state)
    return decisions


def _fit_model(decisions: list[dict[str, Any]], segment: str) -> AdvantageModel | None:
    usable = [d for d in decisions if d.get("segment") == segment and math.isfinite(float(d.get("exit_advantage_bps", np.nan)))]
    if len(usable) < 40 or len({str(d.get("baseline_label")) for d in usable}) < 2:
        return None
    x = np.asarray([[float(d.get(key, np.nan)) for key in FEATURES] for d in usable], dtype=float)
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    x = np.where(np.isfinite(x), x, median)
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = (x - mean) / scale
    y = np.asarray([float(d["exit_advantage_bps"]) for d in usable], dtype=float)
    design = np.c_[np.ones(len(z)), z]
    penalty = 10.0
    gram = design.T @ design
    gram[1:, 1:] += penalty * np.eye(design.shape[1] - 1)
    try:
        weights = np.linalg.solve(gram, design.T @ y)
    except np.linalg.LinAlgError:
        return None
    return AdvantageModel(mean=mean, scale=scale, weights=weights)


def _state_for_policy(row: dict[str, Any], frame: dict[str, Any], current: int) -> dict[str, Any]:
    return _decision_state(row, frame, current)


def _eligible_policy(state: dict[str, Any], policy: dict[str, Any], model: AdvantageModel | None) -> bool:
    if model is None:
        return False
    segment = _segment(state)
    if segment != str(policy.get("segment")):
        return False
    if int(state.get("age", 0)) < int(policy.get("min_age", 12)):
        return False
    if segment == "NO_EXPANSION":
        return False
    if float(state.get("bars_since_high", 999.0)) < float(policy.get("stale_min", 6.0)):
        return False
    if segment == "FAILED_CONTINUATION" and not bool(policy.get("require_negative_close", True)):
        pass
    if segment == "FAILED_CONTINUATION" and float(state.get("current_pnl_bps", 0.0)) >= float(policy.get("current_max", 0.0)):
        return False
    if segment == "PROFIT_COLLAPSE":
        mfe = float(state.get("mfe_bps", 0.0))
        current = float(state.get("current_pnl_bps", 0.0))
        if mfe < float(policy.get("profit_mfe_min", 300.0)) or mfe <= 0.0:
            return False
        giveback = 1.0 - max(current, 0.0) / mfe
        if giveback < float(policy.get("giveback_min", 0.50)):
            return False
    close_loc = state.get("close_location")
    if bool(policy.get("require_weak_close", False)) and (close_loc is None or float(close_loc) > 0.45):
        return False
    flow = state.get("flow_last")
    if bool(policy.get("require_negative_flow", False)) and (flow is None or float(flow) >= 0.0):
        return False
    predicted = model.predict(state)
    return predicted > float(policy.get("min_predicted_advantage", 0.0))


def _apply_policy(row: dict[str, Any], frame: dict[str, Any], policy: dict[str, Any], models: dict[str, AdvantageModel | None], *, stress: bool) -> dict[str, Any]:
    if policy["name"] == "baseline_69k":
        return dict(row)
    updated = dict(row)
    entry = int(row["entry_index"])
    deadline = int(row["exit_index"])
    for age in (6, 12, 18, 24, 36):
        current = entry + age - 1
        if current >= deadline or current + 1 >= len(frame["open"]):
            continue
        state = _state_for_policy(row, frame, current)
        state["age"] = age
        segment = _segment(state)
        model = models.get(segment)
        if _eligible_policy(state, policy, model):
            return _set_exit(row, frame, current + 1, f"SEGMENTED_EXIT_ADVANTAGE_{segment}", stress=stress)
    return updated


def _comparison(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    b = {(str(r["symbol"]), int(r["signal_index"])): r for r in base}
    c = {(str(r["symbol"]), int(r["signal_index"])): r for r in candidate}
    saved = sacrificed = 0.0
    saved_count = sacrificed_count = 0
    for key in set(b) & set(c):
        br = float(b[key].get("net_return_bps", 0.0))
        cr = float(c[key].get("net_return_bps", 0.0))
        if br < 0.0 and cr > br:
            saved += cr - br
            saved_count += 1
        if br > 0.0 and cr < br:
            sacrificed += br - cr
            sacrificed_count += 1
    return {"matched_trades": len(set(b) & set(c)), "loss_saved_bps": float(saved), "loss_saved_count": saved_count, "winner_sacrificed_bps": float(sacrificed), "winner_sacrificed_count": sacrificed_count, "exit_alpha_bps": float(saved - sacrificed), "loss_saved_to_winner_sacrificed": float(saved / sacrificed) if sacrificed > 0.0 else None}


def _triggered_exits(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reference = {(str(r["symbol"]), int(r["signal_index"])): r for r in base}
    output: list[dict[str, Any]] = []
    for row in candidate:
        reason = str(row.get("exit_reason", ""))
        if not reason.startswith("SEGMENTED_EXIT_ADVANTAGE_"):
            continue
        key = (str(row["symbol"]), int(row["signal_index"]))
        ref = reference.get(key, {})
        output.append({
            "trade_key": f"{row['symbol']}:{int(row['signal_index'])}",
            "signal_time": str(row["signal_time"]),
            "symbol": str(row["symbol"]),
            "segment": reason.removeprefix("SEGMENTED_EXIT_ADVANTAGE_"),
            "exit_reason": reason,
            "new_exit_time": str(row.get("exit_time")),
            "baseline_exit_time": str(ref.get("exit_time")),
            "baseline_net_bps": float(ref.get("net_return_bps", 0.0)),
            "new_net_bps": float(row.get("net_return_bps", 0.0)),
            "advantage_bps": float(row.get("net_return_bps", 0.0)) - float(ref.get("net_return_bps", 0.0)),
        })
    return sorted(output, key=lambda r: r["signal_time"])


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda r: str(r["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_context_frame(frame) for symbol, frame in raw_frames.items()}
    times = [pd.Timestamp(row["signal_time"]) for row in base]
    boundaries = {"tune_start": times[max(1, int(len(times) * 0.60))], "lock_start": times[max(2, int(len(times) * 0.80))], "recent_start": max(times) - pd.Timedelta(days=120)}
    train_keys = {(str(r["symbol"]), int(r["signal_index"])) for r in base if pd.Timestamp(r["signal_time"]) < boundaries["tune_start"]}
    train_rows = [r for r in base if (str(r["symbol"]), int(r["signal_index"])) in train_keys]
    decisions = _build_decisions(base, frames, stress=False)
    train_decisions = [d for d in decisions if (str(d["symbol"]), int(d["trade_key"].split(":")[-1])) in train_keys]
    models = {segment: _fit_model(train_decisions, segment) for segment in ("NO_EXPANSION", "FAILED_CONTINUATION", "PROFIT_COLLAPSE")}
    policies: tuple[dict[str, Any], ...] = (
        {"name": "baseline_69k"},
        {"name": "failed_continuation_advantage", "segment": "FAILED_CONTINUATION", "min_age": 12, "stale_min": 6, "current_max": 0.0, "require_negative_close": True, "min_predicted_advantage": 0.0},
        {"name": "failed_continuation_advantage_structural", "segment": "FAILED_CONTINUATION", "min_age": 12, "stale_min": 6, "current_max": 0.0, "require_negative_close": True, "require_weak_close": True, "require_negative_flow": True, "min_predicted_advantage": 0.0},
        {"name": "failed_continuation_age18", "segment": "FAILED_CONTINUATION", "min_age": 18, "stale_min": 8, "current_max": 0.0, "require_negative_close": True, "min_predicted_advantage": 0.0},
        {"name": "profit_collapse_advantage", "segment": "PROFIT_COLLAPSE", "min_age": 12, "stale_min": 8, "profit_mfe_min": 300.0, "giveback_min": 0.50, "min_predicted_advantage": 0.0},
        {"name": "segmented_failed_plus_profit", "segment": "FAILED_CONTINUATION", "min_age": 12, "stale_min": 6, "current_max": 0.0, "require_negative_close": True, "min_predicted_advantage": 0.0, "also_profit_collapse": True},
    )
    results: list[dict[str, Any]] = []
    for policy in policies:
        if policy["name"] == "segmented_failed_plus_profit":
            policy_list = [policy, {**policy, "segment": "PROFIT_COLLAPSE", "min_age": 12, "stale_min": 8, "profit_mfe_min": 300.0, "giveback_min": 0.50}]
        else:
            policy_list = [policy]
        def apply_row(row: dict[str, Any], frame: dict[str, Any], *, stress: bool) -> dict[str, Any]:
            current = dict(row)
            for spec in policy_list:
                current = _apply_policy(current, frame, spec, models, stress=stress)
                if current.get("exit_reason", "").startswith("SEGMENTED_EXIT_ADVANTAGE_"):
                    break
            return current
        if policy["name"] == "baseline_69k":
            candidate, candidate_stress = base, stress_base
        else:
            changed = [apply_row(row, frames[str(row["symbol"])], stress=False) for row in raw_base]
            changed_stress = [apply_row(row, frames[str(row["symbol"])], stress=True) for row in raw_stress]
            candidate, _ = apply_window(changed, OVERLAY)
            candidate_stress, _ = apply_window(changed_stress, OVERLAY)
        summary = _summary_for(candidate, boundaries)
        summary["stress"] = _summary(candidate_stress)
        results.append({"name": policy["name"], "policy": policy, "summary": summary, "comparison_vs_69k": _comparison(base, candidate), "exit_counts": {segment: int(sum(f"SEGMENTED_EXIT_ADVANTAGE_{segment}" == str(r.get("exit_reason")) for r in candidate)) for segment in ("FAILED_CONTINUATION", "PROFIT_COLLAPSE")}, "triggered_exits": _triggered_exits(base, candidate)})
    decision_summary = []
    for segment in ("NO_EXPANSION", "FAILED_CONTINUATION", "PROFIT_COLLAPSE"):
        subset = [d for d in decisions if d.get("segment") == segment]
        advantages = pd.to_numeric(pd.Series([d.get("exit_advantage_bps") for d in subset]), errors="coerce").dropna()
        decision_summary.append({"segment": segment, "decision_count": len(subset), "trade_count": len({d["trade_key"] for d in subset}), "positive_advantage_pct": float((advantages > 0).mean() * 100.0) if len(advantages) else None, "median_exit_advantage_bps": float(advantages.median()) if len(advantages) else None, "mean_exit_advantage_bps": float(advantages.mean()) if len(advantages) else None, "loss_decision_count": int(sum(d.get("baseline_label") == "LOSS" for d in subset)), "winner_decision_count": int(sum(d.get("baseline_label") == "WIN" for d in subset))})
    report: dict[str, Any] = {
        "schema_version": "long_50k_segmented_exit_advantage_research_v1",
        "report": "LONG_50K_SEGMENTED_EXIT_ADVANTAGE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "overlay": OVERLAY.__dict__},
        "contract": {"alpha_and_entry_unchanged": True, "decision_fill": "next open", "closed_candle_only": True, "exit_advantage_target": "exit_now_net_bps - baseline_net_bps", "models_fit_on_train_only": True, "overlay_recomputed": True, "split": "60% train / 20% tune / 20% untouched lockbox"},
        "reference_baseline": {"base": _summary(base), "stress": _summary(stress_base), "raw_input": len(raw_base), "accepted": len(base), "skipped": base_diag["skipped_trades"], "stress_skipped": stress_diag["skipped_trades"]},
        "segmentation": {"NO_EXPANSION": "current MFE < 100 bps; loss exit prohibited", "FAILED_CONTINUATION": "current MFE >= 100 and < 300 bps; stale/structural failure may exit", "PROFIT_COLLAPSE": "current MFE >= 300 bps; giveback plus deterioration may protect profit"},
        "decision_diagnostics": decision_summary,
        "models": {segment: {"fit": models[segment] is not None, "train_decisions": int(sum(d.get("segment") == segment for d in train_decisions)), "features": list(FEATURES)} for segment in models},
        "results": results,
        "interpretation": "Only exit alpha relative to the fixed 69k reference matters. A candidate is rejected unless saved loser bps exceeds sacrificed winner bps and untouched lockbox/stress do not deteriorate. No result creates a candidate, bundle or live config.",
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
        print(item["name"], "full", round(s["full"]["net_return_bps"], 2), "tune", round(s["tune"]["net_return_bps"], 2), "lock", round(s["lockbox"]["net_return_bps"], 2), "stress", round(s["stress"]["net_return_bps"], 2), "saved", round(c["loss_saved_bps"], 2), "sacrificed", round(c["winner_sacrificed_bps"], 2), "exit_alpha", round(c["exit_alpha_bps"], 2), "exits", item["exit_counts"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
