# -*- coding: utf-8 -*-
"""Research-only recovery/failure and profit-path study for the 69k LONG alpha.

The 69k composite is the frozen reference for this study.  The signal and
entry are not changed.  Every proposed exit is evaluated from closed candles
only, filled at the next open, and then passed through the same causal
loss-window overlay as the reference.  The module deliberately produces
research evidence only; it cannot create a candidate, bundle, or live config.

Two ideas are tested separately:

* an out-of-sample linear recovery model for underwater trades; and
* a structural profit-protection rule that requires both stale continuation
  and momentum deterioration.

The lockbox is never used for threshold selection.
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
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_recovery_failure_research_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
RECOVERY_TARGET_BPS = 100.0
FAILURE_TARGET_BPS = -300.0
MAX_LOOKAHEAD_BARS = 12
FEATURES = (
    "close_ret_bps",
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
)


@dataclass
class LinearRecoveryModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def predict(self, records: list[dict[str, Any]]) -> np.ndarray:
        if not records:
            return np.asarray([], dtype=float)
        x = np.asarray([[float(record.get(key, np.nan)) for key in FEATURES] for record in records], dtype=float)
        x = np.where(np.isfinite(x), x, self.mean)
        z = (x - self.mean) / self.scale
        logits = np.c_[np.ones(len(z)), z] @ self.weights
        logits = np.clip(logits, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))


def _safe_float(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _prepare_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Materialise the frame once; state evaluation runs tens of thousands of times."""
    prepared: dict[str, Any] = {"__index__": frame.index}
    for name in (
        "open", "high", "low", "close", "flow_delta", "delta_ratio", "oi_pct_6",
        "oi_pct_24", "funding_z_48", "atr_rank_240", "range", "close_location",
        "shock_ratio", "compression_ratio96",
    ):
        if name in frame:
            prepared[name] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        else:
            prepared[name] = np.full(len(frame), np.nan, dtype=float)
    close = prepared["close"]
    for bars in (3, 6, 12):
        values = np.full(len(frame), np.nan, dtype=float)
        if len(frame) > bars:
            with np.errstate(divide="ignore", invalid="ignore"):
                values[bars:] = (close[bars:] / close[:-bars] - 1.0) * 10000.0
        prepared[f"momentum{bars}"] = values
    return prepared


def _state_at(frame: dict[str, Any], row: dict[str, Any], current: int) -> dict[str, Any]:
    entry_index = int(row["entry_index"])
    entry = float(row["entry_price"])
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    start = max(0, entry_index)
    segment_high = high[start : current + 1]
    segment_low = low[start : current + 1]
    favorable = (segment_high / entry - 1.0) * 10000.0
    adverse = (segment_low / entry - 1.0) * 10000.0
    running = np.maximum.accumulate(np.nan_to_num(favorable, nan=-np.inf))
    new_high = np.r_[True, np.diff(running) > 1e-12] if len(running) else np.asarray([], dtype=bool)
    high_positions = np.flatnonzero(new_high)
    last_high = int(high_positions[-1]) if len(high_positions) else 0
    close_ret = (close[current] / entry - 1.0) * 10000.0 if current < len(close) and math.isfinite(close[current]) else np.nan
    flow = frame["flow_delta"]
    delta = frame["delta_ratio"]

    def at(name: str) -> float:
        values = frame[name]
        return values[current] if current < len(values) else np.nan

    underwater = (close[start : current + 1] / entry - 1.0) * 10000.0 < 0.0
    flow_slice = flow[max(start, current - 5) : current + 1]
    delta_slice = delta[max(start, current - 5) : current + 1]
    return {
        "symbol": str(row["symbol"]),
        "signal_index": int(row["signal_index"]),
        "age": int(current - entry_index + 1),
        "close_ret_bps": float(close_ret),
        "mfe_bps": float(np.nanmax(favorable)) if np.isfinite(favorable).any() else np.nan,
        "mae_bps": float(np.nanmin(adverse)) if np.isfinite(adverse).any() else np.nan,
        "bars_since_high": float(len(running) - 1 - last_high) if len(running) else np.nan,
        "bars_underwater": float(np.count_nonzero(underwater)),
        "momentum3_bps": at("momentum3"),
        "momentum6_bps": at("momentum6"),
        "momentum12_bps": at("momentum12"),
        "flow_mean6": float(np.nanmean(flow_slice)) if np.isfinite(flow_slice).any() else np.nan,
        "flow_last": float(flow[current]) if current < len(flow) and math.isfinite(flow[current]) else np.nan,
        "delta_mean6": float(np.nanmean(delta_slice)) if np.isfinite(delta_slice).any() else np.nan,
        "oi6": at("oi_pct_6"),
        "oi24": at("oi_pct_24"),
        "funding_z": at("funding_z_48"),
        "atr_rank": at("atr_rank_240"),
        "range": at("range"),
        "close_location": at("close_location"),
        "shock_ratio": at("shock_ratio"),
        "compression": at("compression_ratio96"),
    }


def _future_label(frame: dict[str, Any], row: dict[str, Any], current: int, deadline: int) -> int | None:
    entry = float(row["entry_price"])
    high = frame["high"]
    low = frame["low"]
    end = min(int(deadline), current + MAX_LOOKAHEAD_BARS, len(frame["close"]) - 1)
    for index in range(current + 1, end + 1):
        high_ret = (high[index] / entry - 1.0) * 10000.0 if math.isfinite(high[index]) else np.nan
        low_ret = (low[index] / entry - 1.0) * 10000.0 if math.isfinite(low[index]) else np.nan
        # If both barriers occur in one candle the conservative failure label
        # wins; this mirrors a safety-first intrabar ambiguity rule.
        if math.isfinite(low_ret) and low_ret <= FAILURE_TARGET_BPS:
            return 0
        if math.isfinite(high_ret) and high_ret >= RECOVERY_TARGET_BPS:
            return 1
    return None


def _build_states(rows: list[dict[str, Any]], frames: dict[str, dict[str, Any]], *, include_labels: bool = True) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    for row in rows:
        frame = frames[str(row["symbol"])]
        entry_index = int(row["entry_index"])
        deadline = int(row["exit_index"])
        for age in (12, 18, 24, 30, 36):
            current = entry_index + age - 1
            if current >= deadline or current >= len(frame["close"]):
                continue
            record = _state_at(frame, row, current)
            record["signal_time"] = str(row["signal_time"])
            record["label"] = _future_label(frame, row, current, deadline) if include_labels else None
            states.append(record)
    return states


def _fit_recovery_model(states: list[dict[str, Any]]) -> LinearRecoveryModel | None:
    usable = [state for state in states if state.get("label") is not None and float(state.get("close_ret_bps", np.nan)) < 0.0]
    if len(usable) < 30 or len({int(state["label"]) for state in usable}) < 2:
        return None
    x = np.asarray([[float(state.get(key, np.nan)) for key in FEATURES] for state in usable], dtype=float)
    med = np.nanmedian(x, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isfinite(x), x, med)
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = (x - mean) / scale
    y = np.asarray([float(state["label"]) for state in usable], dtype=float)
    design = np.c_[np.ones(len(z)), z]
    # Ridge logistic by iteratively reweighted least squares.  A small fixed
    # penalty prevents an unstable fit without importing a heavy ML package.
    weights = np.zeros(design.shape[1], dtype=float)
    penalty = 2.0
    for _ in range(80):
        logits = np.clip(design @ weights, -35.0, 35.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        variance = np.maximum(prob * (1.0 - prob), 1e-4)
        hessian = (design.T * variance) @ design
        hessian[1:, 1:] += penalty * np.eye(design.shape[1] - 1)
        gradient = design.T @ (y - prob)
        gradient[1:] -= penalty * weights[1:]
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        weights += step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return LinearRecoveryModel(mean=mean, scale=scale, weights=weights)


def _set_exit(row: dict[str, Any], frame: dict[str, Any], exit_index: int, reason: str, *, stress: bool) -> dict[str, Any]:
    updated = dict(row)
    entry_index = int(row["entry_index"])
    exit_index = int(max(entry_index + 1, min(exit_index, len(frame["close"]) - 1)))
    entry = float(row["entry_price"])
    exit_price = float(frame["open"][exit_index])
    gross = (exit_price / entry - 1.0) * 10000.0
    fees = float(row.get("fees_bps", 0.0))
    slippage = float(row.get("slippage_bps", 0.0))
    stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
    updated.update(
        {
            "exit_index": exit_index,
            "exit_time": pd.Timestamp(frame["__index__"][exit_index]).isoformat(),
            "exit_price": exit_price,
            "bars_held": int(exit_index - entry_index + 1),
            "gross_return_bps": float(gross),
            "net_return_bps": float(gross - fees - slippage - stress_bps),
            "stress_bps": stress_bps,
            "exit_reason": reason,
        }
    )
    return updated


def _apply_exit_policy(
    row: dict[str, Any],
    frame: dict[str, Any],
    model: LinearRecoveryModel | None,
    policy: dict[str, Any],
    *,
    stress: bool,
) -> dict[str, Any]:
    updated = dict(row)
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    entry = float(row["entry_price"])
    close = frame["close"]
    high = frame["high"]
    if deadline <= entry_index or not math.isfinite(entry) or entry <= 0:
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
        # Recovery/failure is only evaluated underwater and after the arm age.
        if model is not None and policy.get("recovery_threshold") is not None and age >= int(policy["recovery_arm_age"]):
            if state["close_ret_bps"] < 0.0:
                probability = float(model.predict([state])[0])
                if probability < float(policy["recovery_threshold"]):
                    return _set_exit(row, frame, current + 1, "CAUSAL_RECOVERY_FAILURE", stress=stress)
        # Winner protection requires all three path conditions.  It does not
        # punish a healthy winner merely for having reached a profit level.
        if policy.get("profit_stale") and age >= int(policy["profit_arm_age"]):
            if peak >= float(policy["profit_mfe_min"]) and stale >= int(policy["profit_stale_min"]):
                current_ret = (close[current] / entry - 1.0) * 10000.0 if math.isfinite(close[current]) else np.nan
                giveback = 1.0 - (max(current_ret, 0.0) / peak) if peak > 0 else 0.0
                mom = state["momentum6_bps"]
                if giveback >= float(policy["profit_giveback"]) and math.isfinite(mom) and mom <= float(policy["profit_momentum_max"]):
                    return _set_exit(row, frame, current + 1, "CAUSAL_PROFIT_STALE", stress=stress)
    return updated


def _summary_for(rows: list[dict[str, Any]], boundaries: dict[str, pd.Timestamp]) -> dict[str, Any]:
    def period(start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if (start is None or pd.Timestamp(row["signal_time"]) >= start)
            and (end is None or pd.Timestamp(row["signal_time"]) < end)
        ]

    def wf(items: list[dict[str, Any]]) -> dict[str, Any]:
        chunks = np.array_split(sorted(items, key=lambda r: str(r["signal_time"])), 6)
        nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
        return {"window_nets": nets, "positive_windows": int(sum(v > 0 for v in nets)), "windows": len(nets)}

    return {
        "full": _summary(rows),
        "train": _summary(period(None, boundaries["tune_start"])),
        "tune": _summary(period(boundaries["tune_start"], boundaries["lock_start"])),
        "lockbox": _summary(period(boundaries["lock_start"], None)),
        "recent_120d": _summary(period(boundaries["recent_start"], None)),
        "recent_wf": wf(period(boundaries["recent_start"], None)),
    }


def _comparison(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    b = {(str(r["symbol"]), int(r["signal_index"])): r for r in base}
    c = {(str(r["symbol"]), int(r["signal_index"])): r for r in candidate}
    winner_sacrificed = 0.0
    loss_saved = 0.0
    winner_count = 0
    loser_count = 0
    for key in sorted(set(b) & set(c)):
        br = float(b[key].get("net_return_bps", 0.0))
        cr = float(c[key].get("net_return_bps", 0.0))
        if br > 0.0 and cr < br:
            winner_sacrificed += br - cr
            winner_count += 1
        if br < 0.0 and cr > br:
            loss_saved += cr - br
            loser_count += 1
    return {
        "matched_trades": len(set(b) & set(c)),
        "new_or_released_trades": len(set(c) - set(b)),
        "winner_sacrificed_bps": float(winner_sacrificed),
        "winner_sacrificed_count": int(winner_count),
        "loss_saved_bps": float(loss_saved),
        "loss_saved_count": int(loser_count),
        "loss_saved_to_winner_sacrificed": float(loss_saved / winner_sacrificed) if winner_sacrificed > 0 else None,
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_frame(frame) for symbol, frame in raw_frames.items()}
    if not base:
        raise ValueError("69k baseline produced no accepted trades")
    times = [pd.Timestamp(row["signal_time"]) for row in base]
    boundaries = {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lock_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }
    train_keys = {(str(row["symbol"]), int(row["signal_index"])) for row in base if pd.Timestamp(row["signal_time"]) < boundaries["tune_start"]}
    train_rows = [row for row in base if (str(row["symbol"]), int(row["signal_index"])) in train_keys]
    train_states = _build_states(train_rows, frames, include_labels=True)
    model = _fit_recovery_model(train_states)
    all_states = _build_states(base, frames, include_labels=True)
    label_counts = {"recovery": int(sum(state.get("label") == 1 for state in all_states)), "failure": int(sum(state.get("label") == 0 for state in all_states)), "unresolved": int(sum(state.get("label") is None for state in all_states))}

    policies = [
        {"name": "baseline_69k", "recovery_threshold": None, "profit_stale": False},
        {"name": "recovery_model_p020", "recovery_threshold": 0.20, "recovery_arm_age": 12, "profit_stale": False},
        {"name": "recovery_model_p025", "recovery_threshold": 0.25, "recovery_arm_age": 12, "profit_stale": False},
        {"name": "recovery_model_p030", "recovery_threshold": 0.30, "recovery_arm_age": 12, "profit_stale": False},
        {"name": "profit_stale_mfe300_stale8_gb75_mom0", "recovery_threshold": None, "profit_stale": True, "profit_arm_age": 12, "profit_mfe_min": 300.0, "profit_stale_min": 8, "profit_giveback": 0.75, "profit_momentum_max": 0.0},
        {"name": "recovery_p025_plus_profit_stale", "recovery_threshold": 0.25, "recovery_arm_age": 12, "profit_stale": True, "profit_arm_age": 12, "profit_mfe_min": 300.0, "profit_stale_min": 8, "profit_giveback": 0.75, "profit_momentum_max": 0.0},
    ]
    results: list[dict[str, Any]] = []
    for policy in policies:
        if policy["name"] == "baseline_69k":
            candidate, candidate_stress = base, stress_base
        else:
            changed = [_apply_exit_policy(row, frames[str(row["symbol"])], model, policy, stress=False) for row in raw_base]
            changed_stress = [_apply_exit_policy(row, frames[str(row["symbol"])], model, policy, stress=True) for row in raw_stress]
            candidate, _ = apply_window(changed, OVERLAY)
            candidate_stress, _ = apply_window(changed_stress, OVERLAY)
        summary = _summary_for(candidate, boundaries)
        summary["stress"] = _summary(candidate_stress)
        results.append(
            {
                "name": policy["name"],
                "policy": policy,
                "summary": summary,
                "comparison_vs_69k": _comparison(base, candidate),
                "exit_counts": {
                    "recovery_failure": int(sum(r.get("exit_reason") == "CAUSAL_RECOVERY_FAILURE" for r in candidate)),
                    "profit_stale": int(sum(r.get("exit_reason") == "CAUSAL_PROFIT_STALE" for r in candidate)),
                    "max_time": int(sum(r.get("exit_reason") == "MAX_TIME" for r in candidate)),
                },
            }
        )
    report = {
        "schema_version": "long_50k_recovery_failure_research_v1",
        "report": "LONG_50K_RECOVERY_FAILURE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "reference_report": "analysis/reports/long_50k_overfit_audit_730d_20260829.json"},
        "reference_baseline": {"overlay": OVERLAY.__dict__, "base": _summary(base), "stress": _summary(stress_base), "diagnostics": {"raw_input": len(raw_base), "accepted": len(base), "skipped": base_diag["skipped_trades"], "stress_skipped": stress_diag["skipped_trades"]}},
        "contract": {"entry_unchanged": True, "closed_candle_only": True, "fill": "next open", "recovery_target_bps": RECOVERY_TARGET_BPS, "failure_target_bps": FAILURE_TARGET_BPS, "lookahead_bars": MAX_LOOKAHEAD_BARS, "split": "60% train / 20% tune / 20% untouched lockbox", "overlay_recomputed_after_exit": True},
        "recovery_model": {"trained_states": len(train_states), "all_states": len(all_states), "label_counts": label_counts, "features": list(FEATURES), "model": "ridge-logistic; train states only" if model is not None else "not fit"},
        "results": results,
        "interpretation": "The 69k alpha is the fixed reference. An exit is useful only if tune and untouched lockbox improve while loss_saved materially exceeds winner_sacrificed; DD reduction alone is insufficient. No result is a strategy candidate or shadow bundle.",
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
        s = item["summary"]
        c = item["comparison_vs_69k"]
        print(item["name"], "full", round(s["full"]["net_return_bps"], 2), "tune", round(s["tune"]["net_return_bps"], 2), "lock", round(s["lockbox"]["net_return_bps"], 2), "stress", round(s["stress"]["net_return_bps"], 2), "saved", round(c["loss_saved_bps"], 2), "sacrificed", round(c["winner_sacrificed_bps"], 2), "exits", item["exit_counts"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
