# -*- coding: utf-8 -*-
"""Research-only early failed-continuation exit grid for the 50k LONG policy.

The entry and conditional horizon policy are fixed before this experiment.
Rules use only the closed path through an observed checkpoint, so no final
trade label or future MFE/MAE is used.  The grid is ranked on the tune slice;
the final lockbox, recent windows and stress are reporting-only.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_guarded_candidate_validation import BTC_EXTENSION, ETH_EXTENSION, SOL_EXTENSION  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import DEV_ENTRY_GATE, _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.research_experiment import _walk_forward  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_failed_continuation_grid_730d_20260829.json"
EXTENSIONS = {"SOL": SOL_EXTENSION, "ETH": ETH_EXTENSION, "BTC": BTC_EXTENSION}
CHECKPOINTS = (12, 18, 24, 30, 36)
CURRENT_MAX = (-50.0, -100.0, -150.0, -200.0, -300.0)
STALE_MIN = (4, 6, 8, 12)
EARLY_MFE_MIN = (50.0, 100.0, 150.0, 200.0, 300.0)
PEAK_AGE_MAX = (6, 12, 18)
MOMENTUM_MAX = (None, -25.0, -50.0, -100.0)


def _period_local(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _path_features(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        entry_index = int(row["entry_index"])
        entry = float(frame.iloc[entry_index]["open"])
        high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
        close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        flow = pd.to_numeric(frame.get("flow_delta"), errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame else np.full(len(frame), np.nan)
        rec: dict[str, Any] = {"symbol": symbol, "signal_time": str(row["signal_time"]), "signal_index": int(row["signal_index"]), "entry_index": entry_index, "net_return_bps": float(row["net_return_bps"]), "label": "WIN" if float(row["net_return_bps"]) > 0 else "LOSS"}
        for checkpoint in CHECKPOINTS:
            end = entry_index + checkpoint - 1
            if end >= len(frame) or not math.isfinite(entry) or entry <= 0:
                for key in ("ret", "mfe", "stale", "peak_age", "momentum"):
                    rec[f"k{checkpoint}_{key}"] = np.nan
                continue
            favorable = (high[entry_index : end + 1] / entry - 1.0) * 10000.0
            running = np.maximum.accumulate(favorable)
            new_high = np.r_[True, np.diff(running) > 1e-12]
            latest_high = int(np.flatnonzero(new_high)[-1]) if np.any(new_high) else 0
            peak_position = int(np.argmax(favorable))
            ret = (close[end] / entry - 1.0) * 10000.0
            momentum_start = max(entry_index, end - 5)
            momentum = (close[end] / close[momentum_start] - 1.0) * 10000.0 if close[momentum_start] > 0 else np.nan
            rec.update({
                f"k{checkpoint}_ret": float(ret),
                f"k{checkpoint}_mfe": float(np.max(favorable)) if len(favorable) else np.nan,
                f"k{checkpoint}_stale": int(len(favorable) - 1 - latest_high),
                f"k{checkpoint}_peak_age": int(peak_position),
                f"k{checkpoint}_momentum": float(momentum),
            })
        records.append(rec)
    return pd.DataFrame(records).sort_values("signal_time").reset_index(drop=True)


def _trigger_mask(data: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    checkpoint = int(rule["checkpoint"])
    mask = pd.to_numeric(data[f"k{checkpoint}_ret"], errors="coerce") <= float(rule["current_max"])
    mask &= pd.to_numeric(data[f"k{checkpoint}_stale"], errors="coerce") >= int(rule["stale_min"])
    mask &= pd.to_numeric(data[f"k{checkpoint}_mfe"], errors="coerce") >= float(rule["early_mfe_min"])
    mask &= pd.to_numeric(data[f"k{checkpoint}_peak_age"], errors="coerce") <= int(rule["peak_age_max"])
    if rule.get("momentum_max") is not None:
        mask &= pd.to_numeric(data[f"k{checkpoint}_momentum"], errors="coerce") <= float(rule["momentum_max"])
    return mask.fillna(False)


def _rules() -> list[dict[str, Any]]:
    return [
        {"checkpoint": int(checkpoint), "current_max": float(current), "stale_min": int(stale), "early_mfe_min": float(mfe), "peak_age_max": int(age), "momentum_max": momentum}
        for checkpoint, current, stale, mfe, age, momentum in itertools.product(CHECKPOINTS, CURRENT_MAX, STALE_MIN, EARLY_MFE_MIN, PEAK_AGE_MAX, MOMENTUM_MAX)
    ]


def _simulate(data: pd.DataFrame, frames: dict[str, pd.DataFrame], rows_by_key: dict[tuple[str, int], dict[str, Any]], trigger: pd.Series, *, scenario: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, record in data.iterrows():
        original = rows_by_key[(str(record["symbol"]), int(record["signal_index"]))]
        updated = dict(original)
        if bool(trigger.iloc[index]):
            checkpoint = int(record["checkpoint"])
            frame = frames[str(record["symbol"])]
            current = min(len(frame) - 1, int(original["entry_index"]) + checkpoint - 1)
            exit_index = min(current + 1, int(original["exit_index"]))
            entry = float(frame.iloc[int(original["entry_index"])] ["open"])
            exit_price = float(frame.iloc[exit_index]["open"]) if exit_index > current else float(frame.iloc[current]["close"])
            gross = (exit_price / entry - 1.0) * 10000.0
            stress = float(original.get("stress_bps", 0.0)) if scenario == "stress" else 0.0
            updated.update({"exit_index": exit_index, "exit_time": pd.Timestamp(frame.index[exit_index]).isoformat(), "bars_held": int(exit_index - int(original["entry_index"]) + 1), "exit_price": exit_price, "gross_return_bps": gross, "net_return_bps": gross - float(original.get("fees_bps", 0.0)) - float(original.get("slippage_bps", 0.0)) - stress, "stress_bps": stress, "exit_reason": "CAUSAL_FAILED_CONTINUATION", "path_exit_checkpoint": checkpoint})
        output.append(updated)
    return sorted(output, key=lambda item: (str(item["signal_time"]), str(item["symbol"])))


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _summary(rows)
    summary["gross_loss_bps"] = float(summary["gross_loser_bps"])
    return summary


def _array_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    winners = arr[arr > 0]
    losers = arr[arr < 0]
    return {
        "trade_count": int(len(arr)),
        "positive_trades": int(len(winners)),
        "negative_trades": int(len(losers)),
        "net_return_bps": float(arr.sum()) if len(arr) else 0.0,
        "gross_winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "gross_loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "loss_bps_abs": float(-losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "worst_loss_bps": float(arr.min()) if len(arr) else None,
    }


def _checkpoint_exit_values(path: pd.DataFrame, rows_by_key: dict[tuple[str, int], dict[str, Any]], frames: dict[str, pd.DataFrame], *, stress: bool) -> np.ndarray:
    """Precompute next-open net returns for every row/checkpoint."""

    result = np.full((len(path), len(CHECKPOINTS)), np.nan, dtype=float)
    for row_index, record in path.iterrows():
        key = (str(record["symbol"]), int(record["signal_index"]))
        original = rows_by_key[key]
        frame = frames[str(record["symbol"])]
        entry_index = int(original["entry_index"])
        entry = float(frame.iloc[entry_index]["open"])
        if not math.isfinite(entry) or entry <= 0:
            continue
        stress_cost = float(original.get("stress_bps", 0.0)) if stress else 0.0
        for checkpoint_index, checkpoint in enumerate(CHECKPOINTS):
            current = entry_index + int(checkpoint) - 1
            if current < 0 or current >= len(frame):
                continue
            exit_index = min(current + 1, int(original["exit_index"]))
            exit_price = float(frame.iloc[exit_index]["open"]) if exit_index > current else float(frame.iloc[current]["close"])
            gross = (exit_price / entry - 1.0) * 10000.0
            result[row_index, checkpoint_index] = gross - float(original.get("fees_bps", 0.0)) - float(original.get("slippage_bps", 0.0)) - stress_cost
    return result


def _split(rows: list[dict[str, Any]], boundaries: tuple[int, int]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return ordered[boundaries[0] : boundaries[1]]


def run(*, save_path: Path = SAVE_DEFAULT, top: int = 40) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source)
    arrays = _arrays(frames)
    _apply(masks, arrays, DEV_ENTRY_GATE)
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    policy_rows = _multiscope_rows(base, alternatives, contexts, EXTENSIONS)
    stress_rows = _multiscope_rows(stress_base, stress_alt, contexts, EXTENSIONS)
    policy_rows.sort(key=lambda row: str(row["signal_time"]))
    stress_rows.sort(key=lambda row: str(row["signal_time"]))
    rows_by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in policy_rows}
    path = _path_features(policy_rows, frames)
    n = len(policy_rows)
    train_end, tune_end = int(n * 0.50), int(n * 0.70)
    bounds = {"train": (0, train_end), "tune": (train_end, tune_end), "lockbox": (tune_end, n)}
    base_by_split = {name: _stats(_split(policy_rows, interval)) for name, interval in bounds.items()}
    stress_by_split = {name: _stats(_split(stress_rows, interval)) for name, interval in bounds.items()}
    original_values = pd.to_numeric(path["net_return_bps"], errors="coerce").to_numpy(dtype=float)
    stress_by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in stress_rows}
    stress_values = np.asarray([float(stress_by_key[(str(record["symbol"]), int(record["signal_index"]))]["net_return_bps"]) for _, record in path.iterrows()], dtype=float)
    base_exit_values = _checkpoint_exit_values(path, rows_by_key, frames, stress=False)
    stress_exit_values = _checkpoint_exit_values(path, stress_by_key, frames, stress=True)
    records: list[dict[str, Any]] = []
    for rule in _rules():
        trigger = _trigger_mask(path, rule).to_numpy(dtype=bool)
        checkpoint_index = CHECKPOINTS.index(int(rule["checkpoint"]))
        base_values = original_values.copy()
        stress_rule_values = stress_values.copy()
        base_values[trigger] = base_exit_values[trigger, checkpoint_index]
        stress_rule_values[trigger] = stress_exit_values[trigger, checkpoint_index]
        by_split: dict[str, Any] = {}
        for name, interval in bounds.items():
            original = base_by_split[name]
            new = _array_stats(base_values[interval[0] : interval[1]])
            by_split[name] = {"summary": new, "delta_net_bps": float(new["net_return_bps"] - original["net_return_bps"]), "delta_loss_bps": float(new["loss_bps_abs"] - original["loss_bps_abs"])}
        stress_summary = _array_stats(stress_rule_values)
        records.append({"rule": rule, "train": by_split["train"], "tune": by_split["tune"], "lockbox": by_split["lockbox"], "stress": stress_summary, "stress_delta_net_bps": float(stress_summary["net_return_bps"] - _stats(stress_rows)["net_return_bps"]), "trigger_count": int(trigger.sum()), "trigger_original_losers": int((original_values[trigger] < 0).sum()), "trigger_original_winners": int((original_values[trigger] > 0).sum())})
    # Tune is the only post-train ranking field.  Lockbox is intentionally not
    # consulted when selecting the displayed shortlist.
    records.sort(key=lambda item: (float(item["tune"]["delta_net_bps"]), float(item["train"]["delta_net_bps"]), -int(item["trigger_original_winners"])), reverse=True)
    selected = records[: max(1, int(top))]
    # Report the best tune rule's full and recent performance for inspection.
    best_rule = selected[0]["rule"]
    best_trigger = _trigger_mask(path, best_rule)
    best_path = path.copy()
    best_path["checkpoint"] = int(best_rule["checkpoint"])
    best_rows = _simulate(best_path, frames, rows_by_key, best_trigger, scenario="base")
    best_stress = _simulate(best_path, frames, {(str(row["symbol"]), int(row["signal_index"])): row for row in stress_rows}, best_trigger, scenario="stress")
    end = max(pd.Timestamp(row["signal_time"]) for row in policy_rows)
    report = {
        "schema_version": "long_50k_failed_continuation_grid_v1",
        "report": "LONG_50K_FAILED_CONTINUATION_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "policy": "dev_oi_location + guarded SOL/ETH/BTC continuation", "source_report_hash": source.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "path_checkpoints": CHECKPOINTS, "exit_fill": "next open after checkpoint close", "features": "path through checkpoint only", "selection": "50% train / 20% tune / 30% untouched lockbox"},
        "baseline_policy": {"full": _stats(policy_rows), "recent_120d": _stats(_period_local(policy_rows, end, 120)), "holdout_219d": _stats(_period_local(policy_rows, end, 219)), "stress": _stats(stress_rows), "splits": base_by_split},
        "search": {"rule_count": len(records), "grid": {"checkpoints": CHECKPOINTS, "current_max": CURRENT_MAX, "stale_min": STALE_MIN, "early_mfe_min": EARLY_MFE_MIN, "peak_age_max": PEAK_AGE_MAX, "momentum_max": MOMENTUM_MAX}, "rank": "tune_delta_net_bps then train_delta_net_bps", "displayed": len(selected)},
        "best_tune_rule": {"rule": best_rule, "full": _stats(best_rows), "recent_120d": _stats(_period_local(best_rows, end, 120)), "holdout_219d": _stats(_period_local(best_rows, end, 219)), "stress": _stats(best_stress), "recent_wf": {"window_nets": [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(_period_local(best_rows, end, 120), dtype=object), 6) if len(chunk)], "result": _walk_forward(_period_local(best_rows, end, 120), windows=6)}, "trigger_count": int(best_trigger.sum())},
        "shortlist": selected,
        "interpretation": "This is a path-risk control screen, not an executable candidate. A rule is useful only if tune and untouched lockbox improve without a material winner sacrifice, and it still needs full controls and independent parity.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "baseline_policy": report["baseline_policy"], "best_tune_rule": report["best_tune_rule"], "shortlist": selected})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    report = run(save_path=Path(args.save), top=max(1, int(args.top)))
    print("BASE", report["baseline_policy"])
    print("BEST", report["best_tune_rule"])
    for item in report["shortlist"][:20]:
        print(item["rule"], "train", round(item["train"]["delta_net_bps"], 1), "tune", round(item["tune"]["delta_net_bps"], 1), "lock", round(item["lockbox"]["delta_net_bps"], 1), "stress", round(item["stress_delta_net_bps"], 1), "triggers", item["trigger_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
