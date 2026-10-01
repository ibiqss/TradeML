# -*- coding: utf-8 -*-
"""Independent controls for the selected causal LONG continuation separator.

The separator was selected by ``long_continuation_separator_research.py``.
This module replays it from raw frames, then runs shifted timing, matched-count
random timing, cost stress, walk-forward, and Monte Carlo diagnostics.

Research-only: no candidate, shadow bundle, live configuration, or order is
created.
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

from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare
from analysis.strategy_factory.long_delayed_exit_research import _guard_fill


SCOPE_DAYS = 450
HORIZON_BARS = 48
ENTRY_LATENCY = 2
GUARD_BPS = 730.0
COST_BPS = 20.0
STRESS_EXTRA_BPS = 30.0
CHECKPOINT_AGE = 12
RETURN_MAX = 0.0
STALE_HIGH_MIN = 8
RANGE_POSITION_MAX = 0.60
MOMENTUM6_MAX = -100.0
SHIFT_BARS = (-24, -12, -6, -4, -2, -1, 1, 2, 4, 6, 12, 24)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: (row["signal_time"], row["symbol"]))
    values = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    if not len(values):
        return {"trade_count": 0, "net_return_bps": 0.0, "profit_factor": None, "max_drawdown_bps": 0.0}
    wins = float(values[values > 0].sum())
    losses = float(values[values < 0].sum())
    equity = np.concatenate(([0.0], np.cumsum(values)))
    drawdown = equity - np.maximum.accumulate(equity)
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()),
        "profit_factor": float(wins / -losses) if losses < 0 else None,
        "win_rate": float((values > 0).mean()),
        "average_net_bps": float(values.mean()),
        "max_drawdown_bps": float(-drawdown.min()),
        "gross_winner_bps": wins,
        "gross_loser_bps": losses,
    }


def _replay(frame: pd.DataFrame, signal_indices: list[int], *, separator: bool) -> list[dict[str, Any]]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    range_position = pd.to_numeric(frame["range_position48"], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []

    for raw_signal in sorted(set(int(value) for value in signal_indices)):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        deadline = entry_index + HORIZON_BARS - 1
        if entry_index < 0 or deadline >= len(frame):
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        stop_price = entry * (1.0 - GUARD_BPS / 10000.0)
        favorable: list[float] = []
        adverse: list[float] = []
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        trigger_age: int | None = None
        pending_market_exit = False

        for current in range(entry_index, deadline + 1):
            if pending_market_exit:
                exit_index = current
                exit_price = float(opens[current])
                exit_reason = "FAILED_CONTINUATION_NEXT_OPEN"
                break
            bar_open = float(opens[current])
            high = float(highs[current])
            low = float(lows[current])
            close = float(closes[current])
            if low <= stop_price:
                exit_index = current
                exit_price = _guard_fill(bar_open, stop_price)
                exit_reason = "CATASTROPHIC_GUARD"
                break
            favorable.append((high - entry) / entry * 10000.0)
            adverse.append((low - entry) / entry * 10000.0)
            age = current - entry_index + 1
            if separator and age == CHECKPOINT_AGE:
                high_age = int(np.argmax(np.asarray(favorable, dtype=float))) + 1
                low_age = int(np.argmin(np.asarray(adverse, dtype=float))) + 1
                high_then_low = high_age < low_age
                bars_since_high = age - high_age
                current_return = (close - entry) / entry * 10000.0
                earlier_close = float(closes[current - 6])
                momentum6 = (close - earlier_close) / entry * 10000.0
                rp = float(range_position[current])
                if (
                    high_then_low
                    and current_return <= RETURN_MAX
                    and bars_since_high >= STALE_HIGH_MIN
                    and math.isfinite(rp)
                    and rp <= RANGE_POSITION_MAX
                    and momentum6 <= MOMENTUM6_MAX
                ):
                    pending_market_exit = True
                    trigger_age = age

        gross = (exit_price - entry) / entry * 10000.0
        rows.append(
            {
                "symbol": str(frame.attrs.get("symbol", "UNKNOWN")),
                "signal_time": index[signal_index].isoformat(),
                "entry_time": index[entry_index].isoformat(),
                "exit_time": index[exit_index].isoformat(),
                "signal_index": int(signal_index),
                "entry_index": int(entry_index),
                "exit_index": int(exit_index),
                "bars_held": int(exit_index - entry_index + 1),
                "gross_return_bps": float(gross),
                "net_return_bps": float(gross - COST_BPS),
                "exit_reason": exit_reason,
                "separator_triggered": bool(trigger_age is not None),
                "separator_trigger_age": trigger_age,
            }
        )
    return rows


def _run_set(frames: dict[str, pd.DataFrame], indices: dict[str, list[int]], *, separator: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(_replay(frame, indices[symbol], separator=separator))
    return sorted(rows, key=lambda row: (row["signal_time"], row["symbol"]))


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=days)
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _sample_nonoverlap(pool: np.ndarray, count: int, rng: np.random.Generator, spacing: int = 50) -> list[int]:
    for _ in range(20):
        selected: list[int] = []
        for value in rng.permutation(pool):
            candidate = int(value)
            if all(abs(candidate - prior) >= spacing for prior in selected):
                selected.append(candidate)
                if len(selected) == count:
                    return sorted(selected)
    raise RuntimeError(f"Could not sample {count} non-overlapping events from {len(pool)} positions")


def run(scope_days: int = SCOPE_DAYS, random_runs: int = 250) -> tuple[dict[str, Any], pd.DataFrame]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    baseline = _run_set(frames, eligible, separator=False)
    real = _run_set(frames, eligible, separator=True)
    base_summary = _summary(baseline)
    real_summary = _summary(real)
    end = max(pd.Timestamp(row["signal_time"]) for row in real)

    shifted: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        moved = {
            symbol: [index + shift for index in values if 0 <= index + shift < len(frames[symbol])]
            for symbol, values in eligible.items()
        }
        shifted_base = _summary(_run_set(frames, moved, separator=False))
        shifted_rows = _run_set(frames, moved, separator=True)
        item = _summary(shifted_rows)
        item["baseline_guard730_net_bps"] = float(shifted_base["net_return_bps"])
        item["separator_delta_bps"] = float(item["net_return_bps"] - shifted_base["net_return_bps"])
        item["better_than_real"] = bool(item["net_return_bps"] > real_summary["net_return_bps"])
        shifted[str(shift)] = item

    rng = np.random.default_rng(20260828)
    counts = {symbol: len(values) for symbol, values in eligible.items()}
    scope_start = end - pd.Timedelta(days=int(scope_days))
    pools: dict[str, np.ndarray] = {}
    for symbol, frame in frames.items():
        mask = (frame.index >= scope_start) & (np.arange(len(frame)) + 1 + ENTRY_LATENCY + HORIZON_BARS - 1 < len(frame))
        finite = np.isfinite(pd.to_numeric(frame["range_position48"], errors="coerce").to_numpy(dtype=float))
        pools[symbol] = np.flatnonzero(mask & finite)
    random_totals: list[float] = []
    for _ in range(max(1, int(random_runs))):
        sampled = {symbol: _sample_nonoverlap(pools[symbol], counts[symbol], rng) for symbol in frames}
        random_totals.append(float(_summary(_run_set(frames, sampled, separator=True))["net_return_bps"]))

    ordered = sorted(real, key=lambda row: (row["signal_time"], row["symbol"]))
    baseline_by_key = {(row["symbol"], row["signal_time"], row["entry_time"]): row for row in baseline}
    returns = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    deltas = np.asarray(
        [
            float(row["net_return_bps"])
            - float(baseline_by_key[(row["symbol"], row["signal_time"], row["entry_time"])]["net_return_bps"])
            for row in ordered
        ],
        dtype=float,
    )
    mc_rng = np.random.default_rng(20260829)
    mc_paths = mc_rng.choice(returns, size=(500, len(returns)), replace=True).sum(axis=1)
    wf = [float(sum(float(ordered[int(index)]["net_return_bps"]) for index in chunk)) for chunk in np.array_split(np.arange(len(ordered)), 6)]
    delta_wf = [float(deltas[chunk].sum()) for chunk in np.array_split(np.arange(len(ordered)), 6)]
    trigger_rows: list[dict[str, Any]] = []
    for row in real:
        if not row["separator_triggered"]:
            continue
        key = (row["symbol"], row["signal_time"], row["entry_time"])
        base_net = float(baseline_by_key[key]["net_return_bps"])
        candidate_net = float(row["net_return_bps"])
        delta = candidate_net - base_net
        trigger_rows.append(
            {
                **row,
                "baseline_guard_net_bps": base_net,
                "separator_delta_bps": delta,
                "baseline_outcome": "winner" if base_net > 0 else "loser",
                "effect": "improved" if delta > 0 else ("sacrificed" if delta < 0 else "unchanged"),
            }
        )
    loss_saved = float(sum(max(0.0, row["separator_delta_bps"]) for row in trigger_rows if row["baseline_guard_net_bps"] < 0))
    worsened_loser_cost = float(sum(min(0.0, row["separator_delta_bps"]) for row in trigger_rows if row["baseline_guard_net_bps"] < 0))
    winner_cost = float(sum(min(0.0, row["separator_delta_bps"]) for row in trigger_rows if row["baseline_guard_net_bps"] > 0))

    report = {
        "schema_version": "long_continuation_separator_controls_v1",
        "report": "LONG_CAUSAL_CONTINUATION_SEPARATOR_CONTROLS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"days": int(scope_days), "regime": regime, "source": str(source.relative_to(ROOT)).replace("\\", "/")},
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "rule": {
            "checkpoint_age": CHECKPOINT_AGE,
            "path_order": "high_then_low",
            "close_return_max_bps": RETURN_MAX,
            "bars_since_high_min": STALE_HIGH_MIN,
            "range_position48_max": RANGE_POSITION_MAX,
            "momentum6_max_bps": MOMENTUM6_MAX,
            "action": "market exit at next bar open",
            "initial_guard_bps": GUARD_BPS,
        },
        "baseline_guard730": base_summary,
        "separator": real_summary,
        "separator_delta_bps": float(real_summary["net_return_bps"] - base_summary["net_return_bps"]),
        "recent180": _summary(_period(real, end, 180)),
        "recent120": _summary(_period(real, end, 120)),
        "stress30": {**real_summary, "net_return_bps": float(real_summary["net_return_bps"] - STRESS_EXTRA_BPS * real_summary["trade_count"])},
        "trigger_count": int(len(trigger_rows)),
        "paired_effect": {
            "baseline_loser_triggers": int(sum(row["baseline_guard_net_bps"] < 0 for row in trigger_rows)),
            "baseline_winner_triggers": int(sum(row["baseline_guard_net_bps"] > 0 for row in trigger_rows)),
            "improved_loser_triggers": int(sum(row["baseline_guard_net_bps"] < 0 and row["separator_delta_bps"] > 0 for row in trigger_rows)),
            "worsened_loser_triggers": int(sum(row["baseline_guard_net_bps"] < 0 and row["separator_delta_bps"] < 0 for row in trigger_rows)),
            "loss_saved_bps": loss_saved,
            "worsened_loser_cost_bps": worsened_loser_cost,
            "winner_cost_bps": winner_cost,
            "net_delta_bps": float(sum(row["separator_delta_bps"] for row in trigger_rows)),
            "loss_saved_to_winner_cost": float(loss_saved / -winner_cost) if winner_cost < 0 else None,
        },
        "shifted": shifted,
        "shifted_control": {
            "status": "PASS" if not any(item["better_than_real"] for item in shifted.values()) else "FAIL",
            "better_shifted_bars": [int(shift) for shift, item in shifted.items() if item["better_than_real"]],
        },
        "separator_shift_lift": {
            "positive_shifts": [int(shift) for shift, item in shifted.items() if item["separator_delta_bps"] > 0],
            "negative_shifts": [int(shift) for shift, item in shifted.items() if item["separator_delta_bps"] < 0],
            "status": "PASS" if sum(item["separator_delta_bps"] > 0 for item in shifted.values()) >= 9 else "FAIL",
        },
        "random_timing": {
            "runs": int(random_runs),
            "seed": 20260828,
            "p05_bps": float(np.quantile(random_totals, 0.05)),
            "p50_bps": float(np.quantile(random_totals, 0.50)),
            "p90_bps": float(np.quantile(random_totals, 0.90)),
            "real_beats_p90": bool(real_summary["net_return_bps"] > float(np.quantile(random_totals, 0.90))),
        },
        "walk_forward": {
            "window_net_bps": wf,
            "positive_windows": int(sum(value > 0 for value in wf)),
            "status": "PASS" if sum(value > 0 for value in wf) >= 5 else "FAIL",
        },
        "separator_delta_walk_forward": {
            "window_delta_bps": delta_wf,
            "positive_windows": int(sum(value > 0 for value in delta_wf)),
            "negative_windows": int(sum(value < 0 for value in delta_wf)),
            "status": "PASS" if sum(value > 0 for value in delta_wf) >= 5 else "FAIL",
        },
        "monte_carlo": {
            "runs": 500,
            "seed": 20260829,
            "p05_final_bps": float(np.quantile(mc_paths, 0.05)),
            "p50_final_bps": float(np.quantile(mc_paths, 0.50)),
            "status": "PASS" if float(np.quantile(mc_paths, 0.05)) > 0 else "FAIL",
        },
        "control_status": "PENDING",
        "separator_module_status": "PENDING",
    }
    report["separator_module_status"] = "PASS" if (
        report["separator_delta_bps"] > 0
        and report["separator_shift_lift"]["status"] == "PASS"
        and report["separator_delta_walk_forward"]["status"] == "PASS"
    ) else "FAIL"
    report["control_status"] = "PASS" if (
        report["shifted_control"]["status"] == "PASS"
        and report["random_timing"]["real_beats_p90"]
        and report["walk_forward"]["status"] == "PASS"
        and report["monte_carlo"]["status"] == "PASS"
        and report["stress30"]["net_return_bps"] > 0
    ) else "FAIL"
    return report, pd.DataFrame(trigger_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/long_continuation_separator_controls_450d_20260828.json")
    parser.add_argument("--trigger-csv", default="analysis/reports/trade_exports/long_continuation_separator_control_triggers_450d_20260828.csv")
    args = parser.parse_args()
    report, triggers = run(scope_days=max(180, int(args.scope_days)), random_runs=max(25, int(args.random_runs)))
    save = Path(args.save)
    trigger_csv = Path(args.trigger_csv)
    if not save.is_absolute():
        save = ROOT / save
    if not trigger_csv.is_absolute():
        trigger_csv = ROOT / trigger_csv
    save.parent.mkdir(parents=True, exist_ok=True)
    trigger_csv.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    triggers.to_csv(trigger_csv, index=False, encoding="utf-8-sig")
    print(json.dumps({"save": str(save), "control_status": report["control_status"], "trigger_count": report["trigger_count"], "trigger_csv": str(trigger_csv)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
