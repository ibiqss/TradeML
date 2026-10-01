# -*- coding: utf-8 -*-
"""Research-only conditional stop search for the frozen 50k LONG family.

Unlike a fixed hard stop, a rule first waits for a closed-candle failure
checkpoint and then arms a reduced-loss stop for the following bars.  The
checkpoint uses only the path observed so far (running MFE, current close,
stale-high count and optional flow); no final MFE/MAE label is used.  This is
an exploratory replay and never creates a candidate, bundle or live config.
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
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _replay  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_conditional_stop_search_730d_20260829.json"
ENTRY_LATENCY = 4
CHECKPOINTS = (6, 12, 18, 24)
MFE_MAXES = (50.0, 100.0, 150.0, 200.0)
RETURN_MAXES = (-50.0, -100.0, -150.0, -200.0)
STALE_MINS = (0, 4, 8)
FLOW_MAXES: tuple[float | None, ...] = (None, 0.0, -0.02)
STOP_BPS = (250.0, 300.0, 400.0, 500.0)


def _rule_grid() -> list[dict[str, Any]]:
    return [
        {"arm_age": age, "mfe_max": mfe, "return_max": ret, "stale_min": stale, "flow_max": flow, "stop_bps": stop}
        for age, mfe, ret, stale, flow, stop in itertools.product(CHECKPOINTS, MFE_MAXES, RETURN_MAXES, STALE_MINS, FLOW_MAXES, STOP_BPS)
    ]


def _path_stop_row(row: dict[str, Any], frame: pd.DataFrame, rule: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    if deadline <= entry_index:
        return dict(row)
    entry = float(row["entry_price"])
    if not math.isfinite(entry) or entry <= 0:
        return dict(row)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    flow = pd.to_numeric(frame.get("flow_delta"), errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame else np.full(len(frame), np.nan)
    arm_age = int(rule["arm_age"])
    stop_bps = float(rule["stop_bps"])
    stop_price = entry * (1.0 - stop_bps / 10000.0)
    peak_mfe = 0.0
    bars_since_high = 0
    armed = False
    arm_index: int | None = None
    for current in range(entry_index, deadline + 1):
        favorable = (high[current] / entry - 1.0) * 10000.0
        if favorable > peak_mfe:
            peak_mfe = favorable
            bars_since_high = 0
        else:
            bars_since_high += 1
        bars_held = current - entry_index + 1
        if not armed and bars_held == arm_age:
            current_return = (close[current] / entry - 1.0) * 10000.0
            start = max(entry_index, current - arm_age + 1)
            flow_slice = flow[start : current + 1]
            flow_mean = float(np.nanmean(flow_slice)) if np.isfinite(flow_slice).any() else math.nan
            flow_ok = rule["flow_max"] is None or (math.isfinite(flow_mean) and flow_mean <= float(rule["flow_max"]))
            armed = bool(
                peak_mfe <= float(rule["mfe_max"])
                and current_return <= float(rule["return_max"])
                and bars_since_high >= int(rule["stale_min"])
                and flow_ok
            )
            if armed:
                arm_index = current
        # The stop is effective only after the checkpoint close.  It therefore
        # cannot inspect the remainder of the arm candle.
        if armed and arm_index is not None and current > arm_index and low[current] <= stop_price:
            bar_open = float(opens[current])
            exit_price = bar_open if bar_open <= stop_price else stop_price
            updated = dict(row)
            updated["exit_index"] = int(current)
            updated["exit_time"] = pd.Timestamp(frame.index[current]).isoformat()
            updated["bars_held"] = int(current - entry_index + 1)
            updated["exit_price"] = float(exit_price)
            gross = (exit_price / entry - 1.0) * 10000.0
            fees = float(row.get("fees_bps", 0.0))
            slip = float(row.get("slippage_bps", 0.0))
            stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
            updated["gross_return_bps"] = float(gross)
            updated["net_return_bps"] = float(gross - fees - slip - stress_bps)
            updated["stress_bps"] = stress_bps
            updated["exit_reason"] = "CONDITIONAL_STOP"
            updated["conditional_stop_armed"] = True
            updated["conditional_stop_arm_age"] = int(arm_age)
            updated["conditional_stop_arm_index"] = int(arm_index)
            updated["conditional_stop_bps"] = float(stop_bps)
            return updated
    updated = dict(row)
    updated["conditional_stop_armed"] = bool(armed)
    updated["conditional_stop_arm_age"] = int(arm_age) if armed else None
    updated["conditional_stop_arm_index"] = int(arm_index) if arm_index is not None else None
    updated["conditional_stop_bps"] = float(stop_bps) if armed else None
    return updated


def _simulate(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame], rule: dict[str, Any], *, stress: bool = False) -> list[dict[str, Any]]:
    out = [_path_stop_row(row, frames[str(row["symbol"])], rule, stress=stress) for row in rows]
    out.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    return out


def _precompute_states(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Cache path checkpoints and stop outcomes once; the rule grid is large."""
    states: list[dict[str, Any]] = []
    for row in rows:
        frame = frames[str(row["symbol"])]
        entry_index = int(row["entry_index"])
        deadline = int(row["exit_index"])
        entry = float(row["entry_price"])
        high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
        low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
        close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
        flow = pd.to_numeric(frame.get("flow_delta"), errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame else np.full(len(frame), np.nan)
        checkpoints: dict[int, dict[str, float]] = {}
        peak_mfe = 0.0
        stale = 0
        for current in range(entry_index, deadline + 1):
            favorable = (high[current] / entry - 1.0) * 10000.0
            if favorable > peak_mfe:
                peak_mfe = favorable
                stale = 0
            else:
                stale += 1
            age = current - entry_index + 1
            if age in CHECKPOINTS:
                flow_slice = flow[max(entry_index, current - age + 1) : current + 1]
                flow_mean = float(np.nanmean(flow_slice)) if np.isfinite(flow_slice).any() else math.nan
                checkpoints[age] = {
                    "mfe": float(peak_mfe),
                    "stale": float(stale),
                    "current_return": float((close[current] / entry - 1.0) * 10000.0),
                    "flow_mean": flow_mean,
                    "checkpoint_index": float(current),
                }
        stop_outcomes: dict[float, dict[str, Any]] = {}
        for stop_bps in STOP_BPS:
            stop_price = entry * (1.0 - float(stop_bps) / 10000.0)
            by_cp: dict[int, dict[str, Any]] = {}
            for age in CHECKPOINTS:
                cp = int(entry_index + age - 1)
                hit = None
                for current in range(cp + 1, deadline + 1):
                    if low[current] <= stop_price:
                        bar_open = float(opens[current])
                        exit_price = bar_open if bar_open <= stop_price else stop_price
                        hit = {
                            "exit_index": int(current),
                            "exit_price": float(exit_price),
                            "gross_return_bps": float((exit_price / entry - 1.0) * 10000.0),
                        }
                        break
                if hit is None:
                    hit = {"exit_index": deadline, "exit_price": float(row["exit_price"]), "gross_return_bps": float(row["gross_return_bps"]), "hit": False}
                else:
                    hit["hit"] = True
                fees = float(row.get("fees_bps", 0.0))
                slip = float(row.get("slippage_bps", 0.0))
                hit["net_return_bps"] = float(hit["gross_return_bps"] - fees - slip)
                by_cp[age] = hit
            stop_outcomes[float(stop_bps)] = by_cp
        states.append({"row": row, "frame": frame, "checkpoints": checkpoints, "stops": stop_outcomes})
    return states


def _rows_from_states(states: list[dict[str, Any]], rule: dict[str, Any]) -> list[dict[str, Any]]:
    age = int(rule["arm_age"])
    output: list[dict[str, Any]] = []
    for state in states:
        original = state["row"]
        row = dict(original)
        ctx = state["checkpoints"].get(age)
        armed = False
        if ctx is not None:
            flow_ok = rule["flow_max"] is None or (math.isfinite(float(ctx["flow_mean"])) and float(ctx["flow_mean"]) <= float(rule["flow_max"]))
            armed = bool(ctx["mfe"] <= float(rule["mfe_max"]) and ctx["current_return"] <= float(rule["return_max"]) and ctx["stale"] >= int(rule["stale_min"]) and flow_ok)
        outcome = state["stops"][float(rule["stop_bps"])][age] if armed else None
        if outcome is not None and bool(outcome.get("hit")):
            frame = state["frame"]
            row["exit_index"] = int(outcome["exit_index"])
            row["exit_time"] = pd.Timestamp(frame.index[int(outcome["exit_index"])]).isoformat()
            row["bars_held"] = int(outcome["exit_index"] - int(row["entry_index"]) + 1)
            row["exit_price"] = float(outcome["exit_price"])
            row["gross_return_bps"] = float(outcome["gross_return_bps"])
            row["net_return_bps"] = float(outcome["net_return_bps"])
            row["exit_reason"] = "CONDITIONAL_STOP"
        row["conditional_stop_armed"] = armed
        row["conditional_stop_arm_age"] = age if armed else None
        row["conditional_stop_bps"] = float(rule["stop_bps"]) if armed else None
        output.append(row)
    output.sort(key=lambda item: (str(item["signal_time"]), str(item["symbol"])))
    return output


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict[str, Any]]:
    return [row for row in rows if pd.Timestamp(row["signal_time"]) >= start and (end is None or pd.Timestamp(row["signal_time"]) < end)]


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    pos = values[values > 0]
    neg = values[values < 0]
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(pos.sum()) if len(pos) else 0.0,
        "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0,
        "profit_factor": float(pos.sum() / -neg.sum()) if len(neg) else None,
        "conditional_stop_count": int(sum(row.get("exit_reason") == "CONDITIONAL_STOP" for row in rows)),
    }


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, top: int = 30) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    baseline_rows = _replay(frames, base_masks, "base")
    baseline_rows.sort(key=lambda row: str(row["signal_time"]))
    if not baseline_rows:
        raise ValueError("no baseline rows")
    times = pd.DatetimeIndex(pd.to_datetime([row["signal_time"] for row in baseline_rows], utc=True))
    train_cut = times[int(len(times) * 0.50)]
    tune_cut = times[int(len(times) * 0.70)]
    train_start = times.min()
    baseline_train = _stats(_slice(baseline_rows, train_start, train_cut))
    baseline_tune = _stats(_slice(baseline_rows, train_cut, tune_cut))
    baseline_lock = _stats(_slice(baseline_rows, tune_cut))
    baseline_full = _stats(baseline_rows)
    states = _precompute_states(baseline_rows, frames)
    results: list[dict[str, Any]] = []
    for rule in _rule_grid():
        rows = _rows_from_states(states, rule)
        # Stress changes only the known round-trip cost; path/stop hits are
        # identical because the stress model is additive in bps.
        stress_rows = [dict(row, net_return_bps=float(row.get("net_return_bps", 0.0)) - 30.0, stress_bps=30.0) for row in rows]
        tr = _stats(_slice(rows, train_start, train_cut))
        tu = _stats(_slice(rows, train_cut, tune_cut))
        lo = _stats(_slice(rows, tune_cut))
        results.append({
            "rule": rule,
            "train": tr,
            "tune": tu,
            "lockbox": lo,
            "full": _stats(rows),
            "stress": _stats(stress_rows),
            "delta": {
                "train_net_bps": float(tr["net_return_bps"] - baseline_train["net_return_bps"]),
                "tune_net_bps": float(tu["net_return_bps"] - baseline_tune["net_return_bps"]),
                "lockbox_net_bps": float(lo["net_return_bps"] - baseline_lock["net_return_bps"]),
                "full_net_bps": float(_stats(rows)["net_return_bps"] - baseline_full["net_return_bps"]),
                "full_loss_bps": float(_stats(rows)["loss_bps_abs"] - baseline_full["loss_bps_abs"]),
            },
        })
    results.sort(key=lambda item: (float(item["delta"]["tune_net_bps"]), float(item["delta"]["train_net_bps"])), reverse=True)
    report = {
        "schema_version": "long_50k_conditional_stop_search_v1",
        "report": "LONG_50K_CONDITIONAL_STOP_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"entry_latency_bars": ENTRY_LATENCY, "base_horizon_bars": HORIZON_BARS, "arm": "closed checkpoint", "stop_effective": "next bar", "gap_fill": "adverse bar open", "future_fields_used": False},
        "split": {"method": "50% train / 20% tune / 30% untouched lockbox", "train_cut": train_cut.isoformat(), "tune_cut": tune_cut.isoformat(), "counts": {"train": len(_slice(baseline_rows, train_start, train_cut)), "tune": len(_slice(baseline_rows, train_cut, tune_cut)), "lockbox": len(_slice(baseline_rows, tune_cut))}},
        "baseline": {"train": baseline_train, "tune": baseline_tune, "lockbox": baseline_lock, "full": baseline_full},
        "search": {"rule_count": len(results), "selection": "train/tune ranking; lockbox untouched", "grid": {"checkpoint": CHECKPOINTS, "mfe_max": MFE_MAXES, "return_max": RETURN_MAXES, "stale_min": STALE_MINS, "flow_max": FLOW_MAXES, "stop_bps": STOP_BPS}},
        "results": results[: max(1, int(top))],
        "interpretation": "Conditional stop candidates are diagnostic until a fresh chronological validation and full controls pass. No candidate or shadow state is modified.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "split": report["split"], "baseline": report["baseline"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), top=max(1, int(args.top)))
    print("BASE", report["baseline"])
    for item in report["results"][:20]:
        print(item["rule"], "train", round(item["delta"]["train_net_bps"], 1), "tune", round(item["delta"]["tune_net_bps"], 1), "lock", round(item["delta"]["lockbox_net_bps"], 1), "full", round(item["delta"]["full_net_bps"], 1), "loss", round(item["delta"]["full_loss_bps"], 1), "stops", item["full"]["conditional_stop_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
