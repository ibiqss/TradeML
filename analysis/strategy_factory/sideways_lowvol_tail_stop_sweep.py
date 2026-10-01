# -*- coding: utf-8 -*-
"""Research-only stop-tail sweep for the SIDEWAYS_LOWVOL LONG diagnostic.

This does not select or promote a strategy.  It compares pre-registered
emergency-stop widths against the unprotected 72-bar baseline so deep losses
can be reduced without silently changing the signal mechanism.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.research_experiment import _is_contiguous, _timeframe_delta, classify_regimes, summarize_rows
from analysis.strategy_factory.sideways_lowvol_context_research import context_frame
from analysis.strategy_factory.sideways_lowvol_signal_exit_comparison import (
    HORIZON_BARS,
    REGIME_ID,
    _atr14,
    _metadata,
    _monte_carlo,
    _period_rows,
    _signals,
)


REPORT_VERSION = "sideways_lowvol_tail_stop_sweep_v1"
FEE_BPS = 20.0
STRESS_EXTRA_BPS = 30.0
SYMBOLS = ("ETH", "SOL")


def _load_frame(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = context_frame(symbol).copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index()
    regime = classify_regimes(frame, timeframe="1h")
    frame["_comparison_atr14"] = _atr14(frame)
    frame.attrs["_contract_regime_table"] = regime
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = "1h"
    return frame, regime


def _replay_with_stop(frame: pd.DataFrame, signal_indices: Iterable[int], variant: str, *, mode: str, value: float) -> list[dict[str, Any]]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for raw_signal_index in signal_indices:
        signal_index = int(raw_signal_index)
        entry_index = signal_index + 1
        deadline = entry_index + HORIZON_BARS - 1
        if entry_index >= len(frame) or deadline >= len(frame):
            continue
        if not _is_contiguous(index, entry_index, deadline, _timeframe_delta("1h")):
            continue
        entry = float(opens[entry_index])
        atr = float(frame["_comparison_atr14"].iloc[signal_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        if mode == "fixed_bps":
            stop = entry * (1.0 - float(value) / 10000.0)
        elif mode == "atr":
            if not math.isfinite(atr) or atr <= 0:
                continue
            stop = entry - float(value) * atr
        else:
            raise ValueError(f"unknown stop mode: {mode}")

        exit_index = deadline
        exit_price = float(closes[deadline])
        reason = "MAX_TIME"
        favorable: list[float] = []
        adverse: list[float] = []
        for current_index in range(entry_index, deadline + 1):
            high = float(highs[current_index])
            low = float(lows[current_index])
            favorable.append((high - entry) / entry * 10000.0)
            adverse.append((low - entry) / entry * 10000.0)
            if low <= stop:
                exit_index = current_index
                exit_price = float(opens[current_index]) if opens[current_index] <= stop else stop
                reason = "HARD_STOP"
                break

        gross_bps = (exit_price - entry) / entry * 10000.0
        row = {
            "side": "LONG",
            "signal_time": index[signal_index].isoformat(),
            "entry_time": index[entry_index].isoformat(),
            "exit_time": index[exit_index].isoformat(),
            "signal_index": signal_index,
            "entry_index": entry_index,
            "exit_index": exit_index,
            "entry_latency_bars": 0,
            "bars_held": int(exit_index - entry_index + 1),
            "entry_price": entry,
            "exit_price": exit_price,
            "gross_return_bps": float(gross_bps),
            "net_return_bps": float(gross_bps - FEE_BPS),
            "leverage": 1.0,
            "margin_gross_return_bps": float(gross_bps),
            "margin_return_bps": float(gross_bps - FEE_BPS),
            "margin_return_pct": float((gross_bps - FEE_BPS) / 100.0),
            "fees_bps": 10.0,
            "slippage_bps": 10.0,
            "stress_bps": 0.0,
            "exit_reason": reason,
            "initial_stop_price": stop,
            "final_stop_price": stop,
            "mfe_bps": float(max(favorable)),
            "mae_bps": float(min(adverse)),
            "time_to_mfe_bars": int(np.argmax(favorable)) + 1,
            "time_to_mae_bars": int(np.argmin(adverse)) + 1,
            "scenario": "base",
            "engine": "tail_stop_sweep_v1",
            "execution_profile_id": "closed_candle_next_open_fixed_horizon_stop_sweep_v1",
            "execution_profile_hash": "diagnostic",
            "exit_spec": f"{mode}_{value}",
        }
        rows.append(_metadata(row, str(frame.attrs.get("symbol", "UNKNOWN")), variant))
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = summarize_rows(rows)
    deep = [row for row in rows if float(row["net_return_bps"]) <= -500.0]
    result["deep_loss_count"] = len(deep)
    result["deep_loss_net_bps"] = float(sum(float(row["net_return_bps"]) for row in deep))
    result["exit_reasons"] = {reason: sum(1 for row in rows if row.get("exit_reason") == reason) for reason in sorted({str(row.get("exit_reason")) for row in rows})}
    return result


def _stress(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        copy_row = copy.deepcopy(row)
        copy_row["scenario"] = "stress"
        copy_row["stress_bps"] = STRESS_EXTRA_BPS
        copy_row["net_return_bps"] = float(copy_row["net_return_bps"]) - STRESS_EXTRA_BPS
        copy_row["margin_return_bps"] = float(copy_row["margin_return_bps"]) - STRESS_EXTRA_BPS
        result.append(copy_row)
    return result


def _variant(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: row["signal_time"])
    recent = _period_rows(rows, 120)
    holdout = _period_rows(rows, 180)
    return {
        "variant": name,
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_180d": _summary(holdout),
        "stress": _summary(_stress(rows)),
        "monte_carlo_recent": _monte_carlo(recent),
        "trades": rows,
    }


def run_sweep(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    regimes: dict[str, pd.DataFrame] = {}
    signals: dict[str, dict[str, pd.Series]] = {}
    for symbol in symbols:
        frames[symbol], regimes[symbol] = _load_frame(symbol)
        signals[symbol] = _signals(frames[symbol], regimes[symbol])

    stop_grid = (
        ("fixed_500bps", "fixed_bps", 500.0),
        ("fixed_700bps", "fixed_bps", 700.0),
        ("fixed_900bps", "fixed_bps", 900.0),
        ("atr_3_5", "atr", 3.5),
        ("atr_5_0", "atr", 5.0),
    )
    rows_by_variant: dict[str, list[dict[str, Any]]] = {"pure_unprotected": []}
    for name, mode, value in stop_grid:
        rows_by_variant[name] = []
    rows_by_variant["fake_filter_fixed_700bps"] = []

    for symbol in symbols:
        frame = frames[symbol]
        base = np.flatnonzero(signals[symbol]["pure_signal"].to_numpy(bool)).tolist()
        confirmed = np.flatnonzero(signals[symbol]["fake_filter"].to_numpy(bool)).tolist()
        # Baseline is emitted by the same fixed-horizon logic used in the
        # four-way comparison report; the stop sweep focuses on the tail.
        for mode, value, name in [("fixed_bps", 100000.0, "pure_unprotected")]:
            rows_by_variant[name].extend(_replay_with_stop(frame, base, name, mode=mode, value=value))
        for name, mode, value in stop_grid:
            rows_by_variant[name].extend(_replay_with_stop(frame, base, name, mode=mode, value=value))
        rows_by_variant["fake_filter_fixed_700bps"].extend(_replay_with_stop(frame, confirmed, "fake_filter_fixed_700bps", mode="fixed_bps", value=700.0))

    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_TAIL_STOP_SWEEP",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME_ID,
        "symbols": list(symbols),
        "rules": {
            "horizon_bars": HORIZON_BARS,
            "fee_bps_round_trip": FEE_BPS,
            "stop_grid": ["fixed_500bps", "fixed_700bps", "fixed_900bps", "atr_3_5", "atr_5_0"],
            "deep_loss_threshold_bps": -500.0,
        },
        "variants": {name: _variant(rows, name) for name, rows in rows_by_variant.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_tail_stop_sweep_20260826_v1.json")
    args = parser.parse_args()
    report = run_sweep(tuple(str(item).upper() for item in args.symbols))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, variant in report["variants"].items():
        full = variant["full"]
        print(name, "trades=", full["trade_count"], "net_bps=", round(full["net_return_bps"], 1), "pf=", full["pf"], "deep=", full["deep_loss_count"])
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
