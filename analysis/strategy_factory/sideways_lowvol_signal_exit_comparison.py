# -*- coding: utf-8 -*-
"""Research-only four-way signal/exit comparison for SIDEWAYS_LOWVOL.

The comparison is deliberately not a strategy candidate and never writes a
blueprint, active config, or shadow bundle.  It answers one narrow question:

1. the currently observed signal with the fixed 72-bar exit;
2. the same signal with a causal next-closed-bar confirmation;
3. the raw signal with a mechanism-aware exit;
4. both the confirmation and the mechanism-aware exit.

The mechanism exit has two layers:

* a 2.5 ATR emergency stop placed at entry;
* after a short grace period, a two-bar thesis invalidation requiring the
  price to lose the signal low together with premium/flow/regime failure.

The rules are intentionally pre-registered in this module.  They are a
diagnostic comparison, not a tuning loop and not a promotion gate.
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

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.pure_long_context_target_search import context_long_motifs
from analysis.strategy_factory.research_experiment import (
    ExitSpec,
    _is_contiguous,
    _timeframe_delta,
    classify_regimes,
    replay_events,
    summarize_rows,
)
from analysis.strategy_factory.sideways_lowvol_context_research import context_frame


ROOT = Path(__file__).resolve().parents[2]
REPORT_VERSION = "sideways_lowvol_signal_exit_comparison_v1"
REGIME_ID = "SIDEWAYS_LOWVOL"
SYMBOLS = ("ETH", "SOL")
HORIZON_BARS = 72
COOLDOWN_BARS = 24
RECENT_DAYS = 120
HOLDOUT_DAYS = 180
RANDOM_RUNS = 250
RANDOM_SEED = 20260813
FEE_BPS = 20.0
STRESS_EXTRA_BPS = 30.0


def _state_entry(condition: pd.Series, cooldown_bars: int = COOLDOWN_BARS) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(int(cooldown_bars), min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _atr14(frame: pd.DataFrame) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(14, min_periods=14).mean()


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


def _signals(frame: pd.DataFrame, regime: pd.DataFrame) -> dict[str, pd.Series]:
    motif = next(item for item in context_long_motifs() if item.name == "premium_discount_reclaim_long")
    scope = (frame.index >= frame.index.max() - pd.Timedelta(days=730)) & (frame.index <= frame.index.max())
    base_condition = motif.fn(frame).fillna(False).astype(bool) & regime["regime_id"].eq(REGIME_ID) & scope
    pure = _state_entry(base_condition)

    # The signal on N is confirmed only by information known at N+1 close;
    # the actual entry is therefore N+2 open.  This is causal and explicit.
    confirmation = (
        pure.shift(1).fillna(False)
        & frame["close"].gt(frame["close"].shift(1))
        & frame["premium_delta4"].gt(0.0)
        & frame["delta_ratio"].ge(0.0)
        & frame["close_location"].ge(0.50)
        & regime["regime_id"].eq(REGIME_ID)
    )
    confirmed = _state_entry(confirmation)
    return {"pure_signal": pure, "fake_filter": confirmed}


def _metadata(row: dict[str, Any], symbol: str, variant: str) -> dict[str, Any]:
    row.update(
        {
            "symbol": symbol,
            "candidate_id": f"DIAGNOSTIC_{variant.upper()}",
            "candidate_version": REPORT_VERSION,
            "regime_id": REGIME_ID,
            "sleeve": "sideways_lowvol_research",
        }
    )
    return row


def _mechanism_replay(frame: pd.DataFrame, regime: pd.DataFrame, signal_indices: Iterable[int], variant: str) -> list[dict[str, Any]]:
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
        if not math.isfinite(entry) or entry <= 0 or not math.isfinite(atr) or atr <= 0:
            continue

        signal_low = float(lows[signal_index])
        signal_premium = float(frame["premium_z96"].iloc[signal_index]) if pd.notna(frame["premium_z96"].iloc[signal_index]) else math.nan
        emergency_stop = entry - 2.5 * atr
        bad_streak = 0
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        favorable: list[float] = []
        adverse: list[float] = []

        for current_index in range(entry_index, deadline + 1):
            high = float(highs[current_index])
            low = float(lows[current_index])
            close = float(closes[current_index])
            favorable.append((high - entry) / entry * 10000.0)
            adverse.append((low - entry) / entry * 10000.0)

            # The emergency protection exists from the first entry candle.
            if low <= emergency_stop:
                exit_index = current_index
                exit_price = float(opens[current_index]) if opens[current_index] <= emergency_stop else emergency_stop
                exit_reason = "HARD_STOP"
                break

            # Thesis invalidation is deliberately conjunctive.  A premium or
            # flow wobble alone is not enough to kill a late-running winner.
            invalidation = False
            if current_index >= entry_index + 12:
                regime_bad = str(regime["regime_id"].iloc[current_index]) != REGIME_ID
                price_bad = close < signal_low
                premium_bad = (
                    math.isfinite(signal_premium)
                    and pd.notna(frame["premium_z96"].iloc[current_index])
                    and float(frame["premium_z96"].iloc[current_index]) < signal_premium - 0.25
                    and float(frame["premium_delta4"].iloc[current_index]) <= 0.0
                )
                flow_bad = (
                    pd.notna(frame["delta_ratio"].iloc[current_index])
                    and float(frame["delta_ratio"].iloc[current_index]) < -0.03
                    and float(frame["close_location"].iloc[current_index]) < 0.45
                )
                invalidation = bool(
                    (price_bad and premium_bad)
                    or (price_bad and flow_bad)
                    or (price_bad and regime_bad)
                )
            bad_streak = bad_streak + 1 if invalidation else 0
            if bad_streak >= 2:
                exit_index = current_index
                exit_price = close
                exit_reason = "THESIS_INVALIDATION"
                break

        gross_bps = (exit_price - entry) / entry * 10000.0
        net_bps = gross_bps - FEE_BPS
        rows.append(
            _metadata(
                {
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
                    "net_return_bps": float(net_bps),
                    "leverage": 1.0,
                    "margin_gross_return_bps": float(gross_bps),
                    "margin_return_bps": float(net_bps),
                    "margin_return_pct": float(net_bps / 100.0),
                    "fees_bps": 10.0,
                    "slippage_bps": 10.0,
                    "stress_bps": 0.0,
                    "exit_reason": exit_reason,
                    "initial_stop_price": emergency_stop,
                    "final_stop_price": emergency_stop,
                    "mfe_bps": float(max(favorable)),
                    "mae_bps": float(min(adverse)),
                    "time_to_mfe_bars": int(np.argmax(favorable)) + 1,
                    "time_to_mae_bars": int(np.argmin(adverse)) + 1,
                    "scenario": "base",
                    "engine": "context_mechanism_comparison_v1",
                    "execution_profile_id": "closed_candle_next_open_context_mechanism_v1",
                    "execution_profile_hash": "diagnostic",
                    "exit_spec": "mechanism_2_5atr_conjunctive_2bar",
                },
                str(frame.attrs.get("symbol", "UNKNOWN")),
                variant,
            )
        )
    return rows


def _period_rows(rows: list[dict[str, Any]], days: int) -> list[dict[str, Any]]:
    if not rows:
        return []
    end = max(pd.Timestamp(row["signal_time"]) for row in rows)
    start = end - pd.Timedelta(days=days)
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _monte_carlo(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row["net_return_bps"]) for row in rows], dtype=float)
    if len(values) < 2:
        return {"status": "INSUFFICIENT", "p05_final_bps": None, "p50_final_bps": None, "runs": RANDOM_RUNS}
    rng = np.random.default_rng(RANDOM_SEED)
    paths = rng.choice(values, size=(RANDOM_RUNS, len(values)), replace=True).sum(axis=1)
    p05 = float(np.percentile(paths, 5))
    return {"status": "PASS" if p05 > 0 else "FAIL", "p05_final_bps": p05, "p50_final_bps": float(np.percentile(paths, 50)), "runs": RANDOM_RUNS, "seed": RANDOM_SEED}


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_rows(rows)
    deep = [row for row in rows if float(row.get("net_return_bps", 0.0)) <= -500.0]
    summary["deep_loss_count"] = len(deep)
    summary["deep_loss_net_bps"] = float(sum(float(row["net_return_bps"]) for row in deep))
    summary["exit_reasons"] = {
        reason: sum(1 for row in rows if row.get("exit_reason") == reason)
        for reason in sorted({str(row.get("exit_reason")) for row in rows})
    }
    return summary


def _stress_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stressed: list[dict[str, Any]] = []
    for row in rows:
        copy_row = copy.deepcopy(row)
        copy_row["scenario"] = "stress"
        copy_row["stress_bps"] = STRESS_EXTRA_BPS
        copy_row["net_return_bps"] = float(copy_row["net_return_bps"]) - STRESS_EXTRA_BPS
        copy_row["margin_return_bps"] = float(copy_row.get("margin_return_bps", copy_row["net_return_bps"])) - STRESS_EXTRA_BPS
        stressed.append(copy_row)
    return stressed


def _variant_report(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: row["signal_time"])
    recent = _period_rows(rows, RECENT_DAYS)
    holdout = _period_rows(rows, HOLDOUT_DAYS)
    stress_rows = _stress_rows(rows)
    return {
        "variant": name,
        "entry_model": "pure_closed_candle_next_open" if name in {"pure_signal", "mechanism_exit"} else "next_closed_bar_confirmation_then_next_open",
        "exit_model": "fixed_72_max_time" if name in {"pure_signal", "fake_filter"} else "2.5_atr_emergency_plus_conjunctive_thesis_invalidation",
        "pooled": {
            "full": _summary(rows),
            "recent_120d": _summary(recent),
            "holdout_180d": _summary(holdout),
            "stress": _summary(stress_rows),
        },
        "monte_carlo_recent": _monte_carlo(recent),
        "trades": rows,
    }


def run_comparison(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    regimes: dict[str, pd.DataFrame] = {}
    signals: dict[str, dict[str, pd.Series]] = {}
    for symbol in symbols:
        frames[symbol], regimes[symbol] = _load_frame(symbol)
        signals[symbol] = _signals(frames[symbol], regimes[symbol])

    profile = ExecutionProfile(
        profile_id="closed_candle_next_open_context_fixed_horizon_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
    )
    exit_spec = ExitSpec(name="fixed_72", horizon_bars=HORIZON_BARS)
    rows_by_variant: dict[str, list[dict[str, Any]]] = {"pure_signal": [], "fake_filter": [], "mechanism_exit": [], "both": []}

    for symbol in symbols:
        frame = frames[symbol]
        regime = regimes[symbol]
        base_indices = np.flatnonzero(signals[symbol]["pure_signal"].to_numpy(bool)).tolist()
        confirmed_indices = np.flatnonzero(signals[symbol]["fake_filter"].to_numpy(bool)).tolist()
        for variant, indices in (("pure_signal", base_indices), ("fake_filter", confirmed_indices)):
            replayed = replay_events(frame, indices, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=0, scenario="base", timeframe="1h")
            for row in replayed:
                _metadata(row, symbol, variant)
            rows_by_variant[variant].extend(replayed)
        rows_by_variant["mechanism_exit"].extend(_mechanism_replay(frame, regime, base_indices, "mechanism_exit"))
        rows_by_variant["both"].extend(_mechanism_replay(frame, regime, confirmed_indices, "both"))

    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_SIGNAL_EXIT_COMPARISON",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME_ID,
        "symbols": list(symbols),
        "timeframe": "1h",
        "scope_days": 730,
        "pre_registered_rules": {
            "cooldown_bars": COOLDOWN_BARS,
            "confirmation": "base_signal_N + close_N_plus_1_above_previous + premium_delta4_positive + delta_nonnegative + close_location_ge_0_50; entry_N_plus_2_open",
            "emergency_stop": "2.5_ATR_from_entry",
            "thesis_invalidation": "after_12_bars, two consecutive bars of price_below_signal_low plus premium_or_flow_or_regime_failure",
            "max_horizon_bars": HORIZON_BARS,
        },
        "variants": {name: _variant_report(name, rows) for name, rows in rows_by_variant.items()},
        "interpretation": {
            "not_a_candidate": True,
            "observation": "The four variants are compared under one research contract; any improvement must survive independent validation before promotion.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_signal_exit_comparison_20260826_v1.json")
    args = parser.parse_args()
    report = run_comparison(tuple(str(item).upper() for item in args.symbols))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, variant in report["variants"].items():
        full = variant["pooled"]["full"]
        print(name, "trades=", full["trade_count"], "net_bps=", round(full["net_return_bps"], 1), "pf=", full["pf"], "deep=", full["deep_loss_count"])
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
