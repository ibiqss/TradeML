# -*- coding: utf-8 -*-
"""Train-only per-symbol SHORT router screen, split by regime.

This is a compact discovery pass over the wider OHLCV/OI universe.  It does
not select on full-sample returns: each symbol/regime chooses one of the
pre-registered mechanisms and horizon using only the first 70% of the
730-day window, then reports the untouched holdout.  The resulting artifact is
exploratory and must not be promoted without a follow-up contract replay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.research_experiment import (
    ExitSpec,
    _non_overlapping_signal_indices,
    classify_regimes,
    replay_events,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_wide_universe_contract_search import (
    HORIZONS,
    REGIMES,
    SYMBOLS,
    _families,
    _load,
)


SCOPE_DAYS = 730


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_wide_router_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "oi"),
    )


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_rows(rows)
    return {
        "trades": summary.get("trade_count"),
        "net_bps": summary.get("net_return_bps"),
        "avg_bps": summary.get("avg_return_bps"),
        "pf": summary.get("pf"),
        "max_dd_bps": summary.get("max_dd_bps"),
        "win_rate": summary.get("win_rate"),
    }


def _window(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) < end]


def _replay(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    regime_table = frame.attrs.get("_contract_regime_table")
    if not isinstance(regime_table, pd.DataFrame) or not regime_table.index.equals(frame.index):
        regime_table = classify_regimes(frame, timeframe="1h")
    raw = [int(i) for i in np.flatnonzero((signal & (frame.index >= start) & (frame.index < end)).to_numpy())]
    eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=horizon)
    rows = replay_events(frame, eligible, side="SHORT", profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), timeframe="1h")
    return rows


def run(*, scope_days: int = SCOPE_DAYS, regimes: tuple[str, ...] = REGIMES, min_train_trades: int = 20) -> dict[str, Any]:
    frames = {symbol: _load(symbol) for symbol in SYMBOLS}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    families = _families()
    output: dict[str, Any] = {}
    for regime in regimes:
        choices: dict[str, Any] = {}
        selected_full_rows: list[dict[str, Any]] = []
        selected_train_rows: list[dict[str, Any]] = []
        selected_hold_rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            regime_table = frame.attrs.get("_contract_regime_table")
            if not isinstance(regime_table, pd.DataFrame) or not regime_table.index.equals(frame.index):
                regime_table = classify_regimes(frame, timeframe="1h")
            mask = pd.Series(True, index=frame.index) if regime == "ALL_CONTEXT" else regime_table["regime_id"] == regime
            best: dict[str, Any] | None = None
            for family in families:
                raw_signal = family.signal(frame).fillna(False).astype(bool) & mask.fillna(False)
                for horizon in HORIZONS:
                    # Replay separately by period so no full-sample value can
                    # influence the train-only choice.
                    train_rows = _replay(frame, raw_signal, horizon, start, split)
                    hold_rows = _replay(frame, raw_signal, horizon, split, end)
                    if len(train_rows) < int(min_train_trades):
                        continue
                    train_stats = _stats(train_rows)
                    full_rows = train_rows + hold_rows
                    candidate = {
                        "family": family.name,
                        "description": family.description,
                        "horizon_bars": horizon,
                        "train": train_stats,
                        "holdout": _stats(hold_rows),
                        "full": _stats(full_rows),
                    }
                    score = float(train_stats.get("net_bps") or -1e18)
                    if best is None or score > float(best.get("train", {}).get("net_bps") or -1e18):
                        best = candidate
                        best["_train_rows"] = train_rows
                        best["_hold_rows"] = hold_rows
            if best is None:
                choices[symbol] = {"status": "INSUFFICIENT_TRAIN", "selected": None}
                continue
            train_rows = best.pop("_train_rows")
            hold_rows = best.pop("_hold_rows")
            choices[symbol] = {"status": "SELECTED_TRAIN_ONLY", "selected": best}
            selected_train_rows.extend(train_rows)
            selected_hold_rows.extend(hold_rows)
            selected_full_rows.extend(train_rows + hold_rows)
        train = _stats(selected_train_rows)
        hold = _stats(selected_hold_rows)
        full = _stats(selected_full_rows)
        output[regime] = {
            "selected_by_symbol": choices,
            "pooled": {"train": train, "holdout": hold, "full": full},
            "equal_weight_symbol_net_bps": float(np.mean([
                float(item.get("selected", {}).get("full", {}).get("net_bps") or 0.0)
                for item in choices.values() if item.get("selected")
            ]) if any(item.get("selected") for item in choices.values()) else 0.0),
            "selection": "train_only_net_bps_with_minimum_train_trades",
            "min_train_trades": int(min_train_trades),
        }
    return {
        "schema_version": "short_70k_wide_regime_router_screen_v1",
        "report": "SHORT_70K_WIDE_REGIME_ROUTER_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat(), "regimes": list(regimes)},
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"},
        "results_by_regime": output,
        "report_hash": canonical_hash(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--regimes", nargs="+", default=list(REGIMES))
    parser.add_argument("--save", default="analysis/reports/short_70k_wide_regime_router_screen_1h_730d_20260831.json")
    args = parser.parse_args()
    regimes = tuple(str(item).upper() for item in args.regimes)
    bad = [item for item in regimes if item not in REGIMES]
    if bad:
        parser.error(f"unsupported regime(s): {', '.join(bad)}")
    report = run(scope_days=max(60, int(args.scope_days)), regimes=regimes, min_train_trades=max(1, int(args.min_train_trades)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path}")
    for regime, value in report["results_by_regime"].items():
        print(regime, value["pooled"])


if __name__ == "__main__":
    main()
