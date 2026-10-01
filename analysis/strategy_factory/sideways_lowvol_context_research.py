# -*- coding: utf-8 -*-
"""Canonical SIDEWAYS_LOWVOL research with futures/cross-asset context.

This lab reuses the pre-registered premium, basis, funding and peer-context
mechanisms from ``pure_long_context_target_search`` but evaluates them on the
canonical regime and the contract-native replay engine.  It is research-only:
no blueprint, candidate registry, shadow bundle or live file is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import (  # noqa: E402
    context_frame,
    context_long_motifs,
)
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ENGINE_ID,
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)


DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")
REPORT_VERSION = "sideways_lowvol_context_research_v2"
EXIT_GRID = (8, 16, 24, 48, 72)


def _state_entry(condition: pd.Series, cooldown_bars: int = 24) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(int(cooldown_bars), min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _load_frames(symbols: tuple[str, ...]) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames: dict[str, pd.DataFrame] = {}
    end: pd.Timestamp | None = None
    for symbol in symbols:
        frame = context_frame(symbol).copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
        regime_table = classify_regimes(frame, timeframe="1h")
        frame.attrs["_contract_regime_table"] = regime_table
        frame.attrs["symbol"] = symbol
        frame.attrs["timeframe"] = "1h"
        frames[symbol] = frame
        end = frame.index.max() if end is None else min(end, frame.index.max())
    if not frames or end is None:
        raise ValueError("no context frames available")
    return frames, end - pd.Timedelta(days=730), end


def _exit_spec(horizon: int, *, protected: bool = False) -> ExitSpec:
    if protected:
        return ExitSpec(
            name=f"protected_2atr_1r_{int(horizon)}",
            horizon_bars=int(horizon),
            stop_atr_mult=2.0,
            target_rr=1.0,
        )
    return ExitSpec(name=f"fixed_{int(horizon)}", horizon_bars=int(horizon))


def _evaluate_motif(
    motif: Any,
    symbols: tuple[str, ...],
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    horizon: int,
    confirmation_delay: int = 0,
    protected_exit: bool = False,
) -> dict[str, Any]:
    signals: dict[str, pd.Series] = {}
    for symbol in symbols:
        frame = frames[symbol]
        regime = frame.attrs["_contract_regime_table"]["regime_id"]
        base = motif.fn(frame).fillna(False).astype(bool).shift(int(confirmation_delay)).fillna(False)
        # A signal is a state entry, not every bar on which the context stays
        # extreme.  This fixed 24-bar cooldown is part of this research
        # contract and prevents overlapping pseudo-trades.
        signals[symbol] = _state_entry(
            base & (regime == "SIDEWAYS_LOWVOL") & (frame.index >= scope_start) & (frame.index <= scope_end),
            cooldown_bars=24,
        )
    profile = ExecutionProfile(
        profile_id="closed_candle_next_open_context_fixed_horizon_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        required_context=("ohlcv",),
    )
    snapshots = {
        symbol: hashlib.sha256(
            pd.util.hash_pandas_object(frames[symbol][["open", "high", "low", "close"]], index=True)
            .to_numpy()
            .tobytes()
        ).hexdigest()
        for symbol in symbols
    }
    spec = ExperimentSpec(
        experiment_id=f"sideways_lowvol_context_{motif.name}_h{int(horizon)}",
        candidate_id=f"SIDEWAYS_CONTEXT_{motif.name.upper()}",
        candidate_version=REPORT_VERSION,
        sleeve="sideways_lowvol_research",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=symbols,
        execution_profile=profile,
        exit_spec=_exit_spec(horizon, protected=protected_exit),
        data_snapshot_id=canonical_hash(snapshots),
        context_snapshot_id="premium_basis_funding_cross_asset_context_v1",
        holdout_days=180,
        recent_days=120,
        random_runs=250,
    )
    result = evaluate_experiment(frames, signals, spec)
    result["motif"] = {
        "name": motif.name,
        "mechanism": motif.mechanism,
        "cooldown_bars": 24,
        "confirmation_delay_bars": int(confirmation_delay),
        "protected_exit": bool(protected_exit),
    }
    result["scope"] = {
        "scope_days": 730,
        "scope_start": scope_start.isoformat(),
        "scope_end": scope_end.isoformat(),
        "regime": "SIDEWAYS_LOWVOL",
    }
    return result


def run_research(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    motif_names: tuple[str, ...] = (),
    horizons: tuple[int, ...] = EXIT_GRID,
    confirmation_delays: tuple[int, ...] = (0,),
    protected_exit: bool = False,
) -> dict[str, Any]:
    frames, scope_start, scope_end = _load_frames(symbols)
    motifs = [item for item in context_long_motifs() if not motif_names or item.name in set(motif_names)]
    results = [
        _evaluate_motif(motif, symbols, frames, scope_start, scope_end, int(horizon), int(delay), protected_exit)
        for motif in motifs
        for horizon in horizons
        for delay in confirmation_delays
    ]
    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_CONTEXT_RESEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "engine": ENGINE_ID,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": 730,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": 180,
            "regime": "SIDEWAYS_LOWVOL",
        },
        "context": ["premium_index", "mark_index_basis", "funding", "cross_asset_relative"],
        "search_policy": {
            "motifs": "pre_registered_context_long_motifs",
            "cooldown_bars": 24,
            "shortlist_basis": "none; all selected motifs are evaluated under the same contract",
            "no_promotion": True,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--motif", action="append", default=[])
    parser.add_argument("--horizon", action="append", type=int, default=[])
    parser.add_argument("--confirmation-delay", action="append", type=int, default=[])
    parser.add_argument("--protected-exit", action="store_true")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_context_research_20260825_v1.json")
    args = parser.parse_args()
    report = run_research(
        symbols=tuple(str(item).upper() for item in args.symbols),
        motif_names=tuple(str(item) for item in args.motif),
        horizons=tuple(args.horizon) if args.horizon else EXIT_GRID,
        confirmation_delays=tuple(args.confirmation_delay) if args.confirmation_delay else (0,),
        protected_exit=bool(args.protected_exit),
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
