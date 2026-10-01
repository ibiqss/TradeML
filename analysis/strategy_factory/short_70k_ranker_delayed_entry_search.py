# -*- coding: utf-8 -*-
"""Causal delayed-entry test for the SHORT context ranker.

The underlying ranker/context choice is frozen from the training segment.  A
setup is then carried forward by a small, pre-registered number of closed bars
before the next-open entry.  This is a mechanism test, not an optimization
shortcut: every delay is evaluated through the same contract, with latency,
holdout, stress, random, walk-forward and Monte Carlo gates intact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import (  # noqa: E402
    _build_signal,
    _events,
    _select,
)
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    HORIZONS,
    SYMBOLS,
    _features,
    _scope,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
DELAYS = (0, 1, 2, 4)
# H96 is the closest robust-looking base in the existing ranker study; H48 is
# retained as a control so the delayed-entry claim is not horizon-specific.
TEST_HORIZONS = (48, 96)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_ranker_delayed_entry_h{int(horizon)}_v1",
        timeframe="1h",
        timezone="UTC",
        signal_on_closed_candle=True,
        entry_rule="signal_N_to_next_candle_N_plus_1_open",
        horizon_bars=int(horizon),
        exit_index_rule="entry_index_plus_horizon_minus_1",
        same_bar_priority="stop_before_target",
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _shift_setup(signal: pd.Series, regime_mask: pd.Series, delay: int, *, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Carry a closed-candle setup forward causally by ``delay`` bars.

    ``signal.shift(delay)`` means the decision at bar N only depends on the
    setup observed at N-delay; no future return or future feature is read.
    Requiring the regime to still be active prevents a stale setup crossing a
    classifier boundary.
    """

    carried = signal.astype(bool).shift(int(delay), fill_value=False)
    return (carried & regime_mask.astype(bool) & (signal.index >= start) & (signal.index < end)).fillna(False).astype(bool)


def _train_score(frame: pd.DataFrame, signal: pd.Series, horizon: int, split: pd.Timestamp) -> dict[str, Any]:
    events = _events(frame, signal, horizon, signal.index.min(), signal.index.max())
    train = [event for event in events if event < split]
    values: list[dict[str, float]] = []
    for timestamp in train:
        position = int(frame.index.get_loc(timestamp))
        if position + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1]); exit_price = float(frame["close"].iloc[position + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            values.append({"net_return_bps": (entry - exit_price) / entry * 10_000.0 - 20.0})
    summary = summarize_rows(values)
    return {"trade_count": int(summary.get("trade_count", 0)), "net_bps": float(summary.get("net_return_bps", 0.0))}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    selections: dict[str, dict[str, Any]] = {}
    base_signals: dict[tuple[str, int, str], pd.Series] = {}
    for regime in REGIMES:
        selections[regime] = {}
        for horizon in TEST_HORIZONS:
            picks: dict[str, dict[str, Any]] = {}
            for symbol, frame in frames.items():
                regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                choice = _select(frame, regime_mask, _features(frame), horizon=horizon, start=start, split=split, end=end)
                if not choice:
                    continue
                picks[symbol] = {key: value for key, value in choice.items() if key != "train"}
                original = _build_signal(frame, regime_mask, _features(frame), choice, start=start, end=end, horizon=horizon)
                base_signals[(regime, horizon, symbol)] = original
            selections[regime][str(horizon)] = picks

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"base": "ranker_context_gate", "delays": list(DELAYS), "horizons": list(TEST_HORIZONS), "selection": "train_only"})
    validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        for horizon in TEST_HORIZONS:
            for delay in DELAYS:
                signals: dict[str, pd.Series] = {}
                train_scores: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    original = base_signals.get((regime, horizon, symbol), pd.Series(False, index=frame.index))
                    delayed = _shift_setup(original, regime_mask, delay, start=start, end=end)
                    signals[symbol] = delayed
                    train_scores[symbol] = _train_score(frame, delayed, horizon, split)
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_ranker_delayed_entry_{regime}_{horizon}_d{delay}",
                    candidate_id="SHORT_70K_RANKER_DELAYED_ENTRY_RESEARCH",
                    candidate_version="short_70k_ranker_delayed_entry_v1",
                    sleeve="regime_short_research",
                    side="SHORT",
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    recent_days=120,
                    holdout_days=max(1, int(round(scope_days * 0.30))),
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260901,
                    base_latency_bars=0,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "family": "causal_ml_ranker_delayed_setup_entry",
                    "regime": regime,
                    "horizon_bars": int(horizon),
                    "setup_delay_bars": int(delay),
                    "base_family": "causal_ml_ranker_context_gate",
                    "selection": "base_ranker_and_context_train_only; delay_pre_registered",
                    "train_scores": train_scores,
                    "target_net_return_bps": TARGET_BPS,
                    "target_is_not_acceptance_gate": True,
                }
                validations.append(result)
    return {
        "schema_version": "short_70k_ranker_delayed_entry_v1",
        "report": "SHORT_70K_RANKER_DELAYED_ENTRY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "search_policy": {"base": "causal_ml_ranker_context_gate", "delays": list(DELAYS), "horizons": list(TEST_HORIZONS), "selection": "train_only", "target_bps_per_regime": TARGET_BPS, "no_promotion": True},
        "selected_base_by_regime": selections,
        "canonical_validation": validations,
        "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"selected": selections, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime"), x.get("mechanism_research", {}).get("horizon_bars"), x.get("mechanism_research", {}).get("setup_delay_bars")) for x in validations], "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_ranker_delayed_entry_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}); recent = result.get("pooled", {}).get("recent_120d", {}); hold = result.get("pooled", {}).get("holdout", {}); meta = result.get("mechanism_research", {})
        print(meta.get("regime"), meta.get("horizon_bars"), "delay", meta.get("setup_delay_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(recent.get("net_return_bps") or 0.0), 1), round(float(hold.get("net_return_bps") or 0.0), 1), result.get("status"), result.get("hard_failures"))


if __name__ == "__main__":
    main()
