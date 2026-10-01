# -*- coding: utf-8 -*-
"""Canonical gate validation for the strongest Transition LONG ranker gate.

The score model and threshold are trained on the first 70% of the 730-day
scope.  The peer-support gate is fixed before validation.  This script is
research-only and never writes candidate, bundle, approval, or live files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, _features  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"


def _target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    close = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (close - entry) / entry * 10_000.0 - 20.0


def _gate(frame: pd.DataFrame, name: str) -> pd.Series:
    gates = {
        "peer_nonnegative": frame["peer_basket_return_24"] >= 0.0,
        "relative_nonnegative": frame["relative_strength_24"] >= 0.0,
        "flow_nonnegative": frame["flow_delta"] >= 0.0,
        # Small, predeclared context-strength variants.  These are not
        # fitted on the evaluation window; they only ask whether the peer
        # basket is meaningfully positive at the closed signal candle.
        "peer_strong_10": frame["peer_basket_return_24"] >= 0.0010,
        "peer_strong_25": frame["peer_basket_return_24"] >= 0.0025,
        "flow_peer": (frame["flow_delta"] >= 0.0) & (frame["peer_basket_return_24"] >= 0.0),
        "flow_peer_oi_up": (frame["flow_delta"] >= 0.0) & (frame["peer_basket_return_24"] >= 0.0) & (frame["oi_pct_6"] >= 0.0),
        "flow_peer_oi_stable": (frame["flow_delta"] >= 0.0) & (frame["peer_basket_return_24"] >= 0.0) & (frame["oi_pct_6"] >= -0.005),
        "flow_relative": (frame["flow_delta"] >= 0.0) & (frame["relative_strength_24"] >= 0.0),
        "peer_rel_strong": (frame["peer_basket_return_24"] >= 0.0) & (frame["relative_strength_24"] >= 0.0010),
        "peer_relative": (frame["peer_basket_return_24"] >= 0.0) & (frame["relative_strength_24"] >= 0.0),
        "sponsored_reclaim": (frame["flow_delta"] >= 0.0) & (frame["taker_buy_ratio"] >= 0.50) & (frame["oi_pct_6"] >= -0.01) & (frame["peer_basket_return_24"] >= 0.0),
        "accepted_context": (frame["flow_delta"] >= 0.0) & (frame["peer_basket_return_24"] >= 0.0) & (frame["relative_strength_24"] >= 0.0) & (frame["close"] > frame["ema24"]) & (frame["close_location"] >= 0.55),
    }
    if name not in gates:
        raise ValueError(f"unknown gate: {name}")
    return gates[name]


def _fit_signal(frame: pd.DataFrame, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp, *, horizon: int, quantile: float, gate_name: str, confirmation_delay: int = 0, recheck_gate: bool = False, recheck_gate_name: str | None = None) -> tuple[pd.Series, float]:
    x = _features(frame)
    regime_mask = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
    y = _target(frame, horizon)
    train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
    train_index = x.index[train_mask]
    if len(train_index) < 80:
        raise ValueError(f"{frame.attrs.get('symbol', 'symbol')}: insufficient training rows")
    medians = x.loc[train_index].median().fillna(0.0)
    model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=8.0, random_state=20260902)
    model.fit(x.loc[train_index].fillna(medians).fillna(0.0), y.loc[train_index].to_numpy(dtype=float))
    train_scores = pd.Series(model.predict(x.loc[train_index].fillna(medians).fillna(0.0)), index=train_index)
    threshold = float(train_scores.quantile(float(quantile)))
    scores = pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index)
    gate = _gate(frame, gate_name).fillna(False).astype(bool)
    signal = regime_mask & (scores >= threshold) & gate & (frame.index >= start) & (frame.index < end)
    # A delayed signal is a causal confirmation rule: the score/gate is
    # observed on the original closed candle, but the strategy declares the
    # trigger only after the configured number of subsequent closed candles.
    # This makes the entry timing explicit in the signal contract instead of
    # hiding it in a latency override.
    if int(confirmation_delay) > 0:
        signal = signal.shift(int(confirmation_delay), fill_value=False)
        if recheck_gate:
            # Causal confirmation: the setup is armed on candle N, but the
            # context must still be supportive on the actual trigger candle.
            # This is deliberately different from blindly shifting a signal;
            # it prevents a stale peer/flow condition from becoming an entry.
            trigger_gate = _gate(frame, recheck_gate_name or gate_name).fillna(False).astype(bool)
            signal = signal & trigger_gate
    return signal.fillna(False), threshold


def run(scope_days: int = 730, random_runs: int = 1000, horizon: int = 48, quantile: float = 0.80, latency: int = 0, hard_stop: float | None = None, gate_name: str = "peer_nonnegative", confirmation_delay: int = 0, recheck_gate: bool = False, early_failure_bars: int | None = None, recheck_gate_name: str | None = None) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    signals: dict[str, pd.Series] = {}; thresholds: dict[str, float] = {}
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        signals[symbol], thresholds[symbol] = _fit_signal(frame, start, split, end, horizon=horizon, quantile=quantile, gate_name=gate_name, confirmation_delay=confirmation_delay, recheck_gate=recheck_gate, recheck_gate_name=recheck_gate_name)
    if int(latency) not in (0, 1, 2, 4):
        raise ValueError("latency must be one of 0, 1, 2, 4")
    profile = ExecutionProfile(profile_id=f"transition_long_ranker_peer_gate_h{horizon}_lat{latency}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=30.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=int(latency))
    if hard_stop is not None and float(hard_stop) <= 0:
        raise ValueError("hard_stop must be positive bps")
    exit_kwargs = {"hard_stop_bps": float(hard_stop) if hard_stop is not None else None}
    # A single predeclared, causal thesis-failure overlay.  It is evaluated
    # only after the entry has been held for the requested number of bars and
    # requires two consecutive adverse closed candles with negative flow.
    if early_failure_bars is not None:
        if int(early_failure_bars) < 1:
            raise ValueError("early_failure_bars must be positive")
        exit_kwargs.update({"time_arm_bars": int(early_failure_bars), "time_persistence_bars": 2, "time_arm_threshold_bps": 0.0, "time_confirm_threshold_bps": -100.0, "time_mode": "flow_neg", "time_confirmation_mode": "rolling"})
    exit_name = f"fixed_{horizon}_stop_{hard_stop}_early_{early_failure_bars}"
    exit_spec = ExitSpec(exit_name, int(horizon), **exit_kwargs)
    spec = ExperimentSpec(experiment_id=f"transition_long_ranker_{gate_name}_h{horizon}_q{int(quantile*100)}_lat{latency}_stop{hard_stop}", candidate_id="TRANSITION_LONG_RANKER_CONTEXT_GATE", candidate_version="research_v1", sleeve="transition_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=exit_spec, data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({"features": list(BASE_FEATURES), "model": "HistGradientBoostingRegressor", "gate": gate_name}), holdout_days=round(scope_days * 0.30), recent_days=120, random_runs=max(10, int(random_runs)), random_seed=20260902, latency_grid=(0, 1, 2, 4), base_latency_bars=int(latency))
    report = evaluate_experiment(frames, signals, spec)
    report["research_mechanism"] = {"name": "causal_ranker_with_peer_sponsorship_gate", "definition": f"per-symbol Transition-only HistGradientBoosting score at train q={quantile:.2f}, horizon H{horizon}, plus {gate_name} at the closed signal candle", "training": "first 70% only; per-symbol threshold; holdout untouched", "thresholds": thresholds, "gate": gate_name, "scope_days": scope_days, "horizon_bars": horizon, "quantile": quantile, "entry_latency_bars": int(latency), "confirmation_delay_bars": int(confirmation_delay), "recheck_gate_at_trigger": bool(recheck_gate), "recheck_gate_name": recheck_gate_name, "hard_stop_bps": hard_stop, "early_failure_bars": early_failure_bars, "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return report


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--random-runs", type=int, default=1000); p.add_argument("--horizon", type=int, default=48); p.add_argument("--quantile", type=float, default=0.80); p.add_argument("--latency", type=int, default=0, choices=(0, 1, 2, 4)); p.add_argument("--confirmation-delay", type=int, default=0, choices=(0, 1, 2, 4)); p.add_argument("--recheck-gate", action="store_true"); p.add_argument("--recheck-context", choices=("peer_nonnegative", "relative_nonnegative", "flow_nonnegative", "flow_relative", "peer_relative"), default=None); p.add_argument("--hard-stop", type=float, default=None); p.add_argument("--early-failure-bars", type=int, default=None, choices=(6, 8, 12, 18, 24)); p.add_argument("--gate", choices=("peer_nonnegative", "peer_strong_10", "peer_strong_25", "flow_peer", "flow_peer_oi_up", "flow_peer_oi_stable", "flow_relative", "peer_relative", "peer_rel_strong", "sponsored_reclaim", "accepted_context"), default="peer_nonnegative"); p.add_argument("--save", default="analysis/reports/transition_long_ranker_peer_gate_validation_730d_20260902.json"); a = p.parse_args()
    report = run(max(180, a.scope_days), max(10, a.random_runs), a.horizon, a.quantile, a.latency, a.hard_stop, a.gate, a.confirmation_delay, a.recheck_gate, a.early_failure_bars, a.recheck_context); path = save_report(report, a.save); pooled = report.get("pooled", {}); print("Saved:", path); print("status", report.get("status"), "full", pooled.get("full"), "holdout", pooled.get("holdout"), "recent", pooled.get("recent_120d"), "stress", pooled.get("stress")); print("gates", report.get("gates")); print("thresholds", report.get("research_mechanism", {}).get("thresholds"))


if __name__ == "__main__": main()

