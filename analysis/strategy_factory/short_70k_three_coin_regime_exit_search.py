# -*- coding: utf-8 -*-
"""Train-only exit/horizon search for three-coin SHORT regime mechanisms.

This is an upstream research experiment, not a live strategy.  Mechanisms are
declared before ranking; only the exit profile and horizon are compared on the
training slice.  Every shortlisted variant is replayed by the same contract
engine used for shadow parity.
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
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, replay_events, save_report, summarize_rows  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _mechanisms, _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
MIN_TRAIN = {"SIDEWAYS_LOWVOL": 20, "TRANSITION": 20, "SIDEWAYS_SHOCK": 5, "HIGH_VOL_TREND": 5}


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values()); start = end - pd.Timedelta(days=int(days)); split = start + (end - start) * 0.70; return start, split, end


def _profiles() -> tuple[dict[str, Any], ...]:
    variants: list[dict[str, Any]] = []
    for horizon in (48, 72, 96, 120, 144):
        variants.append({"name": f"fixed_h{horizon}", "horizon": horizon, "exit": ExitSpec(f"fixed_{horizon}", horizon)})
    for stop in (700.0, 1000.0, 1500.0):
        variants.append({"name": f"hard_{int(stop)}_h96", "horizon": 96, "exit": ExitSpec(f"hard_{int(stop)}", 96, hard_stop_bps=stop)})
        variants.append({"name": f"hard_{int(stop)}_target1_h96", "horizon": 96, "exit": ExitSpec(f"hard_{int(stop)}_target1", 96, hard_stop_bps=stop, target_rr=1.0)})
    for retrace in (0.50, 0.70, 0.80):
        variants.append({"name": f"retrace_{int(retrace * 100)}_h144", "horizon": 144, "exit": ExitSpec(f"retrace_{int(retrace * 100)}", 144, retrace_fraction=retrace)})
    variants.extend((
        {"name": "ladder_soft_h144", "horizon": 144, "exit": ExitSpec("ladder_soft", 144, hard_stop_bps=700.0, mfe_stop_steps=((200.0, -300.0), (400.0, -100.0), (600.0, 50.0)))},
        {"name": "ladder_loose_h144", "horizon": 144, "exit": ExitSpec("ladder_loose", 144, hard_stop_bps=1000.0, mfe_stop_steps=((300.0, -500.0), (600.0, -200.0), (900.0, 0.0)))},
        {"name": "ladder_stale_tighten_h144", "horizon": 144, "exit": ExitSpec("ladder_stale_tighten", 144, hard_stop_bps=700.0, mfe_stop_steps=((200.0, -300.0), (400.0, -100.0), (600.0, 50.0)), stale_high_tighten_bars=8)},
    ))
    return tuple(variants)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_three_coin_exit_search_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _screen_rows(frame: pd.DataFrame, signal: pd.Series, profile: ExecutionProfile, exit_spec: ExitSpec, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    scoped = signal.fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, scoped, int(exit_spec.horizon_bars))]
    rows = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=exit_spec, timeframe="1h")
    for row in rows:
        row["symbol"] = symbol
    return rows


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 20) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}; regimes = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}; start, split, end = _scope(frames, scope_days); mechanisms = _mechanisms(); variants = _profiles()
    screen: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        for mechanism in mechanisms:
            for variant in variants:
                train_rows: list[dict[str, Any]] = []; hold_rows: list[dict[str, Any]] = []; full_rows: list[dict[str, Any]] = []
                for symbol, frame in frames.items():
                    mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                    signal = mechanism.signal(frame).fillna(False).astype(bool) & mask
                    rows = _screen_rows(frame, signal, _profile(variant["horizon"]), variant["exit"], symbol, start, end)
                    train_rows.extend(row for row in rows if pd.Timestamp(row["signal_time"]) < split); hold_rows.extend(row for row in rows if pd.Timestamp(row["signal_time"]) >= split); full_rows.extend(rows)
                train = summarize_rows(train_rows); hold = summarize_rows(hold_rows); full = summarize_rows(full_rows)
                screen[regime].append({"regime": regime, "mechanism": mechanism.name, "description": mechanism.description, "exit_variant": variant["name"], "horizon_bars": int(variant["horizon"]), "exit_spec": variant["exit"].to_dict(), "train": train, "holdout": hold, "full": full, "selection_score": float(train.get("net_return_bps") or -1e18) if int(train.get("trade_count") or 0) >= MIN_TRAIN[regime] else -1e18})
    selected: dict[str, list[dict[str, Any]]] = {}
    for regime, rows in screen.items():
        selected[regime] = sorted(rows, key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["exit_variant"]))[: max(1, int(top_per_regime))]
    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS}); context_snapshot = canonical_hash({"mechanisms": [m.name for m in mechanisms], "exit_variants": [v["name"] for v in variants], "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}}); mechanism_map = {m.name: m for m in mechanisms}; variant_map = {v["name"]: v for v in variants}
    validations: list[dict[str, Any]] = []
    for regime, choices in selected.items():
        for choice in choices:
            mechanism = mechanism_map[choice["mechanism"]]; variant = variant_map[choice["exit_variant"]]; horizon = int(variant["horizon"]); signals = {symbol: (mechanism.signal(frame).fillna(False).astype(bool) & regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False) & (frame.index >= start) & (frame.index < end)).astype(bool) for symbol, frame in frames.items()}
            spec = ExperimentSpec(experiment_id=f"short_70k_three_coin_exit_{regime.lower()}_{mechanism.name}_{variant['name']}", candidate_id="SHORT_70K_THREE_COIN_REGIME_EXIT_RESEARCH", candidate_version="short_70k_three_coin_regime_exit_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=variant["exit"], data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "three_coin_regime_exit_search", "mechanism": mechanism.name, "description": mechanism.description, "exit_variant": variant["name"], "regime": regime, "horizon_bars": horizon, "selection": "pooled_train_only_mechanism_exit_horizon", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True, "overfit_caveat": "exit/horizon selected on train; controls and holdout remain mandatory"}; validations.append(result)
    return {"schema_version": "short_70k_three_coin_regime_exit_search_v1", "report": "SHORT_70K_THREE_COIN_REGIME_EXIT_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": [m.name for m in mechanisms], "exit_variants": [v["name"] for v in variants], "selection": "pooled_train_only_mechanism_exit_horizon", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not a pooled total"}, "report_hash": canonical_hash({"selected": selected, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--top-per-regime", type=int, default=3); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_regime_exit_search_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, rows in report["selected_by_regime"].items():
        for row in rows: print(regime, row["mechanism"], row["exit_variant"], row["horizon_bars"], row["full"].get("trade_count"), round(float(row["full"].get("net_return_bps") or 0.0), 1), "hold", round(float(row["holdout"].get("net_return_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}; meta = result.get("mechanism_research", {}); print("canonical", meta.get("regime"), meta.get("mechanism"), meta.get("exit_variant"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
