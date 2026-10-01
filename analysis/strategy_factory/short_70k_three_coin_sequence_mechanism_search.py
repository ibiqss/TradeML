# -*- coding: utf-8 -*-
"""Pre-registered multi-bar price-action mechanisms for SHORT regimes.

The search is limited to BTC/ETH/SOL and chooses mechanism/horizon on the
training slice of each regime.  Every shortlisted sequence is replayed through
the contract evaluator; no strategy candidate or runtime configuration is
created.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 72, 96, 120, 144)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
MIN_TRAIN = {"SIDEWAYS_LOWVOL": 20, "TRANSITION": 20, "SIDEWAYS_SHOCK": 5, "HIGH_VOL_TREND": 5}


@dataclass(frozen=True)
class SequenceMechanism:
    name: str
    regimes: tuple[str, ...]
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _mechanisms() -> tuple[SequenceMechanism, ...]:
    def upper_sweep_next_break(f: pd.DataFrame) -> pd.Series:
        swept = (f["high"].shift(1) > f["high48_prev"].shift(1)) & (f["close"].shift(1) < f["high48_prev"].shift(1))
        return swept & (f["close"] < f["low"].shift(1)) & (f["flow_delta"] <= 0.0)

    def upper_sweep_retest_failure(f: pd.DataFrame) -> pd.Series:
        swept = (f["high"].shift(1) > f["prior_high24_research"].shift(1)) & (f["close"].shift(1) < f["prior_high24_research"].shift(1))
        return swept & (f["high"] >= f["prior_high24_research"]) & (f["close"] < f["prior_high24_research"]) & (f["close_location"] <= 0.45) & (f["flow_delta"] <= 0.0)

    def rally_threebar_rollover(f: pd.DataFrame) -> pd.Series:
        no_new_high = f["high"].le(f["high"].shift(1).rolling(3, min_periods=3).max())
        return (f["return24"] >= 0.004) & no_new_high & (f["close"] < f["ema12"]) & (f["flow_z48"] <= 0.0)

    def oi_build_acceptance(f: pd.DataFrame) -> pd.Series:
        built = f["oi_pct_6"].shift(1) >= 0.005
        return built & (f["close"] < f["prior_low12_research"]) & (f["return6_research"] <= -0.003) & (f["close_location"] <= 0.50)

    def funding_crowd_rollover(f: pd.DataFrame) -> pd.Series:
        return (f["funding_z_48"].shift(1) >= 0.50) & (f["return24"].shift(1) >= 0.004) & (f["close"] < f["ema12"]) & (f["flow_delta"] <= 0.0)

    def large_buy_failed_followthrough(f: pd.DataFrame) -> pd.Series:
        attacked = f["large_buy_research"].shift(1) > f["large_buy_p95_research"].shift(1)
        return attacked & (f["close"].shift(1) < f["prior_high12_research"].shift(1)) & (f["close"] < f["low"].shift(1)) & (f["large_delta_research"] <= 0.0)

    def shock_rejection_followthrough(f: pd.DataFrame) -> pd.Series:
        shock = f["shock_ratio"].shift(1) >= 1.20
        return shock & (f["close"].shift(1) < f["high20_prev"].shift(1)) & (f["close"] < f["low"].shift(1)) & (f["close_location"] <= 0.45)

    def relative_leader_rollover(f: pd.DataFrame) -> pd.Series:
        return (f["relative_strength_24"].shift(1) >= 0.006) & (f["return6_research"].shift(1) >= 0.0) & (f["return6_research"] <= -0.001) & (f["close"] < f["prior_low12_research"])

    def ema_two_close_failure(f: pd.DataFrame) -> pd.Series:
        retest = (f["high"].shift(1) >= f["ema24_research"].shift(1)) & (f["close"].shift(1) < f["ema24_research"].shift(1))
        return retest & (f["close"] < f["ema24_research"]) & (f["close"] < f["low"].shift(1)) & (f["flow_delta"] <= 0.0)

    def peer_breadth_leader_failure(f: pd.DataFrame) -> pd.Series:
        return (f["relative_strength_24"] >= 0.004) & (f["peer_basket_return_24"] <= 0.0) & (f["close"] < f["prior_low12_research"]) & (f["flow_delta"] <= 0.0)

    def crowded_long_breakdown(f: pd.DataFrame) -> pd.Series:
        return (f["funding_z_48"].shift(1) >= 0.50) & (f["oi_pct_6"].shift(1) >= 0.005) & (f["close"] < f["prior_low12_research"]) & (f["flow_delta"] <= 0.0)

    def highvol_rally_failure(f: pd.DataFrame) -> pd.Series:
        prior_rally = (f["return24"].shift(1) >= 0.008) & (f["high"].shift(1) > f["high48_prev"].shift(1))
        return prior_rally & (f["close"].shift(1) > f["ema24"].shift(1)) & (f["close"] < f["low"].shift(1)) & (f["close_location"] <= 0.45) & (f["flow_delta"] <= 0.0)

    def upper_range_expansion_reversal(f: pd.DataFrame) -> pd.Series:
        prior_expansion = (f["shock_ratio"].shift(1) >= 1.20) & (f["close_location"].shift(1) >= 0.65) & (f["high"].shift(1) > f["high20_prev"].shift(1))
        return prior_expansion & (f["close"] < f["low"].shift(1)) & (f["flow_delta"] <= 0.0)

    def oi_funding_reversal(f: pd.DataFrame) -> pd.Series:
        crowded = (f["oi_pct_6"].shift(1) >= 0.005) & (f["funding_z_48"].shift(1) >= 0.25)
        return crowded & (f["return6_research"] <= -0.003) & (f["close"] < f["ema12"]) & (f["flow_z48"] <= 0.0)

    return (
        SequenceMechanism("upper_sweep_next_break", REGIMES, "Prior upper-range sweep is followed by a lower break and negative flow.", upper_sweep_next_break),
        SequenceMechanism("upper_sweep_retest_failure", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "TRANSITION"), "Prior upper sweep retests the boundary and fails again.", upper_sweep_retest_failure),
        SequenceMechanism("rally_threebar_rollover", ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "TRANSITION"), "Positive rally stalls for three bars and rolls below EMA12 with deteriorating flow.", rally_threebar_rollover),
        SequenceMechanism("oi_build_acceptance", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "OI builds first; the following candle accepts below a local floor.", oi_build_acceptance),
        SequenceMechanism("funding_crowd_rollover", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "Positive funding crowd and prior rally roll into a weak close.", funding_crowd_rollover),
        SequenceMechanism("large_buy_failed_followthrough", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "TRANSITION"), "Large buy attack fails, then the next candle breaks the prior low.", large_buy_failed_followthrough),
        SequenceMechanism("shock_rejection_followthrough", ("SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "Shock bar rejects its upper range and the next bar confirms lower.", shock_rejection_followthrough),
        SequenceMechanism("relative_leader_rollover", ("SIDEWAYS_LOWVOL", "TRANSITION", "HIGH_VOL_TREND"), "Relative leader loses short-term momentum and breaks a local floor.", relative_leader_rollover),
        SequenceMechanism("ema_two_close_failure", ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "TRANSITION"), "EMA24 retest fails and two consecutive closes accept below it.", ema_two_close_failure),
        SequenceMechanism("peer_breadth_leader_failure", ("SIDEWAYS_LOWVOL", "TRANSITION"), "Coin outperformance diverges from a weak peer basket before a local breakdown.", peer_breadth_leader_failure),
        SequenceMechanism("crowded_long_breakdown", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "Positive funding and OI build unwind through a local floor.", crowded_long_breakdown),
        SequenceMechanism("highvol_rally_failure", ("SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "A high-volatility rally breaks its prior low on the next candle.", highvol_rally_failure),
        SequenceMechanism("upper_range_expansion_reversal", ("SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "An upper range expansion fails and confirms lower on the next candle.", upper_range_expansion_reversal),
        SequenceMechanism("oi_funding_reversal", ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"), "Leverage and funding build, then short-term price/flow reverses below EMA12.", oi_funding_reversal),
    )


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values()); start = end - pd.Timedelta(days=int(days)); split = start + (end - start) * 0.70; return start, split, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_three_coin_sequence_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values): return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = float(values[values > 0.0].sum()); losses = float(-values[values < 0.0].sum()); curve = np.cumsum(values); dd = np.maximum.accumulate(curve) - curve
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0.0).mean()), "max_dd_bps": float(dd.max()) if len(dd) else 0.0}


def _returns(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    if not events: return np.asarray([], dtype=float)
    positions = np.asarray([int(frame.index.get_loc(ts)) for ts in events], dtype=int); positions = positions[(positions + int(horizon)) < len(frame)]
    if not len(positions): return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[positions + 1], errors="coerce").to_numpy(dtype=float); close = pd.to_numeric(frame["close"].iloc[positions + int(horizon)], errors="coerce").to_numpy(dtype=float); valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - 20.0


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 30) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}; regimes = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}; start, split, end = _scope(frames, scope_days); mechanisms = _mechanisms(); mechanism_map = {m.name: m for m in mechanisms}
    screen: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        for mechanism in mechanisms:
            if regime not in mechanism.regimes: continue
            for horizon in HORIZONS:
                train_values: list[float] = []; hold_values: list[float] = []; full_values: list[float] = []
                for symbol, frame in frames.items():
                    regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False); signal = mechanism.signal(frame).fillna(False).astype(bool) & regime_mask & (frame.index >= start) & (frame.index < end); events = list(non_overlapping_event_index(frame, signal, int(horizon))); train_events = [ts for ts in events if pd.Timestamp(ts) < split]; hold_events = [ts for ts in events if pd.Timestamp(ts) >= split]; train_values.extend(_returns(frame, train_events, horizon).tolist()); hold_values.extend(_returns(frame, hold_events, horizon).tolist()); full_values.extend(_returns(frame, events, horizon).tolist())
                train = _stats(np.asarray(train_values)); hold = _stats(np.asarray(hold_values)); full = _stats(np.asarray(full_values)); screen[regime].append({"regime": regime, "mechanism": mechanism.name, "description": mechanism.description, "horizon_bars": int(horizon), "train": train, "holdout": hold, "full": full, "selection_score": float(train["net_bps"]) if int(train["trades"]) >= MIN_TRAIN[regime] else -1e18})
    selected: dict[str, list[dict[str, Any]]] = {}
    for regime, rows in screen.items(): selected[regime] = sorted(rows, key=lambda row: (-float(row["selection_score"]), row["mechanism"], int(row["horizon_bars"])))[: max(1, int(top_per_regime))]
    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS}); context_snapshot = canonical_hash({"mechanisms": [m.name for m in mechanisms], "sequence_search": True, "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}})
    validations: list[dict[str, Any]] = []
    for regime, choices in selected.items():
        for choice in choices:
            mechanism = mechanism_map[choice["mechanism"]]; horizon = int(choice["horizon_bars"]); signals = {symbol: (mechanism.signal(frame).fillna(False).astype(bool) & regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False) & (frame.index >= start) & (frame.index < end)).astype(bool) for symbol, frame in frames.items()}
            spec = ExperimentSpec(experiment_id=f"short_70k_three_coin_sequence_{regime.lower()}_{mechanism.name}_h{horizon}", candidate_id="SHORT_70K_THREE_COIN_SEQUENCE_RESEARCH", candidate_version="short_70k_three_coin_sequence_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "three_coin_sequence_mechanism", "mechanism": mechanism.name, "description": mechanism.description, "regime": regime, "horizon_bars": horizon, "selection": "pooled_train_only_pre_registered_sequence", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True, "overfit_caveat": "sequence definitions were fixed before ranking; canonical controls remain mandatory"}; validations.append(result)
    return {"schema_version": "short_70k_three_coin_sequence_mechanism_search_v1", "report": "SHORT_70K_THREE_COIN_SEQUENCE_MECHANISM_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms_by_regime": {regime: [m.name for m in mechanisms if regime in m.regimes] for regime in REGIMES}, "horizons": list(HORIZONS), "selection": "pooled_train_only_sequence_horizon", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not a pooled total"}, "report_hash": canonical_hash({"selected": selected, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--top-per-regime", type=int, default=3); parser.add_argument("--random-runs", type=int, default=30); parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_sequence_mechanism_search_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, rows in report["selected_by_regime"].items():
        for row in rows: print(regime, row["mechanism"], row["horizon_bars"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0.0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}; meta = result.get("mechanism_research", {}); print("canonical", meta.get("regime"), meta.get("mechanism"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
