# -*- coding: utf-8 -*-
"""Bounded, causal SHORT feature-interaction discovery.

This lab is deliberately broader than the frozen downside-impulse family, but
still finite and auditable.  It composes one price-structure atom, one
pressure atom and one confirmation atom from a pre-registered set.  Candidates
are ranked only on the first 70% of the 730-day window; the selected rows are
then sent through the canonical contract evaluator (holdout, stress, random
timing, walk-forward and Monte Carlo).  No candidate, bundle or live config is
written.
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (24, 48, 96)
TARGET_BPS = 70000.0
COST_BPS = 20.0


@dataclass(frozen=True)
class Atom:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class SearchSpec:
    regime: str
    structure: Atom
    pressure: Atom
    confirmation: Atom

    @property
    def name(self) -> str:
        return f"{self.structure.name}__{self.pressure.name}__{self.confirmation.name}"

    @property
    def description(self) -> str:
        return " + ".join((self.structure.description, self.pressure.description, self.confirmation.description))


def _regime(frame: pd.DataFrame, name: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    if name == "ALL_CONTEXT":
        return pd.Series(True, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(name).fillna(False)


def _prep(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        value["range_expansion20"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
        value["large_delta50"] = pd.to_numeric(value["large_delta_ratio_50k"], errors="coerce")
        value["flow_mean24"] = value["flow_delta"].rolling(24, min_periods=12).mean()
        value["flow_change3"] = value["flow_delta"].diff(3)
        value["price6"] = value["close"].pct_change(6)
        value["price12"] = value["close"].pct_change(12)
        value["funding_change3"] = value["funding_z_48"].diff(3)
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        out[symbol] = value
    return out


def _atoms() -> tuple[dict[str, tuple[Atom, ...]], tuple[Atom, ...], tuple[Atom, ...]]:
    # Structure atoms encode distinct price-action stories; no atom contains a
    # future return or an entry/exit outcome.
    common = (
        Atom("upper_fail20", "20h high sweep fails back below the prior ceiling", lambda f: (f["high"] > f["high20_prev"]) & (f["close"] < f["high20_prev"]) & (f["close_location"] <= 0.45)),
        Atom("upper_fail48", "48h high sweep fails back below the prior ceiling", lambda f: (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["close_location"] <= 0.45)),
        Atom("down_break20", "20h floor breaks with a weak close", lambda f: (f["close"] < f["low20_prev"]) & (f["close_location"] <= 0.45)),
        Atom("down_break48", "48h floor breaks with a weak close", lambda f: (f["close"] < f["low48_prev"]) & (f["close_location"] <= 0.45)),
        Atom("ema_pullback", "downtrend retest of EMA24 rejects", lambda f: (f["ema24"] < f["ema96"]) & (f["high"] >= f["ema24"]) & (f["close"] < f["ema24"])),
        Atom("lower_continuation", "lower-half price remains below EMA24 with negative drift", lambda f: (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"])),
        Atom("shock_down", "range shock breaks a local floor", lambda f: (f["shock_ratio"] >= 1.20) & (f["close"] < f["low20_prev"])),
        Atom("trend_impulse", "downtrend has a fresh six-hour downside impulse", lambda f: (f["ema24"] < f["ema96"]) & (f["price6"] <= -0.01) & (f["close_location"] <= 0.45)),
    )
    pressure = (
        Atom("flow_neg05", "normalized flow is strongly negative", lambda f: f["flow_delta"] <= -0.05),
        Atom("flow_neg01", "normalized flow is negative", lambda f: f["flow_delta"] <= -0.01),
        Atom("large_flow_neg", "50k large-order delta is negative", lambda f: f["large_delta50"] <= 0.0),
        Atom("large_flow_strong_neg", "50k large-order delta is in a strong negative tail", lambda f: f["large_delta50"] <= -0.03),
        Atom("taker_sell", "taker-buy ratio shows seller dominance", lambda f: f["taker_buy_ratio"] <= 0.48),
        Atom("oi_build", "open interest is building into the move", lambda f: f["oi_pct_6"] >= 0.005),
        Atom("oi_drop", "open interest is unwinding", lambda f: f["oi_pct_6"] <= -0.005),
        Atom("crowded_funding", "funding remains crowded-long relative to its recent history", lambda f: f["funding_z_48"] >= 0.50),
    )
    confirmation = (
        Atom("rvol_high", "participation is at least normal", lambda f: f["rvol20"] >= 1.0),
        Atom("range_expand", "the signal candle expands its recent range", lambda f: f["range_expansion20"] >= 1.05),
        Atom("peer_weak", "the peer basket is not rising", lambda f: f["peer_basket_return_24"] <= 0.0),
        Atom("coin_leader", "the coin led peers over the preceding day", lambda f: f["relative_strength_24"] >= 0.005),
        Atom("below_ema96", "price remains below the slow EMA", lambda f: f["close"] < f["ema96"]),
        Atom("compressed", "the signal follows sub-median volatility", lambda f: f["compression_ratio96"] <= 1.0),
        Atom("bottom_close", "the signal candle closes in its bottom 30%", lambda f: f["close_location"] <= 0.30),
        Atom("flow_accelerating", "negative flow is worsening versus its 24h baseline", lambda f: (f["flow_delta"] < f["flow_mean24"]) & (f["flow_change3"] <= 0.0)),
    )
    structures = {
        "SIDEWAYS_LOWVOL": common,
        # Transition is a distinct, repeatable sleeve in the three-regime
        # SHORT program.  Use trend/retest/breakdown structures there rather
        # than silently evaluating the legacy shock/high-vol labels.
        "TRANSITION": (common[2], common[3], common[4], common[5], common[7]),
    }
    # Keep this bounded screen aligned with the canonical three-regime scope.
    # SIDEWAYS_SHOCK is diagnostic-only and HIGH_VOL_TREND is an empty slot;
    # neither is allowed to leak into the active target search.
    structures = {regime: structures[regime] for regime in SHORT_ACTIVE_REGIMES}
    return structures, pressure, confirmation


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.reindex(frame.index).fillna(False).astype(bool)
    value &= frame.index >= start
    value &= frame.index <= end
    idx = non_overlapping_event_index(frame, value, int(horizon))
    return [int(frame.index.get_loc(ts)) for ts in idx]


def _returns(frame: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    vals: list[float] = []
    for i in events:
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            vals.append((entry - close) / entry * 10000.0 - COST_BPS)
    return np.asarray(vals, dtype=float)


def _fast_stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    wins = float(values[values > 0].sum()); losses = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses > 0 else None, "win_rate": float((values > 0).mean())}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_feature_interaction_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20, top_n: int = 30, per_regime: bool = False) -> dict[str, Any]:
    frames = _prep(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    split = scope_start + (scope_end - scope_start) * 0.70
    structures, pressure_atoms, confirmation_atoms = _atoms()
    # Materialize each causal atom once per symbol.  The original exploratory
    # loop recomputed the same rolling comparisons for every combination,
    # making a bounded screen unnecessarily expensive without changing any
    # signal semantics.
    # Keep masks keyed by (scope, symbol, atom) so ALL_CONTEXT and regime
    # scopes share the same causal atom calculation.
    atom_masks: dict[tuple[str, str], pd.Series] = {}
    for symbol, frame in frames.items():
        for atom in {a for values in structures.values() for a in values}:
            atom_masks[(symbol, atom.name)] = atom.fn(frame).fillna(False).astype(bool)
        for atom in (*pressure_atoms, *confirmation_atoms):
            atom_masks[(symbol, atom.name)] = atom.fn(frame).fillna(False).astype(bool)
    regime_masks = {
        (symbol, regime): _regime(frame, regime).fillna(False).astype(bool)
        for symbol, frame in frames.items()
        for regime in structures
    }
    coarse: list[dict[str, Any]] = []
    for regime, structure_atoms in structures.items():
        for structure in structure_atoms:
            for pressure in pressure_atoms:
                for confirmation in confirmation_atoms:
                    search = SearchSpec(regime, structure, pressure, confirmation)
                    for horizon in HORIZONS:
                        train_values: list[float] = []; hold_values: list[float] = []; full_values: list[float] = []; counts = {}
                        for symbol, frame in frames.items():
                            signal = regime_masks[(symbol, regime)] & atom_masks[(symbol, structure.name)] & atom_masks[(symbol, pressure.name)] & atom_masks[(symbol, confirmation.name)]
                            events = _events(frame, signal, horizon, scope_start, scope_end)
                            counts[symbol] = len(events)
                            full = _returns(frame, events, horizon)
                            train_events = [i for i in events if frame.index[i] < split]
                            hold_events = [i for i in events if frame.index[i] >= split]
                            train_values.extend(_returns(frame, train_events, horizon)); hold_values.extend(_returns(frame, hold_events, horizon)); full_values.extend(full)
                        train = _fast_stats(np.asarray(train_values)); hold = _fast_stats(np.asarray(hold_values)); full = _fast_stats(np.asarray(full_values))
                        coarse.append({"regime": regime, "structure": structure.name, "pressure": pressure.name, "confirmation": confirmation.name, "description": search.description, "horizon_bars": horizon, "counts": counts, "train": train, "holdout": hold, "full": full, "train_score": float(train["net_bps"] or -1e18) if int(train["trades"] or 0) >= 20 else -1e18})
    ranked = sorted(coarse, key=lambda x: float(x["train_score"]), reverse=True)
    if per_regime:
        # The 70k objective is per active regime, so a global top-N list can
        # starve the less frequent TRANSITION sleeve of all validation slots.
        # Keep the ranking train-only, but reserve the same bounded budget for
        # each declared active regime.
        selected = []
        for regime in SHORT_ACTIVE_REGIMES:
            selected.extend([row for row in ranked if row["regime"] == regime][: max(1, int(top_n))])
    else:
        selected = ranked[:max(1, int(top_n))]
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "feature_atoms": "pre_registered_v1"} for s, f in frames.items()})
    validation: list[dict[str, Any]] = []
    for row in selected:
        regime = str(row["regime"]); horizon = int(row["horizon_bars"]); structure = next(a for a in structures[regime] if a.name == row["structure"]); pressure = next(a for a in pressure_atoms if a.name == row["pressure"]); confirmation = next(a for a in confirmation_atoms if a.name == row["confirmation"])
        spec = ExperimentSpec(experiment_id=f"short_70k_interaction_{regime}_{row['structure']}_{row['pressure']}_{row['confirmation']}_h{horizon}", candidate_id="SHORT_70K_FEATURE_INTERACTION_RESEARCH", candidate_version="short_70k_feature_interaction_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        signals = {s: (regime_masks[(s, regime)] & atom_masks[(s, structure.name)] & atom_masks[(s, pressure.name)] & atom_masks[(s, confirmation.name)]).astype(bool) for s in frames}
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": f"interaction_{regime.lower()}_{row['structure']}_{row['pressure']}_{row['confirmation']}", "regime": regime, "structure": row["structure"], "pressure": row["pressure"], "confirmation": row["confirmation"], "description": row["description"], "horizon_bars": horizon, "selection": "train_70_percent_pre_registered_structure_pressure_confirmation_screen", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
        validation.append(result)
    return {"schema_version": "short_70k_feature_interaction_search_v1", "report": "SHORT_70K_FEATURE_INTERACTION_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "search_policy": {"structures": {k: [a.name for a in v] for k, v in structures.items()}, "pressures": [a.name for a in pressure_atoms], "confirmations": [a.name for a in confirmation_atoms], "horizons": list(HORIZONS), "selection": "train-only net rank, minimum 20 train events", "selection_budget": "per_active_regime" if per_regime else "global", "active_regimes": list(SHORT_ACTIVE_REGIMES), "cost_bps": COST_BPS, "no_promotion": True}, "coarse_count": len(coarse), "coarse_top": selected, "full_validation": validation, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash({"coarse_top": selected, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--top-n", type=int, default=30); parser.add_argument("--per-regime", action="store_true", help="reserve top-N validation slots for each active regime"); parser.add_argument("--save", default="analysis/reports/short_70k_feature_interaction_search_1h_730d_20260830.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n)), per_regime=bool(args.per_regime)); path = save_report(report, args.save); print(f"Saved: {path} | coarse={report['coarse_count']} selected={len(report['full_validation'])}")
    for result in sorted(report["full_validation"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {}); mr = result.get("mechanism_research", {}); print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__": main()
