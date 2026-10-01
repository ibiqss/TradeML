# -*- coding: utf-8 -*-
"""Regime-specific two-context SHORT search for BTC/ETH/SOL.

The pair set is pre-registered and deliberately small.  It combines distinct
information sources (flow/OI, funding/positioning, cross-asset strength and
volatility) without fitting a classifier or looking at the full-sample return
when choosing thresholds.  This is research evidence only; it cannot create a
candidate, shadow bundle or live configuration.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _mechanisms, _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 72, 96, 120, 144)
QUANTILES = (0.35, 0.50, 0.65)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
MIN_TRAIN = {"SIDEWAYS_LOWVOL": 20, "TRANSITION": 20, "SIDEWAYS_SHOCK": 5, "HIGH_VOL_TREND": 5}


@dataclass(frozen=True)
class PairGate:
    name: str
    left: str
    left_direction: str
    right: str
    right_direction: str
    description: str


PAIR_GATES = (
    PairGate("flow_oi_pressure", "flow_delta", "le", "oi_pct_6", "ge", "negative flow while open interest builds"),
    PairGate("flow_funding_crowd", "flow_z48", "le", "funding_z_48", "ge", "flow deterioration with crowded positive funding"),
    PairGate("relative_flow_exhaustion", "relative_strength_24", "ge", "flow_z48", "le", "relative leader remains strong while flow fades"),
    PairGate("vol_flow_acceptance", "atr_rank_240", "ge", "flow_delta", "le", "elevated volatility with negative flow"),
    PairGate("weak_close_shock", "close_location", "le", "shock_ratio", "ge", "weak close during a range expansion"),
    PairGate("taker_peer_pressure", "taker_buy_ratio", "le", "peer_basket_return_24", "le", "seller-dominated tape while peers weaken"),
    PairGate("oi_funding_breakdown", "oi_pct_24", "ge", "funding_z_48", "ge", "medium-term leverage build with crowded funding"),
)

# Mechanisms remain causal and are not reused indiscriminately across states.
MECHANISMS_BY_REGIME = {
    "SIDEWAYS_LOWVOL": ("upper_failed_auction", "upper_failed_large_buy", "rally_exhaustion_rollover", "oi_crowded_rollover", "highvol_downside_acceptance", "highvol_impulse_continuation"),
    "SIDEWAYS_SHOCK": ("highvol_weak_close", "highvol_downside_acceptance", "highvol_impulse_continuation", "shock_breakdown", "oi_build_breakdown"),
    "HIGH_VOL_TREND": ("highvol_weak_close", "highvol_impulse_continuation", "ema_retest_failure", "upper_failed_auction", "rally_exhaustion_rollover"),
    "TRANSITION": ("oi_build_breakdown", "ema_retest_failure", "rally_exhaustion_rollover", "highvol_downside_acceptance", "relative_leader_exhaustion"),
}


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    split = start + (end - start) * 0.70
    return start, split, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_three_coin_pair_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = float(values[values > 0.0].sum()); losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values); dd = np.maximum.accumulate(curve) - curve
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0.0).mean()), "max_dd_bps": float(dd.max()) if len(dd) else 0.0}


def _returns(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    if not events:
        return np.asarray([], dtype=float)
    positions = np.asarray([int(frame.index.get_loc(ts)) for ts in events], dtype=int)
    positions = positions[(positions + int(horizon)) < len(frame)]
    if not len(positions):
        return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[positions + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[positions + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - 20.0


def _event_rows(frames: dict[str, pd.DataFrame], regimes: dict[str, pd.DataFrame], mechanisms: dict[str, Any], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        for regime in REGIMES:
            regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
            for mechanism_name in MECHANISMS_BY_REGIME[regime]:
                mechanism = mechanisms[mechanism_name]
                base = mechanism.signal(frame).fillna(False).astype(bool) & regime_mask & (frame.index >= start) & (frame.index < end)
                for horizon in HORIZONS:
                    for ts in non_overlapping_event_index(frame, base, int(horizon)):
                        pos = int(frame.index.get_loc(ts))
                        if pos + int(horizon) >= len(frame):
                            continue
                        entry = float(frame["open"].iloc[pos + 1]); exit_price = float(frame["close"].iloc[pos + int(horizon)])
                        if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(exit_price):
                            continue
                        row: dict[str, Any] = {"symbol": symbol, "regime": regime, "mechanism": mechanism_name, "horizon_bars": int(horizon), "time": pd.Timestamp(ts), "ret": (entry - exit_price) / entry * 10000.0 - 20.0}
                        for gate in PAIR_GATES:
                            for feature in (gate.left, gate.right):
                                value = pd.to_numeric(frame[feature], errors="coerce") if feature in frame.columns else pd.Series(np.nan, index=frame.index)
                                item = value.iloc[pos]
                                row[feature] = float(item) if pd.notna(item) and np.isfinite(float(item)) else np.nan
                        rows.append(row)
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def _mask(values: pd.Series, cut: float, direction: str) -> pd.Series:
    return values.le(cut) if direction == "le" else values.ge(cut)


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 30) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    regimes = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanism_map = {item.name: item for item in _mechanisms()}
    event_df = _event_rows(frames, regimes, mechanism_map, start, end)
    if event_df.empty:
        raise RuntimeError("no eligible events")
    coarse: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        regime_df = event_df[event_df["regime"] == regime]
        for mechanism_name in MECHANISMS_BY_REGIME[regime]:
            for horizon in HORIZONS:
                subset = regime_df[(regime_df["mechanism"] == mechanism_name) & (regime_df["horizon_bars"] == int(horizon))]
                train = subset[subset["time"] < split]; hold = subset[subset["time"] >= split]
                if train.empty:
                    continue
                for gate in PAIR_GATES:
                    left_values = pd.to_numeric(train[gate.left], errors="coerce").dropna(); right_values = pd.to_numeric(train[gate.right], errors="coerce").dropna()
                    if len(left_values) < MIN_TRAIN[regime] or len(right_values) < MIN_TRAIN[regime]:
                        continue
                    for left_q in QUANTILES:
                        left_cut = float(left_values.quantile(left_q))
                        for right_q in QUANTILES:
                            right_cut = float(right_values.quantile(right_q))
                            tr_mask = _mask(train[gate.left], left_cut, gate.left_direction) & _mask(train[gate.right], right_cut, gate.right_direction)
                            ho_mask = _mask(hold[gate.left], left_cut, gate.left_direction) & _mask(hold[gate.right], right_cut, gate.right_direction)
                            fu_mask = _mask(subset[gate.left], left_cut, gate.left_direction) & _mask(subset[gate.right], right_cut, gate.right_direction)
                            tr = train.loc[tr_mask, "ret"].to_numpy(dtype=float); ho = hold.loc[ho_mask, "ret"].to_numpy(dtype=float); fu = subset.loc[fu_mask, "ret"].to_numpy(dtype=float)
                            train_stats = _stats(tr)
                            coarse[regime].append({"regime": regime, "mechanism": mechanism_name, "horizon_bars": int(horizon), "pair": gate.name, "pair_description": gate.description, "left": gate.left, "left_direction": gate.left_direction, "left_quantile": float(left_q), "left_cut": left_cut, "right": gate.right, "right_direction": gate.right_direction, "right_quantile": float(right_q), "right_cut": right_cut, "train": train_stats, "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(train_stats["net_bps"]) if int(train_stats["trades"]) >= MIN_TRAIN[regime] else -1e18})
        # The coarse event population is only a shortlist.  Exact replay below
        # applies the pair gate before non-overlap, matching the contract.
        coarse[regime] = sorted(coarse[regime], key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["pair"], int(row["horizon_bars"])))[:100]

    selected: dict[str, list[dict[str, Any]]] = {}
    for regime, rows in coarse.items():
        exact: list[dict[str, Any]] = []
        for choice in rows:
            mechanism = mechanism_map[choice["mechanism"]]; horizon = int(choice["horizon_bars"]); gate = next(item for item in PAIR_GATES if item.name == choice["pair"])
            train_values: list[float] = []; hold_values: list[float] = []; full_values: list[float] = []
            for symbol, frame in frames.items():
                regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                left_values = pd.to_numeric(frame[gate.left], errors="coerce"); right_values = pd.to_numeric(frame[gate.right], errors="coerce")
                signal = mechanism.signal(frame).fillna(False).astype(bool) & regime_mask & _mask(left_values, float(choice["left_cut"]), gate.left_direction) & _mask(right_values, float(choice["right_cut"]), gate.right_direction) & (frame.index >= start) & (frame.index < end)
                events = list(non_overlapping_event_index(frame, signal, horizon)); train_events = [ts for ts in events if pd.Timestamp(ts) < split]; hold_events = [ts for ts in events if pd.Timestamp(ts) >= split]
                train_values.extend(_returns(frame, train_events, horizon).tolist()); hold_values.extend(_returns(frame, hold_events, horizon).tolist()); full_values.extend(_returns(frame, events, horizon).tolist())
            updated = dict(choice); updated["screen_train"] = choice["train"]; updated["screen_full"] = choice["full"]; updated["screen_holdout"] = choice["holdout"]; updated["train"] = _stats(np.asarray(train_values)); updated["holdout"] = _stats(np.asarray(hold_values)); updated["full"] = _stats(np.asarray(full_values)); updated["selection_score"] = float(updated["train"]["net_bps"]) if int(updated["train"]["trades"]) >= MIN_TRAIN[regime] else -1e18; exact.append(updated)
        selected[regime] = sorted(exact, key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["pair"], int(row["horizon_bars"])))[: max(1, int(top_per_regime))]

    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS})
    context_snapshot = canonical_hash({"mechanisms_by_regime": MECHANISMS_BY_REGIME, "pair_gates": [gate.__dict__ for gate in PAIR_GATES], "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}})
    validations: list[dict[str, Any]] = []
    for regime, choices in selected.items():
        for choice in choices:
            mechanism = mechanism_map[choice["mechanism"]]; gate = next(item for item in PAIR_GATES if item.name == choice["pair"]); horizon = int(choice["horizon_bars"])
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                left_values = pd.to_numeric(frame[gate.left], errors="coerce"); right_values = pd.to_numeric(frame[gate.right], errors="coerce")
                signals[symbol] = (mechanism.signal(frame).fillna(False).astype(bool) & regime_mask & _mask(left_values, float(choice["left_cut"]), gate.left_direction) & _mask(right_values, float(choice["right_cut"]), gate.right_direction) & (frame.index >= start) & (frame.index < end)).fillna(False).astype(bool)
            spec = ExperimentSpec(experiment_id=f"short_70k_three_coin_pair_{regime.lower()}_{mechanism.name}_{gate.name}_h{horizon}", candidate_id="SHORT_70K_THREE_COIN_REGIME_PAIR_RESEARCH", candidate_version="short_70k_three_coin_regime_pair_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "three_coin_regime_pair_context", "mechanism": mechanism.name, "pair": gate.name, "pair_description": gate.description, "left": gate.left, "left_direction": gate.left_direction, "left_cut": choice["left_cut"], "right": gate.right, "right_direction": gate.right_direction, "right_cut": choice["right_cut"], "regime": regime, "horizon_bars": horizon, "selection": "pooled_train_only_pre_registered_pair_quantiles_exact_replay", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True, "overfit_caveat": "pair thresholds were selected on train; all validation controls remain mandatory"}
            validations.append(result)
    return {"schema_version": "short_70k_three_coin_regime_pair_context_search_v1", "report": "SHORT_70K_THREE_COIN_REGIME_PAIR_CONTEXT_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms_by_regime": MECHANISMS_BY_REGIME, "pair_gates": [gate.__dict__ for gate in PAIR_GATES], "quantiles": list(QUANTILES), "horizons": list(HORIZONS), "selection": "pooled_train_only_single_pair_gate_exact_replay", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True}, "event_count": int(len(event_df)), "coarse_count_by_regime": {regime: len(rows) for regime, rows in coarse.items()}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not a pooled total"}, "report_hash": canonical_hash({"selected": selected, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--top-per-regime", type=int, default=3); parser.add_argument("--random-runs", type=int, default=30); parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_regime_pair_context_search_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | events={report['event_count']}")
    for regime, rows in report["selected_by_regime"].items():
        for row in rows: print(regime, row["mechanism"], row["pair"], row["horizon_bars"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0.0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}; meta = result.get("mechanism_research", {}); print("canonical", meta.get("regime"), meta.get("mechanism"), meta.get("pair"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
