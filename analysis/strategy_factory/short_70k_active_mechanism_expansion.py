# -*- coding: utf-8 -*-
"""Bounded SHORT mechanism expansion for the active three-regime scope.

This lab is intentionally separate from the older broad-universe routers.  It
uses only BTC/ETH/SOL, the 730-day window, and the two active SHORT regimes.
Mechanisms and macro/context states are pre-registered; symbol/context/horizon
selection is made on train data only, and only a small per-regime shortlist is
sent to the canonical evaluator.
"""

from __future__ import annotations

import argparse
import json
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (24, 48, 72, 96, 120, 144)
SCOPE_DAYS = 730
COST_BPS = 20.0
TARGET_BPS = 70_000.0


@dataclass(frozen=True)
class Mechanism:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _prep(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    value = frame.copy()
    value.attrs = {"symbol": symbol, "timeframe": "1h", "oi_source": frame.attrs.get("oi_source", "unknown")}
    close = pd.to_numeric(value["close"], errors="coerce")
    high = pd.to_numeric(value["high"], errors="coerce")
    low = pd.to_numeric(value["low"], errors="coerce")
    value["ema24_x"] = close.ewm(span=24, adjust=False, min_periods=24).mean()
    value["ema96_x"] = close.ewm(span=96, adjust=False, min_periods=96).mean()
    value["high12_x"] = high.rolling(12, min_periods=12).max().shift(1)
    value["high20_x"] = high.rolling(20, min_periods=20).max().shift(1)
    value["high48_x"] = high.rolling(48, min_periods=48).max().shift(1)
    value["low12_x"] = low.rolling(12, min_periods=12).min().shift(1)
    value["low20_x"] = low.rolling(20, min_periods=20).min().shift(1)
    value["low48_x"] = low.rolling(48, min_periods=48).min().shift(1)
    value["return6_x"] = close.pct_change(6)
    value["return24_x"] = close.pct_change(24)
    value["range_expansion_x"] = pd.to_numeric(value["range"], errors="coerce") / pd.to_numeric(value["range20_mean"], errors="coerce").replace(0, np.nan)
    return value


def _mechanisms() -> tuple[Mechanism, ...]:
    def upper_sweep(f: pd.DataFrame) -> pd.Series:
        return (f.high > f.high48_x) & (f.close < f.high48_x) & (f.close_location <= 0.45) & (f.flow_delta <= 0.0)

    def oi_break(f: pd.DataFrame) -> pd.Series:
        return (f.oi_pct_6 >= 0.005) & (f.close < f.low20_x) & (f.close_location <= 0.50) & (f.flow_delta <= 0.0)

    def oi_unwind_reclaim_fail(f: pd.DataFrame) -> pd.Series:
        return (f.oi_pct_6 <= -0.005) & (f.high > f.high20_x) & (f.close < f.high20_x) & (f.close_location <= 0.45) & (f.flow_delta <= 0.0)

    def rally_rollover(f: pd.DataFrame) -> pd.Series:
        return (f.return24_x >= 0.006) & (f.close < f.ema24_x) & (f.return6_x <= -0.001) & (f.flow_delta <= 0.0)

    def ema_retest(f: pd.DataFrame) -> pd.Series:
        return (f.ema24_x < f.ema96_x) & (f.high >= f.ema24_x) & (f.close < f.ema24_x) & (f.close_location <= 0.50) & (f.flow_delta <= 0.0)

    def leader_break(f: pd.DataFrame) -> pd.Series:
        return (f.relative_strength_24 >= 0.006) & (f.peer_basket_return_24 <= 0.0) & (f.close < f.low12_x) & (f.return6_x <= -0.001)

    def trend_break(f: pd.DataFrame) -> pd.Series:
        return (f.ema24_x < f.ema96_x) & (f.close < f.low48_x) & (f.range_position48 <= 0.45) & (f.rvol20 >= 0.80) & (f.flow_delta <= 0.0)

    def compression_break(f: pd.DataFrame) -> pd.Series:
        return (f.compression_ratio96 <= 1.0) & (f.shock_ratio >= 1.20) & (f.close < f.low20_x) & (f.close_location <= 0.50) & (f.flow_delta <= 0.0)

    def funding_rollover(f: pd.DataFrame) -> pd.Series:
        return (f.funding_z_48 >= 0.50) & (f.close < f.ema24_x) & (f.return6_x <= -0.001) & (f.flow_delta <= 0.0)

    def large_seller_break(f: pd.DataFrame) -> pd.Series:
        return (f.large_delta_ratio_50k <= -0.03) & (f.close < f.low20_x) & (f.close_location <= 0.45)

    return (
        Mechanism("upper_sweep", "48h upper-range sweep fails back below resistance with negative flow.", upper_sweep),
        Mechanism("oi_build_break", "OI builds while price accepts below a 20h floor.", oi_break),
        Mechanism("oi_unwind_reclaim_fail", "OI unwinds during an upper reclaim failure.", oi_unwind_reclaim_fail),
        Mechanism("rally_rollover", "A positive 24h rally rolls below EMA24 with negative short-term flow.", rally_rollover),
        Mechanism("ema_retest", "Downtrend EMA24 retest rejects with a weak close and negative flow.", ema_retest),
        Mechanism("leader_break", "Relative leader loses momentum while peers are not rising.", leader_break),
        Mechanism("trend_break", "Downtrend accepts below its 48h floor with participation.", trend_break),
        Mechanism("compression_break", "Compressed range expands into a downside break.", compression_break),
        Mechanism("funding_rollover", "Crowded-positive funding rolls below EMA24.", funding_rollover),
        Mechanism("large_seller_break", "Large-seller delta tail confirms a local-floor break.", large_seller_break),
    )


def _macro(frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    ret24 = pd.DataFrame({s: f.close.pct_change(24) for s, f in frames.items()})
    btc = frames["BTC"]
    btc24 = ret24["BTC"].reindex(btc.index)
    btc_close = pd.to_numeric(btc.close, errors="coerce")
    btc_ema24 = pd.to_numeric(btc.ema24_x, errors="coerce")
    breadth = ret24.lt(0.0).sum(axis=1)
    return {
        "none": pd.Series(True, index=btc.index),
        "btc_bear": btc24.le(0.0) & btc_close.lt(btc_ema24),
        "btc_weakening": btc24.diff(6).lt(0.0) & btc_close.lt(btc_ema24),
        "breadth2_down": breadth.ge(2),
        "breadth3_down": breadth.ge(3),
        "breadth_expanding": breadth.ge(2) & breadth.diff(6).ge(0.0),
        "eth_sol_down": ret24["ETH"].reindex(btc.index).le(0.0) & ret24["SOL"].reindex(btc.index).le(0.0),
    }


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(days)); split = start + (end - start) * 0.70
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            clipped = table.copy(); clipped.loc[(clipped.index < start) | (clipped.index > end), "regime_id"] = "OUT_OF_SCOPE"; frame.attrs["_contract_regime_table"] = clipped
    return start, split, end


def _stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if not len(arr): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(arr[arr > 0].sum()); neg = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(arr.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + horizon >= len(frame): continue
        entry = float(frame.open.iloc[i + 1]); close = float(frame.close.iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close): out.append((entry - close) / entry * 10000.0 - COST_BPS)
    return out


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_active_expansion_h{horizon}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, top_per_regime: int = 2) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    macro = _macro(frames); mechanisms = _mechanisms()
    # Cache causal event lists once, then score all combinations on train only.
    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            for mech in mechanisms:
                base = mech.fn(frame).fillna(False).astype(bool) & regime_mask
                for state_name, state in macro.items():
                    signal = base & state.reindex(frame.index).fillna(False)
                    for horizon in HORIZONS:
                        events = _events(frame, signal, horizon, start, end)
                        train = [t for t in events if t < split]; hold = [t for t in events if t >= split]
                        rows.append({"regime": regime, "symbol": symbol, "mechanism": mech.name, "macro_state": state_name, "horizon_bars": horizon, "train": _stats(_values(frame, train, horizon)), "holdout": _stats(_values(frame, hold, horizon)), "full": _stats(_values(frame, events, horizon)), "events": events})
    choices: dict[str, dict[str, Any]] = {}; shortlist: dict[str, list[dict[str, Any]]] = {}
    for regime in REGIMES:
        ranked: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            selected: dict[str, dict[str, Any]] = {}; train_vals: list[float] = []; hold_vals: list[float] = []; full_vals: list[float] = []
            for symbol in SYMBOLS:
                candidates = [r for r in rows if r["regime"] == regime and r["symbol"] == symbol and r["horizon_bars"] == horizon and int(r["train"]["trades"]) >= 10]
                if not candidates: continue
                pick = max(candidates, key=lambda r: float(r["train"]["net_bps"])); selected[symbol] = {k: pick[k] for k in ("symbol", "mechanism", "macro_state", "horizon_bars", "train", "holdout", "full")}
                train_vals += _values(frames[symbol], [t for t in pick["events"] if t < split], horizon); hold_vals += _values(frames[symbol], [t for t in pick["events"] if t >= split], horizon); full_vals += _values(frames[symbol], pick["events"], horizon)
            train = _stats(train_vals); hold = _stats(hold_vals); full = _stats(full_vals); score = float(train["net_bps"]) if int(train["trades"]) >= 20 else -1e18
            ranked.append({"regime": regime, "horizon_bars": horizon, "selected_by_symbol": selected, "train": train, "holdout": hold, "full": full, "selection_score": score})
        ordered = sorted(ranked, key=lambda x: (-float(x["selection_score"]), int(x["horizon_bars"]))); shortlist[regime] = ordered[:max(1, int(top_per_regime))]; choices[regime] = ordered[0] if ordered else {}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"mechanisms": [m.name for m in mechanisms], "macro": list(macro), "oi_sources": {s: frames[s].attrs.get("oi_source") for s in SYMBOLS}})
    validation: list[dict[str, Any]] = []
    for regime, picks in shortlist.items():
        for choice in picks:
            horizon = int(choice["horizon_bars"]); signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                pick = choice["selected_by_symbol"].get(symbol); signal = pd.Series(False, index=frame.index)
                if pick:
                    mech = next(m for m in mechanisms if m.name == pick["mechanism"]); state = macro[pick["macro_state"]].reindex(frame.index).fillna(False); regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); signal = mech.fn(frame).fillna(False).astype(bool) & state & regime_mask & (frame.index >= start) & (frame.index < end)
                signals[symbol] = signal
            spec = ExperimentSpec(experiment_id=f"short_70k_active_expansion_{regime}_{horizon}_{len(validation)}", candidate_id="SHORT_70K_ACTIVE_MECHANISM_EXPANSION", candidate_version="short_70k_active_mechanism_expansion_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "per_symbol_expanded_mechanism_macro_router", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": {s: {"mechanism": p.get("mechanism"), "macro_state": p.get("macro_state")} for s, p in choice["selected_by_symbol"].items()}, "selection": "train_only_per_symbol_expanded_mechanism_macro_horizon", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validation.append(result)
    return {"schema_version": "short_70k_active_mechanism_expansion_v1", "report": "SHORT_70K_ACTIVE_MECHANISM_EXPANSION", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": [m.name for m in mechanisms], "macro_states": list(macro), "horizons": list(HORIZONS), "selection": "per_symbol_train_only_expanded_mechanism_macro_horizon", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": choices, "shortlist_by_regime": shortlist, "canonical_validation": validation, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": choices, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in validation], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--top-per-regime", type=int, default=2); parser.add_argument("--save", default="analysis/reports/short_70k_active_mechanism_expansion_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_per_regime=max(1, int(args.top_per_regime))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), 1), r.get("status")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
