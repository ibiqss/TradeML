# -*- coding: utf-8 -*-
"""5m execution search for SHORTs in the BTC/ETH/SOL regime map.

The market regime is determined from the last *closed* 1h candle and is
forward-filled into 5m candles only after that hour has closed.  This keeps
the high-volatility/shock sleeves from being discarded merely because their
1h state is sparse, while preserving a causal signal and a common three-coin
scope.  This is research evidence only; no candidate, bundle, or runtime
configuration is written.
"""

from __future__ import annotations

import argparse
import json
import sys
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
from analysis.strategy_factory.short_70k_5m_context_research import _families, _load  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES, SHORT_DECLARED_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (12, 24, 48, 96, 288, 576)  # 1h, 2h, 4h, 8h, 24h, 48h
SCOPE_DAYS = 730
COST_BPS = 20.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = float(values[values > 0.0].sum())
    losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values)
    dd = np.maximum.accumulate(curve) - curve
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0.0).mean()), "max_dd_bps": float(dd.max()) if len(dd) else 0.0}


def _values(frame: pd.DataFrame, events: pd.Index, horizon: int) -> np.ndarray:
    if len(events) == 0:
        return np.asarray([], dtype=float)
    pos = np.asarray([int(frame.index.get_loc(ts)) for ts in events], dtype=int)
    entry = pd.to_numeric(frame["open"].iloc[pos + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[pos + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - COST_BPS


def _regime_map(symbol: str, frame_5m: pd.DataFrame, frame_1h: pd.DataFrame) -> pd.Series:
    clean = frame_1h.copy()
    clean.attrs = {"symbol": symbol, "timeframe": "1h"}
    table = classify_regimes(clean, timeframe="1h")
    # Historical timestamps denote candle opens.  A regime derived from the
    # candle at T is usable only at T+1h, after that candle has closed.
    usable = pd.Series(table["regime_id"].to_numpy(), index=table.index + pd.Timedelta(hours=1), dtype="object")
    return usable.reindex(frame_5m.index, method="ffill")


def _direct_regime_map(symbol: str, frame_5m: pd.DataFrame) -> pd.Series:
    """Classify the closed 5m candle itself (no 1h look-ahead)."""

    clean = frame_5m.copy()
    clean.attrs = {"symbol": symbol, "timeframe": "5m"}
    return classify_regimes(clean, timeframe="5m")["regime_id"].reindex(frame_5m.index)


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    return start, split, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_5m_next_open_three_coin_regime_short_h{int(horizon)}_v1",
        timeframe="5m",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "oi"),
        entry_latency_bars=0,
    )


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 30, regime_source: str = "1h_asof", regimes: tuple[str, ...] = REGIMES) -> dict[str, Any]:
    selected_regimes = tuple(str(item).upper() for item in regimes)
    invalid_regimes = sorted(set(selected_regimes).difference(SHORT_DECLARED_REGIMES))
    if invalid_regimes:
        raise ValueError(f"unsupported regime(s): {', '.join(invalid_regimes)}")
    if not selected_regimes:
        raise ValueError("at least one regime is required")
    frames = {symbol: _load(symbol) for symbol in SYMBOLS}
    hourly = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    if regime_source not in {"1h_asof", "5m_direct"}:
        raise ValueError(f"unsupported regime_source: {regime_source}")
    regime_maps = {
        symbol: (_regime_map(symbol, frames[symbol], hourly[symbol]) if regime_source == "1h_asof" else _direct_regime_map(symbol, frames[symbol]))
        for symbol in SYMBOLS
    }
    # Make the alias explicit for the execution contract's context audit.
    for frame in frames.values():
        frame["open_interest"] = pd.to_numeric(frame.get("sum_open_interest"), errors="coerce")
        frame.attrs = {"timeframe": "5m"}
    start, split, end = _scope(frames, scope_days)
    families = _families()
    rows: list[dict[str, Any]] = []
    tops: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, dict[str, Any]] = {}
    for regime in selected_regimes:
        candidates: list[dict[str, Any]] = []
        for name, fn in families.items():
            for horizon in HORIZONS:
                train_values: list[float] = []
                hold_values: list[float] = []
                full_values: list[float] = []
                counts: dict[str, int] = {}
                for symbol, frame in frames.items():
                    signal = fn(frame).fillna(False).astype(bool) & regime_maps[symbol].eq(regime).fillna(False)
                    signal &= (frame.index >= start) & (frame.index < end)
                    events = non_overlapping_event_index(frame, signal, int(horizon))
                    counts[symbol] = int(len(events))
                    train_events = events[events < split]
                    hold_events = events[events >= split]
                    train_values.extend(_values(frame, train_events, horizon))
                    hold_values.extend(_values(frame, hold_events, horizon))
                    full_values.extend(_values(frame, events, horizon))
                train = _stats(np.asarray(train_values, dtype=float))
                hold = _stats(np.asarray(hold_values, dtype=float))
                full = _stats(np.asarray(full_values, dtype=float))
                min_train = 5 if regime in {"HIGH_VOL_TREND", "SIDEWAYS_SHOCK"} else 20
                candidates.append({"family": name, "regime": regime, "horizon_bars": int(horizon), "counts": counts, "train": train, "holdout": hold, "full": full, "selection_score": float(train["net_bps"]) if int(train["trades"]) >= min_train else -1e18})
        ranked = sorted(candidates, key=lambda item: (-float(item["selection_score"]), item["family"], int(item["horizon_bars"])))
        tops[regime] = ranked[: max(1, int(top_per_regime))]
        selected[regime] = ranked[0] if ranked else {}
        rows.extend(ranked[:20])

    data_snapshot = canonical_hash({s: {"rows": len(frames[s]), "start": frames[s].index.min().isoformat(), "end": frames[s].index.max().isoformat()} for s in SYMBOLS})
    context_snapshot = canonical_hash({s: {"regime_source": regime_source, "oi_source": "historical_metrics_5m"} for s in SYMBOLS})
    canonical: list[dict[str, Any]] = []
    for regime, choices in tops.items():
        for choice in choices:
            horizon = int(choice["horizon_bars"])
            fn: Callable[[pd.DataFrame], pd.Series] = families[choice["family"]]
            signals = {
                symbol: (
                    fn(frames[symbol]).fillna(False).astype(bool)
                    & regime_maps[symbol].eq(regime).fillna(False)
                    & (frames[symbol].index >= start)
                    & (frames[symbol].index < end)
                )
                for symbol in SYMBOLS
            }
            spec = ExperimentSpec(
                experiment_id=f"short_70k_three_coin_5m_{regime.lower()}_{choice['family']}_h{horizon}",
                candidate_id="SHORT_70K_THREE_COIN_5M_REGIME_RESEARCH",
                candidate_version="short_70k_three_coin_5m_regime_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="5m",
                # The signal already carries an external 1h as-of regime map;
                # ALL_CONTEXT prevents the evaluator from recomputing a 5m
                # regime with a different contract.
                regime_id="ALL_CONTEXT",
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
            result["mechanism_research"] = {"family": choice["family"], "regime": regime, "horizon_bars": horizon, "selection": "pooled_train_only_1h_regime_asof_5m_execution", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            canonical.append(result)

    return {"schema_version": "short_70k_three_coin_5m_regime_search_v1", "report": "SHORT_70K_THREE_COIN_5M_REGIME_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "5m", "regime_timeframe": regime_source, "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(selected_regimes)}, "search_policy": {"families": list(families), "horizons": list(HORIZONS), "selection": "pooled_train_only_common_family_horizon", "cost_bps": COST_BPS, "no_promotion": True}, "selected_by_regime": selected, "screen_top_by_regime": tops, "screen_rows": rows, "canonical_validation": canonical, "target": {"net_return_bps": 70000.0, "meaning": "per-regime research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "canonical": [(x.get("status"), x.get("mechanism_research")) for x in canonical]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--regime-source", choices=("1h_asof", "5m_direct"), default="1h_asof")
    parser.add_argument("--regimes", nargs="+", choices=sorted(SHORT_DECLARED_REGIMES), default=list(REGIMES), help="regimes to screen; defaults to the active two-regime scope")
    parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_5m_regime_search_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs)), regime_source=str(args.regime_source), regimes=tuple(args.regimes))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, choice in report["selected_by_regime"].items():
        print("selected", regime, choice.get("family"), choice.get("horizon_bars"), choice.get("full", {}).get("trades"), round(float(choice.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(choice.get("holdout", {}).get("net_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        p = result.get("pooled", {})
        f = p.get("full", {}) if isinstance(p, dict) else {}
        mr = result.get("mechanism_research", {})
        print("canonical", mr.get("regime"), mr.get("family"), mr.get("horizon_bars"), f.get("trade_count"), round(float(f.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
