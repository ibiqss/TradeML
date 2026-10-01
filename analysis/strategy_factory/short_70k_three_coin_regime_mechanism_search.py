# -*- coding: utf-8 -*-
"""Three-coin, regime-isolated SHORT mechanism research.

This lab is deliberately narrower than the historical wide-universe screens:
only BTC/ETH/SOL are loaded and every mechanism is evaluated inside one
canonical regime at a time.  The families are causal price-action hypotheses
with optional flow/OI context; parameters are not fitted from the full
sample.  The top common candidates are subsequently replayed through the
canonical evaluator so this file never creates a candidate or shadow bundle.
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
    replay_events,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (12, 24, 48, 72, 96, 120, 144)
SCOPE_DAYS = 730
COST_BPS = 20.0


@dataclass(frozen=True)
class Mechanism:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _prep(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Add causal setup features while keeping source lineage scalar-only."""

    value = frame.copy()
    # Some historical loaders carry a DataFrame-valued regime table in attrs;
    # pandas compares attrs during rolling/concat and that is ambiguous.  The
    # canonical evaluator recomputes the table, so retain only scalar attrs.
    value.attrs = {"symbol": symbol, "timeframe": "1h", "oi_source": frame.attrs.get("oi_source", "unknown")}
    close = pd.to_numeric(value["close"], errors="coerce")
    high = pd.to_numeric(value["high"], errors="coerce")
    low = pd.to_numeric(value["low"], errors="coerce")
    value["ema12_research"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
    value["ema24_research"] = close.ewm(span=24, adjust=False, min_periods=24).mean()
    value["prior_high12_research"] = high.rolling(12, min_periods=12).max().shift(1)
    value["prior_high24_research"] = high.rolling(24, min_periods=24).max().shift(1)
    value["prior_low12_research"] = low.rolling(12, min_periods=12).min().shift(1)
    value["prior_low24_research"] = low.rolling(24, min_periods=24).min().shift(1)
    value["return6_research"] = close.pct_change(6)
    value["range_ratio_research"] = (high - low) / (high - low).rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    flow = pd.to_numeric(value.get("flow_delta", value.get("delta_ratio")), errors="coerce")
    value["flow_z24_research"] = (flow - flow.rolling(24, min_periods=8).mean()) / flow.rolling(24, min_periods=8).std().replace(0.0, np.nan)
    # These are explicit aliases so the hypotheses remain readable even when
    # a source loader changes its feature spelling.
    value["flow_research"] = flow
    value["close_loc_research"] = pd.to_numeric(value.get("close_location", 0.5), errors="coerce")
    value["atr_rank_research"] = pd.to_numeric(value.get("atr_rank_240", np.nan), errors="coerce")
    value["shock_ratio_research"] = pd.to_numeric(value.get("shock_ratio", np.nan), errors="coerce")
    value["oi6_research"] = pd.to_numeric(value.get("oi_pct_6", np.nan), errors="coerce")
    value["crowd_research"] = pd.to_numeric(value.get("crowd_ratio", np.nan), errors="coerce")
    value["return24_research"] = pd.to_numeric(value.get("return24", close.pct_change(24)), errors="coerce")
    value["relative24_research"] = pd.to_numeric(value.get("relative_strength_24", 0.0), errors="coerce")
    value["peer24_research"] = pd.to_numeric(value.get("peer_basket_return_24", 0.0), errors="coerce")
    value["large_buy_research"] = pd.to_numeric(value.get("agg_large_buy_quote_50k", np.nan), errors="coerce")
    value["large_buy_p95_research"] = pd.to_numeric(value.get("large_buy_p95_240", np.nan), errors="coerce")
    value["large_delta_research"] = pd.to_numeric(value.get("large_delta_ratio_50k", 0.0), errors="coerce")
    return value


def _mechanisms() -> tuple[Mechanism, ...]:
    """Pre-register broad, causal mechanisms before looking at rankings."""

    def upper_failed_auction(f: pd.DataFrame) -> pd.Series:
        return (
            (f["high"] > f["prior_high24_research"])
            & (f["close"] < f["prior_high24_research"])
            & (f["close_loc_research"] <= 0.45)
            & (f["flow_research"] <= 0.0)
        )

    def upper_failed_large_buy(f: pd.DataFrame) -> pd.Series:
        return (
            (f["large_buy_research"] > f["large_buy_p95_research"])
            & (f["high"] > f["prior_high12_research"])
            & (f["close"] < f["prior_high12_research"])
            & (f["close_loc_research"] <= 0.50)
            & (f["large_delta_research"] <= 0.0)
        )

    def rally_exhaustion_rollover(f: pd.DataFrame) -> pd.Series:
        return (
            (f["return24_research"] >= 0.006)
            & (f["close"] < f["ema12_research"])
            & (f["flow_research"] <= 0.0)
            & (f["flow_z24_research"] <= 0.0)
        )

    def oi_crowded_rollover(f: pd.DataFrame) -> pd.Series:
        return (
            (f["crowd_research"] >= 1.05)
            & (f["oi6_research"] <= 0.0)
            & (f["close"] < f["prior_low24_research"])
            & (f["flow_research"] <= 0.0)
        )

    def oi_build_breakdown(f: pd.DataFrame) -> pd.Series:
        return (
            (f["oi6_research"] >= 0.005)
            & (f["return6_research"] <= -0.003)
            & (f["close"] < f["prior_low12_research"])
            & (f["close_loc_research"] <= 0.50)
        )

    def relative_leader_exhaustion(f: pd.DataFrame) -> pd.Series:
        return (
            (f["relative24_research"] >= 0.006)
            & (f["peer24_research"] >= 0.0)
            & (f["return6_research"] <= -0.001)
            & (f["close"] < f["prior_low12_research"])
            & (f["close_loc_research"] <= 0.50)
        )

    def ema_retest_failure(f: pd.DataFrame) -> pd.Series:
        return (
            (f["high"] >= f["ema24_research"])
            & (f["close"] < f["ema24_research"])
            & (f["close"] < f["low"] .shift(1))
            & (f["flow_research"] <= 0.0)
        )

    def shock_breakdown(f: pd.DataFrame) -> pd.Series:
        return (
            (f["shock_ratio_research"] >= 1.20)
            & (f["close"] < f["prior_low12_research"])
            & (f["close_loc_research"] <= 0.60)
            & (f["return6_research"] <= -0.002)
        )

    return (
        Mechanism("upper_failed_auction", "Upper-range sweep fails back below the prior 24h high with negative flow.", upper_failed_auction),
        Mechanism("upper_failed_large_buy", "Large buying attacks the upper range but price cannot hold the breakout.", upper_failed_large_buy),
        Mechanism("rally_exhaustion_rollover", "A positive 24h rally rolls below EMA12 while flow deteriorates.", rally_exhaustion_rollover),
        Mechanism("oi_crowded_rollover", "Crowded long positioning rolls over through a prior floor.", oi_crowded_rollover),
        Mechanism("oi_build_breakdown", "Open interest builds while price accepts below a local floor.", oi_build_breakdown),
        Mechanism("relative_leader_exhaustion", "A relative leader loses momentum and breaks its local floor.", relative_leader_exhaustion),
        Mechanism("ema_retest_failure", "EMA24 retest fails and the next close breaks the prior low.", ema_retest_failure),
        Mechanism("shock_breakdown", "A shock-range expansion accepts lower with negative short-term return.", shock_breakdown),
    )


def _values(frame: pd.DataFrame, indices: pd.Index, horizon: int) -> np.ndarray:
    if len(indices) == 0:
        return np.asarray([], dtype=float)
    positions = np.asarray([int(frame.index.get_loc(item)) for item in indices], dtype=int)
    entry = pd.to_numeric(frame["open"].iloc[positions + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[positions + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - COST_BPS


def _simple_stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = float(values[values > 0.0].sum())
    losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values)
    dd = np.maximum.accumulate(curve) - curve
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins / losses) if losses > 0 else None,
        "win_rate": float((values > 0.0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    return start, split, end


def _candidate_row(
    frame: pd.DataFrame,
    regime_table: pd.DataFrame,
    mechanism: Mechanism,
    regime: str,
    horizon: int,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    signal = mechanism.signal(frame).fillna(False).astype(bool)
    signal &= regime_table["regime_id"].eq(regime).reindex(frame.index).fillna(False)
    signal &= (frame.index >= start) & (frame.index < end)
    events = non_overlapping_event_index(frame, signal, int(horizon))
    train_events = events[events < split]
    hold_events = events[events >= split]
    train = _simple_stats(_values(frame, train_events, horizon))
    hold = _simple_stats(_values(frame, hold_events, horizon))
    full = _simple_stats(_values(frame, events, horizon))
    return {
        "mechanism": mechanism.name,
        "description": mechanism.description,
        "regime": regime,
        "horizon_bars": int(horizon),
        "signal_count": int(signal.sum()),
        "train": train,
        "holdout": hold,
        "full": full,
        "train_score": float(train["net_bps"]) if int(train["trades"]) else -1e18,
    }


def _canonical_profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_three_coin_short_h{int(horizon)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def run(
    *,
    scope_days: int = SCOPE_DAYS,
    top_per_regime: int = 3,
    random_runs: int = 50,
    mechanism_set: tuple[Mechanism, ...] | None = None,
) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    regime_tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    # A caller may provide a pre-registered mechanism set for an isolated
    # research run.  The default remains the original family set so existing
    # reports are reproducible; custom sets are never promoted automatically.
    mechanisms = tuple(mechanism_set) if mechanism_set is not None else _mechanisms()

    rows: list[dict[str, Any]] = []
    common_by_regime: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, dict[str, Any]] = {}
    # Common family/horizon selection pools the three coins on the train
    # portion.  This is less flexible (and less overfit-prone) than choosing
    # one family from the full sample for every symbol.
    for regime in REGIMES:
        pooled: list[dict[str, Any]] = []
        for mechanism in mechanisms:
            for horizon in HORIZONS:
                train_values: list[float] = []
                hold_values: list[float] = []
                full_values: list[float] = []
                signal_counts: dict[str, int] = {}
                for symbol, frame in frames.items():
                    row = _candidate_row(frame, regime_tables[symbol], mechanism, regime, horizon, start, split, end)
                    signal_counts[symbol] = int(row["signal_count"])
                    train_values.extend(_values(frame, non_overlapping_event_index(frame, mechanism.signal(frame).fillna(False).astype(bool) & regime_tables[symbol]["regime_id"].eq(regime) & (frame.index >= start) & (frame.index < split), horizon), horizon))
                    hold_values.extend(_values(frame, non_overlapping_event_index(frame, mechanism.signal(frame).fillna(False).astype(bool) & regime_tables[symbol]["regime_id"].eq(regime) & (frame.index >= split) & (frame.index < end), horizon), horizon))
                    full_values.extend(_values(frame, non_overlapping_event_index(frame, mechanism.signal(frame).fillna(False).astype(bool) & regime_tables[symbol]["regime_id"].eq(regime) & (frame.index >= start) & (frame.index < end), horizon), horizon))
                train = _simple_stats(np.asarray(train_values, dtype=float))
                hold = _simple_stats(np.asarray(hold_values, dtype=float))
                full = _simple_stats(np.asarray(full_values, dtype=float))
                pooled.append({
                    "mechanism": mechanism.name,
                    "description": mechanism.description,
                    "regime": regime,
                    "horizon_bars": int(horizon),
                    "signal_counts": signal_counts,
                    "train": train,
                    "holdout": hold,
                    "full": full,
                    "selection_score": float(train["net_bps"]) if int(train["trades"]) >= (5 if regime in {"HIGH_VOL_TREND", "SIDEWAYS_SHOCK"} else 20) else -1e18,
                })
        ranked = sorted(pooled, key=lambda item: (-float(item["selection_score"]), item["mechanism"], int(item["horizon_bars"])))
        common_by_regime[regime] = ranked[: max(1, int(top_per_regime))]
        selected[regime] = ranked[0] if ranked else {}
        rows.extend(ranked[:20])

    # Canonical controls are intentionally limited to the train-selected top
    # rows.  The evaluator owns latency, random timing, stress and MC logic;
    # this script only supplies the causal signal and the explicit regime.
    canonical: list[dict[str, Any]] = []
    mechanism_map = {item.name: item for item in mechanisms}
    data_snapshot = canonical_hash({s: {"rows": len(frames[s]), "start": frames[s].index.min().isoformat(), "end": frames[s].index.max().isoformat()} for s in SYMBOLS})
    context_snapshot = canonical_hash({s: {"oi_source": frames[s].attrs.get("oi_source"), "features": "three_coin_regime_mechanism_v1"} for s in SYMBOLS})
    for regime, candidates in common_by_regime.items():
        for candidate in candidates:
            mechanism = mechanism_map[candidate["mechanism"]]
            horizon = int(candidate["horizon_bars"])
            # Keep canonical replay on the same declared 730-day window used
            # by the train-only screen.  Without this explicit clip the
            # evaluator quite correctly replays the complete history, which
            # would make the screen and validation incomparable.
            signals = {
                symbol: (
                    mechanism.signal(frames[symbol]).fillna(False).astype(bool)
                    & (frames[symbol].index >= start)
                    & (frames[symbol].index < end)
                )
                for symbol in SYMBOLS
            }
            spec = ExperimentSpec(
                experiment_id=f"short_70k_three_coin_{regime.lower()}_{mechanism.name}_h{horizon}",
                candidate_id="SHORT_70K_THREE_COIN_REGIME_RESEARCH",
                candidate_version="short_70k_three_coin_regime_mechanism_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=SYMBOLS,
                execution_profile=_canonical_profile(horizon),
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
                "family": mechanism.name,
                "description": mechanism.description,
                "regime": regime,
                "horizon_bars": horizon,
                "selection": "common_family_horizon_selected_on_pooled_train_only",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            canonical.append(result)

    return {
        "schema_version": "short_70k_three_coin_regime_mechanism_search_v1",
        "report": "SHORT_70K_THREE_COIN_REGIME_MECHANISM_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "search_policy": {"families": [item.name for item in mechanisms], "horizons": list(HORIZONS), "selection": "pooled_train_only_common_family_horizon", "cost_bps": COST_BPS, "no_promotion": True},
        "selected_by_regime": selected,
        "screen_top_by_regime": common_by_regime,
        "screen_rows": rows,
        "canonical_validation": canonical,
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"selected_by_regime": selected, "canonical_status": [(x.get("status"), x.get("mechanism_research", {}).get("family"), x.get("mechanism_research", {}).get("regime")) for x in canonical]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_regime_mechanism_search_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, item in report["selected_by_regime"].items():
        print(regime, item.get("mechanism"), item.get("horizon_bars"), item.get("full", {}).get("trades"), round(float(item.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(item.get("holdout", {}).get("net_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        pooled = result.get("pooled", {})
        full = pooled.get("full", {}) if isinstance(pooled, dict) else {}
        mr = result.get("mechanism_research", {})
        print("canonical", mr.get("regime"), mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
