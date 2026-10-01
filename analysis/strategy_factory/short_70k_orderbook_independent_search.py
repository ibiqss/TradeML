# -*- coding: utf-8 -*-
"""Bounded, independent SHORT research using historical order-book states.

This module deliberately does not import the frozen SHORT core.  It tests a
small, pre-registered set of causal order-book mechanisms across the declared
1H universe.  Missing book hours are treated as missing observations: a
signal cannot be emitted without a complete book snapshot, and the report
keeps coverage visible instead of silently forward-filling it.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import (
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]
    regime: str = "ALL_CONTEXT"


def _join_orderbook(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    root = Path("data/orderbook_context")
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        path = root / f"{symbol}USDT_bookdepth_1h.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        book = pd.read_parquet(path)
        book["timestamp"] = pd.to_datetime(book["timestamp"], utc=True)
        book = book.set_index("timestamp").sort_index()
        cols = [
            "book_snapshot_count", "book_max_gap_seconds",
            "book_imbalance_1_0_last", "book_imbalance_1_0_mean",
            "book_imbalance_1_0_p10", "book_imbalance_1_0_p90",
            "book_bid_depletion_1_0", "book_bid_replenishment_1_0",
            "book_ask_withdrawal_1_0", "book_imbalance_2_0_last",
            "book_imbalance_2_0_p10", "book_imbalance_5_0_last",
        ]
        available = [c for c in cols if c in book.columns]
        value = frame.join(book[available], how="left")
        # ``DataFrame.join`` does not reliably retain attrs; keep the
        # canonical regime table and lineage metadata for union/replay users.
        value.attrs.update(frame.attrs)
        # The canonical feature layer exposes 48H highs but not a 24H high;
        # derive this strictly from prior closed candles for the book event.
        value["high24_prev"] = value["high"].rolling(24, min_periods=24).max().shift(1)
        value["depth_imbalance"] = value["book_imbalance_1_0_last"]
        value["depth_imbalance_mean"] = value["book_imbalance_1_0_mean"]
        value["depth_imbalance_change6"] = value["depth_imbalance"].diff(6)
        value["depth_imbalance_change3"] = value["depth_imbalance"].diff(3)
        value["bid_depletion"] = value["book_bid_depletion_1_0"]
        value["bid_replenishment"] = value["book_bid_replenishment_1_0"]
        value["ask_withdrawal"] = value["book_ask_withdrawal_1_0"]
        value["book_ready"] = value[
            ["depth_imbalance", "bid_depletion", "bid_replenishment", "ask_withdrawal"]
        ].notna().all(axis=1)
        value["book_quality"] = (
            (value["book_snapshot_count"] >= 60)
            & (value["book_max_gap_seconds"] <= 120)
        )
        value["book_ready"] &= value["book_quality"].fillna(False)
        value.attrs["orderbook_source"] = str(path)
        value.attrs["symbol"] = symbol
        out[symbol] = value
    return out


def _families() -> tuple[Hypothesis, ...]:
    # The signals below are mechanism-defined events, not re-tuned copies of
    # the frozen downside-impulse candidate.  All thresholds are fixed before
    # replay and use only the closed signal candle and prior bars.
    def book_flip_down(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= -0.05)
            & (f["depth_imbalance_change6"] <= -0.10)
            & (f["depth_imbalance_mean"] <= 0.0)
        )

    def multi_depth_bearish(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= -0.05)
            & (f["book_imbalance_2_0_last"] <= -0.03)
            & (f["book_imbalance_5_0_last"] <= -0.02)
            & (f["bid_depletion"] <= -0.05)
        )

    def bid_vacuum_after_high(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["high"] > f["high24_prev"])
            & (f["close"] < f["high24_prev"])
            & (f["close_location"] <= 0.40)
            & (f["depth_imbalance"] <= -0.05)
            & (f["bid_depletion"] <= -0.10)
        )

    def ask_persistence_rollover(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= 0.0)
            & (f["ask_withdrawal"] <= -0.05)
            & (f["bid_depletion"] <= -0.05)
            & (f["depth_imbalance_change3"] <= -0.02)
        )

    def pressure_divergence(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["return24"] >= 0.0)
            & (f["depth_imbalance"] <= -0.05)
            & (f["depth_imbalance_change6"] <= -0.05)
            & (f["close_location"] <= 0.55)
        )

    def replenishment_failure(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= -0.03)
            & (f["bid_depletion"] <= -0.05)
            & (f["bid_replenishment"] <= 0.05)
            & (f["book_imbalance_2_0_last"] <= 0.0)
        )

    def intrahour_extreme_offer(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= -0.05)
            & (f["depth_imbalance"] <= f["book_imbalance_1_0_p10"])
            & (f["ask_withdrawal"] <= 0.0)
        )

    def upper_book_failure(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["high"] > f["high48_prev"])
            & (f["close"] < f["high48_prev"])
            & (f["close_location"] <= 0.45)
            & (f["depth_imbalance_change6"] <= -0.05)
            & (f["bid_depletion"] <= -0.05)
        )

    def book_downside_acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["close"] < f["low20_prev"])
            & (f["depth_imbalance"] <= -0.03)
            & (f["bid_depletion"] <= -0.05)
            & (f["ask_withdrawal"] <= 0.0)
            & (f["close_location"] <= 0.45)
        )

    def depth_reversal_from_bid(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance_change6"] <= -0.12)
            & (f["depth_imbalance"] <= -0.02)
            & (f["book_imbalance_5_0_last"] <= 0.0)
            & (f["bid_replenishment"] <= 0.10)
        )

    return (
        Hypothesis("book_flip_down", "Negative 1% depth imbalance after a six-hour book deterioration.", book_flip_down),
        Hypothesis("multi_depth_bearish", "Bearish imbalance consensus at 1%, 2%, and 5% depth with bid depletion.", multi_depth_bearish),
        Hypothesis("bid_vacuum_after_high", "Upper excursion rejected while near-touch bid liquidity is depleted.", bid_vacuum_after_high),
        Hypothesis("ask_persistence_rollover", "Persistent ask stack plus weakening bid-side book.", ask_persistence_rollover),
        Hypothesis("pressure_divergence", "Price remains firm while the book turns materially offer-heavy.", pressure_divergence),
        Hypothesis("replenishment_failure", "Negative imbalance where depleted bids fail to replenish.", replenishment_failure),
        Hypothesis("intrahour_extreme_offer", "Within-hour lower-tail book imbalance with no ask withdrawal.", intrahour_extreme_offer),
        Hypothesis("upper_book_failure", "Failed upper auction confirmed by worsening depth imbalance.", upper_book_failure),
        Hypothesis("book_downside_acceptance", "Close below prior range low with multi-condition book acceptance.", book_downside_acceptance),
        Hypothesis("depth_reversal_from_bid", "Large six-hour deterioration across near and deeper book levels.", depth_reversal_from_bid),
    )


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_orderbook_independent_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "orderbook"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 30) -> dict:
    frames = _join_orderbook(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "book_source": f.attrs.get("orderbook_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"orderbook_source": f.attrs.get("orderbook_source"), "ready_rows": int(f["book_ready"].sum())} for s, f in frames.items()})
    results = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_orderbook_independent_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_ORDERBOOK_INDEPENDENT_RESEARCH",
                candidate_version="short_70k_orderbook_independent_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=family.regime,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": family.name,
                "description": family.description,
                "regime": family.regime,
                "horizon_bars": horizon,
                "selection": "pre_registered_independent_orderbook_set",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_orderbook_independent_search_v1",
        "report": "SHORT_70K_ORDERBOOK_INDEPENDENT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "book_asof": "closed signal candle", "missing_book": "signal blocked", "no_promotion": True},
        "context_coverage": {symbol: {"book_rows": int(frame["book_ready"].sum()), "book_ready_pct": float(frame["book_ready"].mean()), "book_source": frame.attrs.get("orderbook_source")} for symbol, frame in frames.items()},
        "families": [{"name": f.name, "description": f.description, "regime": f.regime} for f in _families()],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/short_70k_orderbook_independent_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float((x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18)), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        hold = result.get("pooled", {}).get("holdout", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(hold.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
