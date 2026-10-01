# -*- coding: utf-8 -*-
"""Research-only SHORT search using the historical 1H order-book context.

This is a small, pre-registered mechanism set rather than an indicator
mining loop.  Book state is observed on the closed signal candle and the
position enters at the next candle open under the shared contract.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]
    regime: str = REGIME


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
            "book_snapshot_count",
            "book_max_gap_seconds",
            "book_imbalance_1_0_last",
            "book_imbalance_1_0_mean",
            "book_imbalance_1_0_p10",
            "book_imbalance_1_0_p90",
            "book_bid_depletion_1_0",
            "book_bid_replenishment_1_0",
            "book_ask_withdrawal_1_0",
            "book_imbalance_2_0_last",
            "book_imbalance_5_0_last",
        ]
        available = [column for column in cols if column in book.columns]
        value = frame.join(book[available], how="left")
        value["depth_imbalance"] = value["book_imbalance_1_0_last"]
        value["depth_imbalance_change6"] = value["depth_imbalance"].diff(6)
        value["bid_depletion"] = value["book_bid_depletion_1_0"]
        value["ask_withdrawal"] = value["book_ask_withdrawal_1_0"]
        value["book_ready"] = value[["depth_imbalance", "bid_depletion", "ask_withdrawal"]].notna().all(axis=1)
        value.attrs["orderbook_source"] = str(path)
        value.attrs["symbol"] = symbol
        out[symbol] = value
    return out


def _families() -> tuple[Hypothesis, ...]:
    def impulse(f: pd.DataFrame) -> pd.Series:
        return (
            (f["range_position48"] <= 0.40)
            & (f["return24"] <= 0.00)
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= -0.05)
            & (f["rvol20"] >= 1.20)
            & (f["compression_ratio96"] <= 1.00)
            & (f["efficiency_96"] >= 0.08)
            & (f["shock_ratio"] >= 1.00)
            & (f["atr_rank_240"] <= 0.65)
            & (f["peer_basket_return_24"] <= 0.0)
        )

    def upper_reject(f: pd.DataFrame) -> pd.Series:
        return (
            (f["high"] > f["high48_prev"])
            & (f["close"] < f["high48_prev"])
            & (f["close_location"] <= 0.35)
            & (f["rvol20"] >= 0.90)
            & (f["depth_imbalance"] <= 0.0)
            & (f["bid_depletion"] <= -0.05)
            & (f["ask_withdrawal"] <= 0.05)
        )

    def upper_reject_strict(f: pd.DataFrame) -> pd.Series:
        return upper_reject(f) & (f["depth_imbalance"] <= -0.05) & (f["bid_depletion"] <= -0.10)

    def impulse_book(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["depth_imbalance"] <= 0.0) & (f["bid_depletion"] <= -0.05)

    def impulse_book_strict(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["depth_imbalance"] <= -0.05) & (f["bid_depletion"] <= -0.10) & (f["ask_withdrawal"] <= 0.05)

    def acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            (f["agg_large_sell_quote_50k"] > f["large_sell_p95_240"])
            & (f["close"] < f["low20_prev"])
            & ((f["range"] / f["range20_mean"]) >= 1.05)
            & (f["taker_buy_ratio"] <= 0.48)
            & (f["close_location"] <= 0.40)
            & (f["depth_imbalance"] <= 0.0)
            & (f["bid_depletion"] <= -0.05)
        )

    def book_break(f: pd.DataFrame) -> pd.Series:
        return (
            (f["close"] < f["ema24"])
            & (f["ema24"] < f["ema96"])
            & (f["flow_delta"] <= 0.0)
            & (f["depth_imbalance"] <= -0.05)
            & (f["bid_depletion"] <= -0.10)
            & (f["depth_imbalance_change6"] <= -0.05)
        )

    def ask_stack_failure(f: pd.DataFrame) -> pd.Series:
        return (
            (f["high"] > f["high48_prev"])
            & (f["close"] < f["high48_prev"])
            & (f["close_location"] <= 0.45)
            & (f["depth_imbalance"] <= -0.05)
            & (f["ask_withdrawal"] <= 0.0)
            & (f["depth_imbalance_change6"] <= -0.02)
        )

    return (
        Hypothesis("upper_reject_book", "Upper failed auction with weak book imbalance and bid depletion.", upper_reject),
        Hypothesis("upper_reject_book_strict", "Upper failed auction with strict bid depletion and ask stack persistence.", upper_reject_strict),
        Hypothesis("impulse_book", "Frozen low-vol downside impulse plus negative book imbalance.", impulse_book),
        Hypothesis("impulse_book_strict", "Frozen downside impulse plus strict bid depletion and non-withdrawing asks.", impulse_book_strict),
        Hypothesis("sell_acceptance_book", "Accepted downside break with large-sell flow and weak book.", acceptance, "SIDEWAYS_SHOCK"),
        Hypothesis("book_break_transition", "EMA downtrend with contemporaneous book imbalance deterioration.", book_break, "TRANSITION"),
        Hypothesis("ask_stack_failure", "Upper rejection accompanied by worsening imbalance and persistent asks.", ask_stack_failure),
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
        profile_id="closed_candle_next_open_short_orderbook_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "orderbook"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 30) -> dict[str, Any]:
    frames = _join_orderbook(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "book_source": f.attrs.get("orderbook_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "orderbook_source": f.attrs.get("orderbook_source")} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_orderbook_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_ORDERBOOK_RESEARCH",
                candidate_version="short_70k_orderbook_v1",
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
            result["mechanism_research"] = {"family": family.name, "description": family.description, "regime": family.regime, "horizon_bars": horizon, "selection": "pre_registered_orderbook_context_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {
        "schema_version": "short_70k_orderbook_search_v1",
        "report": "SHORT_70K_ORDERBOOK_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "book_asof": "closed signal candle", "no_promotion": True},
        "context_coverage": {symbol: {"book_rows": int(frame["book_ready"].sum()), "book_ready_pct": float(frame["book_ready"].mean())} for symbol, frame in frames.items()},
        "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in _families()],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/short_70k_orderbook_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float((x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18)), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
