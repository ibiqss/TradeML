# -*- coding: utf-8 -*-
"""Bounded SHORT search using Binance 5M positioning ratios.

The metrics archive supplies causal long/short and taker long/short ratios
since 2021-12.  This lab tests a small set of crowding/rollover hypotheses on
the 730-day 1H SHORT universe; it never creates a candidate or runtime state.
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


def _join_positioning(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    root = Path("data/futures_context")
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        path = root / f"{symbol}USDT_metrics_5m.parquet"
        metrics = pd.read_parquet(path)
        metrics["create_time"] = pd.to_datetime(metrics["create_time"], utc=True)
        metrics = metrics.set_index("create_time").sort_index()
        columns = ["count_long_short_ratio", "sum_long_short_ratio", "sum_taker_long_short_vol_ratio", "count_toptrader_long_short_ratio"]
        available = [column for column in columns if column in metrics.columns]
        # Last closed 5M observation in each 1H candle is the as-of value.
        hourly = metrics[available].resample("1h").last()
        value = frame.join(hourly, how="left")
        # ``DataFrame.join`` drops custom attrs.  Preserve the canonical
        # regime table from _load_frames; otherwise evaluate_experiment would
        # rebuild a different regime partition after adding positioning
        # columns and the signal sample would no longer match the frozen core.
        regime_table = frame.attrs.get("_contract_regime_table")
        if isinstance(regime_table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = regime_table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        value["count_ls_ratio"] = pd.to_numeric(value["count_long_short_ratio"], errors="coerce")
        value["taker_ls_ratio"] = pd.to_numeric(value["sum_taker_long_short_vol_ratio"], errors="coerce")
        value["count_ls_z"] = (value["count_ls_ratio"] - value["count_ls_ratio"].shift(1).rolling(288, min_periods=144).mean()) / value["count_ls_ratio"].shift(1).rolling(288, min_periods=144).std()
        value["taker_ls_z"] = (value["taker_ls_ratio"] - value["taker_ls_ratio"].shift(1).rolling(288, min_periods=144).mean()) / value["taker_ls_ratio"].shift(1).rolling(288, min_periods=144).std()
        value["positioning_ready"] = value[["count_ls_ratio", "taker_ls_ratio"]].notna().all(axis=1)
        value.attrs["positioning_source"] = str(path)
        out[symbol] = value
    return out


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


def _impulse(f: pd.DataFrame) -> pd.Series:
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


def _families() -> tuple[Hypothesis, ...]:
    return (
        Hypothesis("impulse_crowded_long", "Downside impulse while the account long/short ratio is crowded long.", lambda f: _impulse(f) & (f["count_ls_ratio"] >= 1.20)),
        Hypothesis("impulse_crowded_long_z", "Downside impulse with a positive positioning-ratio z-score.", lambda f: _impulse(f) & (f["count_ls_z"] >= 1.0)),
        Hypothesis("impulse_taker_sell", "Downside impulse with taker long/short volume ratio below 0.80.", lambda f: _impulse(f) & (f["taker_ls_ratio"] <= 0.80)),
        Hypothesis("impulse_long_crowding_rollover", "Crowded longs roll over while the downside impulse is active.", lambda f: _impulse(f) & (f["count_ls_ratio"] >= 1.20) & (f["count_ls_ratio"].diff(6) <= -0.10)),
        Hypothesis("impulse_taker_rollover", "Taker positioning rolls toward sellers during a downside impulse.", lambda f: _impulse(f) & (f["taker_ls_ratio"].diff(6) <= -0.10) & (f["taker_ls_ratio"] <= 1.0)),
        Hypothesis("positioning_breakdown", "Crowded-long positioning breaks down below EMA24 with negative flow.", lambda f: (f["count_ls_ratio"] >= 1.20) & (f["count_ls_ratio"].diff(6) <= -0.10) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.02) & (f["close_location"] <= 0.45)),
        Hypothesis("taker_sell_acceptance", "Taker sellers dominate while price accepts a fresh lower range.", lambda f: (f["taker_ls_ratio"] <= 0.80) & (f["close"] < f["low48_prev"]) & (f["close_location"] <= 0.40) & (f["flow_delta"] <= -0.02) & (f["rvol20"] >= 1.0)),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_positioning_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "positioning"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _join_positioning(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "positioning_source": f.attrs.get("positioning_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "positioning_source": f.attrs.get("positioning_source")} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_positioning_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_POSITIONING_RESEARCH",
                candidate_version="short_70k_positioning_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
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
            result["mechanism_research"] = {"family": family.name, "description": family.description, "regime": REGIME, "horizon_bars": horizon, "selection": "pre_registered_positioning_context_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_positioning_search_v1", "report": "SHORT_70K_POSITIONING_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "families": [{"name": f.name, "description": f.description} for f in _families()], "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_positioning_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
