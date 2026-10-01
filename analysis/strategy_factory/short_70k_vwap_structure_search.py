# -*- coding: utf-8 -*-
"""Research-only SHORT search using volume-weighted price acceptance.

This is intentionally orthogonal to the frozen downside-impulse family.  It
tests whether losing VWAP (or rejecting a VWAP retest from below) is a causal
state transition for shorts, rather than another range/flow threshold.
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
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (24, 48, 96)
REGIME = "SIDEWAYS_LOWVOL"


@dataclass(frozen=True)
class Hypothesis:
    name: str
    regime: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _regime(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _add_vwap(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        volume = pd.to_numeric(value["volume"], errors="coerce").replace(0.0, np.nan)
        typical = (value["high"] + value["low"] + value["close"]) / 3.0
        value["vwap96"] = (typical * volume).rolling(96, min_periods=48).sum() / volume.rolling(96, min_periods=48).sum()
        vwap_dev = value["close"] - value["vwap96"]
        dev_std = vwap_dev.shift(1).rolling(96, min_periods=48).std().replace(0.0, np.nan)
        value["vwap_z96"] = vwap_dev / dev_std
        value["vwap_slope24"] = value["vwap96"].pct_change(24)
        value["vwap_distance_bps"] = (value["close"] / value["vwap96"] - 1.0) * 10000.0
        # Preserve the canonical regime partition and source lineage across
        # the copied frame; VWAP is an OHLCV-derived closed-candle feature.
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        out[symbol] = value
    return out


def _families() -> tuple[Hypothesis, ...]:
    # A balance upper failure that crosses below the volume-weighted fair
    # value on the closed signal candle.
    return (
        Hypothesis(
            "upper_vwap_failed_reclaim_short",
            "SIDEWAYS_LOWVOL",
            "Upper-range failed auction plus a closed-candle loss of VWAP; negative flow confirms seller acceptance.",
            lambda f: (
                _regime(f, "SIDEWAYS_LOWVOL")
                & (f["high"] > f["high48_prev"])
                & (f["close"] < f["high48_prev"])
                & (f["close"] < f["vwap96"])
                & (f["close"].shift(1) > f["vwap96"].shift(1))
                & (f["flow_delta"] <= -0.01)
                & (f["close_location"] <= 0.45)
                & (f["rvol20"] >= 0.90)
            ),
        ),
        Hypothesis(
            "vwap_retest_rejection_short",
            "HIGH_VOL_TREND",
            "Downtrend retests VWAP from below and rejects it with a weak close and negative flow.",
            lambda f: (
                _regime(f, "HIGH_VOL_TREND")
                & (f["ema24"] < f["ema96"])
                & (f["high"] >= f["vwap96"])
                & (f["close"] < f["vwap96"])
                & (f["vwap_slope24"] <= 0.0)
                & (f["close_location"] <= 0.40)
                & (f["flow_delta"] <= -0.01)
                & (f["rvol20"] >= 0.90)
            ),
        ),
        Hypothesis(
            "vwap_downside_acceptance_short",
            "SIDEWAYS_SHOCK",
            "Shock regime accepts below VWAP and the prior local floor with expanding downside participation.",
            lambda f: (
                _regime(f, "SIDEWAYS_SHOCK")
                & (f["close"] < f["low20_prev"])
                & (f["close"] < f["vwap96"])
                & (f["vwap_slope24"] <= 0.0)
                & (f["shock_ratio"] >= 1.0)
                & (f["flow_delta"] <= -0.02)
                & (f["close_location"] <= 0.40)
                & (f["rvol20"] >= 1.0)
            ),
        ),
        Hypothesis(
            "vwap_extreme_fade_short",
            "SIDEWAYS_LOWVOL",
            "Overextended positive VWAP deviation rolls below the short EMA with negative flow, without requiring a range sweep.",
            lambda f: (
                _regime(f, "SIDEWAYS_LOWVOL")
                & (f["vwap_z96"] >= 1.5)
                & (f["close"] < f["ema12"])
                & (f["close"] < f["vwap96"])
                & (f["vwap_slope24"] <= f["vwap_slope24"].shift(1))
                & (f["flow_delta"] <= -0.01)
                & (f["peer_basket_return_24"] <= 0.0)
            ),
        ),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_vwap_structure_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _add_vwap(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "vwap_window": 96} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    families = _families()
    for family in families:
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_vwap_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_VWAP_STRUCTURE_RESEARCH",
                candidate_version="short_70k_vwap_structure_v1",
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
                "selection": "pre_registered_vwap_structure_set",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_vwap_structure_search_v1",
        "report": "SHORT_70K_VWAP_STRUCTURE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "vwap_asof": "closed signal candle", "no_promotion": True},
        "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in families],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_vwap_structure_search_1h_730d_20260830.json")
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
