# -*- coding: utf-8 -*-
"""Bounded SHORT search for a two-stage upside failure mechanism.

This study is deliberately separate from the frozen downside impulse core.
It looks for a causal sequence in the low-volatility range: an upside sweep
or crowded extension fails to gain acceptance, then a closed candle confirms
the bearish structure.  The small hypothesis set is fixed before replay and
uses the same 730-day/closed-candle/next-open contract as every other SHORT
study.  It is research-only.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (8, 12, 24, 48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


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


def _lowvol(f: pd.DataFrame) -> pd.Series:
    table = f.attrs.get("_contract_regime_table")
    return table["regime_id"].reindex(f.index).eq(REGIME).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=f.index)


def _families() -> tuple[Hypothesis, ...]:
    def sweep_base(f: pd.DataFrame) -> pd.Series:
        return _lowvol(f) & (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["close_location"] <= 0.45)

    return (
        Hypothesis("upper_sweep_negative_flow", "Upper 48h sweep fails back inside the range with negative flow and positive prior drift.", lambda f: sweep_base(f) & (f["return24"] >= 0.0) & (f["flow_delta"] <= -0.02)),
        Hypothesis("upper_sweep_positive_flow_exhaustion", "Upper sweep is still bought, but closes weakly after an efficient positive extension.", lambda f: sweep_base(f) & (f["return24"] >= 0.01) & (f["flow_delta"] >= 0.02) & (f["efficiency_96"] >= 0.08)),
        Hypothesis("upper_sweep_ema_rollover", "Upper sweep followed by EMA12 rollover and a close below EMA12.", lambda f: sweep_base(f) & (f["close"] < f["ema12"]) & (f["ema12"].diff(3) < 0.0) & (f["flow_delta"] <= 0.0)),
        Hypothesis("upper_sweep_oi_crowding", "Upper sweep fails while six-hour OI and funding remain crowded-long proxies.", lambda f: sweep_base(f) & (f["oi_pct_6"] >= 0.005) & (f["funding_z_48"] >= 0.0) & (f["flow_delta"] <= 0.0)),
        Hypothesis("upper_sweep_oi_rollover", "Positive OI extension rolls over as the prior ceiling is rejected.", lambda f: sweep_base(f) & (f["oi_pct_6"] <= -0.005) & (f["flow_delta"] <= -0.01)),
        Hypothesis("two_bar_upper_breakdown", "Prior candle swept the high; the next closed candle breaks its low and remains below the range ceiling.", lambda f: _lowvol(f) & (f["high"].shift(1) > f["high48_prev"].shift(1)) & (f["close"] < f["low"].shift(1)) & (f["close"] < f["high48_prev"]) & (f["flow_delta"] <= -0.02)),
        Hypothesis("upper_sweep_peer_weakness", "Upper sweep fails while the coin loses relative strength to a weak peer basket.", lambda f: sweep_base(f) & (f["relative_strength_24"] >= 0.005) & (f["relative_strength_24"].diff(3) < 0.0) & (f["peer_basket_return_24"] <= 0.0) & (f["flow_delta"] <= 0.01)),
        Hypothesis("upper_sweep_range_expansion", "Upper failure has an expanded range and elevated volume, separating a real auction failure from noise.", lambda f: sweep_base(f) & ((f["range"] / f["range20_mean"]) >= 1.05) & (f["rvol20"] >= 1.0) & (f["flow_delta"] <= 0.0)),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_upper_failure_v1",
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
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_upper_failure_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_UPPER_FAILURE_RESEARCH",
                candidate_version="short_70k_upper_failure_v1",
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
            result["mechanism_research"] = {
                "family": family.name,
                "description": family.description,
                "regime": REGIME,
                "horizon_bars": horizon,
                "selection": "pre_registered_upper_failure_mechanism_set",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_upper_failure_search_v1",
        "report": "SHORT_70K_UPPER_FAILURE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "no_promotion": True},
        "families": [{"name": f.name, "description": f.description} for f in _families()],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_upper_failure_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)[:25]:
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
