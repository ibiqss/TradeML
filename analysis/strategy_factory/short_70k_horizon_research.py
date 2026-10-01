# -*- coding: utf-8 -*-
"""Research-only horizon extension for the frozen SHORT mechanisms.

This is deliberately a small, pre-registered experiment.  It does not alter
signals, create candidates, write bundles, or promote anything to shadow/live.
The only question is whether the already observed low-volatility downside
continuation edge is being truncated by the fixed 48-bar horizon.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.lowvol_downside_persistence_short_research import (  # noqa: E402
    PersistenceHypothesis,
    _profile,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (24, 48, 72, 96, 120, 144)


HYPOTHESES = (
    PersistenceHypothesis(
        family="downside_persistence_breadth0",
        range_position_max=0.40,
        return24_max=0.00,
        flow_max=-0.05,
        rvol_min=1.20,
        compression_max=1.00,
        breadth_max=0.0,
    ),
    PersistenceHypothesis(
        family="downside_impulse_efficient08_breadth0",
        range_position_max=0.40,
        return24_max=0.00,
        flow_max=-0.05,
        rvol_min=1.20,
        compression_max=1.00,
        breadth_max=0.0,
        efficiency_min=0.08,
        shock_ratio_min=1.00,
        atr_rank_max=0.65,
    ),
    PersistenceHypothesis(
        family="downside_impulse_boundary_e10_s100",
        range_position_max=0.40,
        return24_max=0.00,
        flow_max=-0.05,
        rvol_min=1.20,
        compression_max=1.00,
        breadth_max=0.0,
        efficiency_min=0.10,
        shock_ratio_min=1.00,
        atr_rank_max=0.65,
    ),
)


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table


def _signals(frames: dict[str, pd.DataFrame], hypothesis: PersistenceHypothesis) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        signal = (
            (frame["range_position48"] <= hypothesis.range_position_max)
            & (frame["return24"] <= hypothesis.return24_max)
            & (frame["close"] < frame["ema24"])
            & (frame["flow_delta"] <= hypothesis.flow_max)
            & (frame["rvol20"] >= hypothesis.rvol_min)
            & (frame["compression_ratio96"] <= hypothesis.compression_max)
            & (frame["efficiency_96"] >= hypothesis.efficiency_min)
            & (frame["shock_ratio"] >= hypothesis.shock_ratio_min)
            & (frame["atr_rank_240"] <= hypothesis.atr_rank_max)
        )
        if hypothesis.breadth_max is not None:
            signal &= frame["peer_basket_return_24"] <= hypothesis.breadth_max
        if hypothesis.require_below_ema96:
            signal &= frame["close"] < frame["ema96"]
        out[symbol] = signal.fillna(False).astype(bool)
    return out


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash(
        {
            symbol: {
                "rows": int(len(frame)),
                "start": frame.index.min().isoformat(),
                "end": frame.index.max().isoformat(),
            }
            for symbol, frame in frames.items()
        }
    )
    context_snapshot = canonical_hash(
        {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown"), "family": "downside_continuation"} for symbol in SYMBOLS}
    )
    results: list[dict[str, Any]] = []
    for hypothesis in HYPOTHESES:
        signals = _signals(frames, hypothesis)
        for horizon in HORIZONS:
            exit_spec = ExitSpec(f"fixed_{horizon}", horizon)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_horizon_{hypothesis.family}_{horizon}",
                candidate_id="SHORT_70K_HORIZON_RESEARCH",
                candidate_version="short_70k_horizon_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(exit_spec),
                exit_spec=exit_spec,
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "regime": REGIME,
                "horizon_bars": horizon,
                "selection": "pre_registered_horizon_extension",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
            pooled = result.get("pooled", {}).get("full", {})
            print(
                hypothesis.family,
                horizon,
                pooled.get("trade_count"),
                round(float(pooled.get("net_return_bps") or 0.0), 1),
                result.get("status"),
            )
    return {
        "schema_version": "short_70k_horizon_research_v1",
        "report": "SHORT_70K_HORIZON_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {
            "regime": REGIME,
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "recent_days": 120,
        },
        "pre_registered_hypotheses": [
            {
                "family": item.family,
                "range_position_max": item.range_position_max,
                "return24_max": item.return24_max,
                "flow_max": item.flow_max,
                "rvol_min": item.rvol_min,
                "compression_max": item.compression_max,
                "breadth_max": item.breadth_max,
                "efficiency_min": item.efficiency_min,
                "shock_ratio_min": item.shock_ratio_min,
                "atr_rank_max": item.atr_rank_max,
            }
            for item in HYPOTHESES
        ],
        "horizons": list(HORIZONS),
        "results": results,
        "report_hash": canonical_hash({"results": results, "data_snapshot": data_snapshot, "context_snapshot": context_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_horizon_research_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
