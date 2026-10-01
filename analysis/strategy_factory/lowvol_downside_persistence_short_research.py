# -*- coding: utf-8 -*-
"""Research-only SIDEWAYS_LOWVOL downside-persistence SHORT search.

This is a regime-scoped continuation mechanism, not an upper-auction fade:
price is already in the lower part of the prior balance, 24h drift is weak,
and the closed candle shows unusually active negative flow.  It is deliberately
kept separate from the strategy registry; this module only emits an immutable
research report.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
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
REPORT_VERSION = "lowvol_downside_persistence_short_research_v1"

EXIT_GRID = (
    ExitSpec("fixed_8", 8),
    ExitSpec("fixed_12", 12),
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("protected_2atr_1r_48", 48, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec("protected_1p5atr_1r_48", 48, stop_atr_mult=1.5, target_rr=1.0),
    ExitSpec("protected_2atr_0p75r_48", 48, stop_atr_mult=2.0, target_rr=0.75),
    ExitSpec("protected_2atr_1p5r_48", 48, stop_atr_mult=2.0, target_rr=1.5),
    ExitSpec("retrace_25pct_48", 48, retrace_fraction=0.25),
    ExitSpec("retrace_50pct_48", 48, retrace_fraction=0.50),
    ExitSpec(
        "trail_2atr_1p5r_48",
        48,
        stop_atr_mult=2.0,
        target_rr=1.5,
        break_even_rr=1.0,
        trailing_activation_rr=1.0,
        trailing_atr_mult=1.5,
    ),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_lowvol_downside_persistence_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


@dataclass(frozen=True)
class PersistenceHypothesis:
    family: str
    range_position_max: float
    return24_max: float
    flow_max: float
    rvol_min: float
    compression_max: float
    breadth_max: float | None = None
    require_below_ema96: bool = False
    efficiency_min: float = 0.0
    shock_ratio_min: float = 0.0
    atr_rank_max: float = 0.65

    @property
    def mechanism(self) -> str:
        return (
            "In low-volatility balance, lower-half location plus negative 24h drift "
            "and active sell flow indicate downside acceptance rather than a failed-auction fade."
        )


def _hypotheses() -> list[PersistenceHypothesis]:
    # A small pre-registered grid around mechanism-level choices.  The grid is
    # intentionally compact so the report can be audited without optimization.
    params = (
        (0.30, -0.03, -0.05, 1.00, 1.20),
        (0.30, 0.00, -0.05, 1.20, 1.00),
        (0.40, -0.03, -0.05, 1.00, 1.20),
        (0.40, 0.00, -0.05, 1.20, 1.00),
        (0.40, -0.01, -0.05, 1.20, 1.20),
        (0.40, 0.00, -0.02, 1.00, 1.00),
        (0.50, -0.03, -0.05, 1.00, 1.20),
        (0.50, 0.00, -0.05, 1.20, 1.20),
        (0.50, -0.03, 0.00, 1.00, 1.20),
        (0.60, 0.00, -0.02, 1.00, 1.20),
        (0.40, 0.00, -0.05, 1.20, 1.20),
        (0.30, 0.00, -0.02, 1.20, 1.00),
    )
    base = [
        PersistenceHypothesis(
            family=f"downside_persistence_rp{int(rp*100):02d}_ret{int(ret*100):+03d}_flow{int(flow*100):+03d}_rv{int(rv*100):03d}_cmp{int(comp*100):03d}",
            range_position_max=rp,
            return24_max=ret,
            flow_max=flow,
            rvol_min=rv,
            compression_max=comp,
        )
        for rp, ret, flow, rv, comp in params
    ]
    # Context variants test whether downside persistence is a broad-market
    # continuation (breadth <= 0) and/or a lower-timeframe trend (below EMA96),
    # rather than a coin-specific dip.  They remain pre-registered variants of
    # the same mechanism, not post-hoc promotion rules.
    base.extend(
        [
            PersistenceHypothesis(
                family="downside_persistence_breadth0_ema96",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                require_below_ema96=True,
            ),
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
                family="downside_persistence_ema96",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                require_below_ema96=True,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient_breadth0",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient_lowrank",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.50,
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
                family="downside_impulse_efficient09_breadth0",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.09,
                shock_ratio_min=1.00,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_upperrange",
                range_position_max=0.50,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_flow02",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.02,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_rv100",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.00,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_cmp120",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.20,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_ret01",
                range_position_max=0.40,
                return24_max=-0.01,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=0.0,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
            PersistenceHypothesis(
                family="downside_impulse_efficient10_breadth01",
                range_position_max=0.40,
                return24_max=0.00,
                flow_max=-0.05,
                rvol_min=1.20,
                compression_max=1.00,
                breadth_max=-0.01,
                efficiency_min=0.10,
                shock_ratio_min=1.50,
                atr_rank_max=0.65,
            ),
        ]
    )
    # Boundary grid for the efficient-impulse refinement.  These are all
    # declared before the deep replay and differ only in the regime-strength
    # thresholds; no post-run candidate rule is inferred from a single point.
    for efficiency_min in (0.08, 0.09, 0.10):
        for shock_ratio_min in (1.00, 1.25, 1.50):
            base.append(
                PersistenceHypothesis(
                    family=f"downside_impulse_boundary_e{int(efficiency_min*100):02d}_s{int(shock_ratio_min*100):03d}",
                    range_position_max=0.40,
                    return24_max=0.00,
                    flow_max=-0.05,
                    rvol_min=1.20,
                    compression_max=1.00,
                    breadth_max=0.0,
                    efficiency_min=efficiency_min,
                    shock_ratio_min=shock_ratio_min,
                    atr_rank_max=0.65,
                )
            )
    return base


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    payload = frame[["open", "high", "low", "close", "volume"]]
    return hashlib.sha256(pd.util.hash_pandas_object(payload, index=True).to_numpy().tobytes()).hexdigest()


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
    random_runs: int = 250,
    exit_names: tuple[str, ...] | None = None,
    family_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    hypotheses = [
        item for item in _hypotheses()
        if not family_names or item.family in set(family_names)
    ]
    exits = tuple(e for e in EXIT_GRID if not exit_names or e.name in set(exit_names))
    data_snapshot = canonical_hash({s: _snapshot(frames[s]) for s in symbols})
    context_snapshot = canonical_hash({s: {"oi_source": frames[s].attrs.get("oi_source", "unknown"), "mechanism": "downside_persistence"} for s in symbols})
    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in exits:
            spec = ExperimentSpec(
                experiment_id=f"lowvol_{hypothesis.family}_{exit_spec.name}",
                candidate_id="LOWVOL_DOWNSIDE_PERSISTENCE_SHORT",
                candidate_version=REPORT_VERSION,
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=symbols,
                execution_profile=_profile(exit_spec),
                exit_spec=exit_spec,
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals: dict[str, pd.Series] = {}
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
                signals[symbol] = signal.fillna(False).astype(bool)
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.family,
                "regime": REGIME,
                "mechanism": hypothesis.mechanism,
                "params": {
                    "range_position_max": hypothesis.range_position_max,
                    "return24_max": hypothesis.return24_max,
                    "flow_max": hypothesis.flow_max,
                    "rvol_min": hypothesis.rvol_min,
                    "compression_max": hypothesis.compression_max,
                    "breadth_max": hypothesis.breadth_max,
                    "require_below_ema96": hypothesis.require_below_ema96,
                    "efficiency_min": hypothesis.efficiency_min,
                    "shock_ratio_min": hypothesis.shock_ratio_min,
                    "atr_rank_max": hypothesis.atr_rank_max,
                },
                "selection": "pre_registered_lowvol_downside_persistence_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LOWVOL_DOWNSIDE_PERSISTENCE_SHORT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": REGIME,
            "regime_policy": "classifier regime_id == SIDEWAYS_LOWVOL",
            "families": [item.family for item in hypotheses],
            "exits": [item.name for item in exits],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_lowvol_downside_persistence_short_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "context_coverage": {
            s: {
                "bars": int((frames[s].index >= scope_start).sum()),
                "oi_non_null": int(frames[s].loc[frames[s].index >= scope_start, "open_interest"].notna().sum()),
                "funding_non_null": int(frames[s].loc[frames[s].index >= scope_start, "funding_rate"].notna().sum()),
                "oi_source": frames[s].attrs.get("oi_source", "unknown"),
            }
            for s in symbols
        },
        "hypotheses": [
            {
                "family": item.family,
                "regime": REGIME,
                "mechanism": item.mechanism,
                "params": {
                    "range_position_max": item.range_position_max,
                    "return24_max": item.return24_max,
                    "flow_max": item.flow_max,
                    "rvol_min": item.rvol_min,
                    "compression_max": item.compression_max,
                    "breadth_max": item.breadth_max,
                    "require_below_ema96": item.require_below_ema96,
                    "efficiency_min": item.efficiency_min,
                    "shock_ratio_min": item.shock_ratio_min,
                    "atr_rank_max": item.atr_rank_max,
                },
            }
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--family", action="append", dest="family_names")
    parser.add_argument("--save", default="analysis/reports/lowvol_downside_persistence_short_research_v1.json")
    args = parser.parse_args()
    report = run(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        random_runs=max(10, int(args.random_runs)),
        exit_names=tuple(args.exit_names) if args.exit_names else None,
        family_names=tuple(args.family_names) if args.family_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
