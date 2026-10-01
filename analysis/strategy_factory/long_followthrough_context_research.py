# -*- coding: utf-8 -*-
"""Research-only context combinations for causal LONG follow-through.

The active LONG setup is kept frozen.  This lab only asks whether the existing
derivatives, aggressive-flow, price-acceptance and cross-asset context can
separate a genuine continuation from a setup that immediately exhausts.  It
never writes a candidate, shadow bundle, live pointer or runtime state.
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "ALL_CONTEXT"
HORIZON_BARS = 48
ENTRY_LATENCY = 2
REPORT_VERSION = "long_followthrough_context_research_v1"


@dataclass(frozen=True)
class ContextGate:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _base(frame: pd.DataFrame) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= 0.60)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= 0.02)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (slope >= 0.005)
    ).fillna(False).astype(bool)


def _gate_specs() -> tuple[tuple[str, str], ...]:
    # These are deliberately small, pre-declared combinations.  The thresholds
    # come from the existing autopsy (not from a post-hoc search of this run).
    return (
        ("baseline_control", "frozen active LONG setup"),
        ("oi_expansion", "base + OI 6-bar expansion >= 0.5%"),
        ("oi_expansion_24", "base + OI 6-bar expansion >= 0.5% and 24-bar OI non-negative"),
        ("large_buy_participation", "base + large 50k delta >= 0.03"),
        ("oi_large_buy", "base + OI expansion + large 50k buy participation"),
        ("flow_persistence", "base + current and prior closed-bar flow >= 0.02"),
        ("oi_flow_persistence", "base + OI expansion + two closed bars of positive flow"),
        ("oi_flow_price_acceptance", "base + OI expansion + large flow + non-exhaustion close"),
        ("oi_flow_peer_confirmation", "base + OI expansion + non-decelerating flow + peer confirmation"),
        ("no_funding_crowding", "base + OI expansion + funding z-score below +1.5"),
    )


def _signals(frame: pd.DataFrame, name: str) -> pd.Series:
    base = _base(frame)
    oi6 = pd.to_numeric(frame["oi_pct_6"], errors="coerce")
    oi24 = pd.to_numeric(frame["oi_pct_24"], errors="coerce")
    flow = pd.to_numeric(frame["flow_delta"], errors="coerce")
    large = pd.to_numeric(frame["large_delta_ratio_50k"], errors="coerce")
    close_location = pd.to_numeric(frame["close_location"], errors="coerce")
    peer = pd.to_numeric(frame["peer_basket_return_24"], errors="coerce")
    funding_z = pd.to_numeric(frame["funding_z_48"], errors="coerce")
    oi_expand = oi6 >= 0.005
    flow_persist = (flow >= 0.02) & (flow.shift(1) >= 0.02)
    flow_not_decelerating = flow >= flow.shift(1).rolling(3, min_periods=3).mean()
    large_buy = large >= 0.03
    # close_location < .85 rejects a top-of-candle exhaustion bar while the
    # active base already requires a positive/accepted close above EMA24.
    non_exhaustion = (close_location >= 0.55) & (close_location < 0.85)

    masks = {
        "baseline_control": base,
        "oi_expansion": base & oi_expand,
        "oi_expansion_24": base & oi_expand & (oi24 >= 0.0),
        "large_buy_participation": base & large_buy,
        "oi_large_buy": base & oi_expand & large_buy,
        "flow_persistence": base & flow_persist,
        "oi_flow_persistence": base & oi_expand & flow_persist,
        "oi_flow_price_acceptance": base & oi_expand & large_buy & non_exhaustion,
        "oi_flow_peer_confirmation": base & oi_expand & flow_not_decelerating & (peer >= 0.005),
        "no_funding_crowding": base & oi_expand & (funding_z < 1.5),
    }
    return masks[name].fillna(False).astype(bool)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_followthrough_context_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= scope_start, "regime_id"] = REGIME
        frame.attrs["_contract_regime_table"] = table


def run(*, scope_days: int = 730, random_runs: int = 50) -> dict[str, Any]:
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
    data_snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})
    context_snapshot = canonical_hash(
        {
            symbol: {
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
                "features": ["oi_pct_6", "oi_pct_24", "funding_z_48", "flow_delta", "large_delta_ratio_50k"],
            }
            for symbol in SYMBOLS
        }
    )
    profile = _profile()
    results: list[dict[str, Any]] = []
    for name, description in _gate_specs():
        signals = {symbol: _signals(frames[symbol], name) for symbol in SYMBOLS}
        spec = ExperimentSpec(
            experiment_id=f"{name}_h48_lat2_{scope_days}d",
            candidate_id="LONG_FOLLOWTHROUGH_CONTEXT_RESEARCH",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=profile,
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            base_latency_bars=ENTRY_LATENCY,
            latency_grid=(0, 1, 2, 4),
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": name,
            "mechanism": "causal continuation context: derivatives positioning + aggressive flow + price acceptance",
            "description": description,
            "selection": "predeclared_context_combinations_from_existing_autopsy",
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_FOLLOWTHROUGH_CONTEXT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "regime": REGIME,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
        },
        "execution_contract": {
            "profile_id": profile.profile_id,
            "entry_latency_bars": ENTRY_LATENCY,
            "horizon_bars": HORIZON_BARS,
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "context_coverage": {
            symbol: {
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
                "oi_pct_6": float(frames[symbol].loc[frames[symbol].index >= scope_start, "oi_pct_6"].notna().mean() * 100.0),
                "oi_pct_24": float(frames[symbol].loc[frames[symbol].index >= scope_start, "oi_pct_24"].notna().mean() * 100.0),
                "funding_z_48": float(frames[symbol].loc[frames[symbol].index >= scope_start, "funding_z_48"].notna().mean() * 100.0),
                "large_delta_ratio_50k": float(frames[symbol].loc[frames[symbol].index >= scope_start, "large_delta_ratio_50k"].notna().mean() * 100.0),
            }
            for symbol in SYMBOLS
        },
        "gates": [{"name": name, "description": description} for name, description in _gate_specs()],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/long_followthrough_context_research_730d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    output = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    for result in report["results"]:
        pooled = result["pooled"]
        full = pooled["full"]
        print(
            f"{result['mechanism_research']['family']} | n={full['trade_count']} "
            f"net={full['net_return_bps']:.1f} pf={full['pf'] or 0:.3f} "
            f"recent={pooled['recent_120d']['net_return_bps']:.1f} "
            f"holdout={pooled['holdout']['net_return_bps']:.1f} "
            f"stress={pooled['stress']['net_return_bps']:.1f} status={result['status']}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
