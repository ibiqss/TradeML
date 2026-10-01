# -*- coding: utf-8 -*-
"""Research the LONG mechanism suggested by path attribution.

The frozen LONG control currently treats upper-range buyer flow as broad
upside acceptance.  Attribution showed that the historical edge is stronger
when that upper move is *not* cleanly accepted (balanced close or upper-wick
rejection).  This lab tests a small pre-registered family of that mechanism;
it does not alter any active/shadow configuration.

All variants use the same next-open, 1h, 10x, H48 contract and the same base
signal.  Only entry-time candle-structure conditions change.  The baseline is
always reported as a control so a higher return cannot be mistaken for a
better mechanism if it came from sample loss or timing drift.
"""

from __future__ import annotations

import argparse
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
REGIME = "ALL_CONTEXT"
HORIZON_BARS = 48
ENTRY_LATENCY = 2
REPORT_VERSION = "long_mechanism_variant_research_v1"


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str


HYPOTHESES = (
    Hypothesis("baseline_control", "frozen upside acceptance control; no candle-shape change"),
    Hypothesis("upper_failure_mild", "upper wick >= 0.25 OR close location <= 0.75"),
    Hypothesis("upper_failure", "upper wick >= 0.35 OR close location <= 0.65"),
    Hypothesis("balanced_rejection", "0.45 <= close location <= 0.75 AND upper wick >= 0.25"),
    Hypothesis("upper_failure_oi_not_expanding", "upper_failure AND oi_pct_6 <= 0.005"),
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_mechanism_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= scope_start, "regime_id"] = REGIME
        frame.attrs["_contract_regime_table"] = table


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


def _variant(frame: pd.DataFrame, hypothesis: Hypothesis) -> pd.Series:
    base = _base(frame)
    close_location = pd.to_numeric(frame["close_location"], errors="coerce")
    candle_range = (pd.to_numeric(frame["high"], errors="coerce") - pd.to_numeric(frame["low"], errors="coerce")).replace(0.0, pd.NA)
    upper_wick = (
        pd.to_numeric(frame["high"], errors="coerce")
        - pd.concat([pd.to_numeric(frame["open"], errors="coerce"), pd.to_numeric(frame["close"], errors="coerce")], axis=1).max(axis=1)
    ) / candle_range
    upper_wick = pd.to_numeric(upper_wick, errors="coerce")
    if hypothesis.name == "baseline_control":
        return base
    upper_failure_mild = (upper_wick >= 0.25) | (close_location <= 0.75)
    upper_failure = (upper_wick >= 0.35) | (close_location <= 0.65)
    if hypothesis.name == "upper_failure_mild":
        return (base & upper_failure_mild).fillna(False).astype(bool)
    if hypothesis.name == "upper_failure":
        return (base & upper_failure).fillna(False).astype(bool)
    if hypothesis.name == "balanced_rejection":
        return (base & close_location.between(0.45, 0.75) & (upper_wick >= 0.25)).fillna(False).astype(bool)
    if hypothesis.name == "upper_failure_oi_not_expanding":
        oi = pd.to_numeric(frame["oi_pct_6"], errors="coerce")
        return (base & upper_failure & (oi <= 0.005)).fillna(False).astype(bool)
    raise ValueError(hypothesis.name)


def run(*, scope_days: int = 180, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: "aggtrade_1h" for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []
    for hypothesis in HYPOTHESES:
        signals = {symbol: _variant(frames[symbol], hypothesis) for symbol in SYMBOLS}
        spec = ExperimentSpec(
            experiment_id=f"{hypothesis.name}_h48_lat2_{scope_days}d",
            candidate_id="LONG_MECHANISM_RESEARCH",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(),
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
            "family": hypothesis.name,
            "mechanism": "upper-range failed acceptance / balanced reclaim diagnostics",
            "description": hypothesis.description,
            "selection": "pre_registered_from_long_mechanism_attribution",
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_MECHANISM_VARIANT_RESEARCH",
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
            "profile_id": _profile().profile_id,
            "entry_latency_bars": ENTRY_LATENCY,
            "horizon_bars": HORIZON_BARS,
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "hypotheses": [hypothesis.__dict__ for hypothesis in HYPOTHESES],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=180)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/long_mechanism_variant_research_180d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    output = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    for result in report["results"]:
        pooled = result["pooled"]
        full = pooled["full"]
        print(
            f"{result['mechanism_research']['family']} | n={full['trade_count']} net={full['net_return_bps']:.1f} "
            f"pf={full['pf'] or 0:.3f} recent={pooled['recent_120d']['net_return_bps']:.1f} "
            f"holdout={pooled['holdout']['net_return_bps']:.1f} stress={pooled['stress']['net_return_bps']:.1f} status={result['status']}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
