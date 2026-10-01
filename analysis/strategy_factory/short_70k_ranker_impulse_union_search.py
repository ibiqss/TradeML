# -*- coding: utf-8 -*-
"""Bounded intersection/union test for the two strongest SIDEWAYS SHORT bases.

The causal ranker/context choice is selected exactly as in the existing
train-only study.  The downside-impulse mask is pre-registered and fixed.  We
evaluate ranker-only, impulse-only, their intersection and their union under
the common contract; no selection uses recent/holdout outcomes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _features, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _build_signal, _select  # noqa: E402


REGIME = "SIDEWAYS_LOWVOL"
HORIZON = 96
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _impulse(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.00)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["efficiency_96"] >= 0.08)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
        & (frame["peer_basket_return_24"] <= 0.0)
    ).fillna(False).astype(bool)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_ranker_impulse_union_h96_v1",
        timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    ranker_signals: dict[str, pd.Series] = {}
    selections: dict[str, Any] = {}
    for symbol, frame in frames.items():
        regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
        x = _features(frame)
        choice = _select(frame, regime_mask, x, horizon=HORIZON, start=start, split=split, end=end)
        if choice:
            ranker_signals[symbol] = _build_signal(frame, regime_mask, x, choice, start=start, end=end, horizon=HORIZON)
            selections[symbol] = {k: v for k, v in choice.items() if k != "train"}
        else:
            ranker_signals[symbol] = pd.Series(False, index=frame.index)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"ranker": "causal_ml_ranker_context_gate", "impulse": "downside_impulse_efficient08_breadth0", "combination": ["and", "or"]})
    names = ("ranker_only", "impulse_only", "ranker_and_impulse", "ranker_or_impulse")
    validations: list[dict[str, Any]] = []
    for name in names:
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            r = ranker_signals[symbol]
            i = _impulse(frame)
            if name == "ranker_only": signal = r
            elif name == "impulse_only": signal = i
            elif name == "ranker_and_impulse": signal = r & i
            else: signal = r | i
            signals[symbol] = signal.fillna(False).astype(bool)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_ranker_impulse_{name}", candidate_id="SHORT_70K_RANKER_IMPULSE_UNION_RESEARCH",
            candidate_version="short_70k_ranker_impulse_union_v1", sleeve="regime_short_research", side="SHORT",
            timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(), exit_spec=ExitSpec("fixed_96", HORIZON),
            data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120,
            holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901,
            base_latency_bars=0, latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "ranker_impulse_set_combination", "regime": REGIME, "horizon_bars": HORIZON, "combination": name, "base_selection": "ranker/context train_only; impulse pre_registered", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
        validations.append(result)
    return {"schema_version": "short_70k_ranker_impulse_union_v1", "report": "SHORT_70K_RANKER_IMPULSE_UNION", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": REGIME}, "selection": selections, "canonical_validation": validations, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selection": selections, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("combination")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=100); parser.add_argument("--save", default="analysis/reports/short_70k_ranker_impulse_union_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}); recent = result.get("pooled", {}).get("recent_120d", {}); hold = result.get("pooled", {}).get("holdout", {}); m = result.get("mechanism_research", {}); print(m.get("combination"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0), 1), round(float(recent.get("net_return_bps") or 0), 1), round(float(hold.get("net_return_bps") or 0), 1), result.get("status"), result.get("hard_failures"))


if __name__ == "__main__": main()
