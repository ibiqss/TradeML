# -*- coding: utf-8 -*-
"""Causal exit/horizon grid on the frozen train-selected SHORT router.

The symbol-family selection is read from the prior router artifact and is not
re-selected here.  Only the execution exit is varied, then every variant is
sent through the canonical full/recent/holdout/stress/latency/random/WF/MC
contract.  This is research-only and cannot create a candidate or bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_symbol_family_router_search import _families, _scope  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
ROUTER_ARTIFACT = "analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json"


def _profile(horizon: int, name: str) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_router_exit_{name}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _specs() -> tuple[tuple[str, ExitSpec], ...]:
    # Declared before this run's PnL is read.  The first four establish the
    # horizon ceiling; the rest are bounded causal risk/profit-management
    # hypotheses, not a parameter mine.
    return (
        ("fixed_h24", ExitSpec("fixed_24", 24)),
        ("fixed_h48", ExitSpec("fixed_48", 48)),
        ("fixed_h72", ExitSpec("fixed_72", 72)),
        ("fixed_h96", ExitSpec("fixed_96", 96)),
        ("atr_stop_2_h48", ExitSpec("atr_stop_2_h48", 48, stop_atr_mult=2.0)),
        ("atr_stop_3_h48", ExitSpec("atr_stop_3_h48", 48, stop_atr_mult=3.0)),
        ("retrace_50_h48", ExitSpec("retrace_50_h48", 48, retrace_fraction=0.50)),
        ("retrace_70_h48", ExitSpec("retrace_70_h48", 48, retrace_fraction=0.70)),
        (
            "mfe_ladder_h48",
            ExitSpec(
                "mfe_ladder_h48",
                48,
                hard_stop_bps=1000.0,
                mfe_stop_steps=((200.0, -300.0), (400.0, -100.0), (700.0, 100.0)),
            ),
        ),
        (
            "mfe_ladder_stale_tighten_h48",
            ExitSpec(
                "mfe_ladder_stale_tighten_h48",
                48,
                hard_stop_bps=1000.0,
                mfe_stop_steps=((200.0, -300.0), (400.0, -100.0), (700.0, 100.0)),
                stale_high_tighten_bars=8,
            ),
        ),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    artifact = Path(ROUTER_ARTIFACT)
    source = json.loads(artifact.read_text(encoding="utf-8")) if artifact.exists() else {}
    selected = source.get("selected_family_by_symbol") or {}
    if set(selected) != set(SYMBOLS):
        raise RuntimeError(f"router artifact missing fixed selection: {selected}")
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, _split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}
    signals = {
        symbol: families[str(selected[symbol])].signal(frames[symbol]).fillna(False).astype(bool)
        for symbol in SYMBOLS
    }
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "router_artifact": artifact.name} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name, exit_spec in _specs():
        horizon = int(exit_spec.horizon_bars)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_router_exit_{name}",
            candidate_id="SHORT_70K_ROUTER_EXIT_GRID_RESEARCH",
            candidate_version="short_70k_router_exit_grid_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(horizon, name),
            exit_spec=exit_spec,
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": "frozen_symbol_family_router",
            "router_artifact": artifact.as_posix(),
            "selected_family_by_symbol": selected,
            "exit_variant": name,
            "exit_spec": exit_spec.to_dict(),
            "selection": "router_selection_frozen_from_prior_train_only_artifact",
            "target_net_return_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
        full = result.get("pooled", {}).get("full", {})
        print(name, full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"), result.get("hard_failures"))
    return {
        "schema_version": "short_70k_router_exit_grid_v1",
        "report": "SHORT_70K_ROUTER_EXIT_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "router_selection": {"source_artifact": artifact.as_posix(), "selected_family_by_symbol": selected, "selection_not_repeated": True},
        "pre_registered_exit_grid": [{"name": name, "exit_spec": spec.to_dict()} for name, spec in _specs()],
        "results": results,
        "report_hash": canonical_hash({"selection": selected, "results": results, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_exit_grid_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
