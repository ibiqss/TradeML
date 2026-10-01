# -*- coding: utf-8 -*-
"""Causal context router for the TRANSITION SHORT ranker.

The canonical ``TRANSITION`` regime intentionally covers the hand-off between
range and trend.  A single score threshold can therefore mix a fresh hand-off
with a transition that has already persisted for many candles.  This research
artifact keeps the frozen causal ranker unchanged and tests only a small,
pre-registered router based on the current regime run age and its immediately
preceding regime.  No outcome from the validation windows is used to choose a
router.

This is a research report, never a candidate or live bundle.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker, _profile  # noqa: E402


REGIME = "TRANSITION"
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _transition_context(table: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return current TRANSITION run age and causal previous regime.

    ``age`` includes the current candle.  The previous regime is read from the
    immediately preceding closed candle, so neither field uses future bars.
    """
    current = table["regime_id"].astype(str)
    age = pd.Series(0, index=table.index, dtype="int64")
    previous = current.shift(1).fillna("UNKNOWN")
    run = 0
    for i, value in enumerate(current.to_numpy()):
        if value == REGIME:
            run += 1
            age.iloc[i] = run
        else:
            run = 0
    return age, previous, current.eq(REGIME)


def _router_catalog(age: pd.Series, previous: pd.Series) -> dict[str, pd.Series]:
    sideway_previous = previous.isin(("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"))
    return {
        "all_transition": pd.Series(True, index=age.index),
        "fresh_age_le_1": age.le(1),
        "fresh_age_le_3": age.le(3),
        "fresh_age_le_6": age.le(6),
        "fresh_age_le_12": age.le(12),
        "from_sideways": sideway_previous,
        "from_sideways_or_fresh3": sideway_previous | age.le(3),
    }


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    validations: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}

    for horizon in HORIZONS:
        base_signals: dict[str, pd.Series] = {}
        routers: dict[str, dict[str, pd.Series]] = {}
        ranker_meta: dict[str, Any] = {}
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
            base_signals[symbol], ranker_meta[symbol] = _base_ranker(
                frame, regime_mask, horizon=horizon, start=start, split=split, end=end
            )
            age, previous, current = _transition_context(tables[symbol])
            routers[symbol] = {name: mask.reindex(frame.index).fillna(False) & current.reindex(frame.index).fillna(False) for name, mask in _router_catalog(age, previous).items()}

        # The router is deliberately not selected by full/recent/holdout.  We
        # retain every pre-registered member and let the canonical evaluator
        # expose which context is durable.
        for router_name in next(iter(routers.values())).keys():
            signals = {s: base_signals[s] & routers[s][router_name] for s in SYMBOLS}
            spec = ExperimentSpec(
                experiment_id=f"short_70k_transition_context_router_{horizon}_{router_name}",
                candidate_id="SHORT_70K_TRANSITION_CONTEXT_ROUTER",
                candidate_version="short_70k_transition_context_router_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=snapshot,
                context_snapshot_id=canonical_hash({"router": router_name, "definition": "causal transition run age and previous regime"}),
                recent_days=120,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
                random_seed=20260901,
                base_latency_bars=0,
                latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": "causal_transition_context_router",
                "regime": REGIME,
                "horizon_bars": int(horizon),
                "router": router_name,
                "selection": "pre_registered context catalog; no validation-window selection",
                "context_definition": "current TRANSITION run age + immediately previous closed-candle regime",
                "target_net_return_bps": TARGET_BPS,
                "target_is_not_acceptance_gate": True,
            }
            validations.append(result)
        selected[str(horizon)] = {"ranker": ranker_meta, "routers": list(next(iter(routers.values())).keys())}

    return {
        "schema_version": "short_70k_transition_context_router_v1",
        "report": "SHORT_70K_TRANSITION_CONTEXT_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": REGIME},
        "search_policy": {"horizons": list(HORIZONS), "router_catalog": list(next(iter(selected.values()))["routers"]), "selection": "pre_registered_context_catalog", "target_bps": TARGET_BPS, "no_promotion": True},
        "selected": selected,
        "canonical_validation": validations,
        "report_hash": canonical_hash({"selected": selected, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("router"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "snapshot": snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/short_70k_transition_context_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item.get("pooled", {}).get("full", {})
        recent = item.get("pooled", {}).get("recent_120d", {})
        hold = item.get("pooled", {}).get("holdout", {})
        meta = item.get("mechanism_research", {})
        print(meta.get("horizon_bars"), meta.get("router"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0), 1), round(float(recent.get("net_return_bps") or 0), 1), round(float(hold.get("net_return_bps") or 0), 1), item.get("status"), item.get("hard_failures"))


if __name__ == "__main__":
    main()
