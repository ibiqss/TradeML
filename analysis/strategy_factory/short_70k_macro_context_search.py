# -*- coding: utf-8 -*-
"""Pre-registered BTC/peer macro-context filters for the SHORT router.

The frozen symbol-family router already uses each coin's local downside state.
This research-only experiment adds one global, causal market-state condition
at the closed signal candle.  It tests whether shorts work better when BTC and
the peer basket are actually weak, rather than merely when the target coin is
weak.  No thresholds are fitted from future returns and nothing is promoted.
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
from analysis.strategy_factory.short_70k_router_feature_filter_search import _base_signal, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
SCOPE_DAYS = 730


def _macro_features(frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    returns24 = pd.DataFrame({symbol: frame["close"].pct_change(24) for symbol, frame in frames.items()})
    returns96 = pd.DataFrame({symbol: frame["close"].pct_change(96) for symbol, frame in frames.items()})
    breadth_down = returns24.lt(0.0).sum(axis=1)
    btc = frames["BTC"]
    btc_return24 = returns24["BTC"].reindex(btc.index)
    btc_return96 = returns96["BTC"].reindex(btc.index)
    btc_ema24 = pd.to_numeric(btc["ema24"], errors="coerce")
    btc_ema96 = pd.to_numeric(btc["ema96"], errors="coerce")
    btc_close = pd.to_numeric(btc["close"], errors="coerce")
    return {
        "macro_bear_24": btc_return24.le(0.0) & btc_close.lt(btc_ema24),
        "macro_bear_96": btc_return96.le(0.0) & btc_close.lt(btc_ema96),
        "macro_bear_breadth2": (btc_return96.le(0.0) & btc_close.lt(btc_ema96) & breadth_down.reindex(btc.index).ge(2)),
        "macro_bear_breadth3": (btc_return24.le(0.0) & breadth_down.reindex(btc.index).ge(3)),
        "btc_weakening": (btc_return24.diff(6).lt(0.0) & btc_close.lt(btc_ema24)),
        "breadth_expanding": (breadth_down.reindex(btc.index).ge(2) & breadth_down.reindex(btc.index).diff(6).ge(0.0)),
        "eth_sol_both_down": (returns24["ETH"].reindex(btc.index).le(0.0) & returns24["SOL"].reindex(btc.index).le(0.0)),
    }


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    router_path = Path("analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json")
    router = json.loads(router_path.read_text(encoding="utf-8"))
    selected = router.get("selected_family_by_symbol") or {}
    families = {family.name: family for family in _families()}
    macro = _macro_features(frames)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"macro": list(macro), "oi_sources": {s: f.attrs.get("oi_source", "unknown") for s, f in frames.items()}})
    results: list[dict[str, Any]] = []
    for name, market_state in macro.items():
        signals: dict[str, pd.Series] = {}
        counts: dict[str, int] = {}
        for symbol, frame in frames.items():
            family = families[str(selected[symbol])]
            local = _base_signal(frame, family)
            aligned = market_state.reindex(frame.index).fillna(False)
            in_scope = (frame.index >= scope_start) & (frame.index <= scope_end)
            signal = local & aligned & in_scope
            signals[symbol] = signal.fillna(False).astype(bool)
            counts[symbol] = int(signal.sum())
        profile = ExecutionProfile(profile_id=f"closed_candle_next_open_short_macro_{name}", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))
        spec = ExperimentSpec(experiment_id=f"short_70k_macro_{name}", candidate_id="SHORT_70K_MACRO_CONTEXT_RESEARCH", candidate_version="short_70k_macro_context_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": name, "router_artifact": router_path.as_posix(), "selected_family_by_symbol": selected, "selection": "pre_registered_global_macro_state_no_parameter_selection", "signal_counts": counts, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
        results.append(result)
    return {"schema_version": "short_70k_macro_context_search_v1", "report": "SHORT_70K_MACRO_CONTEXT_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "router_selection": {"source_artifact": router_path.as_posix(), "selected_family_by_symbol": selected, "selection_not_repeated": True}, "filters": list(macro), "results": results, "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_macro_context_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
