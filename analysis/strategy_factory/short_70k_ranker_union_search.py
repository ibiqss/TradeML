# -*- coding: utf-8 -*-
"""Pre-registered union tests for durable SHORT mechanism coverage.

This lab asks whether the high-PF, train-selected ranker can be paired with a
separate causal transition/sideways mechanism to diversify the recent tail.
The union order is fixed before reading validation returns and the resulting
signals go through one global one-position-per-symbol contract.  It is
research-only; no candidate or bundle is created.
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
from analysis.strategy_factory.short_70k_ranker_context_gate import (  # noqa: E402
    _build_signal,
    _features,
    _profile,
    _select,
)


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 96


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(days))
    return start, start + (end - start) * 0.70, end


def _independent_signals(frame: pd.DataFrame, regime: str) -> dict[str, pd.Series]:
    """Return fixed, interpretable mechanisms; thresholds are not fitted."""

    regime_mask = frame.attrs["_contract_regime_table"]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
    close = pd.to_numeric(frame["close"], errors="coerce")
    ema24 = pd.to_numeric(frame["ema24"], errors="coerce")
    ema96 = pd.to_numeric(frame["ema96"], errors="coerce")
    return {
        "transition_oi_build_breakdown": regime_mask & (frame["oi_pct_6"] >= 0.005) & (frame["return6_x"] <= -0.003) & (close < frame["low12_x"]) & (frame["close_location"] <= 0.50),
        "transition_low_range_acceptance": regime_mask & (ema24 < ema96) & (frame["range_position48"] <= 0.40) & (frame["return24"] <= 0.0) & (frame["flow_delta"] <= 0.0) & (frame["oi_pct_6"] >= 0.0),
        "transition_retest_failure": regime_mask & (ema24 < ema96) & (frame["high"] >= ema24) & (close < ema24) & (frame["flow_delta"] <= 0.0) & (frame["close_location"] <= 0.45),
        "sideways_upper_reject": regime_mask & (frame["high"] > frame["high48_prev"]) & (close < frame["high48_prev"]) & (frame["close_location"] <= 0.40) & (frame["flow_delta"] <= 0.0),
        "sideways_leader_fade": regime_mask & (frame["relative_strength_24"] >= 0.006) & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1)) & (frame["peer_basket_return_24"] <= 0.0) & (close < frame["ema12"]) & (frame["flow_delta"] <= 0.0),
    }


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 250) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(f, s) for s, f in raw.items()}
    tables = {s: classify_regimes(f, timeframe="1h") for s, f in frames.items()}
    for s, f in frames.items():
        f.attrs["_contract_regime_table"] = tables[s]
    start, split, end = _scope(frames, scope_days)

    # The ranker is fit once per symbol on the declared train interval.  The
    # independent family list and union order are fixed here, not selected by
    # any holdout/recent result.
    ranker_signals: dict[str, pd.Series] = {}
    ranker_choices: dict[str, Any] = {}
    ranker_gate = "causal_ml_ranker_context_gate_h96"
    for symbol, frame in frames.items():
        mask = tables[symbol]["regime_id"].eq("TRANSITION").reindex(frame.index).fillna(False)
        x = _features(frame)
        choice = _select(frame, mask, x, horizon=HORIZON, start=start, split=split, end=end)
        if choice is None:
            raise RuntimeError(f"ranker selection unavailable for {symbol}")
        ranker_choices[symbol] = {k: v for k, v in choice.items() if k != "train"}
        ranker_signals[symbol] = _build_signal(frame, mask, x, choice, start=start, end=end, horizon=HORIZON)

    independent = {s: _independent_signals(f, "TRANSITION") for s, f in frames.items()}
    # One baseline plus each fixed union is evaluated.  The baseline is kept
    # as an ablation; no union is promoted by this script.
    union_names = ("ranker_only", "ranker_plus_oi_build", "ranker_plus_low_range", "ranker_plus_retest")
    validations: list[dict[str, Any]] = []
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    for name in union_names:
        signals: dict[str, pd.Series] = {}
        source = {
            "ranker_only": None,
            "ranker_plus_oi_build": "transition_oi_build_breakdown",
            "ranker_plus_low_range": "transition_low_range_acceptance",
            "ranker_plus_retest": "transition_retest_failure",
        }[name]
        for symbol in SYMBOLS:
            signal = ranker_signals[symbol].copy()
            if source:
                signal = signal | independent[symbol][source]
            signals[symbol] = signal.fillna(False).astype(bool)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_ranker_union_{name}_transition_h{HORIZON}",
            candidate_id="SHORT_70K_RANKER_UNION_RESEARCH", candidate_version="short_70k_ranker_union_v1",
            sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="TRANSITION", symbols=SYMBOLS,
            execution_profile=_profile(HORIZON), exit_spec=ExitSpec(f"fixed_{HORIZON}", HORIZON),
            data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"ranker_gate": ranker_gate, "independent_family": source, "union_order": "ranker_first_global_one_position"}),
            recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901,
            base_latency_bars=0, latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": name, "regime": "TRANSITION", "horizon_bars": HORIZON,
            "ranker_choices": ranker_choices, "independent_family": source,
            "selection": "ranker_train_only_plus_fixed_preregistered_union_ablation",
            "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True,
        }
        validations.append(result)
    return {
        "schema_version": "short_70k_ranker_union_v1", "report": "SHORT_70K_RANKER_UNION_SEARCH",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": ["TRANSITION"]},
        "search_policy": {"ranker": ranker_gate, "fixed_unions": list(union_names), "horizon_bars": HORIZON, "selection": "train_only_ranker_then_fixed_union", "target_bps_per_regime": 70000.0, "no_promotion": True},
        "canonical_validation": validations, "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"choices": ranker_choices, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("family")) for r in validations]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/short_70k_ranker_union_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        meta = result["mechanism_research"]; pooled = result.get("pooled", {}); full = pooled.get("full", {}); recent = pooled.get("recent_120d", {}); hold = pooled.get("holdout", {})
        print(meta["family"], "n", full.get("trade_count"), "full", round(float(full.get("net_return_bps") or 0), 1), "recent", round(float(recent.get("net_return_bps") or 0), 1), "hold", round(float(hold.get("net_return_bps") or 0), 1), "status", result.get("status"), "fails", result.get("hard_failures"))


if __name__ == "__main__":
    main()
