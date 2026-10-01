# -*- coding: utf-8 -*-
"""Research-only temporal context extension for the canonical LONG alpha.

The base mechanism is deliberately frozen to the best chronological-screen
candidate from ``long_alpha_mechanism_grid_research``.  This lab only tests
causal, signal-time context filters: prior close returns and the prior
range-position.  It never uses MFE/MAE or any future path label to create a
signal.  Every shortlisted rule is re-run through the canonical replay
contract, including holdout, stress, latency and random controls.

This is an evidence report, not a strategy promotion mechanism.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    REGIME,
    SYMBOLS,
    HORIZON_BARS,
    _mask_from_config,
    _scope_frames,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


REPORT_VERSION = "long_temporal_context_research_v1"
BASE_CONFIG: dict[str, Any] = {
    "range_floor": 0.55,
    "ret_floor": 0.0,
    "ema_gate": True,
    "slope_floor": 0.0,
    "flow_floor": 0.0,
    "rvol_floor": 1.0,
    "peer_floor": 0.0,
    "candle": "mild_upper_failure",
    "vol": "expansion",
    "context": "none",
    "family": "relaxed_structure_vol",
}


def _profile(latency: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_10x_long_temporal_lat{latency}_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=latency,
    )


def _rules() -> list[dict[str, Any]]:
    """Small pre-registered causal grid, chosen before reading test output."""
    rules: list[dict[str, Any]] = [
        {"name": "base_no_temporal_cap", "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": None},
    ]
    # Prior return caps prevent buying a failed upper-range move after an
    # already extended 48--96h advance.  The thresholds are broad and causal.
    for r48 in (0.03, 0.04, 0.05):
        for r72 in (0.05, 0.06, 0.08):
            for r96 in (0.05, 0.06, 0.08):
                for rng in (0.80, 0.90, 0.95):
                    rules.append({
                        "name": f"ret48_{r48:.2f}_ret72_{r72:.2f}_ret96_{r96:.2f}_range_{rng:.2f}",
                        "return48_max": r48,
                        "return72_max": r72,
                        "return96_max": r96,
                        "prior_range48_max": rng,
                    })
    # Add single-family ablations to identify whether the range cap or return
    # cap carries the edge; these are not selected on the final test segment.
    for r48 in (0.03, 0.04, 0.05):
        rules.append({"name": f"return48_only_{r48:.2f}", "return48_max": r48, "return72_max": None, "return96_max": None, "prior_range48_max": None})
    for rng in (0.80, 0.90, 0.95):
        rules.append({"name": f"prior_range_only_{rng:.2f}", "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": rng})
    return rules


def _temporal_mask(frame: pd.DataFrame, base: pd.Series, rule: dict[str, Any]) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce")
    # pct_change at N uses close[N] / close[N-k] - 1, i.e. only bars closed at
    # the signal candle.  The range-position is shifted to avoid using any
    # same-candle upper-range value beyond the base setup itself.
    result = base.copy().astype(bool)
    for bars, key in ((48, "return48_max"), (72, "return72_max"), (96, "return96_max")):
        cap = rule.get(key)
        if cap is not None:
            result &= close.pct_change(bars) <= float(cap)
    rng_cap = rule.get("prior_range48_max")
    if rng_cap is not None:
        prior_range = pd.to_numeric(frame["range_position48"], errors="coerce").shift(3)
        result &= prior_range <= float(rng_cap)
    return result.fillna(False)


def _fast_summary(values: list[float]) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"trade_count": 0, "net_return_bps": 0.0, "pf": None}
    pos = float(x[x > 0].sum()); neg = float(-x[x < 0].sum())
    return {"trade_count": int(len(x)), "net_return_bps": float(x.sum()), "pf": float(pos / neg) if neg else (float("inf") if pos else None)}


def _screen(rows: list[dict[str, Any]], scope_end: pd.Timestamp) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: pd.Timestamp(row["signal_time"]))
    if not ordered:
        return {"development": _fast_summary([]), "validation": _fast_summary([]), "test": _fast_summary([]), "full": _fast_summary([])}
    start = pd.Timestamp(ordered[0]["signal_time"]); span = pd.Timestamp(scope_end) - start
    d1 = start + span * 0.60; d2 = start + span * 0.80
    groups = {
        "development": [r for r in ordered if pd.Timestamp(r["signal_time"]) < d1],
        "validation": [r for r in ordered if d1 <= pd.Timestamp(r["signal_time"]) < d2],
        "test": [r for r in ordered if pd.Timestamp(r["signal_time"]) >= d2],
        "full": ordered,
    }
    return {k: _fast_summary([float(r["net_return_bps"]) for r in v]) for k, v in groups.items()}


def _fast_rows(frame: pd.DataFrame, signal: pd.Series, latency: int, scope_start: pd.Timestamp) -> list[dict[str, Any]]:
    from analysis.strategy_factory.event_study_core import non_overlapping_event_index
    eligible = non_overlapping_event_index(frame, signal, HORIZON_BARS + latency)
    out: list[dict[str, Any]] = []
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    for ts in eligible:
        if ts < scope_start:
            continue
        i = int(frame.index.get_loc(ts)); entry_i = i + 1 + latency; exit_i = entry_i + HORIZON_BARS - 1
        if exit_i >= len(frame):
            continue
        entry = opens[entry_i]; out_px = closes[exit_i]
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(out_px)):
            continue
        gross = (out_px - entry) / entry * 10000.0
        out.append({"signal_time": ts, "net_return_bps": float(gross - 20.0)})
    return out


def run(*, scope_days: int = 730, random_runs: int = 100, top_n: int = 8) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})

    screened: list[dict[str, Any]] = []
    for rule in _rules():
        pooled: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            base = _mask_from_config(frame, BASE_CONFIG)
            pooled.extend(_fast_rows(frame, _temporal_mask(frame, base, rule), latency=4, scope_start=scope_start))
        split = _screen(pooled, scope_end)
        dev, val = split["development"], split["validation"]
        if dev["trade_count"] >= 35 and val["trade_count"] >= 15:
            screened.append({"rule": rule, "screen": split, "selection_score": dev["net_return_bps"] + val["net_return_bps"]})
    screened.sort(key=lambda x: (x["selection_score"], x["screen"]["validation"]["net_return_bps"]), reverse=True)
    shortlist = screened[: max(1, int(top_n))]

    exact: list[dict[str, Any]] = []
    for rank, item in enumerate(shortlist, 1):
        rule = item["rule"]
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            sig = _temporal_mask(frame, _mask_from_config(frame, BASE_CONFIG), rule)
            sig.loc[sig.index < scope_start] = False
            signals[symbol] = sig
        spec = ExperimentSpec(
            experiment_id=f"long_temporal_{rank:02d}_{scope_days}d",
            candidate_id="LONG_TEMPORAL_CONTEXT",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(4),
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=canonical_hash({symbol: "all_context" for symbol in SYMBOLS}),
            base_latency_bars=4,
            latency_grid=(0, 1, 2, 4),
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": "causal_temporal_context",
            "base_config": BASE_CONFIG,
            "rule": rule,
            "screen_rank": rank,
            "screen_metrics": item,
            "selection": "development_plus_validation_only",
            "test_was_not_used_for_selection": True,
            "exploratory_threshold_warning": "Threshold family was pre-registered for this run but this report is not a promotion decision; independent/forward observation is still required.",
        }
        exact.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_TEMPORAL_CONTEXT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "chronological_split": {"development": 0.60, "validation": 0.20, "test": 0.20}},
        "base_mechanism": BASE_CONFIG,
        "execution_contract": {"horizon_bars": HORIZON_BARS, "entry_latency_bars": 4, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True, "no_future_path_features": True},
        "search": {"rule_count": len(_rules()), "eligible_screen_count": len(screened), "shortlist_count": len(shortlist), "screen_top": screened[: min(30, len(screened))]},
        "results": exact,
        "report_hash": canonical_hash({"screen": screened, "results": exact, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--save", default="analysis/reports/long_temporal_context_research_730d_20260828.json")
    args = parser.parse_args()
    report = run(scope_days=max(180, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n)))
    save_report(report, args.save)
    for result in report["results"]:
        f = result["pooled"]["full"]; h = result["pooled"]["holdout"]; s = result["pooled"]["stress"]; r = result["mechanism_research"]
        print(f"rank={r['screen_rank']} {r['rule']['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={result['pooled']['recent_120d']['net_return_bps']:.1f} hold={h['net_return_bps']:.1f} stress={s['net_return_bps']:.1f} status={result['status']} hard={result['hard_failures']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
