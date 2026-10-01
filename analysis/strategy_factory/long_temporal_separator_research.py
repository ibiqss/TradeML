# -*- coding: utf-8 -*-
"""Causal separator grid informed by LONG winner/loser entry-state analysis.

The grid tightens prior range/return caps that were measurably higher in the
loss tail.  All rules are evaluated on closed bars before the signal; no
future MFE/MAE or exit outcome is used to create a signal.  The output is a
research artifact only and is never promoted automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    REGIME,
    SYMBOLS,
    _feature_arrays,
    _mask_array,
    _mask_from_config,
    _scope_frames,
)
from analysis.strategy_factory.long_temporal_context_research import BASE_CONFIG  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


REPORT_VERSION = "long_temporal_separator_research_v1"
FEE_AND_SLIP_BPS = 20.0


def _profile(latency: int):
    from analysis.strategy_factory.long_alpha_mechanism_grid_research import _profile
    return _profile(latency)


def _rules() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = [{"name": "baseline", "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": None, "prior_shift": 3}]
    # Tight range-only ablations identify how much of the separation comes
    # from entering below an already-extended 48-bar range.
    for rng in (0.65, 0.70, 0.75, 0.80, 0.90):
        rules.append({"name": f"range_{rng:.2f}", "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": rng, "prior_shift": 3})
    # Return-caps are tested at zero/2% as well as the previous broad caps.
    for r72 in (0.00, 0.02, 0.05):
        for r96 in (0.00, 0.02, 0.05):
            for rng in (0.70, 0.80, 0.90):
                rules.append({"name": f"r72_{r72:.2f}_r96_{r96:.2f}_range_{rng:.2f}", "return48_max": None, "return72_max": r72, "return96_max": r96, "prior_range48_max": rng, "prior_shift": 3})
                for r48 in (0.03, 0.05):
                    rules.append({"name": f"r48_{r48:.2f}_r72_{r72:.2f}_r96_{r96:.2f}_range_{rng:.2f}", "return48_max": r48, "return72_max": r72, "return96_max": r96, "prior_range48_max": rng, "prior_shift": 3})
    unique: dict[str, dict[str, Any]] = {}
    for rule in rules: unique[json.dumps(rule, sort_keys=True)] = rule
    return list(unique.values())


def _temporal_mask_array(base: np.ndarray, temporal: dict[str, np.ndarray], rule: dict[str, Any]) -> np.ndarray:
    result = base.copy()
    for key in ("return48", "return72", "return96"):
        cap = rule.get(f"{key}_max")
        if cap is not None: result &= np.isfinite(temporal[key]) & (temporal[key] <= float(cap))
    cap = rule.get("prior_range48_max")
    if cap is not None: result &= np.isfinite(temporal["prior_range48"]) & (temporal["prior_range48"] <= float(cap))
    return result


def _temporal_mask(frame: pd.DataFrame, base: pd.Series, rule: dict[str, Any]) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce"); result = base.copy().astype(bool)
    for bars, key in ((48, "return48_max"), (72, "return72_max"), (96, "return96_max")):
        cap = rule.get(key)
        if cap is not None: result &= close.pct_change(bars) <= float(cap)
    cap = rule.get("prior_range48_max")
    if cap is not None: result &= pd.to_numeric(frame["range_position48"], errors="coerce").shift(int(rule.get("prior_shift", 3))) <= float(cap)
    return result.fillna(False).astype(bool)


def _temporal_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    close = pd.to_numeric(frame["close"], errors="coerce")
    return {"return48": close.pct_change(48).to_numpy(dtype=float), "return72": close.pct_change(72).to_numpy(dtype=float), "return96": close.pct_change(96).to_numpy(dtype=float), "prior_range48": pd.to_numeric(frame["range_position48"], errors="coerce").shift(3).to_numpy(dtype=float)}


def _fast_rows(frame: pd.DataFrame, mask: np.ndarray, latency: int, scope_start: pd.Timestamp) -> list[dict[str, Any]]:
    from analysis.strategy_factory.event_study_core import non_overlapping_event_index
    signal = pd.Series(mask, index=frame.index)
    eligible = non_overlapping_event_index(frame, signal, HORIZON_BARS + latency)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float); closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for ts in eligible:
        if ts < scope_start: continue
        i = int(frame.index.get_loc(ts)); entry_i = i + 1 + latency; exit_i = entry_i + HORIZON_BARS - 1
        if exit_i >= len(frame): continue
        entry, out = opens[entry_i], closes[exit_i]
        if not (math.isfinite(entry) and entry > 0 and math.isfinite(out)): continue
        rows.append({"signal_time": ts, "net_return_bps": float((out - entry) / entry * 10000.0 - FEE_AND_SLIP_BPS)})
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    x = np.asarray([float(r["net_return_bps"]) for r in rows], dtype=float)
    if not len(x): return {"trade_count": 0, "net_return_bps": 0.0, "pf": None}
    pos = float(x[x > 0].sum()); neg = float(-x[x < 0].sum()); return {"trade_count": int(len(x)), "net_return_bps": float(x.sum()), "pf": float(pos / neg) if neg else (float("inf") if pos else None)}


def _split(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: pd.Timestamp(r["signal_time"]))
    if not ordered: return {k: _summary([]) for k in ("development", "validation", "test", "full")}
    start = pd.Timestamp(ordered[0]["signal_time"]); span = pd.Timestamp(end) - start; d1 = start + span * .60; d2 = start + span * .80
    return {k: _summary([r for r in ordered if (k == "full" or k == "development" and pd.Timestamp(r["signal_time"]) < d1 or k == "validation" and d1 <= pd.Timestamp(r["signal_time"]) < d2 or k == "test" and pd.Timestamp(r["signal_time"]) >= d2)]) for k in ("development", "validation", "test", "full")}


def run(*, scope_days: int = 730, top_n: int = 8, random_runs: int = 40) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(x.index.max() for x in frames.values()); scope_start = scope_end - pd.Timedelta(days=scope_days); _scope_frames(frames, scope_start)
    arrays = {s: _feature_arrays(frames[s]) for s in SYMBOLS}; temporal = {s: _temporal_arrays(frames[s]) for s in SYMBOLS}; rules = _rules(); screened: list[dict[str, Any]] = []
    for rule in rules:
        pooled: list[dict[str, Any]] = []
        for symbol, frame in frames.items(): pooled.extend(_fast_rows(frame, _temporal_mask_array(_mask_array(arrays[symbol], BASE_CONFIG), temporal[symbol], rule), 4, scope_start))
        split = _split(pooled, scope_end); dev, val = split["development"], split["validation"]
        if dev["trade_count"] >= 35 and val["trade_count"] >= 15: screened.append({"rule": rule, "screen": split, "selection_score": dev["net_return_bps"] + val["net_return_bps"]})
    screened.sort(key=lambda x: (x["selection_score"], x["screen"]["validation"]["net_return_bps"]), reverse=True); shortlist = screened[: max(1, int(top_n))]
    snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS}); results: list[dict[str, Any]] = []
    for rank, item in enumerate(shortlist, 1):
        rule = item["rule"]; signals = {}
        for symbol, frame in frames.items():
            sig = _temporal_mask(frame, _mask_from_config(frame, BASE_CONFIG), rule); sig.loc[sig.index < scope_start] = False; signals[symbol] = sig
        spec = ExperimentSpec(experiment_id=f"long_temporal_separator_{rank:02d}_{scope_days}d", candidate_id="LONG_TEMPORAL_SEPARATOR", candidate_version=REPORT_VERSION, sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(4), exit_spec=ExitSpec("fixed_48", HORIZON_BARS), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}), base_latency_bars=4, latency_grid=(0, 1, 2, 4), holdout_days=max(1, round(scope_days * .30)), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "winner_loser_entry_separator", "base_config": BASE_CONFIG, "rule": rule, "screen_rank": rank, "screen_metrics": item, "selection": "development_plus_validation_only", "test_was_not_used_for_selection": True, "research_only": True}; results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_TEMPORAL_SEPARATOR_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "chronological_split": {"development": .60, "validation": .20, "test": .20}}, "execution_contract": {"horizon_bars": HORIZON_BARS, "entry_latency_bars": 4, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True, "no_future_path_features": True, "test_selection_is_forbidden": True}, "search": {"rule_count": len(rules), "eligible_screen_count": len(screened), "shortlist_count": len(shortlist), "screen_top": screened[:50]}, "results": results, "report_hash": canonical_hash({"screen": screened, "results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--top-n", type=int, default=8); p.add_argument("--random-runs", type=int, default=40); p.add_argument("--save", default="analysis/reports/long_temporal_separator_research_730d_20260828.json"); a = p.parse_args(); report = run(scope_days=max(180, a.scope_days), top_n=max(1, a.top_n), random_runs=max(10, a.random_runs)); save_report(report, a.save)
    for r in report["results"]:
        f, h, st = r["pooled"]["full"], r["pooled"]["holdout"], r["pooled"]["stress"]; m = r["mechanism_research"]; print(f"rank={m['screen_rank']} rule={m['rule']['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={r['pooled']['recent_120d']['net_return_bps']:.1f} hold={h['net_return_bps']:.1f} stress={st['net_return_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__": main()
