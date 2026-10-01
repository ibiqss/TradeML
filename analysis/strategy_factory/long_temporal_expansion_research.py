# -*- coding: utf-8 -*-
"""Expand the causal temporal-context search over the best alpha families.

This is deliberately separate from the canonical strategy registry.  It
reuses the chronological screen from the mechanism grid, adds only features
known at the closed signal candle, and then sends the best combinations back
through the canonical evaluator.  It is useful for discovering whether the
42k-bps result is specific to one base setup or a broader family.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    REGIME,
    SYMBOLS,
    _candidate_configs,
    _feature_arrays,
    _mask_array,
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


REPORT_VERSION = "long_temporal_expansion_research_v1"
FEE_AND_SLIP_BPS = 20.0


def _profile(latency: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_10x_long_temporal_expansion_lat{latency}_v1",
        timeframe="1h", horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0, slippage_bps_per_side=5.0, leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=latency,
    )


def _temporal_rules() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = [{"name": "none", "return24_max": None, "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": None, "prior_shift": 3}]
    # Broad, pre-registered causal caps.  Returns are close[N]/close[N-k]-1;
    # range is evaluated on a strictly prior closed candle.
    for r48 in (0.03, 0.04, 0.05):
        for r72 in (0.05, 0.06, 0.08):
            for r96 in (0.05, 0.06, 0.08):
                for rng in (0.80, 0.90, 0.95):
                        rules.append({
                            "name": f"r48_{r48:.2f}_r72_{r72:.2f}_r96_{r96:.2f}_rng_{rng:.2f}",
                            "return24_max": None, "return48_max": r48, "return72_max": r72,
                            "return96_max": r96, "prior_range48_max": rng, "prior_shift": 3,
                        })
    return rules


def _temporal_mask(frame: pd.DataFrame, base: pd.Series, rule: dict[str, Any]) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce")
    result = base.copy().astype(bool)
    for bars, key in ((24, "return24_max"), (48, "return48_max"), (72, "return72_max"), (96, "return96_max")):
        cap = rule.get(key)
        if cap is not None:
            result &= close.pct_change(bars) <= float(cap)
    cap = rule.get("prior_range48_max")
    if cap is not None:
        result &= pd.to_numeric(frame["range_position48"], errors="coerce").shift(int(rule.get("prior_shift", 3))) <= float(cap)
    return result.fillna(False).astype(bool)


def _temporal_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Cache causal temporal features once per symbol for the broad screen."""
    cached = frame.attrs.get("_long_temporal_arrays")
    if isinstance(cached, dict) and "return96" in cached:
        return cached
    close = pd.to_numeric(frame["close"], errors="coerce")
    cached = {
        "return24": close.pct_change(24).to_numpy(dtype=float),
        "return48": close.pct_change(48).to_numpy(dtype=float),
        "return72": close.pct_change(72).to_numpy(dtype=float),
        "return96": close.pct_change(96).to_numpy(dtype=float),
        "prior_range48": pd.to_numeric(frame["range_position48"], errors="coerce").shift(3).to_numpy(dtype=float),
    }
    frame.attrs["_long_temporal_arrays"] = cached
    return cached


def _temporal_mask_array(base: np.ndarray, arrays: dict[str, np.ndarray], rule: dict[str, Any]) -> np.ndarray:
    result = base.copy()
    for key in ("return24", "return48", "return72", "return96"):
        cap = rule.get(f"{key}_max")
        if cap is not None:
            result &= np.isfinite(arrays[key]) & (arrays[key] <= float(cap))
    cap = rule.get("prior_range48_max")
    if cap is not None:
        result &= np.isfinite(arrays["prior_range48"]) & (arrays["prior_range48"] <= float(cap))
    return result


def _fast_rows_array(frame: pd.DataFrame, mask: np.ndarray, latency: int, scope_start: pd.Timestamp) -> list[dict[str, Any]]:
    indices = np.flatnonzero(mask & np.asarray(frame.index >= scope_start, dtype=bool))
    last_exit = -1; selected: list[int] = []
    max_signal = len(frame) - (HORIZON_BARS + latency + 1)
    for i in indices:
        i = int(i)
        if i > max_signal: break
        if i <= last_exit: continue
        selected.append(i); last_exit = i + HORIZON_BARS + latency
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    result: list[dict[str, Any]] = []
    for i in selected:
        entry_i = i + 1 + latency; exit_i = entry_i + HORIZON_BARS - 1
        if exit_i >= len(frame): continue
        entry, out = opens[entry_i], closes[exit_i]
        if not (math.isfinite(entry) and entry > 0 and math.isfinite(out)): continue
        result.append({"signal_time": frame.index[i], "net_return_bps": float((out - entry) / entry * 10000.0 - FEE_AND_SLIP_BPS)})
    return result


def _summary(values: list[float]) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if not len(x): return {"trade_count": 0, "net_return_bps": 0.0, "pf": None}
    pos = float(x[x > 0].sum()); neg = float(-x[x < 0].sum())
    return {"trade_count": int(len(x)), "net_return_bps": float(x.sum()), "pf": float(pos / neg) if neg else (float("inf") if pos else None)}


def _split(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, dict[str, Any]]:
    ordered = sorted(rows, key=lambda x: pd.Timestamp(x["signal_time"]))
    if not ordered: return {k: _summary([]) for k in ("development", "validation", "test", "full")}
    start = pd.Timestamp(ordered[0]["signal_time"]); span = pd.Timestamp(end) - start
    d1 = start + span * .60; d2 = start + span * .80
    groups = {"development": [x for x in ordered if pd.Timestamp(x["signal_time"]) < d1], "validation": [x for x in ordered if d1 <= pd.Timestamp(x["signal_time"]) < d2], "test": [x for x in ordered if pd.Timestamp(x["signal_time"]) >= d2], "full": ordered}
    return {k: _summary([float(x["net_return_bps"]) for x in v]) for k, v in groups.items()}


def run(*, scope_days: int = 730, base_top_n: int = 40, top_n: int = 6, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(x.index.max() for x in frames.values()); scope_start = scope_end - pd.Timedelta(days=scope_days); _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS})
    # Reuse only the strongest chronological-screen base combinations.  The
    # final test segment remains untouched by this ranking.
    base_report_path = ROOT / "analysis" / "reports" / "long_alpha_mechanism_grid_research_730d_20260828.json"
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    base_items = base_report.get("search", {}).get("screen_top", [])[: max(1, int(base_top_n))]
    if not base_items:
        base_items = [{"config": c, "latency": 4} for c in _candidate_configs()]
    arrays = {s: _feature_arrays(frames[s]) for s in SYMBOLS}
    temporal_arrays = {s: _temporal_arrays(frames[s]) for s in SYMBOLS}
    rules = _temporal_rules(); screened: list[dict[str, Any]] = []
    for bidx, item in enumerate(base_items):
        config = item["config"]; latency = int(item.get("latency", 4))
        for ridx, rule in enumerate(rules):
            pooled: list[dict[str, Any]] = []
            for symbol, frame in frames.items():
                # Both the base hypothesis and temporal context are evaluated
                # from arrays here.  Exact replay below recomputes the same
                # predicates as pandas series, preventing screen drift.
                base_mask = _mask_array(arrays[symbol], config)
                sig = _temporal_mask_array(base_mask, temporal_arrays[symbol], rule)
                pooled.extend(_fast_rows_array(frame, sig, latency, scope_start))
            split = _split(pooled, scope_end); dev, val = split["development"], split["validation"]
            if dev["trade_count"] >= 35 and val["trade_count"] >= 15:
                screened.append({"base_index": bidx, "base_config": config, "latency": latency, "rule": rule, "screen": split, "selection_score": dev["net_return_bps"] + val["net_return_bps"]})
    screened.sort(key=lambda x: (x["selection_score"], x["screen"]["validation"]["net_return_bps"]), reverse=True)
    # Dedupe equivalent config/rule/latency combinations.
    shortlist: list[dict[str, Any]] = []; seen: set[str] = set()
    for item in screened:
        key = json.dumps({"base": item["base_config"], "rule": item["rule"], "latency": item["latency"]}, sort_keys=True)
        if key in seen: continue
        seen.add(key); shortlist.append(item)
        if len(shortlist) >= int(top_n): break

    exact: list[dict[str, Any]] = []
    for rank, item in enumerate(shortlist, 1):
        config, rule, latency = item["base_config"], item["rule"], int(item["latency"])
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            sig = _temporal_mask(frame, _mask_from_config(frame, config), rule); sig.loc[sig.index < scope_start] = False; signals[symbol] = sig
        spec = ExperimentSpec(
            experiment_id=f"long_temporal_expansion_{rank:02d}_{scope_days}d",
            candidate_id="LONG_TEMPORAL_EXPANSION", candidate_version=REPORT_VERSION,
            sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS,
            execution_profile=_profile(latency), exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}),
            base_latency_bars=latency, latency_grid=(0, 1, 2, 4), holdout_days=max(1, round(scope_days * .30)), random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "causal_temporal_context_expansion", "base_config": config, "rule": rule, "latency": latency, "screen_rank": rank, "screen_metrics": item, "selection": "development_plus_validation_only", "test_was_not_used_for_selection": True, "exploratory_threshold_warning": "Research-only; no promotion or shadow bundle is produced."}
        exact.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_TEMPORAL_EXPANSION_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "chronological_split": {"development": .60, "validation": .20, "test": .20}}, "execution_contract": {"horizon_bars": HORIZON_BARS, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True, "no_future_path_features": True, "test_selection_is_forbidden": True}, "search": {"base_items": len(base_items), "rule_count": len(rules), "eligible_screen_count": len(screened), "shortlist_count": len(shortlist), "screen_top": screened[: min(50, len(screened))]}, "results": exact, "report_hash": canonical_hash({"screen": screened, "results": exact, "scope_end": scope_end.isoformat()})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--base-top-n", type=int, default=40); p.add_argument("--top-n", type=int, default=6); p.add_argument("--random-runs", type=int, default=50); p.add_argument("--save", default="analysis/reports/long_temporal_expansion_research_730d_20260828.json"); a = p.parse_args()
    report = run(scope_days=max(180, a.scope_days), base_top_n=max(1, a.base_top_n), top_n=max(1, a.top_n), random_runs=max(10, a.random_runs)); save_report(report, a.save)
    for r in report["results"]:
        m, f = r["mechanism_research"], r["pooled"]["full"]; print(f"rank={m['screen_rank']} base={m['base_config'].get('family')} rule={m['rule']['name']} lat={m['latency']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} hold={r['pooled']['holdout']['net_return_bps']:.1f} stress={r['pooled']['stress']['net_return_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__":
    main()
