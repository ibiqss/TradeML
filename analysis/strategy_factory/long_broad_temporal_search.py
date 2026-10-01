# -*- coding: utf-8 -*-
"""Broad causal base-mechanism × temporal-context screen.

This scanner intentionally uses a cheap fixed-horizon approximation only for
ranking.  It then exact-replays the shortlist with the canonical evaluator.
All signal predicates are closed-candle features; the approximate future
return is used only as a research score and is never written to a strategy
registry or shadow bundle.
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
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _feature_arrays, _mask_array, _mask_from_config, _profile, _scope_frames,
)
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


REPORT_VERSION = "long_broad_temporal_search_v1"
FEE_AND_SLIP_BPS = 20.0


def _rules() -> list[dict[str, Any]]:
    # Include the proven broad family and tighter loser-separator values.
    out = [{"name": "none", "return48_max": None, "return72_max": None, "return96_max": None, "prior_range48_max": None, "prior_shift": 3}]
    for r48 in (.00, .03, .05):
        for r72 in (.00, .03, .05):
            for r96 in (.00, .03, .05, .06):
                for rng in (.70, .80, .90):
                    out.append({"name": f"r48_{r48:.2f}_r72_{r72:.2f}_r96_{r96:.2f}_rng_{rng:.2f}", "return48_max": r48, "return72_max": r72, "return96_max": r96, "prior_range48_max": rng, "prior_shift": 3})
    unique = {json.dumps(x, sort_keys=True): x for x in out}
    return list(unique.values())


def _temporal_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    close = pd.to_numeric(frame["close"], errors="coerce")
    return {"return48": close.pct_change(48).to_numpy(dtype=float), "return72": close.pct_change(72).to_numpy(dtype=float), "return96": close.pct_change(96).to_numpy(dtype=float), "prior_range48": pd.to_numeric(frame["range_position48"], errors="coerce").shift(3).to_numpy(dtype=float)}


def _temporal_mask_array(base: np.ndarray, x: dict[str, np.ndarray], rule: dict[str, Any]) -> np.ndarray:
    result = base.copy()
    for key in ("return48", "return72", "return96"):
        cap = rule.get(f"{key}_max")
        if cap is not None: result &= np.isfinite(x[key]) & (x[key] <= float(cap))
    cap = rule.get("prior_range48_max")
    if cap is not None: result &= np.isfinite(x["prior_range48"]) & (x["prior_range48"] <= float(cap))
    return result


def _approx(rows: np.ndarray, times: pd.DatetimeIndex, scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    valid = np.isfinite(rows)
    ts = np.asarray(times)
    in_scope = valid & (ts >= np.datetime64(scope_start)) & (ts <= np.datetime64(scope_end))
    if not in_scope.any(): return {"trade_count": 0, "net_return_bps": 0.0, "pf": None}
    values = rows[in_scope]; pos = float(values[values > 0].sum()); neg = float(-values[values < 0].sum())
    return {"trade_count": int(len(values)), "net_return_bps": float(values.sum()), "pf": float(pos / neg) if neg else (float("inf") if pos else None)}


def _approx_non_overlapping(mask: np.ndarray, close: np.ndarray, opens: np.ndarray) -> np.ndarray:
    """Build the same first-signal-wins sample as the canonical replay.

    A raw overlapping screen can make a mediocre mechanism look spectacular;
    this cheap replay keeps only a signal whose scheduled entry/exit window is
    free.  It is still only a ranking approximation (the canonical evaluator
    remains authoritative for the shortlist).
    """
    ret = np.full(len(mask), np.nan, dtype=float)
    last_exit = -1
    entry_offset = 1 + 4  # profile latency is four bars
    for signal_index in np.flatnonzero(mask):
        signal_index = int(signal_index)
        entry_index = signal_index + entry_offset
        exit_index = entry_index + HORIZON_BARS - 1
        if signal_index <= last_exit or exit_index >= len(mask):
            continue
        entry = opens[entry_index]
        if not np.isfinite(entry) or entry == 0 or not np.isfinite(close[exit_index]):
            continue
        ret[signal_index] = (close[exit_index] - entry) / entry * 10000.0 - FEE_AND_SLIP_BPS
        last_exit = signal_index + HORIZON_BARS + 4
    return ret


def _score_split(rows_by_symbol: dict[str, np.ndarray], group_masks: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Fast approximate split using masks precomputed once per run."""
    groups = ("development", "validation", "test", "full")
    out: dict[str, dict[str, Any]] = {}
    for name in groups: out[name] = {"trade_count": 0, "net_return_bps": 0.0, "pf": None}
    for symbol, vals in rows_by_symbol.items():
        finite = np.isfinite(vals)
        for name in groups:
            mask = finite & group_masks[symbol][name]; x = vals[mask]
            out[name]["trade_count"] += int(len(x)); out[name]["net_return_bps"] += float(x.sum()) if len(x) else 0.0
            pos = float(x[x > 0].sum()) if len(x) else 0.0; neg = float(-x[x < 0].sum()) if len(x) else 0.0
            # PF is accumulated from positive/negative sums below, avoiding
            # averaging per-symbol PF values.
            out[name].setdefault("_pos", 0.0); out[name].setdefault("_neg", 0.0); out[name]["_pos"] += pos; out[name]["_neg"] += neg
    for value in out.values():
        pos, neg = value.pop("_pos", 0.0), value.pop("_neg", 0.0); value["pf"] = float(pos / neg) if neg else (float("inf") if pos else None)
    return out


def _exact(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame], config: dict[str, Any], rule: dict[str, Any], scope_start: pd.Timestamp, snapshot: str, random_runs: int, rank: int) -> dict[str, Any]:
    signals = {}
    for symbol, frame in frames.items():
        sig = _temporal_mask(frame, _mask_from_config(frame, config), rule); sig.loc[sig.index < scope_start] = False; signals[symbol] = sig
    spec = ExperimentSpec(experiment_id=f"long_broad_temporal_{rank:02d}_730d", candidate_id="LONG_BROAD_TEMPORAL", candidate_version=REPORT_VERSION, sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(4), exit_spec=ExitSpec("fixed_48", HORIZON_BARS), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}), base_latency_bars=4, latency_grid=(0,1,2,4), holdout_days=219, random_runs=max(10, int(random_runs)))
    result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family":"broad_base_temporal_approx_then_exact","base_config":config,"temporal_rule":rule,"screen_rank":rank,"approx_screen_metrics":rows,"selection":"approx_development_plus_validation_only","test_was_not_used_for_selection":True,"research_only":True}; return result


def run(*, scope_days=730, base_limit=493, top_n=10, random_runs=50, base_prefilter=120):
    frames = _load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); scope_end=min(x.index.max() for x in frames.values()); scope_start=scope_end-pd.Timedelta(days=scope_days); _scope_frames(frames,scope_start)
    all_configs=_candidate_configs()[:max(1,int(base_limit))]; rules=_rules(); arrays={s:_feature_arrays(frames[s]) for s in SYMBOLS}; temporal={s:_temporal_arrays(frames[s]) for s in SYMBOLS}; close={s:pd.to_numeric(frames[s]["close"],errors="coerce").to_numpy(dtype=float) for s in SYMBOLS}; opens={s:pd.to_numeric(frames[s]["open"],errors="coerce").to_numpy(dtype=float) for s in SYMBOLS}; times={s:pd.DatetimeIndex(pd.to_datetime(frames[s].index,utc=True)) for s in SYMBOLS}
    # Chronological split masks are invariant across candidates; constructing
    # them once avoids repeated pandas timestamp work in the broad screen.
    start_ts=pd.Timestamp(scope_start); end_ts=pd.Timestamp(scope_end); span=end_ts-start_ts; d1=start_ts+span*.60; d2=start_ts+span*.80
    group_masks={s:{"development":(times[s]>=start_ts)&(times[s]<d1),"validation":(times[s]>=d1)&(times[s]<d2),"test":(times[s]>=d2)&(times[s]<=end_ts),"full":(times[s]>=start_ts)&(times[s]<=end_ts)} for s in SYMBOLS}
    # A cheap, non-overlapping base screen keeps the combinatorial temporal
    # pass tractable while retaining the strongest causal mechanism families.
    # Temporal rules are still evaluated on the selected pool and exact replay
    # remains the final authority.
    base_rank=[]
    for ci, config in enumerate(all_configs):
        vals={}
        for s in SYMBOLS:
            mask=_mask_array(arrays[s],config); mask=mask.to_numpy() if hasattr(mask,"to_numpy") else mask
            vals[s]=_approx_non_overlapping(mask,close[s],opens[s])
        split=_score_split(vals,group_masks); dev,val=split["development"],split["validation"]
        base_rank.append((dev["net_return_bps"]+val["net_return_bps"],ci,dev["trade_count"],val["trade_count"]))
    base_rank.sort(reverse=True); keep_n=min(len(all_configs),max(1,int(base_prefilter))); keep_idx={x[1] for x in base_rank[:keep_n]}; configs=[all_configs[i] for i in sorted(keep_idx)]
    screened=[]
    # Approximate score: every signal is charged the same 20 bps.  Non-overlap
    # is intentionally deferred to exact replay to make the broad search tractable.
    for ci,config in enumerate(configs):
        base_masks={s:_mask_array(arrays[s],config) for s in SYMBOLS}
        for rule in rules:
            vals={}
            for s in SYMBOLS:
                mask=_temporal_mask_array(base_masks[s],temporal[s],rule); vals[s]=_approx_non_overlapping(mask,close[s],opens[s])
            split=_score_split(vals,group_masks); dev,val=split["development"],split["validation"]
            if dev["trade_count"]>=35 and val["trade_count"]>=15: screened.append({"base_index":ci,"base_config":config,"temporal_rule":rule,"screen":split,"selection_score":dev["net_return_bps"]+val["net_return_bps"]})
    screened.sort(key=lambda x:(x["selection_score"],x["screen"]["validation"]["net_return_bps"]),reverse=True);shortlist=screened[:max(1,int(top_n))];snapshot=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for rank,item in enumerate(shortlist,1): results.append(_exact(item,frames,item["base_config"],item["temporal_rule"],scope_start,snapshot,random_runs,rank))
    return {"schema_version":REPORT_VERSION,"report":"LONG_BROAD_TEMPORAL_SEARCH","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"symbols":list(SYMBOLS),"side_scope":"LONG_ONLY","scope":{"timeframe":"1h","scope_days":scope_days,"scope_start":scope_start.isoformat(),"scope_end":scope_end.isoformat(),"chronological_split":{"development":.60,"validation":.20,"test":.20}},"execution_contract":{"side":"LONG","horizon_bars":HORIZON_BARS,"entry_latency_bars":4,"base_and_stress_separate":True,"raw_alpha_is_unlevered":True,"approx_screen_non_overlapping_deferred_to_exact":True},"search":{"base_config_pool_count":len(all_configs),"base_prefilter_count":len(configs),"base_prefilter_rank":base_rank[:keep_n],"rule_count":len(rules),"eligible_screen_count":len(screened),"shortlist_count":len(shortlist),"screen_top":screened[:50]},"results":results,"report_hash":canonical_hash({"screen":screened,"results":results,"scope_end":scope_end.isoformat()})}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scope-days",type=int,default=730);p.add_argument("--base-limit",type=int,default=493);p.add_argument("--base-prefilter",type=int,default=120);p.add_argument("--top-n",type=int,default=10);p.add_argument("--random-runs",type=int,default=50);p.add_argument("--save",default="analysis/reports/long_broad_temporal_search_730d_20260828.json");a=p.parse_args();d=run(scope_days=max(180,a.scope_days),base_limit=a.base_limit,base_prefilter=max(1,a.base_prefilter),top_n=a.top_n,random_runs=max(10,a.random_runs));save_report(d,a.save)
    for r in d["results"]:
        m=r["mechanism_research"];f=r["pooled"]["full"];print(f"rank={m['screen_rank']} family={m['base_config'].get('family')} rule={m['temporal_rule']['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={r['pooled']['recent_120d']['net_return_bps']:.1f} hold={r['pooled']['holdout']['net_return_bps']:.1f} stress={r['pooled']['stress']['net_return_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__":main()
