# -*- coding: utf-8 -*-
"""Causal SIDEWAYS SHORT router: fade branch plus bear-drift continuation.

The two branches are disjoint and use different market mechanisms, but share
one fixed 48-bar execution profile.  The fade branch is a train-only ranker in
the supported upper-range context; the bear-drift branch is the pre-registered
downside-acceptance rule.  This is the first test of a context router that can
be shadowed without a mixed-horizon runtime.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402


REGIME = "SIDEWAYS_LOWVOL"
HORIZON = 48
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_sideways_context_router_h48_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _fade_mask(frame: pd.DataFrame, regime: pd.Series) -> pd.Series:
    return regime.eq(REGIME) & (pd.to_numeric(frame["range_position48"], errors="coerce") >= 0.45) & (pd.to_numeric(frame["shock_ratio"], errors="coerce") < 1.50) & (pd.to_numeric(frame["relative_strength_24"], errors="coerce") >= 0.0) & (pd.to_numeric(frame["peer_basket_return_24"], errors="coerce") >= 0.0)


def _bear_drift_signal(frame: pd.DataFrame, regime: pd.Series) -> pd.Series:
    # Keep the validated downside-acceptance mechanism intact; this branch is
    # not selected on the validation window.
    return (regime.eq(REGIME) & (pd.to_numeric(frame["range_position48"], errors="coerce") <= 0.40) & (pd.to_numeric(frame["return24"], errors="coerce") <= 0.0) & (pd.to_numeric(frame["close"], errors="coerce") < pd.to_numeric(frame["ema24"], errors="coerce")) & (pd.to_numeric(frame["flow_delta"], errors="coerce") <= -0.05) & (pd.to_numeric(frame["rvol20"], errors="coerce") >= 1.20) & (pd.to_numeric(frame["compression_ratio96"], errors="coerce") <= 1.00) & (pd.to_numeric(frame["efficiency_96"], errors="coerce") >= 0.10) & (pd.to_numeric(frame["shock_ratio"], errors="coerce") >= 1.00) & (pd.to_numeric(frame["atr_rank_240"], errors="coerce") <= 0.65) & (pd.to_numeric(frame["peer_basket_return_24"], errors="coerce") <= 0.0)).fillna(False).astype(bool)


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask=signal.reindex(frame.index).fillna(False).astype(bool)&(frame.index>=start)&(frame.index<end); return list(non_overlapping_event_index(frame,mask,HORIZON))


def _fade_ranker(frame: pd.DataFrame, mask: pd.Series, *, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict]:
    x=_features(frame); y=_target(frame,HORIZON); train_mask=mask&(frame.index>=start)&(frame.index<split)&y.notna(); _,scores,_=_train_model(x,y,train_mask); options=[]
    for q in QUANTILES:
        threshold=float(scores.loc[train_mask].quantile(q)); signal=mask&(scores>=threshold)&(frame.index>=start)&(frame.index<end); vals=[]
        for ts in _events(frame,signal,start,split):
            p=int(frame.index.get_loc(ts)); entry=float(frame["open"].iloc[p+1]); close=float(frame["close"].iloc[p+HORIZON]);
            if np.isfinite(entry) and entry>0 and np.isfinite(close): vals.append((entry-close)/entry*10000.0-20.0)
        options.append({"quantile":float(q),"threshold":threshold,"train_trades":len(vals),"train_net_bps":float(sum(vals))})
    eligible=[o for o in options if o["train_trades"]>=20]; choice=max(eligible or options,key=lambda o:o["train_net_bps"]); signal=mask&(scores>=choice["threshold"])&(frame.index>=start)&(frame.index<end); return signal.fillna(False).astype(bool),{"selected":choice,"options":options}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000, hard_stop_bps: float | None = None, branch_mode: str = "combined") -> dict:
    if branch_mode not in {"combined", "fade", "bear_drift"}:
        raise ValueError("branch_mode must be combined, fade, or bear_drift")
    raw=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); frames={s:_prep(raw[s],s) for s in SYMBOLS}; tables={s:classify_regimes(frames[s],timeframe="1h") for s in SYMBOLS}; start,split,end=_scope(frames,scope_days); snapshot=canonical_hash({s:{"rows":len(f),"start":f.index.min().isoformat(),"end":f.index.max().isoformat()} for s,f in frames.items()}); signals={}; selection={}; symbol_latencies={}
    for s,f in frames.items():
        regime=tables[s]["regime_id"].reindex(f.index).fillna("UNKNOWN"); scope_mask=(f.index>=start)&(f.index<end); fade,meta=_fade_ranker(f,_fade_mask(f,regime),start=start,split=split,end=end); drift=_bear_drift_signal(f,regime)&scope_mask; selected_signal = {"combined": fade | drift, "fade": fade, "bear_drift": drift}[branch_mode]; signals[s]=selected_signal.fillna(False).astype(bool); selection[s]={"fade":meta,"bear_drift":"fixed_downside_impulse_e10_s100","branch_mode":branch_mode}
        # Select latency from training outcomes only; this keeps the timing
        # decision causal and visible in the resulting profile.
        base_events = _events(f, signals[s], start, end); selection[s]["base_event_count"] = len(base_events); latency_scores={}
        for latency in (0,1,2,4):
            total=0.0
            for ts in base_events:
                if ts >= split: continue
                p=int(f.index.get_loc(ts)); ep=p+1+latency; xp=ep+HORIZON-1
                if xp>=len(f): continue
                entry=float(f["open"].iloc[ep]); close=float(f["close"].iloc[xp])
                if np.isfinite(entry) and entry>0 and np.isfinite(close): total += (entry-close)/entry*10000.0-20.0
            latency_scores[str(latency)]=total
        best=max(latency_scores.values()) if latency_scores else 0.0; near=[int(k) for k,v in latency_scores.items() if v>=best*0.99]; symbol_latencies[s]=min(near) if near else 0; selection[s]["latency_train_net_bps"]=latency_scores; selection[s]["selected_latency_bars"]=symbol_latencies[s]
    candidate_suffix = branch_mode.upper()
    spec=ExperimentSpec(experiment_id=f"short_70k_sideways_context_router_{branch_mode}_h48",candidate_id=f"SHORT_70K_SIDEWAYS_CONTEXT_ROUTER_{candidate_suffix}",candidate_version=f"short_70k_sideways_context_router_{branch_mode}_v1",sleeve="regime_short_research",side="SHORT",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(),exit_spec=ExitSpec("fixed_48",HORIZON,hard_stop_bps=hard_stop_bps),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({"fade":"range_position>=0.45,shock<1.5,relative_strength>=0,peer>=0 plus train-only ranker","bear_drift":"validated downside_impulse_e10_s100","latency":"train_only","hard_stop_bps":hard_stop_bps,"branch_mode":branch_mode}),recent_days=120,holdout_days=max(1,int(round(scope_days*.30))),random_runs=max(100,int(random_runs)),random_seed=20260901,base_latency_bars=0,latency_grid=(0,1,2,4),symbol_latency_bars=symbol_latencies); result=evaluate_experiment(frames,signals,spec); result["mechanism_research"]={"family":"causal_sideways_context_router_combined","regime":REGIME,"horizon_bars":HORIZON,"branches":{"SIDEWAYS_FADE":"upper-range supported failed-auction ranker","SIDEWAYS_BEAR_DRIFT":"downside acceptance impulse"},"selection":"fade score quantile and per-symbol latency train-only; bear-drift fixed pre-registered rule","selected_branch":branch_mode,"selected_by_symbol":selection,"symbol_latency_bars":symbol_latencies,"hard_stop_bps":hard_stop_bps,"target_net_return_bps":TARGET_BPS,"target_is_not_acceptance_gate":True}; return {"schema_version":"short_70k_sideways_context_router_combined_v1","report":f"SHORT_70K_SIDEWAYS_CONTEXT_ROUTER_{candidate_suffix}","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"side_scope":"SHORT_ONLY","symbols":list(SYMBOLS),"scope":{"timeframe":"1h","scope_days":scope_days,"scope_start":start.isoformat(),"train_end":split.isoformat(),"scope_end":end.isoformat(),"regime":REGIME},"search_policy":{"branches":["SIDEWAYS_FADE","SIDEWAYS_BEAR_DRIFT"],"selected_branch":branch_mode,"horizon":HORIZON,"selection":"train_only/no validation-window selection","symbol_latency_selection":"train_only","hard_stop_bps":hard_stop_bps,"target_bps":TARGET_BPS,"no_promotion":True},"canonical_validation":[result],"selected_by_regime":selection,"target":{"net_return_bps":TARGET_BPS,"meaning":"research target, not acceptance gate"},"report_hash":canonical_hash({"selection":selection,"status":result.get("status"),"gates":result.get("gates")})}


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days",type=int,default=SCOPE_DAYS); parser.add_argument("--random-runs",type=int,default=1000); parser.add_argument("--hard-stop-bps",type=float,default=None); parser.add_argument("--branch-mode",choices=("combined","fade","bear_drift"),default="combined"); parser.add_argument("--save",default="analysis/reports/short_70k_sideways_context_router_combined_1h_730d_20260901.json"); args=parser.parse_args(); report=run(scope_days=max(180,int(args.scope_days)),random_runs=max(100,int(args.random_runs)),hard_stop_bps=args.hard_stop_bps,branch_mode=args.branch_mode); path=save_report(report,args.save); v=report['canonical_validation'][0]; print(f"Saved: {path}"); print(v['pooled']['full']['trade_count'],round(v['pooled']['full']['net_return_bps'],1),round(v['pooled']['recent_120d']['net_return_bps'],1),round(v['pooled']['holdout']['net_return_bps'],1),v['status'],v.get('hard_failures'))


if __name__=="__main__": main()
