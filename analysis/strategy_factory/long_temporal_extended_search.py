# -*- coding: utf-8 -*-
"""Expanded causal temporal-context search on the strongest base families.

The original temporal grid stopped at a few tight caps.  This lab pre-registers
a wider set (including no range cap) and ranks with the canonical
first-signal-wins approximation before exact replay.  It is still research
only and never writes a candidate/shadow bundle.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _feature_arrays, _mask_array, _mask_from_config, _profile, _scope_frames
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report

REPORT_VERSION="long_temporal_extended_search_v1"

def _rules():
    out=[{"name":"none","return48_max":None,"return72_max":None,"return96_max":None,"prior_range48_max":None,"prior_shift":3}]
    # Broad caps test whether the edge is a monotonic exhaustion separator or
    # only an artefact of the tight .03/.05 grid.
    for r48 in (.01,.02,.03,.04,.05,.08,.10):
        for r72 in (.02,.03,.05,.06,.08,.10):
            for r96 in (.03,.05,.06,.08,.10):
                for rng in (.80,.90,.95,None):
                    out.append({"name":f"r48_{r48:.2f}_r72_{r72:.2f}_r96_{r96:.2f}_rng_{'none' if rng is None else f'{rng:.2f}'}","return48_max":r48,"return72_max":r72,"return96_max":r96,"prior_range48_max":rng,"prior_shift":3})
    return list({json.dumps(x,sort_keys=True):x for x in out}.values())

def _temporal_arrays(frame):
    close=pd.to_numeric(frame["close"],errors="coerce")
    return {"return48":close.pct_change(48).to_numpy(float),"return72":close.pct_change(72).to_numpy(float),"return96":close.pct_change(96).to_numpy(float),"prior_range48":pd.to_numeric(frame["range_position48"],errors="coerce").shift(3).to_numpy(float)}

def _mask(base,x,rule):
    m=base.copy()
    for key in ("return48","return72","return96"):
        cap=rule.get(f"{key}_max")
        if cap is not None: m &= np.isfinite(x[key])&(x[key]<=float(cap))
    cap=rule.get("prior_range48_max")
    if cap is not None: m &= np.isfinite(x["prior_range48"])&(x["prior_range48"]<=float(cap))
    return m

def _approx(mask,close,opens):
    ret=np.full(len(mask),np.nan); last=-1
    for i in np.flatnonzero(mask):
        i=int(i); ei=i+5; xi=ei+HORIZON_BARS-1
        if i<=last or xi>=len(mask): continue
        if not np.isfinite(opens[ei]) or opens[ei]==0 or not np.isfinite(close[xi]): continue
        ret[i]=(close[xi]-opens[ei])/opens[ei]*10000.-20.; last=i+HORIZON_BARS+4
    return ret

def _score(rows, masks):
    groups=("development","validation","test","full"); out={g:{"trade_count":0,"net_return_bps":0.,"_pos":0.,"_neg":0.} for g in groups}
    for s,v in rows.items():
        finite=np.isfinite(v)
        for g in groups:
            x=v[finite&masks[s][g]]; out[g]["trade_count"]+=int(len(x)); out[g]["net_return_bps"]+=float(x.sum()) if len(x) else 0.; out[g]["_pos"]+=float(x[x>0].sum()) if len(x) else 0.; out[g]["_neg"]+=float(-x[x<0].sum()) if len(x) else 0.
    for g in groups:
        pos,neg=out[g].pop("_pos"),out[g].pop("_neg"); out[g]["pf"]=float(pos/neg) if neg else None
    return out

def run(scope_days=730, top_n=20, random_runs=30):
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); end=min(x.index.max() for x in frames.values()); start=end-pd.Timedelta(days=scope_days); _scope_frames(frames,start); configs=_candidate_configs(); base_indices=(369,288,279,261,342,360,450,333,370,371,372,373,374,375,376,377,378,379,380,381); base_indices=tuple(i for i in base_indices if i<len(configs)); arrays={s:_feature_arrays(frames[s]) for s in SYMBOLS}; temp={s:_temporal_arrays(frames[s]) for s in SYMBOLS}; close={s:pd.to_numeric(frames[s]["close"],errors="coerce").to_numpy(float) for s in SYMBOLS}; opens={s:pd.to_numeric(frames[s]["open"],errors="coerce").to_numpy(float) for s in SYMBOLS}; times={s:pd.DatetimeIndex(pd.to_datetime(frames[s].index,utc=True)) for s in SYMBOLS}; span=end-start; d1=start+span*.6; d2=start+span*.8; gm={s:{"development":(times[s]>=start)&(times[s]<d1),"validation":(times[s]>=d1)&(times[s]<d2),"test":(times[s]>=d2)&(times[s]<=end),"full":(times[s]>=start)&(times[s]<=end)} for s in SYMBOLS}; screen=[]
    for bi in base_indices:
        c=configs[bi]; base={s:_mask_array(arrays[s],c) for s in SYMBOLS}
        for rule in _rules():
            vals={s:_approx(_mask(base[s],temp[s],rule),close[s],opens[s]) for s in SYMBOLS}; split=_score(vals,gm); dev,val=split["development"],split["validation"]
            if dev["trade_count"]>=35 and val["trade_count"]>=15: screen.append({"base_index":bi,"base_config":c,"temporal_rule":rule,"screen":split,"selection_score":dev["net_return_bps"]+val["net_return_bps"]})
    screen.sort(key=lambda x:(x["selection_score"],x["screen"]["validation"]["net_return_bps"]),reverse=True); shortlist=screen[:max(1,int(top_n))]; snap=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for rank,item in enumerate(shortlist,1):
        sig={}
        for s,f in frames.items(): sig[s]=_temporal_mask(f,_mask_from_config(f,item["base_config"]),item["temporal_rule"]); sig[s].loc[sig[s].index<start]=False
        spec=ExperimentSpec(experiment_id=f"long_temporal_extended_{rank:02d}_730d",candidate_id="LONG_TEMPORAL_EXTENDED",candidate_version=REPORT_VERSION,sleeve="regime_long_research",side="LONG",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec("fixed_48",HORIZON_BARS),data_snapshot_id=snap,context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=219,random_runs=max(10,int(random_runs)))
        r=evaluate_experiment(frames,sig,spec); r["mechanism_research"]={"base_index":item["base_index"],"base_config":item["base_config"],"temporal_rule":item["temporal_rule"],"screen":item["screen"],"selection_score":item["selection_score"],"research_only":True}; results.append(r)
    return {"schema_version":REPORT_VERSION,"report":"LONG_TEMPORAL_EXTENDED_SEARCH","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"symbols":list(SYMBOLS),"scope":{"scope_days":scope_days,"scope_start":start.isoformat(),"scope_end":end.isoformat()},"search":{"base_pool":list(base_indices),"rule_count":len(_rules()),"screen_count":len(screen),"shortlist_count":len(shortlist),"screen_top":screen[:50]},"results":results,"report_hash":canonical_hash({"screen":screen,"results":results,"scope_end":end.isoformat()})}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--top-n",type=int,default=20); p.add_argument("--random-runs",type=int,default=30); p.add_argument("--save",default="analysis/reports/long_temporal_extended_search_730d_20260828.json"); a=p.parse_args(); d=run(max(180,a.scope_days),max(1,a.top_n),max(10,a.random_runs)); save_report(d,a.save)
    for r in d["results"]:
        f=r["pooled"]["full"]; print(r["mechanism_research"]["base_index"],r["mechanism_research"]["temporal_rule"]["name"],"n=",f["trade_count"],"net=",round(f["net_return_bps"],1),"pf=",round(f["pf"],3),"dd=",round(f["max_dd_bps"],1),"recent=",round(r["pooled"]["recent_120d"]["net_return_bps"],1),"hold=",round(r["pooled"]["holdout"]["net_return_bps"],1),"hard=",r.get("hard_failures"))
    print("Saved:",a.save)
if __name__=="__main__": main()
