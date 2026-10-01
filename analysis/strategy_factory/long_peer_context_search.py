# -*- coding: utf-8 -*-
"""Peer/OI/funding context search on the causal temporal LONG family."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _features, _mask_from_config, _profile, _scope_frames
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report

RULES=(
 {"name":"r48_03_r72_03_r96_06_rng_90","return48_max":.03,"return72_max":.03,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_05_r72_05_r96_06_rng_90","return48_max":.05,"return72_max":.05,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_05_r72_03_r96_06_rng_90","return48_max":.05,"return72_max":.03,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_04_r72_05_r96_06_rng_90","return48_max":.04,"return72_max":.05,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_05_r72_05_r96_05_rng_90","return48_max":.05,"return72_max":.05,"return96_max":.05,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_03_r72_05_r96_06_rng_90","return48_max":.03,"return72_max":.05,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_05_r72_03_r96_05_rng_90","return48_max":.05,"return72_max":.03,"return96_max":.05,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_03_r72_03_r96_05_rng_90","return48_max":.03,"return72_max":.03,"return96_max":.05,"prior_range48_max":.90,"prior_shift":3},
 {"name":"r48_05_r72_05_r96_06_rng_80","return48_max":.05,"return72_max":.05,"return96_max":.06,"prior_range48_max":.80,"prior_shift":3},
)

def _configs():
    out=[]
    for rng in (.50,.55):
        for slope in (0.0,):
            for flow in (0.0,):
                for peer in (-.02,-.005,0.0,.005,.01):
                    for context in ("none","oi_nonnegative","oi_contracting","funding_positive","relative_leader","relative_laggard"):
                        out.append({"range_floor":rng,"ret_floor":0.0,"ema_gate":True,"slope_floor":slope,"flow_floor":flow,"rvol_floor":1.0,"peer_floor":peer,"candle":"mild_upper_failure","vol":"expansion","context":context,"family":"peer_context_relaxed"})
    return out

def _mask(frame,c): return _mask_from_config(frame,c).to_numpy(dtype=bool)
def _approx(mask,close,opens):
    ret=np.full(len(mask),np.nan); last=-1
    for i in np.flatnonzero(mask):
        i=int(i); ei=i+5; xi=ei+HORIZON_BARS-1
        if i<=last or xi>=len(mask): continue
        if not np.isfinite(opens[ei]) or opens[ei]==0 or not np.isfinite(close[xi]): continue
        ret[i]=(close[xi]-opens[ei])/opens[ei]*10000.-20.; last=i+HORIZON_BARS+4
    return ret
def _score(rows,masks):
    out={g:{"trade_count":0,"net_return_bps":0.,"_pos":0.,"_neg":0.} for g in ("development","validation","test","full")}
    for s,v in rows.items():
        for g in out:
            x=v[np.isfinite(v)&masks[s][g]]; out[g]["trade_count"]+=int(len(x)); out[g]["net_return_bps"]+=float(x.sum()) if len(x) else 0.; out[g]["_pos"]+=float(x[x>0].sum()) if len(x) else 0.; out[g]["_neg"]+=float(-x[x<0].sum()) if len(x) else 0.
    for v in out.values():
        pos,neg=v.pop("_pos"),v.pop("_neg"); v["pf"]=float(pos/neg) if neg else None
    return out

def run(scope_days=730,top_n=15,random_runs=10):
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); end=min(x.index.max() for x in frames.values()); start=end-pd.Timedelta(days=scope_days); _scope_frames(frames,start); configs=_configs(); arrays={s:{"close":pd.to_numeric(frames[s]["close"],errors="coerce").to_numpy(float),"open":pd.to_numeric(frames[s]["open"],errors="coerce").to_numpy(float)} for s in SYMBOLS}; times={s:pd.DatetimeIndex(pd.to_datetime(frames[s].index,utc=True)) for s in SYMBOLS}; span=end-start; d1=start+span*.6; d2=start+span*.8; gm={s:{"development":(times[s]>=start)&(times[s]<d1),"validation":(times[s]>=d1)&(times[s]<d2),"test":(times[s]>=d2)&(times[s]<=end),"full":(times[s]>=start)&(times[s]<=end)} for s in SYMBOLS}; screen=[]
    for ci,c in enumerate(configs):
        base={s:_mask(frames[s],c) for s in SYMBOLS}
        for rule in RULES:
            vals={s:_approx(_temporal_mask(frames[s],pd.Series(base[s],index=frames[s].index),rule),arrays[s]["close"],arrays[s]["open"]) for s in SYMBOLS}; split=_score(vals,gm); d,v=split["development"],split["validation"]
            if d["trade_count"]>=35 and v["trade_count"]>=15: screen.append({"config_index":ci,"base_config":c,"temporal_rule":rule,"screen":split,"selection_score":d["net_return_bps"]+v["net_return_bps"]})
    screen.sort(key=lambda x:(x["selection_score"],x["screen"]["validation"]["net_return_bps"]),reverse=True); shortlist=screen[:max(1,int(top_n))]; snap=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for rank,item in enumerate(shortlist,1):
        sig={s:_temporal_mask(frames[s],_mask_from_config(frames[s],item["base_config"]),item["temporal_rule"]) for s in SYMBOLS}
        for s in SYMBOLS: sig[s].loc[sig[s].index<start]=False
        spec=ExperimentSpec(experiment_id=f"long_peer_context_{rank:02d}_730d",candidate_id="LONG_PEER_CONTEXT",candidate_version="long_peer_context_search_v1",sleeve="regime_long_research",side="LONG",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec("fixed_48",HORIZON_BARS),data_snapshot_id=snap,context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=219,random_runs=max(10,int(random_runs)))
        r=evaluate_experiment(frames,sig,spec); r["mechanism_research"]={"config_index":item["config_index"],"base_config":item["base_config"],"temporal_rule":item["temporal_rule"],"screen":item["screen"],"selection_score":item["selection_score"],"research_only":True}; results.append(r)
    return {"schema_version":"long_peer_context_search_v1","report":"LONG_PEER_CONTEXT_SEARCH","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"scope":{"scope_days":scope_days,"scope_start":start.isoformat(),"scope_end":end.isoformat()},"search":{"config_count":len(configs),"rule_count":len(RULES),"screen_count":len(screen),"shortlist_count":len(shortlist),"screen_top":screen[:50]},"results":results,"report_hash":canonical_hash({"screen":screen,"results":results,"scope_end":end.isoformat()})}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--top-n",type=int,default=15); p.add_argument("--random-runs",type=int,default=10); p.add_argument("--save",default="analysis/reports/long_peer_context_search_730d_20260828.json"); a=p.parse_args(); d=run(top_n=max(1,a.top_n),random_runs=max(10,a.random_runs)); save_report(d,a.save)
    for r in d["results"]:
        f=r["pooled"]["full"]; print(r["mechanism_research"]["config_index"],r["mechanism_research"]["base_config"]["context"],r["mechanism_research"]["base_config"]["peer_floor"],r["mechanism_research"]["temporal_rule"]["name"],"n=",f["trade_count"],"net=",round(f["net_return_bps"],1),"pf=",round(f["pf"],3),"dd=",round(f["max_dd_bps"],1),"hard=",r.get("hard_failures"))
    print("Saved:",a.save)
if __name__=="__main__": main()
