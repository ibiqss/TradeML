# -*- coding: utf-8 -*-
"""Research-only exit ablation for the Transition episode breakout mechanism.

The entry mechanism is frozen for this experiment; only predeclared protective
exit policies vary.  This script never creates a candidate, bundle or live
configuration.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from tools import transition_episode_long_search as base  # noqa: E402
from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment  # noqa: E402

def run(scope_days=1800,horizon=1440,random_runs=50):
    frames=base._load_frames(base.SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
    for s in base.SYMBOLS: frames[s]=base._prepare(frames[s])
    end=min(f.index.max() for f in frames.values()); start=end-pd.Timedelta(days=scope_days); holdout_days=max(1,int(round(scope_days*0.30)))
    # Fixed entry family: first sponsored breakout per Transition episode.
    signals={}
    for s,f in frames.items():
        pos=[p for p in base._episode_positions(f,base._catalog(f)["episode_breakout_sponsored"],12) if start<=f.index[p]<=end]
        sig=pd.Series(False,index=f.index); sig.iloc[pos]=True; signals[s]=sig
    snapshot=canonical_hash({s:{"rows":len(f),"end":f.index.max().isoformat()} for s,f in frames.items()})
    exits=[("baseline",ExitSpec("fixed_horizon",horizon))]
    for stop in (500,700,900,1100,1500,2000): exits.append((f"hard_stop_{stop}",ExitSpec(f"hard_stop_{stop}",horizon,hard_stop_bps=stop)))
    for atr in (1.5,2.0,2.5,3.0): exits.append((f"atr_stop_{atr}",ExitSpec(f"atr_stop_{atr}",horizon,stop_atr_mult=atr)))
    for level in ("local3_low","signal_low"):
      for buf in (0.0,0.25,0.5,0.75):
       exits.append((f"struct_{level}_{buf}",ExitSpec(f"struct_{level}_{buf}",horizon,stop_policy="structural_plus_time",structural_level=level,structural_buffer_atr=buf,structural_trigger="close1",structural_activation_bars=2,catastrophic_stop_pct=0.10,time_arm_bars=12,time_persistence_bars=2,time_confirm_bars=24)))
    profile=ExecutionProfile(profile_id=f"transition_episode_exit_grid_h{horizon}_v1",timeframe="1h",horizon_bars=horizon,fee_bps_per_side=5.0,slippage_bps_per_side=5.0,stress_bps=40.0,leverage=1.0,sizing_mode="fixed_notional",required_context=("ohlcv","aggtrade_large_flow","oi","funding"))
    results=[]
    for name,exit_spec in exits:
      spec=ExperimentSpec(experiment_id=f"transition_episode_exit_{name}",candidate_id="TRANSITION_EPISODE_EXIT_ABLATION",candidate_version="v1",sleeve="transition_long_research",side="LONG",timeframe="1h",regime_id="TRANSITION",symbols=base.SYMBOLS,execution_profile=profile,exit_spec=exit_spec,data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({s:"context_1h" for s in base.SYMBOLS}),holdout_days=holdout_days,random_runs=max(10,random_runs),random_seed=20260902,latency_grid=(0,1,2,4),recent_days=120)
      r=evaluate_experiment(frames,signals,spec); p=r.get("pooled",{}); full=p.get("full",{}); hold=p.get("holdout",{}); recent=p.get("recent_120d",{}); stress=p.get("stress",{})
      results.append({"exit":name,"status":r.get("status"),"full":full,"holdout":hold,"recent_120d":recent,"stress":stress,"walk_forward":r.get("full_walk_forward"),"monte_carlo":r.get("full_monte_carlo"),"shifted_controls":r.get("shifted_controls"),"concentration":r.get("concentration")})
      print(name,"status",r.get("status"),"n",full.get("trade_count"),"net",round(float(full.get("net_return_bps") or 0),1),"pf",full.get("pf"),"dd",round(float(full.get("max_dd_bps") or 0),1),"hold",round(float(hold.get("net_return_bps") or 0),1),"recent",round(float(recent.get("net_return_bps") or 0),1),flush=True)
    return {"schema_version":"transition_episode_exit_grid_v1","report":"TRANSITION_EPISODE_EXIT_GRID","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":"TRANSITION","side":"LONG_ONLY","mechanism":"episode_breakout_sponsored","entry_window_bars":12,"horizon_bars":horizon,"scope":{"scope_days":scope_days,"start":start.isoformat(),"end":end.isoformat(),"holdout_days":holdout_days},"selection_policy":"entry frozen; exits predeclared; no holdout selection or promotion","results":results,"report_hash":canonical_hash(results)}

def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--horizon",type=int,default=1440);p.add_argument("--random-runs",type=int,default=50);p.add_argument("--save",default="analysis/reports/transition_episode_exit_grid_1800d_20260902.json");a=p.parse_args(); d=run(max(180,a.scope_days),max(24,a.horizon),max(10,a.random_runs)); out=Path(a.save);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding="utf-8");print('Saved:',out)
if __name__=="__main__":main()
