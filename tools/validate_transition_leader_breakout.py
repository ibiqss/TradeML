# -*- coding: utf-8 -*-
"""Canonical research-only validation for the Transition leader breakout.

This is the strongest lower-complexity partition found in the context screen:
the sponsored range breakout is only taken when the coin is already a relative
leader on the closed signal candle.  No candidate or shadow artifact is made.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import transition_episode_long_search as base
from analysis.pipeline_contracts import ExecutionProfile,canonical_hash
from analysis.strategy_factory.research_experiment import ExperimentSpec,ExitSpec,evaluate_experiment,save_report

def run(scope_days=1800,window=24,horizon=1440,random_runs=250,exit_mode="fixed"):
 fs=base._load_frames(base.SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
 for s in base.SYMBOLS:fs[s]=base._prepare(fs[s])
 end=min(f.index.max() for f in fs.values());start=end-pd.Timedelta(days=scope_days)
 signals={}
 for s,f in fs.items():
  c=base._catalog(f)["episode_breakout_sponsored"]&(f["relative_strength_24"]>=0.0)
  pos=[p for p in base._episode_positions(f,c,window) if start<=f.index[p]<=end]
  sig=pd.Series(False,index=f.index);sig.iloc[pos]=True;signals[s]=sig
 profile=ExecutionProfile(profile_id=f"transition_leader_breakout_h{horizon}_v1",timeframe="1h",horizon_bars=horizon,fee_bps_per_side=5.0,slippage_bps_per_side=5.0,stress_bps=40.0,leverage=1.0,sizing_mode="fixed_notional",required_context=("ohlcv","aggtrade_large_flow","oi","funding"))
 if exit_mode == "structural":
  exit_spec=ExitSpec(f"structural_local3_h{horizon}",horizon,stop_policy="structural_plus_time",structural_level="local3_low",structural_buffer_atr=0.5,structural_trigger="close1",structural_activation_bars=2,catastrophic_stop_pct=0.20,time_arm_bars=96,time_persistence_bars=2,time_confirm_bars=120,time_mode="ema_and_flow")
 else:
  exit_spec=ExitSpec(f"fixed_{horizon}",horizon)
 spec=ExperimentSpec(experiment_id=f"transition_leader_breakout_w{window}_h{horizon}_{exit_mode}",candidate_id="TRANSITION_LEADER_BREAKOUT_RESEARCH",candidate_version="v1",sleeve="transition_long_research",side="LONG",timeframe="1h",regime_id="TRANSITION",symbols=base.SYMBOLS,execution_profile=profile,exit_spec=exit_spec,data_snapshot_id=canonical_hash({s:{"rows":len(f),"end":f.index.max().isoformat()} for s,f in fs.items()}),context_snapshot_id=canonical_hash({s:"aggtrade_oi_funding_1h" for s in base.SYMBOLS}),holdout_days=max(1,round(scope_days*.30)),recent_days=120,random_runs=max(10,random_runs),random_seed=20260902,latency_grid=(0,1,2,4))
 r=evaluate_experiment(fs,signals,spec)
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--window",type=int,default=24);p.add_argument("--horizon",type=int,default=1440);p.add_argument("--random-runs",type=int,default=250);p.add_argument("--exit-mode",choices=("fixed","structural"),default="fixed");p.add_argument("--save",default="analysis/reports/transition_leader_breakout_validation_1800d_20260902.json");a=p.parse_args();r=run(max(180,a.scope_days),max(1,a.window),max(24,a.horizon),max(10,a.random_runs),a.exit_mode);o=Path(a.save);o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(r,ensure_ascii=False,indent=2,default=str),encoding="utf-8");p=r.get("pooled",{});print('Saved:',o);print('status',r.get('status'),'full',p.get('full'),'holdout',p.get('holdout'),'recent',p.get('recent_120d'),'stress',p.get('stress'));print('gates',r.get('gates'))
if __name__=="__main__":main()
