from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import classify_regimes
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep
from analysis.strategy_factory.short_70k_causal_ranker import _events, _features, _scope, _target, _train_model, _values

SYMBOLS=("BTC","ETH","SOL")

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--regime',default='TRANSITION'); ap.add_argument('--horizon',type=int,default=96); ap.add_argument('--quantile',type=float,default=0.70); args=ap.parse_args(); regime=args.regime; horizon=args.horizon; q=args.quantile
 raw=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); frames={s:_prep(raw[s],s) for s in SYMBOLS}; regimes={s:classify_regimes(frames[s],timeframe="1h") for s in SYMBOLS}; start,split,end=_scope(frames,730)
 rows=[]
 for s,f in frames.items():
  mask=regimes[s]["regime_id"].reindex(f.index).eq(regime).fillna(False); x=_features(f); y=_target(f,horizon); train_mask=mask&(f.index>=start)&(f.index<split)&y.notna(); _,scores,_=_train_model(x,y,train_mask); threshold=float(scores.loc[train_mask].quantile(q)); raw_signal=mask&(scores>=threshold)&(f.index>=start)&(f.index<end)
  nets=[]; train_nets=[]; hold_nets=[]; counts=[]
  for d in range(13):
   sig=raw_signal.shift(d).fillna(False) if d else raw_signal; ev=_events(f,sig,horizon,start,end); vals=_values(f,ev,horizon); pairs=list(zip(ev,vals)); nets.append(float(sum(vals))); train_nets.append(float(sum(v for ts,v in pairs if pd.Timestamp(ts)<split))); hold_nets.append(float(sum(v for ts,v in pairs if pd.Timestamp(ts)>=split))); counts.append(len(vals))
  good=[d for d in range(5) if all(nets[d]>=nets[d+k] for k in (1,2,4) if d+k<len(nets))]
  train_best=max(range(9),key=lambda d: train_nets[d]); rows.append({"symbol":s,"threshold":threshold,"nets":nets,"train_nets":train_nets,"holdout_nets":hold_nets,"counts":counts,"latency_candidates":good,"train_selected_latency":train_best})
 print(json.dumps({"regime":regime,"horizon":horizon,"quantile":q,"rows":rows},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
