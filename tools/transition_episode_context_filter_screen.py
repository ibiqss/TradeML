# -*- coding: utf-8 -*-
"""Research-only context partition of the Transition episode breakout setup."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import transition_episode_long_search as base
from analysis.pipeline_contracts import canonical_hash

HORIZONS=(576,720,960,1200,1440); WINDOWS=(6,12,24)
def stats(x):
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return {"trades":0,"net_bps":0.0,"avg_bps":None,"pf":None,"max_dd_bps":0.0,"win_rate":None}
 w=x[x>0];l=x[x<0];eq=np.cumsum(x);dd=np.maximum.accumulate(eq)-eq
 return {"trades":int(len(x)),"net_bps":float(x.sum()),"avg_bps":float(x.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"max_dd_bps":float(dd.max()),"win_rate":float((x>0).mean())}
def run(scope_days=1800):
 fs=base._load_frames(base.SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
 for s in base.SYMBOLS:fs[s]=base._prepare(fs[s])
 end=min(f.index.max() for f in fs.values());start=end-pd.Timedelta(days=scope_days);split=start+(end-start)*0.70
 # Filters are semantic, directional context partitions—not arbitrary fitted bins.
 filters={
  "all":lambda f:pd.Series(True,index=f.index),
  "prior_reversal":lambda f:(f["return24"]<=0.0)&(f["ema_gap"]<=0.0),
  "prior_continuation":lambda f:(f["return24"]>=0.0)&(f["ema_gap"]>=0.0),
  "oi_sponsored":lambda f:f["oi_pct_6"]>=0.0,
  "oi_deleveraging":lambda f:f["oi_pct_6"]<=0.0,
  "funding_not_hot":lambda f:f["funding_z_48"]<=0.5,
  "peer_supported":lambda f:f["peer_basket_return_24"]>=0.0,
  "leader_supported":lambda f:f["relative_strength_24"]>=0.0,
  "early_transition":lambda f:f["transition_age"]<=12,
  "mature_transition":lambda f:f["transition_age"]>=12,
  "age_1_3":lambda f:(f["transition_age"]>=1)&(f["transition_age"]<=3),
  "age_4_8":lambda f:(f["transition_age"]>=4)&(f["transition_age"]<=8),
  "age_9_16":lambda f:(f["transition_age"]>=9)&(f["transition_age"]<=16),
  "age_17_32":lambda f:(f["transition_age"]>=17)&(f["transition_age"]<=32),
  "age_33_plus":lambda f:f["transition_age"]>=33,
  "after_sideways":lambda f:f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index).shift(1).eq("SIDEWAYS_LOWVOL"),
  "after_highvol":lambda f:f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index).shift(1).eq("HIGH_VOL_TREND"),
  "after_shock":lambda f:f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index).shift(1).eq("SIDEWAYS_SHOCK"),
  "reversal_oi":lambda f:(f["return24"]<=0.0)&(f["ema_gap"]<=0.0)&(f["oi_pct_6"]<=0.0),
  "continuation_peer":lambda f:(f["return24"]>=0.0)&(f["ema_gap"]>=0.0)&(f["peer_basket_return_24"]>=0.0),
  "sponsored_peer":lambda f:(f["oi_pct_6"]>=0.0)&(f["flow_delta"]>=0.0)&(f["peer_basket_return_24"]>=0.0),
 }
 rows=[]
 for fname,ff in filters.items():
  for win in WINDOWS:
   poss={}
   for s,f in fs.items():
    setup=base._catalog(f)["episode_breakout_sponsored"] & ff(f)
    poss[s]=[p for p in base._episode_positions(f,setup,win) if start<=f.index[p]<=end]
   for h in HORIZONS:
    vals=[];times=[];by={}
    for s,f in fs.items():
     p=base._non_overlapping_positions(poss[s],h);v,t=base._returns(f,p,h,base.BASE_COST_BPS);vals.append(v);times.append(t);by[s]=stats(v)
    v=np.concatenate(vals) if vals else np.empty(0);t=times[0].append(times[1:]) if times else pd.DatetimeIndex([],tz="UTC")
    if len(t):o=np.argsort(t.to_numpy());v,t=v[o],t[o]
    train=v[t<split] if len(v) else v;hold=v[t>=split] if len(v) else v;recent=v[t>=end-pd.Timedelta(days=120)] if len(v) else v
    rows.append({"filter":fname,"entry_window_bars":win,"horizon_bars":h,"full":stats(v),"train":stats(train),"holdout":stats(hold),"recent_120d":stats(recent),"stress":stats(v-40 if len(v) else v),"by_symbol":by,"selection_score_train":float(train.sum()) if len(train) else -1e12})
 ranked=sorted(rows,key=lambda r:(r["selection_score_train"],float(r["train"].get("pf") or -1e9)),reverse=True)
 return {"schema_version":"transition_episode_context_filter_screen_v1","report":"TRANSITION_EPISODE_CONTEXT_FILTER_SCREEN","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":"TRANSITION","side":"LONG_ONLY","base_mechanism":"episode_breakout_sponsored","scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat()},"selection_policy":"predeclared context partitions; train-only ranking; descriptive holdout/recent; no promotion","filters":list(filters),"rows":rows,"top_train":ranked[:100],"top_full":sorted(rows,key=lambda r:r["full"]["net_bps"],reverse=True)[:100],"top_holdout":sorted(rows,key=lambda r:r["holdout"]["net_bps"],reverse=True)[:100],"report_hash":canonical_hash(rows)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--save",default="analysis/reports/transition_episode_context_filter_screen_1800d_20260902.json");a=p.parse_args();d=run(max(180,a.scope_days));o=Path(a.save);o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding="utf-8");print(f"Saved: {o} rows={len(d['rows'])}")
 for r in d["top_train"][:30]:print(r["filter"],f"w{r['entry_window_bars']}",f"h{r['horizon_bars']}","n",r["full"]["trades"],"full",round(r["full"]["net_bps"],1),"dd",round(r["full"]["max_dd_bps"],1),"train",round(r["train"]["net_bps"],1),"hold",round(r["holdout"]["net_bps"],1),"recent",round(r["recent_120d"]["net_bps"],1))
if __name__=="__main__":main()
