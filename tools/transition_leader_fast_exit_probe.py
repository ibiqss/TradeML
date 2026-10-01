# -*- coding: utf-8 -*-
"""Fast, research-only exit probe for the Transition leader breakout.

This is a screening simulator, not a replacement for the canonical replay. It
uses the same next-open entry, horizon, long-side stop-gap convention and
closed-candle exit confirmation, then prints candidates for canonical review.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import transition_episode_long_search as base
from analysis.pipeline_contracts import canonical_hash

def stat(rows):
 if not rows:return {"trades":0,"net_bps":0.0,"pf":None,"max_dd_bps":0.0,"win_rate":None}
 x=np.asarray([r["net_bps"] for r in rows],dtype=float);w=x[x>0];l=x[x<0];eq=np.cumsum(x);dd=np.maximum.accumulate(eq)-eq
 return {"trades":len(x),"net_bps":float(x.sum()),"avg_bps":float(x.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"max_dd_bps":float(dd.max()),"win_rate":float((x>0).mean())}

def make_positions(fs,start,end,h):
 out={}
 for s,f in fs.items():
  c=base._catalog(f)["episode_breakout_sponsored"]&(f["relative_strength_24"]>=0.0)
  p=[x for x in base._episode_positions(f,c,24) if start<=f.index[x]<=end]
  out[s]=base._non_overlapping_positions(p,h)
 return out

def simulate(f,pos,h,policy):
 o=f["open"].to_numpy(float);hi=f["high"].to_numpy(float);lo=f["low"].to_numpy(float);cl=f["close"].to_numpy(float);flow=pd.to_numeric(f.get("flow_delta"),errors="coerce").to_numpy(float);ema=pd.to_numeric(f.get("ema24"),errors="coerce").to_numpy(float)
 out=[]
 for sig in pos:
  ent=sig+1;deadline=ent+h-1
  if ent>=len(f) or deadline>=len(f):continue
  ep=o[ent]; stop_bps=float(policy.get("hard_stop",0) or 0); stop=ep*(1-stop_bps/10000) if stop_bps else None; exit_i=deadline; exit_p=cl[deadline]; reason="MAX_TIME"; peak=0.; stale=0; neg_streak=0
  for i in range(ent,deadline+1):
   fav=(hi[i]-ep)/ep*10000; peak_new=fav>peak
   if peak_new:peak=fav;stale=0
   else:stale+=1
   if stop is not None and lo[i]<=stop:
    exit_i=i;exit_p=o[i] if o[i]<=stop else stop;reason="HARD_STOP";break
   age=i-ent+1
   # A causal structural failure: after the trade has had time to establish,
   # two closed bars below EMA with negative flow exit on the next open.
   if policy.get("struct_age") is not None and age>=policy["struct_age"]:
    bad=bool(np.isfinite(ema[i]) and cl[i]<=ema[i] and np.isfinite(flow[i]) and flow[i]<0)
    neg_streak=neg_streak+1 if bad else 0
    if neg_streak>=int(policy.get("struct_persist",2)):
     ni=min(i+1,deadline);exit_i=ni;exit_p=o[ni] if ni>i else cl[i];reason="STRUCTURAL_CLOSE";break
   # Stale high is used only as a confirmation for an already weakening
   # position; it is intentionally not a standalone profit exit.
   if policy.get("stale_age") is not None and age>=policy["stale_age"] and stale>=policy.get("stale_bars",12) and fav<=policy.get("stale_floor",0) and peak>0:
    ni=min(i+1,deadline);exit_i=ni;exit_p=o[ni] if ni>i else cl[i];reason="STALE_CONFIRM";break
  net=(exit_p-ep)/ep*10000-20
  out.append({"signal_index":int(sig),"exit_index":int(exit_i),"net_bps":float(net),"reason":reason,"peak_mfe_bps":float(peak),"bars_held":int(exit_i-ent+1)})
 return out

def run(scope_days=1800):
 fs=base._load_frames(base.SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True);fs={s:base._prepare(fs[s]) for s in base.SYMBOLS};end=min(f.index.max() for f in fs.values());start=end-pd.Timedelta(days=scope_days);split=start+(end-start)*.70
 policies={"baseline":{},"hard_1500":{"hard_stop":1500},"hard_2000":{"hard_stop":2000}}
 for age in (96,192,288):
  for pers in (1,2,3):policies[f"struct_{age}_{pers}"]={"struct_age":age,"struct_persist":pers,"hard_stop":2000}
 for stale in (8,12,24):
  for floor in (-100,0,100):policies[f"stale_{stale}_{floor}"]={"stale_age":96,"stale_bars":stale,"stale_floor":floor,"hard_stop":2000}
 rows=[]
 for h in (720,960,1200,1440):
  poss=make_positions(fs,start,end,h)
  for name,pol in policies.items():
   allrows=[]
   for s,f in fs.items():
    rr=simulate(f,poss[s],h,pol)
    for r in rr:r.update({"symbol":s,"signal_time":f.index[r["signal_index"]].isoformat()})
    allrows.extend(rr)
   allrows.sort(key=lambda r:r["signal_time"]);train=[r for r in allrows if pd.Timestamp(r["signal_time"])<split];hold=[r for r in allrows if pd.Timestamp(r["signal_time"])>=split];recent=[r for r in allrows if pd.Timestamp(r["signal_time"])>=end-pd.Timedelta(days=120)]
   rows.append({"horizon_bars":h,"policy":name,"params":pol,"full":stat(allrows),"train":stat(train),"holdout":stat(hold),"recent_120d":stat(recent),"exit_reasons":pd.Series([r["reason"] for r in allrows]).value_counts().to_dict()})
 rank=sorted(rows,key=lambda r:(r["train"]["net_bps"],float(r["train"].get("pf") or -1e9)),reverse=True)
 return {"schema_version":"transition_leader_fast_exit_probe_v1","report":"TRANSITION_LEADER_FAST_EXIT_PROBE","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":"TRANSITION","side":"LONG_ONLY","mechanism":"leader_supported_episode_breakout","scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat()},"selection_policy":"screening only; predeclared exit policies; canonical replay required before any decision","rows":rows,"top_train":rank[:100],"report_hash":canonical_hash(rows)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--save",default="analysis/reports/transition_leader_fast_exit_probe_1800d_20260902.json");a=p.parse_args();d=run(max(180,a.scope_days));o=Path(a.save);o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding="utf-8");print(f"Saved: {o} rows={len(d['rows'])}");
 for r in d["top_train"][:35]:print(r["policy"],f"h{r['horizon_bars']}","n",r["full"]["trades"],"full",round(r["full"]["net_bps"],1),"dd",round(r["full"]["max_dd_bps"],1),"train",round(r["train"]["net_bps"],1),"hold",round(r["holdout"]["net_bps"],1),"recent",round(r["recent_120d"]["net_bps"],1))
if __name__=="__main__":main()
