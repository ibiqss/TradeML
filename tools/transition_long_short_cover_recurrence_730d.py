"""Research-only recurrence test for the Transition LONG short-cover mechanism."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from tools import transition_episode_long_search as base
from tools.transition_long_independent_mechanism_screen_v3 import _prepare

SYMBOLS=("BTC","ETH","SOL"); REGIME="TRANSITION"
HORIZONS=(720,960,1440); BASE_COST=20.0; STRESS_EXTRA=40.0

def stats(v: np.ndarray)->dict[str,Any]:
    v=np.asarray(v,dtype=float); v=v[np.isfinite(v)]
    if not len(v): return {"trades":0,"net_bps":0.0,"avg_bps":None,"pf":None,"max_dd_bps":0.0}
    w,l=v[v>0],v[v<0]; eq=np.cumsum(v); dd=np.maximum.accumulate(eq)-eq
    return {"trades":int(len(v)),"net_bps":float(v.sum()),"avg_bps":float(v.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"win_rate":float((v>0).mean()),"max_dd_bps":float(dd.max())}

def signal(f:pd.DataFrame, *, rr:float, cl:float, rvol:float, oi:float, funding:float, peer:float, edge:bool)->pd.Series:
    x=(f["transition_age"]>=1)&(f["close"]>f["high48_prev"])&(f["close_location"]>=cl)&(f["range_ratio"]>=rr)&(f["rvol20"]>=rvol)&(f["flow_delta"]>=0.0)&(f["oi_pct_6"]<=oi)&(f["funding_z_48"]<=funding)&(f["peer_basket_return_24"]>=peer)
    x=x.fillna(False)
    return (x & ~x.shift(1).fillna(False)) if edge else x

def positions(f:pd.DataFrame,sig:pd.Series,start:pd.Timestamp,end:pd.Timestamp,h:int)->list[int]:
    reg=f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index).eq(REGIME)
    raw=np.flatnonzero((sig&reg).fillna(False).to_numpy())
    lo=int(f.index.searchsorted(start)); hi=int(f.index.searchsorted(end,side="right"))-1
    raw=[int(i) for i in raw if lo<=i<=hi]
    return base._non_overlapping_positions(raw,h)

def run(scope_days:int=730)->dict[str,Any]:
    fs={s:_prepare(f) for s,f in base._load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True).items()}
    end=min(f.index.max() for f in fs.values()); start=end-pd.Timedelta(days=scope_days); split=start+(end-start)*.70
    configs=[]
    for name,rr,cl,rvol,oi,funding,peer,edge in (
        ("cover_recurrence_base",1.0,.60,1.0,0.0,.50,0.0,False),
        ("cover_recurrence_broad",.80,.55,.80,0.0,.50,0.0,False),
        ("cover_recurrence_falling_oi",.80,.55,.80,-.005,.50,0.0,False),
        ("cover_recurrence_neutral_funding",.80,.55,.80,0.0,0.0,0.0,False),
        ("cover_edge_base",1.0,.60,1.0,0.0,.50,0.0,True),
        ("cover_edge_broad",.80,.55,.80,0.0,.50,0.0,True),
    ): configs.append((name,rr,cl,rvol,oi,funding,peer,edge))
    rows=[]
    for name,rr,cl,rvol,oi,funding,peer,edge in configs:
        for h in HORIZONS:
            allv=[]; allt=[]; by={}
            for s,f in fs.items():
                pos=positions(f,signal(f,rr=rr,cl=cl,rvol=rvol,oi=oi,funding=funding,peer=peer,edge=edge),start,end,h)
                v,t=base._returns(f,pos,h,BASE_COST); st,_=base._returns(f,pos,h,BASE_COST+STRESS_EXTRA)
                by[s]={"entries":len(pos),"full":stats(v),"holdout":stats(v[t>=split] if len(v) else v),"recent_120d":stats(v[t>=end-pd.Timedelta(days=120)] if len(v) else v),"stress":stats(st)}
                allv.append(v); allt.append(t)
            v=np.concatenate(allv) if allv else np.empty(0); t=allt[0].append(allt[1:]) if allt else pd.DatetimeIndex([],tz="UTC")
            if len(t): o=np.argsort(t.to_numpy()); v=v[o]; t=t[o]
            rows.append({"mechanism":name,"params":{"range_ratio":rr,"close_location":cl,"rvol":rvol,"oi_pct_6_max":oi,"funding_z_48_max":funding,"peer_floor":peer,"edge":edge},"horizon_bars":h,"full":stats(v),"holdout":stats(v[t>=split] if len(v) else v),"recent_120d":stats(v[t>=end-pd.Timedelta(days=120)] if len(v) else v),"stress":stats(v-STRESS_EXTRA if len(v) else v),"by_symbol":by})
    return {"schema_version":"transition_long_short_cover_recurrence_v1","report":"TRANSITION_LONG_SHORT_COVER_RECURRENCE_730D","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":REGIME,"side_scope":"LONG_ONLY","symbols":list(SYMBOLS),"scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat()},"target_net_bps":70000.0,"target_is_not_acceptance_gate":True,"rows":rows,"top_full":sorted(rows,key=lambda x:x["full"]["net_bps"],reverse=True),"top_holdout":sorted(rows,key=lambda x:x["holdout"]["net_bps"],reverse=True)}

def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--save",default="analysis/reports/transition_long_short_cover_recurrence_730d_20260902.json"); a=p.parse_args(); r=run(max(180,a.scope_days)); Path(a.save).parent.mkdir(parents=True,exist_ok=True); Path(a.save).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8"); print("Saved",a.save)
    for x in r["top_full"][:15]: print(x["mechanism"],x["horizon_bars"],x["full"],"hold",x["holdout"],"recent",x["recent_120d"])
if __name__=="__main__": main()
