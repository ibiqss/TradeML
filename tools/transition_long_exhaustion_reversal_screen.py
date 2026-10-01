# -*- coding: utf-8 -*-
"""Research-only Transition LONG exhaustion/reversal mechanism screen."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.transition_episode_long_search import SYMBOLS,_episodes,_load_frames,_prepare,_non_overlapping_positions,_returns,BASE_COST_BPS
from analysis.pipeline_contracts import canonical_hash

H=(24,48,72,96,120,192,288,432);W=(6,12,24,48)
def st(x):
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
 if not len(x):return {"trades":0,"net_bps":0.0,"avg_bps":None,"pf":None,"max_dd_bps":0.0,"win_rate":None}
 w=x[x>0];l=x[x<0];eq=np.cumsum(x);dd=np.maximum.accumulate(eq)-eq
 return {"trades":len(x),"net_bps":float(x.sum()),"avg_bps":float(x.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"max_dd_bps":float(dd.max()),"win_rate":float((x>0).mean())}
def prep(frame):
 f=_prepare(frame);r=f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index);f["tr"]=r.eq("TRANSITION")
 f["down6"]=f["ret6"]<=-0.005;f["down24"]=f["return24"]<=-0.01;f["oi_flush"]=f["oi_pct_6"]<=0.0;f["funding_cold"]=f["funding_z_48"]<=0.0
 f["green"]=(f["close"]>f["open"])&(f["close"]>f["close"].shift(1))&(f["close_location"]>=0.55)
 f["engulf"]=(f["close"]>f["high"].shift(1))&(f["open"]<=f["close"].shift(1))&(f["close_location"]>=0.6)
 f["flow_ok"]=f["flow_delta"]>=0.0;f["peer_ok"]=f["peer_basket_return_24"]>=0.0;f["rel_turn"]=f["relative_strength_24"]>f["relative_strength_24"].shift(3)
 f["recent_down"]=(f["down6"].rolling(6,min_periods=2).max().shift(1).fillna(0).astype(bool))
 f["recent_flush"]=(f["oi_flush"].rolling(6,min_periods=2).max().shift(1).fillna(0).astype(bool))
 f["reclaim20"]=(f["close"]>f["high20_prev"])&(f["close_location"]>=0.55)
 f["reclaim48"]=(f["close"]>f["mid48_prev"])&(f["close_location"]>=0.55)
 f["exhaustion_reversal"]=f["tr"]&f["recent_down"]&f["green"]&f["flow_ok"]&f["peer_ok"]&f["reclaim48"]
 f["flush_reversal"]=f["tr"]&f["recent_down"]&f["recent_flush"]&f["green"]&f["flow_ok"]&f["peer_ok"]&f["rel_turn"]&f["reclaim48"]
 f["engulf_reversal"]=f["tr"]&f["recent_down"]&f["engulf"]&f["flow_ok"]&f["peer_ok"]
 f["cold_funding_reversal"]=f["tr"]&f["recent_down"]&f["funding_cold"]&f["engulf"]&f["flow_ok"]&f["peer_ok"]
 f["breakdown_reclaim"]=f["tr"]&(f["low"]<f["low20_prev"])&f["green"]&f["flow_ok"]&f["peer_ok"]&f["reclaim20"]
 return f
def positions(f,c,w):
 v=c.fillna(False).astype(bool).to_numpy();o=[]
 for a,b in _episodes(f):
  hit=np.flatnonzero(v[a:min(b,a+w-1)+1]);
  if len(hit):o.append(a+int(hit[0]))
 return o
def run(scope_days=1800):
 fs=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True);fs={s:prep(fs[s]) for s in SYMBOLS};end=min(f.index.max() for f in fs.values());start=end-pd.Timedelta(days=scope_days);split=start+(end-start)*.70
 mechs={"exhaustion_reversal":"recent downside impulse then green reclaim with flow/peer support","flush_reversal":"downside impulse plus OI flush then relative-strength-supported reclaim","engulf_reversal":"downside impulse followed by bullish engulfing and peer/flow support","cold_funding_reversal":"downside impulse with cold funding followed by bullish engulfing","breakdown_reclaim":"20-bar breakdown rejection with flow and peer support"};rows=[]
 for name in mechs:
  for w in W:
   poss={s:[p for p in positions(f,f[name],w) if start<=f.index[p]<=end] for s,f in fs.items()}
   for h in H:
    vs=[];ts=[];by={}
    for s,f in fs.items():
     p=_non_overlapping_positions(poss[s],h);v,t=_returns(f,p,h,BASE_COST_BPS);vs.append(v);ts.append(t);by[s]=st(v)
    v=np.concatenate(vs) if vs else np.empty(0);t=ts[0].append(ts[1:]) if ts else pd.DatetimeIndex([],tz="UTC")
    if len(t):o=np.argsort(t.to_numpy());v,t=v[o],t[o]
    tr=v[t<split] if len(v) else v;ho=v[t>=split] if len(v) else v;re=v[t>=end-pd.Timedelta(days=120)] if len(v) else v
    rows.append({"mechanism":name,"entry_window_bars":w,"horizon_bars":h,"full":st(v),"train":st(tr),"holdout":st(ho),"recent_120d":st(re),"stress":st(v-40 if len(v) else v),"by_symbol":by,"selection_score_train":float(tr.sum()) if len(tr) else -1e12})
 rank=sorted(rows,key=lambda r:(r["selection_score_train"],float(r["train"].get("pf") or -1e9)),reverse=True)
 return {"schema_version":"transition_long_exhaustion_reversal_screen_v1","report":"TRANSITION_LONG_EXHAUSTION_REVERSAL_SCREEN","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":"TRANSITION","side":"LONG_ONLY","scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat()},"selection_policy":"predeclared temporal reversal; train-only ranking; descriptive holdout/recent; no promotion","mechanisms":mechs,"rows":rows,"top_train":rank[:100],"top_full":sorted(rows,key=lambda r:r["full"]["net_bps"],reverse=True)[:100],"top_holdout":sorted(rows,key=lambda r:r["holdout"]["net_bps"],reverse=True)[:100],"report_hash":canonical_hash(rows)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--save",default="analysis/reports/transition_long_exhaustion_reversal_screen_1800d_20260902.json");a=p.parse_args();d=run(max(180,a.scope_days));o=Path(a.save);o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding="utf-8");print(f"Saved: {o} rows={len(d['rows'])}");
 for r in d["top_train"][:25]:print(r["mechanism"],f"w{r['entry_window_bars']}",f"h{r['horizon_bars']}","n",r["full"]["trades"],"full",round(r["full"]["net_bps"],1),"dd",round(r["full"]["max_dd_bps"],1),"train",round(r["train"]["net_bps"],1),"hold",round(r["holdout"]["net_bps"],1),"recent",round(r["recent_120d"]["net_bps"],1))
if __name__=="__main__":main()
