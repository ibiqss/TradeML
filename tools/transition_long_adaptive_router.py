# -*- coding: utf-8 -*-
"""Causal rolling mechanism router for TRANSITION LONG.

The family catalogue is fixed up front.  At each candidate signal the router
looks only at the same coin's prior transition events in a finite historical
window and chooses the strongest family (or top-k families).  This is a
research experiment, not a promotion path; every result is reported with a
separate holdout and recent window.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _hypotheses, _load_frames

SYMBOLS=("BTC","ETH","SOL")
REGIME="TRANSITION"
HORIZONS=(24,48,72,96,120,144)
LOOKBACK_DAYS=(90,180,360)
TOP_K=(1,2)
COST=20.0

def stats(values):
    a=np.asarray(values,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return {"trades":0,"net_bps":0.0,"avg_bps":None,"pf":None,"win_rate":None,"max_dd_bps":0.0}
    w=a[a>0]; l=a[a<0]; e=np.cumsum(a); dd=np.maximum.accumulate(e)-e
    return {"trades":int(len(a)),"net_bps":float(a.sum()),"avg_bps":float(a.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"win_rate":float((a>0).mean()),"max_dd_bps":float(dd.max())}

def prepare(frame):
    value=frame.copy(); table=frame.attrs["_contract_regime_table"]
    return value, table["regime_id"].eq(REGIME).fillna(False)

def event_arrays(frame, signal, mask, start, end, horizon):
    raw=np.flatnonzero((signal.fillna(False).astype(bool)&mask&frame.index.to_series().between(start,end)).to_numpy())
    selected=[]; last=-10**9
    for p in raw:
        if int(p)>=last+int(horizon) and int(p)+int(horizon)<len(frame): selected.append(int(p)); last=int(p)
    pos=np.asarray(selected,dtype=int)
    if not len(pos): return raw,pos,np.empty(0),pd.DatetimeIndex([],tz="UTC")
    op=frame["open"].to_numpy(dtype=float)[pos+1]; cp=frame["close"].to_numpy(dtype=float)[pos+int(horizon)]
    vals=(cp-op)/op*10000.0-COST
    return raw,pos,vals,frame.index[pos]

def _rolling_select(events_by_family, raw_by_family, frame, mask, start, end, horizon, lookback_days, top_k, min_events, score_mode):
    # Only evaluate timestamps at which at least one family is currently true.
    candidate_positions=sorted(set(int(p) for values in raw_by_family.values() for p in values if int(p)+horizon<len(frame) and start<=frame.index[int(p)]<=end))
    selected=[]; last=-10**9; lookback=pd.Timedelta(days=int(lookback_days))
    # Build sorted event arrays and raw membership sets for O(1) causal lookup.
    for p in candidate_positions:
        if p < last + horizon: continue
        now=frame.index[p]; lower=now-lookback
        ranked=[]
        for key, block in events_by_family.items():
            positions, values, times=block
            if not len(positions): continue
            hi=int(np.searchsorted(positions,p,side="left"));
            # Let DatetimeIndex perform the unit/timezone-aware search.  Some
            # parquet readers expose microsecond indexes while Timestamp.value
            # is nanoseconds; comparing their raw integers silently produced
            # empty lookback windows.
            lo=int(times.searchsorted(lower, side="left"))
            # searchsorted on timestamps is robust to irregular but sorted bars.
            prior_values=values[lo:hi]
            if len(prior_values)<int(min_events): continue
            score=float(prior_values.sum()) if score_mode=="net" else float(prior_values.mean())
            ranked.append((score,key,len(prior_values)))
        ranked.sort(key=lambda x:(-x[0],x[1])); chosen={row[1] for row in ranked[:max(1,int(top_k))]}
        active={key for key, positions in raw_by_family.items() if p in positions}
        if chosen & active:
            selected.append(p); last=p
    return np.asarray(selected,dtype=int)

def run(scope_days=730, min_events=5):
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
    end=min(pd.Timestamp(f.index.max()) for f in frames.values()); start=end-pd.Timedelta(days=scope_days); split=end-pd.Timedelta(days=round(scope_days*.30))
    hypotheses=[h for h in _hypotheses() if h.side=="LONG" and h.regime==REGIME]
    results=[]
    for horizon in HORIZONS:
        for lookback in LOOKBACK_DAYS:
            for top_k in TOP_K:
                for score_mode in ("net","avg"):
                    pooled_values=[]; pooled_times=[]; by_symbol={}; selected_by_symbol={}
                    for symbol, frame in frames.items():
                        value, mask=prepare(frame); raw_by_family={}; events_by_family={}
                        for h in hypotheses:
                            raw,pos,vals,times=event_arrays(value,h.signal_fn(value),mask,start,end,horizon)
                            raw_by_family[h.hypothesis_id]=set(int(x) for x in raw)
                            events_by_family[h.hypothesis_id]=(pos,vals,times)
                        chosen_pos=_rolling_select(events_by_family,raw_by_family,value,mask,start,end,horizon,lookback,top_k,min_events,score_mode)
                        if len(chosen_pos):
                            op=value["open"].to_numpy(dtype=float)[chosen_pos+1]; cp=value["close"].to_numpy(dtype=float)[chosen_pos+horizon]; vals=(cp-op)/op*10000.0-COST; times=value.index[chosen_pos]
                        else: vals=np.empty(0); times=pd.DatetimeIndex([],tz="UTC")
                        pooled_values.append(vals); pooled_times.append(times)
                        active_names=[]
                        for p in chosen_pos[:30]:
                            active=[h for h in hypotheses if int(p) in raw_by_family[h.hypothesis_id]]
                            active_names.append({"signal_time":value.index[int(p)].isoformat(),"families":[h.family for h in active]})
                        selected_by_symbol[symbol]={"events":int(len(chosen_pos)),"sample":active_names}
                        by_symbol[symbol]={"full":stats(vals),"train":stats(vals[times<split]) if len(vals) else stats(vals),"holdout":stats(vals[times>=split]) if len(vals) else stats(vals),"recent_120d":stats(vals[times>=end-pd.Timedelta(days=120)]) if len(vals) else stats(vals)}
                    values=np.concatenate(pooled_values) if pooled_values else np.empty(0); times=pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([],tz="UTC")
                    if len(times): order=np.argsort(times.to_numpy()); values,times=values[order],times[order]
                    train=values[times<split] if len(values) else values; hold=values[times>=split] if len(values) else values; recent=values[times>=end-pd.Timedelta(days=120)] if len(values) else values
                    results.append({"horizon_bars":horizon,"lookback_days":lookback,"top_k":top_k,"score_mode":score_mode,"full":stats(values),"train":stats(train),"holdout":stats(hold),"recent_120d":stats(recent),"stress":stats(values-20.0),"by_symbol":by_symbol,"selected_by_symbol":selected_by_symbol,"target_net_bps":70000.0,"target_is_not_acceptance_gate":True})
    return {"schema_version":"transition_long_adaptive_router_v1","report":"TRANSITION_LONG_ADAPTIVE_ROUTER","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"side_scope":"LONG_ONLY","symbols":list(SYMBOLS),"scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat(),"regime":REGIME},"hypotheses":[{"id":h.hypothesis_id,"family":h.family,"params":h.params} for h in hypotheses],"selection_policy":{"mode":"causal_rolling_train_per_symbol","lookback_days":list(LOOKBACK_DAYS),"top_k":list(TOP_K),"min_events":min_events,"score_modes":["net","avg"],"horizons":list(HORIZONS),"holdout_never_used":True},"results":results,"top_full":sorted(results,key=lambda x:x["full"]["net_bps"],reverse=True)[:60],"top_holdout":sorted(results,key=lambda x:x["holdout"]["net_bps"],reverse=True)[:60],"report_hash":canonical_hash(results)}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--min-events",type=int,default=5); p.add_argument("--save",default="analysis/reports/transition_long_adaptive_router_730d_20260902.json"); a=p.parse_args(); d=run(max(180,a.scope_days),max(1,a.min_events)); Path(a.save).parent.mkdir(parents=True,exist_ok=True); Path(a.save).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8"); print("Saved",a.save,"results",len(d["results"]));
    for x in d["top_full"][:30]: print(x["horizon_bars"],x["lookback_days"],x["top_k"],x["score_mode"],x["full"],"hold",x["holdout"],"recent",x["recent_120d"])
