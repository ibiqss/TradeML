# -*- coding: utf-8 -*-
"""Research-only screen of Transition onset/state mechanisms for LONG.

This screen treats a Transition as a regime change, not a bag of indicator
thresholds.  Each hypothesis has a temporal context (what preceded the
Transition) and a first acceptance/turn trigger.  It only writes a report.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from tools.transition_episode_long_search import SYMBOLS, _episodes, _load_frames, _prepare, _non_overlapping_positions  # noqa: E402
from analysis.pipeline_contracts import canonical_hash  # noqa: E402

REPORT_VERSION = "transition_long_onset_context_screen_v1"
BASE_COST = 20.0
HORIZONS = (24, 48, 72, 96, 120, 192, 288, 432, 576)
WINDOWS = (3, 6, 12, 24)

def stats(x):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if not len(x): return {"trades":0,"net_bps":0.0,"avg_bps":None,"pf":None,"max_dd_bps":0.0,"win_rate":None}
    w=x[x>0]; l=x[x<0]; eq=np.cumsum(x); dd=np.maximum.accumulate(eq)-eq
    return {"trades":int(len(x)),"net_bps":float(x.sum()),"avg_bps":float(x.mean()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"max_dd_bps":float(dd.max()),"win_rate":float((x>0).mean())}

def prep(frame):
    f=_prepare(frame)
    reg=f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index)
    f["regime"]=reg
    f["prev_regime"]=reg.shift(1)
    f["onset_age"] = f["transition_age"]
    f["prior_bear"]=(f["return24"].shift(1)<=-0.004)&(f["ema_gap"].shift(1)<=0.0)&(f["relative_strength_24"].shift(1)<=0.0)
    f["prior_shock"]=(f["prev_regime"].isin(["SIDEWAYS_SHOCK","HIGH_VOL_TREND"])) | (f["shock_ratio"].shift(1)>=1.5)
    f["peer_improving"]=(f["peer_basket_return_24"]>f["peer_basket_return_24"].shift(3))&(f["peer_basket_return_24"]>=-0.002)
    f["rel_improving"]=(f["relative_strength_24"]>f["relative_strength_24"].shift(3))
    f["flow_improving"]=(f["flow_delta"]>f["flow_delta"].rolling(12,min_periods=6).median())
    f["acceptance"]=(f["close"]>f["ema24"])&(f["close"].shift(1)<=f["ema24"].shift(1))&(f["close_location"]>=0.55)
    f["range_accept"]=(f["close"]>f["high20_prev"])&(f["close_location"]>=0.55)
    f["bull_bar"]=(f["close"]>f["open"])&(f["close"]>f["close"].shift(1))
    f["oi_ok"]=(f["oi_pct_6"]>=-0.01)
    f["expansion"]=(f["range_ratio"]>=1.0)&(f["rvol20"]>=0.8)
    f["transition"] = f["regime"].eq("TRANSITION")
    # Explicit temporal mechanisms; all features are known on the closed bar.
    f["bear_to_accept"] = f["transition"] & (f["onset_age"]<=12) & f["prior_bear"] & f["acceptance"] & f["peer_improving"] & f["rel_improving"] & f["bull_bar"]
    f["shock_to_accept"] = f["transition"] & (f["onset_age"]<=12) & f["prior_shock"] & f["acceptance"] & f["peer_improving"] & f["flow_improving"] & f["bull_bar"]
    f["rotation_accept"] = f["transition"] & (f["onset_age"]>=2) & (f["onset_age"]<=24) & f["peer_improving"] & f["rel_improving"] & f["acceptance"] & f["flow_improving"] & f["oi_ok"]
    f["range_expansion_turn"] = f["transition"] & (f["onset_age"]<=24) & f["prior_bear"] & f["range_accept"] & f["expansion"] & (f["flow_delta"]>=0.0) & f["oi_ok"]
    f["peer_lead_reclaim"] = f["transition"] & (f["onset_age"]<=24) & (f["peer_basket_return_24"]>0.004) & (f["relative_strength_24"]>0.0) & f["acceptance"] & f["bull_bar"]
    return f

def entry_positions(f, cond, window):
    v=cond.fillna(False).astype(bool).to_numpy(); out=[]
    for a,b in _episodes(f):
        stop=min(b,a+window-1); hit=np.flatnonzero(v[a:stop+1])
        if len(hit): out.append(a+int(hit[0]))
    return out

def returns(f,pos,h,cost=BASE_COST):
    p=[int(i) for i in pos if i+1<len(f) and i+h<len(f)]
    if not p:return np.empty(0),pd.DatetimeIndex([],tz="UTC")
    ix=np.asarray(p,dtype=int); op=f["open"].to_numpy()[ix+1]; cp=f["close"].to_numpy()[ix+h]
    return (cp-op)/op*10000-cost,f.index[ix]

def run(scope_days=1800):
    fs=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
    fs={s:prep(fs[s]) for s in SYMBOLS}; end=min(f.index.max() for f in fs.values()); start=end-pd.Timedelta(days=scope_days); split=start+(end-start)*0.70
    mechs={"bear_to_accept":"bearish context before Transition then peer/relative-supported EMA acceptance","shock_to_accept":"shock/high-vol context before Transition then flow-supported EMA acceptance","rotation_accept":"Transition laggard rotates with peer/relative/flow/OI confirmation before EMA acceptance","range_expansion_turn":"bearish Transition onset breaks prior range with expansion and sponsorship","peer_lead_reclaim":"peer leadership and positive relative strength arrive before target acceptance"}
    rows=[]
    for name,desc in mechs.items():
      for win in WINDOWS:
       poss={s:[p for p in entry_positions(f,f[name],win) if start<=f.index[p]<=end] for s,f in fs.items()}
       for h in HORIZONS:
        vals=[]; times=[]; by={}
        for s,f in fs.items():
          p=_non_overlapping_positions(poss[s],h); v,t=returns(f,p,h); vals.append(v); times.append(t); by[s]=stats(v)
        v=np.concatenate(vals) if vals else np.empty(0); t=times[0].append(times[1:]) if times else pd.DatetimeIndex([],tz="UTC")
        if len(t):o=np.argsort(t.to_numpy());v,t=v[o],t[o]
        train=v[t<split] if len(v) else v; hold=v[t>=split] if len(v) else v; recent=v[t>=end-pd.Timedelta(days=120)] if len(v) else v
        rows.append({"mechanism":name,"description":desc,"entry_window_bars":win,"horizon_bars":h,"full":stats(v),"train":stats(train),"holdout":stats(hold),"recent_120d":stats(recent),"stress":stats(v-40.0 if len(v) else v),"by_symbol":by,"selection_score_train":float(train.sum()) if len(train) else -1e12})
    ranked=sorted(rows,key=lambda r:(r["selection_score_train"],float(r["train"].get("pf") or -1e9)),reverse=True)
    return {"schema_version":REPORT_VERSION,"report":"TRANSITION_LONG_ONSET_CONTEXT_SCREEN","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"regime":"TRANSITION","side":"LONG_ONLY","symbols":list(SYMBOLS),"scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat()},"selection_policy":"predeclared temporal onset mechanisms; train-only ranking; descriptive holdout/recent; no promotion","grid":{"mechanisms":list(mechs),"windows":list(WINDOWS),"horizons":list(HORIZONS)},"top_train":ranked[:100],"top_full":sorted(rows,key=lambda r:r["full"]["net_bps"],reverse=True)[:100],"top_holdout":sorted(rows,key=lambda r:r["holdout"]["net_bps"],reverse=True)[:100],"rows":rows,"report_hash":canonical_hash(rows)}

def main():
 p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=1800);p.add_argument("--save",default="analysis/reports/transition_long_onset_context_screen_1800d_20260902.json");a=p.parse_args();d=run(max(180,a.scope_days));out=Path(a.save);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding="utf-8");print(f"Saved: {out} rows={len(d['rows'])}");
 for r in d["top_train"][:25]: print(r["mechanism"],f"w{r['entry_window_bars']}",f"h{r['horizon_bars']}","n",r["full"]["trades"],"full",round(r["full"]["net_bps"],1),"dd",round(r["full"]["max_dd_bps"],1),"train",round(r["train"]["net_bps"],1),"hold",round(r["holdout"]["net_bps"],1),"recent",round(r["recent_120d"]["net_bps"],1))
if __name__=="__main__":main()
