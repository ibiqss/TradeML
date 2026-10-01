# -*- coding: utf-8 -*-
"""Five-minute pullback entry screen on the frozen 69k LONG parent."""

from __future__ import annotations

import json,sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.strategy_factory.long_69k_raw_parent_5m_tail_autopsy import _load

REPORTS=ROOT/"analysis/reports"; TRADES=REPORTS/"long_69k_raw_parent_trade_autopsy_20260831.csv"
REPORT=REPORTS/"long_69k_raw_parent_5m_pullback_entry_screen_20260901.json"; CSV=REPORTS/"long_69k_raw_parent_5m_pullback_entry_screen_20260901.csv"
PULLBACKS=(25,50,75,100); WAITS=(3,6,12); FALLBACKS=("MARKET","SKIP"); COST=20.0

def _summary(s:pd.Series)->dict[str,Any]:
 x=pd.to_numeric(s,errors="coerce").dropna().to_numpy(float); w=x[x>0]; l=x[x<0]; eq=np.cumsum(x); peak=np.maximum.accumulate(np.r_[0.0,eq])
 return {"n":len(x),"net_bps":float(x.sum()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"dd_bps":float(np.max(peak[1:]-eq)) if len(x) else 0.0,"worst_bps":float(x.min()) if len(x) else None}
def _period(f:pd.DataFrame)->dict[str,Any]:
 d=f.alt_bps-f.base_bps; win=f.outcome=="WIN"; loss=~win
 return {"base":_summary(f.base_bps),"alternative":_summary(f.alt_bps),"delta_bps":float(d.sum()),"limit_fills":int(f.limit_filled.sum()),"fallbacks":int(f.fallback_used.sum()),"skips":int(f.skipped.sum()),
         "winner_delta_bps":float(d.loc[win].sum()),"loser_delta_bps":float(d.loc[loss].sum())}
def _eval(f:pd.DataFrame)->dict[str,Any]:
 f=f.sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True); folds=[_period(f.iloc[i]) for i in np.array_split(np.arange(len(f)),5)]
 return {"full":_period(f),"train":_period(f.iloc[:150]),"tune":_period(f.iloc[150:200]),"lockbox":_period(f.iloc[200:250]),"positive_delta_folds":sum(x["delta_bps"]>0 for x in folds),"folds":folds,"by_symbol":{s:_period(g) for s,g in f.groupby("symbol",sort=True)}}

def run()->dict[str,Any]:
 t=pd.read_csv(TRADES).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True)
 if len(t)!=250 or not np.isclose(t.source_net_bps.sum(),69255.74988684537,atol=1e-6): raise RuntimeError("Frozen parent mismatch")
 start=pd.Timestamp(t.entry_time.min()).tz_convert("UTC").tz_localize(None); end=pd.Timestamp(t.exit_time.max()).tz_convert("UTC").tz_localize(None)
 frames={s:_load(s,start,end) for s in ("BTC","ETH","SOL")}; results=[]; ledgers=[]
 for pullback in PULLBACKS:
  for wait in WAITS:
   for fallback in FALLBACKS:
    rows=[]
    for trade in t.to_dict(orient="records"):
     frame=frames[trade["symbol"]]; entry_time=pd.Timestamp(trade["entry_time"]).tz_convert("UTC").tz_localize(None); deadline=entry_time+pd.Timedelta(hours=wait)
     window=frame.loc[(frame.index>=entry_time)&(frame.index<deadline)]; old_entry=float(trade["entry_price"]); target=old_entry*(1-pullback/10000.0)
     touched=window.loc[pd.to_numeric(window.low,errors="coerce")<=target]
     implied_exit=old_entry*(1+(float(trade["source_net_bps"])+COST)/10000.0)
     if len(touched): new_entry=target; fill_time=touched.index[0]; limit=True; fb=False; skip=False
     elif fallback=="MARKET" and deadline in frame.index: new_entry=float(frame.loc[deadline,"open"]); fill_time=deadline; limit=False; fb=True; skip=False
     else: new_entry=None; fill_time=None; limit=False; fb=False; skip=True
     alt=0.0 if skip else (implied_exit/float(new_entry)-1)*10000.0-COST
     rows.append({"screen":f"pb{pullback}_wait{wait}h_{fallback.lower()}","trade_id":trade["trade_id"],"symbol":trade["symbol"],"signal_time":trade["signal_time"],"outcome":trade["outcome"],
                  "base_bps":float(trade["source_net_bps"]),"alt_bps":alt,"old_entry":old_entry,"new_entry":new_entry,"fill_time":None if fill_time is None else fill_time.isoformat(),
                  "limit_filled":limit,"fallback_used":fb,"skipped":skip})
    ledger=pd.DataFrame(rows); metrics=_eval(ledger); results.append({"name":ledger.screen.iloc[0],"pullback_bps":pullback,"wait_hours":wait,"fallback":fallback,"metrics":metrics}); ledgers.append(ledger)
 eligible=[x for x in results if x["metrics"]["train"]["delta_bps"]>0 and x["metrics"]["tune"]["delta_bps"]>0]
 eligible.sort(key=lambda x:min(x["metrics"]["train"]["delta_bps"],x["metrics"]["tune"]["delta_bps"]),reverse=True); selected=eligible[0] if eligible else None; lock=bool(selected and selected["metrics"]["lockbox"]["delta_bps"]>0)
 payload={"schema_version":"long_69k_raw_parent_5m_pullback_entry_screen_v1","research_only":True,"contract":{"comparison_exit_price":"same source-implied exit price","limit_fill":"first 5m low touch","fallback":"deadline 5m open or skip","paired_only":True},
          "results":results,"selected_pre_lockbox":selected,"selected_lockbox_pass":lock,"decision":"RAW_SCHEDULER_REPLAY_REQUIRED" if lock else "NO_ROBUST_PULLBACK_ENTRY"}
 REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False,default=str),encoding="utf-8"); pd.concat(ledgers,ignore_index=True).to_csv(CSV,index=False); return payload

if __name__=="__main__":
 p=run(); print(json.dumps({"decision":p["decision"],"selected":p["selected_pre_lockbox"],"summary":[{"name":x["name"],"train":x["metrics"]["train"]["delta_bps"],"tune":x["metrics"]["tune"]["delta_bps"],"lockbox":x["metrics"]["lockbox"]["delta_bps"],"full":x["metrics"]["full"]["delta_bps"],"pf":x["metrics"]["full"]["alternative"]["pf"],"dd":x["metrics"]["full"]["alternative"]["dd_bps"]} for x in p["results"]]},indent=2,ensure_ascii=False))
