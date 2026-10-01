# -*- coding: utf-8 -*-
"""Preregistered 5m invalidation rules for the frozen 69k LONG parent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parents[2]; REPORTS=ROOT/"analysis/reports"
TRADES=REPORTS/"long_69k_raw_parent_trade_autopsy_20260831.csv"
CHECKPOINTS=REPORTS/"long_69k_raw_parent_5m_checkpoints_20260901.csv"
REPORT=REPORTS/"long_69k_raw_parent_5m_invalidation_screen_20260901.json"
CSV=REPORTS/"long_69k_raw_parent_5m_invalidation_screen_20260901.csv"

# Fixed in economic units (hours, sign and crowding), not fitted terminal labels.
RULES={
 "h48_age24_stale12h_sellflow":{"holding":48,"age":24,"stale":144,"delta":"delta_ratio_6h","crowding":None},
 "h48_age30_stale15h_sellflow":{"holding":48,"age":30,"stale":180,"delta":"delta_ratio_6h","crowding":None},
 "h48_age36_stale18h_sellflow":{"holding":48,"age":36,"stale":216,"delta":"delta_ratio_6h","crowding":None},
 "h48_age42_stale24h_sellflow":{"holding":48,"age":42,"stale":288,"delta":"delta_ratio_6h","crowding":None},
 "h48_age24_stale12h_sellflow_crowded":{"holding":48,"age":24,"stale":144,"delta":"delta_ratio_6h","crowding":2.0},
 "h48_age36_stale18h_sellflow_crowded":{"holding":48,"age":36,"stale":216,"delta":"delta_ratio_6h","crowding":2.0},
 "h96_age60_stale30h_sellflow":{"holding":96,"age":60,"stale":360,"delta":"delta_ratio_1h","crowding":None},
 "h96_age72_stale36h_sellflow":{"holding":96,"age":72,"stale":432,"delta":"delta_ratio_3h","crowding":None},
 "h96_age84_stale48h_sellflow":{"holding":96,"age":84,"stale":576,"delta":"delta_ratio_3h","crowding":None},
 "collapse_age24_mfe300_stale12h":{"holding":None,"age":24,"stale":144,"delta":"delta_ratio_6h","crowding":None,"min_mfe":300},
 "collapse_age36_mfe300_stale18h":{"holding":None,"age":36,"stale":216,"delta":"delta_ratio_6h","crowding":None,"min_mfe":300},
}

def _summary(s:pd.Series)->dict[str,Any]:
 x=pd.to_numeric(s,errors="coerce").dropna().to_numpy(float); w=x[x>0]; l=x[x<0]; eq=np.cumsum(x); peak=np.maximum.accumulate(np.r_[0.0,eq])
 return {"n":len(x),"net_bps":float(x.sum()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,"dd_bps":float(np.max(peak[1:]-eq)) if len(x) else 0.0,"worst_bps":float(x.min()) if len(x) else None}

def _period(f:pd.DataFrame)->dict[str,Any]:
 d=f.alt_bps-f.base_bps; win=f.outcome=="WIN"; loss=~win; fire=f.fired
 return {"base":_summary(f.base_bps),"alternative":_summary(f.alt_bps),"delta_bps":float(d.sum()),"triggers":int(fire.sum()),
         "source_winners_triggered":int((fire&win).sum()),"source_losers_triggered":int((fire&loss).sum()),
         "winner_sacrificed_bps":float(d.loc[win&(d<0)].sum()),"winner_improved_bps":float(d.loc[win&(d>0)].sum()),
         "loser_saved_bps":float(d.loc[loss&(d>0)].sum()),"loser_harmed_bps":float(d.loc[loss&(d<0)].sum())}

def _eval(f:pd.DataFrame)->dict[str,Any]:
 f=f.sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True); folds=[_period(f.iloc[i]) for i in np.array_split(np.arange(len(f)),5)]
 return {"full":_period(f),"train":_period(f.iloc[:150]),"tune":_period(f.iloc[150:200]),"lockbox":_period(f.iloc[200:250]),
         "positive_folds":sum(x["delta_bps"]>0 for x in folds),"folds":folds,"by_symbol":{s:_period(g) for s,g in f.groupby("symbol",sort=True)}}

def run()->dict[str,Any]:
 t=pd.read_csv(TRADES).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True); c=pd.read_csv(CHECKPOINTS)
 for f in (t,c): f.trade_id=f.trade_id.astype(str)
 if len(t)!=250 or not np.isclose(t.source_net_bps.sum(),69255.74988684537,atol=1e-6): raise RuntimeError("Frozen parent mismatch")
 results=[]; ledgers=[]
 for name,r in RULES.items():
  snap=c.loc[c.checkpoint_hour==r["age"]].copy()
  if r["holding"] is not None: snap=snap.loc[snap.source_holding_bars==r["holding"]]
  cond=(snap.close_return_bps<0)&(snap.bars_5m_since_high>=r["stale"])&(snap[r["delta"]]<0)
  if r.get("crowding") is not None: cond &= snap.count_long_short_ratio_1h_last>=r["crowding"]
  if r.get("min_mfe") is not None: cond &= snap.running_mfe_bps>=r["min_mfe"]
  hit=snap.loc[cond,["trade_id","checkpoint_hour","next_open_net_bps",r["delta"],"bars_5m_since_high","count_long_short_ratio_1h_last"]]
  ledger=t[["trade_id","symbol","signal_time","outcome","source_net_bps"]].rename(columns={"source_net_bps":"base_bps"}).merge(hit,on="trade_id",how="left")
  ledger["fired"]=ledger.checkpoint_hour.notna(); ledger["alt_bps"]=ledger.base_bps; ledger.loc[ledger.fired,"alt_bps"]=ledger.loc[ledger.fired,"next_open_net_bps"]
  ledger.insert(0,"rule",name); metrics=_eval(ledger); results.append({"name":name,"rule":r,"metrics":metrics}); ledgers.append(ledger)
 eligible=[x for x in results if x["metrics"]["train"]["delta_bps"]>0 and x["metrics"]["tune"]["delta_bps"]>0 and x["metrics"]["train"]["triggers"]>=2 and x["metrics"]["tune"]["triggers"]>=1]
 eligible.sort(key=lambda x:min(x["metrics"]["train"]["delta_bps"],x["metrics"]["tune"]["delta_bps"]),reverse=True); selected=eligible[0] if eligible else None
 lock=bool(selected and selected["metrics"]["lockbox"]["delta_bps"]>0)
 payload={"schema_version":"long_69k_raw_parent_5m_invalidation_screen_v1","research_only":True,"rules":RULES,"results":results,
          "selected_pre_lockbox":selected,"selected_lockbox_pass":lock,"decision":"RAW_SCHEDULER_REPLAY_REQUIRED" if lock else "NO_ROBUST_5M_INVALIDATION"}
 REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8"); pd.concat(ledgers,ignore_index=True).to_csv(CSV,index=False); return payload

if __name__=="__main__":
 p=run(); print(json.dumps({"decision":p["decision"],"selected":p["selected_pre_lockbox"],"results":[{"name":x["name"],"train":x["metrics"]["train"]["delta_bps"],"tune":x["metrics"]["tune"]["delta_bps"],"lockbox":x["metrics"]["lockbox"]["delta_bps"],"full":x["metrics"]["full"]["delta_bps"],"triggers":x["metrics"]["full"]["triggers"]} for x in p["results"]]},indent=2,ensure_ascii=False))
