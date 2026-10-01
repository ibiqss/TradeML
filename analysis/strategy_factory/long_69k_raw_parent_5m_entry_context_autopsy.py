# -*- coding: utf-8 -*-
"""Causal 5m signal-close to N+5 entry context for frozen raw LONG trades."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from analysis.strategy_factory.long_69k_raw_parent_5m_tail_autopsy import METRIC_COLUMNS, _load

REPORTS=ROOT/"analysis/reports"
TRADES=REPORTS/"long_69k_raw_parent_trade_autopsy_20260831.csv"
REPORT=REPORTS/"long_69k_raw_parent_5m_entry_context_autopsy_20260901.json"
CSV=REPORTS/"long_69k_raw_parent_5m_entry_context_20260901.csv"

def _ret(a:float,b:float)->float|None:
 return float((a/b-1)*10000) if np.isfinite(a) and np.isfinite(b) and b else None

def _feature_row(trade:dict[str,Any],frame:pd.DataFrame,frames:dict[str,pd.DataFrame])->dict[str,Any]|None:
 signal=pd.Timestamp(trade["signal_time"]).tz_convert("UTC").tz_localize(None); start=signal+pd.Timedelta(hours=1)
 entry=pd.Timestamp(trade["entry_time"]).tz_convert("UTC").tz_localize(None); pre=frame.loc[(frame.index>=start)&(frame.index<entry)]
 if len(pre)!=48 or entry not in frame.index: return None
 signal_close=float(pre.close.iloc[0]); entry_open=float(frame.loc[entry,"open"]); low=float(pre.low.min()); high=float(pre.high.max())
 row={"trade_id":trade["trade_id"],"symbol":trade["symbol"],"signal_time":trade["signal_time"],"entry_time":trade["entry_time"],
      "source_net_bps":float(trade["source_net_bps"]),"outcome":trade["outcome"],"path_family":trade["path_family"],
      "signal_to_entry_bps":_ret(entry_open,signal_close),"pre_entry_pullback_bps":_ret(low,signal_close),
      "pre_entry_rally_bps":_ret(high,signal_close),"reclaim_from_low_bps":_ret(entry_open,low),"giveback_from_high_bps":_ret(entry_open,high)}
 for hours in (1,3,4):
  w=pre.loc[pre.index>=entry-pd.Timedelta(hours=hours)]; vol=pd.to_numeric(w.volume,errors="coerce"); delta=pd.to_numeric(w.delta_volume,errors="coerce")
  row[f"price_return_{hours}h_bps"]=_ret(float(w.close.iloc[-1]),float(w.open.iloc[0]))
  row[f"delta_ratio_{hours}h"]=float(delta.sum()/vol.sum()) if vol.sum() else None
  row[f"taker_buy_ratio_{hours}h"]=float(np.average(pd.to_numeric(w.taker_buy_ratio,errors="coerce").fillna(.5),weights=vol.clip(lower=0).fillna(0))) if vol.clip(lower=0).sum() else None
  for m in METRIC_COLUMNS:
   s=pd.to_numeric(w[m],errors="coerce").dropna(); row[f"{m}_{hours}h_last"]=float(s.iloc[-1]) if len(s) else None
   row[f"{m}_{hours}h_change"]=float(s.iloc[-1]/s.iloc[0]-1) if len(s)>1 and s.iloc[0] else None
 peer=[]
 for symbol,other in frames.items():
  if symbol==trade["symbol"]: continue
  w=other.loc[(other.index>=entry-pd.Timedelta(hours=3))&(other.index<entry)]
  if len(w)==36: peer.append(_ret(float(w.close.iloc[-1]),float(w.open.iloc[0])))
 row["peer_return_3h_bps"]=float(np.mean(peer)) if peer else None
 row["relative_strength_3h_bps"]=(row["price_return_3h_bps"]-row["peer_return_3h_bps"]) if peer else None
 return row

def _bin_summary(g:pd.DataFrame)->dict[str,Any]:
 x=g.source_net_bps.to_numpy(float); w=x[x>0]; l=x[x<0]
 return {"n":len(x),"net_bps":float(x.sum()),"avg_bps":float(x.mean()) if len(x) else None,"win_rate":float((x>0).mean()) if len(x) else None,
         "pf":float(w.sum()/abs(l.sum())) if len(l) else None,"gross_loss_bps":float(l.sum())}

def _quantile_economics(frame:pd.DataFrame)->dict[str,Any]:
 ignore={"trade_id","symbol","signal_time","entry_time","source_net_bps","outcome","path_family"}; features=[c for c in frame if c not in ignore]
 result={}
 for feature in features:
  train=pd.to_numeric(frame.iloc[:150][feature],errors="coerce").dropna()
  if len(train)<100: continue
  edges=[-np.inf,*[float(train.quantile(q)) for q in (.2,.4,.6,.8)],np.inf]
  if len(set(edges))<6: continue
  labels=["Q1","Q2","Q3","Q4","Q5"]; bins=pd.cut(pd.to_numeric(frame[feature],errors="coerce"),bins=edges,labels=labels,include_lowest=True)
  periods={}
  for name,part in (("train",frame.iloc[:150]),("tune",frame.iloc[150:200]),("lockbox",frame.iloc[200:250]),("full",frame)):
   period_bins=bins.loc[part.index]; periods[name]={label:_bin_summary(part.loc[period_bins==label]) for label in labels}
  train_avgs=[periods["train"][x]["avg_bps"] for x in labels]; tune_avgs=[periods["tune"][x]["avg_bps"] for x in labels]
  train_direction = np.sign(train_avgs[-1]-train_avgs[0]) if train_avgs[-1] is not None and train_avgs[0] is not None else 0
  tune_direction = np.sign(tune_avgs[-1]-tune_avgs[0]) if tune_avgs[-1] is not None and tune_avgs[0] is not None else 0
  result[feature]={"train_edges":edges[1:-1],"periods":periods,
                   "train_monotonic_up":all(a<=b for a,b in zip(train_avgs,train_avgs[1:])),"train_monotonic_down":all(a>=b for a,b in zip(train_avgs,train_avgs[1:])),
                   "tune_direction_agrees":bool(train_direction!=0 and tune_direction==train_direction)}
 return result

def run()->dict[str,Any]:
 t=pd.read_csv(TRADES).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True)
 if len(t)!=250 or not np.isclose(t.source_net_bps.sum(),69255.74988684537,atol=1e-6): raise RuntimeError("Frozen parent mismatch")
 start=pd.Timestamp(t.signal_time.min()).tz_convert("UTC").tz_localize(None); end=pd.Timestamp(t.entry_time.max()).tz_convert("UTC").tz_localize(None)+pd.Timedelta(hours=1)
 frames={s:_load(s,start,end) for s in ("BTC","ETH","SOL")}; rows=[]; missing=[]
 for trade in t.to_dict(orient="records"):
  row=_feature_row(trade,frames[trade["symbol"]],frames)
  if row is None: missing.append(trade["trade_id"])
  else: rows.append(row)
 out=pd.DataFrame(rows).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True); out.to_csv(CSV,index=False)
 economics=_quantile_economics(out)
 candidates=[]
 for feature,x in economics.items():
  p=x["periods"]
  train_range=max(v["avg_bps"] for v in p["train"].values())-min(v["avg_bps"] for v in p["train"].values())
  candidates.append({"feature":feature,"train_range_bps":train_range,"train_monotonic_up":x["train_monotonic_up"],"train_monotonic_down":x["train_monotonic_down"],"tune_direction_agrees":x["tune_direction_agrees"],
                     "train_q1":p["train"]["Q1"],"train_q5":p["train"]["Q5"],"tune_q1":p["tune"]["Q1"],"tune_q5":p["tune"]["Q5"],"lockbox_q1":p["lockbox"]["Q1"],"lockbox_q5":p["lockbox"]["Q5"]})
 candidates.sort(key=lambda x:(x["tune_direction_agrees"],x["train_range_bps"]),reverse=True)
 payload={"schema_version":"long_69k_raw_parent_5m_entry_context_autopsy_v1","research_only":True,"rows":len(out),"missing":missing,
          "quantile_economics":economics,"ranked_features":candidates,"decision":"DIAGNOSTIC_ONLY_ENTRY_RULE_SCREEN_NEXT"}
 REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8"); return payload

if __name__=="__main__":
 p=run(); print(json.dumps({"rows":p["rows"],"missing":len(p["missing"]),"top":p["ranked_features"][:15],"report":str(REPORT),"csv":str(CSV)},indent=2,ensure_ascii=False))
