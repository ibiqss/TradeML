# -*- coding: utf-8 -*-
"""Coin-aware H48 continuation permission screen for frozen raw LONG parent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
PATHS = REPORTS / "long_69k_raw_parent_hourly_paths_20260831.csv"
REPORT = REPORTS / "long_69k_raw_parent_h48_continuation_screen_20260831.json"
CSV = REPORTS / "long_69k_raw_parent_h48_continuation_screen_20260831.csv"

FEATURES = ("close_return_bps", "running_mfe_bps", "running_mae_bps", "bars_since_high",
            "flow_z48", "oi_pct_6", "oi_pct_24", "funding_z_48", "relative_strength_24",
            "peer_basket_return_24", "atr_rank_240", "compression_ratio96", "range_position48", "rvol20")
TARGETS = (60, 72, 84, 96)
QUANTILES = (0.33, 0.50, 0.67)


def _summary(s: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna().to_numpy(float); w=x[x>0]; l=x[x<0]
    eq=np.cumsum(x); peak=np.maximum.accumulate(np.r_[0.0,eq])
    return {"n":int(len(x)),"net_bps":float(x.sum()),"pf":float(w.sum()/abs(l.sum())) if len(l) else None,
            "dd_bps":float(np.max(peak[1:]-eq)) if len(x) else 0.0}


def _period(f: pd.DataFrame) -> dict[str, Any]:
    d=f.alt_bps-f.base_bps; fire=f.fired; win=f.outcome=="WIN"; loss=~win
    return {"base":_summary(f.base_bps),"alternative":_summary(f.alt_bps),"delta_bps":float(d.sum()),
            "extensions":int(fire.sum()),"winner_delta_bps":float(d.loc[win].sum()),"loser_delta_bps":float(d.loc[loss].sum())}


def _evaluate(f: pd.DataFrame) -> dict[str, Any]:
    f=f.sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True)
    folds=[_period(f.iloc[i]) for i in np.array_split(np.arange(len(f)),5)]
    return {"full":_period(f),"train":_period(f.iloc[:150]),"tune":_period(f.iloc[150:200]),
            "lockbox":_period(f.iloc[200:250]),"positive_folds":int(sum(x["delta_bps"]>0 for x in folds)),"folds":folds}


def run() -> dict[str, Any]:
    t=pd.read_csv(TRADES).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True)
    p=pd.read_csv(PATHS)
    for f in (t,p): f["trade_id"]=f["trade_id"].astype(str)
    if len(t)!=250 or not np.isclose(t.source_net_bps.sum(),69255.74988684537,atol=1e-6): raise RuntimeError("Frozen parent mismatch")
    snap=p.loc[p.bar_age==47,["trade_id",*FEATURES]]
    base=t.merge(snap,on="trade_id",how="left")
    base["global_index"]=np.arange(len(base))
    results=[]; ledgers=[]
    for symbol in ("BTC","ETH","SOL"):
        eligible=(base.symbol==symbol)&(base.holding_bars==48)
        train_eligible=base.loc[eligible&(base.global_index<150)]
        for target in TARGETS:
            target_col=f"h{target}_net_bps"
            for feature in FEATURES:
                values=pd.to_numeric(train_eligible[feature],errors="coerce").dropna()
                if len(values)<8: continue
                for q in QUANTILES:
                    threshold=float(values.quantile(q))
                    for direction in ("low","high"):
                        context=base[feature]<=threshold if direction=="low" else base[feature]>=threshold
                        fired=eligible&context.fillna(False)&base[target_col].notna()
                        ledger=base[["trade_id","symbol","signal_time","outcome","source_net_bps"]].rename(columns={"source_net_bps":"base_bps"})
                        ledger["fired"]=fired.to_numpy(); ledger["alt_bps"]=ledger.base_bps
                        ledger.loc[ledger.fired,"alt_bps"]=base.loc[fired,target_col].to_numpy()
                        name=f"{symbol}_h48_to_h{target}__{feature}_{direction}_q{int(q*100)}"
                        ledger.insert(0,"screen",name); metrics=_evaluate(ledger)
                        results.append({"name":name,"symbol":symbol,"target":target,"feature":feature,"direction":direction,
                                        "train_quantile":q,"threshold":threshold,"metrics":metrics})
                        ledgers.append(ledger)
    eligible_results=[x for x in results if x["metrics"]["train"]["delta_bps"]>0 and x["metrics"]["tune"]["delta_bps"]>0
                      and x["metrics"]["train"]["extensions"]>=3 and x["metrics"]["tune"]["extensions"]>=1]
    eligible_results.sort(key=lambda x:min(x["metrics"]["train"]["delta_bps"],x["metrics"]["tune"]["delta_bps"]),reverse=True)
    selected=eligible_results[0] if eligible_results else None
    lockbox_pass=bool(selected and selected["metrics"]["lockbox"]["delta_bps"]>0)
    payload={"schema_version":"long_69k_raw_parent_h48_continuation_screen_v1","research_only":True,
             "tested":len(results),"eligible_pre_lockbox":len(eligible_results),"selected_pre_lockbox":selected,
             "selected_lockbox_pass":lockbox_pass,
             "decision":"RAW_SCHEDULER_REPLAY_REQUIRED" if lockbox_pass else "NO_ROBUST_H48_CONTINUATION_GATE"}
    REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.concat(ledgers,ignore_index=True).to_csv(CSV,index=False)
    return payload


if __name__=="__main__":
    x=run(); s=x["selected_pre_lockbox"]
    print(json.dumps({"tested":x["tested"],"eligible":x["eligible_pre_lockbox"],"decision":x["decision"],
                      "selected":None if s is None else {"name":s["name"],"threshold":s["threshold"],"metrics":s["metrics"]}},indent=2,ensure_ascii=False))
