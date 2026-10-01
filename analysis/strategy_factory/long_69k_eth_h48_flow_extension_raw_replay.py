# -*- coding: utf-8 -*-
"""Raw scheduler replay of the ETH H48 flow-conditioned extension trace.

The trace was discovered in a broad paired screen, so this module is a
validation/audit rather than an independent discovery test. It rebuilds all
263 raw events, changes the event outcome/exit time before the frozen rolling
loss scheduler runs, and reports threshold/horizon neighborhood stability,
stress, folds and contribution concentration.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, apply_window
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames
from analysis.strategy_factory.long_69k_parent_reconstruction import FROZEN_WINDOW


REPORT = ROOT / "analysis/reports/long_69k_eth_h48_flow_extension_raw_replay_20260831.json"
CSV = ROOT / "analysis/reports/long_69k_eth_h48_flow_extension_raw_replay_20260831.csv"
DISCOVERED_THRESHOLD = 0.29371594267772005
THRESHOLDS = (-0.10, 0.10, DISCOVERED_THRESHOLD, 0.50)
HORIZONS = (72, 84, 96)


def _trade_id(event: dict[str, Any]) -> str:
    return f"{str(event['symbol']).upper()}_sig{int(event['signal_index'])}_entry{int(event['entry_index'])}"


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    x = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    w=x[x>0]; l=x[x<0]; eq=np.cumsum(x); peak=np.maximum.accumulate(np.r_[0.0,eq])
    return {"trades":int(len(x)),"net_bps":float(x.sum()),"gross_win_bps":float(w.sum()),"gross_loss_bps":float(l.sum()),
            "pf":float(w.sum()/abs(l.sum())) if len(l) else None,"dd_bps":float(np.max(peak[1:]-eq)) if len(x) else 0.0,
            "worst_bps":float(x.min()) if len(x) else None}


def _folds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered=sorted(rows,key=lambda r:(str(r["signal_time"]),str(r["symbol"])))
    return [_summary(list(np.asarray(ordered,dtype=object)[idx])) for idx in np.array_split(np.arange(len(ordered)),5)]


def _extend(raw: list[dict[str, Any]], frame: pd.DataFrame, *, threshold: float, horizon: int, stress_extra: float) -> tuple[list[dict[str, Any]], list[str]]:
    result=[]; changed=[]
    for source in raw:
        event=copy.deepcopy(source)
        if str(event["symbol"]).upper()=="ETH" and int(event["bars_held"])==48:
            decision_index=int(event["entry_index"])+47
            target_index=int(event["entry_index"])+horizon-1
            if target_index < len(frame):
                flow=float(frame["flow_z48"].iloc[decision_index])
                if np.isfinite(flow) and flow <= threshold:
                    exit_price=float(frame["close"].iloc[target_index]); entry_price=float(event["entry_price"])
                    gross=(exit_price/entry_price-1.0)*10000.0
                    event.update({"exit_index":target_index,"exit_time":frame.index[target_index].isoformat(),"exit_price":exit_price,
                                  "gross_return_bps":gross,"net_return_bps":gross-20.0-stress_extra,
                                  "bars_held":horizon,"exit_spec":f"eth_h48_flow_le_{threshold:.8f}_extend_h{horizon}",
                                  "execution_profile_id":f"research_eth_h48_flow_extension_h{horizon}"})
                    changed.append(_trade_id(event))
        if stress_extra and _trade_id(event) not in changed:
            event["net_return_bps"]=float(event["net_return_bps"])-stress_extra
        result.append(event)
    return result, changed


def _contributions(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    b={_trade_id(x):float(x["net_return_bps"]) for x in baseline}; c={_trade_id(x):float(x["net_return_bps"]) for x in candidate}
    ids=sorted(set(b)|set(c)); rows=[]
    for key in ids:
        delta=c.get(key,0.0)-b.get(key,0.0)
        rows.append({"trade_id":key,"baseline_bps":b.get(key),"candidate_bps":c.get(key),"delta_bps":delta,
                     "baseline_present":key in b,"candidate_present":key in c})
    frame=pd.DataFrame(rows).sort_values("delta_bps",ascending=False)
    positive=frame.loc[frame.delta_bps>0,"delta_bps"]
    total_positive=float(positive.sum())
    return {"rows":rows,"top1_positive_share":float(positive.head(1).sum()/total_positive) if total_positive>0 else None,
            "top3_positive_share":float(positive.head(3).sum()/total_positive) if total_positive>0 else None,
            "positive_contribution_bps":total_positive,"negative_contribution_bps":float(frame.loc[frame.delta_bps<0,"delta_bps"].sum())}


def run() -> dict[str, Any]:
    raw,_=_build_events(COMBO_DEFAULT,EXTENSION_MIX)
    baseline,baseline_scheduler=apply_window(raw,FROZEN_WINDOW)
    frame=_load_frames(["ETH"],"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)["ETH"]
    results=[]; selected_ledger=None
    for horizon in HORIZONS:
        for threshold in THRESHOLDS:
            changed_raw,changed=_extend(raw,frame,threshold=threshold,horizon=horizon,stress_extra=0.0)
            accepted,scheduler=apply_window(changed_raw,FROZEN_WINDOW)
            stress_raw,_=_extend(raw,frame,threshold=threshold,horizon=horizon,stress_extra=30.0)
            stress_accepted,stress_scheduler=apply_window(stress_raw,FROZEN_WINDOW)
            summary=_summary(accepted); stress_summary=_summary(stress_accepted); folds=_folds(accepted)
            item={"horizon":horizon,"threshold":threshold,"raw_extended_events":len(changed),"summary":summary,
                  "delta_vs_core_bps":summary["net_bps"]-_summary(baseline)["net_bps"],"stress":stress_summary,
                  "folds":folds,"positive_folds":int(sum(x["net_bps"]>0 for x in folds)),
                  "scheduler":scheduler,"stress_scheduler":stress_scheduler}
            if horizon==84 and np.isclose(threshold,DISCOVERED_THRESHOLD):
                contribution=_contributions(baseline,accepted); item["contribution"]=contribution
                selected_ledger=pd.DataFrame(contribution.pop("rows")); item["contribution"]=contribution
            results.append(item)
    selected=next(x for x in results if x["horizon"]==84 and np.isclose(x["threshold"],DISCOVERED_THRESHOLD))
    threshold_neighbors=[x for x in results if x["horizon"]==84]
    horizon_neighbors=[x for x in results if np.isclose(x["threshold"],DISCOVERED_THRESHOLD)]
    stable_thresholds=sum(x["delta_vs_core_bps"]>0 for x in threshold_neighbors)
    stable_horizons=sum(x["delta_vs_core_bps"]>0 for x in horizon_neighbors)
    raw_pass = bool(
        selected["delta_vs_core_bps"] > 0
        and selected["summary"]["pf"] >= _summary(baseline)["pf"]
        and selected["summary"]["dd_bps"] <= _summary(baseline)["dd_bps"]
        and stable_thresholds >= 3
        and stable_horizons >= 2
    )
    payload={"schema_version":"long_69k_eth_h48_flow_extension_raw_replay_v1","research_only":True,
             "discovery_contamination":True,"baseline":_summary(baseline),"baseline_scheduler":baseline_scheduler,
             "results":results,"selected_trace":selected,
             "neighborhood":{"positive_thresholds_h84":stable_thresholds,"threshold_count":len(threshold_neighbors),
                             "positive_horizons_selected_threshold":stable_horizons,"horizon_count":len(horizon_neighbors)},
             "decision":{"status":"RAW_REPLAY_PASS_BUT_NEEDS_NEW_OOS" if raw_pass else "REJECTED_BY_RAW_SCHEDULER_REPLAY",
                         "reason":"The paired trace must improve raw-scheduled net without degrading PF/DD and must survive its threshold/horizon neighborhood; discovery lockbox is not independent."}}
    REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    if selected_ledger is not None: selected_ledger.to_csv(CSV,index=False)
    return payload


if __name__=="__main__":
    p=run(); s=p["selected_trace"]
    print(json.dumps({"baseline":p["baseline"],"selected":{"summary":s["summary"],"delta":s["delta_vs_core_bps"],
                      "stress":s["stress"],"extended":s["raw_extended_events"],"contribution":s.get("contribution")},
                      "neighborhood":p["neighborhood"],"decision":p["decision"]},indent=2,ensure_ascii=False))
