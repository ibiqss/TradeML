# -*- coding: utf-8 -*-
"""Fixed-catalog long-horizon probe for phase-aware TRANSITION LONG rules."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from transition_long_phase_mechanism_search import _prepare, _catalog, _stats

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (144, 192, 288, 432)
COST = 20.0

def _eval(frame, signal, horizon, start, split, end):
    table = frame.attrs["_contract_regime_table"]
    mask = signal.fillna(False).astype(bool) & frame.index.to_series().between(start, end) & table["regime_id"].eq("TRANSITION")
    raw = np.flatnonzero(mask.to_numpy()); selected=[]; last=-10**9
    for p in raw:
        if int(p) >= last + horizon: selected.append(int(p)); last=int(p)
    p=np.asarray(selected,dtype=int); p=p[(p+1<len(frame))&(p+horizon<len(frame))]
    if not len(p): return {"full":_stats(np.empty(0)),"train":_stats(np.empty(0)),"holdout":_stats(np.empty(0)),"recent_120d":_stats(np.empty(0)),"eligible":0}
    op=frame["open"].to_numpy(dtype=float)[p+1]; cp=frame["close"].to_numpy(dtype=float)[p+horizon]; vals=(cp-op)/op*10000.0-COST; times=frame.index[p]
    return {"full":_stats(vals),"train":_stats(vals[times<split]),"holdout":_stats(vals[times>=split]),"recent_120d":_stats(vals[times>=end-pd.Timedelta(days=120)]),"eligible":int(len(p))}

def run(scope_days=730):
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
    for s in SYMBOLS: frames[s]=_prepare(frames[s])
    end=min(pd.Timestamp(f.index.max()) for f in frames.values()); start=end-pd.Timedelta(days=scope_days); split=end-pd.Timedelta(days=round(scope_days*.30))
    catalogs={s:_catalog(frames[s]) for s in SYMBOLS}; rows=[]
    for name in sorted(set.intersection(*(set(catalogs[s]) for s in SYMBOLS))):
        for h in HORIZONS:
            blocks={s:_eval(frames[s],catalogs[s][name][1],h,start,split,end) for s in SYMBOLS}
            rows.append({"rule":name,"description":catalogs["BTC"][name][0],"horizon_bars":h,"full":{"trades":sum(x["full"]["trades"] for x in blocks.values()),"net_bps":sum(x["full"]["net_bps"] for x in blocks.values())},"train":{"trades":sum(x["train"]["trades"] for x in blocks.values()),"net_bps":sum(x["train"]["net_bps"] for x in blocks.values())},"holdout":{"trades":sum(x["holdout"]["trades"] for x in blocks.values()),"net_bps":sum(x["holdout"]["net_bps"] for x in blocks.values())},"recent_120d":{"trades":sum(x["recent_120d"]["trades"] for x in blocks.values()),"net_bps":sum(x["recent_120d"]["net_bps"] for x in blocks.values())},"by_symbol":blocks})
    return {"schema_version":"transition_long_long_horizon_probe_v1","report":"TRANSITION_LONG_LONG_HORIZON_PROBE","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"symbols":list(SYMBOLS),"scope":{"scope_days":scope_days,"start":start.isoformat(),"train_end":split.isoformat(),"end":end.isoformat(),"regime":"TRANSITION"},"horizons":list(HORIZONS),"rows":rows,"top_full":sorted(rows,key=lambda x:x["full"]["net_bps"],reverse=True)[:80],"top_holdout":sorted(rows,key=lambda x:x["holdout"]["net_bps"],reverse=True)[:80],"report_hash":canonical_hash(rows)}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--save",default="analysis/reports/transition_long_long_horizon_probe_730d_20260902.json"); a=p.parse_args(); d=run(max(180,a.scope_days)); Path(a.save).parent.mkdir(parents=True,exist_ok=True); Path(a.save).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8"); print("Saved",a.save,"rows",len(d["rows"]));
    for x in d["top_full"][:30]: print(x["rule"],x["horizon_bars"],x["full"]["trades"],round(x["full"]["net_bps"],1),round(x["train"]["net_bps"],1),round(x["holdout"]["net_bps"],1),round(x["recent_120d"]["net_bps"],1))
