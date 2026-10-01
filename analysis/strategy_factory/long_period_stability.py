# -*- coding: utf-8 -*-
"""Exact multi-window stability check for the selected low-loss LONG rule."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _mask_from_config, _profile, _scope_frames
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report

BASE_INDEX = 288
RULE = {"name": "r48_0.03_r72_0.03_r96_0.06_rng_0.90", "return48_max": .03, "return72_max": .03, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}


def _loss(result: dict) -> dict:
    x = np.asarray([float(r.get("net_return_bps", np.nan)) for r in result.get("trades", [])], float); x = x[np.isfinite(x)]; n=x[x<0]; full=result.get("pooled",{}).get("full",{}); loss=float(-n.sum()) if len(n) else 0.; bottom=float(-np.sort(n)[:10].sum()) if len(n)>=10 else loss
    return {"trade_count":int(len(x)),"loser_count":int(len(n)),"net_return_bps":full.get("net_return_bps"),"pf":full.get("pf"),"max_dd_bps":full.get("max_dd_bps"),"loss_bps_abs":loss,"worst_loser_bps":float(n.min()) if len(n) else None,"bottom10_loss_bps_abs":bottom,"net_to_loss_ratio":float(full.get("net_return_bps",0)/loss) if loss else None}


def run(*, periods=(180, 365, 540, 730), random_runs=100) -> dict:
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); scope_end=min(x.index.max() for x in frames.values()); config=_candidate_configs()[BASE_INDEX]; snapshot=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for days in periods:
        start=scope_end-pd.Timedelta(days=int(days)); _scope_frames(frames,start); signals={}
        for s,frame in frames.items():
            sig=_temporal_mask(frame,_mask_from_config(frame,config),RULE); sig.loc[sig.index<start]=False; signals[s]=sig
        spec=ExperimentSpec(experiment_id=f"long_period_stability_{days}d",candidate_id="LONG_PERIOD_STABILITY",candidate_version="long_period_stability_v1",sleeve="regime_long_research",side="LONG",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec("fixed_48",HORIZON_BARS),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=min(219,max(30,int(days*.3))),random_runs=max(100,int(random_runs)))
        result=evaluate_experiment(frames,signals,spec); results.append({"period_days":int(days),"scope_start":start.isoformat(),"scope_end":scope_end.isoformat(),"metrics":_loss(result),"pooled":result.get("pooled"),"recent_120d":result.get("pooled",{}).get("recent_120d"),"holdout":result.get("pooled",{}).get("holdout"),"stress":result.get("pooled",{}).get("stress"),"walk_forward":result.get("walk_forward"),"monte_carlo":result.get("monte_carlo"),"hard_failures":result.get("hard_failures"),"status":result.get("status")})
    return {"schema_version":"long_period_stability_v1","report":"LONG_PERIOD_STABILITY","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"candidate":{"base_config_index":BASE_INDEX,"base_config":config,"temporal_rule":RULE,"profile":"closed_candle_next_open_10x_long_alpha_grid_lat4_v1"},"periods":results,"report_hash":canonical_hash({"periods":results,"scope_end":scope_end.isoformat()})}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--random-runs",type=int,default=100); p.add_argument("--save",default="analysis/reports/long_period_stability_20260828.json"); a=p.parse_args(); d=run(random_runs=max(100,a.random_runs)); save_report(d,a.save)
    for x in d["periods"]: print(x["period_days"],x["metrics"],"wf=",x["walk_forward"],"mc=",x["monte_carlo"],"hard=",x["hard_failures"])
    print("Saved:",a.save)


if __name__=="__main__": main()
