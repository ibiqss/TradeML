# -*- coding: utf-8 -*-
"""Causal signal-time gates for the low-loss LONG candidate.

The gate family is deliberately tiny and pre-registered from the descriptive
winner/loser audit.  It tests whether funding/flow/volatility context removes
the expensive loser path without using any future trade outcome.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _features, _mask_from_config, _profile, _scope_frames
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report

BASE_INDEX = 288
BASE_RULE = {"name": "r48_0.03_r72_0.03_r96_0.06_rng_0.90", "return48_max": .03, "return72_max": .03, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}


def _gates() -> list[dict]:
    gates = [{"name": "none"}]
    for x in (-.20, 0.0, .10, .20, .30, .50): gates.append({"name": f"funding_z_ge_{x:+.2f}", "funding_z_min": x})
    for x in (.50, .75, 1.0): gates.append({"name": f"flow_z_ge_{x:.2f}", "flow_z_min": x})
    for x in (.25, .30, .35, .40): gates.append({"name": f"atr_rank_le_{x:.2f}", "atr_rank_max": x})
    # Two context combinations are included because the individual signals
    # have different failure modes and may complement one another.
    gates.extend([
        {"name": "funding_ge_0_flow_ge_0.5", "funding_z_min": 0.0, "flow_z_min": .5},
        {"name": "funding_ge_0.2_atr_le_0.4", "funding_z_min": .2, "atr_rank_max": .4},
        {"name": "funding_ge_0_flow_ge_0.5_atr_le_0.4", "funding_z_min": 0.0, "flow_z_min": .5, "atr_rank_max": .4},
    ])
    return gates


def _gate_mask(frame: pd.DataFrame, gate: dict) -> pd.Series:
    feats = _features(frame); out = pd.Series(True, index=frame.index)
    if gate.get("funding_z_min") is not None: out &= feats["funding_z"] >= float(gate["funding_z_min"])
    if gate.get("flow_z_min") is not None: out &= feats["flow_z"] >= float(gate["flow_z_min"])
    if gate.get("atr_rank_max") is not None: out &= feats["atr_rank"] <= float(gate["atr_rank_max"])
    return out.fillna(False)


def _loss_metrics(result: dict) -> dict:
    vals = np.asarray([float(x.get("net_return_bps", np.nan)) for x in result.get("trades", [])], float); vals = vals[np.isfinite(vals)]; neg = vals[vals < 0]
    loss = float(-neg.sum()) if len(neg) else 0.0; bottom = float(-np.sort(neg)[:10].sum()) if len(neg) >= 10 else loss
    full = result.get("pooled", {}).get("full", {})
    return {"trade_count": int(len(vals)), "loser_count": int(len(neg)), "loss_bps_abs": loss, "worst_loser_bps": float(neg.min()) if len(neg) else None, "bottom10_loss_bps_abs": bottom, "bottom10_loss_share": float(bottom / loss) if loss else None, "net_to_loss_ratio": float(full.get("net_return_bps", 0.0) / loss) if loss else None, "net_return_bps": full.get("net_return_bps"), "pf": full.get("pf"), "max_dd_bps": full.get("max_dd_bps")}


def run(*, random_runs: int = 30, scope_days: int = 730) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); scope_end = min(x.index.max() for x in frames.values()); scope_start = scope_end - pd.Timedelta(days=scope_days); _scope_frames(frames, scope_start); config = _candidate_configs()[BASE_INDEX]; snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for rank, gate in enumerate(_gates(), 1):
        signals={}
        for s, frame in frames.items():
            signals[s] = (_temporal_mask(frame, _mask_from_config(frame, config), BASE_RULE) & _gate_mask(frame, gate)); signals[s].loc[signals[s].index < scope_start] = False
        spec=ExperimentSpec(experiment_id=f"long_loss_gate_{rank:02d}_730d",candidate_id="LONG_LOSS_GATE",candidate_version="long_loss_gate_research_v1",sleeve="regime_long_research",side="LONG",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec("fixed_48",HORIZON_BARS),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=219,random_runs=max(10,int(random_runs)))
        result=evaluate_experiment(frames,signals,spec); result["loss_gate"]={"gate":gate,"metrics":_loss_metrics(result),"research_only":True}; results.append(result)
    return {"schema_version":"long_loss_gate_research_v1","report":"LONG_LOSS_GATE_RESEARCH","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"scope":{"scope_days":scope_days,"scope_start":scope_start.isoformat(),"scope_end":scope_end.isoformat()},"base_config_index":BASE_INDEX,"base_config":config,"base_temporal_rule":BASE_RULE,"results":results,"report_hash":canonical_hash({"results":results,"scope_end":scope_end.isoformat()})}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--random-runs",type=int,default=30); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--save",default="analysis/reports/long_loss_gate_research_730d_20260828.json"); a=p.parse_args(); d=run(random_runs=max(10,a.random_runs),scope_days=max(180,a.scope_days)); save_report(d,a.save)
    for r in d["results"]:
        m=r["loss_gate"]["metrics"]; print(r["loss_gate"]["gate"]["name"],"net=",round(m["net_return_bps"],1) if m["net_return_bps"] is not None else None,"pf=",round(m["pf"],3) if m["pf"] is not None else None,"dd=",round(m["max_dd_bps"],1) if m["max_dd_bps"] is not None else None,"loss=",round(m["loss_bps_abs"],1),"ratio=",round(m["net_to_loss_ratio"],3) if m["net_to_loss_ratio"] is not None else None,"hard=",r.get("hard_failures"))
    print("Saved:",a.save)


if __name__=="__main__": main()
