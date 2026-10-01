# -*- coding: utf-8 -*-
"""OI/funding/flow context ablations on the best causal temporal LONG.

The entry mechanism and temporal caps are fixed; only signal-time context
direction is varied.  This answers whether the auxiliary data adds genuine
separation or merely reduces the trade sample.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _mask_from_config, _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402

REPORT_VERSION = "long_temporal_context_ablation_v1"
BASE_CONFIG = {"range_floor": .55, "ret_floor": 0.0, "ema_gate": True, "slope_floor": 0.0, "flow_floor": 0.0, "rvol_floor": 1.0, "peer_floor": 0.0, "candle": "mild_upper_failure", "vol": "expansion", "context": "none", "family": "relaxed_structure_vol"}
TEMPORAL = {"name": "r48_0.05_r72_0.05_r96_0.06_rng_0.90", "return48_max": .05, "return72_max": .05, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}


def _variants():
    return [
        ("none", []), ("oi6_negative", ["oi6_negative"]), ("oi24_negative", ["oi24_negative"]),
        ("funding_negative", ["funding_negative"]), ("flow_z_nonpositive", ["flow_z_nonpositive"]),
        ("oi6_negative_funding_negative", ["oi6_negative", "funding_negative"]),
        ("oi24_negative_funding_negative", ["oi24_negative", "funding_negative"]),
        ("oi6_negative_oi24_negative", ["oi6_negative", "oi24_negative"]),
        ("range80_none", ["range80"]), ("range80_oi6_negative", ["range80", "oi6_negative"]),
        ("range80_oi24_negative", ["range80", "oi24_negative"]), ("range80_funding_negative", ["range80", "funding_negative"]),
    ]


def _apply(frame: pd.DataFrame, signal: pd.Series, gates: list[str]) -> pd.Series:
    out = signal.copy().astype(bool)
    if "range80" in gates:
        out &= pd.to_numeric(frame["range_position48"], errors="coerce").shift(3) <= .80
    if "oi6_negative" in gates: out &= pd.to_numeric(frame["oi_pct_6"], errors="coerce") <= 0.0
    if "oi24_negative" in gates: out &= pd.to_numeric(frame["oi_pct_24"], errors="coerce") <= 0.0
    if "funding_negative" in gates: out &= pd.to_numeric(frame["funding_z_48"], errors="coerce") <= 0.0
    if "flow_z_nonpositive" in gates: out &= pd.to_numeric(frame["flow_z48"], errors="coerce") <= 0.0
    return out.fillna(False).astype(bool)


def run(*, scope_days=730, random_runs=40):
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); end=min(x.index.max() for x in frames.values()); start=end-pd.Timedelta(days=scope_days); _scope_frames(frames,start); snapshot=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS}); results=[]
    for idx,(name,gates) in enumerate(_variants(),1):
        signals={}
        for s,f in frames.items():
            sig=_temporal_mask(f,_mask_from_config(f,BASE_CONFIG),TEMPORAL)
            sig=_apply(f,sig,gates); sig.loc[sig.index<start]=False; signals[s]=sig
        spec=ExperimentSpec(experiment_id=f"long_temporal_context_{idx:02d}_{scope_days}d",candidate_id="LONG_TEMPORAL_CONTEXT_ABLATION",candidate_version=REPORT_VERSION,sleeve="regime_long_research",side="LONG",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec("fixed_48",HORIZON_BARS),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({s:"all_context" for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=max(1,round(scope_days*.3)),random_runs=max(10,int(random_runs)))
        r=evaluate_experiment(frames,signals,spec); r["mechanism_research"]={"family":"temporal_context_ablation","base_config":BASE_CONFIG,"temporal_rule":TEMPORAL,"name":name,"gates":gates,"research_only":True}; results.append(r)
    return {"schema_version":REPORT_VERSION,"report":"LONG_TEMPORAL_CONTEXT_ABLATION","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"symbols":list(SYMBOLS),"scope":{"timeframe":"1h","scope_days":scope_days,"scope_start":start.isoformat(),"scope_end":end.isoformat()},"results":results,"report_hash":canonical_hash({"results":results,"scope_end":end.isoformat()})}


def main():
    p=argparse.ArgumentParser();p.add_argument("--scope-days",type=int,default=730);p.add_argument("--random-runs",type=int,default=40);p.add_argument("--save",default="analysis/reports/long_temporal_context_ablation_730d_20260828.json");a=p.parse_args();d=run(scope_days=max(180,a.scope_days),random_runs=max(10,a.random_runs));save_report(d,a.save)
    for r in d["results"]:
        m=r["mechanism_research"];f=r["pooled"]["full"];print(f"{m['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={r['pooled']['recent_120d']['net_return_bps']:.1f} hold={r['pooled']['holdout']['net_return_bps']:.1f} stress={r['pooled']['stress']['net_return_bps']:.1f} wf={r['walk_forward']['positive_windows']}/6 mc={r['monte_carlo']['p05_final_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__":main()
