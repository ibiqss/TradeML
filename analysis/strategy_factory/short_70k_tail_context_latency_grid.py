# -*- coding: utf-8 -*-
"""Execution-latency grid for the closest tail-context SHORT candidate."""
from __future__ import annotations
import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import GATE_CATALOG, _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL"); REGIMES = SHORT_ACTIVE_REGIMES; HORIZON = 96; SCOPE_DAYS = 730
SOURCE = "analysis/reports/short_70k_tail_context_ranker_1h_730d_20260901.json"

def _signal(frame: pd.DataFrame, features: pd.DataFrame, scores: pd.Series, regime_mask: pd.Series, choice: dict) -> pd.Series:
    out = regime_mask & (scores >= float(choice["score_threshold"]))
    column = choice.get("gate_column")
    if column:
        vals = pd.to_numeric(features[column], errors="coerce"); threshold = float(choice["gate_threshold"])
        out &= (vals >= threshold if choice.get("gate_direction") == "ge" else vals <= threshold).fillna(False)
    return out.fillna(False)

def run(*, latencies=(0,1,2,4), random_runs=100):
    doc = json.loads(Path(SOURCE).read_text(encoding="utf-8")); raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, SCOPE_DAYS)
    models = {}
    for regime in REGIMES:
        picks_block = doc.get("selected_by_regime", {}).get(regime, {}).get(str(HORIZON), {})
        picks = picks_block.get("choices", {}) if isinstance(picks_block, dict) else {}
        if not picks: continue
        for symbol, frame in frames.items():
            x = _features(frame); y = _target(frame, HORIZON); mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); train = mask & (frame.index >= start) & (frame.index < split) & y.notna()
            _, scores, _ = _train_model(x, y, train); choice = picks[symbol]; models[(regime, symbol)] = (x, scores, mask, choice)
    results=[]
    for regime in REGIMES:
        if any((regime,s) not in models for s in SYMBOLS): continue
        for latency in latencies:
            signals={s: (_signal(frames[s], models[(regime,s)][0], models[(regime,s)][1], models[(regime,s)][2], models[(regime,s)][3]) & (frames[s].index >= start) & (frames[s].index < end)).fillna(False) for s in SYMBOLS}
            base = _profile(HORIZON); profile = replace(base, profile_id=f"{base.profile_id}_lat{int(latency)}", entry_latency_bars=int(latency))
            spec=ExperimentSpec(experiment_id=f"short_70k_tail_context_latency_{regime}_{latency}",candidate_id="SHORT_70K_TAIL_CONTEXT_LATENCY_GRID",candidate_version="short_70k_tail_context_latency_grid_v1",sleeve="regime_short_research",side="SHORT",timeframe="1h",regime_id=regime,symbols=SYMBOLS,execution_profile=profile,exit_spec=ExitSpec(f"fixed_{HORIZON}",HORIZON),data_snapshot_id=canonical_hash({s:{"rows":len(f),"start":f.index.min().isoformat(),"end":f.index.max().isoformat()} for s,f in frames.items()}),context_snapshot_id=canonical_hash({"source":SOURCE,"latency":latency}),recent_days=120,holdout_days=219,random_runs=max(10,int(random_runs)),random_seed=20260901,base_latency_bars=int(latency),latency_grid=tuple(int(x) for x in latencies))
            result=evaluate_experiment(frames,signals,spec); result["mechanism_research"]={"family":"causal_ml_ranker_joint_tail_context_stability_latency","regime":regime,"horizon_bars":HORIZON,"entry_latency_bars":int(latency),"source_report":SOURCE,"selection":"tail_context_choice_frozen; latency_only_grid","target_net_return_bps":70000.0,"target_is_not_acceptance_gate":True}; results.append(result)
    return {"schema_version":"short_70k_tail_context_latency_grid_v1","report":"SHORT_70K_TAIL_CONTEXT_LATENCY_GRID","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"side_scope":"SHORT_ONLY","symbols":list(SYMBOLS),"scope":{"timeframe":"1h","scope_days":SCOPE_DAYS,"scope_start":start.isoformat(),"train_end":split.isoformat(),"scope_end":end.isoformat(),"regimes":list(REGIMES)},"source_report":SOURCE,"search_policy":{"horizon":HORIZON,"latencies":list(latencies),"entry_only":True,"no_promotion":True},"canonical_validation":results,"target":{"net_return_bps_per_regime":70000.0,"meaning":"research target, not an acceptance gate"},"report_hash":canonical_hash({"source":SOURCE,"results":[(r.get("status"),r.get("mechanism_research",{}).get("regime"),r.get("mechanism_research",{}).get("entry_latency_bars")) for r in results]})}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--latencies",default="0,1,2,4"); p.add_argument("--random-runs",type=int,default=100); p.add_argument("--save",default="analysis/reports/short_70k_tail_context_latency_grid_1h_730d_20260901.json"); a=p.parse_args(); report=run(latencies=tuple(int(x) for x in a.latencies.split(',') if x.strip()),random_runs=max(10,a.random_runs)); path=save_report(report,a.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for r in report["canonical_validation"]:
        m=r["mechanism_research"]; p=r["pooled"]; print(m["regime"],m["entry_latency_bars"],"n",p["full"]["trade_count"],"full",round(p["full"]["net_return_bps"],1),"recent",round(p["recent_120d"]["net_return_bps"],1),"hold",round(p["holdout"]["net_return_bps"],1),"mc",r.get("monte_carlo",{}).get("p05_final_bps"),"status",r["status"],"fails",r.get("hard_failures"))
if __name__ == "__main__": main()
