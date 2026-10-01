# -*- coding: utf-8 -*-
"""Context-split SHORT ranker for SIDEWAYS_LOWVOL.

The canonical regime is intentionally left untouched.  This experiment gives
the mean-reversion and bearish-drift contexts separate causal rankers so a
single full-sample model cannot hide a recent mechanism change.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402


SCOPE_DAYS = 730
HORIZONS = (48, 96)
TARGET_BPS = 70_000.0
REGIME = "SIDEWAYS_LOWVOL"


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_sideways_context_subregime_h{horizon}_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _context_mask(frame: pd.DataFrame, regime: pd.Series, name: str) -> pd.Series:
    base = regime.eq(REGIME).fillna(False)
    rp = pd.to_numeric(frame["range_position48"], errors="coerce")
    shock = pd.to_numeric(frame["shock_ratio"], errors="coerce")
    rs = pd.to_numeric(frame["relative_strength_24"], errors="coerce")
    peer = pd.to_numeric(frame["peer_basket_return_24"], errors="coerce")
    z = pd.to_numeric(frame["z48"], errors="coerce")
    if name == "SIDEWAYS_FADE":
        return base & (rp >= 0.45) & (shock < 1.50) & (rs >= 0.0) & (peer >= 0.0)
    if name == "SIDEWAYS_BEAR_DRIFT":
        return base & (rp < 0.45) & (z < 0.0) & (peer < 0.0)
    raise ValueError(name)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, horizon))


def _select(frame: pd.DataFrame, x: pd.DataFrame, mask: pd.Series, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict[str, Any]]:
    y = _target(frame, horizon); train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna(); _, scores, _ = _train_model(x, y, train_mask); options=[]
    for q in QUANTILES:
        threshold=float(scores.loc[train_mask].quantile(q)); signal=mask&(scores>=threshold)&(frame.index>=start)&(frame.index<end); events=_events(frame,signal,horizon,start,split); vals=[]
        for ts in events:
            p=int(frame.index.get_loc(ts)); entry=float(frame["open"].iloc[p+1]); close=float(frame["close"].iloc[p+horizon]);
            if np.isfinite(entry) and entry>0 and np.isfinite(close): vals.append((entry-close)/entry*10000.0-20.0)
        options.append({"quantile":float(q),"threshold":threshold,"train_trades":len(vals),"train_net_bps":float(sum(vals))})
    eligible=[o for o in options if o["train_trades"]>=20]; choice=max(eligible or options,key=lambda o:o["train_net_bps"]); signal=mask&(scores>=choice["threshold"])&(frame.index>=start)&(frame.index<end); return signal.fillna(False).astype(bool),{"selected":choice,"options":options}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000) -> dict[str, Any]:
    raw=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); frames={s:_prep(raw[s],s) for s in SYMBOLS}; tables={s:classify_regimes(frames[s],timeframe="1h") for s in SYMBOLS}; start,split,end=_scope(frames,scope_days); snapshot=canonical_hash({s:{"rows":len(f),"start":f.index.min().isoformat(),"end":f.index.max().isoformat()} for s,f in frames.items()}); validations=[]; selected={}
    for context_name in ("SIDEWAYS_FADE","SIDEWAYS_BEAR_DRIFT"):
        selected[context_name]={}
        for horizon in HORIZONS:
            signals={}; choices={}; counts={}
            for s,f in frames.items():
                regime=tables[s]["regime_id"].reindex(f.index).fillna("UNKNOWN"); mask=_context_mask(f,regime,context_name); counts[s]=int(mask.loc[start:end].sum()); signals[s],choices[s]=_select(f,_features(f),mask,horizon=horizon,start=start,split=split,end=end)
            spec=ExperimentSpec(experiment_id=f"short_70k_sideways_context_subregime_{context_name}_{horizon}",candidate_id="SHORT_70K_SIDEWAYS_CONTEXT_SUBREGIME_RANKER",candidate_version="short_70k_sideways_context_subregime_ranker_v1",sleeve="regime_short_research",side="SHORT",timeframe="1h",regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(horizon),exit_spec=ExitSpec(f"fixed_{horizon}",horizon),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({"context":context_name,"definition":"SIDEWAYS_FADE: range_position>=0.45, shock<1.5, relative_strength>=0, peer>=0; SIDEWAYS_BEAR_DRIFT: range_position<0.45,z48<0,peer<0"}),recent_days=120,holdout_days=max(1,int(round(scope_days*.30))),random_runs=max(100,int(random_runs)),random_seed=20260901,base_latency_bars=0,latency_grid=(0,1,2,4)); result=evaluate_experiment(frames,signals,spec); result["mechanism_research"]={"family":"causal_context_subregime_ranker","regime":REGIME,"context":context_name,"horizon_bars":horizon,"definition":"causal context split before per-context ranker fit","context_counts":counts,"selected_by_symbol":choices,"target_net_return_bps":TARGET_BPS,"target_is_not_acceptance_gate":True}; validations.append(result); selected[context_name][str(horizon)]=choices
    return {"schema_version":"short_70k_sideways_context_subregime_ranker_v1","report":"SHORT_70K_SIDEWAYS_CONTEXT_SUBREGIME_RANKER","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"side_scope":"SHORT_ONLY","symbols":list(SYMBOLS),"scope":{"timeframe":"1h","scope_days":scope_days,"scope_start":start.isoformat(),"train_end":split.isoformat(),"scope_end":end.isoformat(),"regime":REGIME},"search_policy":{"contexts":["SIDEWAYS_FADE","SIDEWAYS_BEAR_DRIFT"],"horizons":list(HORIZONS),"selection":"train_only_per_context_per_symbol","target_bps":TARGET_BPS,"no_promotion":True},"selected_by_context":selected,"canonical_validation":validations,"target":{"net_return_bps":TARGET_BPS,"meaning":"research target, not acceptance gate"},"report_hash":canonical_hash({"selected":selected,"validation":[(v.get("status"),v.get("mechanism_research",{}).get("context"),v.get("mechanism_research",{}).get("horizon_bars")) for v in validations]})}


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days",type=int,default=SCOPE_DAYS); parser.add_argument("--random-runs",type=int,default=1000); parser.add_argument("--save",default="analysis/reports/short_70k_sideways_context_subregime_ranker_1h_730d_20260901.json"); args=parser.parse_args(); report=run(scope_days=max(180,int(args.scope_days)),random_runs=max(100,int(args.random_runs))); path=save_report(report,args.save); print(f"Saved: {path}"); [print(v['mechanism_research']['context'],v['mechanism_research']['horizon_bars'],v['pooled']['full']['trade_count'],round(float(v['pooled']['full']['net_return_bps']),1),round(float(v['pooled']['recent_120d']['net_return_bps']),1),round(float(v['pooled']['holdout']['net_return_bps']),1),v['status'],v.get('hard_failures')) for v in report['canonical_validation']]


if __name__=="__main__": main()
