# -*- coding: utf-8 -*-
"""Mechanism test: SHORT only a supported upper-range failed auction.

This is a single, pre-declared causal hypothesis rather than a broad grid:
the ranker may be failing because it shorts a coin that is already weak or
because a shock is still expanding.  The gate therefore requires the signal
candle to be in the upper half of its prior 48-bar range, avoids a shock bar,
and requires non-negative coin/peer relative strength.  All score thresholds
remain train-only; this file is research-only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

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


REGIMES = ("SIDEWAYS_LOWVOL", "TRANSITION")
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
GATE = {"range_position48_min": 0.45, "shock_ratio_max_exclusive": 1.50, "relative_strength_24_min": 0.0, "peer_basket_return_24_min": 0.0}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_upper_auction_h{horizon}_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, horizon))


def _select(frame: pd.DataFrame, regime_mask: pd.Series, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict]:
    x = _features(frame); y = _target(frame, horizon); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna(); _, scores, _ = _train_model(x, y, train_mask)
    candidates = []
    for quantile in QUANTILES:
        threshold = float(scores.loc[train_mask].quantile(quantile)); gate = (pd.to_numeric(frame["range_position48"], errors="coerce") >= GATE["range_position48_min"]) & (pd.to_numeric(frame["shock_ratio"], errors="coerce") < GATE["shock_ratio_max_exclusive"]) & (pd.to_numeric(frame["relative_strength_24"], errors="coerce") >= GATE["relative_strength_24_min"]) & (pd.to_numeric(frame["peer_basket_return_24"], errors="coerce") >= GATE["peer_basket_return_24_min"]); signal = regime_mask & (scores >= threshold) & gate.fillna(False) & (frame.index >= start) & (frame.index < end); events = _events(frame, signal, horizon, start, split); vals=[]
        for ts in events:
            p=int(frame.index.get_loc(ts)); entry=float(frame["open"].iloc[p+1]); close=float(frame["close"].iloc[p+horizon]);
            if np.isfinite(entry) and entry>0 and np.isfinite(close): vals.append((entry-close)/entry*10000.0-20.0)
        candidates.append({"quantile":float(quantile),"threshold":threshold,"train_trades":len(vals),"train_net_bps":float(sum(vals))})
    eligible=[x for x in candidates if x["train_trades"]>=20]; choice=max(eligible or candidates,key=lambda x:x["train_net_bps"]); gate=(pd.to_numeric(frame["range_position48"],errors="coerce")>=GATE["range_position48_min"])&(pd.to_numeric(frame["shock_ratio"],errors="coerce")<GATE["shock_ratio_max_exclusive"])&(pd.to_numeric(frame["relative_strength_24"],errors="coerce")>=GATE["relative_strength_24_min"])&(pd.to_numeric(frame["peer_basket_return_24"],errors="coerce")>=GATE["peer_basket_return_24_min"]); signal=regime_mask&(scores>=choice["threshold"])&gate.fillna(False)&(frame.index>=start)&(frame.index<end); return signal.fillna(False).astype(bool),{"selected":choice,"gate":GATE}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000) -> dict:
    raw=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); frames={s:_prep(raw[s],s) for s in SYMBOLS}; tables={s:classify_regimes(frames[s],timeframe="1h") for s in SYMBOLS}; start,split,end=_scope(frames,scope_days); snapshot=canonical_hash({s:{"rows":len(f),"start":f.index.min().isoformat(),"end":f.index.max().isoformat()} for s,f in frames.items()}); validations=[]; selected={}
    for regime in REGIMES:
        selected[regime]={}
        for horizon in HORIZONS:
            signals={}; choices={}
            for s,f in frames.items():
                mask=tables[s]["regime_id"].reindex(f.index).eq(regime).fillna(False); signals[s],choices[s]=_select(f,mask,horizon=horizon,start=start,split=split,end=end)
            spec=ExperimentSpec(experiment_id=f"short_70k_upper_auction_context_gate_{regime}_{horizon}",candidate_id="SHORT_70K_UPPER_AUCTION_CONTEXT_GATE",candidate_version="short_70k_upper_auction_context_gate_v1",sleeve="regime_short_research",side="SHORT",timeframe="1h",regime_id=regime,symbols=SYMBOLS,execution_profile=_profile(horizon),exit_spec=ExitSpec(f"fixed_{horizon}",horizon),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash(GATE),recent_days=120,holdout_days=max(1,int(round(scope_days*.30))),random_runs=max(100,int(random_runs)),random_seed=20260901,base_latency_bars=0,latency_grid=(0,1,2,4)); result=evaluate_experiment(frames,signals,spec); result["mechanism_research"]={"family":"upper_auction_supported_context_gate","regime":regime,"horizon_bars":horizon,"gate":GATE,"selection":"train_only_ranker_quantile_plus_fixed_mechanism_gate","target_net_return_bps":TARGET_BPS,"target_is_not_acceptance_gate":True}; validations.append(result); selected[regime][str(horizon)]=choices
    return {"schema_version":"short_70k_upper_auction_context_gate_v1","report":"SHORT_70K_UPPER_AUCTION_CONTEXT_GATE","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"side_scope":"SHORT_ONLY","symbols":list(SYMBOLS),"scope":{"timeframe":"1h","scope_days":scope_days,"scope_start":start.isoformat(),"train_end":split.isoformat(),"scope_end":end.isoformat(),"regimes":list(REGIMES)},"search_policy":{"gate":GATE,"horizons":list(HORIZONS),"selection":"train_only","target_bps_per_regime":TARGET_BPS,"no_promotion":True},"selected_by_regime":selected,"canonical_validation":validations,"target":{"net_return_bps_per_regime":TARGET_BPS,"meaning":"research target, not acceptance gate"},"report_hash":canonical_hash({"selected":selected,"validation":[(v.get("status"),v.get("mechanism_research",{}).get("regime"),v.get("mechanism_research",{}).get("horizon_bars")) for v in validations]})}


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days",type=int,default=SCOPE_DAYS); parser.add_argument("--random-runs",type=int,default=1000); parser.add_argument("--save",default="analysis/reports/short_70k_upper_auction_context_gate_1h_730d_20260901.json"); args=parser.parse_args(); report=run(scope_days=max(180,int(args.scope_days)),random_runs=max(100,int(args.random_runs))); path=save_report(report,args.save); print(f"Saved: {path}"); [print(v['mechanism_research']['regime'],v['mechanism_research']['horizon_bars'],v['pooled']['full']['trade_count'],round(float(v['pooled']['full']['net_return_bps']),1),round(float(v['pooled']['recent_120d']['net_return_bps']),1),round(float(v['pooled']['holdout']['net_return_bps']),1),v['status'],v.get('hard_failures')) for v in report['canonical_validation']]


if __name__=="__main__": main()
