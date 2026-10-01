"""Evaluate one pre-registered train-only context guard for SIDEWAYS SHORT."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.temporal_validation import purged_training_mask, evaluation_contract
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model
SYMBOLS=('BTC','ETH','SOL')
def profile(h):
    return ExecutionProfile(profile_id=f'closed_candle_next_open_short_feature_guard_h{h}_v1',timeframe='1h',horizon_bars=h,fee_bps_per_side=5.0,slippage_bps_per_side=5.0,stress_bps=0.0,leverage=1.0,sizing_mode='fixed_notional',required_context=('ohlcv','aggtrade_large_flow','oi','funding'))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--horizon',type=int,default=72); ap.add_argument('--rank-quantile',type=float,default=.8); ap.add_argument('--feature',required=True); ap.add_argument('--direction',choices=('ge','le'),default='ge'); ap.add_argument('--guard-quantile',type=float,default=.2); ap.add_argument('--guard-symbols',default='BTC,ETH,SOL',help='symbols to guard; others keep the base ranker'); ap.add_argument('--extra-guard',action='append',default=[],help='additional train-only guard as feature:direction:quantile, e.g. flow_delta:le:0.50'); ap.add_argument('--latency-map',default='BTC:5,ETH:5,SOL:6'); ap.add_argument('--random-runs',type=int,default=1000); ap.add_argument('--save',required=True); a=ap.parse_args()
    lm={x.split(':',1)[0].upper():int(x.split(':',1)[1]) for x in a.latency_map.split(',') if ':' in x}; guard_symbols={x.strip().upper() for x in a.guard_symbols.split(',') if x.strip()}
    extra_guards=[]
    for raw_guard in a.extra_guard:
        parts=raw_guard.split(':')
        if len(parts)!=3 or parts[1] not in {'ge','le'}:
            raise SystemExit(f'invalid --extra-guard {raw_guard!r}; expected feature:ge|le:quantile')
        extra_guards.append((parts[0],parts[1],float(parts[2])))
    raw=_load_frames(SYMBOLS,'data/historical','data/microstructure','data/futures_context',allow_derived_oi=True); frames={s:_prep(raw[s],s) for s in SYMBOLS}; tables={s:classify_regimes(frames[s],timeframe='1h') for s in SYMBOLS}; start,split,end=_scope(frames,730); signals={}; selected={}
    for s,f in frames.items():
        mask=tables[s]['regime_id'].reindex(f.index).eq('SIDEWAYS_LOWVOL').fillna(False); x=_features(f); y=_target(f,a.horizon); train=mask & purged_training_mask(f.index,start,split,a.horizon) & y.notna(); _,scores,_=_train_model(x,y,train); rt=float(scores.loc[train].quantile(a.rank_quantile)); col=x[a.feature]; threshold=float(col.loc[train].quantile(a.guard_quantile)); keep=(col>=threshold if a.direction=='ge' else col<=threshold) if s in guard_symbols else pd.Series(True,index=f.index); guard_meta=[{'feature':a.feature,'direction':a.direction,'quantile':a.guard_quantile,'threshold':threshold}] if s in guard_symbols else []
        if s in guard_symbols:
            for feature,direction,quantile in extra_guards:
                extra_col=x.get(feature,pd.Series(np.nan,index=f.index)); extra_threshold=float(extra_col.loc[train].quantile(quantile)); extra_keep=extra_col.ge(extra_threshold) if direction=='ge' else extra_col.le(extra_threshold); keep=keep & extra_keep.fillna(False); guard_meta.append({'feature':feature,'direction':direction,'quantile':quantile,'threshold':extra_threshold})
        signals[s]=mask&(scores>=rt)&keep&(f.index>=split)&(f.index<end); selected[s]={'rank_threshold':rt,'guard_threshold':threshold if s in guard_symbols else None,'guard_applied':s in guard_symbols,'guard_feature':a.feature,'guard_direction':a.direction,'guard_quantile':a.guard_quantile,'extra_guards':guard_meta[1:],'base_train_events':int((train&(scores>=rt)).sum()),'retained_train_events':int((train&(scores>=rt)&keep).sum())}
    guard_suffix=''.join(f'_{f}_{d}_q{q:.2f}' for f,d,q in extra_guards)
    spec=ExperimentSpec(experiment_id=f'short_70k_sideways_feature_guard_{a.feature}_{a.direction}_q{a.guard_quantile:.2f}{guard_suffix}_h{a.horizon}',candidate_id='SHORT_70K_SIDEWAYS_FEATURE_GUARD',candidate_version='feature_guard_train_only_v1',sleeve='regime_short_research',side='SHORT',timeframe='1h',regime_id='SIDEWAYS_LOWVOL',symbols=SYMBOLS,execution_profile=profile(a.horizon),exit_spec=ExitSpec(f'fixed_{a.horizon}',a.horizon),data_snapshot_id=canonical_hash({s:len(frames[s]) for s in SYMBOLS}),context_snapshot_id=canonical_hash({'base':'causal_ranker','feature_guard':selected,'latency_map':lm}),recent_days=120,holdout_days=219,random_runs=max(10,a.random_runs),random_seed=20260902,base_latency_bars=0,symbol_latency_bars=lm,latency_grid=(0,1,2,4))
    result=evaluate_experiment(frames,signals,spec); result['mechanism_research']={'family':'causal_ranker_train_only_feature_guard_stack' if extra_guards else 'causal_ranker_train_only_feature_guard','regime':'SIDEWAYS_LOWVOL','horizon_bars':a.horizon,'rank_quantile':a.rank_quantile,'feature':a.feature,'direction':a.direction,'guard_quantile':a.guard_quantile,'extra_guards':[{'feature':f,'direction':d,'quantile':q} for f,d,q in extra_guards],'guard_symbols':sorted(guard_symbols),'selected_by_symbol':selected,'signal_wait_bars_by_symbol':lm,'selection':'train_only_rank_and_feature_guard','target_net_return_bps':70000.0,'target_is_not_acceptance_gate':True}
    result['evaluation_contract']=evaluation_contract(split)
    report={'schema_version':'short_70k_sideways_feature_guard_v1','report':'SHORT_70K_SIDEWAYS_FEATURE_GUARD','research_only':True,'strategy_candidate_generation':False,'live_promotion':False,'scope':{'timeframe':'1h','scope_days':730,'regime':'SIDEWAYS_LOWVOL','symbols':list(SYMBOLS)},'result':result,'report_hash':canonical_hash(result)}; path=save_report(report,a.save); p=result['pooled']; print('Saved',path,'status',result['status'],'gates',{k:(v.get('status') if isinstance(v,dict) else v) for k,v in result.get('gates',{}).items()}); [print(w,p.get(w)) for w in ('full','recent_120d','holdout','stress')]; print('wf',result.get('walk_forward'),'mc',result.get('monte_carlo'))
if __name__=='__main__': main()
