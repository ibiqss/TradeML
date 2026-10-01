# -*- coding: utf-8 -*-
"""Targeted causal feature/temporal separator search on the 49k candidate.

This searches only closed-candle, signal-time information around the
per-symbol temporal candidate.  It is designed to find a small improvement
without reusing MFE/MAE or any future path label.
"""
from __future__ import annotations
import argparse,json,sys
from itertools import product
from pathlib import Path
from typing import Any
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _feature_arrays,_mask_from_config,_scope_frames,_candidate_configs
from analysis.strategy_factory.long_per_symbol_temporal_search import _temporal_arrays,_apply_rule
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec,ExitSpec,evaluate_experiment,save_report
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _profile,HORIZON_BARS,REGIME,SYMBOLS

VERSION='long_per_symbol_feature_separator_search_v1'; FEE_SLIP=20.0; LAT=4

def _replay(mask,frame,horizon=48):
    close=pd.to_numeric(frame['close'],errors='coerce').to_numpy(float); op=pd.to_numeric(frame['open'],errors='coerce').to_numpy(float); out=np.full(len(mask),np.nan);last=-1
    for i in np.flatnonzero(mask):
        i=int(i);en=i+1+LAT;ex=en+horizon-1
        if i<=last or ex>=len(mask) or not np.isfinite(op[en]) or op[en]<=0 or not np.isfinite(close[ex]):continue
        out[i]=(close[ex]-op[en])/op[en]*10000-FEE_SLIP;last=ex
    return out

def _split(v,t,start,end):
    span=end-start;d1=start+span*.6;d2=start+span*.8;out={}
    for n,m in {'development':(t>=start)&(t<d1),'validation':(t>=d1)&(t<d2),'test':(t>=d2)&(t<=end),'full':(t>=start)&(t<=end)}.items():
        x=v[np.isfinite(v)&m];pos=float(x[x>0].sum()) if len(x) else 0.;neg=float(-x[x<0].sum()) if len(x) else 0.;out[n]={'trade_count':int(len(x)),'net_return_bps':float(x.sum()) if len(x) else 0.,'pf':float(pos/neg) if neg else (float('inf') if pos else None),'loss_bps_abs':neg}
    return out

def _filters(frame, rule):
    close=pd.to_numeric(frame['close'],errors='coerce'); arr=_feature_arrays(frame); out={
        'return24':close.pct_change(24).to_numpy(float),'return36':close.pct_change(36).to_numpy(float),'return120':close.pct_change(120).to_numpy(float),'return168':close.pct_change(168).to_numpy(float),
        'flow_z':arr['flow_z'],'oi6':arr['oi6'],'oi24':arr['oi24'],'funding_z':arr['funding_z'],'relative':arr['relative'],'atr_rank':arr['atr_rank'],'shock':arr['shock'],'compression':arr['compression'],'rvol':arr['rvol']}
    mask=np.ones(len(frame),dtype=bool)
    for key in ('return24','return36','return120','return168'):
        cap=rule.get(key+'_max');
        if cap is not None:mask &= np.isfinite(out[key])&(out[key]<=float(cap))
        floor=rule.get(key+'_min');
        if floor is not None:mask &= np.isfinite(out[key])&(out[key]>=float(floor))
    for key in ('flow_z','oi6','oi24','funding_z','relative','atr_rank','shock','compression','rvol'):
        for side in ('min','max'):
            val=rule.get(key+'_'+side)
            if val is not None:
                mask &= np.isfinite(out[key]) & ((out[key]>=float(val)) if side=='min' else (out[key]<=float(val)))
    return mask

def _make_rules(seed):
    base=dict(seed)
    out=[dict(base,name='base')]
    # Replace one temporal cap at a time, including looser caps than the old
    # grid; all remain causal because they use only prior closed returns.
    for key,vals in [('return48_max',(.01,.02,.03,.04,.05,.06,.08,.10,None)),('return72_max',(.01,.02,.03,.04,.05,.06,.08,.10,None)),('return96_max',(.02,.03,.04,.05,.06,.08,.10,None)),('prior_range48_max',(.70,.75,.80,.85,.90,.95,None))]:
        for val in vals:
            x=dict(base);x[key]=val;x['name']=f'{key}_{val}';out.append(x)
    for shift in (0,1,2,3,6,12):
        x=dict(base,prior_shift=shift,name=f'prior_shift_{shift}');out.append(x)
    # Medium-term location and context separators, one at a time.  Thresholds
    # are deliberately coarse and symmetric to keep the experiment
    # interpretable rather than turning into a parameter optimizer.
    for key,vals in [('return24_max',(-.02,0,.02,.04,.06,.10,None)),('return36_max',(-.02,0,.02,.04,.06,.10,None)),('return120_max',(0,.05,.10,.15,.20,None)),('return168_max',(0,.05,.10,.15,.20,None)),('flow_z_min',(-.5,0,.25,.5,1.0,None)),('flow_z_max',(-.5,0,.25,.5,1.0,None)),('oi6_min',(-.05,-.02,0,.02,.05,None)),('oi6_max',(-.05,-.02,0,.02,.05,None)),('oi24_min',(-.10,-.05,0,.05,.10,None)),('funding_z_min',(-1,-.5,0,.5,1,None)),('funding_z_max',(-1,-.5,0,.5,1,None)),('relative_min',(-.05,0,.05,.10,None)),('relative_max',(-.10,-.05,0,.05,None)),('atr_rank_min',(.30,.50,.65,.75,.85,None)),('atr_rank_max',(.50,.65,.75,.85,.95,None)),('shock_min',(.80,1.0,1.2,1.5,None)),('compression_max',(.80,.90,.95,None))]:
        for val in vals:
            x=dict(base);x[key]=val;x['name']=f'{key}_{val}';out.append(x)
    # A few mechanism-combination hypotheses: exhaustion is a short-term
    # return cap plus a stale/weak flow or low OI condition.
    for ret_key,ret_val in [('return24_max',.04),('return36_max',.06),('return120_max',.10)]:
        for flow_key,flow_val in [('flow_z_min',0),('flow_z_min',.25),('oi6_min',0),('oi6_max',0)]:
            x=dict(base);x[ret_key]=ret_val;x[flow_key]=flow_val;x['name']=f'{ret_key}_{ret_val}_{flow_key}_{flow_val}';out.append(x)
    return list({json.dumps(x,sort_keys=True):x for x in out}.values())

def _exact(frames,masks,start,snapshot,random_runs):
    signals={s:pd.Series(masks[s],index=frames[s].index) for s in SYMBOLS}
    spec=ExperimentSpec(experiment_id='long_per_symbol_feature_exact',candidate_id='LONG_PER_SYMBOL_FEATURE_SEPARATOR',candidate_version=VERSION,sleeve='regime_long_research',side='LONG',timeframe='1h',regime_id=REGIME,symbols=SYMBOLS,execution_profile=_profile(4),exit_spec=ExitSpec('fixed_48',HORIZON_BARS),data_snapshot_id=snapshot,context_snapshot_id=canonical_hash({s:'all_context' for s in SYMBOLS}),base_latency_bars=4,latency_grid=(0,1,2,4),holdout_days=219,random_runs=max(10,int(random_runs)))
    return evaluate_experiment(frames,signals,spec)

def run(scope_days=730,per_symbol_top=15,combo_top=15,random_runs=30):
    # The temporal seed is an immutable legacy input.  It was archived during
    # the workspace cleanup; resolve the explicit archive path instead of
    # silently falling back to a different report or changing the seed.
    seed_paths=(
        ROOT/'analysis/reports/long_per_symbol_temporal_search_730d_20260828_mc100.json',
        ROOT/'archive/strategy_surface_overflow_20260903/long_per_symbol_temporal_search_730d_20260828_mc100.json',
    )
    seed_path=next((path for path in seed_paths if path.is_file()), None)
    if seed_path is None:
        raise FileNotFoundError('immutable temporal seed report is missing')
    source=json.loads(seed_path.read_text());seed_choices=source['results'][0]['mechanism_research']['choices'];frames=_load_frames(SYMBOLS,'data/historical','data/microstructure','data/futures_context',allow_derived_oi=True);end=min(f.index.max() for f in frames.values());start=end-pd.Timedelta(days=scope_days);_scope_frames(frames,start);ranked={}
    for s in SYMBOLS:
        f=frames[s];seed=seed_choices[s];base=_mask_from_config(f,seed['base_config']).to_numpy(bool);base=_apply_rule(base,_temporal_arrays(f,int(seed['rule'].get('prior_shift',3))),seed['rule']); times=pd.DatetimeIndex(pd.to_datetime(f.index,utc=True));rows=[]
        for rule in _make_rules(seed['rule']):
            mask=base.copy();
            # Reapply variable prior-range shift and all added filters.
            shift=int(rule.get('prior_shift',3));vals=_temporal_arrays(f,shift); mask=_apply_rule(mask,vals,rule);mask &= _filters(f,rule)
            ret=_replay(mask,f);sp=_split(ret,times,pd.Timestamp(start),pd.Timestamp(end));
            if sp['development']['trade_count']>=12 and sp['validation']['trade_count']>=5:rows.append({'symbol':s,'base_config':seed['base_config'],'rule':rule,'screen':sp,'selection_score':sp['development']['net_return_bps']+sp['validation']['net_return_bps']})
        rows.sort(key=lambda x:(x['selection_score'],x['screen']['validation']['net_return_bps']),reverse=True);ranked[s]=rows[:max(1,int(per_symbol_top))]
    combos=[]
    for tup in product(*(ranked[s] for s in SYMBOLS)):
        combos.append({'choices':{x['symbol']:x for x in tup},'selection_score':sum(x['selection_score'] for x in tup)})
    combos.sort(key=lambda x:x['selection_score'],reverse=True);snapshot=canonical_hash({s:str(frames[s].index.max()) for s in SYMBOLS});results=[]
    for c in combos[:max(1,int(combo_top))]:
        masks={}
        for s,x in c['choices'].items():
            f=frames[s];b=_mask_from_config(f,x['base_config']).to_numpy(bool);b=_apply_rule(b,_temporal_arrays(f,int(x['rule'].get('prior_shift',3))),x['rule']);m=b&_filters(f,x['rule']);m[np.asarray(f.index<start)]=False;masks[s]=m
        r=_exact(frames,masks,start,snapshot,random_runs);r['mechanism_research']={'family':'per_symbol_feature_separator','choices':c['choices'],'selection':'development_plus_validation_approx_then_exact','research_only':True};results.append(r)
    return {'schema_version':VERSION,'report':'LONG_PER_SYMBOL_FEATURE_SEPARATOR_SEARCH','research_only':True,'strategy_candidate_generation':False,'live_promotion':False,'source':{'path':str(seed_path.relative_to(ROOT)),'candidate_choices_hash':canonical_hash(seed_choices)},'scope':{'scope_days':scope_days,'scope_start':start.isoformat(),'scope_end':end.isoformat()},'search':{'per_symbol_candidates':ranked,'combination_count':len(combos),'combination_screen_top':combos[:combo_top]},'results':results,'report_hash':canonical_hash({'results':results,'scope_end':end.isoformat()})}

def main():
    p=argparse.ArgumentParser();p.add_argument('--per-symbol-top',type=int,default=15);p.add_argument('--combo-top',type=int,default=15);p.add_argument('--random-runs',type=int,default=30);p.add_argument('--save',default='analysis/reports/long_per_symbol_feature_separator_search_730d_20260828.json');a=p.parse_args();d=run(per_symbol_top=a.per_symbol_top,combo_top=a.combo_top,random_runs=a.random_runs);save_report(d,a.save)
    for i,r in enumerate(sorted(d['results'],key=lambda x:x['pooled']['full']['net_return_bps'],reverse=True),1):print(i,r['pooled']['full'],'hard',r['hard_failures'],r['mechanism_research']['choices'])
    print('Saved:',a.save)
if __name__=='__main__':main()
