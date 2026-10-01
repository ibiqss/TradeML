# -*- coding: utf-8 -*-
"""Quick causal base-family screen used to seed per-symbol research."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _candidate_configs, _feature_arrays, _mask_array, _scope_frames
from analysis.strategy_factory.long_broad_temporal_search import _approx_non_overlapping
from analysis.strategy_factory.regime_mechanism_search import _load_frames

def _split(values, times, start, end):
    valid=np.isfinite(values); span=end-start; d1=start+span*.6; d2=start+span*.8
    out={}
    for name,mask in {'development':valid&(times>=start)&(times<d1),'validation':valid&(times>=d1)&(times<d2),'test':valid&(times>=d2)&(times<=end),'full':valid&(times>=start)&(times<=end)}.items():
        x=values[mask]; pos=float(x[x>0].sum()) if len(x) else 0.; neg=float(-x[x<0].sum()) if len(x) else 0.
        out[name]={'trade_count':int(len(x)),'net_return_bps':float(x.sum()) if len(x) else 0.,'pf':float(pos/neg) if neg else (float('inf') if pos else None),'loss_bps_abs':neg,'worst_loser_bps':float(x.min()) if len(x) else 0.}
    return out

def run(scope_days=730, top_n=80):
    frames=_load_frames(SYMBOLS,'data/historical','data/microstructure','data/futures_context',allow_derived_oi=True)
    end=min(f.index.max() for f in frames.values()); start=end-pd.Timedelta(days=int(scope_days)); _scope_frames(frames,start)
    bases=_candidate_configs(); ranked={}
    for s in SYMBOLS:
        f=frames[s]; a=_feature_arrays(f); close=pd.to_numeric(f['close'],errors='coerce').to_numpy(float); op=pd.to_numeric(f['open'],errors='coerce').to_numpy(float); times=pd.DatetimeIndex(pd.to_datetime(f.index,utc=True)); rows=[]
        for i,b in enumerate(bases):
            ret=_approx_non_overlapping(_mask_array(a,b),close,op); sp=_split(ret,times,pd.Timestamp(start),pd.Timestamp(end)); score=sp['development']['net_return_bps']+sp['validation']['net_return_bps']
            if sp['development']['trade_count']>=12 and sp['validation']['trade_count']>=5: rows.append({'base_index':i,'base_config':b,'screen':sp,'selection_score':score})
        rows.sort(key=lambda x:(x['selection_score'],x['screen']['validation']['net_return_bps']),reverse=True); ranked[s]=rows[:top_n]
    return {'schema_version':'long_per_symbol_base_screen_v1','report':'LONG_PER_SYMBOL_BASE_SCREEN','research_only':True,'scope':{'scope_days':scope_days,'scope_start':start.isoformat(),'scope_end':end.isoformat()},'ranked':ranked,'report_hash':canonical_hash(ranked)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scope-days',type=int,default=730); p.add_argument('--top-n',type=int,default=80); p.add_argument('--save',default='analysis/reports/long_per_symbol_base_screen_730d_20260828.json'); a=p.parse_args(); d=run(a.scope_days,a.top_n); Path(a.save).parent.mkdir(parents=True,exist_ok=True); Path(a.save).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    for s,rows in d['ranked'].items():
        print('\n'+s)
        for r in rows[:15]: print(r['base_index'],round(r['selection_score'],1),round(r['screen']['full']['net_return_bps'],1),r['screen']['full']['trade_count'],r['base_config'])

if __name__=='__main__': main()
