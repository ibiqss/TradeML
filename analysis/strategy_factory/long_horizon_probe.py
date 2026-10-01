# -*- coding: utf-8 -*-
"""Probe per-symbol holding horizons for the best causal coin-specific rules."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _feature_arrays,_mask_array,_mask_from_config,_scope_frames
from analysis.strategy_factory.long_per_symbol_temporal_search import _temporal_arrays,_apply_rule
from analysis.strategy_factory.regime_mechanism_search import _load_frames

def replay(mask,close,op,horizon=48,latency=4):
    out=np.full(len(mask),np.nan); last=-1
    for i in np.flatnonzero(mask):
        i=int(i); en=i+1+latency; ex=en+horizon-1
        if i<=last or ex>=len(mask):continue
        if not np.isfinite(op[en]) or not np.isfinite(close[ex]) or op[en]<=0:continue
        out[i]=(close[ex]-op[en])/op[en]*10000-20; last=i+horizon+latency
    return out

def summary(v,t,start,end):
    span=end-start; d1=start+span*.6;d2=start+span*.8
    out={}
    for n,m in {'dev':(t>=start)&(t<d1),'val':(t>=d1)&(t<d2),'test':(t>=d2)&(t<=end),'full':(t>=start)&(t<=end)}.items():
        x=v[np.isfinite(v)&m];out[n]=(len(x),float(x.sum()) if len(x) else 0.)
    return out

def main():
    src=json.loads((ROOT/'analysis/reports/long_per_symbol_temporal_search_730d_20260828_mc100.json').read_text())
    choices=src['results'][0]['mechanism_research']['choices']
    frames=_load_frames(('BTC','ETH','SOL'),'data/historical','data/microstructure','data/futures_context',allow_derived_oi=True)
    end=min(f.index.max() for f in frames.values());start=end-pd.Timedelta(days=730);_scope_frames(frames,start)
    total={}
    for s in ('BTC','ETH','SOL'):
        f=frames[s];a=_feature_arrays(f); c=pd.to_numeric(f['close'],errors='coerce').to_numpy(float);o=pd.to_numeric(f['open'],errors='coerce').to_numpy(float);t=pd.DatetimeIndex(pd.to_datetime(f.index,utc=True)); ch=choices[s]; base=_mask_from_config(f,ch['base_config']).to_numpy(bool); rule=ch['rule']; base=_apply_rule(base,_temporal_arrays(f,int(rule.get('prior_shift',3))),rule)
        print('\n'+s)
        for h in (24,36,48,60,72,96,120):
            r=replay(base,c,o,h); q=summary(r,t,pd.Timestamp(start),pd.Timestamp(end)); total[(s,h)]=q;print(h,q)
    for hset in [(48,48,48),(48,72,72),(48,96,72),(36,72,72),(24,72,72),(48,60,60)]:
        # screen aggregation from per-symbol rows
        q={k:(sum(total[(s,h)][k][0] for s,h in zip(('BTC','ETH','SOL'),hset)),sum(total[(s,h)][k][1] for s,h in zip(('BTC','ETH','SOL'),hset))) for k in ('dev','val','test','full')}
        print('COMBO',hset,q)
if __name__=='__main__':main()
