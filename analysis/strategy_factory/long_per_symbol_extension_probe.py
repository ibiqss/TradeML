# -*- coding: utf-8 -*-
"""Causal per-symbol horizon extension probe for the 49k temporal candidate.

The extension decision is made only at the base exit checkpoint from closed
bars.  This is a research adapter, not a promotion path; results must still
be re-run through the canonical engine before use.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
from typing import Any
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _mask_from_config,_scope_frames
from analysis.strategy_factory.long_per_symbol_temporal_search import _temporal_arrays,_apply_rule
from analysis.strategy_factory.regime_mechanism_search import _load_frames

SYMBOLS=('BTC','ETH','SOL'); BASE_H=48; LAT=4; FEE_SLIP=20.0

def _signals(frames,choices,start):
    out={}
    for s in SYMBOLS:
        f=frames[s]; c=choices[s]; base=_mask_from_config(f,c['base_config']).to_numpy(bool); base=_apply_rule(base,_temporal_arrays(f,int(c['rule'].get('prior_shift',3))),c['rule']); sig=base.copy(); sig[np.asarray(f.index<start)]=False; out[s]=sig
    return out

def _replay(frames,sig,policy,start,end):
    trades=[]
    for s in SYMBOLS:
        f=frames[s]; close=pd.to_numeric(f['close'],errors='coerce').to_numpy(float); high=pd.to_numeric(f['high'],errors='coerce').to_numpy(float); low=pd.to_numeric(f['low'],errors='coerce').to_numpy(float); op=pd.to_numeric(f['open'],errors='coerce').to_numpy(float); ema=pd.to_numeric(f['ema24'],errors='coerce').to_numpy(float); flow=pd.to_numeric(f['flow_delta'],errors='coerce').to_numpy(float); oi=pd.to_numeric(f.get('oi_pct_6'),errors='coerce').to_numpy(float); inds=np.flatnonzero(sig[s]); last=-1
        for i in inds:
            i=int(i); en=i+1+LAT; base_end=en+BASE_H-1
            if i<=last or base_end>=len(f):continue
            entry=op[en]
            if not math.isfinite(entry) or entry<=0:continue
            # Closed-bar checkpoint features.  The extension rule cannot see
            # bars after the checkpoint when deciding whether to extend.
            ret48=(close[base_end]-entry)/entry*10000-FEE_SLIP
            path_close=close[en:base_end+1]; path_high=high[en:base_end+1]; path_low=low[en:base_end+1]
            path_ret=(path_close-entry)/entry*10000
            mfe=float(np.nanmax((path_high-entry)/entry*10000)) if len(path_high) else 0.0
            peak_idx=int(np.nanargmax((path_high-entry)/entry*10000)) if len(path_high) else 0
            stale=(BASE_H-1)-peak_idx
            extend=False
            if policy['extension_horizon']>BASE_H and ret48>=policy['min_return_bps'] and (policy['max_stale'] is None or stale<=policy['max_stale']):
                if policy['require_ema'] and not (math.isfinite(ema[base_end]) and close[base_end]>=ema[base_end]): extend=False
                elif policy['flow_floor'] is not None and not (math.isfinite(flow[base_end]) and flow[base_end]>=policy['flow_floor']): extend=False
                else: extend=True
            exit_h=policy['extension_horizon'] if extend else BASE_H; ex=en+exit_h-1
            if ex>=len(f): ex=len(f)-1; exit_h=ex-en+1
            out=(close[ex]-entry)/entry*10000-FEE_SLIP
            # An optional closed-bar catastrophic guard is modeled at the
            # first bar whose low crosses it; this uses only that bar's data.
            guard=policy.get('guard_bps')
            reason='EXTENDED' if extend else 'BASE'
            if guard is not None:
                guard_idx=None
                for j in range(en,ex+1):
                    if (low[j]-entry)/entry*10000 <= -float(guard): guard_idx=j;break
                if guard_idx is not None:
                    out=-float(guard)-FEE_SLIP; ex=guard_idx; reason='GUARD'
            trades.append({'symbol':s,'signal_index':i,'entry_index':en,'exit_index':ex,'signal_time':f.index[i],'entry_time':f.index[en],'exit_time':f.index[ex],'net_return_bps':float(out),'base_return_bps':float(ret48),'mfe_bps':float(mfe),'bars_since_high':int(stale),'checkpoint_ema':float(ema[base_end]) if math.isfinite(ema[base_end]) else None,'checkpoint_flow':float(flow[base_end]) if math.isfinite(flow[base_end]) else None,'checkpoint_oi6':float(oi[base_end]) if math.isfinite(oi[base_end]) else None,'extended':extend,'reason':reason,'base_age':BASE_H})
            last=ex
    trades.sort(key=lambda x:x['signal_time'])
    # One position per symbol is enforced above; pooled sequence is sorted for
    # a comparable max drawdown and split reporting.
    vals=np.asarray([x['net_return_bps'] for x in trades],float)
    ts=pd.DatetimeIndex(pd.to_datetime([x['signal_time'] for x in trades],utc=True)) if trades else pd.DatetimeIndex([])
    def stat(mask):
        x=vals[mask]; pos=float(x[x>0].sum()) if len(x) else 0.; neg=float(-x[x<0].sum()) if len(x) else 0.; eq=np.cumsum(x); dd=float(abs((eq-np.maximum.accumulate(eq)).min())) if len(x) else 0.
        return {'trade_count':int(len(x)),'net_return_bps':float(x.sum()) if len(x) else 0.,'pf':float(pos/neg) if neg else (float('inf') if pos else None),'max_dd_bps':dd,'positive_trades':int((x>0).sum()),'negative_trades':int((x<0).sum()),'loss_bps_abs':neg,'worst_loser_bps':float(x.min()) if len(x) else 0.,'extended_count':int(sum(bool(trades[j]['extended']) for j in np.flatnonzero(mask)))}
    span=end-start; d1=start+span*.6; d2=start+span*.8
    splits={'full':(ts>=start)&(ts<=end),'development':(ts>=start)&(ts<d1),'validation':(ts>=d1)&(ts<d2),'test':(ts>=d2)&(ts<=end)}
    return {'policy':policy,'full':stat(splits['full']),'development':stat(splits['development']),'validation':stat(splits['validation']),'test':stat(splits['test']),'trades':trades}

def main():
    p=argparse.ArgumentParser();p.add_argument('--save',default='analysis/reports/long_per_symbol_extension_probe_730d_20260828.json');p.add_argument('--top-source',default='analysis/reports/long_per_symbol_temporal_search_730d_20260828_mc100.json');a=p.parse_args()
    source=json.loads((ROOT/a.top_source).read_text()); choices=source['results'][0]['mechanism_research']['choices']; frames=_load_frames(SYMBOLS,'data/historical','data/microstructure','data/futures_context',allow_derived_oi=True); end=min(f.index.max() for f in frames.values()); start=end-pd.Timedelta(days=730);_scope_frames(frames,start); sig=_signals(frames,choices,start)
    policies=[]
    for h in (60,72,96):
        for minimum in (0.0,50.0,100.0,150.0,200.0):
            for stale in (None,6,12,24):
                policies.append({'name':f'extend{h}_ret{minimum:g}_stale{stale if stale is not None else "any"}','extension_horizon':h,'min_return_bps':minimum,'max_stale':stale,'require_ema':False,'flow_floor':None,'guard_bps':None})
                policies.append({'name':f'extend{h}_ret{minimum:g}_stale{stale if stale is not None else "any"}_ema','extension_horizon':h,'min_return_bps':minimum,'max_stale':stale,'require_ema':True,'flow_floor':None,'guard_bps':None})
                policies.append({'name':f'extend{h}_ret{minimum:g}_stale{stale if stale is not None else "any"}_flow','extension_horizon':h,'min_return_bps':minimum,'max_stale':stale,'require_ema':False,'flow_floor':0.0,'guard_bps':None})
    # Include a baseline and an optional risk guard for direct comparison.
    policies.insert(0,{'name':'baseline_fixed48','extension_horizon':BASE_H,'min_return_bps':0.0,'max_stale':None,'require_ema':False,'flow_floor':None,'guard_bps':None})
    results=[_replay(frames,sig,x,pd.Timestamp(start),pd.Timestamp(end)) for x in policies]
    results.sort(key=lambda x:(x['full']['net_return_bps'],x['validation']['net_return_bps']),reverse=True)
    doc={'schema_version':'long_per_symbol_extension_probe_v1','report':'LONG_PER_SYMBOL_EXTENSION_PROBE','research_only':True,'strategy_candidate_generation':False,'live_promotion':False,'source':{'path':a.top_source,'candidate_choices_hash':canonical_hash(choices)},'scope':{'scope_days':730,'scope_start':start.isoformat(),'scope_end':end.isoformat()},'results':results[:120],'search_count':len(policies),'report_hash':canonical_hash({'results':results,'scope_end':end.isoformat()})}
    path=ROOT/a.save;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(doc,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    for i,r in enumerate(results[:20],1): print(i,r['policy']['name'],r['full'],'val',r['validation'],'test',r['test'])
    print('Saved:',a.save)
if __name__=='__main__':main()
