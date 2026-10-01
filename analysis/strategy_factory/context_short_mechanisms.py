"""Six finite context hypotheses; no fitting, imputation or hidden symbol branches."""
import numpy as np
import pandas as pd

FAMILIES={
 'buying_without_progress': ('Buying pressure without price progress',
    'Prior24 return positive and close above mean24; last3 taker delta positive, last3 return nonpositive, current high in top20% of previous24 range. Hypothesis: buying fails to extend an elevated move.'),
 'crowded_long_unwind': ('Rising positioning then downside acceptance',
    'Prior24 return positive, lagged OI24 change positive, lagged funding positive; current close below prior6 low and flow3 negative. Hypothesis: an elevated, crowded position state starts unwinding; OI does not identify individual long positions.'),
 'weak_peer_bounce': ('Weak asset bounce within weak broad market',
    'Equal-weight BTC/ETH/SOL return24 negative, own return24 below basket; own return3 positive but remains below mean24. Hypothesis: relative weakness resumes after a countertrend bounce.'),
 'compression_release': ('Compression followed by selling expansion',
    'Previous6 mean true range below previous24 mean true range; current true range exceeds previous24 mean and close breaks prior12 low; flow3 negative. Hypothesis: compressed balance expands downward with selling.'),
 'vwap_reclaim_failure': ('Failed reclaim of rolling volume-weighted acceptance',
    'Rolling24 typical-price volume-weighted mean is falling over6 bars; current high reaches it but close finishes below it, bearish candle and flow3 negative. Rolling VWAP is an OHLCV proxy, not true tick VWAP.'),
 'short_cover_exhaustion': ('OI contraction rally loses continuation',
    'Return6 positive while lagged OI6 change negative; return24 negative and current bearish close below previous close. Hypothesis: a possible covering rally stalls within weakness; not proven liquidation data.'),
}
VARIANTS=tuple(dict(horizon=h,target_rr=rr) for h in (24,48) for rr in (2.,3.))


def delayed_asof(series,index,lag='1h',max_age='2h'):
    """Assumed lag, not proof of historical publication time; age bounds explicit."""
    s=series.sort_index()
    if s.index.tz is None or s.index.has_duplicates: raise ValueError('Unique aware source timestamps required')
    x=pd.DataFrame({'value':pd.to_numeric(s,errors='coerce'),'source_time':s.index})
    x.index=x.index+pd.Timedelta(lag)
    selected=x.reindex(index,method='ffill')
    age=index.to_series()-pd.to_datetime(selected.source_time,utc=True)
    return selected.value.where(age<=pd.Timedelta(max_age))


def features(raw,oi,funding):
    f=raw.copy(); c=f.close.astype(float)
    if f.index.tz is None or f.index.has_duplicates or not f.index.is_monotonic_increasing: raise ValueError('Invalid index')
    required=['open','high','low','close','volume','taker_buy_volume']
    if not np.isfinite(f[required].to_numpy(float)).all(): raise ValueError('Missing raw price/flow')
    if (f.volume<0).any() or (f.taker_buy_volume<0).any() or (f.taker_buy_volume>f.volume+1e-8).any(): raise ValueError('Invalid buy volume')
    if (f[['open','high','low','close']]<=0).any().any() or ((f.high<f[['open','low','close']].max(axis=1))|(f.low>f[['open','high','close']].min(axis=1))).any(): raise ValueError('Malformed OHLC')
    continuity=f.index.to_series().diff().eq(pd.Timedelta(hours=1))
    f['context_known']=continuity.rolling(48,min_periods=48).sum().eq(48)
    tr=pd.concat([f.high-f.low,(f.high-c.shift()).abs(),(f.low-c.shift()).abs()],axis=1).max(axis=1)
    for n in (3,6,24): f[f'return{n}']=c/c.shift(n)-1
    f['mean24']=c.rolling(24).mean()
    f['flow3']=(2*f.taker_buy_volume-f.volume).rolling(3).sum()/f.volume.rolling(3).sum().replace(0,np.nan)
    f['prior_high24']=f.high.rolling(24).max().shift()
    f['prior_low24']=f.low.rolling(24).min().shift()
    f['range_position']=(c-f.prior_low24)/(f.prior_high24-f.prior_low24).replace(0,np.nan)
    f['low6']=f.low.rolling(6).min().shift(); f['low12']=f.low.rolling(12).min().shift()
    f['tr']=tr; f['tr6']=tr.rolling(6).mean().shift(); f['tr24']=tr.rolling(24).mean().shift()
    typical=(f.high+f.low+c)/3
    f['vwap24']=(typical*f.volume).rolling(24).sum()/f.volume.rolling(24).sum().replace(0,np.nan)
    f['vwap_slope6']=f.vwap24-f.vwap24.shift(6)
    f['oi']=delayed_asof(oi,f.index)
    for n in (6,24): f[f'oi{n}']=f.oi/f.oi.shift(n)-1
    f['funding']=delayed_asof(funding,f.index,max_age='12h')
    return f


def peers(frames):
    if set(frames)!={'BTC','ETH','SOL'}: raise ValueError('Three peers required')
    r=pd.concat({s:f.return24 for s,f in frames.items()},axis=1)
    # No skipna universe reduction; each peer also needs uninterrupted context.
    known=pd.concat({s:f.context_known for s,f in frames.items()},axis=1).fillna(False).all(axis=1)
    basket=r.mean(axis=1).where(r.notna().all(axis=1)&known)
    for s,f in frames.items():
        f['basket24']=basket.reindex(f.index); f['relative24']=f.return24-f.basket24
    return frames


def signals(f,family,eligible):
    if family not in FAMILIES: raise ValueError('Unknown family')
    if not eligible.index.equals(f.index): raise ValueError('Unaligned regime')
    c=f.close
    setup={
      'buying_without_progress':(f.return24>0)&(c>f.mean24)&(f.flow3>0)&(f.return3<=0)&(f.range_position>=.8),
      'crowded_long_unwind':(f.return24>0)&(f.oi24>0)&(f.funding>0)&(c<f.low6)&(f.flow3<0),
      'weak_peer_bounce':(f.basket24<0)&(f.relative24<0)&(f.return3>0)&(c<f.mean24),
      'compression_release':(f.tr6<f.tr24)&(f.tr>f.tr24)&(c<f.low12)&(f.flow3<0),
      'vwap_reclaim_failure':(f.vwap_slope6<0)&(f.high>=f.vwap24)&(c<f.vwap24)&(c<f.open)&(f.flow3<0),
      'short_cover_exhaustion':(f.return6>0)&(f.oi6<0)&(f.return24<0)&(c<f.open)&(c<c.shift()),
    }[family]
    allowed=eligible.to_numpy(bool)&f.context_known.to_numpy(bool)
    h=f.high.to_numpy(float); l=f.low.to_numpy(float); c=c.to_numpy(float); o=f.open.to_numpy(float)
    flow=f.flow3.to_numpy(float); out=np.zeros(len(f),bool); stop=np.full(len(f),np.nan); setup_index=np.full(len(f),-1,int)
    pending=None
    for i in range(len(f)):
        required_known=True
        if family in ('crowded_long_unwind','short_cover_exhaustion'):
            required_known=bool(np.isfinite(f.oi6.iloc[i]))
        if family=='crowded_long_unwind': required_known &= bool(np.isfinite(f.oi24.iloc[i]) and np.isfinite(f.funding.iloc[i]))
        if not allowed[i] or not required_known:
            pending=None; continue
        if pending is not None:
            j,ceiling=pending
            if i-j>3 or c[i]>ceiling: pending=None
            elif c[i]<l[j] and c[i]<o[i] and flow[i]<0:
                out[i]=True; stop[i]=max(ceiling,h[i]); setup_index[i]=j; pending=None; continue
        if pending is None and bool(setup.iloc[i]):
            pending=(i,float(np.max(h[max(0,i-2):i+1])))
    return pd.DataFrame(dict(signal=out,setup_high=stop,setup_index=setup_index),index=f.index)
