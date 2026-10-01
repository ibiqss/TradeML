"""New research mechanisms; do not replace any of the five legacy identities.

One pending setup per symbol, first confirmation only, three-bar expiry.
All setup and confirmation arithmetic uses closed candles only.
"""
import numpy as np
import pandas as pd

KINDS=('failed_auction','breakdown_retest')
VARIANTS=tuple(dict(lookback=l,horizon=h) for l in (24,48) for h in (24,48))


def signals(frame,kind,lookback,eligible=None):
    if kind not in KINDS or lookback not in (24,48): raise ValueError('Unknown frozen mechanism')
    f=frame
    if not isinstance(f.index,pd.DatetimeIndex) or f.index.tz is None or f.index.has_duplicates or not f.index.is_monotonic_increasing:
        raise ValueError('Ordered unique timezone-aware candles required')
    needed=['open','high','low','close','volume','atr_14']
    if not np.isfinite(f[needed].to_numpy(dtype=float)).all(): raise ValueError('Finite prices and ATR required')
    if (f[['open','high','low','close']]<=0).any().any() or (f.volume<0).any(): raise ValueError('Invalid candle values')
    if ((f.high<f[['open','low','close']].max(axis=1))|(f.low>f[['open','high','close']].min(axis=1))).any(): raise ValueError('Invalid OHLC envelope')
    prior_hi=f.high.rolling(lookback,min_periods=lookback).max().shift(1).to_numpy()
    prior_lo=f.low.rolling(lookback,min_periods=lookback).min().shift(1).to_numpy()
    consecutive=f.index.to_series().diff().eq(pd.Timedelta(hours=1))
    continuous=consecutive.rolling(lookback,min_periods=lookback).sum().eq(lookback).to_numpy()
    o,h,l,c,a=(f[k].to_numpy(dtype=float) for k in ('open','high','low','close','atr_14'))
    fired=np.zeros(len(f),dtype=bool); stops=np.full(len(f),np.nan)
    setup_at=np.full(len(f),-1,dtype=int); pending=None
    allowed=np.ones(len(f),dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
    if len(allowed)!=len(f): raise ValueError('Eligibility alignment mismatch')
    for i in range(lookback,len(f)):
        if not continuous[i] or a[i]<=0 or not allowed[i]:
            pending=None; continue
        if pending is not None:
            j,level,ceiling=pending
            if i-j>3 or c[i]>ceiling:
                pending=None
            else:
                if kind=='failed_auction':
                    confirmed=c[i]<l[j] and c[i]<o[i]
                else:
                    confirmed=h[i]>=level and c[i]<level and c[i]<o[i]
                if confirmed:
                    fired[i]=True; stops[i]=max(ceiling,h[i]); setup_at[i]=j
                    pending=None
                    continue
        if pending is None:
            if kind=='failed_auction' and h[i]>prior_hi[i] and c[i]<prior_hi[i]:
                pending=(i,prior_hi[i],h[i])
            elif kind=='breakdown_retest' and c[i]<prior_lo[i] and c[i]<o[i]:
                pending=(i,prior_lo[i],h[i])
    return pd.DataFrame(dict(signal=fired,setup_stop=stops,setup_index=setup_at),index=f.index)
