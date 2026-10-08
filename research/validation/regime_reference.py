"""Separate native-clock regime arithmetic; no production feature evaluation."""
import numpy as np
import pandas as pd


def reference_regimes(source):
    prices = np.array([float(v) if isinstance(v, (int, float, np.number)) and
                       not isinstance(v, (bool, np.bool_)) and np.isfinite(v) and v > 0
                       else np.nan for v in source.value])
    n = len(prices)
    returns = np.full(n, np.nan)
    returns[1:] = prices[1:] / prices[:-1] - 1
    fast, score, volatility = (np.full(n, np.nan) for _ in range(3))
    for i in range(23, n):
        fast[i] = np.mean(prices[i-23:i+1])
        if i >= 24:
            volatility[i] = np.std(returns[i-23:i+1], ddof=1)
        if i >= 168:
            denom = np.std(returns[i-167:i+1], ddof=1) * 24.**.5
            if denom > 0:
                score[i] = (fast[i] / np.mean(prices[i-167:i+1]) - 1) / denom
    stamps = np.array([pd.Timestamp(t).value for t in source.observed_at], dtype=np.int64)
    direction, vol_code, ratio = (np.full(n, np.nan) for _ in range(3))
    for i in range(744, n):
        window = prices[i-744:i+1]
        clocks = stamps[i-744:i+1]
        if not np.isfinite(window).all() or (clocks % (3600*10**9)).any() or not (np.diff(clocks) == 3600*10**9).all():
            continue
        baseline = np.mean(volatility[i-720:i])
        if not np.isfinite(score[i]) or not np.isfinite(baseline) or baseline <= 0:
            continue
        ratio[i] = volatility[i] / baseline
        states = [1 if score[j] >= .5 and fast[j] > fast[j-24] else
                  -1 if score[j] <= -.5 and fast[j] < fast[j-24] else 0 for j in range(i-2, i+1)]
        direction[i] = states[0] if states[0] == states[1] == states[2] else 0
        vol_code[i] = float(ratio[i] > 1.5)
    return pd.DataFrame(dict(direction_code=direction, volatility_code=vol_code,
                            regime_code=(direction+1)*2+vol_code))
