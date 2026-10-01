"""Separate raw-file reference for the frozen transition short ranker.

Does not import canonical feature, regime, target, signal or replay functions.
Shares a frozen fitted model as PARAMETERS, not its predict implementation.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def raw_features(root, symbols=("BTC", "ETH", "SOL"), *, available_at=None):
    root = Path(root)
    def read(folder, name):
        x = pd.read_parquet(root / folder / name)
        time = "timestamp" if "timestamp" in x else "create_time"
        x = x.set_index(pd.to_datetime(x[time], utc=True)).drop(columns=time).sort_index()
        if available_at is not None:
            # Hourly files carry candle-open labels; metrics carry observations.
            limit = pd.Timestamp(available_at)
            x = x.loc[x.index < limit]
        return x
    def ratio(a, b):
        return (a / b.replace(0., np.nan)).replace([np.inf, -np.inf], np.nan)
    result, labels = {}, {}
    for symbol in symbols:
        key = symbol + "USDT"
        f = read("data/historical", key + "_1h.parquet")
        m = read("data/microstructure", key + "_aggtrades_1h.parquet").reindex(f.index)
        oi = read("data/futures_context", key + "_metrics_5m.parquet")
        oi_col = "sum_open_interest" if "sum_open_interest" in oi else "open_interest"
        interest = oi[oi_col].resample("1h").last()
        direct = read("data/futures_context", key + "_open_interest_1h.parquet")
        direct_col = "sum_open_interest" if "sum_open_interest" in direct else "open_interest"
        interest = direct[direct_col].combine_first(interest).reindex(f.index)
        funding = read("data/futures_context", key + "_funding.parquet")["funding_rate"].reindex(f.index, method="ffill")
        c, h, l = f.close, f.high, f.low
        tr = pd.Series(np.maximum.reduce([(h-l).to_numpy(), (h-c.shift()).abs().fillna(0).to_numpy(), (l-c.shift()).abs().fillna(0).to_numpy()]), index=f.index)
        atr = tr.rolling(14).mean()
        atr_pct = ratio(atr, c)
        rank = atr_pct.rolling(240, min_periods=120).rank(pct=True)
        efficiency = ratio((c-c.shift(96)).abs(), c.diff().abs().rolling(96).sum()).clip(0, 1)
        shock = ratio(tr, atr.shift())
        raw = []
        for e, r, s in zip(efficiency, rank, shock):
            if not all(np.isfinite(v) for v in (e, r, s)):
                label = "UNKNOWN"
            elif e <= .35 and r <= .65:
                label = "SIDEWAYS_LOWVOL"
            elif e <= .35 and r >= .85 and s >= 1.5:
                label = "SIDEWAYS_SHOCK"
            elif e >= .35 and r >= .85:
                label = "HIGH_VOL_TREND"
            else:
                label = "TRANSITION"
            raw.append(label)
        current, pending, count, stable = "UNKNOWN", None, 0, []
        for label in raw:
            if label == "UNKNOWN" or label == current:
                pending, count = None, 0
            elif current == "UNKNOWN":
                current, pending, count = label, None, 0
            else:
                count = count + 1 if pending == label else 1
                pending = label
                if count == 3:
                    current, pending, count = label, None, 0
            stable.append(current)
        labels[symbol] = pd.Series(stable, index=f.index)
        span = (h-l).replace(0., np.nan)
        # Preserve the raw schema's documented buy-minus-sell operation order.
        # Algebraic 2*buy-volume differs at floating tree split boundaries.
        sell_volume = f.volume - f.taker_buy_volume
        delta = ratio(f.taker_buy_volume-sell_volume, f.volume).fillna(0.)
        flow = ratio(m.agg_large_delta_quote_10k, m.agg_trade_quote_volume).fillna(delta)
        low48 = l.rolling(48).min().shift()
        high48 = h.rolling(48).max().shift()
        ema24 = c.ewm(span=24, adjust=False, min_periods=24).mean()
        ema96 = c.ewm(span=96, adjust=False, min_periods=96).mean()
        x = pd.DataFrame(index=f.index)
        x["return24"] = c.pct_change(24)
        x["range_position48"] = ratio(c-low48, high48-low48).clip(0, 1)
        x["close_location"] = ratio(c-l, span).clip(0,1).fillna(.5)
        x["rvol20"] = ratio(f.volume, f.volume.rolling(20, min_periods=5).mean()).fillna(0.)
        x["shock_ratio"], x["atr_rank_240"] = shock, rank
        x["compression_ratio96"] = ratio(atr_pct, atr_pct.shift().rolling(96, min_periods=48).median())
        x["efficiency_96"], x["flow_delta"] = efficiency, flow
        x["flow_z48"] = ratio(flow-flow.rolling(48, min_periods=24).mean(), flow.rolling(48, min_periods=24).std())
        x["delta_ratio"] = delta
        x["oi_pct_6"], x["oi_pct_24"] = interest.pct_change(6), interest.pct_change(24)
        x["funding_z_48"] = ratio(funding-funding.rolling(48, min_periods=12).mean(), funding.rolling(48, min_periods=12).std())
        x["large_delta_ratio_50k"] = ratio(m.agg_large_delta_quote_50k, m.agg_trade_quote_volume).clip(-1,1)
        x["large_sell_p95_240"] = m.agg_large_sell_quote_50k.rolling(240, min_periods=120).quantile(.95).shift()
        x["atr_pct"] = atr_pct
        x["z48"] = ratio(c-c.rolling(48).mean(), c.rolling(48).std())
        x["range"], x["range20_mean"] = span, span.rolling(20, min_periods=5).mean()
        x["close_ema24_gap"], x["ema24_ema96_gap"] = c/ema24-1., ema24/ema96-1.
        x["range_ratio"] = ratio(x["range"], x["range20_mean"])
        result[symbol] = x.replace([np.inf, -np.inf], np.nan)
    basket = pd.DataFrame({s:x.return24 for s,x in result.items()}).median(axis=1)
    for x in result.values():
        x["peer_basket_return_24"] = basket.reindex(x.index)
        x["relative_strength_24"] = x.return24-x.peer_basket_return_24
    return result, labels


def reference_predict(model, x):
    """Numeric HistGradientBoosting trees evaluated without sklearn.predict."""
    values = np.asarray(x, dtype=float)
    out = np.full(len(values), float(np.asarray(model._baseline_prediction).ravel()[0]))
    for group in model._predictors:
        nodes = group[0].nodes
        cursor = np.zeros(len(values), dtype=int)
        active = np.ones(len(values), dtype=bool)
        while active.any():
            rows = np.flatnonzero(active)
            n = nodes[cursor[rows]]
            leaf = n["is_leaf"].astype(bool)
            out[rows[leaf]] += n["value"][leaf]
            active[rows[leaf]] = False
            rows, n = rows[~leaf], n[~leaf]
            if not len(rows):
                continue
            if n["is_categorical"].any():
                raise ValueError("categorical model not supported by frozen reference")
            observed = values[rows, n["feature_idx"].astype(int)]
            left = np.where(np.isnan(observed), n["missing_go_to_left"].astype(bool), observed <= n["num_threshold"])
            cursor[rows] = np.where(left, n["left"], n["right"])
    return out


def reference_trades(frame, signals, latency, *, horizon=96):
    """Independent next-open/close-horizon fixed-notional reference ledger."""
    records, next_free = [], 0
    stamps = frame.index
    for n in np.flatnonzero(np.asarray(signals)):
        entry, end = n + 1 + latency, n + latency + horizon
        if n < next_free or end >= len(frame):
            continue
        if not ((stamps[n+1:end+1]-stamps[n:end]) == pd.Timedelta(hours=1)).all():
            continue
        a, b = float(frame.open.iloc[entry]), float(frame.close.iloc[end])
        records.append(dict(signal_time=stamps[n].isoformat(), entry_time=stamps[entry].isoformat(), exit_time=stamps[end].isoformat(), entry_price=a, exit_price=b, net_return_bps=(a-b)/a*10000-20))
        next_free = end + 1
    return records
