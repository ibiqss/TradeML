"""Shared 5-minute strategy lab: causal 5m frame with higher-timeframe context, and a trade simulator with stops/targets/trailing.

Timing contract
- Row i is the 5m bar that opens at index[i] and closes at index[i] + 5m. Everything in row i (OHLCV, taker flow, OI snapshot,
  context columns) is known at that close. A signal on row i fills at open[i + 1].
- OI / ratio metrics: snapshot create_time T is treated as known at T + 5m (same rule as tools/crowd_5m.py) and placed on the
  bar opening at T; forward-filled at most 2 bars.
- Daily context (prior-day high/low, daily SMA200 side, CROWD_MA200 weight) only uses days/hours completed before the bar closes.

Simulator (simulate)
- One position per coin; signals while in a position are ignored. Entry = open[i+1] (taker).
- Each held bar: stop is checked before target (if both inside the same bar the stop wins); a stop gapped through fills at the
  bar open. Targets fill at the target price as limit orders (maker fee). Trailing stop updates on bar close (ATR multiple)
  and applies from the next bar. Optional exit signal closes at the next open. Time exit at close of bar entry + max_hold - 1.
- Costs per side: taker 10 bps (5 fee + 5 slippage), maker 2 bps. Funding paid for every 00/08/16 UTC settlement held through.
Exploration tooling, not evidence.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SNAP = ROOT / "data/snapshots/refresh_20261011"
SYMBOLS = ("BTC", "ETH", "SOL")
START = pd.Timestamp("2022-01-01", tz="UTC")
SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
TEST = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
L3 = (pd.Timestamp("2026-07-11", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
WINDOWS = dict(selection=SEL, test=TEST, last3=L3)
TAKER, MAKER = 0.0010, 0.0002
FIVE = pd.Timedelta(minutes=5)
NORMAL = __import__("statistics").NormalDist()


def _utc(values):
    t = pd.to_datetime(values)
    return t.dt.tz_localize("UTC") if getattr(t.dt, "tz", None) is None else t.dt.tz_convert("UTC")


def load(s, crowd=True):
    """Causal 5m frame for coin s (index = bar open time, UTC) with flow, OI, intraday and daily context columns."""
    p = pd.read_parquet(SNAP / f"historical/{s}USDT_5m.parquet")
    p.index = _utc(p["timestamp"])
    p = p[p.index >= START].sort_index()
    p = p[~p.index.duplicated(keep="last")]
    f = p[["open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_volume", "delta_volume"]].astype(float)
    idx = f.index
    m = pd.read_parquet(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet")
    m.index = _utc(m["create_time"]).dt.floor("5min")
    m = m[~m.index.duplicated(keep="last")].sort_index()
    for col, name in (("sum_open_interest", "oi"), ("count_long_short_ratio", "crowd_ratio"), ("sum_toptrader_long_short_ratio", "top_ratio"),
                      ("sum_taker_long_short_vol_ratio", "taker_ls")):
        f[name] = m[col].astype(float).reindex(idx, method="ffill", limit=2)
    c, h, l = f["close"], f["high"], f["low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["ret1"] = np.log(c).diff()
    f["rv288"] = f["ret1"].rolling(288, min_periods=144).std()
    day = idx.floor("D")
    f["day"] = day
    f["hour"] = idx.hour + idx.minute / 60.0 + 5 / 60.0  # hour of the bar close
    tp = (h + l + c) / 3
    f["vwap_day"] = (tp * f["volume"]).groupby(day).cumsum() / f["volume"].groupby(day).cumsum()
    dev = (tp - f["vwap_day"]) ** 2
    f["vwap_sd"] = np.sqrt((dev * f["volume"]).groupby(day).cumsum() / f["volume"].groupby(day).cumsum())
    f["day_open"] = f["open"].groupby(day).transform("first")
    f["day_high_sofar"] = h.groupby(day).cummax()
    f["day_low_sofar"] = l.groupby(day).cummin()
    d = f.groupby(day).agg(o=("open", "first"), hi=("high", "max"), lo=("low", "min"), cl=("close", "last"), v=("volume", "sum"))
    f["pdh"], f["pdl"], f["pdc"] = (d["hi"].shift(1).reindex(day).to_numpy(), d["lo"].shift(1).reindex(day).to_numpy(),
                                    d["cl"].shift(1).reindex(day).to_numpy())
    f["pd_range"] = f["pdh"] - f["pdl"]
    sma200 = d["cl"].rolling(200, min_periods=60).mean()
    f["daily_trend"] = np.sign(d["cl"] - sma200).shift(1).reindex(day).to_numpy()  # last completed day vs its SMA200
    f["ret_20d"] = np.log(d["cl"] / d["cl"].shift(20)).shift(1).reindex(day).to_numpy()
    f["daily_atr_pct"] = ((d["hi"] - d["lo"]) / d["cl"]).rolling(14).mean().shift(1).reindex(day).to_numpy()
    asia = f[(idx.hour < 8)].groupby(day[idx.hour < 8]).agg(ah=("high", "max"), al=("low", "min"))
    known_asia = idx.hour >= 8
    f["asia_high"] = np.where(known_asia, asia["ah"].reindex(day).to_numpy(), np.nan)
    f["asia_low"] = np.where(known_asia, asia["al"].reindex(day).to_numpy(), np.nan)
    h1 = c.resample("1h", label="left").last()
    ema_fast, ema_slow = h1.ewm(span=20, adjust=False).mean(), h1.ewm(span=50, adjust=False).mean()
    # an hourly value labelled H is complete at H + 1h -> usable from the 5m bar opening at H + 55m
    f["h1_trend"] = np.sign(ema_fast - ema_slow).reindex(idx + FIVE - pd.Timedelta(hours=1), method="ffill").to_numpy()
    f["fund_rate"] = funding_at_bars(s, idx)
    if crowd:
        f["crowd_w"] = crowd_weight(s, idx)
    return f


def funding_at_bars(s, idx):
    """Funding rate settled at the close of each 5m bar (0 elsewhere)."""
    fr = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet")
    t = _utc(fr["timestamp"]).dt.floor("5min") - FIVE  # settlement at T is paid by positions open over the bar ending at T
    rate = pd.Series(fr["funding_rate"].astype(float).to_numpy(), index=t).groupby(level=0).sum()
    return rate.reindex(idx).fillna(0.0).to_numpy()


_CROWD = {}


def crowd_weight(s, idx):
    """CROWD_MA200 daily weight (tools/crowd_basket.py), as-of each 5m bar close."""
    if not _CROWD:
        sys.path.insert(0, str(ROOT / "tools"))
        import combo_context_study as cc
        import crowd_basket as cb
        frames, _ = cc.build()
        for sym in SYMBOLS:
            fr = frames[sym]
            w = pd.Series(cb.crowd_ma200(fr), index=fr.index)
            _CROWD[sym] = w.where(fr.index.hour == 0).ffill()
    w = _CROWD[s]
    return w.reindex(idx + FIVE, method="ffill").to_numpy()


@numba.njit(cache=True)
def _sim(o, h, l, c, atr, fund, side_sig, stop_px, tgt_px, trail_mult, exit_sig, max_hold, taker, maker):
    n = len(o)
    out = np.full((n, 8), np.nan)  # entry_i, exit_i, side, entry_px, exit_px, gross, cost, reason
    k = 0
    i = 0
    while i < n - 1:
        sd = side_sig[i]
        if sd == 0 or not np.isfinite(o[i + 1]):
            i += 1
            continue
        e = i + 1
        ep = o[e]
        stop = stop_px[i]
        tgt = tgt_px[i]
        if np.isfinite(stop) and (sd > 0 and stop >= ep or sd < 0 and stop <= ep):
            i += 1  # stop already through at entry: skip
            continue
        fsum = 0.0
        xp = np.nan
        xi = -1
        reason = 0.0  # 1 stop, 2 target, 3 exit signal, 4 time
        exit_cost = taker
        j = e
        while j < n:
            if np.isfinite(stop):
                if sd > 0 and l[j] <= stop:
                    xp = min(o[j], stop) if j > e else stop
                    xi, reason = j, 1.0
                    break
                if sd < 0 and h[j] >= stop:
                    xp = max(o[j], stop) if j > e else stop
                    xi, reason = j, 1.0
                    break
            if np.isfinite(tgt):
                if sd > 0 and h[j] >= tgt:
                    xp = max(o[j], tgt) if j > e else tgt
                    xi, reason, exit_cost = j, 2.0, maker
                    break
                if sd < 0 and l[j] <= tgt:
                    xp = min(o[j], tgt) if j > e else tgt
                    xi, reason, exit_cost = j, 2.0, maker
                    break
            fsum += fund[j]
            if j - e + 1 >= max_hold:
                xp, xi, reason = c[j], j, 4.0
                break
            if exit_sig[j] != 0 and j + 1 < n:
                xp, xi, reason = o[j + 1], j + 1, 3.0
                break
            if trail_mult > 0 and np.isfinite(atr[j]):
                if sd > 0:
                    cand = c[j] - trail_mult * atr[j]
                    if not np.isfinite(stop) or cand > stop:
                        stop = cand
                else:
                    cand = c[j] + trail_mult * atr[j]
                    if not np.isfinite(stop) or cand < stop:
                        stop = cand
            j += 1
        if xi < 0:
            break
        gross = sd * (xp / ep - 1.0)
        out[k, 0], out[k, 1], out[k, 2], out[k, 3], out[k, 4] = e, xi, sd, ep, xp
        out[k, 5], out[k, 6], out[k, 7] = gross, taker + exit_cost + sd * fsum, reason
        k += 1
        i = xi  # the next signal can be read at the close of the exit bar (fills at its next open)
    return out[:k]


REASONS = {1.0: "stop", 2.0: "target", 3.0: "exit_signal", 4.0: "time"}


def simulate(f, side, stop_px=None, tgt_px=None, trail_mult=0.0, exit_sig=None, max_hold=48, taker=TAKER, maker=MAKER, symbol=""):
    """Run signals through the trade simulator. side: +1/-1/0 per bar (signal at that bar's close).
    stop_px / tgt_px: absolute price levels per signal bar (NaN = none). Returns a trades DataFrame."""
    n = len(f)
    side = np.nan_to_num(np.asarray(side, dtype=np.float64))
    stop_px = np.full(n, np.nan) if stop_px is None else np.asarray(stop_px, dtype=np.float64)
    tgt_px = np.full(n, np.nan) if tgt_px is None else np.asarray(tgt_px, dtype=np.float64)
    exit_sig = np.zeros(n) if exit_sig is None else np.nan_to_num(np.asarray(exit_sig, dtype=np.float64))
    a = _sim(f["open"].to_numpy(float), f["high"].to_numpy(float), f["low"].to_numpy(float), f["close"].to_numpy(float),
             f["atr14"].to_numpy(float), f["fund_rate"].to_numpy(float), side, stop_px, tgt_px, float(trail_mult), exit_sig,
             int(max_hold), float(taker), float(maker))
    idx = f.index
    t = pd.DataFrame(dict(entry_t=idx[a[:, 0].astype(int)], exit_t=idx[a[:, 1].astype(int)] + FIVE, side=a[:, 2], entry_px=a[:, 3],
                          exit_px=a[:, 4], gross=a[:, 5], cost=a[:, 6], reason=[REASONS[x] for x in a[:, 7]],
                          bars=(a[:, 1] - a[:, 0] + 1).astype(int)))
    t["net"] = t["gross"] - t["cost"]
    t["symbol"] = symbol
    return t


def trade_stats(t, window):
    x = t[(t["entry_t"] >= window[0]) & (t["entry_t"] < window[1])]
    if len(x) < 3:
        return dict(n=int(len(x)))
    net = x["net"].to_numpy()
    days = x["entry_t"].dt.floor("D").to_numpy()
    r = pd.Series(net - net.mean(), index=days).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(net) ** 2 * len(r) / max(len(r) - 1, 1)
    tt = float(net.mean() / math.sqrt(var)) if var > 0 else 0.0
    wins, losses = net[net > 0], net[net <= 0]
    return dict(n=int(len(x)), net_bps=round(float(net.mean() * 1e4), 2), gross_bps=round(float(x["gross"].mean() * 1e4), 2),
                win=round(float((net > 0).mean()), 3), avg_win_bps=round(float(wins.mean() * 1e4), 1) if len(wins) else None,
                avg_loss_bps=round(float(losses.mean() * 1e4), 1) if len(losses) else None,
                pf=round(float(wins.sum() / -losses.sum()), 2) if len(losses) and losses.sum() < 0 else None,
                t=round(tt, 2), p=float(2 * (1 - NORMAL.cdf(abs(tt)))), avg_bars=round(float(x["bars"].mean()), 1),
                exits={k: int(v) for k, v in x["reason"].value_counts().items()})


def book(trades, notional=1 / 3):
    """Daily equity returns: each coin trades notional x equity per position (default 1/3), PnL booked on the exit day."""
    if len(trades) == 0:
        return pd.Series(dtype=float)
    pnl = trades.assign(d=trades["exit_t"].dt.floor("D")).groupby("d")["net"].sum() * notional
    full = pd.date_range(SEL[0], TEST[1], freq="D", tz="UTC")
    return pnl.reindex(full).fillna(0.0)


def book_stats(d, window):
    x = d[(d.index >= window[0]) & (d.index < window[1])]
    if len(x) == 0 or x.std() == 0:
        return dict(total_pct=0.0, sharpe=0.0, max_dd_pct=0.0)
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)})


def evaluate(trades, notional=1 / 3):
    d = book(trades, notional)
    return {w: dict(trades=trade_stats(trades, rng), book=book_stats(d, rng)) for w, rng in WINDOWS.items()}


def works(ev, mode=None):
    """Admission rule. Legacy (default): selection net > 0 with t >= 2 and >= 100 trades, test net > 0.
    TRADEBOTU_GATE_MODE=staged (or mode="staged"): True when the selection window classifies as DISCOVERED or
    REQUIRES_VALIDATION (research/validation/staged_gates.py); the reused test window is not used for acceptance."""
    from research.validation.staged_gates import DISCOVERED, REQUIRES_VALIDATION, gate_mode
    if gate_mode(mode) == "staged":
        return classify(ev)["status"] in (DISCOVERED, REQUIRES_VALIDATION)
    s, t = ev["selection"]["trades"], ev["test"]["trades"]
    return bool(s.get("n", 0) >= 100 and s.get("net_bps", -1) > 0 and s.get("t", 0) >= 2 and t.get("n", 0) >= 20 and t.get("net_bps", -1) > 0)


def classify(ev, cost_bps=2e4 * TAKER):
    """Staged discovery status of the selection window (no minimum trade count; uses the day-clustered t as the
    standard error). The test window is reported but, being previously inspected, is never acceptance evidence."""
    from research.validation.staged_gates import discovery_status
    s = ev["selection"]["trades"]
    n, net, t = s.get("n", 0), s.get("net_bps"), s.get("t")
    se = abs(net / t) if net is not None and t not in (None, 0) else None
    # Derived from rounded summary statistics: flagged APPROXIMATE (never auto-promoted). Prefer classify_trades().
    out = discovery_status(mean_net_bps=net, cost_bps=cost_bps, n_obs=n, se_bps=se, se_method="derived_day_cluster_t")
    out["test_window_diagnostic"] = ev.get("test", {}).get("trades")
    return out


def classify_trades(trades, window=SEL, cost_bps=2e4 * TAKER):
    """Staged discovery status from the raw trade ledger: trades whose holding windows overlap (any coin) form one
    independent cluster, and the cluster-robust standard error uses those clusters."""
    from research.validation.staged_gates import cluster_se, discovery_status, interval_clusters
    x = trades[(trades["entry_t"] >= window[0]) & (trades["entry_t"] < window[1])].sort_values("entry_t")
    net = x["net"].to_numpy() * 1e4
    if len(net) < 2:
        return discovery_status(mean_net_bps=float(net.mean()) if len(net) else None, cost_bps=cost_bps, n_obs=len(net), se_bps=None)
    cid = interval_clusters(x["entry_t"].to_numpy(), x["exit_t"].to_numpy())
    se, G = cluster_se(net, cid)
    return discovery_status(mean_net_bps=float(net.mean()), cost_bps=cost_bps, n_obs=len(net), se_bps=se, effective_n=G, se_method="interval_cluster")


def plateau_pick(points, key=lambda v: v["selection"]["trades"].get("t", -9), dims=None):
    """points: {index_tuple: eval}. Score = median of the point and its +-1 neighbours along each grid dimension."""
    def score(ix):
        vals = [key(points[ix])]
        for k in range(len(ix)):
            for st in (-1, 1):
                nb = list(ix)
                nb[k] += st
                nb = tuple(nb)
                if nb in points:
                    vals.append(key(points[nb]))
        return float(np.median(vals))
    best = max(points, key=score)
    return best, score(best)
