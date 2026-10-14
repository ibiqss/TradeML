"""Classic indicator sweep: 18 standard-parameter rules x 1h/4h/1d x LONG/SHORT legs (exploration, not evidence).

Rules and pass criteria fixed in analysis/strategy_factory/ideas/indicator_sweep_20261012/HYPOTHESES.md
(commit e745778a) before this tool was run. The signal is known at its bar close and applied from the next
hourly bar; 1x notional per coin, 10 bps per side, settled funding; 3 coins equal weight; alpha vs the
equal-weight 3-coin market, Newey-West t (5 lags), BH over all 108 tests.

Usage: python tools/indicator_sweep.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261011"
SYMBOLS = ("BTC", "ETH", "SOL")
LOAD_START, EVAL, END = "2022-01-01", ("2022-03-01", "2026-10-11"), "2026-10-11"
HALVES = {"H1": ("2022-03-01", "2024-07-01"), "H2": ("2024-07-01", "2026-10-11")}
TIMEFRAMES = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}
COST = 10.0 / 1e4
NORMAL = __import__("statistics").NormalDist()


def load(symbol):
    d = pd.read_parquet(SNAP / f"historical/{symbol}USDT_1h.parquet", columns=["timestamp", "open", "high", "low", "close", "volume"])
    d.index = pd.to_datetime(d["timestamp"], utc=True)
    d = d.sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
    d = d[(d.index >= pd.Timestamp(LOAD_START, tz="UTC")) & (d.index < pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1))]
    f = pd.read_parquet(SNAP / f"futures_context/{symbol}USDT_funding.parquet")
    f.index = pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")
    rate = f["funding_rate"].astype(float).groupby(level=0).sum()
    return d, rate


def bars(hourly, tf):
    if tf == "1h":
        return hourly
    rule = {"4h": "4h", "1d": "1D"}[tf]
    return hourly.resample(rule, label="left", closed="left").agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna()


def latch(el, es, xl, xs):
    """Stateful position: enter long/short on el/es, flat on the matching exit; opposite entry flips."""
    out, state = np.zeros(len(el)), 0.0
    for i, (a, b, c, d) in enumerate(zip(el, es, xl, xs)):
        if state == 0:
            state = 1.0 if a else -1.0 if b else 0.0
        elif state == 1:
            state = -1.0 if b else 0.0 if c else 1.0
        else:
            state = 1.0 if a else 0.0 if d else -1.0
        out[i] = state
    return out


def wilder(x, n):
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def atr(b, n):
    prev = b["close"].shift(1)
    tr = pd.concat([b["high"] - b["low"], (b["high"] - prev).abs(), (b["low"] - prev).abs()], axis=1).max(axis=1)
    return wilder(tr, n)


def rsi(c, n=14):
    d = c.diff()
    up, down = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / down)


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def sign_or_zero(x):
    return np.sign(x).fillna(0.0).to_numpy()


def supertrend(b, n=10, k=3.0):
    a = atr(b, n).to_numpy()
    hl2 = ((b["high"] + b["low"]) / 2).to_numpy()
    c = b["close"].to_numpy()
    out, up_band, dn_band, direction = np.zeros(len(c)), np.nan, np.nan, 0.0
    for i in range(len(c)):
        if not np.isfinite(a[i]):
            continue
        bu, bl = hl2[i] + k * a[i], hl2[i] - k * a[i]
        if np.isfinite(dn_band) and c[i - 1] > dn_band:
            bl = max(bl, dn_band)
        if np.isfinite(up_band) and c[i - 1] < up_band:
            bu = min(bu, up_band)
        if direction == 0:
            direction = 1.0 if c[i] > hl2[i] else -1.0
        elif direction == 1 and c[i] < bl:
            direction = -1.0
        elif direction == -1 and c[i] > bu:
            direction = 1.0
        up_band, dn_band = bu, bl
        out[i] = direction
    return out


def psar(b, step=0.02, cap=0.2):
    h, l = b["high"].to_numpy(), b["low"].to_numpy()
    out = np.zeros(len(h))
    if len(h) < 3:
        return out
    trend, sar, ep, af = 1.0, l[0], h[0], step
    for i in range(1, len(h)):
        sar = sar + af * (ep - sar)
        if trend == 1:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                trend, sar, ep, af = -1.0, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, cap)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                trend, sar, ep, af = 1.0, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, cap)
        out[i] = trend if i >= 5 else 0.0
    return out


def rules(b):
    c, h, l, v = b["close"], b["high"], b["low"], b["volume"]
    out = {}
    r = rsi(c)
    out["RSI_MR"] = latch(r < 30, r > 70, r > 50, r < 50)
    out["RSI_MOM"] = sign_or_zero(r - 50)
    macd = ema(c, 12) - ema(c, 26)
    out["MACD"] = sign_or_zero(macd - ema(macd, 9))
    ma, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    out["BB_MR"] = latch(c < ma - 2 * sd, c > ma + 2 * sd, c >= ma, c <= ma)
    out["BB_BRK"] = latch(c > ma + 2 * sd, c < ma - 2 * sd, c <= ma, c >= ma)
    out["EMA_20_50"] = sign_or_zero(ema(c, 20) - ema(c, 50))
    out["EMA_50_200"] = sign_or_zero(ema(c, 50) - ema(c, 200))
    k = ((c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()) * 100).rolling(3).mean()
    out["STOCH_MR"] = latch(k < 20, k > 80, k > 50, k < 50)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr14 = atr(b, 14)
    pdi, mdi = 100 * wilder(plus_dm, 14) / tr14, 100 * wilder(minus_dm, 14) / tr14
    adx = wilder(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    out["ADX_DI"] = np.where(adx > 25, np.sign(pdi - mdi), 0.0)
    out["ADX_DI"] = np.nan_to_num(out["ADX_DI"])
    hh20, ll20, hh10, ll10 = (x.shift(1) for x in (h.rolling(20).max(), l.rolling(20).min(), h.rolling(10).max(), l.rolling(10).min()))
    out["DONCHIAN_20"] = latch(c > hh20, c < ll20, c < ll10, c > hh10)
    out["SUPERTREND"] = supertrend(b)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a, span_b = ((tenkan + kijun) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bottom = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    out["ICHIMOKU"] = np.where(c > top, 1.0, np.where(c < bottom, -1.0, 0.0))
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (tp - tp.rolling(20).mean()) / (0.015 * mad)
    out["CCI"] = latch(cci > 100, cci < -100, cci < 0, cci > 0)
    e20, a10 = ema(c, 20), atr(b, 10)
    out["KELTNER_BRK"] = latch(c > e20 + 2 * a10, c < e20 - 2 * a10, c <= e20, c >= e20)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    out["OBV"] = sign_or_zero(obv - ema(obv, 20))
    vwap = (tp * v).rolling(24).sum() / v.rolling(24).sum()
    s24 = c.rolling(24).std()
    out["VWAP_MR"] = latch(c < vwap - 2 * s24, c > vwap + 2 * s24, c >= vwap, c <= vwap)
    out["PSAR"] = psar(b)
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min())
    out["WILLR_MR"] = latch(wr < -80, wr > -20, wr > -50, wr < -50)
    return {k: pd.Series(np.nan_to_num(np.asarray(x, dtype=float)), index=b.index) for k, x in out.items()}


def leg_pnl(pos, ret, fund_next):
    """Hourly net PnL of one leg: position of bar h earns bar h's return, pays turnover cost and funding settled at its close."""
    return pos * ret - pos.diff().abs().fillna(pos.abs()) * COST - pos * fund_next


def nw_alpha(y, x, lags=5):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    return float(beta[0]), float(beta[1]), float(beta[0] / math.sqrt(cov[0, 0])) if cov[0, 0] > 0 else 0.0


def sharpe(x):
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0


def cut(x, w):
    return x[(x.index >= pd.Timestamp(w[0], tz="UTC")) & (x.index < pd.Timestamp(w[1], tz="UTC"))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    daily = {}  # (rule, tf, leg) -> list of per-coin daily pnl
    market = []
    for s in SYMBOLS:
        hourly, rate = load(s)
        ret = hourly["close"].pct_change().fillna(0.0)
        fund_next = rate.reindex(hourly.index + pd.Timedelta(hours=1)).fillna(0.0).to_numpy()
        fund_next = pd.Series(fund_next, index=hourly.index)  # funding settled at the close of bar h
        market.append(hourly["close"].resample("1D").last().pct_change())
        for tf, delta in TIMEFRAMES.items():
            b = bars(hourly, tf)
            for name, pos in rules(b).items():
                known = pd.Series(pos.to_numpy(), index=pos.index + delta)  # known at the bar close
                hpos = known.reindex(hourly.index, method="ffill").fillna(0.0)
                for leg, p in (("LONG", hpos.clip(lower=0)), ("SHORT", hpos.clip(upper=0))):
                    pnl = leg_pnl(p, ret, fund_next).resample("1D").sum()
                    daily.setdefault((name, tf, leg), []).append(dict(pnl=pnl, exposure=float(p.abs().mean()), turns=float(p.diff().abs().sum())))
        print(s, "done", flush=True)
    mkt = cut(pd.concat(market, axis=1).mean(axis=1).dropna(), EVAL)
    rows, staged_raw = [], []
    for (name, tf, leg), parts in daily.items():
        y = cut(pd.concat([p["pnl"] for p in parts], axis=1).mean(axis=1), EVAL).reindex(mkt.index).fillna(0.0)
        a, beta, t = nw_alpha(y.to_numpy(), mkt.to_numpy())
        halves = {}
        for hk, hw in HALVES.items():
            yh, mh = cut(y, hw), cut(mkt, hw)
            ah, _, th = nw_alpha(yh.to_numpy(), mh.to_numpy())
            halves[hk] = dict(alpha_bps_day=round(ah * 1e4, 2), alpha_t=round(th, 2), sharpe=round(sharpe(yh), 2))
        years = (len(y) / 365)
        rows.append(dict(rule=name, tf=tf, leg=leg, annual_pct=round(float(y.mean() * 365 * 100), 2), sharpe=round(sharpe(y), 2),
                         alpha_annual_pct=round(a * 365 * 100, 2), beta=round(beta, 3), alpha_t=round(t, 2),
                         p=float(2 * (1 - NORMAL.cdf(abs(t)))), exposure=round(float(np.mean([p["exposure"] for p in parts])), 3),
                         turnover_per_year=round(float(np.mean([p["turns"] for p in parts])) / years, 1), halves=halves))
        staged_raw.append(dict(id=f"{name}|{tf}|{leg}", params=dict(rule=name, tf=tf, leg=leg), mean_net_bps=a * 1e4, n_obs=len(y),
                               se_bps=abs(a / t) * 1e4 if t else None, se_method="newey_west",
                               cost_bps=float(np.mean([p["turns"] for p in parts])) / years * COST * 1e4 / 365))
    q = adjusted_pvalues({str(i): r["p"] for i, r in enumerate(rows)}, method="BH")
    for i, r in enumerate(rows):
        r["q_bh"] = round(float(q[str(i)]), 4)
        r["passed"] = bool(r["alpha_t"] >= 2 and r["q_bh"] <= 0.10 and all(r["halves"][h]["alpha_bps_day"] > 0 and r["halves"][h]["sharpe"] > 0 for h in HALVES))
    rows.sort(key=lambda r: -r["alpha_t"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "indicator_sweep.json").write_text(json.dumps(dict(schema_version="indicator_sweep_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        hypotheses_commit="e745778a", tests=len(rows), passed=[f"{r['rule']}/{r['tf']}/{r['leg']}" for r in rows if r["passed"]], rows=rows), indent=1), encoding="utf-8")
    lines = [f"# İndikatör taraması ({len(rows)} test, 2022-03 → 2026-10) — geçen: {sum(r['passed'] for r in rows)}", "",
             "| kural | tf | bacak | yıllık % | Sharpe | alpha %/yıl | beta | alpha t | q | H1 α t | H2 α t | maruziyet | dönüş/yıl |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['rule']} | {r['tf']} | {r['leg']} | {r['annual_pct']} | {r['sharpe']} | {r['alpha_annual_pct']} | {r['beta']} | {r['alpha_t']} | "
                     f"{r['q_bh']} | {r['halves']['H1']['alpha_t']} | {r['halves']['H2']['alpha_t']} | {r['exposure']} | {r['turnover_per_year']} |")
    (out / "indicator_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from research.validation.staged_gates import staged_hook
    staged_hook(out, "indicator_sweep", staged_raw, campaign="indicator_sweep", family="indicator_rules", window=EVAL, cost_bps=COST * 1e4)
    print("\n".join(lines[:40]))


def staged_candidates(rows):
    """Fallback from saved rows: SE derived from the rounded Newey-West t (APPROXIMATE)."""
    days = (pd.Timestamp(EVAL[1]) - pd.Timestamp(EVAL[0])).days
    out = []
    for r in rows:
        m = r["alpha_annual_pct"] * 100 / 365
        out.append(dict(id=f"{r['rule']}|{r['tf']}|{r['leg']}", params=dict(rule=r["rule"], tf=r["tf"], leg=r["leg"]), mean_net_bps=m,
                        se_bps=abs(m / r["alpha_t"]) if r["alpha_t"] else None, n_obs=days, cost_bps=r["turnover_per_year"] * COST * 1e4 / 365, se_method="derived_newey_west_t"))
    return out


if __name__ == "__main__":
    main()
