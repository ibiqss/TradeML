"""Combined-context study: multi-source mechanism states (A) and a walk-forward LightGBM (B).

Rules fixed in analysis/strategy_factory/ideas/combo_context_20261012/HYPOTHESES.md (commit 66303221) before
this tool was run. Exploration only, not evidence.

Time convention: every series is indexed by the moment it becomes known ("known time", hourly grid). An hourly
bar opened at T is known at T+1h; OI snapshots at their timestamp; funding settled at f is known at ceil(f, 1h);
5m metrics at create_time+5m; stablecoin day D at D+1 01:00. Decisions are taken at 4-hour known times.
2026-10-12 review fixes: as-of values older than MAX_AGE (2h; stablecoins 3 days) are missing, not carried forward;
the Coinbase premium is Coinbase X-USD / (Binance X-USDT * Coinbase USDT-USD) - 1 (data/snapshots/usdtusd_20261012).
Interpretation fixed here (the plan says "funding z"): funding z = 90-day z-score of the last 24h funding sum.

Usage: python tools/combo_context_study.py OUT_DIR [--null-draws 20] [--part A|B|AB]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402
from indicator_sweep import nw_alpha, sharpe, cut  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261011"
NEW = ROOT / "data/snapshots/newdata_20261012"
USDT_USD = ROOT / "data/snapshots/usdtusd_20261012"
MAX_AGE = pd.Timedelta(hours=2)
SYMBOLS = ("BTC", "ETH", "SOL")
START, END = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
A_HALVES = {"H1": ("2022-03-01", "2024-07-01"), "H2": ("2024-07-01", "2026-10-11")}
B_WINDOW, B_HALVES = ("2023-01-01", "2026-10-11"), {"B_H1": ("2023-01-01", "2024-11-01"), "B_H2": ("2024-11-01", "2026-10-11")}
HOUR = pd.Timedelta(hours=1)
Z_WIN, Z_MIN = 90 * 24, 30 * 24
SEED = 20261012
NORMAL = __import__("statistics").NormalDist()
GBM = dict(objective="regression", num_leaves=15, min_data_in_leaf=200, learning_rate=0.03, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED, verbose=-1, num_threads=4)
ROUNDS = 300


def _utc(values):
    t = pd.to_datetime(values)
    return t.dt.tz_localize("UTC") if getattr(t.dt, "tz", None) is None else t.dt.tz_convert("UTC")


def known(series, grid, max_age=None):
    """As-of value of a known-time indexed series on the grid; values older than max_age (default MAX_AGE) are NaN."""
    s = series[~series.index.duplicated(keep="last")].sort_index()
    union = s.index.union(grid)
    values = s.reindex(union).ffill().reindex(grid)
    seen = pd.Series(s.index, index=s.index).reindex(union).ffill().reindex(grid)
    age = pd.Series(grid, index=grid) - seen
    return values.where(age <= (MAX_AGE if max_age is None else max_age))


def z(x, win=Z_WIN, minp=Z_MIN):
    m, sd = x.rolling(win, min_periods=minp).mean(), x.rolling(win, min_periods=minp).std()
    return (x - m) / sd


def read(path, cols, time_col="timestamp", shift=pd.Timedelta(0)):
    d = pd.read_parquet(path)
    d.index = _utc(d[time_col]) + shift
    return d.sort_index()[cols].astype(float)


def funding_hourly(path, grid, accrual=False):
    """Hourly funding sum. accrual=False: indexed at known time ceil(f, 1h) (features). accrual=True: indexed at floor(f, 1h), the bar close
    the settlement belongs to (PnL): the 00:00:00.002 payment is charged to the position held over the bar ending 00:00, i.e. the one open at
    the settlement, not to the position decided at 00:00 (2026-10-19 audit F2)."""
    f = pd.read_parquet(path)
    t = _utc(f["timestamp"]).dt.floor("h") if accrual else _utc(f["timestamp"]).dt.ceil("h")
    rate = pd.Series(f["funding_rate"].astype(float).to_numpy(), index=t).groupby(level=0).sum()
    return rate.reindex(grid).fillna(0.0)


def coin_frame(s, grid, btc=None):
    perp = read(SNAP / f"historical/{s}USDT_1h.parquet", ["open", "high", "low", "close", "volume", "taker_buy_volume", "delta_volume"], shift=HOUR)
    perp = perp.reindex(grid)
    c = perp["close"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=grid)
    for h, name in ((4, "4h"), (24, "24h"), (72, "72h"), (168, "7d"), (672, "28d")):
        f[f"ret_{name}"] = np.log(c / c.shift(h))
    f["tsmom"] = sum(np.sign(c / c.shift(L * 24) - 1) for L in (7, 14, 28, 56)) / 4
    rv24, rv7, rv30, rv90 = (lr.rolling(n, min_periods=n // 2).std() for n in (24, 168, 720, 2160))
    f["rv24_rv30"], f["rv7_rv90"] = rv24 / rv30, rv7 / rv90
    daily_vol = rv30 * math.sqrt(24)
    f["dist_hi20"] = np.log(c / perp["high"].rolling(480, min_periods=240).max()) / daily_vol
    f["dist_lo20"] = np.log(c / perp["low"].rolling(480, min_periods=240).min()) / daily_vol
    f["volume_z"] = z(perp["volume"].rolling(24).sum())
    f["taker_buy_4h"] = perp["taker_buy_volume"].rolling(4).sum() / perp["volume"].rolling(4).sum()
    f["taker_buy_24h"] = perp["taker_buy_volume"].rolling(24).sum() / perp["volume"].rolling(24).sum()
    f["taker_buy_4h_med30"] = f["taker_buy_4h"].rolling(720, min_periods=240).median()
    f["delta_24h"] = perp["delta_volume"].rolling(24).sum() / perp["volume"].rolling(24).sum()
    fund = funding_hourly(SNAP / f"futures_context/{s}USDT_funding.parquet", grid)
    last_rate = fund.where(fund != 0).ffill()
    f["funding_last"] = last_rate
    f["funding_24h"] = fund.rolling(24).sum()
    f["funding_7d"] = fund.rolling(168).sum()
    f["funding_z"] = z(f["funding_24h"])
    oi_raw = read(SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", ["sum_open_interest"])["sum_open_interest"]
    oi = known(oi_raw.where(oi_raw > 0).dropna(), grid)  # zero prints are exchange outages, not data (2026-10-19 audit)
    for h, name in ((4, "4h"), (24, "24h"), (72, "72h")):
        f[f"oi_{name}"] = np.log(oi / oi.shift(h))
    f["oi_24h_z"], f["oi_72h_z"] = z(f["oi_24h"]), z(f["oi_72h"])
    m = read(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", ["sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"],
             time_col="create_time", shift=pd.Timedelta(minutes=5))
    top, glob = known(m["sum_toptrader_long_short_ratio"].dropna(), grid), known(m["count_long_short_ratio"].dropna(), grid)
    f["toptrader_z"], f["toptrader_chg24"], f["global_ls_z"] = z(top), np.log(top / top.shift(24)), z(glob)
    taker_ls = m["sum_taker_long_short_vol_ratio"].dropna()
    taker_ls_h = taker_ls.groupby(taker_ls.index.ceil("h")).mean()
    f["taker_ls_24h"] = known(taker_ls_h, grid).rolling(24).mean()
    prem = read(SNAP / f"futures_context/{s}USDT_premium_index_1h.parquet", ["premium_index_close"], shift=HOUR)["premium_index_close"]
    f["premium_z"] = z(known(prem, grid).rolling(24).mean())
    spot = known(read(SNAP / f"spot_historical/{s}USDT_1h.parquet", ["close"], shift=HOUR)["close"], grid)
    f["basis_z"] = z((c / spot - 1).rolling(24).mean())
    cb = known(read(NEW / f"coinbase/{s}-USD_1h.parquet", ["close"], shift=HOUR)["close"], grid)
    usdt = known(read(USDT_USD / "coinbase/USDT-USD_1h.parquet", ["close"], shift=HOUR)["close"], grid)
    f["cb_premium_z"] = z((cb / (spot * usdt) - 1).rolling(24, min_periods=18).mean())
    by_oi = known(read(NEW / f"bybit/{s}USDT_open_interest_1h.parquet", ["open_interest"])["open_interest"], grid)
    f["bybit_oi_24h"] = np.log(by_oi / by_oi.shift(24))
    by_f = funding_hourly(NEW / f"bybit/{s}USDT_funding.parquet", grid)
    f["bybit_minus_binance_funding"] = by_f.where(by_f != 0).ffill() - last_rate
    dv = known(read(NEW / f"deribit/{'ETH' if s == 'ETH' else 'BTC'}_dvol_1h.parquet", ["close"], shift=HOUR)["close"], grid)
    f["dvol_pct90"] = dv.rolling(Z_WIN, min_periods=Z_MIN).rank(pct=True)
    f["dvol_chg24"] = np.log(dv / dv.shift(24))
    f["dvol_minus_rv30"] = dv / 100 - rv30 * math.sqrt(24 * 365)
    f["rv7_rv90_pct365"] = f["rv7_rv90"].rolling(365 * 24, min_periods=120 * 24).rank(pct=True)
    for name in ("ret_4h", "ret_24h", "ret_72h"):
        f[f"{name}_z"] = z(f[name])
    if btc is not None:
        f["btc_ret_24h"], f["btc_ret_7d"], f["btc_tsmom"] = btc["ret_24h"], btc["ret_7d"], btc["tsmom"]
        f["rel_btc_7d"] = f["ret_7d"] - btc["ret_7d"]
    f["close"], f["fund_hourly"] = c, funding_hourly(SNAP / f"futures_context/{s}USDT_funding.parquet", grid, accrual=True)
    f["open"], f["high"], f["low"] = perp["open"], perp["high"], perp["low"]
    return f


def stable_growth(grid):
    s = pd.read_parquet(NEW / "stablecoins/ALL_supply_daily.parquet")
    s = pd.Series(s["circulating_usd"].astype(float).to_numpy(), index=_utc(s["timestamp"]).dt.normalize()).sort_index()
    g = pd.DataFrame(dict(stable_7d=s.pct_change(7), stable_30d=s.pct_change(30)))
    g.index = g.index + pd.Timedelta(days=1) + HOUR
    return pd.DataFrame({k: known(v, grid, max_age=pd.Timedelta(days=3)) for k, v in g.items()})


def build():
    grid = pd.date_range(START + HOUR, END, freq="h", tz="UTC")
    stable = stable_growth(grid)
    frames = {}
    frames["BTC"] = coin_frame("BTC", grid)
    for s in ("ETH", "SOL"):
        frames[s] = coin_frame(s, grid, btc=frames["BTC"])
    b = frames["BTC"]
    b["btc_ret_24h"], b["btc_ret_7d"], b["btc_tsmom"], b["rel_btc_7d"] = b["ret_24h"], b["ret_7d"], b["tsmom"], 0.0
    for s in SYMBOLS:
        f = frames[s]
        f[["stable_7d", "stable_30d"]] = stable
        f["hour"], f["dow"] = f.index.hour, f.index.dayofweek
        for H in (24, 72):
            f[f"fwd_{H}"] = f["close"].shift(-H) / f["close"] - 1
            f[f"fund_fwd_{H}"] = f["fund_hourly"][::-1].rolling(H, min_periods=1).sum()[::-1].shift(-1)  # settlements in (t, t+H]
    return frames, grid


FEATURES = ["ret_4h", "ret_24h", "ret_72h", "ret_7d", "ret_28d", "tsmom", "rv24_rv30", "rv7_rv90", "dist_hi20", "dist_lo20", "volume_z",
            "taker_buy_4h", "taker_buy_24h", "delta_24h", "funding_last", "funding_7d", "funding_z", "oi_4h", "oi_24h", "oi_72h", "oi_24h_z",
            "oi_72h_z", "toptrader_z", "toptrader_chg24", "global_ls_z", "taker_ls_24h", "premium_z", "basis_z", "cb_premium_z", "bybit_oi_24h",
            "bybit_minus_binance_funding", "btc_ret_24h", "btc_ret_7d", "btc_tsmom", "rel_btc_7d", "dvol_pct90", "dvol_chg24", "dvol_minus_rv30",
            "stable_7d", "stable_30d", "hour", "dow", "coin"]


def states(f):
    up_break = (f["ret_4h_z"] >= 2) & (f["taker_buy_4h"] > 0.5)
    down_break = (f["ret_4h_z"] <= -2) & (f["taker_buy_4h"] < 0.5)
    squeeze = (f["rv7_rv90_pct365"] <= 0.2) & (f["dvol_pct90"] <= 0.3)
    return {
        "S1_crowded_long": (-1, (f["funding_z"] >= 1.5) & (f["oi_72h_z"] >= 1) & (f["ret_72h_z"] < 0.5)),
        "S2_crowded_short": (1, (f["funding_z"] <= -1.5) & (f["oi_72h_z"] >= 1) & (f["ret_72h_z"] > -0.5)),
        "S3_capitulation_absorption": (1, (f["ret_24h_z"] <= -2) & (f["oi_24h_z"] <= -1.5) & (f["taker_buy_4h"] > f["taker_buy_4h_med30"])),
        "S4_squeeze_exhaustion": (-1, (f["ret_24h_z"] >= 2) & (f["oi_24h_z"] <= -1.5) & (f["funding_z"] >= 1)),
        "S5_trend_pullback": (1, (f["tsmom"] >= 0.5) & (f["ret_24h_z"] <= -1) & (f["funding_z"] <= 0) & (f["oi_24h_z"] <= 0)),
        "S6_spot_led_rally": (1, (f["ret_24h"] > 0) & (f["cb_premium_z"] >= 1) & (f["basis_z"] <= 0.5) & (f["stable_30d"] > 0)),
        "S7_leverage_led_rally": (-1, (f["ret_24h_z"] >= 1) & (f["premium_z"] >= 1.5) & (f["funding_z"] >= 1) & (f["cb_premium_z"] <= 0)),
        "S8_squeeze_break": (pd.Series(np.where(up_break, 1, -1), index=f.index), squeeze & (up_break | down_break)),
    }


def clustered_t(values, days):
    v = np.asarray(values, dtype=float)
    if len(v) < 3:
        return None
    resid = pd.Series(v - v.mean(), index=days).groupby(level=0).sum().to_numpy()
    k = len(resid)
    var = (resid ** 2).sum() / len(v) ** 2 * k / (k - 1) if k > 2 else 0.0
    return float(v.mean() / math.sqrt(var)) if var > 0 else None


STAGED_RAW_A = {}  # staged-gate side channel: raw event candidates per state|horizon (legacy rows untouched)


def part_a(frames):
    rows = []
    decision = lambda f: f[f.index.hour % 4 == 0]
    events_by = {}
    for s in SYMBOLS:
        f = decision(frames[s])
        f = f[(f.index >= pd.Timestamp(A_HALVES["H1"][0], tz="UTC")) & (f.index < END)]
        for name, (side, mask) in states(f).items():
            for H in (24, 72):
                hits, last = [], None
                for t in f.index[mask.fillna(False).to_numpy()]:
                    if last is not None and t < last + pd.Timedelta(hours=H):
                        continue
                    if not np.isfinite(f.at[t, f"fwd_{H}"]):
                        continue
                    hits.append(t)
                    last = t
                for t in hits:
                    events_by.setdefault((name, H), []).append(dict(symbol=s, t=t, side=int(side.at[t]) if isinstance(side, pd.Series) else side, fwd=f.at[t, f"fwd_{H}"], fund=f.at[t, f"fund_fwd_{H}"]))
    base = {}
    for s in SYMBOLS:
        f = decision(frames[s])
        for H in (24, 72):
            for hk, hw in A_HALVES.items():
                base[(s, H, hk)] = float(cut(f[f"fwd_{H}"], hw).mean())
    half_of = lambda t: "H1" if t < pd.Timestamp(A_HALVES["H2"][0], tz="UTC") else "H2"
    for name in states(decision(frames["BTC"])).keys():
        for H in (24, 72):
            ev = events_by.get((name, H), [])
            row = dict(state=name, horizon=H, events=len(ev))
            from research.validation.staged_gates import robust_event_candidate
            STAGED_RAW_A[f"{name}|{H}"] = robust_event_candidate(
                f"{name}|{H}", [(e["side"] * e["fwd"] - 0.002 - e["side"] * e["fund"]) * 1e4 for e in ev], [e["t"] for e in ev],
                [e["t"] + pd.Timedelta(hours=H) for e in ev], params=dict(state=name, horizon=H))
            if ev:
                net = np.array([e["side"] * e["fwd"] - 0.002 - e["side"] * e["fund"] for e in ev])
                exc = np.array([e["side"] * (e["fwd"] - base[(e["symbol"], H, half_of(e["t"]))]) for e in ev])
                days = pd.DatetimeIndex([e["t"] for e in ev]).floor("D")
                halves = np.array([half_of(e["t"]) for e in ev])
                t_exc = clustered_t(exc, days)
                row.update(net_bps=round(float(net.mean() * 1e4), 1), excess_bps=round(float(exc.mean() * 1e4), 1), t=None if t_exc is None else round(t_exc, 2),
                           p=None if t_exc is None else float(2 * (1 - NORMAL.cdf(abs(t_exc)))),
                           by_symbol={s: int(sum(e["symbol"] == s for e in ev)) for s in SYMBOLS},
                           halves={h: dict(events=int((halves == h).sum()), net_bps=round(float(net[halves == h].mean() * 1e4), 1) if (halves == h).any() else None,
                                           excess_bps=round(float(exc[halves == h].mean() * 1e4), 1) if (halves == h).any() else None) for h in A_HALVES})
            rows.append(row)
    tested = {f"{r['state']}|{r['horizon']}": r["p"] for r in rows if r.get("p") is not None}
    q = adjusted_pvalues(tested, method="BH") if tested else {}
    for r in rows:
        key = f"{r['state']}|{r['horizon']}"
        r["q_bh"] = round(float(q[key]), 4) if key in q else None
        hv = r.get("halves", {})
        r["passed"] = bool(r["q_bh"] is not None and r["q_bh"] <= 0.10 and r["t"] > 0 and all(
            hv[h]["events"] >= 15 and hv[h]["net_bps"] > 0 and hv[h]["excess_bps"] > 0 for h in A_HALVES))
    return rows


def panel(frames, H):
    parts = []
    for i, s in enumerate(SYMBOLS):
        f = frames[s]
        f = f[(f.index.hour % 4 == 0) & (f.index >= pd.Timestamp("2022-03-01", tz="UTC"))].copy()
        f["coin"], f["symbol"] = i, s
        parts.append(f[FEATURES + ["symbol", f"fwd_{H}"]].rename(columns={f"fwd_{H}": "y"}))
    return pd.concat(parts).sort_index()


def walk_forward(p, H, shuffle_seed=None):
    import lightgbm as lgb
    months = pd.date_range(B_WINDOW[0], B_WINDOW[1], freq="MS", tz="UTC")
    preds, models = [], None
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for start, stop in zip(months, list(months[1:]) + [pd.Timestamp(B_WINDOW[1], tz="UTC")]):
        train = p[(p.index + pd.Timedelta(hours=H) <= start) & p["y"].notna()]
        y = train["y"].to_numpy().copy()
        if rng is not None:
            month = train.index.to_period("M") if train.index.tz is None else train.index.tz_convert(None).to_period("M")
            for m in np.unique(month):
                idx = np.flatnonzero(month == m)
                y[idx] = y[rng.permutation(idx)]
        ds = lgb.Dataset(train[FEATURES], label=y, categorical_feature=["coin"], free_raw_data=False)
        model = lgb.train(GBM, ds, num_boost_round=ROUNDS)
        in_sample = model.predict(train[FEATURES])
        lo, hi = np.quantile(in_sample, 0.2), np.quantile(in_sample, 0.8)
        test = p[(p.index >= start) & (p.index < stop)]
        if len(test):
            pr = model.predict(test[FEATURES])
            preds.append(pd.DataFrame(dict(symbol=test["symbol"].to_numpy(), pred=pr, y=test["y"].to_numpy(),
                                           position=np.where(pr > hi, 1.0, np.where(pr < lo, -1.0, 0.0))), index=test.index))
        models = (model, train)
    return pd.concat(preds), models


def book_pnl(pred, frames):
    """Hourly 1x-notional PnL of the 4-hourly positions, 10 bps per side, funding; 3 coins equal weight, daily."""
    daily = []
    for s in SYMBOLS:
        f = frames[s]
        ps = pred[pred["symbol"] == s]["position"]
        # position decided at known time t applies to the hourly bars known at t+1h .. t+4h
        pos = ps.reindex(f.index).ffill(limit=3).shift(1).fillna(0.0)
        ret = f["close"].pct_change().fillna(0.0)
        pnl = pos * ret - pos.diff().abs().fillna(pos.abs()) * 10 / 1e4 - pos * f["fund_hourly"]
        daily.append(pnl.resample("1D").sum())
    return cut(pd.concat(daily, axis=1).mean(axis=1), B_WINDOW)


def evaluate(pred, frames, market):
    y = book_pnl(pred, frames).reindex(market.index).fillna(0.0)
    a, beta, t = nw_alpha(y.to_numpy(), market.to_numpy())
    halves = {}
    for hk, hw in B_HALVES.items():
        yh, mh = cut(y, hw), cut(market, hw)
        ah, _, th = nw_alpha(yh.to_numpy(), mh.to_numpy())
        halves[hk] = dict(alpha_annual_pct=round(ah * 365 * 100, 2), alpha_t=round(th, 2), sharpe=round(sharpe(yh), 2))
    eq = (1 + y).cumprod()
    ic = pred.dropna(subset=["y"]).groupby(pred.dropna(subset=["y"]).index.to_period("M") if pred.index.tz is None else pred.dropna(subset=["y"]).index.tz_convert(None).to_period("M")).apply(
        lambda g: g["pred"].rank().corr(g["y"].rank()))
    return dict(annual_pct=round(float(y.mean() * 365 * 100), 2), sharpe=round(sharpe(y), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2),
                alpha_annual_pct=round(a * 365 * 100, 2), beta=round(beta, 3), alpha_t=round(t, 2), halves=halves,
                exposure=round(float(pred["position"].abs().mean()), 3), long_share=round(float((pred["position"] > 0).mean()), 3),
                mean_monthly_ic=round(float(ic.mean()), 4), ic_t=round(float(ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic))), 2) if len(ic) > 2 else None)


def part_b(frames, null_draws):
    market = cut(pd.concat([frames[s]["close"].resample("1D").last().pct_change() for s in SYMBOLS], axis=1).mean(axis=1).dropna(), B_WINDOW)
    out = {}
    for H in (24, 72):
        p = panel(frames, H)
        pred, (model, train) = walk_forward(p, H)
        res = evaluate(pred, frames, market)
        null = []
        for d in range(null_draws):
            npred, _ = walk_forward(p, H, shuffle_seed=SEED + 1 + d)
            null.append(evaluate(npred, frames, market)["alpha_t"])
            print(f"B{H} null {d + 1}/{null_draws}: {null[-1]}", flush=True)
        gain = dict(zip(FEATURES, model.feature_importance("gain")))
        top_gain = sorted(gain.items(), key=lambda kv: -kv[1])[:15]
        import shap
        sample = train[FEATURES].sample(n=min(1500, len(train)), random_state=SEED)
        inter = np.abs(shap.TreeExplainer(model).shap_interaction_values(sample)).mean(axis=0)
        np.fill_diagonal(inter, 0)
        pairs = sorted(((inter[i, j], FEATURES[i], FEATURES[j]) for i in range(len(FEATURES)) for j in range(i + 1, len(FEATURES))), reverse=True)[:12]
        res.update(null_alpha_t=null, null_max=max(null) if null else None,
                   passed=bool(res["alpha_t"] >= 2 and all(v["alpha_annual_pct"] > 0 and v["sharpe"] > 0 for v in res["halves"].values())
                               and (not null or res["alpha_t"] > max(null))),
                   top_gain=[(k, round(float(v), 1)) for k, v in top_gain],
                   top_interactions=[(a, b, round(float(v) * 1e4, 3)) for v, a, b in pairs])
        out[f"B{H}"] = res
        print(f"B{H}", json.dumps({k: v for k, v in res.items() if k not in ("null_alpha_t",)}), flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--null-draws", type=int, default=20)
    ap.add_argument("--part", default="AB")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames, _ = build()
    print("features built", flush=True)
    result = dict(schema_version="combo_context_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", hypotheses_commit="66303221")
    if "A" in args.part:
        result["A"] = part_a(frames)
        (out / "combo_context_A.json").write_text(json.dumps(result["A"], indent=1, default=str), encoding="utf-8")
        from research.validation.staged_gates import staged_hook
        staged_hook(out, "combo_context_A", list(STAGED_RAW_A.values()) or staged_candidates(result["A"]), campaign="combo_context_A", family="context_states",
                    window=(A_HALVES["H1"][0], A_HALVES["H2"][1]), cost_bps=20.0)
        for r in result["A"]:
            print(r["state"], r["horizon"], r["events"], r.get("net_bps"), r.get("excess_bps"), r.get("t"), r.get("q_bh"), r.get("passed"),
                  {h: (v["events"], v["net_bps"], v["excess_bps"]) for h, v in r.get("halves", {}).items()}, flush=True)
    if "B" in args.part:
        result["B"] = part_b(frames, args.null_draws)
        (out / "combo_context_B.json").write_text(json.dumps(result["B"], indent=1, default=str), encoding="utf-8")


def staged_candidates(rows):
    """Fallback from saved rows: SE derived from the EXCESS t while the mean is NET (mismatched; APPROXIMATE)."""
    out = []
    for r in rows:
        t = r.get("t")
        out.append(dict(id=f"{r['state']}|{r['horizon']}", params=dict(state=r["state"], horizon=r["horizon"]), mean_net_bps=r.get("net_bps"),
                        se_bps=abs(r["excess_bps"] / t) if t else None, n_obs=r["events"], se_method="derived_excess_t"))
    return out


if __name__ == "__main__":
    main()
