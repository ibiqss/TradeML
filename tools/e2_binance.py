"""E2 vs Binance, three checks (plan analysis/reports/hl_alt_crowd_20261119/PLAN_e2_binance.md).

K1 E2 with Binance prices and funding; K2 a Binance-only proxy (crowd account ratio vs top-trader position ratio) with the E2 episode rule;
K3 agreement of the Hyperliquid small-account crowd with the Binance crowd. Local data only (data/snapshots/xcoins*).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hl_alt_crowd as hc  # noqa: E402
import hl_alt_episodes as he  # noqa: E402

OUT = hc.OUT
DIRS = sorted(glob.glob(str(ROOT / "data/snapshots/xcoins*_2026101*")))
MAJORS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
END = pd.Timestamp("2026-10-15", tz="UTC")  # local Binance data end (exclusive)
SEL0, HALF, SEL1 = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC")
Z_WIN, Z_MIN, MIN_COINS = 90, 30, 10
DAY = 86_400_000


def binance_symbol(hl_name):
    return ("1000" + hl_name[1:] if hl_name.startswith("k") else hl_name) + "USDT"


def _utc(s):
    s = pd.to_datetime(s)
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def files(dirs=DIRS):
    """{symbol: {kind: path}} choosing, per symbol and kind, the file that ends latest."""
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*USDT_*.parquet")):
            sym, kind = os.path.basename(f).split("_", 1)
            kind = kind.replace(".parquet", "")
            if sym in MAJORS:
                continue
            out.setdefault(sym, {}).setdefault(kind, []).append(f)
    best = {}
    for sym, kinds in out.items():
        if not {"klines_1h", "funding", "metrics_5m"} <= set(kinds):
            continue
        pick = {}
        for kind, fl in kinds.items():
            col = {"klines_1h": "timestamp", "funding": "timestamp", "metrics_5m": "create_time"}[kind]
            pick[kind] = max(fl, key=lambda f: pd.read_parquet(f, columns=[col])[col].max())
        best[sym] = pick
    return best


def load(sym, paths):
    k = pd.read_parquet(paths["klines_1h"], columns=["timestamp", "open"])
    px = pd.Series(k["open"].to_numpy(), index=_utc(k["timestamp"])).sort_index()
    px = px[~px.index.duplicated()]
    f = pd.read_parquet(paths["funding"], columns=["timestamp", "funding_rate"])
    fu = pd.Series(f["funding_rate"].to_numpy(), index=_utc(f["timestamp"]).dt.floor("min")).sort_index()
    fu = fu[~fu.index.duplicated()]
    m = pd.read_parquet(paths["metrics_5m"], columns=["create_time", "sum_open_interest_value", "count_long_short_ratio", "sum_toptrader_long_short_ratio"])
    m.index = _utc(m.pop("create_time"))
    m = m[~m.index.duplicated()].sort_index()
    return px, fu, m


def price_at(px, t):
    """Open of the hourly bar starting at the hour nearest to t (NaN when missing)."""
    return px.reindex(pd.DatetimeIndex(t).round("h"))


def funding_between(fu, t0, t1):
    """Sum of funding rates with time in (t0, t1] for aligned arrays of start / end times."""
    c = np.r_[0.0, fu.cumsum().to_numpy()]
    ix = fu.index.asi8
    a = c[np.searchsorted(ix, pd.DatetimeIndex(t0).asi8, side="right")]
    b = c[np.searchsorted(ix, pd.DatetimeIndex(t1).asi8, side="right")]
    return b - a


def daily_metrics(m, days):
    """Per day D: mean over (D - 24 h, D] of log ratios and of OI value."""
    x = pd.DataFrame(dict(lc=np.log(m["count_long_short_ratio"]), lp=np.log(m["sum_toptrader_long_short_ratio"]), oi=m["sum_open_interest_value"]))
    x = x.replace([np.inf, -np.inf], np.nan)
    r = x.rolling("24h", closed="right").agg(["mean", "count"])
    out = pd.DataFrame({c: r[(c, "mean")] for c in ("lc", "lp", "oi")})
    out[r[("lc", "count")] < 144] = np.nan  # at least half a day of 5-minute rows
    return out.reindex(days, method="ffill", tolerance=pd.Timedelta("10min"))


def sharpe_mask(x, a, b):
    s = x[(x.index >= a) & (x.index < b)]
    return hc.sharpe(s.to_numpy())


def periods(net):
    return {k: sharpe_mask(net, a, b) for k, (a, b) in dict(selection=(SEL0, SEL1), half1=(SEL0, HALF), half2=(HALF, SEL1), test=(SEL1, END)).items()}


# ---------------------------------------------------------------- K1
def k1(P, B):
    D = hc.prepare(P)
    names = [c for c in D["z"].columns if binance_symbol(c) in B]
    ms = hc.snapshot_ms(P[P["market"].isin(names)]).reindex(D["z"].index)
    end_ms = END.value // 10**6
    ok = D["ok"][names] & pd.DataFrame({c: D["ok"].index < end_ms for c in names}, index=D["ok"].index)
    z = D["z"][names]
    side = he.episodes(z, ok)
    w = he.weights(side, ok)
    r_hl = D["r"][names].where(ok.shift(-1, fill_value=False) | ok)  # same rows
    t0 = pd.to_datetime(ms, unit="ms", utc=True)
    t1 = pd.to_datetime(ms.shift(-1), unit="ms", utc=True)
    rb, rbf = {}, {}
    for c in names:
        px, fu, _ = B[binance_symbol(c)]
        p0, p1 = price_at(px, t0.fillna(pd.Timestamp(0, tz="UTC"))).to_numpy(), price_at(px, t1.fillna(pd.Timestamp(0, tz="UTC"))).to_numpy()
        r = pd.Series(p1 / p0 - 1, index=z.index).where(D["r"][c].notna())
        rb[c] = r
        rbf[c] = r - pd.Series(funding_between(fu, t0.fillna(pd.Timestamp(0, tz="UTC")), t1.fillna(pd.Timestamp(0, tz="UTC"))), index=z.index)
    rb, rbf = pd.DataFrame(rb), pd.DataFrame(rbf)
    valid = rb.notna() & r_hl.notna()
    books = dict(hl_price=he.book(w, r_hl.where(valid)), binance_price=he.book(w, rb.where(valid)), binance_price_funding=he.book(w, rbf.where(valid)))
    act = books["hl_price"].loc[books["hl_price"].active].index
    cut = pd.to_datetime(act, unit="ms", utc=True)[len(act) // 2]
    res = dict(coins=names, n_coins=len(names), half_cut=str(cut.date()))
    for k, b in books.items():
        res[k] = hc.summarize(b, cut)
    a, c = res["hl_price"]["sharpe"], res["binance_price_funding"]["sharpe"]
    res["holds_on_binance"] = bool(c > 0 and c >= 0.75 * a)
    both = pd.DataFrame(dict(b=rb.where(valid).to_numpy().ravel(), h=r_hl.where(valid).to_numpy().ravel())).dropna()
    res["return_corr_hl_binance"] = float(both["b"].corr(both["h"]))
    res["return_gap_abs_median_bps"] = float((both["b"] - both["h"]).abs().median() * 1e4)
    res["funding_drag_ann"] = float((books["binance_price"].loc[books["binance_price"].active, "net"].mean()
                                     - books["binance_price_funding"].loc[books["binance_price_funding"].active, "net"].mean()) * 365)
    return res, books


# ---------------------------------------------------------------- K2
def panel_k2(B):
    days = pd.date_range(pd.Timestamp("2022-01-01", tz="UTC"), END - pd.Timedelta(days=1), freq="D")
    lc, lp, oi, r = {}, {}, {}, {}
    for sym, (px, fu, m) in B.items():
        dm = daily_metrics(m, days)
        lc[sym], lp[sym], oi[sym] = dm["lc"], dm["lp"], dm["oi"]
        p0 = price_at(px, days)
        p1 = price_at(px, days + pd.Timedelta(days=1))
        f = funding_between(fu, days, days + pd.Timedelta(days=1))
        r[sym] = pd.Series(p1.to_numpy() / p0.to_numpy() - 1 - f, index=days)
    lc, lp, oi, r = (pd.DataFrame(x) for x in (lc, lp, oi, r))
    price_ok = r.notna()
    age = price_ok.cumsum() >= 60
    oi_ok = oi.rolling(30, min_periods=15).median() >= 5e6
    ok = price_ok & age & oi_ok & lc.notna() & lp.notna()
    zc = lc.apply(lambda s: hc.zscore(s, Z_WIN, Z_MIN))
    zp = lp.apply(lambda s: hc.zscore(s, Z_WIN, Z_MIN))
    return dict(days=days, zc=zc, zp=zp, ok=ok & zc.notna() & zp.notna(), r=r)


def k2_book(x, ok, r, lag=0, cost=hc.COST):
    side = he.episodes(x, ok)
    side[ok.sum(axis=1) < MIN_COINS] = 0.0
    w = he.weights(side, ok)
    b = he.book(w, r, lag=lag, cost=cost)
    return b


def k2(B):
    K = panel_k2(B)
    zc, zp, ok, r = K["zc"], K["zp"], K["ok"], K["r"]
    x = (zc - zp) / 2
    b = k2_book(x, ok, r)
    net = b["net"]
    sel = net[(net.index >= SEL0) & (net.index < SEL1)]
    p, ci = hc.block_boot_p(sel.to_numpy())
    res = dict(coins_ever=int(ok.any().sum()), coins_per_day_median=float(ok.sum(axis=1)[ok.sum(axis=1) >= MIN_COINS].median()),
               periods=periods(net), gross_periods=periods(b["gross"]), boot_p_selection=p, boot_ci90_selection=ci,
               turnover=float(b.loc[b.active, "turn"].mean()), active_share=float(b["active"].mean()),
               test_total_pct=float(((1 + net[net.index >= SEL1]).prod() - 1) * 100))
    pr = res["periods"]
    res["status"] = "PAPER-IZLEME" if (pr["selection"] > 0 and pr["half1"] > 0 and pr["half2"] > 0 and pr["test"] > 0 and p <= 0.10) else "RED"
    res["desc"] = dict(count_only=periods(k2_book(zc, ok, r)["net"]), follow_top_position=periods(k2_book(-zp, ok, r)["net"]),
                       lag1=periods(k2_book(x, ok, r, lag=1)["net"]), cost20=periods(k2_book(x, ok, r, cost=20e-4)["net"]))
    yr = net.groupby(net.index.year).apply(lambda s: hc.sharpe(s.to_numpy()))
    res["yearly"] = {int(k): float(v) for k, v in yr.items()}
    return res, b, K


# ---------------------------------------------------------------- K3
def k3(P, K, B):
    D = hc.prepare(P)
    zE = D["z"].copy()
    zE.index = pd.to_datetime(zE.index, unit="ms", utc=True)
    side = he.episodes(D["z"], D["ok"])
    side.index = zE.index
    rows, ep = [], []
    for c in zE.columns:
        s = binance_symbol(c)
        if s not in K["zc"].columns:
            continue
        j = pd.DataFrame(dict(e=zE[c], c=K["zc"][s].reindex(zE.index), p=K["zp"][s].reindex(zE.index), side=side[c])).dropna(subset=["e", "c", "p"])
        if len(j) < 60:
            continue
        d = j[["e", "c", "p"]].diff()
        rows.append(dict(coin=c, n=len(j), lvl_c=j["e"].corr(j["c"], method="spearman"), lvl_p=j["e"].corr(j["p"], method="spearman"),
                         chg_c=d["e"].corr(d["c"], method="spearman"), chg_p=d["e"].corr(d["p"], method="spearman")))
        a = j[j["side"] != 0]
        ep.append(dict(coin=c, episode_days=len(a), binance_crowd_same_side=float((np.sign(a["c"]) == np.sign(a["e"])).mean()) if len(a) else None))
    T = pd.DataFrame(rows)
    E = pd.DataFrame(ep)
    w = E["episode_days"].sum()
    return dict(coins=len(T), median=dict(T[["lvl_c", "lvl_p", "chg_c", "chg_p"]].median().round(3)), per_coin=T.round(3).to_dict("records"),
                episode_binance_same_side=float((E["binance_crowd_same_side"].fillna(0) * E["episode_days"]).sum() / w) if w else None, episode_days=int(w))


def g_series():
    import research_core as rc
    A, F1 = rc.crowd(0.5), rc.crowd(0.75)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    m = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)
    return F1 * m


def run(out=OUT):
    P = pd.read_parquet(OUT / "raw/panel.parquet")
    B = {s: load(s, p) for s, p in files().items()}
    res = dict(plan="PLAN_e2_binance.md", binance_symbols=sorted(B))
    res["K1"], books1 = k1(P, B)
    res["K2"], b2, K = k2(B)
    res["K3"] = k3(P, K, B)
    try:
        G = g_series()
        x = b2["net"]
        j = pd.concat([G.rename("G"), x.rename("K2")], axis=1, join="inner").dropna()
        def raw(s):
            eq = (1 + s).cumprod()
            return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=hc.sharpe(s.to_numpy()))
        jt = j[j.index >= SEL1]
        res["K2"]["with_G"] = dict(corr=float(j["G"].corr(j["K2"])), full=dict(G=raw(j["G"]), G_plus_K2=raw(j["G"] + j["K2"])),
                                   test=dict(G=raw(jt["G"]), G_plus_K2=raw(jt["G"] + jt["K2"])))
    except Exception as ex:
        res["K2"]["with_G"] = dict(error=f"{type(ex).__name__}: {ex}"[:200])
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/e2_binance.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    b2.to_csv(out / "raw/e2_binance_k2_daily.csv")
    pd.concat(books1, axis=1).to_csv(out / "raw/e2_binance_k1_books.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run()
    k1r = r["K1"]
    print("K1 coins", k1r["n_coins"], "holds", k1r["holds_on_binance"], "ret corr %.3f gap %.1f bps funding drag %.3f" % (k1r["return_corr_hl_binance"], k1r["return_gap_abs_median_bps"], k1r["funding_drag_ann"]))
    for k in ("hl_price", "binance_price", "binance_price_funding"):
        x = k1r[k]
        print("  ", k, "net %.2f gross %.2f P %.3f halves %.2f/%.2f days %d" % (x["sharpe"], x["gross_sharpe"], x["boot_p"], x["half1"], x["half2"], x["days"]))
    k2r = r["K2"]
    print("K2", k2r["status"], {k: round(v, 2) for k, v in k2r["periods"].items()}, "P", round(k2r["boot_p_selection"], 3), "coins/day", k2r["coins_per_day_median"], "turn", round(k2r["turnover"], 3))
    print("  gross", {k: round(v, 2) for k, v in k2r["gross_periods"].items()}, "yearly", {k: round(v, 2) for k, v in k2r["yearly"].items()})
    for k, v in k2r["desc"].items():
        print("  ", k, {a: round(b, 2) for a, b in v.items()})
    print("  with G", json.dumps(k2r["with_G"], default=lambda o: round(o, 2)))
    k3r = r["K3"]
    print("K3 coins", k3r["coins"], "median", k3r["median"], "episode days", k3r["episode_days"], "binance same side %.3f" % k3r["episode_binance_same_side"])
