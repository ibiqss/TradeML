"""Hyperliquid altcoin small-account crowding, cross-sectional and dollar-neutral (plan analysis/reports/hl_alt_crowd_20261119/PLAN_hl_alt_crowd.md).

Step 1 `extract`: one pass over every daily snapshot -> per (snapshot, market): price (median |notional| / |size|), small-account (< 100 k USD)
long / short notional and counts, >= 1 M account long / short notional, OI. Step 2 `run`: signal, portfolios, statistics, report JSON.
Signal from snapshot t is traded from snapshot t + LAG to t + LAG + 1 (LAG 2: the archive publishes a snapshot about 35 h after it is taken).
BTC / ETH / SOL and every market with ':' in its name are never in a signal-outcome pairing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SNAP = ROOT / "data/snapshots/hydromancer_all_20261119"
OUT = ROOT / "analysis/reports/hl_alt_crowd_20261119"
EXCLUDE = ("BTC", "ETH", "SOL")
SMALL, WHALE = 1e5, 1e6
Z_WIN, Z_MIN, AGE_MIN, OI_WIN, OI_MIN, N_SMALL, SMALL_USD, MIN_COINS = 60, 30, 60, 30, 5e6, 100, 2.5e5, 15
GAP_H = (20, 28)
LAG, COST = 2, 10e-4
SEED, BOOT, BLOCK, RAND = 20261119, 2000, 10, 1000


# ---------------------------------------------------------------- extraction
def snapshot_rows(d, ms):
    """One snapshot frame -> one row per market."""
    size = d["size"].astype(float).to_numpy()
    usd = d["notional"].astype(float).abs().to_numpy()
    av = d["account_value"].astype(float).to_numpy()
    ok = np.isfinite(size) & (size != 0) & np.isfinite(usd) & (usd > 0)
    size, usd, av, mk = size[ok], usd[ok], av[ok], d["market"].to_numpy()[ok]
    long, small, whale = size > 0, av < SMALL, av >= WHALE
    f = pd.DataFrame(dict(market=mk, px=usd / np.abs(size), usd=usd, sl=usd * (small & long), ss=usd * (small & ~long),
                          cl=(small & long).astype(int), cs=(small & ~long).astype(int), wl=usd * (whale & long), ws=usd * (whale & ~long)))
    g = f.groupby("market")
    out = g[["usd", "sl", "ss", "cl", "cs", "wl", "ws"]].sum()
    q = g["px"].quantile([0.05, 0.5, 0.95]).unstack()
    out["price"] = q[0.5]
    out["disp"] = q[0.95] / q[0.05] - 1  # spread of implied prices across users (should be ~0 if notional is marked at one price)
    out["oi"] = out.pop("usd") / 2
    out["ms"] = int(ms)
    return out.reset_index()


def extract(snap=SNAP, out=OUT / "raw/panel.parquet"):
    rows = []
    files = sorted((snap / "perp").glob("date=*.parquet"))
    for n, p in enumerate(files, 1):
        d = pd.read_parquet(p, columns=["market", "size", "notional", "account_value", "snapshot_ms"])
        if len(d):
            rows.append(snapshot_rows(d, d["snapshot_ms"].iloc[0]))
        if n % 50 == 0:
            print(f"{n}/{len(files)}", flush=True)
    P = pd.concat(rows, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out)
    return P


# ---------------------------------------------------------------- signal
def day_grid(ms):
    """Snapshot time -> nearest UTC midnight in ms (2025 snapshots were taken around 20:00, later ones around 00:05)."""
    d = pd.to_datetime(pd.Series(np.asarray(ms)), unit="ms", utc=True).dt.round("D")
    return (d.astype("int64") // 10**6).to_numpy()


def chosen(ms):
    """One snapshot per grid day: the one closest to its midnight. Returns {ms: day}."""
    ms = np.sort(np.unique(np.asarray(ms, dtype=np.int64)))
    day = day_grid(ms)
    f = pd.DataFrame(dict(ms=ms, day=day, off=np.abs(ms - day))).sort_values(["day", "off"]).drop_duplicates("day")
    return dict(zip(f["ms"], f["day"]))


def _grid(s):
    return s.reindex(np.arange(s.index.min(), s.index.max() + 1, 86_400_000))


def wide(P, col):
    """Daily calendar grid (2026-11-19 fix): archive holes are NaN rows, so shifts and windows count calendar days
    (the archive has no snapshots from 2025-10-25 to 2025-12-15)."""
    w = P.pivot(index="ms", columns="market", values=col).sort_index()
    m = chosen(w.index)
    w = w.loc[w.index.isin(list(m))]
    w.index = [m[x] for x in w.index]
    return _grid(w)


def snapshot_ms(P):
    """Actual snapshot time per daily-grid row (NaN in holes)."""
    m = chosen(P["ms"].unique())
    return _grid(pd.Series({d: float(x) for x, d in m.items()}).sort_index())


def universe_markets(cols):
    return [c for c in cols if ":" not in c and c not in EXCLUDE]


def returns(price, ms=None):
    """r[i] = price[i+1] / price[i] - 1, NaN when the time between the two snapshots (`ms`, default the index) is outside GAP_H."""
    t = pd.Series(price.index.to_numpy(float), index=price.index) if ms is None else ms.reindex(price.index)
    gap = (t.shift(-1) - t) / 3.6e6
    r = price.shift(-1) / price - 1
    r[~((gap >= GAP_H[0]) & (gap <= GAP_H[1])).to_numpy()] = np.nan
    return r


def zscore(s, win=Z_WIN, mn=Z_MIN):
    """(s_t - mean of the previous `win` values) / their std; t itself excluded."""
    past = s.shift(1).rolling(win, min_periods=mn)
    return (s - past.mean()) / past.std()


def eligible(P_w, price):
    oi_ok = P_w["oi"].rolling(OI_WIN, min_periods=OI_WIN // 2).median() >= OI_MIN  # snapshots up to and including t
    age = price.notna().cumsum() >= AGE_MIN
    small = ((P_w["cl"] + P_w["cs"]) >= N_SMALL) & ((P_w["sl"] + P_w["ss"]) >= SMALL_USD)
    return oi_ok & age & small & price.notna()


def residual(z, pastret, ok):
    """Per row: z minus its cross-sectional OLS fit on the ranks of the past returns (only coins with every input)."""
    e = pd.DataFrame(np.nan, index=z.index, columns=z.columns)
    for t in z.index:
        m = ok.loc[t] & z.loc[t].notna()
        X = [pr.loc[t] for pr in pastret]
        for x in X:
            m &= x.notna()
        if m.sum() < MIN_COINS:
            continue
        A = np.column_stack([np.ones(m.sum())] + [x[m].rank(pct=True).to_numpy() for x in X])
        y = z.loc[t][m].to_numpy()
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        e.loc[t, m[m].index] = y - A @ beta
    return e


def quintile_weights(score, ok, frac=0.2):
    """Highest fifth SHORT, lowest fifth LONG, each side -0.5 / +0.5 in total; rows with fewer than MIN_COINS eligible are flat."""
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    for t in score.index:
        s = score.loc[t][ok.loc[t] & score.loc[t].notna()]
        if len(s) < MIN_COINS:
            continue
        k = max(1, int(np.floor(len(s) * frac)))
        o = s.sort_values(kind="mergesort")
        w.loc[t, o.index[:k]] = 0.5 / k
        w.loc[t, o.index[-k:]] = -0.5 / k
    return w


def book(w, r, lag=LAG, cost=COST):
    """Weights decided at snapshot i earn r[i + lag]; legs whose return is missing are dropped and the side rescaled to 0.5.
    Cost on actual turnover between consecutive held books. Returns a frame indexed by the return's start snapshot."""
    W = w.shift(lag).fillna(0.0)
    valid = r.notna()
    Wv = W.where(valid, 0.0)
    for side in (1, -1):
        part = Wv.where(np.sign(Wv) == side, 0.0)
        tot = part.abs().sum(axis=1)
        scale = (0.5 / tot).where(tot > 0, 0.0)
        Wv = Wv.where(np.sign(Wv) != side, part.mul(scale, axis=0))
    gross = (Wv * r.fillna(0.0)).sum(axis=1)
    turn = Wv.diff().abs().sum(axis=1)
    turn.iloc[0] = Wv.iloc[0].abs().sum()
    longp = (Wv.clip(lower=0) * r.fillna(0.0)).sum(axis=1)
    shortp = (Wv.clip(upper=0) * r.fillna(0.0)).sum(axis=1)
    return pd.DataFrame(dict(net=gross - turn * cost, gross=gross, turn=turn, long=longp, short=shortp, active=Wv.abs().sum(axis=1) > 0))


# ---------------------------------------------------------------- statistics
def sharpe(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def block_boot_p(x, seed=SEED, draws=BOOT, block=BLOCK):
    """P(Sharpe <= 0) under a circular block bootstrap of the daily series."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    s = np.empty(draws)
    for k in range(draws):
        st = rng.integers(0, n, nb)
        idx = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        s[k] = sharpe(x[idx])
    return float(np.mean(s <= 0)), [float(np.percentile(s, 5)), float(np.percentile(s, 95))]


def random_p(ok, r, observed, seed=SEED, reps=RAND):
    """Share of random fifth-baskets (same eligible coins and sizes each day) whose net Sharpe reaches the observed one."""
    rng = np.random.default_rng(seed + 1)
    noise = pd.DataFrame(0.0, index=ok.index, columns=ok.columns)
    out = []
    for _ in range(reps):
        noise.loc[:, :] = rng.random(ok.shape)
        b = book(quintile_weights(noise, ok), r)
        out.append(sharpe(b.loc[b.active, "net"]))
    out = np.array(out)
    return float(np.mean(out >= observed)), float(np.nanmedian(out))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out.tolist()


def summarize(b, cut):
    x = b.loc[b.active]
    d = pd.to_datetime(x.index, unit="ms", utc=True)
    net = x["net"].to_numpy()
    p, ci = block_boot_p(net)
    h1, h2 = net[d < cut], net[d >= cut]
    return dict(days=int(len(x)), sharpe=sharpe(net), ann_ret=float(net.mean() * 365), mdd=float((np.cumsum(net) - np.maximum.accumulate(np.cumsum(net))).min()),
                boot_p=p, boot_ci90=ci, half1=sharpe(h1), half2=sharpe(h2), gross_sharpe=sharpe(x["gross"]), turnover=float(x["turn"].mean()),
                long_ann=float(x["long"].mean() * 365), short_ann=float(x["short"].mean() * 365), first=str(d.min().date()), last=str(d.max().date()))


# ---------------------------------------------------------------- run
def prepare(P):
    P = P[P["market"].isin(universe_markets(P["market"].unique()))]
    cols = ["price", "sl", "ss", "cl", "cs", "wl", "ws", "oi"]
    Wd = {c: wide(P, c) for c in cols}
    price = Wd["price"]
    r = returns(price, snapshot_ms(P))
    ok = eligible(Wd, price)
    s = (Wd["sl"] - Wd["ss"]) / (Wd["sl"] + Wd["ss"])
    z = s.apply(zscore)
    lp = np.log(price)
    past = [lp - lp.shift(k) for k in (1, 7, 30)]
    whale = ((Wd["wl"] - Wd["ws"]) / (Wd["wl"] + Wd["ws"])).apply(zscore)
    return dict(price=price, r=r, ok=ok, z=z, past=past, whale=whale)


def run(P, out=OUT, quick=False):
    D = prepare(P)
    r, ok, z = D["r"], D["ok"], D["z"]
    e = residual(z, D["past"], ok)
    okz = ok & e.notna()
    W = dict(P=quintile_weights(e, okz), S1=quintile_weights(z, okz), PRICE=quintile_weights(D["past"][1], okz))
    books = {k: book(w, r) for k, w in W.items()}
    act = books["P"].loc[books["P"].active].index
    cut = pd.to_datetime(act, unit="ms", utc=True)
    cut = cut[len(cut) // 2]
    res = dict(plan="PLAN_hl_alt_crowd.md", lag=LAG, cost_bps=COST * 1e4, half_cut=str(cut.date()))
    res["coins_per_day"] = dict(median=float(okz.sum(axis=1)[okz.sum(axis=1) >= MIN_COINS].median()), markets_ever=int(okz.any().sum()),
                                names=sorted(okz.columns[okz.any()].tolist()))
    for k in ("P", "S1", "PRICE"):
        res[k] = summarize(books[k], cut)
    diff = (books["P"]["net"] - books["PRICE"]["net"]).loc[books["P"].active & books["PRICE"].active]
    res["S2"] = dict(days=int(len(diff)), sharpe=sharpe(diff), ann=float(diff.mean() * 365), boot_p=block_boot_p(diff.to_numpy())[0],
                     corr_P_PRICE=float(books["P"]["net"].corr(books["PRICE"]["net"])))
    if not quick:
        res["P"]["rand_p"], res["P"]["rand_median"] = random_p(okz, r, res["P"]["sharpe"])
        res["S1"]["rand_p"], res["S1"]["rand_median"] = random_p(okz, r, res["S1"]["sharpe"])
    res["bh_q"] = dict(zip(("P", "S1", "S2"), bh([res["P"]["boot_p"], res["S1"]["boot_p"], res["S2"]["boot_p"]])))
    # descriptive
    res["decay"] = {str(L): summarize(book(W["P"], r, lag=L), cut) for L in (-1, 0, 1, 3, 4)}
    res["cost20"] = summarize(book(W["P"], r, cost=20e-4), cut)
    res["whale"] = summarize(book(quintile_weights(-D["whale"], ok & D["whale"].notna()), r), cut)  # follow >= 1 M accounts: long what they are long
    x = books["P"].loc[books["P"].active, "net"]
    x.index = pd.to_datetime(x.index, unit="ms", utc=True)
    res["monthly"] = {str(k.date())[:7]: round(float(v), 4) for k, v in x.resample("MS").sum().items()}
    try:
        import research_core as rc
        f1 = rc.crowd()
        xd = x.copy()
        xd.index = xd.index.floor("D")
        j = pd.concat([xd.groupby(level=0).sum(), f1], axis=1, join="inner").dropna()
        res["corr_F1"] = dict(days=int(len(j)), rho=float(j.iloc[:, 0].corr(j.iloc[:, 1])))
    except Exception as ex:  # F1 book needs the full research data; record why it is missing
        res["corr_F1"] = dict(error=f"{type(ex).__name__}: {ex}"[:200])
    p = res["P"]
    res["verdict"] = "PAPER-IZLEME" if (p["sharpe"] > 0 and p["boot_p"] <= 0.10 and p.get("rand_p", 1) <= 0.10 and p["half1"] > 0 and p["half2"] > 0
                                        and res["bh_q"]["P"] <= 0.20 and res["S2"]["ann"] > 0) else "RED"
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/hl_alt_crowd.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.concat({k: b for k, b in books.items()}, axis=1).to_csv(out / "raw/daily_books.csv")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("extract", "run"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.step == "extract":
        P = extract()
        print(P.shape, P["ms"].nunique(), "snapshots; median disp", P["disp"].median())
    else:
        res = run(pd.read_parquet(OUT / "raw/panel.parquet"), quick=a.quick)
        print(json.dumps({k: res[k] for k in ("verdict", "P", "S1", "S2", "PRICE", "bh_q", "corr_F1")}, indent=1, default=float))


if __name__ == "__main__":
    main()
