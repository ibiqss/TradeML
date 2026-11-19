"""Hyperliquid altcoin crowding, F1-style episodes (plan analysis/reports/hl_alt_crowd_20261119/PLAN_hl_alt_episodes.md).

Panel, universe, returns, lag and statistics come unchanged from tools/hl_alt_crowd.py. Each coin enters against the crowd when |x| >= 1.0 and
leaves when |x| < 0.5 or it leaves the universe; positions are +-1 / max(n_active, 10) and hedged with an equal-weight basket of eligible coins.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_alt_crowd as hc  # noqa: E402

OUT = hc.OUT
ENTER, EXIT, MIN_DIV = 1.0, 0.5, 10
FAMILY = "hl_alt_episodes_v1"


def episodes(x, ok, enter=ENTER, exit_=EXIT, gate=None, flip=True):
    """Side per (t, coin): -sign(x) while an episode is open. Opens at |x| >= enter (and gate True, if given); closes at |x| < exit_,
    a NaN x, or the coin leaving the universe."""
    X, OK = x.to_numpy(float), ok.to_numpy(bool)
    G = None if gate is None else gate.to_numpy(bool)
    side = np.zeros_like(X)
    cur = np.zeros(X.shape[1])
    for i in range(X.shape[0]):
        v = X[i]
        valid = OK[i] & np.isfinite(v)
        close = ~valid | (np.abs(np.nan_to_num(v)) < exit_)
        if flip:  # crowd flipped to our side (not stated in the plan; the no-flip row is reported)
            close |= (cur != 0) & (np.sign(np.nan_to_num(v)) == cur)
        cur = np.where(close, 0.0, cur)
        open_ = (cur == 0) & valid & (np.abs(np.nan_to_num(v)) >= enter)
        if G is not None:
            open_ &= G[i]
        cur = np.where(open_, -np.sign(np.nan_to_num(v)), cur)
        side[i] = cur
    return pd.DataFrame(side, index=x.index, columns=x.columns)


def weights(side, ok, hedge=True, min_div=MIN_DIV):
    n = (side != 0).sum(axis=1)
    w = side.div(np.maximum(n, min_div), axis=0)
    if hedge:
        m = ok.sum(axis=1)
        h = (-w.sum(axis=1) / m.where(m > 0)).fillna(0.0)
        w = w + ok.astype(float).mul(h, axis=0)
    return w


def book(w, r, lag=hc.LAG, cost=hc.COST):
    W = w.shift(lag).fillna(0.0)
    R = r.fillna(0.0)
    gross = (W * R).sum(axis=1)
    turn = W.diff().abs().sum(axis=1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    return pd.DataFrame(dict(net=gross - turn * cost, gross=gross, turn=turn, long=(W.clip(lower=0) * R).sum(axis=1),
                             short=(W.clip(upper=0) * R).sum(axis=1), active=W.abs().sum(axis=1) > 0, n=(W != 0).sum(axis=1)))


def summ(b, cut):
    s = hc.summarize(b, cut)
    x = b.loc[b.active]
    s["active_share"] = float(b["active"].mean())
    return s


def attribution(w, r, b, lag=hc.LAG):
    """Per-coin gross PnL, the coins behind the top 10 days, leave-one-coin-out and drop-top-3-coins gross Sharpe (descriptive)."""
    W = w.shift(lag).fillna(0.0)
    C = W * r.fillna(0.0)
    act = b["active"]
    tot = C[act].sum().sort_values()
    top_days = b.loc[act, "gross"].nlargest(10).index
    days = {str(pd.to_datetime(t, unit="ms", utc=True).date()): {c: round(float(v), 4) for c, v in C.loc[t].abs().nlargest(3).items() if v}
            | {"day_gross": round(float(b.loc[t, "gross"]), 4)} for t in top_days}
    loo = {c: hc.sharpe((C.drop(columns=c).sum(axis=1))[act]) for c in tot.index[-5:]}
    drop3 = hc.sharpe(C.drop(columns=tot.index[-3:]).sum(axis=1)[act])
    big = r.abs().stack().nlargest(10)
    return dict(coin_total_top=dict(tot.tail(8).round(4)), coin_total_bottom=dict(tot.head(5).round(4)), top10_days=days,
                leave_one_out_gross=loo, drop_top3_coins_gross=drop3,
                largest_abs_returns=[(str(pd.to_datetime(t, unit="ms", utc=True).date()), c, round(float(v), 3)) for (t, c), v in big.items()])


def run(P, out=OUT):
    D = hc.prepare(P)
    P2 = P[P["market"].isin(hc.universe_markets(P["market"].unique()))]
    cl, cs = hc.wide(P2, "cl"), hc.wide(P2, "cs")
    zc = ((cl - cs) / (cl + cs)).apply(hc.zscore).reindex_like(D["z"])
    zn, zw, ok, r = D["z"], D["whale"], D["ok"], D["r"]
    X = dict(E1=(zc, None), E2=(zn, None), E3=(zc, np.sign(zw) == -np.sign(zc)), E4=((zc - zw) / 2, None))
    res = dict(plan="PLAN_hl_alt_episodes.md", lag=hc.LAG, enter=ENTER, exit=EXIT)
    sides = {k: episodes(x, ok, gate=g) for k, (x, g) in X.items()}
    books = {k: book(weights(s, ok), r) for k, s in sides.items()}
    act = pd.to_datetime(books["E1"].index[books["E1"].active], unit="ms", utc=True)
    cut = act[len(act) // 2]
    res["half_cut"] = str(cut.date())
    for k, b in books.items():
        res[k] = summ(b, cut)
        res[k]["cost20"] = hc.sharpe(book(weights(sides[k], ok), r, cost=20e-4).loc[b.active, "net"])
        res[k]["unhedged"] = summ(book(weights(sides[k], ok, hedge=False), r), cut)
        res[k]["decay_net"] = {str(L): hc.sharpe(book(weights(sides[k], ok), r, lag=L).loc[lambda d: d.active, "net"]) for L in (0, 1, 3)}
        res[k]["coins_active_mean"] = float((sides[k] != 0).sum(axis=1).mean())
        res[k]["no_flip_close"] = summ(book(weights(episodes(X[k][0], ok, gate=X[k][1], flip=False), ok), r), cut)
        raw = weights(sides[k], ok, hedge=False).shift(hc.LAG).fillna(0.0)
        res[k]["pre_hedge_net_exposure_mean"] = float(raw.sum(axis=1)[books[k].active].mean())
        res[k]["coin_pnl_share_unhedged"] = float((raw * r.fillna(0.0)).sum(axis=1)[books[k].active].sum() / books[k].loc[books[k].active, "gross"].sum())
        res[k]["episodes"] = int(((sides[k] != 0) & (sides[k].shift(1).fillna(0) != sides[k])).sum().sum())
    q = hc.bh([res[k]["boot_p"] for k in books])
    for k, qq in zip(books, q):
        x = res[k]
        x["q"] = qq
        x["status"] = "PAPER-IZLEME" if (x["sharpe"] > 0 and x["boot_p"] <= 0.10 and x["half1"] > 0 and x["half2"] > 0 and qq <= 0.20 and x["cost20"] > 0) else "RED"
        m = books[k].loc[books[k].active, "net"]
        m.index = pd.to_datetime(m.index, unit="ms", utc=True)
        x["monthly"] = {str(t.date())[:7]: round(float(v), 4) for t, v in m.resample("MS").sum().items()}
    try:
        import research_core as rc
        f1 = rc.crowd()
        for k, b in books.items():
            s = b["net"].copy()
            s.index = pd.to_datetime(s.index, unit="ms", utc=True).floor("D")
            j = pd.concat([s.groupby(level=0).sum(), f1], axis=1, join="inner").dropna()
            res[k]["corr_F1"] = float(j.iloc[:, 0].corr(j.iloc[:, 1]))
    except Exception as ex:
        res["corr_F1_error"] = f"{type(ex).__name__}: {ex}"[:200]
    res["E2_attribution"] = attribution(weights(sides["E2"], ok), r, books["E2"])
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/hl_alt_episodes.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.concat(books, axis=1).to_csv(out / "raw/episodes_books.csv")
    return res


if __name__ == "__main__":
    res = run(pd.read_parquet(OUT / "raw/panel.parquet"))
    for k in ("E1", "E2", "E3", "E4"):
        x = res[k]
        print(k, x["status"], "net %.2f gross %.2f P %.3f q %.3f halves %.2f/%.2f c20 %.2f turn %.3f active %.1f eps %d unhedged %.2f decay %s F1 %s" % (
            x["sharpe"], x["gross_sharpe"], x["boot_p"], x["q"], x["half1"], x["half2"], x["cost20"], x["turnover"], x["coins_active_mean"],
            x["episodes"], x["unhedged"]["sharpe"], {a: round(b, 2) for a, b in x["decay_net"].items()}, round(x.get("corr_F1", float("nan")), 2)))
