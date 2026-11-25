"""Independent legs 1-3: Upbit premium fade (XPREM_KR), Coinbase premium follow (XPREM_CB), DefiLlama fees / revenue / TVL momentum (DEFI).

Plan: analysis/reports/indep_legs_20261125/PLAN_indep_legs.md (commit d83cd3a8, before signal data).
Book: xsm_robust.weights (weekly top-K long / bottom-K short), mean of the 7 rebalance-weekday sub-books, signal lagged one day (DefiLlama data
dated <= d - 2), measured cost buckets, real funding, delist penalty.
Usage: py tools/indep_legs.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import binance_alts_study as bas  # noqa: E402
import research_core as rc  # noqa: E402
import xsm_full_universe as xfu  # noqa: E402
import xsm_robust as xr  # noqa: E402

PLAN = "analysis/reports/indep_legs_20261125/PLAN_indep_legs.md"
SNAP = ROOT / "data/snapshots/indep_legs_20261125"
OUT = ROOT / "analysis/reports/indep_legs_20261125"
STABLE = {"USDC", "USDT", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "USDE", "USD1", "PYUSD", "RLUSD", "EUR", "EURI", "XUSD", "BFUSD"}
SS, KS = (1, 3, 7), (3, 5, 8)
DEFI_SIGS = ("FEES_G", "REV_G", "TVL_G")
PRIMARY = {"XPREM_KR": "XPREM_KR_S3_K5", "XPREM_CB": "XPREM_CB_S3_K5", "DEFI": "DEFI_FEES_G_K5"}
MIN_VENUE_VOL = 1e6


# ------------------------------------------------------------------ pure pieces
def split_mult(col):
    for pre, m in (("1000000", 1e6), ("1000", 1e3)):
        if col.startswith(pre) and len(col) > len(pre):
            return col[len(pre):], m
    return col, 1.0


def base_map(columns):
    """venue base ticker -> (panel column, multiplier); the plain ticker wins over a 1000X duplicate."""
    out = {}
    for c in sorted(columns, key=lambda c: split_mult(c)[1]):
        b, m = split_mult(c)
        out.setdefault(b, (c, m))
    return out


def cost_side(qvol):
    med = qvol.rolling(30, min_periods=10).median()
    c = pd.DataFrame(11.3e-4, index=qvol.index, columns=qvol.columns)
    c = c.mask(med >= 10e6, 8.5e-4).mask(med >= 30e6, 8.0e-4).mask(med >= 100e6, 6.7e-4)
    return c


def simulate(close, fund, W, cside, mult=1.0):
    """Weights known at d 00:00 held over (d, d+1] (accrual day d+1), as bas.simulate_xs_weights, with per-coin measured cost."""
    ret = close.pct_change(fill_method=None)
    held = W.shift(1).fillna(0.0)
    miss = (held != 0) & ret.isna()
    price = (held * ret.fillna(0.0)).sum(axis=1) - (held.abs() * miss * bas.DELIST_PENALTY).sum(axis=1)
    fpn = (-held * fund.reindex_like(held).fillna(0.0)).sum(axis=1)
    dw = W.diff().abs().fillna(W.abs())
    cost = (dw * cside.reindex_like(W).ffill().fillna(11.3e-4)).sum(axis=1).shift(1).fillna(0.0) * mult
    turn = dw.sum(axis=1).shift(1).fillna(0.0)
    return dict(net=price + fpn - cost, price=price, fund=fpn, cost=cost, turn=turn,
                long=(held.clip(lower=0) * ret.fillna(0.0)).sum(axis=1), short=(held.clip(upper=0) * ret.fillna(0.0)).sum(axis=1))


def ensemble_weights(score, close, k):
    return sum(xr.weights(score, close, k, wd) for wd in range(7)) / 7.0


def own_z(x, win=90, minp=60):
    m, s = x.rolling(win, min_periods=minp).mean(), x.rolling(win, min_periods=minp).std()
    return (x - m) / s.replace(0, np.nan)


def relative_premium(venue_close, binance_close, btc, bmap):
    """rp_i = log(V_i / V_BTC) - log(B_i / m_i / B_BTC) on panel columns (B_i / m_i = price of one coin); venue columns are base tickers incl. BTC."""
    out = {}
    vb, bb = np.log(venue_close["BTC"]), np.log(btc)
    for b in venue_close.columns:
        if b == "BTC" or b in STABLE or b not in bmap:
            continue
        col, m = bmap[b]
        rp = (np.log(venue_close[b]) - vb) - (np.log(binance_close[col] / m) - bb)
        rp = rp.where(rp.abs() <= 0.5)
        first = rp.dropna().abs().iloc[:30]
        if len(first) < 30 or first.median() > 0.2:
            continue
        out[col] = rp
    return pd.DataFrame(out, index=binance_close.index)


def premium_score(rp, s, direction):
    z = own_z(rp.rolling(s, min_periods=s).mean())
    return direction * z


def growth(daily, n=30, minobs=20):
    a = daily.rolling(n, min_periods=minobs).sum()
    b = a.shift(n)
    return np.log(a.where(a > 0) / b.where(b > 0))


# ------------------------------------------------------------------ loaders
def binance_btc(days):
    k = pd.read_parquet(ROOT / "data/snapshots/listings_20261122/BTCUSDT_1d.parquet")
    return pd.Series(k["close"].to_numpy(), index=k.index + pd.Timedelta(days=1)).reindex(days)


def load_venue(kind, days, binance_btc):
    """Daily close at d 00:00 UTC (candle of day d - 1) and 30-day median USD volume, columns = base tickers."""
    close, vol = {}, {}
    if kind == "upbit":
        for p in (SNAP / "upbit").glob("KRW-*.parquet"):
            df = pd.read_parquet(p)
            b = p.stem.split("-", 1)[1]
            idx = df.index + pd.Timedelta(days=1)
            close[b] = pd.Series(df["close"].to_numpy(), index=idx).reindex(days)
            vol[b] = pd.Series(df["quote_volume_krw"].to_numpy(), index=idx).reindex(days)
        close, vol = pd.DataFrame(close), pd.DataFrame(vol)
        krw_usd = close["BTC"] / binance_btc  # KRW per USD(T), implied from BTC
        vol = vol.div(krw_usd, axis=0)
    else:
        prods = json.loads((SNAP / "coinbase/products.json").read_text(encoding="utf-8"))
        for x in prods:
            p = SNAP / f"coinbase/{x['id']}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            idx = df.index + pd.Timedelta(days=1)
            close[x["base_currency"]] = pd.Series(df["close"].to_numpy(), index=idx).reindex(days)
            vol[x["base_currency"]] = pd.Series(df["quote_volume"].to_numpy(), index=idx).reindex(days)
        close, vol = pd.DataFrame(close), pd.DataFrame(vol)
    return close, vol.rolling(30, min_periods=10).median()


def load_defi(days, bmap):
    s = pd.read_parquet(SNAP / "defillama/series_long.parquet")
    out = {}
    for kind, name in (("dailyFees", "FEES"), ("dailyRevenue", "REV"), ("tvl", "TVL")):
        d = s[s["kind"] == kind].groupby(["day", "symbol"])["v"].sum().unstack()
        d.index = pd.DatetimeIndex(d.index)
        d = d.reindex(days)
        cols = {b: bmap[b][0] for b in d.columns if b in bmap and b not in STABLE and b != "BTC"}
        out[name] = d[list(cols)].rename(columns=cols)
    return out


# ------------------------------------------------------------------ study
def build_scores(panel, elig, bmap, legs=tuple(PRIMARY)):
    close, days = panel["close"], panel["close"].index
    btc = binance_btc(days)
    grid = {}
    cover = {}
    for leg, kind, direction in (("XPREM_KR", "upbit", -1.0), ("XPREM_CB", "coinbase", 1.0)):
        if leg not in legs:
            continue
        vc, vv = load_venue(kind, days, btc)
        rp = relative_premium(vc, close, btc, bmap)
        vok = pd.DataFrame({col: vv[b] for b, (col, _) in bmap.items() if col in rp.columns and b in vv}, index=days).reindex(columns=rp.columns)
        ok = elig.reindex(columns=rp.columns).fillna(False) & (vok >= MIN_VENUE_VOL)
        for s in SS:
            sc = premium_score(rp, s, direction).where(ok)
            grid[(leg, f"S{s}")] = sc.shift(1)  # one-day lag
        cover[leg] = grid[(leg, "S3")].notna().sum(axis=1)
    if "DEFI" not in legs:
        return grid, cover
    defi = load_defi(days, bmap)
    lagged = {k: v.shift(2) for k, v in defi.items()}  # only data dated <= d - 2 at d
    sigs = dict(FEES_G=growth(lagged["FEES"]), REV_G=growth(lagged["REV"]),
                TVL_G=np.log(lagged["TVL"].where(lagged["TVL"] > 1e6) / lagged["TVL"].shift(30).where(lagged["TVL"].shift(30) > 1e6)))
    for name, sg in sigs.items():
        ok = elig.reindex(columns=sg.columns).fillna(False)
        grid[("DEFI", name)] = sg.where(ok & np.isfinite(sg)).shift(1)
    cover["DEFI"] = grid[("DEFI", "FEES_G")].notna().sum(axis=1)
    return grid, cover


def run_grid(panel, grid, cside):
    close, fund = panel["close"], panel["fund_sum"]
    res, W_all = {}, {}
    for (leg, var), sc in grid.items():
        sc = sc.reindex(columns=close.columns)
        for k in KS:
            name = f"{leg}_{var}_K{k}"
            W = ensemble_weights(sc, close, k)
            res[name] = simulate(close, fund, W, cside)
            W_all[name] = W
    return res, W_all


def stats(x):
    x = pd.Series(x)
    return dict(sharpe=round(rc.sharpe(x), 2), total_pct=round(float(x.sum() * 100), 1), periods={k: v.get("sharpe") for k, v in rc.periods(x).items()})


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q, prev = np.empty_like(p), 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, p[i] * len(p) / r)
        q[i] = prev
    return q


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--legs", nargs="*", default=list(PRIMARY), help="subset for a preliminary run (no ledger, BH over the subset only)")
    ap.add_argument("--out", default=None, help="json path for a preliminary run")
    ap.add_argument("--final", action="store_true", help="official run on the given legs (others cancelled by the user); BH over these legs")
    a = ap.parse_args()
    legs = [x for x in PRIMARY if x in a.legs]
    prelim = len(legs) < len(PRIMARY) and not a.final
    panel = xfu.load_panel()
    close = panel["close"]
    days = close.index
    mask = (days >= rc.SEL0) & (days < rc.END)
    sel = (days >= rc.SEL0) & (days < rc.SEL1)
    late = (days >= rc.HALF) & (days < rc.END)
    elig = bas.eligible_mask(close, panel["qvol"], min_vol=bas.MIN_MED_VOL_USD)
    bmap = base_map(close.columns)
    cside = cost_side(panel["qvol"])
    grid, cover = build_scores(panel, elig, bmap, legs)
    sims, W_all = run_grid(panel, grid, cside)
    from research_eval import LEDGER, Ctx, _git, append_ledger
    ctx = Ctx()
    stk = pd.read_csv(ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)
    if stk.index.tz is None:
        stk.index = stk.index.tz_localize("UTC")
    Hs = stk["H"].reindex(days).fillna(0.0)
    F1 = ctx.sl["CROWD_F1"].reindex(days).fillna(0.0)
    res = dict(plan=PLAN, coverage={k: dict(median_coins=float(v[mask].median()), by_year={str(y): float(g.median()) for y, g in v[mask].groupby(v[mask].index.year)})
                                    for k, v in cover.items()})
    prim_eval = {}
    for leg, pname in ((x, PRIMARY[x]) for x in legs):
        net = sims[pname]["net"]
        trades = int((W_all[pname].diff().fillna(W_all[pname]).abs() > 1e-12).sum().sum())
        prim_eval[leg] = (net, trades)
    first = {leg: ctx.evaluate_series(PRIMARY[leg], net[mask], tr) for leg, (net, tr) in prim_eval.items()}
    qs = dict(zip(legs, bh([first[leg]["p"] for leg in legs])))
    for leg, pname in ((x, PRIMARY[x]) for x in legs):
        net, tr = prim_eval[leg]
        ev = ctx.evaluate_series(pname, net[mask], tr, q=float(qs[leg]))
        cells = [c for c in sims if c.startswith(leg + "_")]
        M = pd.DataFrame({c: sims[c]["net"][mask] for c in cells})
        pbo = rc.pbo_cscv(M.to_numpy(), S=16)
        gsh = M[M.index < rc.SEL1].apply(rc.sharpe)
        x2 = simulate(close, panel["fund_sum"], W_all[pname], cside, mult=2.0)["net"]
        cf, ch = float(net[mask].corr(F1[mask])), float(net[mask].corr(Hs[mask]))
        g = dict(evaluate_series=ev["status"] != "RED", pbo=pbo["pbo"] <= 0.5 and float(gsh.median()) > 0,
                 cost2x=rc.sharpe(x2[sel]) > 0, independence=abs(cf) <= 0.3 and abs(ch) <= 0.3, since_2024=rc.sharpe(net[late]) > 0)
        s = sims[pname]
        res[leg] = dict(primary=pname, status="PAPER-IZLEME" if all(g.values()) else "RED", gates=g, q_bh=round(float(qs[leg]), 3),
                        eval={k: ev[k] for k in ("status", "gates", "p", "periods", "period_sharpe", "dsr", "psr") if k in ev},
                        net=stats(net[mask]), long=stats(s["long"][mask]), short=stats(s["short"][mask]), fund_pct=round(float(s["fund"][mask].sum() * 100), 1),
                        cost_pct=round(float(s["cost"][mask].sum() * 100), 1), turnover_per_day=round(float(s["turn"][mask].mean()), 3),
                        cost2x_sel_sharpe=round(rc.sharpe(x2[sel]), 2), corr_F1=round(cf, 3), corr_H=round(ch, 3), since_2024_sharpe=round(rc.sharpe(net[late]), 2),
                        yearly={str(y): round(rc.sharpe(v), 2) for y, v in net[mask].groupby(net[mask].index.year)},
                        grid=dict(pbo=round(pbo["pbo"], 3), sel_sharpe={c: round(float(v), 2) for c, v in gsh.items()}, median=round(float(gsh.median()), 2),
                                  test_sharpe={c: round(rc.sharpe(M.loc[M.index >= rc.SEL1, c]), 2) for c in cells}),
                        contribution=rc.contribution(net.reindex(ctx.sl.index).fillna(0.0)), trades=tr)
        if leg == "XPREM_KR":
            res[leg]["note"] = "Upbit delisted markets missing (survivorship); best verdict PAPER-IZLEME at zero weight"
    if a.final and len(legs) < len(PRIMARY):
        res["cancelled_legs"] = [x for x in PRIMARY if x not in legs]
    if prelim:
        res["preliminary"] = f"legs {legs}; BH over this subset only; no ledger"
        Path(a.out or "indep_legs_prelim.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    else:
        OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
        (OUT / "raw/indep_legs.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        pd.DataFrame({c: v["net"][mask] for c, v in sims.items()}).to_parquet(OUT / "raw/grid_daily.parquet")
    if not a.no_ledger and not prelim:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for leg, pname in ((x, PRIMARY[x]) for x in legs):
            r = res[leg]
            append_ledger(LEDGER, dict(at=now, name=pname, family="indep_legs_v1", source=leg.lower(), plan=PLAN, code_sha=sha, commit=commit, tool_dirty=dirty,
                                       hold=7, posthoc=False, trades=r["trades"], sharpe=r["net"]["sharpe"], p=r["eval"].get("p"), q=r["q_bh"],
                                       dsr=r["eval"].get("dsr"), status=r["status"], flags=[]))
            append_ledger(LEDGER, dict(at=now, name=f"{leg}_GRID", family="indep_legs_v1", source=leg.lower(), plan=PLAN, code_sha=sha, commit=commit,
                                       tool_dirty=dirty, hold=7, posthoc=False, trades=None, sharpe=r["grid"]["median"], p=None, q=None, dsr=None,
                                       status="GRID", flags=["ROBUSTNESS"]))
    for leg in legs:
        r = res[leg]
        print(leg, r["status"], r["gates"], "net", r["net"], "corrF1", r["corr_F1"], "yearly", r["yearly"], "pbo", r["grid"]["pbo"], "grid med", r["grid"]["median"],
              "eval", r["eval"].get("status"), r["eval"].get("p"), "F1add", r["contribution"]["add"]["CROWD_F1"], flush=True)
    print("coverage", res["coverage"])


if __name__ == "__main__":
    main()
