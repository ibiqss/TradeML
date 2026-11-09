"""The seven suggested CROWD-F1 changes applied as written, with a full breakdown per variant (plan analysis/reports/critique_20261109/PLAN_critique_v2.md).
The formulas are small pure functions so tests/test_critique_formulas.py can check them against hand-computed values.
Usage: python tools/crowd_critique_v2.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_critique_tests import hysteresis, rescaled  # noqa: E402
from crowd_signal_variants import weights  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402

TH = 0.75
HOUR = pd.Timedelta(hours=1)
MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1), test=lambda x: x.index >= rc.SEL1)
LEVELS = ((0.75, 1.0, "0.75-1"), (1.0, 1.5, "1-1.5"), (1.5, np.inf, "1.5+"))


# ------------------------------------------------------------------ formulas
def pile_label(z, dz):
    """'piling' when the 24 h change has the same sign as z24, 'unwinding' otherwise, 'missing' without a change."""
    return pd.Series(np.where(dz.isna() | z.isna(), "missing", np.where(np.sign(dz) == np.sign(z), "piling", "unwinding")), index=z.index)


def relative(zdf):
    """z_rel,i = z_i - mean over coins."""
    return zdf.sub(zdf.mean(axis=1), axis=0)


def beta_neutral(W, B):
    """W - lambda B with lambda = sum(W B) / sum(B B) per day, so that sum(new W x B) = 0; days without betas are left unchanged."""
    lam = (W * B).sum(axis=1, min_count=W.shape[1]) / (B * B).sum(axis=1, min_count=W.shape[1])
    return W.sub(B.mul(lam, axis=0)).where(lam.notna(), W)


def inv_vol(sig):
    """(1 / sigma_i) / mean_j(1 / sigma_j); 1 where sigma is missing. Sums to the number of coins each day."""
    iv = 1 / sig
    return iv.div(iv.mean(axis=1), axis=0).fillna(1.0)


def side_only(z):
    """-1 / +1 / 0 at the 0.75 threshold (no SMA size)."""
    v = z.to_numpy()
    s = np.where(v > TH, -1.0, np.where(v < -TH, 1.0, 0.0))
    s[np.isnan(v)] = 0.0
    return pd.Series(s, index=z.index)


def fixed_hold(w, n):
    """Enter when w != 0, keep that weight for n days, then decide again."""
    v, out, i = w.to_numpy(), np.zeros(len(w)), 0
    while i < len(v):
        if v[i] != 0:
            out[i:i + n] = v[i]
            i += n
        else:
            i += 1
    return pd.Series(out, index=w.index)


def top_label(top, z, absolute):
    """'same' / 'diverge' / 'missing': the big accounts' side against the crowd's. absolute: top is the ratio (> 1 = long heavy); otherwise top is its z (sign)."""
    big_long = top > 1.0 if absolute else top > 0
    return pd.Series(np.where(top.isna() | z.isna(), "missing", np.where(big_long == (z > 0), "same", "diverge")), index=z.index)


def entry_stats(w, net):
    """(number of trades, net / entered notional in bps). A trade starts when the position opens or flips; w is in full-size units, notional = |w| / 3."""
    v = w.to_numpy()
    prev = np.r_[0.0, v[:-1]]
    start = (v != 0) & (np.sign(v) != np.sign(prev))
    notional = float(np.abs(v[start]).sum() / 3)
    return int(start.sum()), (float(net.sum()) / notional * 1e4 if notional else float("nan"))


def walk_forward_mask(label, ret, groups):
    """Each calendar year keep the group with the higher mean of ret on all earlier days (pooled rows of (label, ret)); the first year and 'missing' days are unfiltered. Returns {year: group}."""
    out = {}
    for y in sorted(set(ret.index.year)):
        past = ret[ret.index.year < y]
        lab = label.reindex(past.index) if not label.index.has_duplicates else label[label.index.year < y]
        means = {g: past[(lab == g).to_numpy()].mean() for g in groups}
        out[y] = max(means, key=means.get) if len(past) and all(np.isfinite(v) for v in means.values()) else None
    return out


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days, grid = lab.days, lab.grid
    mask = (days >= rc.SEL0) & (days < rc.END)
    Z, REG, LOGZ, TOPZ, TOPR, FWD, SIG, DZ = {}, {}, {}, {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        Z[s] = f["z24"].reindex(days)
        DZ[s] = Z[s] - f["z24"].shift(24).reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        LOGZ[s] = cc.z(np.log(cn.glob_ratio(s, grid))).rolling(24, min_periods=12).mean().reindex(days)
        TOPZ[s] = f["toptrader_z"].rolling(24, min_periods=12).mean().reindex(days)
        m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_toptrader_long_short_ratio"])
        m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
        TOPR[s] = cc.known(m.sort_index()["sum_toptrader_long_short_ratio"].astype(float).dropna(), grid).rolling(24, min_periods=12).mean().reindex(days)
        FWD[s] = (f["close"].shift(-24) / f["close"] - 1).reindex(days)
        SIG[s] = f["close"].reindex(days).pct_change(fill_method=None).rolling(30, min_periods=20).std()

    def coin_net(s, w, mode="maker"):
        n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=days), mode, lab.wins.get(s))
        x = s20.win(n, sr.START, sr.END)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    def book(W, mode="maker"):
        return pd.concat([coin_net(s, W[s], mode) for s in ca.REF], axis=1).fillna(0).sum(axis=1)

    def stats(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1))

    btc = lab.fr["BTC"]["close"].reindex(days).pct_change(fill_method=None).shift(-1)

    def full(W):
        x = book(W)
        idx = x.index
        r = dict(**stats(x), by_year={str(y): round(rc.sharpe(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        r["coins"] = {s: round(rc.sharpe(coin_net(s, W[s])), 2) for s in ca.REF}
        r["long_side"] = round(rc.sharpe(book({s: W[s].clip(lower=0) for s in ca.REF})), 2)
        r["short_side"] = round(rc.sharpe(book({s: W[s].clip(upper=0) for s in ca.REF})), 2)
        n_tr, net_sum, notional = 0, 0.0, 0.0
        price, fund = 0.0, 0.0
        for s in ca.REF:
            w = W[s].where(mask, 0.0)
            n, bps = entry_stats(w, coin_net(s, W[s]))
            n_tr += n
            net_sum += float(coin_net(s, W[s]).sum())
            notional += float(coin_net(s, W[s]).sum()) / (bps / 1e4) if bps and np.isfinite(bps) else 0.0
            f = lab.fr[s]
            held = (W[s] / 3).reindex(f.index).ffill().fillna(0.0).shift(1).fillna(0.0)
            m = (f.index >= rc.SEL0) & (f.index < rc.END)
            price += float((held * f["close"].pct_change(fill_method=None).fillna(0.0))[m].sum())
            fund += float((-held * f["fund_hourly"])[m].sum())
        yrs = len(x) / 365
        r["trades"], r["net_bps_per_entered_notional"] = n_tr, round(net_sum / notional * 1e4, 1) if notional else None
        r["annual_arithmetic_pct"] = dict(price=round(price / yrs * 100, 1), funding=round(fund / yrs * 100, 1), costs=round((float(x.sum()) - price - fund) / yrs * 100, 1))
        b = btc.reindex(idx).fillna(0.0)
        r["beta_to_btc"] = round(float(np.cov(x, b)[0, 1] / b.var()), 3)
        for rt, side in ((20, 0.0010), (40, 0.0020)):
            ce.TAKER = side
            r[f"sharpe_taker_{rt}bps"] = round(rc.sharpe(book(W, "taker")), 2)
        return r, x

    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}
    res = dict(schema_version="crowd_critique_v2", facts={}, variants={})
    res["base"], base = full(wbase)
    res["sanity"] = dict(f1_equals_research_core=float((pd.concat([base, rc.crowd(TH, "REAL_USDT_BNB")], axis=1).dropna().diff(axis=1).iloc[:, 1]).abs().max()),
                         hold_1_equals_f1=all((fixed_hold(wbase[s], 1) == wbase[s]).all() for s in ca.REF))
    print("sanity", res["sanity"], "| base", res["base"], flush=True)

    # facts: contrarian next-24h gross return, F1 days
    rows = []
    for s in ca.REF:
        m = (Z[s].abs() >= TH) & FWD[s].notna() & mask
        rows.append(pd.DataFrame(dict(ret=-np.sign(Z[s][m]) * FWD[s][m] * 1e4, z=Z[s][m], pile=pile_label(Z[s], DZ[s])[m], topabs=top_label(TOPR[s], Z[s], True)[m], topz=top_label(TOPZ[s], Z[s], False)[m],
                                  big=np.where(TOPR[s][m].isna(), "missing", np.where(TOPR[s][m] > 1, "big_long", "big_short"))), index=Z[s][m].index))
    F = pd.concat(rows).sort_index()

    def cell(m):
        x = F.ret[m]
        return dict(n=int(len(x)), mean_bps=round(float(x.mean()), 1) if len(x) else None, t=round(rc.tstat_clustered(x, x.index), 2) if len(x) > 2 else None)
    per = dict(all=np.ones(len(F), bool), selection=F.index < rc.SEL1, test=F.index >= rc.SEL1)
    res["facts"]["speed_by_level"] = {p: {f"{name}|{'crowd_long' if sd > 0 else 'crowd_short'}|{g}": cell(pm & (F.z.abs() >= lo) & (F.z.abs() < hi) & (np.sign(F.z) == sd) & (F.pile == g))
                                          for lo, hi, name in LEVELS for sd in (1, -1) for g in ("piling", "unwinding")} for p, pm in per.items()}
    res["facts"]["top_four_cells"] = {p: {f"{'crowd_long' if sd > 0 else 'crowd_short'}|{b}": cell(pm & (np.sign(F.z) == sd) & (F.big == b)) for sd in (1, -1) for b in ("big_long", "big_short")} for p, pm in per.items()}
    print("speed_by_level all", res["facts"]["speed_by_level"]["all"], flush=True)
    print("top_four_cells all", res["facts"]["top_four_cells"]["all"], "| test", res["facts"]["top_four_cells"]["test"], flush=True)

    pile = {s: pile_label(Z[s], DZ[s]) for s in ca.REF}
    topz = {s: top_label(TOPZ[s], Z[s], False) for s in ca.REF}
    topa = {s: top_label(TOPR[s], Z[s], True) for s in ca.REF}
    wf_pile = walk_forward_mask(F.pile, F.ret, ("piling", "unwinding"))
    wf_top = walk_forward_mask(F.topz, F.ret, ("same", "diverge"))
    res["walk_forward_choices"] = dict(F2={str(k): v for k, v in wf_pile.items()}, TOPZ={str(k): v for k, v in wf_top.items()})

    def yearly(lbl, choice, s):
        keep = pd.Series([choice.get(d.year) for d in days], index=days)
        return wbase[s].where(keep.isna() | (lbl == keep) | (lbl == "missing"), 0.0)

    zdf, sig = pd.DataFrame(Z), pd.DataFrame(SIG)
    rel = relative(zdf)
    rs = {s: weights(rel[s], REG[s]) for s in ca.REF}
    scaled = {s: weights(rescaled(rel[s], Z[s]), REG[s]) for s in ca.REF}
    cl = pd.DataFrame({s: lab.fr[s]["close"].reindex(days).pct_change(fill_method=None) for s in ca.REF})
    mkt = cl.mean(axis=1)
    B = pd.DataFrame({s: cl[s].rolling(60, min_periods=30).cov(mkt) / mkt.rolling(60, min_periods=30).var() for s in ca.REF})
    wd = pd.DataFrame(scaled)
    bn = beta_neutral(wd, B)
    iv = inv_vol(sig)
    V = dict(F2_PILE={s: wbase[s].where(pile[s] == "piling", 0.0) for s in ca.REF}, F2_UNWIND={s: wbase[s].where(pile[s] == "unwinding", 0.0) for s in ca.REF}, F2_WF={s: yearly(pile[s], wf_pile, s) for s in ca.REF},
             LOG={s: weights(LOGZ[s], REG[s]) for s in ca.REF}, REL_RAW=rs, REL_SCALED=scaled, REL_NEUTRAL={s: scaled[s] - wd.mean(axis=1) for s in ca.REF}, REL_BETA={s: bn[s] for s in ca.REF},
             VOL_Q1={s: side_only(Z[s]) * iv[s] for s in ca.REF}, VOL_SMA={s: wbase[s] * iv[s] for s in ca.REF},
             HYST={s: hysteresis(Z[s], REG[s]) for s in ca.REF}, HOLD_3={s: fixed_hold(wbase[s], 3) for s in ca.REF}, HOLD_7={s: fixed_hold(wbase[s], 7) for s in ca.REF}, HOLD_14={s: fixed_hold(wbase[s], 14) for s in ca.REF},
             TOPZ_SAME={s: wbase[s].where(topz[s].isin(("same", "missing")), 0.0) for s in ca.REF}, TOPZ_DIV={s: wbase[s].where(topz[s].isin(("diverge", "missing")), 0.0) for s in ca.REF},
             TOPABS_SAME={s: wbase[s].where(topa[s].isin(("same", "missing")), 0.0) for s in ca.REF}, TOPABS_DIV={s: wbase[s].where(topa[s].isin(("diverge", "missing")), 0.0) for s in ca.REF}, TOPZ_WF={s: yearly(topz[s], wf_top, s) for s in ca.REF})
    pv = {}
    for n, W in V.items():
        r, x = full(W)
        x = x.reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), x.to_numpy())
        pv[n] = g["p_gain_le_0"]
        r["vs_f1"] = dict(**g, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()})
        res["variants"][n] = r
        print(n, {k: r[k] for k in ("sharpe", "half1", "half2", "test", "annual_pct", "max_dd_pct", "trades", "net_bps_per_entered_notional", "beta_to_btc")}, r["vs_f1"], flush=True)
    order, cut = sorted(pv, key=pv.get), 0
    for i, n in enumerate(order, 1):
        cut = i if pv[n] <= 0.20 * i / len(order) else cut
    for i, n in enumerate(order, 1):
        v = res["variants"][n]["vs_f1"]
        res["variants"][n]["paper_watch"] = bool(i <= cut and pv[n] <= 0.10 and min(v["half1"], v["half2"], v["test"]) >= 0)
    print("paper_watch", [n for n, v in res["variants"].items() if v["paper_watch"]], "| walk forward", res["walk_forward_choices"], flush=True)
    (out / "crowd_critique_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
