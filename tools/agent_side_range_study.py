"""Sideways range-edge reversal with confirmation (E1 zone / E2 reclaim / E3 ATR band x confirmations).

Plan: analysis/strategy_factory/ideas/agent_side_range_20261013/PLAN.md (written before any test outcome). Exploration only.

Usage: python tools/agent_side_range_study.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402

SEL_A, SEL_B, SPLIT = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2023-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC")
END, L3 = pd.Timestamp("2026-10-11", tz="UTC"), pd.Timestamp("2026-07-11", tz="UTC")
COST = 0.001
ER_MAX = 0.25
GRID = list(itertools.product(("E1", "E2", "E3"), (10, 20), ("C0", "CC", "CP", "CF", "CO"), (48, 96)))


def er14(f):
    c = f["close"]
    d = c[c.index.hour == 0]
    er = (d - d.shift(14)).abs() / d.diff().abs().rolling(14).sum()
    return er


def prep(f):
    c, h, l = f["close"], f["high"], f["low"]
    er_d = er14(f)
    side_h = (er_d.reindex(f.index).ffill() < ER_MAX).to_numpy()
    atr = (np.log(c).diff().rolling(720, min_periods=360).std() * math.sqrt(24) * c).to_numpy()
    z24 = f["global_ls_z"].rolling(24, min_periods=12).mean()
    conf = {
        "C0": (np.ones(len(f), bool), np.ones(len(f), bool)),
        "CC": ((z24 > 0).to_numpy(), (z24 < 0).to_numpy()),  # short: crowd net long ; long: crowd net short
        "CP": (((f["funding_z"] > 0) & (f["premium_z"] > 0)).to_numpy(), ((f["funding_z"] < 0) & (f["premium_z"] < 0)).to_numpy()),
        "CF": ((f["taker_buy_4h"] < f["taker_buy_4h_med30"]).to_numpy(), (f["taker_buy_4h"] > f["taker_buy_4h_med30"]).to_numpy()),
        "CO": ((f["oi_24h_z"] > 0).to_numpy(),) * 2,
    }
    ent = {}
    for N in (10, 20):
        w = N * 24
        hi, lo = h.rolling(w, min_periods=w).max(), l.rolling(w, min_periods=w).min()
        pos = (c - lo) / (hi - lo)
        mid = (hi + lo) / 2
        ent[("E1", N)] = dict(s=(pos >= 0.85).to_numpy(), l=(pos <= 0.15).to_numpy(), tgt=mid.to_numpy(), tgt_l=mid.to_numpy(),
                              stp_s=hi.to_numpy() + 0.5 * atr, stp_l=lo.to_numpy() - 0.5 * atr)
        phi, plo = h.shift(24).rolling(w, min_periods=w).max(), l.shift(24).rolling(w, min_periods=w).min()
        h24, l24 = h.rolling(24).max(), l.rolling(24).min()
        pmid = (phi + plo) / 2
        ent[("E2", N)] = dict(s=((h24 > phi) & (c < phi)).to_numpy(), l=((l24 < plo) & (c > plo)).to_numpy(), tgt=pmid.to_numpy(), tgt_l=pmid.to_numpy(),
                              stp_s=h24.to_numpy() + 0.5 * atr, stp_l=l24.to_numpy() - 0.5 * atr)
        m = c.rolling(w, min_periods=w).mean()
        zz = (c - m) / atr
        ent[("E3", N)] = dict(s=(zz >= 1.5).to_numpy(), l=(zz <= -1.5).to_numpy(), tgt=m.to_numpy(), tgt_l=m.to_numpy(),
                              stp_s=m.to_numpy() + 2.0 * atr, stp_l=m.to_numpy() - 2.0 * atr)
    return dict(c=c.to_numpy(), side=side_h, conf=conf, ent=ent, er_d=er_d)


def simulate(P, E, N, C, T):
    c, side = P["c"], P["side"]
    e = P["ent"][(E, N)]
    cs, cl = P["conf"][C]
    n = len(c)
    out = np.zeros(n)
    entries = np.zeros(n, bool)
    pos, tgt, stp, t0 = 0, 0.0, 0.0, 0
    cool_s = cool_l = -1
    sig_s = e["s"] & cs & side
    sig_l = e["l"] & cl & side
    for i in range(n):
        ci = c[i]
        if pos != 0:
            if pos < 0:
                hit_stop = ci >= stp
                if ci <= tgt or hit_stop or i - t0 >= T:
                    pos = 0
                    if hit_stop:
                        cool_s = i + 24
            else:
                hit_stop = ci <= stp
                if ci >= tgt or hit_stop or i - t0 >= T:
                    pos = 0
                    if hit_stop:
                        cool_l = i + 24
            out[i] = pos
            continue
        if sig_s[i] and i >= cool_s and np.isfinite(e["stp_s"][i]) and np.isfinite(e["tgt"][i]) and e["tgt"][i] < ci:
            pos, tgt, stp, t0 = -1, e["tgt"][i], e["stp_s"][i], i
            entries[i] = True
        elif sig_l[i] and i >= cool_l and np.isfinite(e["stp_l"][i]) and np.isfinite(e["tgt_l"][i]) and e["tgt_l"][i] > ci:
            pos, tgt, stp, t0 = 1, e["tgt_l"][i], e["stp_l"][i], i
            entries[i] = True
        out[i] = pos
    return out, entries


def coin_daily(f, w):
    """Per-coin daily PnL contribution (1/3 equity sizing), same accounting as crowd_basket.daily_book."""
    held = pd.Series(w, index=f.index).shift(1).fillna(0.0) / 3
    p = held * f["close"].pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * COST - held * f["fund_hourly"]
    return p.groupby(p.index.floor("D")).sum()


def sideways_days(P):
    er = P["er_d"].copy()
    er.index = er.index.floor("D")
    return er < ER_MAX


def split(per_coin, side_lab, lo, hi):
    tot_s = tot_n = 0.0
    ns = nn = 0
    for s in cc.SYMBOLS:
        d = per_coin[s]
        d = d[(d.index >= lo) & (d.index < hi)]
        lab = side_lab[s].reindex(d.index).fillna(False).astype(bool)
        tot_s += d[lab].sum()
        tot_n += d[~lab].sum()
        ns += int(lab.sum())
        nn += int((~lab).sum())
    return dict(sideways_sum_pct=round(tot_s * 100, 2), sideways_coin_days=ns, sideways_bps_per_coin_day=round(tot_s / max(ns, 1) * 1e4, 2),
                non_sideways_sum_pct=round(tot_n * 100, 2), non_sideways_coin_days=nn, non_sideways_bps_per_coin_day=round(tot_n / max(nn, 1) * 1e4, 2))


def sharpe(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else float("nan")


def cut(d, lo, hi):
    return d[(d.index >= lo) & (d.index < hi)]


def periods(d, per_coin, side_lab, entries=None, sel_lo=SEL_A):
    res = {}
    for name, lo, hi in (("selection", sel_lo, SPLIT), ("test", SPLIT, END), ("last3m", L3, END)):
        m = cb.metrics(d, lo, hi)
        m.pop("by_year", None)
        if entries is not None:
            m["trades"] = int(sum(((e.index >= lo) & (e.index < hi) & e.to_numpy()).sum() for e in entries.values()))
        if per_coin is not None:
            m["split"] = split(per_coin, side_lab, lo, hi)
        res[name] = m
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frames, _ = cc.build()
    print("built", flush=True)
    preps = {s: prep(frames[s]) for s in cc.SYMBOLS}
    side_lab = {s: sideways_days(preps[s]) for s in cc.SYMBOLS}
    rows, books = [], {}
    for E, N, C, T in GRID:
        per_coin, ents = {}, {}
        for s in cc.SYMBOLS:
            w, en = simulate(preps[s], E, N, C, T)
            per_coin[s] = coin_daily(frames[s], w)
            ents[s] = pd.Series(en, index=frames[s].index)
        d = pd.concat(per_coin, axis=1).fillna(0.0).sum(axis=1)
        key = f"{E}_N{N}_{C}_T{T}"
        books[key] = (d, per_coin, ents)
        sel = cut(d, SEL_A, SPLIT)
        trades = int(sum(cut(e, SEL_A, SPLIT).sum() for e in ents.values()))
        sp = split(per_coin, side_lab, SEL_A, SPLIT)
        rows.append(dict(key=key, E=E, N=N, C=C, T=T, sel_sharpe=round(sharpe(sel), 3), sel_total_pct=round(float(((1 + sel).prod() - 1) * 100), 1),
                         sel_trades=trades, sel_sideways_sum_pct=sp["sideways_sum_pct"]))
        print(rows[-1], flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "selection_grid.csv", index=False)
    # --- selection: best per entry family (>= 40 trades), plateau = median of same E,C other N/T
    cands = {}
    for E in ("E1", "E2", "E3"):
        t = tab[(tab.E == E) & (tab.sel_trades >= 40)].sort_values("sel_sharpe", ascending=False)
        if not len(t):
            continue
        r = t.iloc[0]
        nb = tab[(tab.E == E) & (tab.C == r.C) & (tab.key != r.key)]
        cands[r.key] = dict(sel_sharpe=r.sel_sharpe, plateau_median_sharpe=round(float(nb.sel_sharpe.median()), 3), neighbours=nb.set_index("key").sel_sharpe.to_dict())
    print("candidates", json.dumps(cands), flush=True)
    # --- basket (A+B+C) and its per-coin split
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    a_coin = {s: coin_daily(frames[s], pd.Series(cb.crowd_ma200(frames[s]), index=frames[s].index).where(frames[s].index.hour == 0).ffill().fillna(0.0).to_numpy())
              for s in cc.SYMBOLS}
    legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= SEL_B) & (legs.index < END)]
    basket = legs.mean(axis=1)
    res = dict(schema_version="agent_side_range_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan="analysis/strategy_factory/ideas/agent_side_range_20261013/PLAN.md",
               grid_size=len(GRID), candidates={}, reference={})
    res["reference"]["A_CROWD_MA200"] = periods(cut(legs["A"], SEL_B, END), a_coin, side_lab, sel_lo=SEL_B)
    res["reference"]["basket_EW_ABC"] = periods(basket, None, side_lab, sel_lo=SEL_B)
    for key, info in cands.items():
        d, per_coin, ents = books[key]
        dd = d.reindex(legs.index).fillna(0.0)
        sel_b = (dd.index < SPLIT)
        corr_sel = float(np.corrcoef(dd[sel_b], basket[sel_b])[0, 1])
        corr_test = float(np.corrcoef(dd[~sel_b], basket[~sel_b])[0, 1])
        b4 = (legs.sum(axis=1) + dd) / 4
        sel_full = cut(d, SEL_A, SPLIT)
        sp = split(per_coin, side_lab, SEL_A, SPLIT)
        adm = dict(sel_total_positive=bool((1 + sel_full).prod() - 1 > 0), sel_sideways_positive=bool(sp["sideways_sum_pct"] > 0),
                   corr_with_basket_sel=round(corr_sel, 3), corr_lt_0_3=bool(corr_sel < 0.3),
                   basket_sel_sharpe=round(sharpe(basket[sel_b]), 3), basket_plus_sel_sharpe=round(sharpe(b4[sel_b]), 3))
        adm["raises_basket_sharpe"] = bool(adm["basket_plus_sel_sharpe"] > adm["basket_sel_sharpe"])
        adm["admitted"] = bool(adm["sel_total_positive"] and adm["sel_sideways_positive"] and adm["corr_lt_0_3"] and adm["raises_basket_sharpe"])
        res["candidates"][key] = dict(selection_info=info, admission=adm, corr_with_basket_test=round(corr_test, 3),
                                      standalone=periods(d, per_coin, side_lab, ents),
                                      basket_plus=periods(b4, None, side_lab, sel_lo=SEL_B))
        print(key, json.dumps(res["candidates"][key]), flush=True)
    (out / "agent_side_range.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("reference", json.dumps(res["reference"]), flush=True)


if __name__ == "__main__":
    main()
