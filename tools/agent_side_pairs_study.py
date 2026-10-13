"""Sideways-market relative value: market-neutral BTC/ETH/SOL pairs (price z mean reversion, flow divergence).

Plan: analysis/strategy_factory/ideas/agent_side_pairs_20261013/PLAN.md (written before any outcome). Exploration only.

Usage: python tools/agent_side_pairs_study.py OUT_DIR
"""
from __future__ import annotations

import argparse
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

UTC = "UTC"
SEL = (pd.Timestamp("2022-03-01", tz=UTC), pd.Timestamp("2025-11-01", tz=UTC))
TEST = (pd.Timestamp("2025-11-01", tz=UTC), pd.Timestamp("2026-10-11", tz=UTC))
LAST3 = (pd.Timestamp("2026-07-11", tz=UTC), pd.Timestamp("2026-10-11", tz=UTC))
BASKET_REF = (pd.Timestamp("2023-03-01", tz=UTC), pd.Timestamp("2025-11-01", tz=UTC))
COST = 0.001
COINS = ("BTC", "ETH", "SOL")
PAIRS = (("ETH", "BTC"), ("SOL", "BTC"), ("SOL", "ETH"))
UNIVERSES = {"ALL3": PAIRS, "ETH/BTC": (PAIRS[0],), "SOL/BTC": (PAIRS[1],), "SOL/ETH": (PAIRS[2],)}
LS, ENTRIES, GATES, CONFIRMS = (10, 20, 40), (1.0, 1.5, 2.0), ("none", "PAIR_SIDE", "RATIO_SIDE"), ("none", "CROWD", "FUND")
KS, SIGNALS = (0.5, 1.0, 1.5), ("CROWD", "FUND")


def load(frames):
    cols = ["close", "fund_hourly", "global_ls_z", "funding_z"]
    h = pd.concat({s: frames[s][cols] for s in COINS}, axis=1)
    h.columns = [f"{s}|{c}" for s, c in h.columns]
    return h


def er14(x):
    x = pd.Series(x)
    return (x - x.shift(14)).abs() / x.diff().abs().rolling(14).sum()


def daily_inputs(h):
    d0 = h[h.index.hour == 0]
    d0.index = d0.index.floor("D")
    close = pd.DataFrame({s: d0[f"{s}|close"] for s in COINS})
    crowd = pd.DataFrame({s: h[f"{s}|global_ls_z"].rolling(24, min_periods=12).mean()[h.index.hour == 0].to_numpy() for s in COINS}, index=d0.index)
    fundz = pd.DataFrame({s: d0[f"{s}|funding_z"] for s in COINS})
    er = close.apply(er14)
    return close, crowd, fundz, er


def pair_features(close, crowd, fundz, er, y, x):
    lr = np.log(close).diff()
    ry, rx = lr[y], lr[x]
    cov = ry.rolling(60, min_periods=30).cov(rx)
    beta = (cov / rx.rolling(60, min_periods=30).var()).clip(0.5, 2.0)
    e = ry - beta.shift(1) * rx
    S = e.fillna(0.0).cumsum().where(beta.shift(1).notna().cumsum() > 0)
    out = pd.DataFrame(dict(beta=beta, S=S))
    for L in LS:
        out[f"z{L}"] = (S - S.rolling(L, min_periods=L).mean()) / S.rolling(L, min_periods=L).std()
    out["PAIR_SIDE"] = ((er[y] + er[x]) / 2) < 0.25
    out["RATIO_SIDE"] = er14(np.exp(S)) < 0.25
    out["none"] = True
    out["CROWD"] = crowd[y] - crowd[x]
    out["FUND"] = fundz[y] - fundz[x]
    return out


def side_p(pf, L, entry, gate, confirm):
    z = pf[f"z{L}"].to_numpy()
    g = pf[gate].fillna(False).to_numpy() if gate != "none" else np.ones(len(z), bool)
    d = pf[confirm].to_numpy() if confirm != "none" else None
    side, held, blocked, entries = 0, 0, 0, 0
    out = np.zeros(len(z))
    for t in range(len(z)):
        zt = z[t]
        if not g[t] or not np.isfinite(zt):
            side = 0
            out[t] = 0
            continue
        if side != 0:
            held += 1
            if (side == -1 and zt <= 0) or (side == 1 and zt >= 0):
                side = 0
            elif held >= L:
                blocked, side = side, 0
        if blocked != 0 and abs(zt) < entry:
            blocked = 0
        if side == 0:
            cand = -1 if zt > entry else (1 if zt < -entry else 0)
            ok = cand != 0 and cand != blocked
            if ok and d is not None:
                ok = np.isfinite(d[t]) and ((cand == -1 and d[t] > 0) or (cand == 1 and d[t] < 0))
            if ok:
                side, held = cand, 0
                entries += 1
        out[t] = side
    return pd.Series(out, index=pf.index), entries


def side_f(pf, signal, k, gate):
    d = pf[signal]
    s = pd.Series(np.where(d > k, -1.0, np.where(d < -k, 1.0, 0.0)), index=pf.index)
    if gate != "none":
        s = s.where(pf[gate].fillna(False), 0.0)
    entries = int(((s != 0) & (s != s.shift(1).fillna(0))).sum())
    return s, entries


def coin_weights(sides, pfs, pairs):
    w = pd.DataFrame(0.0, index=next(iter(pfs.values())).index, columns=list(COINS))
    for (y, x) in pairs:
        s, b = sides[(y, x)], pfs[(y, x)]["beta"].fillna(1.0)
        w[y] += s / (1 + b) / len(pairs)
        w[x] -= s * b / (1 + b) / len(pairs)
    return w


def book(h, w_daily):
    """Daily weights decided at 00:00 -> hourly held from next bar; costs + funding; daily PnL by UTC day."""
    idx = h.index
    parts = []
    for s in COINS:
        pos = w_daily[s].reindex(idx.floor("D")).to_numpy()
        pos = pd.Series(np.where(idx.hour == 0, pos, np.nan), index=idx).ffill().fillna(0.0)
        held = pos.shift(1).fillna(0.0)
        c = h[f"{s}|close"]
        parts.append(held * c.pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * COST - held * h[f"{s}|fund_hourly"])
    p = pd.concat(parts, axis=1).sum(axis=1)
    return p.groupby(p.index.floor("D")).sum()


def cut(x, w):
    return x[(x.index >= w[0]) & (x.index < w[1])]


def sh(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0


def metrics(d, w, side_lbl=None, entries=None):
    x = cut(d, w)
    eq = (1 + x).cumprod()
    m = dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 2), sharpe=round(sh(x), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2),
             by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)})
    if side_lbl is not None:
        lab = side_lbl.reindex(x.index).fillna(False).astype(bool)
        m["sideways"] = dict(days=int(lab.sum()), sum_ret_pct=round(float(x[lab].sum() * 100), 2), sharpe=round(sh(x[lab]), 2))
        m["non_sideways"] = dict(days=int((~lab).sum()), sum_ret_pct=round(float(x[~lab].sum() * 100), 2), sharpe=round(sh(x[~lab]), 2))
    if entries is not None:
        m["trades"] = int(cut(entries, w).sum())
    return m


def entry_series(sides, pairs):
    e = None
    for p in pairs:
        s = sides[p]
        en = ((s != 0) & (s != s.shift(1).fillna(0))).astype(int)
        e = en if e is None else e + en
    return e


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import crowd_basket as cb
    import combo_context_study as cc
    frames, _ = cc.build()
    h = load(frames)
    print("loaded", h.shape, flush=True)
    close, crowd, fundz, er = daily_inputs(h)
    book_side = (er.mean(axis=1) < 0.25)
    pfs = {p: pair_features(close, crowd, fundz, er, *p) for p in PAIRS}

    cells = {}
    # family P
    for L, entry, gate, conf in itertools.product(LS, ENTRIES, GATES, CONFIRMS):
        sides = {p: side_p(pfs[p], L, entry, gate, conf)[0] for p in PAIRS}
        for u, pairs in UNIVERSES.items():
            cells[("P", u, L, entry, gate, conf)] = sides, pairs
    for sig, k, gate in itertools.product(SIGNALS, KS, GATES):
        sides = {p: side_f(pfs[p], sig, k, gate)[0] for p in PAIRS}
        for u, pairs in UNIVERSES.items():
            cells[("F", u, sig, k, gate)] = sides, pairs
    print("cells", len(cells), flush=True)

    rows, daily = {}, {}
    for key, (sides, pairs) in cells.items():
        d = book(h, coin_weights(sides, pfs, pairs))
        ent = entry_series(sides, pairs)
        daily[key] = d
        rows[key] = dict(sel_sharpe=sh(cut(d, SEL)), sel_trades=int(cut(ent, SEL).sum()))

    def neighbours(key):
        if key[0] == "P":
            _, u, L, e, g, c = key
            li, ei = LS.index(L), ENTRIES.index(e)
            return [("P", u, LS[a], ENTRIES[b], g, c) for a in range(max(0, li - 1), min(len(LS), li + 2)) for b in range(max(0, ei - 1), min(len(ENTRIES), ei + 2))]
        _, u, s, k, g = key
        ki = KS.index(k)
        return [("F", u, s, KS[a], g) for a in range(max(0, ki - 1), min(len(KS), ki + 2))]

    for key in rows:
        rows[key]["plateau"] = float(np.mean([rows[n]["sel_sharpe"] for n in neighbours(key)]))

    def pick(filt):
        elig = [k for k in rows if filt(k) and rows[k]["sel_trades"] >= 30]
        return max(elig, key=lambda k: rows[k]["plateau"]) if elig else None

    picks = {"P": pick(lambda k: k[0] == "P"), "F": pick(lambda k: k[0] == "F")}
    picks["OVERALL"] = max((picks["P"], picks["F"]), key=lambda k: rows[k]["plateau"])
    picks["DIAG_P_GATED"] = pick(lambda k: k[0] == "P" and k[4] != "none")
    print("picks", picks, flush=True)

    # basket
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize(UTC) if lib.index.tz is None else lib.index.tz_convert(UTC)
    legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= SEL[0]) & (legs.index < TEST[1])]
    basket = legs.mean(axis=1)

    def full(d, ent=None):
        return {n: metrics(d, w, book_side, ent) for n, w in (("selection", SEL), ("test", TEST), ("last3m", LAST3), ("basket_ref_2023_03", BASKET_REF))}

    res = dict(schema_version="agent_side_pairs_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan="analysis/strategy_factory/ideas/agent_side_pairs_20261013/PLAN.md",
               n_cells=len(cells), basket=full(basket), legs={k: full(legs[k]) for k in legs}, picks={})
    for name, key in picks.items():
        sides, pairs = cells[key]
        d = daily[key].reindex(basket.index).fillna(0.0)
        ent = entry_series(sides, pairs)
        with_new = (legs.assign(N=d)).mean(axis=1)
        sel_d, sel_b = cut(d, SEL), cut(basket, SEL)
        corr_sel = float(sel_d.corr(sel_b))
        m = full(d, ent)
        adm = dict(sel_total_pos=m["selection"]["total_pct"] > 0, sel_sideways_pos=m["selection"]["sideways"]["sum_ret_pct"] > 0,
                   corr_lt_0_3=corr_sel < 0.3, raises_basket_sharpe=sh(cut(with_new, SEL)) > sh(sel_b))
        adm["admitted"] = all(adm.values())
        pair_lbl = None
        if len(pairs) == 1:
            y, x = pairs[0]
            pair_lbl = ((er[y] + er[x]) / 2 < 0.25)
        res["picks"][name] = dict(key=list(map(str, key)), plateau=round(rows[key]["plateau"], 3), sel_sharpe=round(rows[key]["sel_sharpe"], 3),
                                  metrics=m, pair_label_split={n: metrics(d, w, pair_lbl) for n, w in (("selection", SEL), ("test", TEST), ("last3m", LAST3))} if pair_lbl is not None else None,
                                  corr_with_basket=dict(selection=round(corr_sel, 3), test=round(float(cut(d, TEST).corr(cut(basket, TEST))), 3)),
                                  corr_with_legs_selection={k: round(float(sel_d.corr(cut(legs[k], SEL))), 3) for k in legs},
                                  basket_with=full(with_new), admission=adm,
                                  per_pair={f"{p[0]}/{p[1]}": full(book(h, coin_weights({p: sides[p]}, pfs, (p,)))) for p in pairs} if len(pairs) > 1 else None)
        pd.DataFrame(dict(new=d, basket=basket, basket_with=with_new)).to_parquet(out / f"curve_{name}.parquet")
    # grid table (selection only stats + test for transparency)
    grid = []
    for key, r in rows.items():
        d = daily[key]
        grid.append(dict(key="|".join(map(str, key)), plateau=round(r["plateau"], 3), sel_sharpe=round(r["sel_sharpe"], 3), sel_trades=r["sel_trades"],
                         sel_total=round(float((1 + cut(d, SEL)).prod() - 1) * 100, 1), test_total=round(float((1 + cut(d, TEST)).prod() - 1) * 100, 1),
                         test_sharpe=round(sh(cut(d, TEST)), 2)))
    pd.DataFrame(grid).sort_values("plateau", ascending=False).to_csv(out / "grid.csv", index=False)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("basket", {n: (v["total_pct"], v["sharpe"], v["max_dd_pct"], v["sideways"], v["non_sideways"]) for n, v in res["basket"].items()})
    for name, v in res["picks"].items():
        print("\n==", name, v["key"], "plateau", v["plateau"], "corr", v["corr_with_basket"], v["corr_with_legs_selection"], "adm", v["admission"])
        for n, m in v["metrics"].items():
            print("  ", n, m["total_pct"], m["sharpe"], m["max_dd_pct"], m.get("trades"), "side", m["sideways"], "non", m["non_sideways"], m["by_year"])
        for n, m in v["basket_with"].items():
            print("   basket+new", n, m["total_pct"], m["sharpe"], m["max_dd_pct"])


if __name__ == "__main__":
    main()
