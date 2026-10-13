"""Cross-asset / market-structure study (BTC, ETH, SOL). Rules fixed in
analysis/strategy_factory/ideas/agent_structure_20261013/PLAN.md before outcomes were computed. Exploration only.

Usage: python tools/agent_structure_study.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from combo_context_study import read, funding_hourly, SNAP, HOUR  # noqa: E402

SYMS = ("BTC", "ETH", "SOL")
START = pd.Timestamp("2022-01-01", tz="UTC")
SIM_START = pd.Timestamp("2022-03-01", tz="UTC")
WINDOWS = {"SELECTION": ("2022-03-01", "2025-11-01"), "TEST": ("2025-11-01", "2026-10-12"), "LAST3": ("2026-07-11", "2026-10-12")}
COST = 0.0010


def load():
    raw = {s: read(SNAP / f"historical/{s}USDT_1h.parquet", ["open", "high", "low", "close"], shift=HOUR) for s in SYMS}
    end = min(r.index.max() for r in raw.values())
    grid = pd.date_range(START + HOUR, end, freq="h", tz="UTC")
    px = {k: pd.DataFrame({s: raw[s][k].reindex(grid) for s in SYMS}).ffill() for k in ("open", "high", "low", "close")}
    fund = pd.DataFrame({s: funding_hourly(SNAP / f"futures_context/{s}USDT_funding.parquet", grid) for s in SYMS})
    return px, fund, grid


# ---------------------------------------------------------------- engine
def simulate(px, fund, target, stops=None, risk=None):
    """target: DataFrame (decision times x SYMS) of target notional weights (NaN = no decision for that coin).
    stops: same shape, stop price per new position (F5). risk: if given, weight is a sign and size = risk*eq/|entry-stop| (cap 1x)."""
    idx = px["close"].index
    C, O, H, L = (px[k].to_numpy() for k in ("close", "open", "high", "low"))
    F = fund.to_numpy()
    tpos = idx.get_indexer(target.index)
    T = target.to_numpy()
    S = stops.to_numpy() if stops is not None else None
    dec = np.full(len(idx), -1)
    dec[tpos[tpos >= 0]] = np.nonzero(tpos >= 0)[0]
    n = C.shape[1]
    units = np.zeros(n); prev_w = np.zeros(n); stop = np.full(n, np.nan)
    eq = 1.0
    start_i = idx.searchsorted(SIM_START)
    curve = np.full(len(idx), np.nan)
    trades = []  # (entry_time, exit_time, pnl_frac_of_entry_equity)
    open_tr = [None] * n  # [entry_i, pnl, entry_eq]

    def close_trade(j, i):
        tr = open_tr[j]
        if tr is not None:
            trades.append((idx[tr[0]], idx[i], tr[1] / tr[2]))
            open_tr[j] = None

    for i in range(start_i, len(idx)):
        if i > start_i:
            for j in range(n):
                if units[j] == 0:
                    continue
                pc = C[i - 1, j]
                exit_px = None
                if S is not None and not math.isnan(stop[j]):
                    if units[j] > 0 and L[i, j] <= stop[j]:
                        exit_px = min(O[i, j], stop[j])
                    elif units[j] < 0 and H[i, j] >= stop[j]:
                        exit_px = max(O[i, j], stop[j])
                if exit_px is not None:
                    pnl = units[j] * (exit_px - pc) - COST * abs(units[j]) * exit_px
                    eq += pnl; open_tr[j][1] += pnl
                    units[j] = 0.0; stop[j] = np.nan; prev_w[j] = 0.0
                    close_trade(j, i)
                    continue
                pnl = units[j] * (C[i, j] - pc) - units[j] * C[i, j] * F[i, j]
                eq += pnl; open_tr[j][1] += pnl
        k = dec[i]
        if k >= 0:
            for j in range(n):
                w = T[k, j]
                if math.isnan(w) or w == prev_w[j]:
                    continue
                c = C[i, j]
                if risk is not None and w != 0:
                    if units[j] != 0 and np.sign(units[j]) == np.sign(w):
                        continue  # already in the same direction: keep the original stop/size
                    st = S[k, j]
                    dist = abs(c - st)
                    if not (dist > 0) or np.sign(c - st) != np.sign(w):
                        continue
                    new_u = np.sign(w) * min(risk * eq / dist, eq / c)
                else:
                    new_u = w * eq / c
                cost = COST * abs(new_u - units[j]) * c
                flip = units[j] != 0 and (new_u == 0 or np.sign(new_u) != np.sign(units[j]))
                if flip:
                    # closing part of the cost belongs to the old trade
                    cc = COST * abs(units[j]) * c
                    open_tr[j][1] -= cc; eq -= cc; cost -= cc
                    close_trade(j, i)
                eq -= cost
                if new_u != 0:
                    if open_tr[j] is None:
                        open_tr[j] = [i, -cost, eq + cost]
                    else:
                        open_tr[j][1] -= cost
                units[j] = new_u; prev_w[j] = w if risk is None else (np.sign(w) if new_u != 0 else 0.0)
                if S is not None and new_u != 0:
                    stop[j] = S[k, j]
                elif new_u == 0:
                    stop[j] = np.nan
        curve[i] = eq
    for j in range(n):
        if open_tr[j] is not None:
            trades.append((idx[open_tr[j][0]], None, open_tr[j][1] / open_tr[j][2]))
    return pd.Series(curve, index=idx).dropna(), trades, units


def metrics(curve, trades, w0, w1):
    a, b = pd.Timestamp(w0, tz="UTC"), pd.Timestamp(w1, tz="UTC")
    c = curve[(curve.index >= a) & (curve.index < b)]
    if len(c) < 48:
        return {}
    daily = c[c.index.hour == 0]
    r = daily.pct_change().dropna()
    sh = float(r.mean() / r.std() * math.sqrt(365)) if r.std() > 0 else 0.0
    dd = float((c / c.cummax() - 1).min())
    tw = [t for t in trades if a <= t[0] < b]
    closed = [t for t in tw if t[1] is not None]
    return dict(ret=round(float(c.iloc[-1] / c.iloc[0] - 1) * 100, 2), sharpe=round(sh, 2), maxdd=round(dd * 100, 2),
                trades=len(tw), win=round(100 * np.mean([t[2] > 0 for t in closed]), 1) if closed else None)


# ---------------------------------------------------------------- signals
def daily_close(px):
    c = px["close"]
    return c[c.index.hour == 0]


def f1(px, N, pairs):
    d = daily_close(px)
    w = pd.DataFrame(0.0, index=d.index, columns=list(SYMS))
    leg = 0.5 / len(pairs)
    for alt in pairs:
        ratio = d[alt] / d["BTC"]
        sma = ratio.rolling(N, min_periods=N).mean()
        sig = np.sign(ratio - sma).where(sma.notna(), 0.0)
        w[alt] += leg * sig
        w["BTC"] -= leg * sig
    return w


def f2(px, L, freq, mask=None):
    d = daily_close(px)
    ret = d / d.shift(L) - 1
    w = pd.DataFrame(0.0, index=d.index, columns=list(SYMS))
    ok = ret.notna().all(axis=1)
    best, worst = ret.idxmax(axis=1), ret.idxmin(axis=1)
    for s in SYMS:
        w[s] = np.where(ok & (best == s), 0.5, 0.0) + np.where(ok & (worst == s), -0.5, 0.0)
    if mask is not None:
        w = w.mul(mask.reindex(w.index).fillna(False).astype(float), axis=0)
    if freq == "W":
        w = w[w.index.dayofweek == 0]
    return w


def f3(px, L, variant):
    d = daily_close(px)
    ret = d / d.shift(L) - 1
    w = pd.DataFrame(0.0, index=d.index, columns=list(SYMS))
    ok = ret.notna().all(axis=1)
    best, worst = ret.idxmax(axis=1), ret.idxmin(axis=1)
    for s in SYMS:
        lo = ok & (best == s) & (ret[s] > 0)
        sh = ok & (worst == s) & (ret[s] < 0)
        if variant in ("long", "both"):
            w[s] += np.where(lo, 0.5, 0.0)
        if variant in ("short", "both"):
            w[s] += np.where(sh, -0.5, 0.0)
    return w


def regime_masks(px, L):
    d = daily_close(px)
    ret = d / d.shift(L) - 1
    disp = ret.std(axis=1)
    disp_on = disp > disp.rolling(365, min_periods=180).median()
    lr = np.log(d).diff()
    corr = (lr["BTC"].rolling(30).corr(lr["ETH"]) + lr["BTC"].rolling(30).corr(lr["SOL"]) + lr["ETH"].rolling(30).corr(lr["SOL"])) / 3
    corr_on = corr < corr.rolling(365, min_periods=180).median()
    return disp_on & disp.rolling(365, min_periods=180).median().notna(), corr_on & corr.rolling(365, min_periods=180).median().notna(), disp, corr


def weekly_bars(px):
    """Weekly OHLC (Mon 00:00 → Mon 00:00 UTC known time), indexed by the known time of the weekly close."""
    c, h, l = px["close"], px["high"], px["low"]
    lab = (c.index - HOUR).floor("D") - pd.to_timedelta((c.index - HOUR).floor("D").dayofweek, unit="D")  # week start of bar open
    wk_end = lab + pd.Timedelta(days=7)
    g = lambda x, f: x.groupby(wk_end).agg(f)
    W = dict(close=g(c, "last"), high=g(h, "max"), low=g(l, "min"))
    last_known = c.index.max()
    for k in W:
        W[k] = W[k][W[k].index <= last_known]  # completed weeks only
    return W


def f5(px, N, M, filt):
    W = weekly_bars(px)
    wc, wh, wl = W["close"], W["high"], W["low"]
    hi_prev, lo_prev = wc.shift(1).rolling(N).max(), wc.shift(1).rolling(N).min()
    long_sig, short_sig = wc > hi_prev, wc < lo_prev
    if filt:
        d = daily_close(px)
        r28 = (d / d.shift(28) - 1).reindex(wc.index)
        long_sig &= r28.rank(axis=1, method="first").gt(1)  # not the weakest
        short_sig &= r28.rank(axis=1, method="first").lt(3)
    w = pd.DataFrame(np.nan, index=wc.index, columns=list(SYMS))
    w[long_sig] = 1.0
    w[short_sig] = -1.0
    st = pd.DataFrame(np.nan, index=wc.index, columns=list(SYMS))
    stop_long, stop_short = wl.rolling(M).min(), wh.rolling(M).max()
    st[long_sig] = stop_long[long_sig]
    st[short_sig] = stop_short[short_sig]
    return w, st


def f6_target(px, k, h, Z):
    c = px["close"]
    lr = np.log(c).diff()
    rk = np.log(c / c.shift(k))
    z_btc = rk["BTC"] / (lr["BTC"].rolling(90 * 24, min_periods=30 * 24).std() * math.sqrt(k))
    w = pd.DataFrame(0.0, index=c.index, columns=list(SYMS))
    for alt in ("ETH", "SOL"):
        beta = lr[alt].rolling(30 * 24, min_periods=10 * 24).cov(lr["BTC"]) / lr["BTC"].rolling(30 * 24, min_periods=10 * 24).var()
        resid = rk[alt] - beta * rk["BTC"]
        trig = np.where((z_btc > Z) & (resid < 0), 1, np.where((z_btc < -Z) & (resid > 0), -1, 0))
        pos = np.zeros(len(c)); hold = 0; cur = 0
        for i in range(len(c)):
            if hold > 0:
                hold -= 1
                if hold == 0:
                    cur = 0
            if cur == 0 and trig[i] != 0:
                cur, hold = trig[i], h
            pos[i] = cur
        w[alt] = 0.5 * pos
    return w


def leadlag_diag(px):
    c = px["close"]
    a, b = pd.Timestamp(WINDOWS["SELECTION"][0], tz="UTC"), pd.Timestamp(WINDOWS["SELECTION"][1], tz="UTC")
    out = {}
    for k in (1, 4, 24):
        for h in (1, 4, 24):
            for alt in ("ETH", "SOL"):
                past_b = np.log(c["BTC"] / c["BTC"].shift(k))
                past_a = np.log(c[alt] / c[alt].shift(k))
                fwd = np.log(c[alt].shift(-h) / c[alt])
                df = pd.DataFrame(dict(y=fwd, xb=past_b, xa=past_a)).loc[a:b].dropna()
                df = df.iloc[::h]  # non-overlapping
                X = np.column_stack([np.ones(len(df)), df.xb, df.xa])
                beta, *_ = np.linalg.lstsq(X, df.y.to_numpy(), rcond=None)
                res = df.y.to_numpy() - X @ beta
                se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * res.var())
                out[f"{alt}_k{k}_h{h}"] = dict(b_btc=round(beta[1], 4), t_btc=round(beta[1] / se[1], 2), b_own=round(beta[2], 4), t_own=round(beta[2] / se[2], 2), n=len(df))
    return out


# ---------------------------------------------------------------- current read
def current_read(px):
    d = daily_close(px)
    last = px["close"].iloc[-1]
    out = {"as_of_known_time": str(px["close"].index[-1]), "last_close": last.round(4).to_dict()}
    rets = {}
    for L in (7, 14, 28, 56, 90, 365):
        r = (last / d.iloc[-L - 1] - 1) * 100 if len(d) > L else None
        rets[f"{L}d"] = r.round(1).to_dict()
    out["returns_pct"] = rets
    ratios = {"ETH/BTC": d["ETH"] / d["BTC"], "SOL/BTC": d["SOL"] / d["BTC"], "SOL/ETH": d["SOL"] / d["ETH"]}
    lastr = {"ETH/BTC": last["ETH"] / last["BTC"], "SOL/BTC": last["SOL"] / last["BTC"], "SOL/ETH": last["SOL"] / last["ETH"]}
    rr = {}
    for k, s in ratios.items():
        e = {"value": round(float(lastr[k]), 6)}
        for N in (10, 20, 50, 100, 200):
            e[f"vs_sma{N}_pct"] = round(float(lastr[k] / s.iloc[-N:].mean() - 1) * 100, 2)
        for L in (7, 30, 90, 365):
            e[f"chg_{L}d_pct"] = round(float(lastr[k] / s.iloc[-L - 1] - 1) * 100, 2)
        e["pct_rank_365d"] = round(float((s.iloc[-365:] < lastr[k]).mean()) * 100, 1)
        rr[k] = e
    out["ratios"] = rr
    W = weekly_bars(px)
    ws = {}
    for s in SYMS:
        wc, wh, wl = W["close"][s].iloc[-6:], W["high"][s].iloc[-6:], W["low"][s].iloc[-6:]
        labels = []
        for i in range(1, len(wc)):
            labels.append(("HH" if wh.iloc[i] > wh.iloc[i - 1] else "LH") + "/" + ("HL" if wl.iloc[i] > wl.iloc[i - 1] else "LL"))
        full = W["close"][s]
        ws[s] = dict(weeks=[str(t.date()) for t in wc.index[1:]], structure=labels, weekly_close=wc.iloc[1:].round(2).tolist(),
                     close_vs_prior4_range=[round(float(full.iloc[-5:-1].min()), 2), round(float(full.iloc[-5:-1].max()), 2)],
                     close_vs_prior13_range=[round(float(full.iloc[-14:-1].min()), 2), round(float(full.iloc[-14:-1].max()), 2)])
    # weekly ratio structure
    for k in ("ETH/BTC", "SOL/BTC"):
        a, b = k.split("/")
        wr = W["close"][a] / W["close"][b]
        ws[k] = dict(weekly_close=wr.iloc[-6:].round(6).tolist(), max_prior13=round(float(wr.iloc[-14:-1].max()), 6),
                     min_prior13=round(float(wr.iloc[-14:-1].min()), 6))
    out["weekly"] = ws
    for L in (14, 28):
        dm, cm, disp, corr = regime_masks(px, L)
        out[f"dispersion_L{L}"] = dict(value=round(float(disp.iloc[-1]), 4), pct_rank_365=round(float((disp.iloc[-365:] < disp.iloc[-1]).mean()) * 100, 1),
                                       filter_on=bool(dm.iloc[-1]))
    out["corr30_mean"] = dict(value=round(float(corr.iloc[-1]), 3), pct_rank_365=round(float((corr.iloc[-365:] < corr.iloc[-1]).mean()) * 100, 1), low_corr_filter_on=bool(cm.iloc[-1]))
    lr = np.log(px["close"]).diff().iloc[-30 * 24:]
    out["beta30d_to_btc"] = {s: round(float(lr[s].cov(lr["BTC"]) / lr["BTC"].var()), 2) for s in ("ETH", "SOL")}
    return out


def bench(px, w0, w1):
    c = px["close"]
    a, b = pd.Timestamp(w0, tz="UTC"), pd.Timestamp(w1, tz="UTC")
    cc = c[(c.index >= a) & (c.index < b)]
    each = (cc.iloc[-1] / cc.iloc[0] - 1) * 100
    path = (cc / cc.iloc[0]).mean(axis=1)
    return dict(ew=round(float(each.mean()), 2), ew_maxdd=round(float((path / path.cummax() - 1).min()) * 100, 2), **{s: round(float(each[s]), 2) for s in SYMS})


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    px, fund, grid = load()
    cells = []
    for pairs in (("ETH",), ("SOL",), ("ETH", "SOL")):
        for N in (10, 20, 50, 100):
            cells.append(("F1", f"ratio {'+'.join(p + '/BTC' for p in pairs)} SMA{N}", dict(target=f1(px, N, pairs))))
    for L in (7, 14, 28, 56):
        for fr in ("D", "W"):
            cells.append(("F2", f"xs L{L} {fr}", dict(target=f2(px, L, fr))))
    for L in (7, 14, 28, 56):
        for v in ("long", "short", "both"):
            cells.append(("F3", f"xs+trend L{L} {v}", dict(target=f3(px, L, v))))
    for L in (14, 28):
        dm, cm, _, _ = regime_masks(px, L)
        cells.append(("F4", f"xs L{L} D | high dispersion", dict(target=f2(px, L, "D", dm))))
        cells.append(("F4", f"xs L{L} D | low correlation", dict(target=f2(px, L, "D", cm))))
    for N in (4, 8, 13):
        for M in (2, 4):
            for filt in (False, True):
                w, st = f5(px, N, M, filt)
                cells.append(("F5", f"weekly N{N} M{M} filt={'on' if filt else 'off'}", dict(target=w, stops=st, risk=0.01)))
    for k in (1, 4):
        for h in (4, 24):
            for Z in (2, 3):
                cells.append(("F6", f"leadlag k{k} h{h} Z{Z}", dict(target=f6_target(px, k, h, Z))))
    results = []
    for fam, name, kw in cells:
        curve, trades, units = simulate(px, fund, **kw)
        row = dict(family=fam, cell=name, **{w: metrics(curve, trades, *WINDOWS[w]) for w in WINDOWS},
                   live_position={s: round(float(u * px["close"][s].iloc[-1] / curve.iloc[-1]), 3) for s, u in zip(SYMS, units)},
                   full=metrics(curve, trades, "2022-03-01", "2026-10-12"))
        results.append(row)
        print(fam, name, row["SELECTION"].get("sharpe"), row["TEST"].get("ret"), row["LAST3"].get("ret"), flush=True)
        if fam != "F6":
            curve.resample("D").last().to_frame("equity").to_parquet(out_dir / f"curve_{fam}_{name.replace(' ', '_').replace('/', '-').replace('|', '').replace('+', 'p').replace('=', '')}.parquet")
    # selection
    winners = {}
    for fam in sorted({r["family"] for r in results}):
        min_tr = 20 if fam == "F5" else 30
        cand = [r for r in results if r["family"] == fam and r["SELECTION"] and r["SELECTION"]["trades"] >= min_tr]
        if cand:
            winners[fam] = max(cand, key=lambda r: r["SELECTION"]["sharpe"])["cell"]
    pick = max(winners.items(), key=lambda kv: next(r for r in results if r["cell"] == kv[1])["SELECTION"]["sharpe"])
    report = dict(windows=WINDOWS, benchmark={w: bench(px, *WINDOWS[w]) for w in WINDOWS}, family_winners=winners, overall_pick=pick,
                  results=results, leadlag_diagnostic=leadlag_diag(px), current_read=current_read(px))
    (out_dir / "results.json").write_text(json.dumps(report, indent=1, default=str))
    print("winners", winners, "pick", pick)


if __name__ == "__main__":
    main()
