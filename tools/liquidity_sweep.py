"""Liquidity sweep / equal highs-lows (the user's six rules): A magnet test, S1 equal-pool sweep, S2 equal-pool break, S3 classic-level sweep.

Plan: analysis/reports/liquidity_20261018/PLAN_liquidity_sweep.md (commit 146bd867, written before results).
Bars are stamped at their open; a bar is known at open + tf. Entry at the next bar's open, path on 5m bars (stop first on ties).
Usage: python tools/liquidity_sweep.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261014/historical"
COINS = ("BTC", "ETH", "SOL")
LOAD0 = pd.Timestamp("2021-12-01")
SEL0, HALF, SEL1 = pd.Timestamp("2022-03-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2025-11-01")
LOOKBACK, BUF, MIN_STOP, MIN_RR, HOLD_H, COST, RISK, LEV = 200, 0.0005, 0.0025, 1.0, 168, 0.002, 0.01, 3.0
GRID = [(tf, k, tol) for tf in ("1h", "4h") for k in (3, 5) for tol in (0.001, 0.0025)]
S3_GRID = [(lv, tf) for lv in ("PD", "PW") for tf in ("1h", "4h")]
TF = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}


def load(s):
    d = {}
    for tf in ("1h", "5m"):
        x = pd.read_parquet(SNAP / f"{s}USDT_{tf}.parquet", columns=["timestamp", "open", "high", "low", "close"])
        x["timestamp"] = pd.to_datetime(x["timestamp"]).dt.tz_localize(None)
        d[tf] = x[x["timestamp"] >= LOAD0].drop_duplicates("timestamp").set_index("timestamp").sort_index()
    h = d["1h"]
    d["4h"] = h.groupby(h.index.floor("4h")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return d


class Levels:
    """Causal pivot levels and equal-level pools; state(i) = levels known before bar i trades."""

    def __init__(self, bars, k, tol):
        self.h, self.l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
        self.k, self.tol = k, tol
        self.single = {1: [], -1: []}  # side +1 = highs (buy-side liquidity above), -1 = lows; items [level, bar]
        self.pool = {1: [], -1: []}

    def sweep(self, i):
        """Remove levels pierced by bar i; return swept pools per side (state before bar i)."""
        out = {}
        for side, ext in ((1, self.h[i]), (-1, self.l[i])):
            hit = (lambda lv: ext > lv) if side == 1 else (lambda lv: ext < lv)
            out[side] = [p[0] for p in self.pool[side] if hit(p[0])]
            self.pool[side] = [p for p in self.pool[side] if not hit(p[0]) and p[1] > i - LOOKBACK]
            self.single[side] = [p for p in self.single[side] if not hit(p[0]) and p[1] > i - LOOKBACK]
        return out

    def confirm(self, i):
        j, k = i - self.k, self.k
        if j - k < 0:
            return
        for side, x in ((1, self.h), (-1, self.l)):
            v = x[j]
            if side == 1:
                ok = v > x[j - k:j].max() and v > x[j + 1:i + 1].max()
            else:
                ok = v < x[j - k:j].min() and v < x[j + 1:i + 1].min()
            if not ok:
                continue
            match = [p for p in self.single[side] if abs(v / p[0] - 1) <= self.tol]
            if match:
                lv = max([v] + [p[0] for p in match]) if side == 1 else min([v] + [p[0] for p in match])
                self.single[side] = [p for p in self.single[side] if p not in match]
                self.pool[side].append([lv, j])
            else:
                self.single[side].append([v, j])

    def nearest(self, side, price, pools=True, singles=True):
        c = (self.pool[side] if pools else []) + (self.single[side] if singles else [])
        c = [p[0] for p in c if (p[0] > price if side == 1 else p[0] < price)]
        return (min(c) if side == 1 else max(c)) if c else None


def simulate(sig, m5, end):
    """sig: list of dict(t_entry, dir, stop, target, entry); one position at a time. Returns trades."""
    t5 = m5.index.to_numpy()
    o5, h5, l5 = (m5[c].to_numpy(float) for c in ("open", "high", "low"))
    out, busy = [], np.datetime64("1970-01-01")
    for s in sig:
        te = np.datetime64(s["t"])
        if te < busy:
            continue
        a = int(np.searchsorted(t5, te))
        if a >= len(t5):
            continue
        e, d = o5[a], s["dir"]
        stop, tgt = s["stop"], s["target"]
        if tgt is None:
            tgt = e + d * 2 * abs(e - stop)
        risk = abs(e - stop)
        if (stop - e) * d >= 0 or (tgt - e) * d <= 0 or risk / e < MIN_STOP or abs(tgt - e) / risk < MIN_RR:
            continue
        b = int(np.searchsorted(t5, te + np.timedelta64(HOLD_H, "h")))
        hh, ll, oo = h5[a:b], l5[a:b], o5[a:b]
        sh = (hh >= stop) if d < 0 else (ll <= stop)
        th = (ll <= tgt) if d < 0 else (hh >= tgt)
        si = int(np.argmax(sh)) if sh.any() else 10 ** 9
        ti = int(np.argmax(th)) if th.any() else 10 ** 9
        if si == ti == 10 ** 9:
            if b >= len(t5):
                xi, xp, why = len(t5) - 1, m5["close"].iat[-1], "open_end"
            else:
                xi, xp, why = b, o5[b], "time"
        elif si <= ti:
            xi = a + si
            gap = (oo[si] >= stop) if d < 0 else (oo[si] <= stop)
            xp, why = (oo[si] if gap else stop), "stop"
        else:
            xi, xp, why = a + ti, tgt, "target"
        g = d * (xp - e) / risk
        out.append(dict(t=pd.Timestamp(te), tx=pd.Timestamp(t5[xi]), dir=d, entry=e, stop=stop, target=tgt, exit=xp, why=why,
                        R=g, Rnet=g - COST * e / risk, f=min(RISK / (risk / e), LEV), kind=s.get("kind", "")))
        busy = t5[xi] + np.timedelta64(5, "m")
    return out


def pool_signals(bars, k, tol, mode, snap=False):
    """mode 'sweep' (S1) or 'break' (S2). snap=True also returns daily snapshots for the magnet test."""
    L = Levels(bars, k, tol)
    o, c, h, l = (bars[x].to_numpy(float) for x in ("open", "close", "high", "low"))
    idx = bars.index
    step = idx[1] - idx[0]
    sig, snaps = [], []
    for i in range(len(bars) - 1):
        sw = L.sweep(i)
        L.confirm(i)
        t_next = idx[i] + step
        if snap and t_next.hour == 0 and idx[i] >= SEL0 - pd.Timedelta(days=1):
            snaps.append((t_next, c[i], {s: [p[0] for p in L.pool[s]] for s in (1, -1)}, {s: [p[0] for p in L.single[s]] for s in (1, -1)}))
        if idx[i] < SEL0 or (sw[1] and sw[-1]):
            continue
        for side in (1, -1):
            lv = sw[side]
            if not lv:
                continue
            back = c[i] < min(lv) if side == 1 else c[i] > max(lv)
            beyond = c[i] > max(lv) if side == 1 else c[i] < min(lv)
            if mode == "sweep" and back:
                d = -side
                stop = h[i] * (1 + BUF) if side == 1 else l[i] * (1 - BUF)
                tgt = L.nearest(-side, c[i], True, False) or L.nearest(-side, c[i], False, True)
                if tgt is None:
                    continue
            elif mode == "break" and beyond:
                d = side
                stop = l[i] * (1 - BUF) if side == 1 else h[i] * (1 + BUF)
                tgt = L.nearest(side, c[i], True, False) or L.nearest(side, c[i], False, True)
            else:
                continue
            sig.append(dict(t=t_next, dir=d, stop=stop, target=tgt, kind=f"{mode}_{'hi' if side == 1 else 'lo'}"))
    return (sig, snaps) if snap else sig


def classic_signals(bars, lv, tf):
    """S3: sweep of previous day / week high-low; target opposite classic level if unswept, else nearest single pivot (k 3)."""
    per = bars.index.floor("D") if lv == "PD" else bars.index.to_period("W-SUN").start_time
    g = bars.groupby(per).agg(h=("high", "max"), l=("low", "min"))
    prev = g.shift(1)
    ph, pl = prev["h"].reindex(per).to_numpy(), prev["l"].reindex(per).to_numpy()
    L = Levels(bars, 3, 0.0)
    o, c, h, l = (bars[x].to_numpy(float) for x in ("open", "close", "high", "low"))
    idx = bars.index
    step = idx[1] - idx[0]
    sig, gone, cur = [], {1: False, -1: False}, None
    for i in range(len(bars) - 1):
        L.sweep(i)
        L.confirm(i)
        if per[i] != cur:
            cur, gone = per[i], {1: False, -1: False}
        if not np.isfinite(ph[i]):
            continue
        up, dn = (not gone[1]) and h[i] > ph[i], (not gone[-1]) and l[i] < pl[i]
        gone[1] |= h[i] > ph[i]
        gone[-1] |= l[i] < pl[i]
        if idx[i] < SEL0 or (up and dn):
            continue
        if up and c[i] < ph[i]:
            tgt = pl[i] if (not gone[-1] and pl[i] < c[i]) else L.nearest(-1, c[i], False, True)
            if tgt is not None:
                sig.append(dict(t=idx[i] + step, dir=-1, stop=h[i] * (1 + BUF), target=tgt, kind="sweep_hi"))
        if dn and c[i] > pl[i]:
            tgt = ph[i] if (not gone[1] and ph[i] > c[i]) else L.nearest(1, c[i], False, True)
            if tgt is not None:
                sig.append(dict(t=idx[i] + step, dir=1, stop=l[i] * (1 - BUF), target=tgt, kind="sweep_lo"))
    return sig


def magnet(snaps, m5, horizon_days=14):
    """Rule 3 / 6: nearest equal pool E vs nearest single pivot P on the other side; RW baseline d_P / (d_E + d_P)."""
    t5 = m5.index.to_numpy()
    h5, l5 = m5["high"].to_numpy(float), m5["low"].to_numpy(float)
    rows = []
    for t, px, pools, singles in snaps:
        if t < SEL0:
            continue
        cand = [(abs(lv / px - 1), s, lv) for s in (1, -1) for lv in pools[s] if (lv > px if s == 1 else lv < px)]
        if not cand:
            continue
        dE, sE, E = min(cand)
        opp = [lv for lv in singles[-sE] if (lv > px if -sE == 1 else lv < px)]
        if not opp:
            continue
        P = min(opp) if -sE == 1 else max(opp)
        dP = abs(P / px - 1)
        a = int(np.searchsorted(t5, np.datetime64(t)))
        b = int(np.searchsorted(t5, np.datetime64(t + pd.Timedelta(days=horizon_days))))
        up, dn = (E, P) if sE == 1 else (P, E)
        hu = np.flatnonzero(h5[a:b] >= up)
        hd = np.flatnonzero(l5[a:b] <= dn)
        fu = hu[0] if len(hu) else 10 ** 9
        fd = hd[0] if len(hd) else 10 ** 9
        if fu == fd:
            continue  # neither touched, or both inside the same 5m bar
        e_first = (fu < fd) if sE == 1 else (fd < fu)
        rows.append(dict(t=t, side=sE, dE=dE, dP=dP, y=float(e_first), base=dP / (dE + dP)))
    return pd.DataFrame(rows)


def magnet_stats(df, seed=7):
    if df.empty:
        return dict(n=0)
    df = df.assign(ex=df["y"] - df["base"], m=df["t"].dt.to_period("M"))

    def stat(x):
        s = [x.loc[x["side"] == v, "ex"].mean() for v in (1, -1)]
        return float(np.nanmean(s))

    rng = np.random.default_rng(seed)
    months = df["m"].unique()
    groups = {m: g for m, g in df.groupby("m")}
    boot = [stat(pd.concat([groups[m] for m in rng.choice(months, len(months))])) for _ in range(1000)]
    return dict(n=len(df), hit=round(float(df["y"].mean()), 3), base=round(float(df["base"].mean()), 3), excess=round(stat(df), 4),
                ci95=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
                excess_above=round(float(df.loc[df.side == 1, "ex"].mean()), 4), excess_below=round(float(df.loc[df.side == -1, "ex"].mean()), 4))


def tstat(tr, col="Rnet"):
    if len(tr) < 3:
        return float("nan")
    r = tr[col] - tr[col].mean()
    se = math.sqrt((r.groupby(tr["t"].dt.floor("D")).sum() ** 2).sum()) / len(tr)
    return float(tr[col].mean() / se) if se > 0 else float("nan")


def summ(tr):
    if tr.empty:
        return dict(n=0)
    return dict(n=len(tr), R=round(float(tr["R"].mean()), 3), Rnet=round(float(tr["Rnet"].mean()), 3), t=round(tstat(tr), 2),
                win=round(float((tr["Rnet"] > 0).mean()), 3), target_rate=round(float((tr["why"] == "target").mean()), 3),
                stop_bps=round(float((abs(tr["entry"] - tr["stop"]) / tr["entry"]).median() * 1e4), 0))


def daily(tr, closes):
    """Daily MTM return of a 1/3-per-coin book, risk RISK per trade (notional f), simple returns."""
    parts = []
    for _, x in tr.iterrows():
        c = closes[x["coin"]]
        seg = c.loc[x["t"] + pd.Timedelta(1, "ns"):x["tx"] - pd.Timedelta(1, "ns")]
        pts = pd.concat([pd.Series([x["entry"]], index=[x["t"]]), seg, pd.Series([x["exit"]], index=[x["tx"]])])
        cum = x["f"] * x["dir"] * (pts / x["entry"] - 1)
        inc = cum.diff().fillna(0.0)
        inc.iloc[0] -= x["f"] * COST / 2
        inc.iloc[-1] -= x["f"] * COST / 2
        parts.append(inc / 3)
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts)
    return s.groupby(s.index.floor("D")).sum()


def periods(tr, closes, end):
    res = {}
    days = pd.date_range(SEL0, end.floor("D"), freq="D")
    dr = daily(tr, closes).reindex(days).fillna(0.0)
    for name, a, b in (("selection", SEL0, SEL1), ("half1", SEL0, HALF), ("half2", HALF, SEL1), ("test", SEL1, end), ("last3m", end - pd.Timedelta(days=92), end)):
        x = tr[(tr["t"] >= a) & (tr["t"] < b)]
        r = dr[(dr.index >= a) & (dr.index < b)]
        sh = float(r.mean() / r.std() * math.sqrt(365)) if r.std() > 0 else float("nan")
        res[name] = dict(**summ(x), sharpe=round(sh, 2), total_pct=round(float(r.sum() * 100), 1),
                         long=summ(x[x["dir"] > 0]).get("Rnet"), short=summ(x[x["dir"] < 0]).get("Rnet"))
    return res, dr


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    D = {s: load(s) for s in COINS}
    end = min(D[s]["5m"].index[-1] for s in COINS) - pd.Timedelta(hours=1)
    closes = {s: D[s]["1h"]["close"].shift(1, freq="h") for s in COINS}  # close known at bar end
    res = dict(schema_version="liquidity_sweep_v1", plan="analysis/reports/liquidity_20261018/PLAN_liquidity_sweep.md", end=str(end),
               magnet={}, S1={}, S2={}, S3={})
    allt = {}
    for tf, k, tol in GRID:
        key = f"{tf}_k{k}_tol{tol}"
        mags, t1, t2 = [], [], []
        for s in COINS:
            bars = D[s][tf]
            sig1, snaps = pool_signals(bars, k, tol, "sweep", snap=True)
            mags.append(magnet(snaps, D[s]["5m"]).assign(coin=s))
            for lst, sig in ((t1, sig1), (t2, pool_signals(bars, k, tol, "break"))):
                lst += [dict(**x, coin=s) for x in simulate(sig, D[s]["5m"], end)]
        res["magnet"][key] = magnet_stats(pd.concat(mags, ignore_index=True))
        for fam, lst in (("S1", t1), ("S2", t2)):
            tr = pd.DataFrame(lst)
            p, dr = periods(tr, closes, end) if len(tr) else ({}, None)
            res[fam][key] = p
            allt[(fam, key)] = (tr, dr)
        m = res["magnet"][key]
        print(f"{key:18s} magnet n {m.get('n')} hit {m.get('hit')} base {m.get('base')} excess {m.get('excess')} ci {m.get('ci95')} | "
              f"S1 sel {res['S1'][key]['selection']} | S2 sel {res['S2'][key]['selection']}", flush=True)
    for lv, tf in S3_GRID:
        key = f"{lv}_{tf}"
        lst = []
        for s in COINS:
            lst += [dict(**x, coin=s) for x in simulate(classic_signals(D[s][tf], lv, tf), D[s]["5m"], end)]
        tr = pd.DataFrame(lst)
        p, dr = periods(tr, closes, end)
        res["S3"][key] = p
        allt[("S3", key)] = (tr, dr)
        print(f"{key:18s} S3 sel {p['selection']}", flush=True)
    verdict = {}
    for fam in ("S1", "S2", "S3"):
        best = max(res[fam], key=lambda kk: res[fam][kk]["selection"].get("Rnet", -9))
        p = res[fam][best]
        tt = p["selection"].get("t", float("nan"))
        pval = 0.5 * math.erfc(tt / math.sqrt(2)) if np.isfinite(tt) else 1.0
        med = float(np.median([res[fam][kk]["selection"].get("Rnet", np.nan) for kk in res[fam]]))
        verdict[fam] = dict(best=best, p_one_sided=round(pval, 4), grid_median_sel_Rnet=round(med, 3),
                            ok_rest=bool(p["selection"].get("Rnet", -1) > 0 and p["half1"].get("Rnet", -1) > 0 and p["half2"].get("Rnet", -1) > 0
                                         and p["test"].get("Rnet", -1) > 0 and med > 0), **{k2: p[k2] for k2 in ("selection", "half1", "half2", "test", "last3m")})
    order = sorted(verdict, key=lambda f: verdict[f]["p_one_sided"])
    for r, f in enumerate(order):
        verdict[f]["holm_ok"] = bool(verdict[f]["p_one_sided"] <= 0.05 / (3 - r)) and all(verdict[g]["holm_ok"] for g in order[:r])
        verdict[f]["accepted"] = bool(verdict[f]["holm_ok"] and verdict[f]["ok_rest"] and verdict[f]["selection"]["t"] >= 2)
    res["verdict"] = verdict
    for f in ("S1", "S2", "S3"):
        v = verdict[f]
        print(f"{f} best {v['best']} p {v['p_one_sided']} grid-median {v['grid_median_sel_Rnet']} | sel {v['selection']} | test {v['test']} | "
              f"3m {v['last3m']} | accepted {v['accepted']}", flush=True)
    for (fam, key), (tr, _) in allt.items():
        if len(tr):
            res.setdefault("exit_mix", {})[f"{fam}_{key}"] = tr["why"].value_counts().to_dict()
    (out / "liquidity_sweep.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
