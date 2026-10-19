"""Short-hold cascade reversal after liquidation events: R1 (1h), R2 (2h), R3 (back to pre-cascade price, symmetric stop, 12h max), R3A (R3 + scenario A).

Plan: analysis/reports/liquidations_20261018/PLAN_cascade_short.md (commit f708ded7, written before results).
Usage: python tools/cascade_short.py OUT_DIR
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
import crowd_stack_robust as sr  # noqa: E402
import liquidations_edge as le  # noqa: E402

C_IN, C_TP, C_OUT = 0.0005, 0.00018, 0.0006


def exit_net(o, h, l, a, side, tp_d, sl_d, max_bars):
    if a >= len(o) - 1:
        return None
    b = min(a + max_bars, len(o) - 1)
    e = o[a]
    if tp_d is None:
        return side * (o[b] / e - 1) - C_IN - C_OUT
    tp, sl = e * (1 + side * tp_d), e * (1 - side * sl_d)
    hh, ll = h[a:b], l[a:b]
    ht = (hh >= tp) if side > 0 else (ll <= tp)
    hs = (ll <= sl) if side > 0 else (hh >= sl)
    it = int(np.argmax(ht)) if ht.any() else 10 ** 9
    is_ = int(np.argmax(hs)) if hs.any() else 10 ** 9
    if is_ <= it and is_ < 10 ** 9:
        px = o[a + is_] if ((o[a + is_] <= sl) if side > 0 else (o[a + is_] >= sl)) else sl
        return side * (px / e - 1) - C_IN - C_OUT
    if it < 10 ** 9:
        return side * (tp / e - 1) - C_IN - C_TP
    return side * (o[b] / e - 1) - C_IN - C_OUT


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    rng = np.random.default_rng(20261021)
    rules = {"R1": [], "R2": [], "R3": [], "R3A": []}
    pools = {}
    for s in ca.REF:
        L = le.hourly_liq(s)
        k, _ = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        lf = (hl & (r <= -1.5 * sig)).fillna(False)
        sf = (hs & (r >= 1.5 * sig)).fillna(False)
        f = lab.fr[s]
        close_t = k.index + pd.Timedelta(hours=1)
        cz = f["global_ls_z"].reindex(close_t).to_numpy()
        m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest"])
        m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
        oi = cc.known(m.sort_index()["sum_open_interest"].astype(float).replace(0.0, np.nan).dropna(), lab.grid)
        oiz = cc.z(np.log(oi / oi.shift(1)).replace([np.inf, -np.inf], np.nan)).reindex(close_t).to_numpy()
        k5 = pd.read_parquet(ca.REFSNAP / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "open", "high", "low"])
        k5.index = pd.to_datetime(k5["timestamp"], utc=True)
        k5 = k5[~k5.index.duplicated()].sort_index()
        k5 = k5[(k5.index >= le.D0 - pd.Timedelta(days=2)) & (k5.index <= le.END + pd.Timedelta(days=2))]
        o5, h5, l5 = (k5[c].astype(float).to_numpy() for c in ("open", "high", "low"))
        t5 = k5.index
        cand = np.flatnonzero((t5 >= le.D0) & (t5 < le.END))
        mon = t5[cand].to_period("M")
        pools[s] = (o5, h5, l5, {mm: cand[mon == mm] for mm in mon.unique()})
        opn = k["open"].to_numpy()
        busy = {kk: pd.Timestamp("1970-01-01", tz="UTC") for kk in rules}
        for i in np.flatnonzero((lf | sf).to_numpy()):
            t_ev = k.index[i]
            if t_ev < le.D0 or t_ev > le.END - pd.Timedelta(hours=14):
                continue
            side = 1.0 if lf.iloc[i] else -1.0
            te = t_ev + pd.Timedelta(hours=1)
            a = int(t5.searchsorted(te))
            if a >= len(o5):
                continue
            e = o5[a]
            tp_d = side * (opn[i] / e - 1)  # distance back to the pre-cascade price, in our favour
            scen_a = (np.isfinite(oiz[i]) and oiz[i] <= -1 and np.isfinite(cz[i]) and (cz[i] <= 0 if side > 0 else cz[i] >= 0))
            spec = {"R1": (None, None, 12), "R2": (None, None, 24), "R3": (tp_d, tp_d, 144), "R3A": (tp_d, tp_d, 144)}
            for name, (tpd, sld, mb) in spec.items():
                if te < busy[name] or (name in ("R3", "R3A") and not (tp_d > 0.001)) or (name == "R3A" and not scen_a):
                    continue
                v = exit_net(o5, h5, l5, a, side, tpd, sld, mb)
                if v is None:
                    continue
                rules[name].append(dict(coin=s, t=te, side=side, net=v, tp_d=tpd, mb=mb))
                busy[name] = te + pd.Timedelta(minutes=5 * mb)
    res = dict(schema_version="cascade_short_v1", plan="analysis/reports/liquidations_20261018/PLAN_cascade_short.md", rules={})
    pv = {}
    for name, rows in rules.items():
        T = pd.DataFrame(rows)
        row = {}
        for per, a_, b_ in (("KURMA", le.D0, le.SPLIT), ("TEST", le.SPLIT, le.END), ("BOTH", le.D0, le.END)):
            x = T[(T.t >= a_) & (T.t < b_)] if len(T) else T
            if len(x) == 0:
                row[per] = dict(n=0)
                continue
            null = []
            for _ in range(300):
                vals = []
                for q in x.itertuples():
                    o5, h5, l5, bm = pools[q.coin]
                    j = int(rng.choice(bm[pd.Period(q.t.tz_convert(None), "M")]))
                    v = exit_net(o5, h5, l5, j, q.side, q.tp_d, q.tp_d, q.mb)
                    if v is not None:
                        vals.append(v)
                null.append(np.mean(vals))
            row[per] = dict(n=len(x), bps=round(float(x.net.mean() * 1e4), 1), t=round(le.tclust(x.net.to_numpy(), x.t), 2),
                            win=round(float((x.net > 0).mean()), 2), null_bps=round(float(np.mean(null) * 1e4), 1),
                            p=round(float(np.mean(np.array(null) >= x.net.mean())), 3))
        pv[name] = row["BOTH"].get("p", 1.0)
        res["rules"][name] = row
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, kk in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[kk]))
        r = res["rules"][kk]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(all(r[p].get("n", 0) >= 20 and r[p].get("bps", -1) > 0 and r[p].get("bps", -1) > r[p].get("null_bps", 9e9) for p in ("KURMA", "TEST"))
                             and r["BOTH"].get("t", 0) >= 2 and run <= 0.10)
    for kk, r in res["rules"].items():
        print(kk, "| KURMA", r["KURMA"], "| TEST", r["TEST"], "| BOTH t", r["BOTH"].get("t"), "p", r["BOTH"].get("p"), "holm", r["holm_p"], "| accepted", r["accepted"], flush=True)
    (out / "cascade_short.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
