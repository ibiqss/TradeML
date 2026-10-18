"""Stricter CROWD thresholds (T100, T125), strong-crowd boost (F1B) and K2C4 same-side concurrency caps (KC1, KC2, KS).

Plan: analysis/reports/loss_postmortem_20261018/PLAN_f1_aggr_k2c4_cap.md (commit 62551d85). Real fee profile (USDT + BNB).
Usage: python tools/f1_aggr_k2c4_cap.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import options_edge as oe  # noqa: E402


def execute_capped(items, hold, start, mode):
    """core.execute with a same-side concurrency rule. mode: None | 'KC1' | 'KC2' | 'KS'. Adds 'size' to each trade."""
    items = sorted(items, key=lambda x: (x[0]["time"], core.PRIORITY[x[0]["playbook"]], x[0]["symbol"]))
    busy, trades, open_ = {}, [], []
    for d, a in items:
        if d["time"] < start:
            continue
        s, e, side = d["symbol"], d["j"], d["side"]
        if s in busy and e <= busy[s]:
            continue
        t0 = d["time"]
        open_ = [x for x in open_ if x[1] > t0]
        same = sum(1 for x in open_ if x[0] == side)
        if (mode == "KC1" and same >= 1) or (mode == "KC2" and same >= 2):
            continue
        size = 1.0 / (1 + same) if mode == "KS" else 1.0
        o, h, l, c = a["open"], a["high"], a["low"], a["close"]
        n = len(c)
        entry = c[e]
        stop = a["low24"][e] if side > 0 else a["high24"][e]
        if not (np.isfinite(entry) and np.isfinite(stop)):
            continue
        H = hold[d["playbook"]]
        status, k, price = "PENDING", min(e + H, n - 1), None
        for kk in range(e + 1, min(e + H, n - 1) + 1):
            if side > 0 and l[kk] <= stop:
                status, k, price = "STOP", kk, min(o[kk], stop)
                break
            if side < 0 and h[kk] >= stop:
                status, k, price = "STOP", kk, max(o[kk], stop)
                break
        if price is None:
            if e + H <= n - 1:
                status, k, price = "TIME", e + H, c[e + H]
            else:
                price = c[k]
        paid = float(np.nansum(a["fund_hourly"][e + 1:k + 1]))
        net = side * (price / entry - 1) - core.COST - side * paid
        busy[s] = k if status != "PENDING" else n
        open_.append((side, a["_index"][k]))
        trades.append(dict(playbook=d["playbook"], symbol=s, side=side, j=e, exit_j=k, entry_time=t0, status=status, entry=float(entry),
                           stop=float(stop), exit=float(price), net=float(net), size=size))
    return trades


def mtm(trades, data):
    parts = []
    for t in trades:
        a = data[t["symbol"]]
        e, k, side = t["j"], t["exit_j"], t["side"]
        c = a["close"]
        value = np.array([side * (c[i] / c[e] - 1) for i in range(e, k)] + [side * (t["exit"] / c[e] - 1)])
        pnl = np.diff(value, prepend=0.0) - side * np.nan_to_num(a["fund_hourly"][e:k + 1]) * (np.arange(k - e + 1) > 0)
        pnl[0] -= core.COST / 2
        pnl[-1] -= core.COST / 2
        parts.append(pd.Series(kr.F * t["size"] * pnl, index=a["_index"][e:k + 1]))
    s = pd.concat(parts).groupby(level=0).sum()
    return s.groupby(s.index.floor("D")).sum()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days

    def crowd(thr, boost=1.0):
        parts = []
        for s in ca.REF:
            f = lab.fr[s]
            z = f["z24"].reindex(days).abs()
            w = lab.w[s].fillna(0.0).where(z >= thr, 0.0)
            w = w * np.where(z >= 1.0, boost, 1.0)
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    C = dict(BASE=crowd(0.5), F1=crowd(0.75), T100=crowd(1.0), T125=crowd(1.25), F1B=crowd(0.75, 1.5))
    idx = C["BASE"].index
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    K, ntr = {}, {}
    for mode in (None, "KC1", "KC2", "KS"):
        tr = [t for t in execute_capped(items, {"K2": 168, "C4": 72}, sr.START, mode) if t["status"] != "PENDING"]
        K[mode or "K2C4"] = mtm(tr, data).reindex(idx).fillna(0.0)
        ntr[mode or "K2C4"] = len(tr)

    def evaluate(x, base):
        bs = base[base.index < s20.SEL1]
        x = x * (bs.std() / x[x.index < s20.SEL1].std())
        xs = x[x.index < s20.SEL1]
        return x, dict(**s20.periods(x), halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)],
                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})

    def accept(r, b):
        return bool(r["selection"]["sharpe"] >= b["selection"]["sharpe"] + 0.05 and r["test"]["sharpe"] >= b["test"]["sharpe"] + 0.05
                    and all(p >= q for p, q in zip(r["halves"], b["halves"])))

    res = dict(schema_version="f1_aggr_k2c4_cap_v1", plan="analysis/reports/loss_postmortem_20261018/PLAN_f1_aggr_k2c4_cap.md", crowd={}, k2c4={}, portfolio={})
    _, cb = evaluate(C["BASE"], C["BASE"])
    for k, x in C.items():
        _, r = evaluate(x, C["BASE"])
        r["accepted_vs_BASE"] = None if k == "BASE" else accept(r, cb)
        res["crowd"][k] = r
    _, kb = evaluate(K["K2C4"], K["K2C4"])
    for k, x in K.items():
        _, r = evaluate(x, K["K2C4"])
        r["trades"] = ntr[k]
        r["accepted_vs_K2C4"] = None if k == "K2C4" else accept(r, kb)
        res["k2c4"][k] = r
    for ck in ("BASE", "F1", "F1B"):
        for kk in ("K2C4", "KC1", "KC2", "KS"):
            X = pd.DataFrame(dict(C=C[ck], K=K[kk]))
            sel = X[X.index < s20.SEL1]
            w = {c: 1 / sel[c].std() for c in X}
            tot = sum(w.values())
            P = sum(X[c] * w[c] / tot for c in X)
            _, r = evaluate(P, C["BASE"])
            res["portfolio"][f"{ck}+{kk}"] = r
    for grp in ("crowd", "k2c4", "portfolio"):
        print(f"\n== {grp}", flush=True)
        for k, r in res[grp].items():
            extra = f" trades {r['trades']}" if "trades" in r else ""
            acc = r.get("accepted_vs_BASE", r.get("accepted_vs_K2C4"))
            print(f"  {k:12s} sel {r['selection']['sharpe']:5.2f} (h {r['halves']}) DD {r['selection']['max_dd_pct']:6.1f} | 11m {r['test']['sharpe']:5.2f} "
                  f"({r['test']['total_pct']:6.1f}%) DD {r['test']['max_dd_pct']:6.1f} | 3m {r['last3m'].get('total_pct')}%{extra} | accepted {acc}", flush=True)
    (out / "f1_aggr_k2c4_cap.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
