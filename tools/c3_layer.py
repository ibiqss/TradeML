"""C3 spot-perp flow divergence as a CROWD confirmation layer: L1 event (C3D agrees -> x1.5, opposes -> x0.5) and L2 continuous percentile.

Plan: analysis/reports/crowd_risk_20261015/PLAN_c3_layer.md (written before results).
Usage: python tools/c3_layer.py OUT_DIR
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
import options_edge as oe  # noqa: E402
import spot_whales_c3 as sw  # noqa: E402
from crowd_sizing import pct  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    zs, zp = {}, {}
    for s in ca.REF:
        zs[s] = sw.daily_feats(sw.hourly("microstructure_spot", s)[0], days, 24)["flow"]
        zp[s] = sw.daily_feats(sw.hourly("microstructure", s)[0], days, 24)["flow"]

    def l1(s, a, b):
        d = np.sign(a)
        ev = d.where((a * d >= 1) & (b * d <= -1), 0.0).fillna(0.0)
        side = np.sign(lab.w[s])
        return pd.Series(np.where(ev * side > 0, 1.5, np.where(ev * side < 0, 0.5, 1.0)), index=days)

    def l2(s, a, b):
        x = (a - b) / 2 * np.sign(lab.w[s]).replace(0, np.nan)
        return sr.m2(pct(x), sr.CENTER["thr"], sr.CENTER["mults"])

    def book(fn, A, B):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * fn(s, A[s], B[s]), pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    rng = np.random.default_rng(17)
    res = dict(schema_version="c3_layer_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=s20.periods(M), M_halves=[round(v, 2) for v in mh], layers={})
    print("M", res["M"]["selection"]["sharpe"], res["M"]["test"]["sharpe"], "halves", res["M_halves"], flush=True)
    for name, fn in (("L1_EVENT", l1), ("L2_CONTINUOUS", l2)):
        x = book(fn, zs, zp)
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        null = []
        for _ in range(500):
            k = int(rng.integers(90, len(days) - 90))
            A = {s: pd.Series(np.roll(zs[s].to_numpy(), k), index=days) for s in ca.REF}
            B = {s: pd.Series(np.roll(zp[s].to_numpy(), k), index=days) for s in ca.REF}
            xn = book(fn, A, B)
            null.append(oe.sh(xn[xn.index < s20.SEL1]))
        pv = float(np.mean(np.array(null) >= oe.sh(sel)))
        Mp = res["M"]
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        res["layers"][name] = dict(**p, halves=[round(v, 2) for v in h], shift_p=round(pv, 3), accepted=ok,
                                   yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        r = res["layers"][name]
        print(f"{name:14s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
              f"| p {pv:.3f} | accepted {ok} | {r['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c3_layer.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
