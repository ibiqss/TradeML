"""US rates regime as a CROWD sizing layer (easing -> longs bigger / shorts smaller; tightening -> the reverse), plus a POST-HOC check of
the consistently negative macro rules (M1 equity continuation, M2 VIX, A2 FOMO) in the opposite direction.

Plan: analysis/reports/crowd_risk_20261015/PLAN_rates_regime.md (written before results). The post-hoc part is labelled and not used for
any acceptance.
Usage: python tools/rates_regime.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import macro_attention_edge as ma  # noqa: E402
import options_edge as oe  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    Mp = s20.periods(M)
    msel = M[M.index < s20.SEL1]
    mh1, mh2 = oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF])
    rng = np.random.default_rng(11)
    res = dict(schema_version="rates_regime_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp, M_halves=[round(mh1, 2), round(mh2, 2)], layer={}, posthoc={})

    def layered(reg):
        parts = []
        for s in ca.REF:
            w = lab.w[s]
            m = pd.Series(np.where(reg.to_numpy() * np.sign(w.to_numpy()) > 0, 1.5, np.where(reg.to_numpy() * np.sign(w.to_numpy()) < 0, 0.5, 1.0)), index=days)
            n, _, _ = ce.coin_book(lab.fr[s], w * m, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x * (msel.std() / x[x.index < s20.SEL1].std())  # same selection risk as M

    print("M", Mp["selection"]["sharpe"], Mp["test"]["sharpe"], "halves", round(mh1, 2), round(mh2, 2), flush=True)
    for sid in ("DGS10", "DFII10"):
        f = ma.load(f"fred_{sid}")
        for L in (60, 120):
            f[f"d{L}"] = f["value"].diff(L)
            reg = -np.sign(ma.on_days(f, f"d{L}", days)).fillna(0.0)  # +1 easing (rates down) -> favour longs
            x = layered(reg)
            p = s20.periods(x)
            sel = x[x.index < s20.SEL1]
            h1, h2 = oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF])
            null = []
            for _ in range(500):
                k = int(rng.integers(180, len(days) - 180))
                xn = layered(pd.Series(np.roll(reg.to_numpy(), k), index=days))
                null.append(oe.sh(xn[xn.index < s20.SEL1]))
            pv = float(np.mean(np.array(null) >= oe.sh(sel)))
            ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h1 >= mh1 and h2 >= mh2)
            key = f"{sid}|L{L}"
            res["layer"][key] = dict(**p, halves=[round(h1, 2), round(h2, 2)], shift_p=round(pv, 3), easing_share=round(float((reg > 0).mean()), 2), accepted=ok,
                                     yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
            r = res["layer"][key]
            print(f"layer {key:11s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
                  f"| p {pv:.3f} | easing {r['easing_share']} | accepted {ok} | {r['yearly']}", flush=True)
    # POST-HOC: opposite direction of the consistently negative pre-registered macro rules
    nas = ma.load("fred_NASDAQCOM")
    nas["z1"] = oe.z90(np.log(nas["value"]).diff())
    vix = ma.load("fred_VIXCLS")
    vix["z1"] = oe.z90(np.log(vix["value"]).diff())
    zz = dict(M1_EQ_REVERSAL=(ma.on_days(nas, "z1", days, fresh_only=True), -1, 1.0), M2_VIX_BUY_FEAR=(ma.on_days(vix, "z1", days, fresh_only=True), +1, 1.5))
    for name, (z, d, thr) in zz.items():
        for H in (1, 3):
            sig = (d * np.sign(z)).where(z.abs() > thr, 0.0).fillna(0.0)
            parts = []
            for s in ca.REF:
                w = sig.rolling(H, min_periods=1).mean() if H > 1 else sig
                parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
            x = pd.concat(parts, axis=1).fillna(0).mean(axis=1)
            sel = x[x.index < s20.SEL1]
            null = []
            for _ in range(500):
                k = int(rng.integers(90, len(days) - 90))
                zs = pd.Series(np.roll(z.to_numpy(), k), index=days)
                sg = (d * np.sign(zs)).where(zs.abs() > thr, 0.0).fillna(0.0)
                xs = pd.concat([s20.win(s20.alt_book(lab.fr[s], (sg.rolling(H, min_periods=1).mean() if H > 1 else sg).reindex(grid).to_numpy(), cv.COST), sr.START, sr.END)
                                for s in ca.REF], axis=1).fillna(0).mean(axis=1)
                null.append(oe.sh(xs[xs.index < s20.SEL1]))
            pv = float(np.mean(np.array(null) >= oe.sh(sel)))
            p = s20.periods(x)
            res["posthoc"][f"{name}|H{H}"] = dict(**p, halves=[round(oe.sh(sel[sel.index < oe.HALF]), 2), round(oe.sh(sel[sel.index >= oe.HALF]), 2)], shift_p=round(pv, 3),
                                                  corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2),
                                                  yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
            r = res["posthoc"][f"{name}|H{H}"]
            print(f"POST-HOC {name}|H{H} sel {p['selection'].get('sharpe')} (h {r['halves']}) 11m {p['test'].get('sharpe')} 3m {p['last3m'].get('total_pct')}% | p {pv:.3f} "
                  f"| corr {r['corr_crowd_sel']} | {r['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rates_regime.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
