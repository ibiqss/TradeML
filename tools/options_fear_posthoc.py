"""POST-HOC (after PLAN_options_edge results): the pre-registered contrarian direction of the fear measures (skew, put demand, PCR) was
consistently wrong; here the 'informed fear' direction (high fear -> short), their average FEAR composite, shift-null p, CROWD correlation,
blend with CROWD, and the flipped CROWD layer. Not evidence; a hypothesis for forward tracking.
Usage: python tools/options_fear_posthoc.py OUT_DIR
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
import options_edge as oe  # noqa: E402
from crowd_sizing import pct  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    close = {s: lab.fr[s]["close"].reindex(days) for s in ca.REF}
    F = {"BTC": oe.features("BTC", close["BTC"]), "ETH": oe.features("ETH", close["ETH"])}
    F["SOL"] = oe.features("BTC", close["BTC"])
    rng = np.random.default_rng(7)

    def z(s, col):
        return oe.z90(F[s][col].reindex(days))

    Z = {s: dict(SKEW=z(s, "skew25"), PUTDEM=z(s, "put_demand"), PCR=z(s, "pcr")) for s in ca.REF}
    for s in ca.REF:
        Z[s]["FEAR"] = pd.concat([Z[s]["SKEW"], Z[s]["PUTDEM"], Z[s]["PCR"]], axis=1).mean(axis=1)

    def book(sig, H, coins=("BTC", "ETH")):
        parts = []
        for s in coins:
            w = sig[s].rolling(H, min_periods=1).mean() if H > 1 else sig[s]
            parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    def sig_of(zz):
        return (-np.sign(zz)).where(zz.abs() > 1, 0.0).fillna(0.0)  # informed fear: high fear -> short

    res = dict(schema_version="options_fear_posthoc_v1", status="POST_HOC", rows={}, layer={})
    msel = M[M.index < s20.SEL1]
    for name in ("SKEW", "PUTDEM", "PCR", "FEAR"):
        for H in (1, 3):
            sig = {s: sig_of(Z[s][name]) for s in ca.REF}
            x = book(sig, H)
            sel = x[x.index < s20.SEL1]
            null = []
            for _ in range(500):
                sz = {}
                for s in ("BTC", "ETH"):
                    v = Z[s][name].to_numpy()
                    sz[s] = sig_of(pd.Series(np.roll(v, int(rng.integers(90, len(v) - 90))), index=days))
                xn = book(sz, H)
                null.append(oe.sh(xn[xn.index < s20.SEL1]))
            p = float(np.mean(np.array(null) >= oe.sh(sel)))
            comb = 0.7 * M / msel.std() + 0.3 * x.reindex(M.index).fillna(0) / sel.std()
            row = dict(**s20.periods(x), half1=round(oe.sh(sel[sel.index < oe.HALF]), 2), half2=round(oe.sh(sel[sel.index >= oe.HALF]), 2), shift_p=round(p, 3),
                       corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2), blend_70_30=s20.periods(comb),
                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)},
                       sol_btc_features=s20.periods(book(sig, H, ("SOL",))))
            res["rows"][f"{name}|H{H}"] = row
            b = row["blend_70_30"]
            print(f"{name:6s} H{H} sel {row['selection'].get('sharpe')} (h1 {row['half1']} h2 {row['half2']}) 11m {row['test'].get('sharpe')} 3m {row['last3m'].get('total_pct')}% "
                  f"| p {p:.3f} | corr CROWD {row['corr_crowd_sel']} | blend 70/30 sel {b['selection'].get('sharpe')} 11m {b['test'].get('sharpe')} "
                  f"dd {b['selection'].get('max_dd_pct')} | yearly {row['yearly']}", flush=True)
    for name in ("SKEW", "PUTDEM", "PCR", "FEAR"):
        parts = []
        for s in ca.REF:
            a = -Z[s][name] * np.sign(lab.w[s]).replace(0, np.nan)  # fear agreeing with our direction = fear high while short
            mlt = sr.m2(pct(a), sr.CENTER["thr"], sr.CENTER["mults"])
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mlt, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        res["layer"][name] = s20.periods(x)
        print(f"layer {name:6s} sel {res['layer'][name]['selection'].get('sharpe')} 11m {res['layer'][name]['test'].get('sharpe')} (M 1.56 / 1.55)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "options_fear_posthoc.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
