"""Hard filters (skip the trade) on CROWD from net Fed liquidity and the Korean premium, risk-matched to M.

Plan: analysis/reports/crowd_risk_20261015/PLAN_hard_filters.md (written before results).
Usage: python tools/hard_filters.py OUT_DIR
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
import newdata3_edge as nd3  # noqa: E402
import options_edge as oe  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    Mp = s20.periods(M)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    nl = nd3.asof("fred/WALCL.parquet", "value", days) - nd3.asof("fred/WTREGEN.parquet", "value", days) - nd3.asof("fred/RRPONTSYD.parquet", "value", days, pd.Timedelta(days=5)) * 1000
    dnl = {L: nl - nl.shift(7 * L) for L in (4, 13)}
    fx = nd3.asof("fred/DEXKOUS.parquet", "value", days, pd.Timedelta(days=14))
    kpz = {}
    for s in ca.REF:
        krw = nd3.asof(f"upbit/KRW-{s}_1h.parquet", "close_krw", days, pd.Timedelta(hours=2))
        kpz[s] = oe.z90(krw / (fx * lab.fr[s]["close"].reindex(days)) - 1)

    def keep_fn(name, s):
        side = np.sign(lab.w[s])
        if name.startswith("ALIGN_LIQ"):
            return np.sign(dnl[int(name[9:])]) * side > 0
        if name.startswith("VETO_LIQ"):
            z = oe.z90(dnl[int(name[8:])])
            return ~((z * side < 0) & (z.abs() > 1))
        if name == "ALIGN_KP":
            return ((side < 0) & (kpz[s] > 0)) | ((side > 0) & (kpz[s] < 0))
        if name == "VETO_KP":
            return ~(((side < 0) & (kpz[s] < -1)) | ((side > 0) & (kpz[s] > 1)))
        raise KeyError(name)

    res = dict(schema_version="hard_filters_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp, M_halves=[round(v, 2) for v in mh], filters={})
    print("M", Mp["selection"]["sharpe"], Mp["test"]["sharpe"], "halves", res["M_halves"], flush=True)
    for name in ("ALIGN_LIQ13", "ALIGN_LIQ4", "VETO_LIQ13", "VETO_LIQ4", "ALIGN_KP", "VETO_KP"):
        parts, skipped, trades = [], 0, 0
        for s in ca.REF:
            keep = keep_fn(name, s).reindex(days).fillna(True)  # missing filter data -> do not filter
            act = lab.w[s] != 0
            skipped += int((act & ~keep).sum())
            trades += int(act.sum())
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s].where(keep, 0.0), pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        res["filters"][name] = dict(**p, halves=[round(v, 2) for v in h], skipped_share=round(skipped / max(trades, 1), 2), accepted=ok,
                                    yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        r = res["filters"][name]
        print(f"{name:12s} skip {r['skipped_share']:.2f} | sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% "
              f"dd {p['selection']['max_dd_pct']} | accepted {ok} | {r['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hard_filters.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
