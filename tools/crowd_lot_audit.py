"""EXEC_LOT_AUDIT: what lot quantization does to CROWD_MA200 (P3, maker) at small capital. Engineering simulation, not research selection.

Executor rule (tools/crowd_live.py new_day): qty = round_half_up(w/3 x equity x lev / P, step); 0 if |qty|P < min notional or
|qty|P > 2 |target| (ROUNDING_TOO_COARSE). Constant equity (no compounding) so the lot effect is not mixed with path dependence.
Variants: IDEAL (no lots), EXEC (executor rule), B_BTC_FLAT (EXEC + BTC trades against the 200d SMA skipped), at equity x leverage.
Lots: BTC 0.001 / min 50 $, ETH 0.001 / 20 $, SOL 0.01 / 5 $ (Binance 2026-10).
--today-lots: lot notional fixed at 2026-10 prices (BTC 0.001 = 82 $) instead of the historical price.
Usage: python tools/crowd_lot_audit.py OUT_DIR [--today-lots]
"""
from __future__ import annotations

import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402

LOT = dict(BTC=(0.001, 50.0), ETH=(0.001, 20.0), SOL=(0.01, 5.0))
TODAY = dict(BTC=82000.0, ETH=4000.0, SOL=200.0)  # lot sizes in USD at 2026-10 prices (TODAY_LOTS mode)
SEL1 = pd.Timestamp("2025-11-01", tz="UTC")


def q(x, step):
    return float((Decimal(str(x)) / Decimal(str(step))).to_integral_value(rounding=ROUND_HALF_UP) * Decimal(str(step)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    global TODAY_LOTS
    TODAY_LOTS = "--today-lots" in sys.argv
    lab = sr.Lab()
    P = {s: lab.fr[s]["close"].reindex(lab.days) for s in ca.REF}
    res = dict(schema_version="crowd_lot_audit_v1", status="ENGINEERING_SIMULATION", rows={})

    def book(weights):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], weights[s], pd.Series(1.0, index=lab.days), "maker", lab.wins.get(s))
            parts.append(n[(n.index >= sr.START) & (n.index < sr.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    def perf(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2), sharpe_sel=round(float(x[x.index < SEL1].mean() / x[x.index < SEL1].std() * math.sqrt(365)), 2),
                    sharpe_11m=round(float(x[x.index >= SEL1].mean() / x[x.index >= SEL1].std() * math.sqrt(365)), 2),
                    ann_ret_pct=round(float(x.mean() * 365 * 100), 1), vol_pct=round(float(x.std() * math.sqrt(365) * 100), 1),
                    max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))

    for lev in (1.0, 2.0):
        ideal = {s: lab.w[s] / 3 * lev for s in ca.REF}
        xi = book(ideal)
        res["rows"][f"IDEAL|lev{lev:g}"] = perf(xi)
        for E in (100, 300, 500, 1000):
            for var in ("EXEC", "B_BTC_FLAT"):
                wq, stats = {}, {}
                for s in ca.REF:
                    step, mn = LOT[s]
                    tgt = lab.w[s] / 3 * lev * E
                    if var == "B_BTC_FLAT" and s == "BTC":
                        tgt = tgt.where(lab.w[s].abs() != 0.5, 0.0)
                    px = pd.Series(TODAY[s], index=lab.days) if TODAY_LOTS else P[s]  # TODAY_LOTS: lot = step x 2026-10 price
                    qty = pd.Series([q(t / p, step) if (t and p == p) else 0.0 for t, p in zip(tgt, px)], index=lab.days)
                    notional = qty * px
                    bad = (notional.abs() < mn) | (notional.abs() > 2 * tgt.abs())
                    qty = qty.where(~bad, 0.0)
                    wq[s] = (qty * px / E).fillna(0.0)
                    act = tgt != 0
                    stats[s] = dict(skipped_share=round(float(((qty == 0) & act).sum() / max(act.sum(), 1)), 3),
                                    mean_size_ratio=round(float((wq[s][act & (qty != 0)] / (tgt[act & (qty != 0)] / E)).mean()), 2))
                x = book(wq)
                r = perf(x)
                r["tracking_corr_vs_ideal"] = round(float(np.corrcoef(x, xi)[0, 1]), 3)
                r["coins"] = stats
                res["rows"][f"{var}|E{E}|lev{lev:g}"] = r
                print(f"{var:10s} E {E:5d} lev {lev:g} | sh {r['sharpe']} sel {r['sharpe_sel']} 11m {r['sharpe_11m']} ret {r['ann_ret_pct']}% vol {r['vol_pct']}% "
                      f"dd {r['max_dd_pct']}% corr {r['tracking_corr_vs_ideal']} | " +
                      " ".join(f"{s}: skip {v['skipped_share']} size x{v['mean_size_ratio']}" for s, v in stats.items()), flush=True)
        print(f"IDEAL lev {lev:g}", res["rows"][f"IDEAL|lev{lev:g}"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("crowd_lot_audit_today_lots.json" if TODAY_LOTS else "crowd_lot_audit.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
