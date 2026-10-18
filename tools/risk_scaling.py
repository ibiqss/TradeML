"""How return, drawdown and worst days scale with the risk level of the paper portfolios (real Binance fee profile REAL_USDT_BNB).

Descriptive (no new rule): CROWD + K2C4 and CROWD + K2C4 + TREND_LONG daily series as in tools/real_cost_reeval.py, scaled to target annual
volatilities; compounded with daily rebalancing to the target. Also the Kelly-optimal scale (mean / variance) and the half-Kelly.
Usage: python tools/risk_scaling.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402


def stats(x):
    eq = (1 + x).cumprod()
    yrs = len(x) / 365
    mon = x.groupby(x.index.to_period("M")).apply(lambda r: (1 + r).prod() - 1)
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    longest = int(under.groupby((under == 0).cumsum()).sum().max())
    return dict(cagr_pct=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1), max_dd_pct=round(float(dd.min() * 100), 1),
                worst_day_pct=round(float(x.min() * 100), 1), worst_month_pct=round(float(mon.min() * 100), 1),
                losing_months=round(float((mon < 0).mean()), 2), longest_underwater_days=longest,
                sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(M.index).fillna(0.0)
    parts = []
    for s in ca.REF:
        f = lab.fr[s]
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        w = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    T = pd.concat(parts, axis=1).fillna(0).sum(axis=1).reindex(M.index).fillna(0.0)
    X = pd.DataFrame(dict(CROWD=M, K2C4=K, TREND=T))
    sel = X[X.index < s20.SEL1]
    res = dict(schema_version="risk_scaling_v1", status="DESCRIPTIVE", portfolios={})
    for name, combo in (("CROWD+K2C4", ("CROWD", "K2C4")), ("CROWD+K2C4+TREND", ("CROWD", "K2C4", "TREND"))):
        w = {k: 1 / sel[k].std() for k in combo}
        tot = sum(w.values())
        base = sum(X[k] * w[k] / tot for k in combo)
        base_vol = float(base[base.index < s20.SEL1].std() * math.sqrt(365))
        bsel = base[base.index < s20.SEL1]
        kelly = float(bsel.mean() / bsel.var()) * base_vol  # Kelly scale expressed as annual vol target
        rows = {}
        for tv in (0.10, 0.15, 0.20, 0.30, 0.40, 0.60):
            x = base * (tv / base_vol)
            rows[f"vol{int(tv * 100)}"] = dict(scale_vs_current=round(tv / base_vol, 2), all=stats(x), selection=stats(x[x.index < s20.SEL1]),
                                               last11m=stats(x[x.index >= s20.SEL1]))
        res["portfolios"][name] = dict(current_annual_vol_pct=round(base_vol * 100, 1), kelly_vol_pct=round(kelly * 100, 1), scales=rows,
                                       weights={k: round(w[k] / tot, 3) for k in combo})
        print(f"\n== {name}: current annual vol {base_vol*100:.1f}% | Kelly-optimal vol ~{kelly*100:.0f}% (half Kelly ~{kelly*50:.0f}%)", flush=True)
        for k, r in rows.items():
            a, l = r["all"], r["last11m"]
            print(f"  {k:6s} (x{r['scale_vs_current']:.2f}) CAGR {a['cagr_pct']:6.1f}% | maxDD {a['max_dd_pct']:6.1f}% | worst day {a['worst_day_pct']:5.1f}% | "
                  f"worst month {a['worst_month_pct']:6.1f}% | losing months {a['losing_months']} | longest underwater {a['longest_underwater_days']}d | "
                  f"last 11m {l['cagr_pct']:.1f}%/yr, DD {l['max_dd_pct']}%", flush=True)
    (out / "risk_scaling.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
