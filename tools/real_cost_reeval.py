"""CROWD / K2C4 / TREND_LONG and the paper portfolios re-measured under the real Binance fee table (read 2026-10-18).

Profiles (per side unless noted; fallback = taker fee + ~0.5 bps half-spread, the measured 60-min slippage of an unfilled limit is added on top as before):
  OLD            research defaults: maker 2.0, fallback 6.0, K2C4 round trip 20 bps
  REAL_USDT      maker 2.0, fallback 5.5, K2C4 round trip 11 bps (taker 5.0 + 0.5 each side)
  REAL_USDT_BNB  maker 1.8, fallback 5.0, K2C4 round trip 10 bps (fees paid in BNB, -10 %)
  USDC_PROMO_BNB maker 0.0, fallback 4.1, K2C4 round trip 8.2 bps (USDC-margined promotion; cost effect only, USDC prices / funding not used)
Defaults in the research modules are untouched (frozen results stay reproducible); constants are set per profile at call time.
Usage: python tools/real_cost_reeval.py OUT_DIR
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
import options_edge as oe  # noqa: E402

PROFILES = dict(OLD=(0.0002, 0.0006, 0.002), REAL_USDT=(0.0002, 0.00055, 0.0011), REAL_USDT_BNB=(0.00018, 0.0005, 0.001),
                USDC_PROMO_BNB=(0.0, 0.00041, 0.00082))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    days = lab.days
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    res = dict(schema_version="real_cost_reeval_v1", profiles={k: dict(maker=v[0], fallback=v[1], k2c4_round_trip=v[2]) for k, v in PROFILES.items()}, rows={})
    for name, (mk, fb, rt) in PROFILES.items():
        ce.MAKER, ce.FALLBACK, core.COST = mk, fb, rt
        M = lab.p3(1, 0, 0, 0)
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
        X = pd.DataFrame(dict(CROWD=M, K2C4=K, TREND_LONG=T))
        sel = X[X.index < s20.SEL1]
        msel = M[M.index < s20.SEL1]
        row = {k: s20.periods(X[k]) for k in X}
        row["K2C4_trades_per_year"] = round(len([t for t in tr if t["status"] != "PENDING"]) / ((sr.END - sr.START).days / 365), 1)
        for combo in (("CROWD", "K2C4"), ("CROWD", "K2C4", "TREND_LONG")):
            w = {k: 1 / sel[k].std() for k in combo}
            tot = sum(w.values())
            x = sum(X[k] * w[k] / tot for k in combo)
            x = x * (msel.std() / x[x.index < s20.SEL1].std())
            xs = x[x.index < s20.SEL1]
            row["+".join(combo)] = dict(**s20.periods(x), halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)])
        res["rows"][name] = row
        print(f"\n== {name}: maker {mk*1e4:.1f} / fallback {fb*1e4:.1f} bps, K2C4 round trip {rt*1e4:.1f} bps", flush=True)
        for k in ("CROWD", "K2C4", "TREND_LONG", "CROWD+K2C4", "CROWD+K2C4+TREND_LONG"):
            p = row[k]
            print(f"  {k:22s} sel {p['selection']['sharpe']:5.2f} ({p['selection']['total_pct']:6.1f}%) | 11m {p['test']['sharpe']:5.2f} ({p['test']['total_pct']:6.1f}%) "
                  f"| 3m {p['last3m'].get('total_pct')}% | DD sel {p['selection']['max_dd_pct']}", flush=True)
    (out / "real_cost_reeval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
