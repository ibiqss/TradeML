"""Sensitivity of CROWD to the holding period around 24h: H = 21..33 hours (decision at 00:00 UTC, each decision held H hours, overlapping
positions stack when H > 24), maker model at every position change, risk-matched to M. Descriptive plateau check, not a selection.
--gross: zero trading cost (timing effect only).
Usage: python tools/crowd_hold_grid.py OUT_DIR [--gross] [--hours=8,12,16]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import options_edge as oe  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    gross = "--gross" in sys.argv
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    res = dict(schema_version="crowd_hold_grid_v1", status="SENSITIVITY_NOT_SELECTION", rows={})
    hours = next((list(map(int, a.split("=", 1)[1].split(","))) for a in sys.argv if a.startswith("--hours=")), list(range(21, 34)))
    for Hh in hours:
        parts = []
        for s in ca.REF:
            w = lab.w[s]
            if Hh <= 24:
                ev = pd.concat([w, pd.Series(0.0, index=days + pd.Timedelta(hours=Hh))]) if Hh < 24 else w
            else:  # at t: today's + yesterday's position; at t + (H-24): yesterday's expires
                ev = pd.concat([w + w.shift(1).fillna(0.0), pd.Series(w.to_numpy(), index=days + pd.Timedelta(hours=Hh - 24))])
            ev = ev[~ev.index.duplicated(keep="last")].sort_index()
            if gross:  # zero trading cost: separates the timing effect from the cost of extra position changes
                ce.TAKER = 0.0
                n, _, _ = ce.coin_book(lab.fr[s], ev, pd.Series(1 / 3, index=ev.index), "taker", None)
            else:
                n, _, _ = ce.coin_book(lab.fr[s], ev, pd.Series(1 / 3, index=ev.index), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())  # risk-matched to M (net) also in the gross run
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        r = dict(**p, halves=[round(oe.sh(sel[sel.index < oe.HALF]), 2), round(oe.sh(sel[sel.index >= oe.HALF]), 2)],
                 yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        res["rows"][f"H{Hh}"] = r
        print(f"H{Hh:2d} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} | {r['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / (("crowd_hold_grid_gross" if gross else "crowd_hold_grid") + ("_short" if hours[0] < 21 else "") + ".json")).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
