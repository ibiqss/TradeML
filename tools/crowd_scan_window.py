"""POST-HOC (designed after the decision-hour sensitivity): CROWD that scans hourly inside a window and enters as soon as the rule fires.

Rule per coin, every hour h of the window: target = CROWD_MA200 weight at h (same z24 / threshold / SMA200 rule). Flat -> take the target.
In a position -> keep it until it has been held >= 24h; after that, the first window hour sets the position to the target (keep, close or flip).
Outside the window the position is kept. Variants: SCAN_15_00 (15:00..00:00 UTC), SCAN_ALL (every hour), FIXED_00 (reference = M),
TRANCHE_16_20_00 (three 1/3 books deciding at 16, 20, 00 UTC). Maker model at every change; risk-matched to M.
Usage: python tools/crowd_scan_window.py OUT_DIR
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
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402


def scan(target, hours, window):
    tgt = target.to_numpy()
    hr = hours
    pos, out, since = 0.0, np.zeros(len(tgt)), 10**9
    for i in range(len(tgt)):
        since += 1
        if window[hr[i]]:
            t = tgt[i]
            if pos == 0.0 and t != 0.0:
                pos, since = t, 0
            elif pos != 0.0 and since >= 24 and t != pos:
                pos, since = t, 0
            elif pos != 0.0 and since >= 24:
                since = since  # keep, still valid
        out[i] = pos
    return pd.Series(out, index=target.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid, days = lab.grid, lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    W = {s: pd.Series(cn.crowd_w(cn.glob_ratio(s, grid), cv.regime(lab.fr[s]), 90, 24, 0.5), index=grid) for s in ca.REF}
    hours = grid.hour.to_numpy()

    def book_events(ev_by_coin):
        parts = []
        for s in ca.REF:
            ev = ev_by_coin[s]
            n, _, _ = ce.coin_book(lab.fr[s], ev, pd.Series(1 / 3, index=ev.index), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    def report(name, x, n_changes=None):
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        r = dict(**p, halves=[round(oe.sh(sel[sel.index < oe.HALF]), 2), round(oe.sh(sel[sel.index >= oe.HALF]), 2)],
                 yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)}, changes_per_coin_year=n_changes)
        print(f"{name:16s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
              f"| changes/coin/yr {n_changes} | {r['yearly']}", flush=True)
        return r

    res = dict(schema_version="crowd_scan_window_v1", status="POST_HOC", rows={})
    res["rows"]["FIXED_00"] = report("FIXED_00 (M)", M, None)
    years = (sr.END - sr.START).days / 365
    for name, win in (("SCAN_15_00", {h: (h >= 15 or h == 0) for h in range(24)}), ("SCAN_ALL", {h: True for h in range(24)})):
        ev, ch = {}, []
        for s in ca.REF:
            pos = scan(W[s], hours, win)
            changes = pos[pos.diff().fillna(pos) != 0]
            ev[s] = changes
            ch.append(len(changes[(changes.index >= sr.START) & (changes.index < sr.END)]) / years)
        res["rows"][name] = report(name, book_events(ev), round(float(np.mean(ch)), 1))
    parts = []
    for hh in (16, 20, 0):
        t = days + pd.Timedelta(hours=hh)
        parts.append(book_events({s: W[s].reindex(t) for s in ca.REF}))
    res["rows"]["TRANCHE_16_20_00"] = report("TRANCHE_16_20_00", pd.concat(parts, axis=1).fillna(0).mean(axis=1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_scan_window.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
