"""Entering while the crowd extreme is FORMING (descriptive, no rule selection): event = z24 crosses +-k0 (k0 = 0.25, 0.0) in the crowd's direction,
known at that hour without knowing whether it will reach the 0.5 trade threshold. Paths 0..+72h signed in the CONTRARIAN direction (our CROWD
side; the crowd-following trade is the negative of it), share of events that reach 0.5 within 24h, and the paths split by whether they do.
Also a tradable test of both directions: enter at the formation crossing, hold 24h, maker model, coin 1/3, no overlap (net Sharpe by period).
Usage: python tools/crowd_formation.py OUT_DIR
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid = lab.grid
    res = dict(schema_version="crowd_formation_v1", status="DESCRIPTIVE", levels={})
    for k0 in (0.25, 0.0):
        rows, P = [], []
        for s in ca.REF:
            f = lab.fr[s]
            z24 = f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy()
            lc = np.log(f["close"]).to_numpy()
            last = {1: -10**9, -1: -10**9}
            for i in range(25, len(grid) - 73):
                if grid[i] < sr.START or grid[i] >= sr.END:
                    continue
                for cs in (1, -1):
                    th = k0 * cs
                    cr = (z24[i] > th >= z24[i - 1]) if cs > 0 else (z24[i] < th <= z24[i - 1])
                    if not cr or i - last[cs] < 72:
                        continue
                    last[cs] = i
                    d = -cs  # contrarian (our CROWD) direction
                    path = d * (lc[i:i + 73] - lc[i])
                    reach = bool(np.nanmax(cs * z24[i:i + 25]) > 0.5)
                    prior = d * (lc[i] - lc[i - 24])
                    rows.append(dict(coin=s, t=grid[i], cs=cs, reach=reach, r24=path[24], r48=path[48], r72=path[72], prior24=prior))
                    P.append(path)
        ev = pd.DataFrame(rows)
        P = np.vstack(P)
        reach = ev["reach"].to_numpy()

        def bp(x):
            return round(float(np.nanmean(x) * 1e4), 1)
        lv = dict(events=len(ev), reach_share=round(float(reach.mean()), 2), prior24_contrarian_bps=bp(ev["prior24"]),
                  all={h: bp(P[:, h]) for h in (6, 12, 24, 48, 72)},
                  reached={h: bp(P[reach, h]) for h in (6, 12, 24, 48, 72)}, not_reached={h: bp(P[~reach, h]) for h in (6, 12, 24, 48, 72)})
        # tradable: enter at the formation crossing, hold 24h, both directions
        for name, sgn in (("contrarian_early", +1), ("with_crowd", -1)):
            parts = []
            for s in ca.REF:
                e = ev[ev["coin"] == s].sort_values("t")
                pts, busy = {}, None
                for r in e.itertuples():
                    if busy is not None and r.t < busy:
                        continue
                    pts[r.t] = sgn * (-r.cs)
                    pts[r.t + pd.Timedelta(hours=24)] = 0.0
                    busy = r.t + pd.Timedelta(hours=24)
                w = pd.Series(pts).sort_index()
                w = w[~w.index.duplicated(keep="first")]
                n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=w.index), "maker", lab.wins.get(s))
                parts.append(s20.win(n, sr.START, sr.END))
            x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
            p = s20.periods(x)
            lv[name] = dict(sel_sharpe=p["selection"].get("sharpe"), sel_total=p["selection"].get("total_pct"), m11_sharpe=p["test"].get("sharpe"),
                            m11_total=p["test"].get("total_pct"), yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        res["levels"][str(k0)] = lv
        print(f"k0={k0}: events {lv['events']} reach 0.5 in 24h {lv['reach_share']} | prior 24h move in contrarian dir {lv['prior24_contrarian_bps']} bps", flush=True)
        print("   contrarian-direction path, all:", lv["all"], "| reached:", lv["reached"], "| not reached:", lv["not_reached"], flush=True)
        for name in ("contrarian_early", "with_crowd"):
            print(f"   trade {name}: sel sh {lv[name]['sel_sharpe']} ({lv[name]['sel_total']}%) 11m sh {lv[name]['m11_sharpe']} ({lv[name]['m11_total']}%) {lv[name]['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_formation.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
