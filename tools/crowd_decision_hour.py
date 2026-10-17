"""Sensitivity of CROWD to the decision hour: the same rule decided at hour h (0..23 UTC) and held 24h, net (maker) and gross, risk-matched
to the 00:00 book. Descriptive (sensitivity, not a selection: picking the best of 24 hours would overfit).
Usage: python tools/crowd_decision_hour.py OUT_DIR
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
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid, days = lab.grid, lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    W = {s: pd.Series(cn.crowd_w(cn.glob_ratio(s, grid), cv.regime(lab.fr[s]), 90, 24, 0.5), index=grid) for s in ca.REF}
    res = dict(schema_version="crowd_decision_hour_v1", status="SENSITIVITY_NOT_SELECTION", rows={})
    for h in range(24):
        t = days + pd.Timedelta(hours=h)
        row = {}
        for mode in ("net", "gross"):
            parts = []
            for s in ca.REF:
                w = W[s].reindex(t)
                if mode == "gross":
                    ce.TAKER = 0.0
                    n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=t), "taker", None)
                else:
                    n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=t), "maker", lab.wins.get(s))
                parts.append(s20.win(n, sr.START, sr.END))
            x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
            x = x * (msel.std() / x[x.index < s20.SEL1].std())
            p = s20.periods(x)
            row[mode] = dict(sel=p["selection"]["sharpe"], m11=p["test"]["sharpe"], dd=p["selection"]["max_dd_pct"],
                             yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        res["rows"][f"{h:02d}:00"] = row
        print(f"{h:02d}:00 UTC | net sel {row['net']['sel']} 11m {row['net']['m11']} | gross sel {row['gross']['sel']} 11m {row['gross']['m11']} | net yearly {row['net']['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_decision_hour.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
