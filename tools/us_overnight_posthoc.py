"""POST-HOC checks of the accepted OVERNIGHT family (after PLAN_us_screen.md results): cost sensitivity (0 / 0.5 / 1 / 2 / 3 bps per side),
per asset (SPY, QQQ, IWM), yearly excess return, intraday counterpart, and the cost of a minimum commission at small capital.
Usage: python tools/us_overnight_posthoc.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import us_edge_screen as us  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    spy = us.yahoo("SPY")
    cal = spy.index[spy.index >= pd.Timestamp("1999-01-01")]
    irx = us.yahoo("IDX_IRX")["close"].reindex(cal).ffill() / 100 / 252
    res = dict(schema_version="us_overnight_posthoc_v1", status="POST_HOC", assets={})
    for s in ("SPY", "QQQ", "IWM"):
        p = us.yahoo(s).reindex(cal)
        night = p["open"].shift(-1) / p["close"] - 1
        day = p["close"] / p["open"] - 1
        row = {}
        for bps in (0, 0.5, 1, 2, 3):
            x = (night - 2 * bps / 1e4 - irx.shift(-1).fillna(0.0)).dropna()
            for name, a, b in (("sel", us.SEL0, us.SEL1), ("test", us.SEL1, us.TEST1)):
                y = x[(x.index >= a) & (x.index < b)]
                row[f"{name}|{bps}bps"] = dict(ann_pct=round(float(y.mean() * 252 * 100), 2), sharpe=round(float(y.mean() / y.std() * math.sqrt(252)), 2))
        x1 = (night - 2 / 1e4 - irx.shift(-1).fillna(0.0)).dropna()
        row["yearly_ann_pct_1bps"] = {str(y): round(float(x1[x1.index.year == y].mean() * 252 * 100), 1) for y in range(2000, 2027)}
        row["intraday_ann_pct_gross"] = {str(y): round(float(day[day.index.year == y].mean() * 252 * 100), 1) for y in range(2016, 2027)}
        res["assets"][s] = row
        print(s, "test ann% by cost/side:", {k.split("|")[1]: v["ann_pct"] for k, v in row.items() if k.startswith("test|")},
              "| sel:", {k.split("|")[1]: v["ann_pct"] for k, v in row.items() if k.startswith("sel|")}, flush=True)
        print("   yearly (1bps):", row["yearly_ann_pct_1bps"], flush=True)
    # minimum commission drag: e.g. 0.35 USD per order, two orders per day
    res["min_commission_drag_ann_pct"] = {f"{cap}$": round(2 * 0.35 / cap * 252 * 100, 1) for cap in (300, 1000, 5000, 25000)}
    print("min commission 0.35$/order drag (annual % of capital):", res["min_commission_drag_ann_pct"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "us_overnight_posthoc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
