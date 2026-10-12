"""Does K2 + C4 improve the trend-long book? Daily mark-to-market combination (descriptive, no new signals).

Trend sleeve: tools/portfolio_sleeves_study.trend_long (vol-targeted long-only TSMOM, 15% per coin, 3 coins equal).
Overlay: K2 (SHORT, 168h) and C4 (two-sided, 72h) entries from tools/exit_policy_study.entries, structural stop
(24h extreme at entry), each trade at notional fraction F of equity, 20 bps round trip, actual funding, marked to the
hourly close and summed per UTC day. Overlay sizes F in {0.25, 0.5, 1.0} are shown, not optimised. One open overlay position per coin across K2 and C4.
Exploration only, not evidence.

Usage: python tools/trend_k2c4_portfolio.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import exit_policy_study as ep  # noqa: E402
import portfolio_sleeves_study as pss  # noqa: E402
import regime_matrix_study as rm  # noqa: E402

HOLD = {"K2": 168, "C4": 72}
WINDOW = ("2022-03-01", "2026-10-11")


def trade_path(a, e, side, H):
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    entry, stop = c[e], (a["low24"][e] if side > 0 else a["high24"][e])
    k, price = min(e + H, len(c) - 1), None
    for kk in range(e + 1, k + 1):
        if side > 0 and l[kk] <= stop:
            k, price = kk, min(o[kk], stop)
            break
        if side < 0 and h[kk] >= stop:
            k, price = kk, max(o[kk], stop)
            break
    if price is None:
        price = c[k]
    value = np.array([side * (c[j] / entry - 1) for j in range(e, k)] + [side * (price / entry - 1)])
    pnl = np.diff(value, prepend=0.0) - side * np.nan_to_num(a["fund_hourly"][e:k + 1]) * (np.arange(k - e + 1) > 0)
    pnl[0] -= 0.001
    pnl[-1] -= 0.001
    return pd.Series(pnl, index=a["_index"][e:k + 1])


def stats(x):
    x = x[(x.index >= pd.Timestamp(WINDOW[0], tz="UTC")) & (x.index < pd.Timestamp(WINDOW[1], tz="UTC"))]
    eq = (1 + x).cumprod()
    return dict(annual_pct=round(float(x.mean() * 365 * 100), 2), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2) if x.std() > 0 else 0.0,
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    perp, spot, funding, index = rm.load()
    trend = pd.concat([pss.trend_long(perp[s], funding[s], pd.Series(True, index=index)) for s in rm.SYMBOLS], axis=1).mean(axis=1)
    ents = ep.entries()
    hourly, busy, skipped = [], {}, 0
    # one open overlay position per coin across K2 and C4 (as the engine's one-position-per-symbol rule)
    for t, name, s, a, e, side in sorted((t, name, s, a, e, side) for name, items in ents.items() for s, a, e, side, t in items):
        if s in busy and t <= busy[s]:
            skipped += 1
            continue
        path = trade_path(a, e, side, HOLD[name])
        busy[s] = path.index[-1]
        hourly.append(path)
    print("overlay trades", len(hourly), "skipped (coin busy)", skipped, flush=True)
    overlay_unit = pd.concat(hourly).groupby(level=0).sum()
    overlay_unit = overlay_unit.groupby(overlay_unit.index.floor("D")).sum().reindex(trend.index).fillna(0.0)
    res = dict(trend_alone=stats(trend))
    for F in (0.25, 0.5, 1.0):
        res[f"k2c4_alone_F{F}"] = stats(F * overlay_unit)
        res[f"trend_plus_k2c4_F{F}"] = stats(trend + F * overlay_unit)
    sel = (trend.index >= pd.Timestamp(WINDOW[0], tz="UTC"))
    corr_d = float(trend[sel].corr(overlay_unit[sel]))
    corr_m = float(trend[sel].resample("ME").sum().corr(overlay_unit[sel].resample("ME").sum()))
    res["correlation"] = dict(daily=round(corr_d, 3), monthly=round(corr_m, 3))
    exposure = float((overlay_unit[sel] != 0).mean())
    res["overlay_days_with_pnl_share"] = round(exposure, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trend_k2c4.json").write_text(json.dumps(dict(status="EXPLORATION_ONLY_NOT_EVIDENCE", window=WINDOW, results=res), indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
