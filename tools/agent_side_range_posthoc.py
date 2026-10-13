"""POST-HOC diagnostics (after test results were seen) for agent_side_range_20261013: does ER14 < 0.25 persist?

Usage: python tools/agent_side_range_posthoc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

frames, _ = cc.build()
rows = []
for s in cc.SYMBOLS:
    c = frames[s]["close"]
    d = c[c.index.hour == 0]
    er = (d - d.shift(14)).abs() / d.diff().abs().rolling(14).sum()
    fwd_er = er.shift(-14)  # ER over the NEXT 14 days
    fwd_absret = (d.shift(-1) / d - 1).abs()
    df = pd.DataFrame(dict(side=er < 0.25, fwd_er=fwd_er, fwd_side=fwd_er < 0.25, absret=fwd_absret)).dropna()
    df = df[df.index >= pd.Timestamp("2022-03-01", tz="UTC")]
    for k, g in df.groupby("side"):
        rows.append(dict(coin=s, sideways_now=k, n=len(g), mean_fwd_er14=round(g.fwd_er.mean(), 3), p_fwd_sideways=round(g.fwd_side.mean(), 3),
                         mean_next_day_absret_pct=round(g.absret.mean() * 100, 2)))
print(pd.DataFrame(rows).to_string())
