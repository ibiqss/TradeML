"""Descriptive robustness for the new-listing study (posthoc, not in the plan; does not change the verdict).

The pre-registered tool books each position as a daily-rebalanced constant weight (sum of daily simple returns). A real trade holds a fixed
quantity: the coin leg loses at most ~50 % at the stop (more only on gaps), and gains at most 100 %. This re-runs the same events, rule,
control draws and gate with fixed-quantity accounting: daily pnl = -(P_t - P_{t-1}) / P_entry + (B_t - B_{t-1}) / B_entry + funding x P_{t-1} / P_entry.
Writes analysis/reports/new_listing_20261122/raw/robust_fixed_qty.json. Usage: py tools/new_listing_fixedqty.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_listing_study as nl  # noqa: E402


def position_fixed(coin, btc, fc, fb, E, H, stop=nl.STOP):
    entry = coin["open"].get(E)
    if entry is None or not np.isfinite(entry) or E not in btc.index:
        return None
    b0 = btc.at[E, "open"]
    pc, pb, rows, how = entry, b0, {}, "time"
    for i in range(H):
        t = E + i * nl.DAY
        if t not in coin.index:
            how = "delist"
            break
        o, h, c = coin.at[t, "open"], coin.at[t, "high"], coin.at[t, "close"]
        cb = btc.at[t, "close"] if t in btc.index else pb
        lvl = entry * stop
        hit = (i > 0 and o >= lvl) or h >= lvl
        px = (o if (i > 0 and o >= lvl) else lvl) if hit else c
        rows[t] = -(px - pc) / entry + (cb - pb) / b0 + fc.get(t, 0.0) * pc / entry - fb.get(t, 0.0) * pb / b0
        pc, pb = px, cb
        if hit:
            how = "stop"
            break
    return dict(pnl=pd.Series(rows), how=how) if rows else None


def main():
    nl.position = position_fixed
    K, F = nl.load()
    ev = nl.listing_events(K)
    days = pd.date_range(nl.rc.SEL0, nl.rc.END - nl.DAY, freq="D")
    rng = np.random.default_rng(nl.SEED)
    from research_eval import Ctx
    ctx = Ctx()
    out, nets = {}, {}
    for name, (D, H) in nl.VARIANTS.items():
        rows, positions, skipped = nl.run_variant(K, F, ev, D, H, rng)
        net, _ = nl.book(positions, days)
        nets[name] = net
        r = pd.DataFrame(rows)
        c = r.dropna(subset=["control_bps"])
        diff = (c["net_bps"] - c["control_bps"]).to_numpy()
        e = ctx.evaluate_series(name + "_FIXQ", net, trades=len(rows))
        r["year"] = r["entry"].str[:4]
        out[name] = dict(events=len(rows), stats=nl.raw_stats(net), p=e["p"], periods=e["periods"], worst_bps=round(float(r["net_bps"].min()), 1),
                         best_bps=round(float(r["net_bps"].max()), 1), control=dict(mean_event_bps=round(float(c["net_bps"].mean()), 1),
                         mean_control_bps=round(float(c["control_bps"].mean()), 1), mean_diff_bps=round(float(diff.mean()), 1),
                         p_diff_le_0=nl.month_block_p(diff, c["entry"].str[:7].to_numpy())),
                         by_year=r.groupby("year").agg(n=("net_bps", "size"), mean_bps=("net_bps", "mean"), ctrl_bps=("control_bps", "mean")).round(1).to_dict("index"))
        print(name, json.dumps(out[name], default=str))
    (nl.OUT / "raw/robust_fixed_qty.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(nets).to_csv(nl.OUT / "raw/robust_fixed_qty_daily.csv")


if __name__ == "__main__":
    main()
