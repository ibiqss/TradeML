"""CROWD-F1 decision time and more frequent analysis (plan analysis/reports/small_capital_20261109/PLAN_f1_timing.md).
Usage: python tools/crowd_f1_timing.py OUT_DIR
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
import crowd_scan_window as sw  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402
from small_capital import real_w  # noqa: E402

TH = 0.75
EQUITY = 200.0
WINDOWS = dict(SCAN_ALL=set(range(24)), SCAN_4H={0, 4, 8, 12, 16, 20}, SCAN_15_00={15, 16, 17, 18, 19, 20, 21, 22, 23, 0})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    grid, days = lab.grid, lab.days
    W = {s: pd.Series(cn.crowd_w(cn.glob_ratio(s, grid), cv.regime(lab.fr[s]), 90, 24, TH), index=grid) for s in ca.REF}
    hours = grid.hour.to_numpy()
    years = (sr.END - sr.START).days / 365

    def book(ev):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], ev[s], pd.Series(1 / 3, index=ev[s].index), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    def fixed(hh):
        t = days + pd.Timedelta(hours=hh)
        return {s: W[s].reindex(t).fillna(0.0) for s in ca.REF}

    def scanned(names):
        ev, ch = {}, []
        win = {h: h in names for h in range(24)}
        for s in ca.REF:
            pos = sw.scan(W[s].fillna(0.0), hours, win)
            ev[s] = pos[pos.diff().fillna(pos) != 0]
            ch.append(len(ev[s][(ev[s].index >= sr.START) & (ev[s].index < sr.END)]) / years)
        return ev, round(float(np.mean(ch)), 1)

    def stats(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(rc.sharpe(x), 2), selection=round(rc.sharpe(x[x.index < rc.SEL1]), 2), test=round(rc.sharpe(x[x.index >= rc.SEL1]), 2),
                    annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1))

    base = book(fixed(0))
    sel = base.index < rc.SEL1
    ref = rc.crowd(TH, "REAL_USDT_BNB")
    both = pd.concat([base, ref], axis=1).dropna()
    res = dict(schema_version="crowd_f1_timing_v1", sanity_fixed00_max_abs_diff=float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max()), hours={}, variants={})
    print("sanity max diff vs research_core.crowd", res["sanity_fixed00_max_abs_diff"], flush=True)

    def add(name, x, **extra):
        y = x.reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), y.to_numpy())
        res["variants"][name] = dict(**stats(y), vs_fixed00=dict(**g, selection=round(rc.sharpe(y[sel]) - rc.sharpe(base[sel]), 3), test=round(rc.sharpe(y[~sel]) - rc.sharpe(base[~sel]), 3)), **extra)
        print(name, res["variants"][name], flush=True)

    for hh in range(24):
        res["hours"][f"{hh:02d}"] = stats(book(fixed(hh)).reindex(base.index).fillna(0.0))
    print("hours", {h: (v["selection"], v["test"]) for h, v in res["hours"].items()}, flush=True)
    res["variants"]["FIXED_00"] = stats(base)
    print("FIXED_00", res["variants"]["FIXED_00"], flush=True)
    for name, win in WINDOWS.items():
        ev, ch = scanned(win)
        add(name, book(ev), changes_per_coin_year=ch)
    for name, hs in (("TRANCHE_00_08_16", (0, 8, 16)), ("TRANCHE_16_20_00", (16, 20, 0))):
        add(name, pd.concat([book(fixed(h)).reindex(base.index).fillna(0.0) for h in hs], axis=1).mean(axis=1))
    lot = lambda ev: {s: real_w(ev[s], s, EQUITY) for s in ca.REF}
    base200 = book(lot(fixed(0)))
    res["variants"]["FIXED_00_200USD"] = stats(base200)
    print("FIXED_00_200USD", res["variants"]["FIXED_00_200USD"], flush=True)
    for name, win in WINDOWS.items():
        ev, ch = scanned(win)
        x = book(lot(ev)).reindex(base200.index).fillna(0.0)
        g = paired_gain(base200.to_numpy(), x.to_numpy())
        res["variants"][name + "_200USD"] = dict(**stats(x), vs_fixed00_200usd=dict(**g, selection=round(rc.sharpe(x[sel]) - rc.sharpe(base200[sel]), 3), test=round(rc.sharpe(x[~sel]) - rc.sharpe(base200[~sel]), 3)))
        print(name + "_200USD", res["variants"][name + "_200USD"], flush=True)
    (out / "crowd_f1_timing.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
