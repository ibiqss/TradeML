"""Agent flow 2026-10-13 POST-HOC diagnostics (written after test results were seen; not used for selection).

1. F6 (k=0.5, LS) component ablation, 2x cost, correlation with price-only TSMOM, circular-shift timing null on test.
2. Live large-trade flow read from analysis/input/server_market_20261012.sqlite3 (kind='flow_1h'), read-only.

Usage: python tools/agent_flow_posthoc.py FRAMES_PICKLE OUT_JSON
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_flow_bt as bt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def window(port, a, b):
    return port[(port.index >= bt.ts(a)) & (port.index < bt.ts(b))]


def tot(r):
    return round(float((1 + r).prod() - 1), 4)


def sharpe(r):
    d = (1 + r).groupby(r.index.normalize()).prod() - 1
    return round(float(d.mean() / d.std() * np.sqrt(365)), 2)


def with_S(data, drop=None):
    out = {}
    for s, d in data.items():
        d = d.copy()
        comps = {"cvd": (d["scvd72_z"] - d["pcvd72_z"]).clip(-3, 3) / 2, "cb": d["cb_premium_z"].clip(-3, 3),
                 "large": d["lg50_72_z"].clip(-3, 3), "etf": np.sign(d["etf_5d"]), "stable": np.sign(d["stable_30d"] - 0.005)}
        if drop:
            comps.pop(drop)
        c = pd.concat(comps, axis=1)
        need = 3 if not drop else 2
        d["S"] = c.mean(axis=1).where(c.notna().sum(axis=1) >= need)
        out[s] = d
    return out


def main():
    frames = pd.read_pickle(sys.argv[1])
    data = bt.prepare(frames)
    res = {}
    base, _, _, _ = bt.simulate("F6", (0.5, "LS"), data)
    ts_port, _, _, _ = bt.simulate("TSMOM", (), data)
    bh, _, _, _ = bt.simulate("BH", (), data)
    for w, (a, b) in bt.WINDOWS.items():
        res.setdefault("F6_base", {})[w] = (tot(window(base, a, b)), sharpe(window(base, a, b)))
    # ablation (min components 2 when one is dropped)
    for comp in ("cvd", "cb", "large", "etf", "stable"):
        p, _, _, _ = bt.simulate("F6", (0.5, "LS"), with_S(data, comp))
        res.setdefault("ablation_drop", {})[comp] = {w: (tot(window(p, a, b)), sharpe(window(p, a, b)))
                                                     for w, (a, b) in (("selection", bt.SEL), ("test_11m", bt.TEST), ("last_3m", bt.LAST3))}
    # 2x cost
    bt.COST = 0.002
    p2, _, _, _ = bt.simulate("F6", (0.5, "LS"), data)
    bt.COST = 0.001
    res["cost_20bps_side"] = {w: (tot(window(p2, a, b)), sharpe(window(p2, a, b))) for w, (a, b) in
                              (("selection", bt.SEL), ("test_11m", bt.TEST), ("last_3m", bt.LAST3))}
    # correlations (daily) in test
    def daily(r):
        return (1 + r).groupby(r.index.normalize()).prod() - 1
    t0, t1 = bt.TEST
    dd = pd.concat({"F6": daily(window(base, t0, t1)), "TSMOM": daily(window(ts_port, t0, t1)), "BH": daily(window(bh, t0, t1))}, axis=1)
    res["test_daily_corr"] = dd.corr().round(2).to_dict()
    # circular-shift null on test: shift each coin's F6 position path by a random offset (>= 30 days) within test
    rng = np.random.default_rng(20261013)
    tdata = {s: data[s][(data[s].index >= bt.ts(t0)) & (data[s].index < bt.ts(t1)) & data[s]["ret"].notna()] for s in bt.SYMS}
    pos = {s: pd.Series(bt.rule("F6", (0.5, "LS"), tdata[s]), index=tdata[s].index).fillna(0.0).to_numpy() for s in bt.SYMS}

    def run(pmap):
        legs = []
        for s in bt.SYMS:
            d, p = tdata[s], pmap[s]
            prev = np.r_[0.0, p[:-1]]
            legs.append(p * d["ret"].to_numpy() - p * d["fund"].to_numpy() - bt.COST * np.abs(p - prev))
        return float(np.prod(1 + np.mean(legs, axis=0)) - 1)
    obs = run(pos)
    n = len(next(iter(pos.values())))
    null = [run({s: np.roll(pos[s], rng.integers(180, n - 180)) for s in bt.SYMS}) for _ in range(1000)]
    res["test_null"] = dict(observed=round(obs, 4), null_median=round(float(np.median(null)), 4),
                            p_value=round(float((np.array(null) >= obs).mean()), 3))
    # live large-trade flow
    con = sqlite3.connect(f"file:{ROOT / 'analysis/input/server_market_20261012.sqlite3'}?mode=ro", uri=True)
    q = pd.read_sql("select symbol, event_time, payload from market_evidence where kind='flow_1h'", con)
    live = {}
    for sym, g in q.groupby("symbol"):
        s = sym.replace("USDT", "")
        p = pd.DataFrame([json.loads(x) for x in g["payload"]])
        p.index = pd.to_datetime(p["bar_close"], utc=True)
        p = p.sort_index()
        lg = p["agg_large_buy_quote_50k"] - p["agg_large_sell_quote_50k"]
        hist = frames[s]
        hist_lg72 = hist["lg50_72"].dropna()
        ref = hist_lg72[hist_lg72.index >= hist_lg72.index[-1] - pd.Timedelta(days=90)]
        out = {}
        for end in ("2026-10-11 00:00", str(p.index[-1])):
            e = pd.Timestamp(end, tz="UTC") if "+" not in end else pd.Timestamp(end)
            for n in (24, 72):
                w = p[(p.index > e - pd.Timedelta(hours=n)) & (p.index <= e)]
                ratio = float(lg.loc[w.index].sum() / w["agg_trade_quote_volume"].sum()) if len(w) else None
                small = float(((w["agg_delta_quote_volume"] - (w["agg_large_buy_quote_10k"] - w["agg_large_sell_quote_10k"])).sum()
                               / w["agg_trade_quote_volume"].sum())) if len(w) else None
                key = f"{e:%m-%d %H}h_{n}h"
                out[key] = dict(hours=len(w), lg50_ratio=round(ratio, 4) if ratio is not None else None,
                                small_ratio=round(small, 4) if small is not None else None)
        out["hist_lg50_72_ref_mean_sd_last90d"] = (round(float(ref.mean()), 4), round(float(ref.std()), 4))
        # overlap check vs historical
        ov = hist["lg50_24"].dropna()
        live[s] = out
    res["live_flow"] = live
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
