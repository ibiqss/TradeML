"""Layered playbooks K1..K8: context -> setup -> trigger -> confirmation -> structural stop -> timed exit.

Rules fixed in analysis/strategy_factory/ideas/playbooks_20261012/HYPOTHESES.md (commit 4334df38) before this tool
was run. Features come from tools/combo_context_study.py (known-time hourly grid). Exploration only, not evidence.

Usage: python tools/playbook_study.py OUT_DIR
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
import combo_context_study as cc  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
H2_START = pd.Timestamp("2024-07-01", tz="UTC")
COST = 0.002
NORMAL = __import__("statistics").NormalDist()


def arrays(f):
    a = {k: f[k].to_numpy(dtype=float) for k in f.columns if f[k].dtype.kind in "fi"}
    h, l = f["high"], f["low"]
    a["p4h"], a["p4l"] = h.rolling(4).max().shift(1).to_numpy(), l.rolling(4).min().shift(1).to_numpy()
    a["p24h"] = h.rolling(24).max().shift(1).to_numpy()
    a["low24"], a["high24"] = l.rolling(24).min().to_numpy(), h.rolling(24).max().to_numpy()
    a["hi20p"], a["lo20p"] = h.rolling(480).max().shift(1).to_numpy(), l.rolling(480).min().shift(1).to_numpy()
    return a


def playbooks(a, symbol):
    c, t = a["close"], a["taker_buy_4h"]
    with np.errstate(invalid="ignore"):
        k = {
            "K1_trend_flush_reclaim": dict(side=1, H=72, W=12, same_bar=False,
                setup=(a["tsmom"] >= .5) & (a["ret_24h_z"] <= -1) & (a["oi_24h_z"] <= -.5) & (a["funding_z"] <= 0),
                trig=lambda i, j: c[j] > a["p4h"][j], conf=t > .5, stop=lambda i, j: a["low24"][j]),
            "K2_downtrend_relief_fade": dict(side=-1, H=72, W=12, same_bar=False,
                setup=(a["tsmom"] <= -.5) & (a["ret_72h_z"] >= 1) & (a["oi_72h_z"] >= .5) & (a["funding_z"] >= 0),
                trig=lambda i, j: c[j] < a["p4l"][j], conf=(t < .5) & (a["cb_premium_z"] <= 0), stop=lambda i, j: a["high24"][j]),
            "K3_highvol_capitulation_reversal": dict(side=1, H=72, W=12, same_bar=False,
                setup=(a["tsmom"] <= 0) & (a["rv7_rv90"] >= 1.25) & (a["ret_24h_z"] <= -2) & (a["oi_24h_z"] <= -1.5) & (a["funding_z"] <= 0),
                trig=lambda i, j: c[j] > a["p4h"][j], conf=t > a["taker_buy_4h_med30"], stop=lambda i, j: a["low24"][j]),
            "K4_spot_led_breakout": dict(side=1, H=72, W=0, same_bar=True,
                setup=(a["tsmom"] >= .5) & (a["dist_hi20"] >= -1),
                trig=lambda i, j: c[j] > a["hi20p"][j], conf=(a["cb_premium_z"] >= .5) & (a["funding_z"] <= 1) & (a["oi_24h"] > 0),
                stop=lambda i, j: a["low24"][j]),
            "K5_leveraged_fakeout_short": dict(side=-1, H=48, W=8, same_bar=False,
                setup=(a["tsmom"] <= .25) & (c > a["hi20p"]),
                trig=lambda i, j: c[j] < a["hi20p"][i], conf=((a["funding_z"] >= .5) | (a["premium_z"] >= 1)) & (t < .5),
                stop=lambda i, j: np.nanmax(a["high"][i:j + 1])),
            "K6_fake_breakdown_long": dict(side=1, H=48, W=8, same_bar=False,
                setup=(a["tsmom"] >= -.25) & (c < a["lo20p"]),
                trig=lambda i, j: c[j] > a["lo20p"][i], conf=((a["funding_z"] <= -.5) | (a["premium_z"] <= -1)) & (t > .5),
                stop=lambda i, j: np.nanmin(a["low"][i:j + 1])),
            "K8_short_squeeze_ignition": dict(side=1, H=48, W=24, same_bar=False,
                setup=(a["tsmom"] >= 0) & (a["funding_z"] <= -1) & (a["global_ls_z"] <= -1),
                trig=lambda i, j: c[j] > a["p24h"][j], conf=(a["oi_4h"] < 0) & (t > .55), stop=lambda i, j: a["low24"][j]),
        }
        if symbol != "BTC":
            k["K7_btc_led_alt_catchup"] = dict(side=1, H=24, W=8, same_bar=False,
                setup=(a["btc_tsmom"] >= .5) & (a["btc_ret_24h_z"] >= 1.5) & (a["ret_24h"] - a["btc_ret_24h"] <= -0.01),
                trig=lambda i, j: c[j] > a["p4h"][j], conf=(t > .5) & (a["oi_4h"] > 0), stop=lambda i, j: a["low24"][j])
    return k


def simulate(a, index, pb, delay=0):
    side, H, W = pb["side"], pb["H"], pb["W"]
    o, h, l, c, fund = a["open"], a["high"], a["low"], a["close"], a["fund_hourly"]
    setup, conf = np.nan_to_num(pb["setup"]).astype(bool), np.nan_to_num(pb["conf"]).astype(bool)
    n, first, trades, free = len(c), int(np.searchsorted(index, START)), [], 0
    for i in np.flatnonzero(setup):
        if i < first or i < free:
            continue
        window = range(i, i + 1) if pb["same_bar"] else range(i + 1, min(i + W + 1, n))
        j = next((j for j in window if j >= free and conf[j] and bool(pb["trig"](i, j))), None)
        if j is None:
            continue
        e = j + delay
        stop = float(pb["stop"](i, j))
        if e + H >= n or not (np.isfinite(stop) and np.isfinite(c[e])):
            continue
        entry = c[e]
        exit_price, k, reason = None, e, "TIME"
        if (side == 1 and entry <= stop) or (side == -1 and entry >= stop):
            exit_price, reason = entry, "STOP_AT_ENTRY"
        else:
            for k in range(e + 1, e + H + 1):
                if side == 1 and l[k] <= stop:
                    exit_price, reason = min(o[k], stop), "STOP"
                    break
                if side == -1 and h[k] >= stop:
                    exit_price, reason = max(o[k], stop), "STOP"
                    break
            else:
                k, exit_price = e + H, c[e + H]
        paid = float(np.nansum(fund[e + 1:k + 1]))
        net = side * (exit_price / entry - 1) - COST - side * paid
        trades.append(dict(t=index[e], net=float(net), hours=int(k - e), reason=reason, stop_dist=float(abs(entry / stop - 1))))
        free = k + 1
    return trades


def clustered_t(v, days):
    v = np.asarray(v, dtype=float)
    if len(v) < 3:
        return None
    r = pd.Series(v - v.mean(), index=days).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(v) ** 2 * len(r) / (len(r) - 1) if len(r) > 2 else 0.0
    return float(v.mean() / math.sqrt(var)) if var > 0 else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    btc_z = frames["BTC"]["ret_24h_z"]
    runs, delayed = {}, {}
    for s in cc.SYMBOLS:
        f = frames[s]
        f["btc_ret_24h_z"] = btc_z
        a = arrays(f)
        for name, pb in playbooks(a, s).items():
            for tr in simulate(a, f.index, pb):
                runs.setdefault(name, []).append(dict(tr, symbol=s))
            for tr in simulate(a, f.index, pb, delay=4):
                delayed.setdefault(name, []).append(tr)
        print(s, "done", flush=True)
    rows = []
    for name in sorted(set(runs) | set(delayed)):
        ev = runs.get(name, [])
        row = dict(playbook=name, trades=len(ev))
        if ev:
            net = np.array([e["net"] for e in ev])
            days = pd.DatetimeIndex([e["t"] for e in ev]).floor("D")
            h2 = np.array([e["t"] >= H2_START for e in ev])
            t = clustered_t(net, days)
            wins, losses = net[net > 0].sum(), -net[net < 0].sum()
            dnet = np.array([e["net"] for e in delayed.get(name, [])])
            row.update(net_bps=round(float(net.mean() * 1e4), 1), median_bps=round(float(np.median(net) * 1e4), 1), t=None if t is None else round(t, 2),
                       p=None if t is None else float(2 * (1 - NORMAL.cdf(abs(t)))), win_rate=round(float((net > 0).mean()), 3),
                       pf=round(float(wins / losses), 2) if losses > 0 else None, stop_share=round(float(np.mean([e["reason"] != "TIME" for e in ev])), 3),
                       mean_stop_dist_pct=round(float(np.mean([e["stop_dist"] for e in ev]) * 100), 2), mean_hours=round(float(np.mean([e["hours"] for e in ev])), 1),
                       H1=dict(trades=int((~h2).sum()), net_bps=round(float(net[~h2].mean() * 1e4), 1) if (~h2).any() else None),
                       H2=dict(trades=int(h2.sum()), net_bps=round(float(net[h2].mean() * 1e4), 1) if h2.any() else None),
                       delayed4h_net_bps=round(float(dnet.mean() * 1e4), 1) if len(dnet) else None,
                       by_symbol={s: int(sum(e["symbol"] == s for e in ev)) for s in cc.SYMBOLS},
                       by_year={str(y): round(float(g.mean() * 1e4), 1) for y, g in pd.Series(net, index=days).groupby(days.year)})
        rows.append(row)
    tested = {r["playbook"]: r["p"] for r in rows if r.get("p") is not None}
    q = adjusted_pvalues(tested, method="BH") if tested else {}
    for r in rows:
        r["q_bh"] = round(float(q[r["playbook"]]), 4) if r["playbook"] in q else None
        r["passed"] = bool(r["q_bh"] is not None and r["q_bh"] <= .10 and r["t"] > 0
                           and all(r[h]["trades"] >= 15 and (r[h]["net_bps"] or 0) > 0 for h in ("H1", "H2"))
                           and r["delayed4h_net_bps"] is not None and r["delayed4h_net_bps"] < r["net_bps"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "playbooks.json").write_text(json.dumps(dict(schema_version="playbook_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                                                         hypotheses_commit="4334df38", rows=rows), indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "p"}), flush=True)


if __name__ == "__main__":
    main()
