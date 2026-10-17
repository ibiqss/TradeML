"""POST-HOC robustness of the one accepted rule C3D_flow_N24|H1 (spot taker net buying while perp takers net sell -> long; mirror short;
24h window, 1-day hold). Labelled post-hoc (after PLAN_spot_whales_c3.md results): signal-day count per coin/year, per-event net,
concentration (top-5 events share, result without the best 5), per-coin books, threshold plateau (spot / perp |z| in {0.75, 1, 1.25}),
and the same rule from spot 1h klines (taker_buy_quote_volume) instead of aggTrades (what a live recorder could compute).
Usage: python tools/c3d_posthoc.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402
import spot_whales_c3 as sw  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    zs, zp, zk = {}, {}, {}
    for s in ca.REF:
        sp, _ = sw.hourly("microstructure_spot", s)
        fu, _ = sw.hourly("microstructure", s)
        zs[s] = sw.daily_feats(sp, days, 24)["flow"]
        zp[s] = sw.daily_feats(fu, days, 24)["flow"]
        k = pd.read_parquet(sw.SNAP / f"spot_historical/{s}USDT_1h.parquet")
        k.index = pd.to_datetime(k["timestamp"], utc=True) + pd.Timedelta(hours=1)
        k = k[~k.index.duplicated(keep="last")].sort_index()
        qv = k["quote_volume"].astype(float)
        tb = k["taker_buy_quote_volume"].astype(float) if "taker_buy_quote_volume" in k else k["taker_buy_volume"].astype(float) * k["close"].astype(float)
        g = pd.DataFrame(dict(q=qv, b=tb)).reindex(pd.date_range(days[0] - pd.Timedelta(days=4), days[-1], freq="h", tz="UTC"))
        flow = (2 * g["b"] - g["q"]).rolling(24, min_periods=22).sum() / g["q"].rolling(24, min_periods=22).sum()
        zk[s] = oe.z90(flow.reindex(days))

    def sig(a, b, ts=1.0, tp=1.0):
        d = np.sign(a)
        return d.where((a * d >= ts) & (b * d <= -tp), 0.0).fillna(0.0)

    def coin_net(s, w):
        return s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END)

    res = dict(schema_version="c3d_posthoc_v1", status="POST_HOC", per_coin={}, plateau={}, klines_version={})
    books, events = [], []
    for s in ca.REF:
        w = sig(zs[s], zp[s])
        n = coin_net(s, w)
        books.append(n)
        act = w[w != 0]
        ev = n.reindex(act.index).dropna()
        events.append(ev)
        res["per_coin"][s] = dict(signal_days=int((w != 0).sum()), longs=int((w > 0).sum()), shorts=int((w < 0).sum()),
                                  by_year={str(y): int(((w != 0) & (w.index.year == y)).sum()) for y in range(2022, 2027)},
                                  mean_event_net_bps=round(float(ev.mean() * 1e4), 1), hit=round(float((ev > 0).mean()), 2), **s20.periods(n))
        print(s, {k: v for k, v in res["per_coin"][s].items() if k in ("signal_days", "longs", "shorts", "by_year", "mean_event_net_bps", "hit")},
              "| sel sh", res["per_coin"][s]["selection"].get("sharpe"), "11m", res["per_coin"][s]["test"].get("sharpe"), flush=True)
    ev = pd.concat(events)
    port = pd.concat(books, axis=1).fillna(0).mean(axis=1)
    top = ev.sort_values(ascending=False)
    res["events"] = dict(n=int(len(ev)), mean_net_bps=round(float(ev.mean() * 1e4), 1), median_net_bps=round(float(ev.median() * 1e4), 1),
                         hit=round(float((ev > 0).mean()), 2), top5_share_of_total=round(float(top.head(5).sum() / ev.sum()), 2) if ev.sum() > 0 else None,
                         total_without_best5_pct=round(float(top.iloc[5:].sum() / 3 * 100), 1), total_pct_simple=round(float(ev.sum() / 3 * 100), 1))
    print("events", res["events"], flush=True)
    for ts, tp in itertools.product((0.75, 1.0, 1.25), (0.75, 1.0, 1.25)):
        x = pd.concat([coin_net(s, sig(zs[s], zp[s], ts, tp)) for s in ca.REF], axis=1).fillna(0).mean(axis=1)
        sel = x[x.index < s20.SEL1]
        res["plateau"][f"spot{ts}|perp{tp}"] = dict(sel=round(oe.sh(sel), 2), h1=round(oe.sh(sel[sel.index < oe.HALF]), 2), h2=round(oe.sh(sel[sel.index >= oe.HALF]), 2),
                                                    m11=round(oe.sh(x[x.index >= s20.SEL1]), 2), active=round(float(np.mean([(sig(zs[s], zp[s], ts, tp) != 0).mean() for s in ca.REF])), 3))
    print("plateau", res["plateau"], flush=True)
    x = pd.concat([coin_net(s, sig(zk[s], zp[s])) for s in ca.REF], axis=1).fillna(0).mean(axis=1)
    agree = float(np.mean([((sig(zk[s], zp[s]) != 0) == (sig(zs[s], zp[s]) != 0)).mean() for s in ca.REF]))
    corr_flow = {s: round(float(zk[s].corr(zs[s])), 3) for s in ca.REF}
    res["klines_version"] = dict(**s20.periods(x), day_agreement=round(agree, 4), z_corr_klines_vs_aggtrades=corr_flow)
    print("klines version", res["klines_version"]["selection"].get("sharpe"), res["klines_version"]["test"].get("sharpe"), "agreement", round(agree, 4), "corr", corr_flow, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c3d_posthoc.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
