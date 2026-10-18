"""Translator layer: every 4h window -> who is doing what (price x open interest x aggressor x spot vs perp), in which context
(trend, location in the 30-day range, funding heat, retail crowd side). Descriptive only: no forward returns are read here.

Open interest is measured in contracts (coins), not USD value.
Window length w hours (default 4; w = 1 for the hourly translator).
Labels (4h window ending at the decision hour; z = 90-day rolling z, |z| > 0.5 counts as a move):
  NEW_LONGS      price up,   OI up,   perp aggressors buying       -> fresh longs pushing price
  PASSIVE_LONGS  price up,   OI up,   aggressors not buying        -> resting bids absorbing sellers, price still rises
  SHORT_COVER    price up,   OI down                               -> shorts closing; no new money
  NEW_SHORTS     price down, OI up,   perp aggressors selling      -> fresh shorts pushing price
  PASSIVE_SHORTS price down, OI up,   aggressors not selling
  LONG_FLUSH     price down, OI down                               -> longs closing / liquidated
  BUY_ABSORBED   price not up,   aggressors buying (TB z > 0.5), volume >= 1.3x -> buyers hit the offer but price does not move: a seller absorbs
  SELL_ABSORBED  price not down, aggressors selling (TB z < -0.5), volume >= 1.3x -> sellers hit the bid but price holds: a buyer absorbs
  QUIET          none of the above
Tags: SPOT_BUY_PERP_SELL / SPOT_SELL_PERP_BUY (spot and perp aggressors on opposite sides, both |z| > 0.5).
Context: trend UP / DOWN / RANGE (TSMOM >= 0.5 / <= -0.5), location TOP / MID / BOTTOM (30-day range position > 0.8 / < 0.2),
funding HOT / COLD (24h funding z > 1 / < -1), crowd RETAIL_LONG / RETAIL_SHORT (CROWD z24 > 0.5 / < -0.5).
Usage: python tools/market_story.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import money_flow as mf  # noqa: E402

TR = dict(NEW_LONGS="yeni long'lar itiyor", PASSIVE_LONGS="pasif alıcılar topluyor", SHORT_COVER="short'lar kapanıyor",
          NEW_SHORTS="yeni short'lar itiyor", PASSIVE_SHORTS="pasif satıcılar dağıtıyor", LONG_FLUSH="long'lar temizleniyor",
          BUY_ABSORBED="alıcılar vuruyor ama emiliyor", SELL_ABSORBED="satıcılar vuruyor ama emiliyor", QUIET="sakin")


def window_features(s, lab, w):
    """money_flow.features' price / aggressor / volume measures over a w-hour window (w = 4 reproduces them exactly)."""
    grid = lab.grid
    k, tb = mf.kl(ca.REFSNAP / f"historical/{s}USDT_1h.parquet", grid)
    sp, stb = mf.kl(ca.REFSNAP / f"spot_historical/{s}USDT_1h.parquet", grid)
    qv, sqv = k["quote_volume"].astype(float), sp["quote_volume"].astype(float)
    qw, sqw = qv.rolling(w, min_periods=w).sum(), sqv.rolling(w, min_periods=w).sum()
    hour = pd.Series(grid.hour, index=grid)
    base = qw.groupby(hour).transform(lambda x: x.shift(1).rolling(30, min_periods=20).median())
    c = lab.fr[s]["close"]
    r = np.log(c / c.shift(w))
    return pd.DataFrame(dict(close=c, VR=qw / base, TB=tb.rolling(w, min_periods=w).sum() / qw - 0.5,
                             STB=stb.rolling(w, min_periods=w).sum() / sqw - 0.5, R4Z=cc.z(r)), index=grid)


def translate(s, lab, w=4):
    F = window_features(s, lab, w)
    f = lab.fr[s]
    c = F["close"]
    # open interest in CONTRACTS (coins): the USD value moves mechanically with price; zero prints are missing data
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    oi = cc.known(m.sort_index()["sum_open_interest"].astype(float).replace(0.0, np.nan).dropna(), lab.grid)
    F["OIZ"] = cc.z(np.log(oi / oi.shift(w)).replace([np.inf, -np.inf], np.nan))
    tbz, stbz = cc.z(F["TB"]), cc.z(F["STB"])
    up, dn = F["R4Z"] > 0.5, F["R4Z"] < -0.5
    oiu, oid = F["OIZ"] > 0.5, F["OIZ"] < -0.5
    heavy = F["VR"] >= 1.3  # absorption needs above-normal volume
    buy, sell = tbz > 0.5, tbz < -0.5
    act = np.select(
        [up & oiu & buy, up & oiu, up & oid, dn & oiu & sell, dn & oiu, dn & oid, ~up & buy & heavy, ~dn & sell & heavy],
        ["NEW_LONGS", "PASSIVE_LONGS", "SHORT_COVER", "NEW_SHORTS", "PASSIVE_SHORTS", "LONG_FLUSH", "BUY_ABSORBED", "SELL_ABSORBED"], "QUIET")
    tag = np.select([(stbz > 0.5) & sell, (stbz < -0.5) & buy], ["SPOT_BUY_PERP_SELL", "SPOT_SELL_PERP_BUY"], "")
    hi, lo = c.rolling(720, min_periods=500).max(), c.rolling(720, min_periods=500).min()
    pos = (c - lo) / (hi - lo)
    ts = f["tsmom"]
    d = pd.DataFrame(dict(
        close=c, action=act, tag=tag, r4z=F["R4Z"], oiz=F["OIZ"], tbz=tbz, stbz=stbz, vr=F["VR"],
        trend=np.select([ts >= 0.5, ts <= -0.5], ["UP", "DOWN"], "RANGE"),
        loc=np.select([pos > 0.8, pos < 0.2], ["TOP", "BOTTOM"], "MID"),
        funding=np.select([f["funding_z"] > 1, f["funding_z"] < -1], ["HOT", "COLD"], ""),
        crowd=np.select([f["z24"] > 0.5, f["z24"] < -0.5], ["RETAIL_LONG", "RETAIL_SHORT"], "")), index=lab.grid)
    d = d[(d.index.hour % w == 0) & d["r4z"].notna() & d["oiz"].notna() & d["tbz"].notna()]
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    for s in ca.REF:
        d = translate(s, lab)
        d.to_parquet(out / f"{s}_story_4h.parquet")
        sel = d[d.index < pd.Timestamp("2025-11-01", tz="UTC")]
        print(f"\n== {s}: {len(d)} windows {d.index[0]} .. {d.index[-1]}", flush=True)
        print("action share (selection):", (sel["action"].value_counts(normalize=True) * 100).round(1).to_dict(), flush=True)
        print("tag share:", (sel["tag"].value_counts(normalize=True) * 100).round(1).to_dict(), flush=True)
        # sanity (same-window, not forward): does the label agree with what it claims?
        g = sel.groupby("action")
        print("same-window means  r4z / oiz / perp-aggr z / spot-aggr z / volume ratio:", flush=True)
        print(g[["r4z", "oiz", "tbz", "stbz", "vr"]].mean().round(2).to_string(), flush=True)
        nxt = sel["action"].shift(-1)
        tm = pd.crosstab(sel["action"], nxt, normalize="index").round(2)
        print("next-window transition (row -> col):\n", tm.to_string(), flush=True)
    d = translate("BTC", lab)
    tail = d[d.index >= d.index[-1] - pd.Timedelta(days=6)]
    print("\n== BTC last 6 days, narrated", flush=True)
    for t, r in tail.iterrows():
        ctx = " ".join(x for x in (f"trend {r.trend}", f"konum {r['loc']}", r.funding and f"funding {r.funding}", r.crowd) if x)
        print(f"{t:%m-%d %H:%M}  {r.close:>9.0f}  {TR[r.action]:30s} {r.tag:18s} | {ctx}", flush=True)


if __name__ == "__main__":
    main()
