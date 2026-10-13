"""Does CROWD_MA200 generalise to XRP/BNB/DOGE/ADA/LINK? Plan: analysis/strategy_factory/ideas/agent_xcoins_20261013/PLAN.md.

Features built causally on the same hourly known-time grid as tools/combo_context_study.py (imported helpers known(), z()):
klines known at open+1h, metrics at create_time+5min with 2h staleness, funding at ceil(settlement, 1h). BTC/ETH/SOL come
from combo_context_study.build() unchanged. Rules and execution reimplemented here (sanity-checked against the 3-coin result).

Usage: python tools/agent_xcoins_study.py OUT_DIR [--snap data/snapshots/xcoins_20261013]
"""
from __future__ import annotations

import argparse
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

NEW = ("XRP", "BNB", "DOGE", "ADA", "LINK")
OLD = ("BTC", "ETH", "SOL")
SEL0, SPLIT, END, L3 = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-01", "2025-11-01", "2026-10-11", "2026-07-11"))
WINDOWS = dict(selection=(SEL0, SPLIT), test=(SPLIT, END), last3m=(L3, END))
COST = 0.001
HOUR = pd.Timedelta(hours=1)


def new_frame(snap: Path, s: str, grid):
    k = pd.read_parquet(snap / f"{s}USDT_klines_1h.parquet")
    close = pd.Series(k["close"].astype(float).to_numpy(), index=cc._utc(k["timestamp"]) + HOUR).sort_index()
    close = close[~close.index.duplicated(keep="last")].reindex(grid)
    m = pd.read_parquet(snap / f"{s}USDT_metrics_5m.parquet")
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    m = m.sort_index()
    glob = cc.known(m["count_long_short_ratio"].astype(float).dropna(), grid)
    top = cc.known(m["sum_toptrader_long_short_ratio"].astype(float).dropna(), grid)
    fund = cc.funding_hourly(snap / f"{s}USDT_funding.parquet", grid)
    return pd.DataFrame(dict(close=close, fund_hourly=fund, global_ls_z=cc.z(glob), toptrader_z=cc.z(top)), index=grid)


def crowd_ma200(f):
    c = f["close"]
    z24 = f["global_ls_z"].rolling(24, min_periods=12).mean()
    side = pd.Series(np.where(z24 > .5, -1.0, np.where(z24 < -.5, 1.0, 0.0)), index=f.index).where(z24.notna(), 0.0)
    daily = c[c.index.hour == 0]
    regime = np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill()
    return side * np.where(side * regime > 0, 1.0, 0.5)


def top_follow(f):
    x = f["toptrader_z"].rolling(24, min_periods=12).mean()
    return pd.Series(np.where(x > 1.5, 1.0, np.where(x < -1.5, -1.0, 0.0)), index=f.index).where(x.notna(), 0.0)


def coin_pnl(f, w):
    """Hourly net return of holding weight w (decided at 00:00 known time, held 24h) of one coin at full size."""
    pos = w.where(f.index.hour == 0).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * COST - held * f["fund_hourly"]
    return r, pos


def daily(r):
    return r.groupby(r.index.floor("D")).sum()


def trades(pos, lo, hi):
    side = np.sign(pos[pos.index.hour == 0])
    side = side[(side.index >= lo) & (side.index < hi)]
    starts = (side != 0) & (side != side.shift(1))
    return int(starts.sum())


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    eq = (1 + x).cumprod()
    sd = x.std()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / sd * math.sqrt(365)), 2) if sd > 0 else 0.0,
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--snap", default="data/snapshots/xcoins_20261013")
    a = ap.parse_args()
    snap = (ROOT / a.snap).resolve()
    frames, grid = cc.build()
    for s in NEW:
        frames[s] = new_frame(snap, s, grid)
    res = dict(schema_version="agent_xcoins_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_xcoins_20261013/PLAN.md", snapshot=str(snap.relative_to(ROOT)),
               coverage={}, rules={})
    for s in NEW:
        f = frames[s]
        res["coverage"][s] = dict(close_missing_hours=int(f["close"].isna().sum()), global_z_first=str(f["global_ls_z"].first_valid_index()),
                                  global_z_nan_hours_after_first=int(f["global_ls_z"].loc[f["global_ls_z"].first_valid_index():].isna().sum()))
    for rname, fn in (("CROWD_MA200", crowd_ma200), ("TOP_FOLLOW", top_follow)):
        coin_h, pos = {}, {}
        for s in OLD + NEW:
            coin_h[s], pos[s] = coin_pnl(frames[s], fn(frames[s]))
        coin_d = pd.DataFrame({s: daily(r) for s, r in coin_h.items()}).fillna(0.0)
        coin_d = coin_d[coin_d.index < END]
        books = {"3coin": coin_d[list(OLD)].sum(axis=1) / 3, "5coin": coin_d[list(NEW)].sum(axis=1) / 5, "8coin": coin_d.sum(axis=1) / 8}
        out = dict(per_coin={}, books={}, correlation_5coin_vs_3coin={})
        for s in OLD + NEW:
            out["per_coin"][s] = {w: dict(metrics(coin_d[s], lo, hi), trades=trades(pos[s], lo, hi)) for w, (lo, hi) in WINDOWS.items()}
        for b, d in books.items():
            out["books"][b] = {w: metrics(d, lo, hi) for w, (lo, hi) in WINDOWS.items()}
            for w, (lo, hi) in WINDOWS.items():
                out["books"][b][w]["trades"] = sum(trades(pos[s], lo, hi) for s in {"3coin": OLD, "5coin": NEW, "8coin": OLD + NEW}[b])
        for w, (lo, hi) in WINDOWS.items():
            sel = (books["5coin"].index >= lo) & (books["5coin"].index < hi)
            out["correlation_5coin_vs_3coin"][w] = round(float(np.corrcoef(books["5coin"][sel], books["3coin"][sel])[0, 1]), 2)
        coin_corr = coin_d[(coin_d.index >= SEL0) & (coin_d.index < SPLIT)].corr()
        out["mean_pairwise_coin_corr_selection"] = round(float(coin_corr.to_numpy()[np.triu_indices(8, 1)].mean()), 2)
        if rname == "CROWD_MA200":
            pos_sel = sum(out["per_coin"][s]["selection"]["total_pct"] > 0 for s in NEW)
            b5 = out["books"]["5coin"]
            c1, c2, c3 = pos_sel >= 4, b5["selection"]["sharpe"] >= 0.7, b5["test"]["total_pct"] > 0
            verdict = "GENERALISES" if c1 and c2 and c3 else ("GENERALISES_IN_SELECTION_ONLY" if c1 and c2 else "DOES_NOT_GENERALISE")
            out["verdict"] = dict(new_coins_positive_selection=int(pos_sel), c1_4of5_positive=bool(c1), c2_5coin_sel_sharpe_ge_0_7=bool(c2),
                                  c3_5coin_test_positive=bool(c3), verdict=verdict)
            out["8coin_vs_3coin"] = {w: dict(sharpe_improves=out["books"]["8coin"][w]["sharpe"] > out["books"]["3coin"][w]["sharpe"],
                                             dd_improves=out["books"]["8coin"][w]["max_dd_pct"] > out["books"]["3coin"][w]["max_dd_pct"]) for w in WINDOWS}
        res["rules"][rname] = out
        print("==", rname)
        for s in OLD + NEW:
            print(f"{s:5s}", {w: (v["total_pct"], v["sharpe"], v["max_dd_pct"], v["trades"]) for w, v in out["per_coin"][s].items()})
        for b in books:
            print(f"{b:5s}", {w: (v["total_pct"], v["sharpe"], v["max_dd_pct"], v["trades"]) for w, v in out["books"][b].items()})
        print("corr 5 vs 3", out["correlation_5coin_vs_3coin"], "mean pair corr", out["mean_pairwise_coin_corr_selection"])
        if "verdict" in out:
            print(out["verdict"], out["8coin_vs_3coin"])
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "xcoins_study.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["coverage"], indent=1))


if __name__ == "__main__":
    main()
