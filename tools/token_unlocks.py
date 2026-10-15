"""Token unlock event study: abnormal return vs BTC around large documented unlocks; fixed short-coin / long-beta-BTC trade.

Plan: analysis/strategy_factory/ideas/token_unlocks_20261015/PLAN.md (commit 34e49adc), written before results.
Usage: python tools/token_unlocks.py OUT_DIR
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

UNL = ROOT / "data/snapshots/unlocks_20261015"
SLUGS = dict(LINK="chainlink", AVAX="avalanche", SUI="sui-foundation", ARB="arbitrum-foundation", APT="aptos", OP="optimism-foundation")
PRICE_SNAPS = (ROOT / "data/snapshots/xcoins14_20261015", ROOT / "data/snapshots/xcoins_20261013", ROOT / "data/snapshots/xcoinsC_20261015")
LAST = pd.Timestamp("2026-10-04", tz="UTC")
COST = 4 * 0.001
SEED = 20261015
WINDOWS = dict(pre10=(-10, -1), pre5=(-5, -1), post5=(0, 5), post10=(0, 10))


def daily_close(s):
    if s == "BTC":
        p = ROOT / "data/snapshots/refresh_20261014/historical/BTCUSDT_1h.parquet"
    else:
        p = next(sn / f"{s}USDT_klines_1h.parquet" for sn in PRICE_SNAPS if (sn / f"{s}USDT_klines_1h.parquet").exists())
    k = pd.read_parquet(p, columns=["timestamp", "close"])
    t = cc._utc(k["timestamp"]) + pd.Timedelta(hours=1)
    c = pd.Series(k["close"].astype(float).to_numpy(), index=t).sort_index()
    c = c[~c.index.duplicated(keep="last")]
    return c[c.index.hour == 0]  # price at D 00:00


def unlock_events(s, thr):
    d = json.loads((UNL / f"{s}_{SLUGS[s]}.json").read_text(encoding="utf-8"))
    tot = None
    for a in d["documentedData"]["data"]:
        x = pd.Series({pd.Timestamp(int(r["timestamp"]), unit="s", tz="UTC").normalize(): float(r.get("unlocked") or 0) for r in a["data"]})
        x = x.groupby(level=0).last()
        tot = x if tot is None else tot.add(x, fill_value=np.nan)
    tot = tot.sort_index().ffill().fillna(0.0)
    new = tot.diff()
    rel = new / tot.shift(1)
    ev, last = [], None
    for t, v in rel.items():
        if np.isfinite(v) and v >= thr and (last is None or t >= last + pd.Timedelta(days=14)):
            ev.append((t, float(v)))
            last = t
    return ev


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    btc = daily_close("BTC")
    rb = btc.pct_change(fill_method=None).shift(-1)  # r_D = return over day D
    res = dict(schema_version="token_unlocks_v1", plan_commit="34e49adc", status="SEEN_HISTORY", thresholds={})
    for thr in (0.01, 0.005):
        rows, pools = [], {}
        for s in SLUGS:
            c = daily_close(s)
            rc = c.pct_change(fill_method=None).shift(-1)
            idx = c.index
            start = idx.min() + pd.Timedelta(days=60)

            def stats_at(t):
                if t not in idx or t < start or t > LAST:
                    return None
                hist = pd.concat([rc, rb], axis=1, keys=["c", "b"]).loc[t - pd.Timedelta(days=70):t - pd.Timedelta(days=11)].dropna()
                if len(hist) < 40:
                    return None
                beta = float(np.cov(hist["c"], hist["b"])[0, 1] / np.var(hist["b"], ddof=1))
                ar = (rc - beta * rb.reindex(rc.index))
                r = dict(beta=beta)
                for k, (a, b) in WINDOWS.items():
                    w = ar.loc[t + pd.Timedelta(days=a):t + pd.Timedelta(days=b)]
                    r[k] = float(w.sum()) if len(w) == b - a + 1 else np.nan
                e0, e1 = t - pd.Timedelta(days=6), t + pd.Timedelta(days=4)  # close of T-7 = price at T-6 00:00; close of T+3 = T+4 00:00
                if e0 in c.index and e1 in c.index and e0 in btc.index and e1 in btc.index:
                    r["trade"] = -(c[e1] / c[e0] - 1) + beta * (btc[e1] / btc[e0] - 1) - COST
                else:
                    r["trade"] = np.nan
                return r
            evs = unlock_events(s, thr)
            ev_days = set()
            for t, v in evs:
                r = stats_at(t)
                if r is not None:
                    rows.append(dict(coin=s, t=str(t.date()), unlock_pct=round(v * 100, 2), **r))
                    ev_days.update(t + pd.Timedelta(days=k) for k in range(-14, 15))
            cand = [t for t in idx if start <= t <= LAST and t not in ev_days]
            pools[s] = (cand, stats_at)
        df = pd.DataFrame(rows)
        if df.empty:
            res["thresholds"][str(thr)] = dict(events=0)
            continue
        cache = {}
        null = []
        coins = df["coin"].tolist()
        for _ in range(5000):
            acc = []
            for s in coins:
                cand, fn = pools[s]
                t = cand[rng.integers(len(cand))]
                if (s, t) not in cache:
                    r = fn(t)
                    cache[(s, t)] = r["trade"] if r else np.nan
                acc.append(cache[(s, t)])
            null.append(np.nanmean(acc))
        null = np.array(null)
        tr = df["trade"].dropna()
        out_t = dict(events=int(len(df)), events_by_coin=df["coin"].value_counts().to_dict(),
                     car_mean_bps={k: round(float(df[k].mean() * 1e4), 1) for k in WINDOWS},
                     car_t={k: round(float(df[k].mean() / df[k].std() * math.sqrt(df[k].notna().sum())), 2) for k in WINDOWS},
                     trade_mean_bps=round(float(tr.mean() * 1e4), 1), trade_median_bps=round(float(tr.median() * 1e4), 1), trade_hit=round(float((tr > 0).mean()), 3),
                     null_mean_bps=round(float(np.nanmean(null) * 1e4), 1), p_null=round(float(np.nanmean(null >= tr.mean())), 4),
                     trade_by_coin_bps={s: round(float(g["trade"].mean() * 1e4), 1) for s, g in df.groupby("coin")},
                     events_list=df.round(4).to_dict(orient="records"))
        out_t["promising"] = bool(thr == 0.01 and len(df) >= 30 and tr.mean() > 0 and out_t["p_null"] <= 0.05
                                  and sum(v > 0 for v in out_t["trade_by_coin_bps"].values()) >= 4)
        res["thresholds"][str(thr)] = out_t
        print(f"thr {thr:.3f} events {len(df)} {out_t['events_by_coin']} | CAR bps {out_t['car_mean_bps']} t {out_t['car_t']} | trade {out_t['trade_mean_bps']} "
              f"med {out_t['trade_median_bps']} hit {out_t['trade_hit']} | null {out_t['null_mean_bps']} p {out_t['p_null']} | by coin {out_t['trade_by_coin_bps']} "
              f"| promising {out_t['promising']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "token_unlocks.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
