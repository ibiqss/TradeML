"""Anatomy of a CROWD squeeze (descriptive event study, no trading rule): what happens hour by hour around a crowd extreme.

Event = z24 (24h mean of the 90-day z of the Binance global account long/short ratio) crosses above +0.5 (crowd long; our side short) or below
-0.5 (crowd short; our side long), at least 72h after the previous same-side event of that coin. Paths from -24h to +72h, signed in OUR
direction (positive = good for the contrarian trade): cumulative price return; crowd z; open-interest change; hourly funding (sign: what our
side receives); taker-buy share minus 0.5 (signed). Splits: hour of day of the event (UTC), with / against the 200-day SMA, OI falling vs rising
in the first 6h after the event, and how far z24 keeps extending after the event. Writes a JSON and a PNG of the mean paths.
Usage: python tools/crowd_anatomy.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402

PRE, POST = 24, 72


def hourly(s, grid, f):
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest_value"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    oi = cc.known(m.sort_index()["sum_open_interest_value"].astype(float).dropna(), grid)
    k = pd.read_parquet(ca.REFSNAP / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "volume", "taker_buy_volume"])
    k.index = cc._utc(k["timestamp"]) + pd.Timedelta(hours=1)
    k = k[~k.index.duplicated(keep="last")].reindex(grid)
    return oi, (k["taker_buy_volume"] / k["volume"] - 0.5)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid = lab.grid
    rows, paths = [], {k: [] for k in ("ret", "z", "oi", "fund", "taker")}
    for s in ca.REF:
        f = lab.fr[s]
        z = f["global_ls_z"]
        z24 = z.rolling(24, min_periods=12).mean()
        reg = pd.Series(cv.regime(f), index=grid)
        oi, tk = hourly(s, grid, f)
        lc = np.log(f["close"])
        zv, cvv = z24.to_numpy(), lc.to_numpy()
        last = {+1: -10**9, -1: -10**9}
        for i in range(PRE + 1, len(grid) - POST - 1):
            if grid[i] < sr.START or grid[i] >= sr.END:
                continue
            for crowd_side in (+1, -1):
                th = 0.5 * crowd_side
                crossed = (zv[i] > th and zv[i - 1] <= th) if crowd_side > 0 else (zv[i] < th and zv[i - 1] >= th)
                if not crossed or i - last[crowd_side] < 72:
                    continue
                last[crowd_side] = i
                d = -crowd_side  # our direction
                sl = slice(i - PRE, i + POST + 1)
                ret = d * (lc.iloc[sl].to_numpy() - cvv[i])
                zz = crowd_side * z.iloc[sl].to_numpy()
                o = np.log(oi.iloc[sl].to_numpy() / oi.iloc[i]) if np.isfinite(oi.iloc[i]) and oi.iloc[i] > 0 else np.full(PRE + POST + 1, np.nan)
                fu = -d * f["fund_hourly"].iloc[sl].to_numpy()  # funding received by our side (longs pay shorts when positive)
                ta = d * tk.iloc[sl].to_numpy()
                for k, v in (("ret", ret), ("z", zz), ("oi", o), ("fund", fu), ("taker", ta)):
                    paths[k].append(v)
                oi6 = o[PRE + 6] if np.isfinite(o[PRE + 6]) else np.nan
                ext = float(np.nanmax(crowd_side * zv[i:i + 24]) - 0.5)
                rows.append(dict(coin=s, t=grid[i], crowd_side=crowd_side, hour=grid[i].hour, with_trend=bool(reg.iloc[i] * d > 0),
                                 oi6=oi6, z_extension_24h=ext, r24=ret[PRE + 24], r48=ret[PRE + 48], r72=ret[PRE + 72],
                                 peak_hour=int(np.nanargmax(ret[PRE:PRE + 49])), trough_hour=int(np.nanargmin(ret[PRE:PRE + 49]))))
    ev = pd.DataFrame(rows)
    hrs = np.arange(-PRE, POST + 1)
    mean = {k: np.nanmean(np.vstack(v), axis=0) for k, v in paths.items()}
    med_ret = np.nanmedian(np.vstack(paths["ret"]), axis=0)
    res = dict(schema_version="crowd_anatomy_v1", status="DESCRIPTIVE", events=len(ev), by_side=ev.groupby("crowd_side").size().to_dict())
    res["mean_path_bps"] = {str(h): dict(ret=round(float(mean["ret"][j] * 1e4), 1), oi_bps=round(float(mean["oi"][j] * 1e4), 1), z=round(float(mean["z"][j]), 2),
                                         fund_bps=round(float(mean["fund"][j] * 1e4), 2), taker=round(float(mean["taker"][j]), 4))
                            for j, h in enumerate(hrs) if h % 4 == 0}
    res["median_ret_bps"] = {str(h): round(float(med_ret[j] * 1e4), 1) for j, h in enumerate(hrs) if h % 6 == 0}

    def summ(g):
        return dict(n=int(len(g)), r24_bps=round(float(g["r24"].mean() * 1e4), 1), r48_bps=round(float(g["r48"].mean() * 1e4), 1),
                    hit24=round(float((g["r24"] > 0).mean()), 2), median_peak_hour=int(g["peak_hour"].median()))
    ev["hour_bucket"] = pd.cut(ev["hour"], [-1, 3, 7, 11, 15, 19, 23], labels=["00-03", "04-07", "08-11", "12-15", "16-19", "20-23"])
    ev["oi6_bucket"] = np.where(ev["oi6"] < 0, "OI falling 0-6h", "OI rising 0-6h")
    ev["ext_bucket"] = pd.qcut(ev["z_extension_24h"], 3, labels=["z stops", "z extends some", "z extends a lot"])
    res["splits"] = {name: {str(k): summ(g) for k, g in ev.groupby(col, observed=True)}
                     for name, col in (("crowd_side", "crowd_side"), ("hour_utc", "hour_bucket"), ("trend", "with_trend"), ("oi_first_6h", "oi6_bucket"),
                                       ("z_extension", "ext_bucket"), ("coin", "coin"))}
    res["all"] = summ(ev)
    print("events", len(ev), res["by_side"], "| all", res["all"], flush=True)
    print("mean path (our direction):", {h: v["ret"] for h, v in res["mean_path_bps"].items()}, flush=True)
    print("OI path bps:", {h: v["oi_bps"] for h, v in res["mean_path_bps"].items()}, flush=True)
    print("crowd z path:", {h: v["z"] for h, v in res["mean_path_bps"].items()}, flush=True)
    for name, d in res["splits"].items():
        print(name, d, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_anatomy.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
        ax[0].plot(hrs, mean["ret"] * 1e4, label="ortalama")
        ax[0].plot(hrs, med_ret * 1e4, "--", label="medyan")
        ax[0].set_ylabel("bizim yönde getiri (bps)")
        ax[0].legend()
        ax[1].plot(hrs, mean["z"], color="tab:red")
        ax[1].set_ylabel("kalabalık z (kalabalık yönünde)")
        ax[2].plot(hrs, mean["oi"] * 1e4, color="tab:green")
        ax[2].set_ylabel("OI değişimi (bps)")
        ax[3].plot(hrs, np.cumsum(np.nan_to_num(mean["taker"])), color="tab:purple")
        ax[3].set_ylabel("birikimli taker (bizim yönde)")
        for a in ax:
            a.axvline(0, color="grey", lw=0.8)
            a.grid(alpha=0.3)
        ax[3].set_xlabel("olaydan bu yana saat (0 = kalabalık eşiği geçti)")
        fig.suptitle(f"CROWD sıkışma anatomisi — {len(ev)} olay, BTC/ETH/SOL 2022-03 → 2026-10")
        fig.tight_layout()
        fig.savefig(out / "crowd_anatomy.png", dpi=110)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
