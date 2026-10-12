"""Validate the modelled USDT-M liquidation map (tools/liq_map_wf.build_map) against real COIN-M liquidations.

Real data: data/liquidation_labels/{BTC,ETH,SOL}USD_PERP_liquidations_1h.parquet (Binance COIN-M, 2023-06 .. 2024-10).
COIN-M and USDT-M liquidations are different books but are driven by the same price paths; a useful map should at
least co-move with them. Reports hourly and daily rank correlations of modelled long/short liquidation shares with
real long/short liquidation USD, and the hit rate of the top-1% modelled hours. Descriptive only.

Usage: python tools/liq_map_validation.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import liq_map_wf as lm  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    report = {}
    for s in cc.SYMBOLS:
        grid = frames[s].index
        perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["high", "low", "close", "volume", "taker_buy_volume"], shift=cc.HOUR).reindex(grid)
        oi = cc.known(cc.read(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", ["sum_open_interest"])["sum_open_interest"], grid)
        m = lm.build_map(*(perp[k].to_numpy(dtype=float) for k in ("high", "low", "close", "volume", "taker_buy_volume")), oi.to_numpy(dtype=float))
        model = pd.DataFrame(dict(liq_l=m["liq_l"], liq_s=m["liq_s"]), index=grid)
        real = pd.read_parquet(ROOT / f"data/liquidation_labels/{s}USD_PERP_liquidations_1h.parquet")
        real.index = pd.to_datetime(real["timestamp"], utc=True) + cc.HOUR  # hour bucket known at its close
        real = real[["long_liquidation_usd", "short_liquidation_usd"]].astype(float)
        j = model.join(real, how="inner").dropna()
        res = dict(hours=len(j), start=str(j.index.min()), end=str(j.index.max()))
        for side, mcol, rcol in (("long", "liq_l", "long_liquidation_usd"), ("short", "liq_s", "short_liquidation_usd")):
            d = j[[mcol, rcol]].resample("1D").sum()
            top = j[mcol] >= j[mcol].quantile(.99)
            real_top = j[rcol] >= j[rcol].quantile(.95)
            res[side] = dict(hourly_spearman=round(float(j[mcol].corr(j[rcol], method="spearman")), 3),
                             daily_spearman=round(float(d[mcol].corr(d[rcol], method="spearman")), 3),
                             model_nonzero_hours=round(float((j[mcol] > 0).mean()), 3),
                             top1pct_model_hours_in_real_top5pct=round(float(real_top[top].mean()), 3) if top.any() else None)
        report[s] = res
        print(s, json.dumps(res), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "liq_map_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
