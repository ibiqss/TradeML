"""Current market read: trend, volatility, positioning, flow and liquidity state per coin at the latest known hour,
the regime cell with its historical archetype record, and which strategy families earned recently.

Descriptive only; not a forecast and not advice. Uses the review-fixed feature pipeline (tools/combo_context_study.py).

Usage: python tools/market_read.py LIBRARY_PARQUET REGIME_MATRIX_JSON OUT_DIR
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
import cvd_oi_wf as cv  # noqa: E402
import k2c4_core as core  # noqa: E402
import regime_matrix_study as rm  # noqa: E402


def last_valid(a, key, i):
    x = a[key]
    for k in range(i, max(i - 6, -1), -1):
        if np.isfinite(x[k]):
            return float(x[k])
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lib = pd.read_parquet(sys.argv[1])
    matrix = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["matrix"]
    out = Path(sys.argv[3])
    frames, _ = cc.build()
    perp_d, spot_d, fund_d, idx_d = rm.load()
    liq = rm.liquidity_regime(idx_d)
    coins = {}
    for s in cc.SYMBOLS:
        f = frames[s]
        a = cv.extras(f, s)
        a["_index"] = f.index
        i = int(np.flatnonzero(np.isfinite(a["close"]))[-1])
        c = f["close"]
        d = perp_d[s]
        r = d.pct_change()
        vol14, med180 = r.rolling(14).std().iloc[-1], r.rolling(14).std().rolling(180, min_periods=90).median().iloc[-1]
        score = float(sum(np.sign(d.iloc[-1] / d.iloc[-1 - L] - 1) for L in (7, 14, 28, 56)) / 4)
        trend = "UP" if score >= .5 else "DOWN" if score <= -.5 else "FLAT"
        volr = "HIGHVOL" if vol14 > 1.25 * med180 else "NORMALVOL"
        decs = [x for x in core.decisions(a, a["_index"], s) if x["j"] >= i - 72]
        coins[s] = dict(
            as_of=str(f.index[i]), price=round(float(c.iloc[i]), 2),
            ret_pct={k: round(float((c.iloc[i] / c.iloc[i - h] - 1) * 100), 1) for k, h in (("1g", 24), ("7g", 168), ("30g", 720), ("90g", 2160), ("365g", 8760))},
            tsmom_daily=score, signs={f"{L}g": int(np.sign(d.iloc[-1] / d.iloc[-1 - L] - 1)) for L in (7, 14, 28, 56)},
            regime_cell=f"{trend}/{volr}", vol14_annual_pct=round(float(vol14 * math.sqrt(365) * 100), 1), vol14_vs_180d_median=round(float(vol14 / med180), 2),
            funding_7d_annual_pct=round(float(last_valid(a, "funding_7d", i) / 7 * 365 * 100), 1), funding_z=last_valid(a, "funding_z", i),
            oi_72h_pct=round(float((math.exp(last_valid(a, "oi_72h", i)) - 1) * 100), 1) if last_valid(a, "oi_72h", i) is not None else None,
            oi_72h_z=last_valid(a, "oi_72h_z", i), perp_cvd_72h_z=last_valid(a, "pcvd72_z", i), spot_cvd_72h_z=last_valid(a, "scvd72_z", i),
            coinbase_premium_z=last_valid(a, "cb_premium_z", i), perp_premium_z=last_valid(a, "premium_z", i),
            toptrader_ls_z=last_valid(a, "toptrader_z", i), crowd_ls_z=last_valid(a, "global_ls_z", i), dvol_pct_90d=last_valid(a, "dvol_pct90", i),
            k2c4_decisions_last_72h=[dict(playbook=x["playbook"], time=str(x["time"]), side=x["side"]) for x in decs])
        for k, v in list(coins[s].items()):
            if isinstance(v, float):
                coins[s][k] = round(v, 2)
    liquidity = str(liq.dropna().iloc[-1])
    cells = {v["regime_cell"] for v in coins.values()}
    history = {cell: {k: (v["mean_bps"] if isinstance(v, dict) else v) for k, v in matrix[cell].items() if k != "days"} | {"days": matrix[cell]["days"]}
               for cell in cells if cell in matrix}
    lib.index = pd.DatetimeIndex(lib.index)
    fam = {"trend_long": [c for c in lib if c.startswith("TSMOM") and c.endswith("_LONG")],
           "trend_short": [c for c in lib if c.startswith("TSMOM") and c.endswith("_SHORT")],
           "trend_LS": [c for c in lib if c.startswith("TSMOM") and c.endswith("_LS")],
           "mean_reversion_long": [c for c in lib if "_MR_" in c and c.endswith("_LONG")],
           "mean_reversion_short": [c for c in lib if "_MR_" in c and c.endswith("_SHORT")],
           "breakout_LS": [c for c in lib if ("BRK" in c or "DONCHIAN" in c) and c.endswith("_LS")],
           "momentum_ind_long_1d": [c for c in lib if c.startswith("IND_") and c.endswith("_1d_LONG") and "_MR_" not in c],
           "momentum_ind_short_1d": [c for c in lib if c.startswith("IND_") and c.endswith("_1d_SHORT") and "_MR_" not in c],
           "K2": ["PB_K2_72h"], "C4": ["PB_C4_72h"], "carry": ["ARCH_CARRY"]}
    recent = {}
    for name, cols in fam.items():
        x = lib[cols].mean(axis=1)
        recent[name] = {k: round(float(((1 + x.iloc[-d:]).prod() - 1) * 100), 2) for k, d in (("30g", 30), ("90g", 90), ("180g", 180))}
    res = dict(schema_version="market_read_v1", status="DESCRIPTIVE_NOT_A_FORECAST", liquidity_regime_stablecoins=liquidity,
               coins=coins, regime_history_mean_bps_per_day=history, strategy_families_recent_total_pct=recent)
    out.mkdir(parents=True, exist_ok=True)
    (out / "market_read.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
