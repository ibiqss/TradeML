"""Shift test (lookahead-detector skill, step 2) and delay profile for CROWD-F1 and K2C4 (2026-10-30).

Every entry decision is acted on L hours later (L = 0, 1, 2, 4, 8, 12, 24): CROWD-F1 daily weights decided at 00:00 start at 00:00 + L and are
held 24 h; K2C4 decisions enter at bar j + L (structural stop and hold from the new entry). Taker cost for all (a delayed order misses the
maker window): REAL_USDT_BNB taker side 5 bps; K2C4 round trip 10 bps. L = 0 must equal the engines' own taker result (checked).
Read: a smooth, small loss with L means no hidden one-bar lookahead; a collapse at L = 1 means the edge lives in information the engine was not
allowed to use. The profile is also the cost of reacting late in live trading.
Usage: python tools/shift_test.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

LAGS = (0, 1, 2, 4, 8, 12, 24)
TAKER_SIDE = rc.COST_PROFILES["REAL_USDT_BNB"]["taker_side"]


def crowd_lagged(L, threshold=0.75):
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    lab = rc.lab()
    ce.TAKER = TAKER_SIDE
    parts = []
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(lab.days).abs() >= threshold, 0.0)
        w.index = w.index + pd.Timedelta(hours=L)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=w.index), "taker")
        parts.append(s20.win(n, sr.START, sr.END))
    return pd.concat(parts, axis=1).fillna(0).sum(axis=1)


def k2c4_lagged(L):
    import crowd_stack_robust as sr
    import k2c4_core as core
    import k2c4_reeval as kr
    core.COST = rc.COST_PROFILES["REAL_USDT_BNB"]["k2c4_round_trip"]
    data = kr.load()
    items = []
    for s, a in data.items():
        for d in core.decisions(a, a["_index"], s):
            j = d["j"] + L
            if j < len(a["_index"]):
                items.append((dict(d, j=j, time=a["_index"][j]), a))
    tr = [t for t in core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)[0] if t["status"] != "PENDING"]
    return kr.daily_mtm(tr, data), tr


def stats(x):
    days = pd.date_range(rc.SEL0, rc.END - pd.Timedelta(days=1), freq="D", tz="UTC")
    x = x.reindex(days).fillna(0.0)  # K2C4 only books days with a position; flat days are zero returns, not missing
    eq = (1 + x).cumprod()
    return dict(sharpe=round(rc.sharpe(x), 2), total_pct=round(float(eq.iloc[-1] - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1),
                sel=round(rc.sharpe(x[x.index < rc.SEL1]), 2), test=round(rc.sharpe(x[x.index >= rc.SEL1]), 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    res = dict(schema_version="shift_test_v1", taker_side=TAKER_SIDE, CROWD_F1={}, K2C4={})
    for L in LAGS:
        res["CROWD_F1"][str(L)] = stats(crowd_lagged(L))
        k, tr = k2c4_lagged(L)
        res["K2C4"][str(L)] = dict(**stats(k), trades=len(tr), net_per_trade_bps=round(sum(t["net"] for t in tr) / max(1, len(tr)) * 1e4, 1))
        print(f"L={L:2d}h  CROWD-F1 {res['CROWD_F1'][str(L)]}  |  K2C4 {res['K2C4'][str(L)]}", flush=True)
    # sanity: L = 0 equals the engines' own taker books
    k0, _ = k2c4_lagged(0)
    ref_k = rc.k2c4("REAL_USDT_BNB")[0]
    both = pd.concat([k0, ref_k], axis=1).dropna()
    res["sanity_k2c4_L0_equals_engine"] = bool((both.iloc[:, 0] - both.iloc[:, 1]).abs().max() < 1e-12)
    print("sanity K2C4 L=0 == research_core.k2c4:", res["sanity_k2c4_L0_equals_engine"], flush=True)
    (out / "shift_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
