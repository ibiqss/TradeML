"""Cross-exchange funding arbitrage (Binance vs Hyperliquid / Bybit, market neutral) and CROWD executed with another venue's funding.

Plan: analysis/reports/crowd_risk_20261015/PLAN_xex_funding.md (written before results).
Usage: python tools/xex_funding.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import options_edge as oe  # noqa: E402

HL = ROOT / "data/snapshots/newdata2_20261016/hyperliquid"
BY = ROOT / "data/snapshots/newdata_20261014/bybit"
TAKER, MAKER = 0.001, 0.0002
APR = (0.10, 0.20, 0.40)


def hourly(grid, ts, rate):
    s = pd.Series(np.asarray(rate, float), index=pd.to_datetime(ts, utc=True).dt.ceil("h")).groupby(level=0).sum()
    first = s.index.min()
    return s.reindex(grid).fillna(0.0).where(grid >= first)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid, days = lab.grid, lab.days
    M = lab.p3(1, 0, 0, 0)
    fund = {}
    for s in ca.REF:
        h = pd.read_parquet(HL / f"{s}_funding_1h.parquet")
        b = pd.read_parquet(BY / f"{s}USDT_funding.parquet")
        fund[s] = dict(BINANCE=lab.fr[s]["fund_hourly"].reindex(grid), HL=hourly(grid, h["timestamp"], h["fundingRate"]), BYBIT=hourly(grid, b["timestamp"], b["funding_rate"]))
    res = dict(schema_version="xex_funding_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", arb={}, crowd_venue={})
    for other in ("HL", "BYBIT"):
        trail, fwd = {}, {}
        for s in ca.REF:
            diff = fund[s][other] - fund[s]["BINANCE"]
            trail[s] = diff.rolling(24, min_periods=24).sum().reindex(days)          # known at 00:00
            fwd[s] = diff[::-1].rolling(24, min_periods=24).sum()[::-1].shift(-1).reindex(days)  # earned over the next 24h
        start = max(sr.START, min(trail[s].first_valid_index() for s in ca.REF) + pd.Timedelta(days=1))
        mid = start + (s20.SEL1 - start) / 2
        rows = {}
        for apr in APR:
            c = apr / 365
            for cost_name, cost in (("taker", TAKER), ("maker", MAKER)):
                parts, act = [], []
                for s in ca.REF:
                    pos, p = [], 0.0
                    for d in trail[s].to_numpy():
                        if not np.isfinite(d):
                            p = 0.0
                        elif d > c:
                            p = 1.0   # short the other venue, long Binance: earn other - binance
                        elif d < -c:
                            p = -1.0
                        elif abs(d) < c / 2:
                            p = 0.0
                        pos.append(p)
                    pos = pd.Series(pos, index=days)
                    turn = pos.diff().abs().fillna(pos.abs())
                    net = pos * fwd[s] - turn * 2 * cost  # two legs per unit of position change
                    parts.append(net.where(fwd[s].notna()))
                    act.append(float((pos != 0).mean()))
                x = pd.concat(parts, axis=1).mean(axis=1).fillna(0.0)
                x = x[(x.index >= start) & (x.index < sr.END)]
                sel, test = x[x.index < s20.SEL1], x[x.index >= s20.SEL1]
                h1, h2 = sel[sel.index < mid], sel[sel.index >= mid]
                row = dict(selection=dict(sharpe=round(oe.sh(sel), 2), ann_net_pct=round(float(sel.mean() * 365 * 100), 2), max_dd_pct=round(float(((1 + sel).cumprod() / (1 + sel).cumprod().cummax() - 1).min() * 100), 2)),
                           halves=[round(oe.sh(h1), 2), round(oe.sh(h2), 2)], test=dict(sharpe=round(oe.sh(test), 2), ann_net_pct=round(float(test.mean() * 365 * 100), 2),
                                                                                     total_pct=round(float(((1 + test).prod() - 1) * 100), 2)),
                           active_share=round(float(np.mean(act)), 2), corr_crowd_sel=round(float(pd.concat([sel, M[M.index < s20.SEL1]], axis=1).corr().iloc[0, 1]), 2),
                           yearly_ann_pct={str(y): round(float(x[x.index.year == y].mean() * 365 * 100), 2) for y in range(2022, 2027) if (x.index.year == y).any()})
                rows[f"apr{int(apr * 100)}|{cost_name}"] = row
                print(f"{other:5s} c {int(apr * 100):2d}% {cost_name:5s} sel sh {row['selection']['sharpe']} ann {row['selection']['ann_net_pct']}% (h {row['halves']}) "
                      f"| test sh {row['test']['sharpe']} ann {row['test']['ann_net_pct']}% | active {row['active_share']} | corr {row['corr_crowd_sel']} | {row['yearly_ann_pct']}", flush=True)
        taker = {k: v for k, v in rows.items() if k.endswith("taker")}
        pick = max(taker, key=lambda k: taker[k]["selection"]["sharpe"] if np.isfinite(taker[k]["selection"]["sharpe"]) else -9)
        r = taker[pick]
        ok = bool(r["selection"]["sharpe"] >= 1.0 and all(h > 0 for h in r["halves"]) and r["selection"]["ann_net_pct"] >= 5 and r["test"]["total_pct"] > 0 and r["corr_crowd_sel"] < 0.3)
        res["arb"][other] = dict(selection_start=str(start.date()), rows=rows, pick=pick, accepted=ok)
        print(f"{other} pick {pick} accepted {ok}", flush=True)
    # 2 — CROWD with another venue's funding (Binance prices and decisions)
    for venue in ("BINANCE", "BYBIT", "HL"):
        parts = []
        for s in ca.REF:
            f = lab.fr[s].copy()
            f["fund_hourly"] = fund[s][venue].fillna(fund[s]["BINANCE"]) if venue != "BINANCE" else fund[s]["BINANCE"]
            n, _, _ = ce.coin_book(f, lab.w[s], pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        hl0 = pd.Timestamp("2023-05-13", tz="UTC")
        res["crowd_venue"][venue] = dict(**s20.periods(x), since_hl_start=s20.periods(x[x.index >= hl0]))
        v = res["crowd_venue"][venue]
        print(f"CROWD with {venue:7s} funding | sel {v['selection']['total_pct']}% sh {v['selection']['sharpe']} | 11m {v['test']['total_pct']}% sh {v['test']['sharpe']} "
              f"| since 2023-05: {v['since_hl_start']['selection'].get('total_pct')}% sel part", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "xex_funding.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
