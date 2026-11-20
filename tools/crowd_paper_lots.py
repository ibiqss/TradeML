"""CROWD paper legs at real account sizes: every leg (A, B, F from legs/legs.json; C, D, E from ext/ext.json) re-booked with Binance lot limits at 200 and 1000 USD.

Reads the legs' logged target weights, closes, funding and limit-fill windows read-only and writes STATE/lots/lots.json. Public data already on disk: no keys, no orders.
Same quantity rule as tools/crowd_live.py: target = weight x equity / entry close, rounded half up to the lot step; zero under the minimum quantity or notional, or when rounding more than
doubles the size. Equity compounds daily per leg and size. Same cost model as the legs (crowd_paper_legs.cost); no disaster stop, as in the legs.
Usage: python3 crowd_paper_lots.py --state DIR [--no-telegram] [--now-ms MS]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import crowd_paper as cp
import crowd_paper_legs as lg

FILTERS = dict(BTC=(0.001, 0.001, 50.0), ETH=(0.001, 0.001, 20.0), SOL=(0.01, 0.01, 5.0))  # lot step, minimum quantity, minimum notional (USD), Binance 2026-11-09
SIZES = (200.0, 1000.0)
LEGS = ("A", "B", "C", "D", "E", "F", "G", "H")  # H = DXG (2026-11-20)
SCALED = dict(F_X2=("F", 2.0), F_X3=("F", 3.0))  # leg F at 2x and 3x weight (2026-11-11); no margin or liquidation model


def target_qty(w, eq, P, s):
    """Signed position in coins for weight w at equity eq (crowd_live.Executor.new_day)."""
    step, min_qty, min_notional = FILTERS[s]
    notional = abs(w) * eq
    q = round(math.floor(notional / P / step + 0.5) * step, 8)
    if q * P < min_notional or q < min_qty or q * P > 2 * notional:
        return 0.0
    return math.copysign(q, w)


def book(rows, by_day, data, fills, now_ms, start_equity):
    """Daily book of one leg at one account size. rows: the leg's ledger entries; stops at the first day that is not final."""
    weights = {}
    for r in rows:
        weights.setdefault(r["time"], {})[r["symbol"]] = r
    eq, peak, dd = start_equity, start_equity, 0.0
    prev = {s: 0.0 for s in cp.SYMBOLS}
    skipped = {s: 0 for s in cp.SYMBOLS}
    days = []
    for day in sorted(weights):
        if len(weights[day]) < len(cp.SYMBOLS) or any(x["status"] != "DONE" for x in weights[day].values()):
            break
        t, net = lg.ms_of(day), 0.0
        for s in cp.SYMBOLS:
            close, fund = data[s]
            e, k, _, late = cp.span(by_day[day][s], lg.next_decision(by_day, day, s), now_ms)
            P = close[e]
            w = weights[day][s]["weight"]
            q = target_qty(w, eq, P, s) if w else 0.0
            skipped[s] += bool(w) and not q
            real = q * P / eq
            f = sum(fund.get(x, 0.0) for x in range(e + cp.H, k + 1, cp.H))
            net += real * (close[k] / P - 1) - real * f - lg.cost((q - prev[s]) * P / eq, P, None if late else fills.get(f"{s}|{t}"))
            prev[s] = q
        eq *= 1 + net
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
        days.append(dict(time=day, net_pct=round(net * 100, 4), equity=round(eq, 4)))
    return dict(start=start_equity, equity=round(eq, 2), total_pct=round((eq / start_equity - 1) * 100, 2), max_dd_pct=round(dd * 100, 2), days_done=len(days), skipped_coin_days=skipped, days=days)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args()
    state = Path(a.state)
    out = state / "lots"
    out.mkdir(parents=True, exist_ok=True)
    now_ms = a.now_ms or int(time.time() * 1000)
    legs, ext = lg.load_json(state / "legs/legs.json", {}), lg.load_json(state / "ext/ext.json", {})
    ledger = {**legs.get("ledger", {}), **ext.get("ledger", {})}
    fills = lg.load_json(state / "legs/fills.json", {})
    by_day = {}
    for x in (state / "decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            by_day.setdefault(d["time"], {})[d["symbol"]] = d
    data = {s: lg.series(state, s) for s in cp.SYMBOLS}
    res = {leg: {str(int(c)): book(ledger[leg], by_day, data, fills, now_ms, c) for c in SIZES} for leg in LEGS if leg in ledger}
    unlimited = {**legs.get("summary", {}), **ext.get("summary", {})}
    for key, (leg, k) in SCALED.items():
        if leg in ledger:
            rows = [dict(r, weight=r["weight"] * k) for r in ledger[leg]]
            res[key] = {str(int(c)): book(rows, by_day, data, fills, now_ms, c) for c in SIZES}
            b = book(rows, by_day, data, fills, now_ms, 1e12)  # lots are negligible at this size: the unlimited book
            unlimited[key] = dict(days=b["days_done"], total_pct=b["total_pct"], max_dd_pct=b["max_dd_pct"])
    notified = set(lg.load_json(out / "notified.json", []))
    last = max((b["days"][-1]["time"][:10] for r in res.values() for b in r.values() if b["days"]), default=None)
    tg = None
    if last and last not in notified:
        lines = [f"TradeBOTU paper hesap boyu | {last} gunu bitti", "bacak: sinirsiz | 200$ | 1000$ (toplam %)"]
        for leg, r in res.items():
            lines.append(f"{leg}: {cp.fmt_pct(unlimited[leg]['total_pct'])} | {cp.fmt_pct(r['200']['total_pct'])} | {cp.fmt_pct(r['1000']['total_pct'])}")
        lines.append("Paper kayit: emir yok, anahtar yok.")
        tg = None if a.no_telegram else cp.telegram("\n".join(lines))
        if tg:
            notified.add(last)
    cp.atomic_write(out / "notified.json", json.dumps(sorted(notified)))
    cp.atomic_write(out / "lots.json", json.dumps(dict(schema_version="crowd_paper_lots_v1", now=cp.iso(now_ms), filters=FILTERS, unlimited=unlimited, legs=res,
                                                       telegram={True: "SENT", False: "FAILED_RETRY", None: "NONE"}[tg]), indent=1))
    print(json.dumps({leg: {c: b["total_pct"] for c, b in r.items()} for leg, r in res.items()}))


if __name__ == "__main__":
    main()
