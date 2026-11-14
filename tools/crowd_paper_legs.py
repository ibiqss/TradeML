"""CROWD paper legs next to the official recorder: A = same decisions with limit (maker) entry, B = A + dynamic vol targeting (DVT60),
F = A with threshold 0.75 (F1, analysis/reports/loss_postmortem_20261018: no position when |z24| < 0.75; added 2026-10-18).

Reads the official recorder's state read-only (decisions.jsonl, store_*.json) and writes STATE/legs/. Public Binance data only, no keys, no orders.
Rules (research: tools/crowd_stack_robust.py, crowd_economics.coin_book 'maker'):
  A: weight = official CROWD_MA200 / 3. A weight change at decision time t is a limit order at the decision close P; it fills if the 5m bars
     opened t .. t+55 min trade through P by 1 bp (buy: low < P(1-1e-4), sell: high > P(1+1e-4)) -> 2 bps; else 6 bps + slippage to the
     close of the bar opened t+55 min (the 60-min close).
  B: weight = A weight x clip(SIGMA_REF / std(last 60 A daily nets, min 30), 0.25, 2); 1 while fewer than 30 nets. SIGMA_REF and the
     A daily nets before the lockbox come from the seed (tools/crowd_paper_legs_seed.py). Size changes pay the same maker model.
  F: weight = A weight if |z24| >= 0.75 else 0 (z24 as logged in decisions.jsonl); same maker model.
Usage: python3 crowd_paper_legs.py --state DIR [--seed LEGS_SEED.json] [--no-fetch] [--no-telegram] [--now-ms MS]
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import time
from pathlib import Path

import crowd_paper as cp

H = cp.H
THROUGH, MAKER, FALLBACK = 1e-4, 0.0002, 0.0006
L, LMIN, CAP = 60, 30, (0.25, 2.0)
F1_THRESHOLD = 0.75


def ms_of(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")) * 1000


def load_json(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def series(state, s):
    st = cp.load_store(state, s)
    fund = {}
    for ft, r in st["funding"].items():
        c = (ft // H) * H  # floor (PnL accrual), as crowd_paper.frame
        fund[c] = fund.get(c, 0.0) + r
    return {t + H: c for t, c in st["kline"].items()}, fund


def window(fills, s, t, now_ms, online):
    """(min low, max high, 60-min close) of the 12 5m bars opened t .. t+55 min; cached append-only."""
    key = f"{s}|{t}"
    if key not in fills and online and now_ms >= t + H:
        rows = cp.get(f"/fapi/v1/klines?symbol={s}USDT&interval=5m&startTime={t}&limit=12")
        rows = [r for r in rows if t <= int(r[0]) < t + H]
        if len(rows) == 12:
            fills[key] = [min(float(r[3]) for r in rows), max(float(r[2]) for r in rows), float(rows[-1][4])]
    return fills.get(key)


def cost(d, P, win):
    """Maker fill model on the 60-min window after the decision; win None = late decision, taker at the entry close."""
    if d == 0:
        return 0.0
    if win is None:
        return abs(d) * FALLBACK
    lo, hi, c60 = win
    filled = lo < P * (1 - THROUGH) if d > 0 else hi > P * (1 + THROUGH)
    return abs(d) * MAKER if filled else abs(d) * FALLBACK + d * (c60 / P - 1)


def next_decision(by_day, day, s):
    """The same coin's next logged decision (by_day: time -> symbol -> decision), or None."""
    later = [d for d in sorted(by_day) if d > day and s in by_day[d]]
    return by_day[later[0]][s] if later else None


def std(x):
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--seed")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args()
    state = Path(a.state)
    out = state / "legs"
    out.mkdir(parents=True, exist_ok=True)
    now_ms = a.now_ms or int(time.time() * 1000)
    seed_p = out / "seed.json"
    if a.seed and not seed_p.exists():
        cp.atomic_write(seed_p, Path(a.seed).read_text(encoding="utf-8"))
    seed = load_json(seed_p, None)
    if seed is None:
        raise SystemExit("legs seed missing")
    fills = load_json(out / "fills.json", {})
    log = state / "decisions.jsonl"
    dec = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    by_day = {}
    for d in dec:
        by_day.setdefault(d["time"], {})[d["symbol"]] = d
    data = {s: series(state, s) for s in cp.SYMBOLS}
    hist = [float(v) for _, v in sorted(seed["a_daily_before_start"].items())]
    prev = {(s, k): 0.0 for s in cp.SYMBOLS for k in "ABFG"}
    ledger = {"A": [], "B": [], "F": [], "G": []}
    days_out, err = [], None
    for day in sorted(by_day):
        if len(by_day[day]) < len(cp.SYMBOLS):
            break  # wait until all three decisions of the day exist
        t = ms_of(day)
        h = hist[-L:]
        m = 1.0 if len(h) < LMIN else min(CAP[1], max(CAP[0], seed["sigma_ref"] / std(h)))
        row = dict(time=day, dvt_mult=round(m, 4), A=0.0, B=0.0, F=0.0, G=0.0, status="DONE")
        for s in cp.SYMBOLS:
            close, fund = data[s]
            e, k, final, late = cp.span(by_day[day][s], next_decision(by_day, day, s), now_ms)
            P = close.get(e)
            w = {"A": by_day[day][s]["CROWD_MA200"] / 3}
            w["B"] = w["A"] * m
            w["F"] = w["A"] if abs(by_day[day][s]["z24"]) >= F1_THRESHOLD else 0.0
            w["G"] = w["F"] * m  # G: F1 (threshold 0.75) with B DVT size multiplier
            win = None
            if not late:
                try:
                    win = window(fills, s, t, now_ms, not a.no_fetch)
                except Exception as ex:  # network: retry next run
                    err = repr(ex)[:300]
            done = final and P is not None and close.get(k) is not None and (late or win is not None)
            if not done:
                row["status"] = "PENDING"
            for leg in "ABFG":
                net = None
                if done:
                    move = close[k] / P - 1
                    f = sum(fund.get(x, 0.0) for x in range(e + H, k + 1, H))
                    net = w[leg] * move - w[leg] * f - cost(w[leg] - prev[(s, leg)], P, win)
                    row[leg] += net
                ledger[leg].append(dict(symbol=s, time=day, weight=round(w[leg], 4), status="DONE" if done else "PENDING",
                                        net_pct=None if net is None else round(net * 100, 4), **({"late_entry": cp.iso(e)} if late else {})))
                prev[(s, leg)] = w[leg]
        if row["status"] != "DONE":
            days_out.append(row)
            break  # later days need this day's A net for the DVT multiplier
        hist.append(row["A"])
        days_out.append(row)
    summary = {}
    for leg in "ABFG":
        eq = peak = 1.0
        dd = 0.0
        for r in days_out:
            if r["status"] == "DONE":
                eq *= 1 + r[leg]
                peak = max(peak, eq)
                dd = min(dd, eq / peak - 1)
        summary[leg] = dict(days=sum(r["status"] == "DONE" for r in days_out), total_pct=round((eq - 1) * 100, 2), max_dd_pct=round(dd * 100, 2))
    off = load_json(state / "ledger.json", {}).get("summary", {}).get("CROWD_MA200")
    cp.atomic_write(out / "fills.json", json.dumps(fills, separators=(",", ":")))
    notified = set(load_json(out / "notified.json", []))
    done_days = [r for r in days_out if r["status"] == "DONE"]
    tg = None
    for r in done_days[:-1]:
        notified.add(r["time"][:10])
    if done_days and done_days[-1]["time"][:10] not in notified and not a.no_fetch:
        r = done_days[-1]
        lines = [f"TradeBOTU CROWD bacaklar | {r['time'][:10]} gunu bitti"]
        if off:
            lines.append(f"v1 resmi (taker): toplam {cp.fmt_pct(off['total_pct'])} | DD {off['max_dd_pct']:.2f}%")
        lines.append(f"A limit emir: gun {cp.fmt_pct(r['A'] * 100)} | toplam {cp.fmt_pct(summary['A']['total_pct'])} | DD {summary['A']['max_dd_pct']:.2f}%")
        lines.append(f"B A+DVT (x{r['dvt_mult']:.2f}): gun {cp.fmt_pct(r['B'] * 100)} | toplam {cp.fmt_pct(summary['B']['total_pct'])} | DD {summary['B']['max_dd_pct']:.2f}%")
        lines.append(f"F1 esik 0.75: gun {cp.fmt_pct(r['F'] * 100)} | toplam {cp.fmt_pct(summary['F']['total_pct'])} | DD {summary['F']['max_dd_pct']:.2f}%")
        lines.append(f"G F1+DVT (x{r['dvt_mult']:.2f}): gun {cp.fmt_pct(r['G'] * 100)} | toplam {cp.fmt_pct(summary['G']['total_pct'])} | DD {summary['G']['max_dd_pct']:.2f}%")
        lines.append("Paper kayit: emir yok, anahtar yok.")
        tg = None if a.no_telegram else cp.telegram("\n".join(lines))
        if tg:
            notified.add(r["time"][:10])
    cp.atomic_write(out / "notified.json", json.dumps(sorted(notified)))
    res = dict(schema_version="crowd_paper_legs_v1", now=cp.iso(now_ms), sigma_ref=seed["sigma_ref"], error=err, official=off, summary=summary,
               telegram={True: "SENT", False: "FAILED_RETRY", None: "NONE"}[tg], days=days_out, ledger=ledger)
    cp.atomic_write(out / "legs.json", json.dumps(res, indent=1))
    print(json.dumps(dict(now=res["now"], summary=summary, error=err, telegram=res["telegram"])))


if __name__ == "__main__":
    main()
