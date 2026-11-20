"""CROWD paper legs C, D, E next to the official recorder and legs A/B. BTC/ETH/SOL only; alts are read as data, never traded.

  C = A x residual alt-breadth multiplier: for the 20 'serious' alts, daily z24 of the Binance global account L/S ratio (crowd_paper.frame,
      same semantics as the official recorder), minus a rolling 90-day OLS on BTC z24 (coefficients from the days before), scaled by the
      rolling 90-day std of the residual (days before). share_long / share_short = share of alts with residual z > 0.5 / < -0.5; 365-day
      percentile (min 120, average rank for ties); multiplier 0.5 / 1 / 1.5 at 1/3 / 2/3, a short uses share_long, a long uses share_short.
  D = A x BTC on-chain fee multiplier: blockchain.info transaction-fees-usd, day D known at D+1; z over 90 observations (min 60), as-of to
      each 00:00 decision, 365-day percentile (min 120), high -> bigger (0.5 / 1 / 1.5).
  E = A x mean(C mult, D mult) x B's DVT multiplier (legs/legs.json).
  H = DXG: leg F (|z24| >= 0.75) x D multiplier x B's DVT multiplier, no cap (added 2026-11-20).
Research equivalents: tools/crowd_alt_beta.py (RESIDUAL_ALT_BREADTH), tools/crowd_newdata2.py (OC_FEES). Paper only: no keys, no orders.
Reads STATE (official) and STATE/legs read-only; writes STATE/ext/. History before the lockbox comes from the seed
(tools/crowd_paper_ext_seed.py): hourly-thinned alt ratios + klines, daily alt / BTC z24 and fee observations.
Usage: python3 crowd_paper_ext.py --state DIR [--seed SEED.json] [--no-fetch] [--no-telegram] [--now-ms MS] [--start-ms MS]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import crowd_paper as cp
import crowd_paper_legs as lg

LEGS = "CDEH"  # H = DXG: leg F x D fee multiplier x B DVT (user, 2026-11-20; tools/f1_fees.py, RESULTS_f1_fees.md)
ALTS = ("XRP", "SUI", "BNB", "ADA", "ZEC", "ENA", "LINK", "AVAX", "LTC", "WLD", "AAVE", "BCH", "TAO", "NEAR", "FIL", "UNI", "DOT", "ONDO", "ARB", "TIA")
H, DAY = cp.H, cp.DAY
FEE_URL = "https://api.blockchain.info/charts/transaction-fees-usd?timespan=60days&format=json&sampled=false"


def m2(p):
    if p is None:
        return 1.0
    return 0.5 if p <= 1 / 3 else (1.5 if p >= 2 / 3 else 1.0)


def pct_last(vals, win=365, minp=120):
    """pandas rolling(win, min_periods=minp).rank(pct=True) for the last element (average rank for ties, NaNs skipped)."""
    w = [v for v in vals[-win:] if v is not None]
    x = vals[-1]
    if x is None or len(w) < minp:
        return None
    less = sum(v < x for v in w)
    eq = sum(v == x for v in w)
    return (less + (eq + 1) / 2) / len(w)


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def rolling(vals, i, L, minp):
    w = [v for v in vals[max(0, i - L + 1):i + 1] if v is not None]
    return w if len(w) >= minp else None


def std(w):
    m = sum(w) / len(w)
    return math.sqrt(sum((x - m) ** 2 for x in w) / (len(w) - 1))


def residual_z(y, x):
    """Per day i: r_i = y_i - a_{i-1} - b_{i-1} x_i with a, b from rolling 90 (min 60) moments up to i-1; z_i = r_i / std(r, 90, min 60) up to i-1.
    Mirrors tools/crowd_alt_beta.py (pandas rolling means of y, x, y*x and var of x; NaN-aware per series)."""
    n = len(y)
    xy = [None if (a is None or b is None) else a * b for a, b in zip(y, x)]
    a_, b_ = [None] * n, [None] * n
    raw_b = [None] * n
    for i in range(n):
        wy, wx, wxy = rolling(y, i, 90, 60), rolling(x, i, 90, 60), rolling(xy, i, 90, 60)
        if wy and wx and wxy and len(wx) > 1:
            my, mx = sum(wy) / len(wy), sum(wx) / len(wx)
            vx = std(wx) ** 2
            if vx > 0:
                raw_b[i] = (sum(wxy) / len(wxy) - my * mx) / vx
                b_[i] = raw_b[i]
                # research quirk kept for parity: alpha uses the beta of the previous window (beta was shifted before forming alpha)
                a_[i] = my - raw_b[i - 1] * mx if i > 0 and raw_b[i - 1] is not None else None
    r = [None] * n
    for i in range(1, n):
        if y[i] is not None and x[i] is not None and a_[i - 1] is not None:
            r[i] = y[i] - a_[i - 1] - b_[i - 1] * x[i]
    z = [None] * n
    for i in range(1, n):
        w = rolling(r, i - 1, 90, 60)
        if r[i] is not None and w and std(w) > 0:
            z[i] = r[i] / std(w)
    return z


def fee_z_by_day(obs, days):
    """obs: sorted [(known_ms, value)]; z over 90 observations (min 60, sample std); as-of (last known <= day) for each day."""
    vals = [v for _, v in obs]
    zs = []
    for i in range(len(vals)):
        w = vals[max(0, i - 89):i + 1]
        zs.append((vals[i] - sum(w) / len(w)) / std(w) if len(w) >= 60 and std(w) > 0 else None)
    out, j = [], -1
    for d in days:
        while j + 1 < len(obs) and obs[j + 1][0] <= d:
            j += 1
        out.append(zs[j] if j >= 0 else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--seed")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--now-ms", type=int)
    ap.add_argument("--start-ms", type=int)
    a = ap.parse_args()
    cp.START_MS = a.start_ms or cp.START_MS
    state = Path(a.state)
    out = state / "ext"
    out.mkdir(parents=True, exist_ok=True)
    now_ms = a.now_ms or int(time.time() * 1000)
    seed_p = out / "seed.json"
    if a.seed and not seed_p.exists():
        cp.atomic_write(seed_p, Path(a.seed).read_text(encoding="utf-8"))
    seed = json.loads(seed_p.read_text(encoding="utf-8"))
    errors = {}
    # 1 — alt stores (append-only), seeded once, then live
    alt_z = {}
    for s in ALTS:
        st = cp.load_store(out, s)
        if not st["kline"] and s in seed["alts"]:
            for k in ("ratio", "kline", "funding"):
                for t, v in seed["alts"][s][k].items():
                    cp.add(st[k], int(t), v)
        if not a.no_fetch:
            try:
                cp.fetch(st, s, now_ms)
            except Exception as e:  # network: keep the store, retry next run
                errors[s] = repr(e)[:200]
        cp.save_store(out, s, st)
        alt_z[s] = {r["t"]: r["z24"] for r in cp.frame(st, now_ms) if (r["t"] // H) % 24 == 0 and r["t"] >= cp.START_MS}
    btc = {r["t"]: r["z24"] for r in cp.frame(cp.load_store(state, "BTC"), now_ms) if (r["t"] // H) % 24 == 0 and r["t"] >= cp.START_MS}
    # 2 — daily series: seeded history before the lockbox + live values from it on
    days = [int(t) for t in seed["daily"]["days"]]
    last = (now_ms // DAY) * DAY
    d = days[-1] + DAY
    while d <= last:
        days.append(d)
        d += DAY
    nseed = len(seed["daily"]["days"])
    xb = seed["daily"]["btc_z24"] + [btc.get(t) for t in days[nseed:]]
    rz = {s: residual_z(seed["daily"]["alt_z24"][s] + [alt_z[s].get(t) for t in days[nseed:]], xb) for s in ALTS}
    share_l, share_s = [], []
    for i in range(len(days)):
        v = [rz[s][i] for s in ALTS if rz[s][i] is not None]
        share_l.append(sum(x > 0.5 for x in v) / len(v) if v else None)
        share_s.append(sum(x < -0.5 for x in v) / len(v) if v else None)
    fees = {int(k): v for k, v in seed["fee_obs"].items()}
    fee_p = out / "fees.json"
    if fee_p.exists():
        fees.update({int(k): v for k, v in json.loads(fee_p.read_text(encoding="utf-8")).items()})
    if not a.no_fetch:
        try:
            req = cp.urllib.request.Request(FEE_URL, headers={"User-Agent": "tradebotu-crowd-paper"})
            with cp.urllib.request.urlopen(req, timeout=30) as r:
                for row in json.loads(r.read())["values"]:
                    known = (int(row["x"]) * 1000 // DAY) * DAY + DAY  # day D usable at D+1 00:00
                    if known <= now_ms and known not in fees:
                        fees[known] = float(row["y"])
        except Exception as e:
            errors["fees"] = repr(e)[:200]
        cp.atomic_write(fee_p, json.dumps({str(k): v for k, v in sorted(fees.items()) if k > int(seed["daily"]["days"][-1])}))
    fz = fee_z_by_day(sorted(fees.items()), days)
    idx = {t: i for i, t in enumerate(days)}

    def mult_c(t, side):
        i = idx.get(t)
        if i is None or side == 0:
            return None
        series = share_l if side < 0 else share_s
        return m2(pct_last(series[:i + 1]))

    def mult_d(t):
        i = idx.get(t)
        return None if i is None else m2(pct_last(fz[:i + 1]))

    # 3 — ledger (same maker model and fills as legs A/B)
    legs = json.loads((state / "legs" / "legs.json").read_text(encoding="utf-8")) if (state / "legs" / "legs.json").exists() else {"days": []}
    dvt = {r["time"]: r["dvt_mult"] for r in legs.get("days", [])}
    fills = json.loads((state / "legs" / "fills.json").read_text(encoding="utf-8")) if (state / "legs" / "fills.json").exists() else {}
    log = state / "decisions.jsonl"
    dec = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    by_day = {}
    for x in dec:
        by_day.setdefault(x["time"], {})[x["symbol"]] = x
    data = {s: lg.series(state, s) for s in cp.SYMBOLS}
    prev = {(s, k): 0.0 for s in cp.SYMBOLS for k in LEGS}
    rows, ledger = [], {k: [] for k in LEGS}
    for day in sorted(by_day):
        if len(by_day[day]) < len(cp.SYMBOLS):
            break
        t = lg.ms_of(day)
        if day not in dvt:
            break  # legs A/B (fills, DVT) not ready for this day yet
        row = dict(time=day, C=0.0, D=0.0, E=0.0, H=0.0, status="DONE", mult={})
        for s in cp.SYMBOLS:
            close, fund = data[s]
            wa = by_day[day][s]["CROWD_MA200"] / 3
            side = (wa > 0) - (wa < 0)
            mc, md = mult_c(t, side), mult_d(t)
            mc = 1.0 if mc is None else mc
            md = 1.0 if md is None else md
            z = by_day[day][s].get("z24")
            wf = wa if z is not None and abs(z) >= lg.F1_THRESHOLD else 0.0  # leg F (CROWD-F1)
            w = dict(C=wa * mc, D=wa * md, E=wa * (mc + md) / 2 * dvt[day], H=wf * md * dvt[day])
            row["mult"][s] = dict(C=mc, D=md, E=round((mc + md) / 2 * dvt[day], 4), H=round((md if wf else 0.0) * dvt[day], 4))
            e, k, final, late = cp.span(by_day[day][s], lg.next_decision(by_day, day, s), now_ms)
            win = None if late else fills.get(f"{s}|{t}")
            P = close.get(e)
            done = final and P is not None and close.get(k) is not None and (late or win is not None)
            for leg in LEGS:
                net = None
                if done:
                    f = sum(fund.get(x, 0.0) for x in range(e + H, k + 1, H))
                    net = w[leg] * (close[k] / P - 1) - w[leg] * f - lg.cost(w[leg] - prev[(s, leg)], P, win)
                    row[leg] += net
                ledger[leg].append(dict(symbol=s, time=day, weight=round(w[leg], 4), status="DONE" if done else "PENDING",
                                        net_pct=None if net is None else round(net * 100, 4)))
                prev[(s, leg)] = w[leg]
            if not done:
                row["status"] = "PENDING"
        rows.append(row)
        if row["status"] != "DONE":
            break
    summary = {}
    for leg in LEGS:
        eq = peak = 1.0
        dd = 0.0
        for r in rows:
            if r["status"] == "DONE":
                eq *= 1 + r[leg]
                peak = max(peak, eq)
                dd = min(dd, eq / peak - 1)
        summary[leg] = dict(days=sum(r["status"] == "DONE" for r in rows), total_pct=round((eq - 1) * 100, 2), max_dd_pct=round(dd * 100, 2))
    notified = set(json.loads((out / "notified.json").read_text(encoding="utf-8"))) if (out / "notified.json").exists() else set()
    done_rows = [r for r in rows if r["status"] == "DONE"]
    for r in done_rows[:-1]:
        notified.add(r["time"][:10])
    tg = None
    if done_rows and done_rows[-1]["time"][:10] not in notified and not a.no_fetch and not a.no_telegram:
        r = done_rows[-1]
        btc_m = r["mult"]["BTC"]
        text = (f"TradeBOTU CROWD ek bacaklar | {r['time'][:10]} gunu bitti\n"
                f"C artik yayginlik: gun {cp.fmt_pct(r['C'] * 100)} | toplam {cp.fmt_pct(summary['C']['total_pct'])} | DD {summary['C']['max_dd_pct']:.2f}%\n"
                f"D BTC ucret: gun {cp.fmt_pct(r['D'] * 100)} | toplam {cp.fmt_pct(summary['D']['total_pct'])} | DD {summary['D']['max_dd_pct']:.2f}%\n"
                f"E birlesik: gun {cp.fmt_pct(r['E'] * 100)} | toplam {cp.fmt_pct(summary['E']['total_pct'])} | DD {summary['E']['max_dd_pct']:.2f}%\n"
                f"BTC carpanlari C x{btc_m['C']:.1f} D x{btc_m['D']:.1f} E x{btc_m['E']:.2f}\nPaper kayit: emir yok, anahtar yok.")
        tg = cp.telegram(text)
        if tg:
            notified.add(r["time"][:10])
    cp.atomic_write(out / "notified.json", json.dumps(sorted(notified)))
    res = dict(schema_version="crowd_paper_ext_v1", now=cp.iso(now_ms), errors=errors, summary=summary,
               telegram={True: "SENT", False: "FAILED_RETRY", None: "NONE"}[tg], days=rows, ledger=ledger,
               latest_inputs=dict(day=cp.iso(days[-1]), share_long=share_l[-1], share_short=share_s[-1], fee_z=fz[-1],
                                  alts_with_z=sum(rz[s][-1] is not None for s in ALTS)))
    cp.atomic_write(out / "ext.json", json.dumps(res, indent=1))
    print(json.dumps(dict(now=res["now"], summary=summary, errors=errors, telegram=res["telegram"], latest=res["latest_inputs"])))


if __name__ == "__main__":
    main()
