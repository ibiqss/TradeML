"""Unlock short forward paper recorder (UNLOCK_P1_PRE, V0 + V1) at zero weight. Public data only: no keys, no orders.

Plan: analysis/reports/unlocks_wave2_20261125/PLAN_unlock_forward.md (commits c99e73f0, a76d09d0; before any forward data).
Rules frozen from the research code (tools/unlocks_wave2_study.py, tools/unlocks_shape.py):
  event   DefiLlama emissions/<slug> documentedData cumulative total, step-over-step relative increase >= 1 %, 14-day dedup
          (unlock_events_fast, incl. its alignment quirk: a day missing in any allocation is NaN, then ffill).
  PIT     an event on day T is traded only if it appears in a calendar copy fetched on a UTC day before T - 6 (copy every day 00:15).
  filters perp first daily bar <= T - 61; median quote volume of bars [T - 40, T - 11] >= 10 M (>= 20 bars);
          beta = OLS of daily returns over bars [T - 70, T - 11] (>= 40 pairs), beta >= 0.
  trade   short coin, long beta x BTC; entry at the decision minute's 1m open on day T - 6, exit at the 1m open of T 00:00;
          cost (1 + beta) x 2 x 5 bps (+ measured bucket cost reported apart); funding settlements in (T - 6 00:00, T 00:00];
          perp gone at exit -> last stored daily close + 1 % penalty.
  V1      scale min(1, 0.05 / sigma30); sigma30 = stdev of the last 30 daily close returns before T - 6 (>= 20, else scale 1).
  book    per day weight min(0.25, 1 / active events).
Files (append-only): calendar/<date>.json (one copy per UTC day), decisions.jsonl, exits.jsonl; ledger.json is recomputed each run.
Python standard library only.
Usage: python3 unlock_paper.py --state DIR [--universe FILE] [--no-fetch] [--now-ms MS]
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://fapi.binance.com"
LLAMA = "https://defillama-datasets.llama.fi/emissions/{slug}"
DAY, MIN = 86_400_000, 60_000
THR, DEDUP, LEAD = 0.01, 14, 6
TAKER, PEN, MIN_VOL, VOL_REF, POS_W = 0.0005, 0.01, 10e6, 0.05, 0.25
DECIDE_WINDOW = 6 * 3_600_000
CAL_BACK, CAL_FWD = 30, 120  # days kept around the copy day in each calendar copy
HEDGE = "BTCUSDT"
LOT_SIZES = (200.0, 1000.0)
DEFAULT_FILTERS = {"BTCUSDT": (0.001, 0.001, 50.0), "ETHUSDT": (0.001, 0.001, 20.0)}
ALT_DEFAULT_FILTER = (0.001, 0.001, 5.0)


def parse_exchange_filters(info):
    out = {}
    for s in info.get("symbols", []):
        sym = s.get("symbol")
        if not sym:
            continue
        step, min_qty, min_not = DEFAULT_FILTERS.get(sym, ALT_DEFAULT_FILTER)
        for f in s.get("filters", []):
            ft = f.get("filterType")
            if ft == "LOT_SIZE":
                step = float(f.get("stepSize") or step)
                min_qty = float(f.get("minQty") or min_qty)
            elif ft == "MIN_NOTIONAL":
                min_not = float(f.get("notional") or f.get("minNotional") or min_not)
        out[sym] = [step, min_qty, min_not]
    return out


def symbol_filter(filters, sym):
    v = (filters or {}).get(sym)
    if v and len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    return DEFAULT_FILTERS.get(sym, ALT_DEFAULT_FILTER)


def target_qty(w, eq, px, flt):
    if not w or not px or px <= 0 or eq <= 0:
        return 0.0
    step, min_qty, min_notional = flt
    notional = abs(w) * eq
    q = round(math.floor(notional / px / step + 0.5) * step, 8)
    if q * px < min_notional or q < min_qty or q * px > 2.0 * notional:
        return 0.0
    return math.copysign(q, w)


def iso(ms):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def dstr(d):
    return iso(d * DAY)[:10]


def get(url, ua="tradebotu-unlock-paper", timeout=60):
    req = urllib.request.Request(url if url.startswith("http") else API + url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


# ---------- rule (pure) ----------
def unlock_events(raw, thr=THR, dedup=DEDUP):
    """[(day number, relative increase)]; exact port of unlocks_wave2_study.unlock_events_fast."""
    doc = (raw.get("documentedData") or {}).get("data") or []
    tot, n_alloc = {}, 0
    for a in doc:
        pts = a.get("data") or []
        if not pts:
            continue
        x = {}
        for r in pts:
            x[int(r["timestamp"]) // 86_400] = float(r.get("unlocked") or 0.0)  # groupby(day).last()
        if n_alloc == 0:
            tot = dict(x)
        else:  # Series.add(fill_value=NaN): a day missing on either side becomes NaN
            tot = {d: (tot[d] + x[d] if d in tot and d in x and tot[d] is not None else None) for d in set(tot) | set(x)}
        n_alloc += 1
    if not tot:
        return []
    days = sorted(tot)
    vals, last_v = [], None
    for d in days:  # ffill then fillna(0)
        v = tot[d]
        if v is not None and not math.isnan(v):
            last_v = v
        vals.append(last_v if last_v is not None else 0.0)
    ev, last = [], None
    for i in range(1, len(days)):
        prev = vals[i - 1]
        if prev > 0:
            rel = (vals[i] - prev) / prev
            if math.isfinite(rel) and rel >= thr and (last is None or days[i] >= last + dedup):
                ev.append((days[i], rel))
                last = days[i]
    return ev


def rets(kl):
    """Research labels (close series at open day + 1, pct_change().shift(-1) over stored rows): the return from the close of
    stored bar k to the close of the next stored bar is labelled open day(k) + 1; without gaps that is the open day of the later bar."""
    ds = sorted(kl)
    return {ds[i - 1] + 1: kl[ds[i]][3] / kl[ds[i - 1]][3] - 1 for i in range(1, len(ds))}


def med_qvol(kl, T):
    w = [kl[d][4] for d in range(T - 40, T - 10) if d in kl]
    return statistics.median(w) if len(w) >= 20 else None


def beta(kl_c, kl_h, T):
    rc_, rh_ = rets(kl_c), rets(kl_h)
    pairs = [(rc_[d], rh_[d]) for d in range(T - 70, T - 10) if d in rc_ and d in rh_]
    if len(pairs) < 40:
        return None
    c, b = [p[0] for p in pairs], [p[1] for p in pairs]
    vb = statistics.variance(b)
    if not vb > 0:
        return None
    mc, mb = statistics.fmean(c), statistics.fmean(b)
    return sum((x - mc) * (y - mb) for x, y in zip(c, b)) / (len(c) - 1) / vb


def sigma30(kl, T):
    ds = [d for d in sorted(kl) if d < T - LEAD]
    r = [kl[ds[i]][3] / kl[ds[i - 1]][3] - 1 for i in range(1, len(ds))][-30:]
    return statistics.stdev(r) if len(r) >= 20 else None


def v1_scale(sig):
    return min(1.0, VOL_REF / sig) if sig and sig > 0 else 1.0


def bucket_side(qv):
    return 0.00113 if qv < 10e6 else 0.00085 if qv < 30e6 else 0.00080 if qv < 100e6 else 0.00067


def filters(kl_c, kl_h, T):
    """(reason or None, info). Same order as collect_events_universe: listing age, liquidity, beta."""
    if not kl_c or min(kl_c) > T - 61:
        return "listing_too_recent", {}
    qv = med_qvol(kl_c, T)
    if qv is None or qv < MIN_VOL:
        return "liquidity", dict(qvol=qv)
    b = beta(kl_c, kl_h, T)
    if b is None or b < 0:
        return "beta", dict(qvol=qv, beta=b)
    sig = sigma30(kl_c, T)
    return None, dict(qvol=qv, beta=b, sigma30=sig, v1=v1_scale(sig))


def fund_sum(fund, t0, t1):
    """Settlements with minute-rounded time in (t0, t1]."""
    return sum(r for ms, r in fund.items() if t0 < (int(ms) + MIN // 2) // MIN * MIN <= t1)


def trade(dec, ex, fund_c, fund_h):
    """Net of one closed event (V0 per unit, V1 = V0 x scale)."""
    b, e0, e1 = dec["beta"], dec["entry_ms"], ex["exit_ms"]
    gross = -(ex["p_c1"] / dec["p_c0"] - 1) + b * (ex["p_h1"] / dec["p_h0"] - 1)
    fn = fund_sum(fund_c, e0, e1) - b * fund_sum(fund_h, e0, e1)
    pen = PEN if ex.get("delisted") else 0.0
    cost = (1 + abs(b)) * 2 * TAKER + pen
    cost_b = 2 * (bucket_side(dec["qvol"]) + abs(b) * TAKER) + pen
    net = gross + fn - cost
    return dict(gross=gross, fund_net=fn, cost=cost, net=net, net_bucket=gross + fn - cost_b, net_v1=net * dec["v1"])


# ---------- state ----------
class Store:
    def __init__(self, state):
        self.dir = Path(state) / "unlock_paper"
        for sub in ("calendar", "klines", "funding"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.decisions = self.dir / "decisions.jsonl"
        self.exits = self.dir / "exits.jsonl"

    def cal(self, d):
        return read_json(self.dir / "calendar" / f"{dstr(d)}.json", None)

    def cal_days(self):
        out = []
        for p in self.dir.glob("calendar/*.json"):
            y, m, dd = (int(x) for x in p.stem.split("-"))
            out.append(calendar.timegm((y, m, dd, 0, 0, 0)) // 86_400)
        return sorted(out)

    def kl(self, sym):
        return {int(t): v for t, v in read_json(self.dir / "klines" / f"{sym}.json", {}).items()}

    def save_kl(self, sym, kl):
        atomic_write(self.dir / "klines" / f"{sym}.json", json.dumps({str(t): kl[t] for t in sorted(kl)}, separators=(",", ":")))

    def fund(self, sym):
        return read_json(self.dir / "funding" / f"{sym}.json", {})

    def filters(self):
        return read_json(self.dir / "filters.json", {})

    def save_filters(self, flts):
        cur = self.filters()
        cur.update(flts)
        atomic_write(self.dir / "filters.json", json.dumps(cur, separators=(",", ":")))


def fetch_calendar(st, universe, now_ms):
    """Today's calendar copy: upcoming / recent events per coin. Failed slugs are retried on the next run of the same day."""
    D = now_ms // DAY
    p = st.dir / "calendar" / f"{dstr(D)}.json"
    cal = read_json(p, dict(day=D, coins={}))
    todo = [s for s in sorted(universe) if not cal["coins"].get(s, {}).get("ok")]
    for sym in todo:
        slug = universe[sym]
        try:
            raw = get(LLAMA.format(slug=slug), ua="tradebotu-research", timeout=60)
            ev = [[d, round(v, 6)] for d, v in unlock_events(raw) if D - CAL_BACK <= d <= D + CAL_FWD]
            cal["coins"][sym] = dict(slug=slug, ok=True, at=iso(int(time.time() * 1000)), events=ev)
        except Exception as e:  # noqa: BLE001
            cal["coins"][sym] = dict(slug=slug, ok=False, error=str(e)[:200])
        time.sleep(0.2)
    atomic_write(p, json.dumps(cal, separators=(",", ":")))
    return sum(1 for v in cal["coins"].values() if v.get("ok")), len(universe)


def candidates(st, D):
    """Events with T = D + 6: (sym, T, first copy day it was seen, seen in today's copy, PIT ok)."""
    seen, today = {}, set()
    for c in st.cal_days():
        if c > D:
            continue
        cal = st.cal(c)
        for sym, v in cal["coins"].items():
            for d, _ in v.get("events", []):
                if d == D + LEAD:
                    if c < D:
                        seen.setdefault(sym, c)
                    else:
                        today.add(sym)
    out = [(s, D + LEAD, c, s in today, True) for s, c in seen.items()]
    out += [(s, D + LEAD, D, True, False) for s in today - set(seen)]
    return sorted(out)


def daily_klines(sym, limit=100, now_ms=None):
    rows = get(f"/fapi/v1/klines?symbol={sym}&interval=1d&limit={limit}")
    now_ms = now_ms or int(time.time() * 1000)
    return {r[0] // DAY: [float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])] for r in rows if r[0] + DAY <= now_ms}


def minute_open(sym, ms):
    r = get(f"/fapi/v1/klines?symbol={sym}&interval=1m&startTime={ms}&limit=1")
    return float(r[0][1]) if r and r[0][0] == ms else None


def trading(info):
    return {s["symbol"] for s in info["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"}


def decide(st, now_ms, live):
    D = now_ms // DAY
    done = {(r["sym"], r["T"]) for r in read_jsonl(st.decisions)}
    cands = [c for c in candidates(st, D) if (c[0], c[1]) not in done]
    if not cands:
        return 0
    late = now_ms - D * DAY > DECIDE_WINDOW
    kl_h = daily_klines(HEDGE, now_ms=now_ms) if not late else {}
    n = 0
    for sym, T, first, in_today, pit in cands:
        row = dict(sym=sym, T=T, T_date=dstr(T), decided_at=iso(now_ms), first_seen=dstr(first), in_today_copy=in_today, pit=pit)
        if not pit:
            row["status"] = "skip_not_pit"
        elif late:
            row["status"] = "missed"
        elif f"{sym}USDT" not in live:
            row["status"] = "skip_no_perp"
        else:
            kl_c = daily_klines(f"{sym}USDT", now_ms=now_ms)
            if D - 1 not in kl_c or D - 1 not in kl_h:
                continue  # yesterday's bar not available yet: next hourly run
            why, info = filters(kl_c, kl_h, T)
            row.update(info)
            if why:
                row["status"] = f"skip_{why}"
            else:
                m = now_ms // MIN * MIN
                pc, ph = minute_open(f"{sym}USDT", m), minute_open(HEDGE, m)
                if pc is None or ph is None:
                    continue
                row.update(status="entered", entry_ms=m, entry=iso(m), p_c0=pc, p_h0=ph)
                st.save_kl(f"{sym}USDT", {**st.kl(f"{sym}USDT"), **kl_c})
        append_jsonl(st.decisions, row)
        n += 1
    if kl_h:
        st.save_kl(HEDGE, {**st.kl(HEDGE), **kl_h})
    return n


def entered(st):
    return [r for r in read_jsonl(st.decisions) if r["status"] == "entered"]


def do_exits(st, now_ms, live):
    closed = {(r["sym"], r["T"]) for r in read_jsonl(st.exits)}
    n = 0
    for r in entered(st):
        if (r["sym"], r["T"]) in closed or now_ms < r["T"] * DAY:
            continue
        sym, ms = f"{r['sym']}USDT", r["T"] * DAY
        ph = minute_open(HEDGE, ms)
        pc = minute_open(sym, ms) if sym in live else None
        row = dict(sym=r["sym"], T=r["T"], exit_ms=ms, exit=iso(ms), p_h1=ph, p_c1=pc, delisted=False, recorded_at=iso(now_ms))
        if ph is None:
            continue
        if pc is None:
            kl = st.kl(sym)
            last = max((d for d in kl if d < r["T"]), default=None)
            if last is None or sym in live:
                continue  # listed but bar not published yet: retry
            kh = st.kl(HEDGE)
            if last not in kh:
                continue
            row.update(p_c1=kl[last][3], p_h1=kh[last][3], delisted=True, exit_ms=(last + 1) * DAY, exit=iso((last + 1) * DAY))
        append_jsonl(st.exits, row)
        n += 1
    return n


def update_held(st, now_ms, live):
    """Daily klines + funding for open / recent events and BTC (mark-to-market, funding, delist fallback)."""
    syms = {f"{r['sym']}USDT" for r in entered(st) if r["T"] >= now_ms // DAY - 3}
    errs = []
    for sym in sorted(syms | {HEDGE}):
        if sym not in live:
            continue
        try:
            st.save_kl(sym, {**st.kl(sym), **daily_klines(sym, limit=15, now_ms=now_ms)})
            p = st.dir / "funding" / f"{sym}.json"
            raw = read_json(p, {})
            start = max((int(x) for x in raw), default=now_ms - 15 * DAY)
            for x in get(f"/fapi/v1/fundingRate?symbol={sym}&startTime={start + 1}&limit=1000"):
                raw.setdefault(str(x["fundingTime"]), float(x["fundingRate"]))
            atomic_write(p, json.dumps(raw, separators=(",", ":")))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{sym}: {e}")
    return errs


def day_t(nets, days):
    """t-stat of per-event net with events clustered by entry day."""
    by = {}
    for v, d in zip(nets, days):
        by.setdefault(d, []).append(v)
    m = [statistics.fmean(x) for x in by.values()]
    if len(m) < 3:
        return None
    s = statistics.stdev(m)
    return statistics.fmean(m) / (s / math.sqrt(len(m))) if s > 0 else None


def ledger(st, now_ms):
    ex = {(r["sym"], r["T"]): r for r in read_jsonl(st.exits)}
    fh = st.fund(HEDGE)
    kl_h = st.kl(HEDGE)
    events, book, book_lot = [], {}, {}
    for r in entered(st):
        e = ex.get((r["sym"], r["T"]))
        fc = st.fund(f"{r['sym']}USDT")
        row = dict(sym=r["sym"], T=r["T_date"], beta=round(r["beta"], 4), v1=round(r["v1"], 4), qvol_m=round(r["qvol"] / 1e6, 1), closed=bool(e))
        if e:
            row.update({k: round(v, 6) for k, v in trade(r, e, fc, fh).items()}, delisted=e["delisted"])
        events.append(row)
        # daily mark-to-market (linear in entry prices, sums to the event gross); funding by settlement day; costs on entry / exit days
        kl_c = st.kl(f"{r['sym']}USDT")
        e1 = e["exit_ms"] if e else None
        pc, ph = r["p_c0"], r["p_h0"]
        d0 = r["entry_ms"] // DAY
        for d in range(d0, (e1 // DAY) if e1 else (now_ms // DAY)):
            last_day = e1 is not None and d == e1 // DAY - 1
            if last_day:
                c1, h1 = e["p_c1"], e["p_h1"]
            elif d in kl_c and d in kl_h and (d + 1) * DAY <= now_ms:
                c1, h1 = kl_c[d][3], kl_h[d][3]
            else:
                break
            step_c = -(c1 - pc) / r["p_c0"] + fund_sum(fc, d * DAY, (d + 1) * DAY)
            step_h = (h1 - ph) / r["p_h0"] - fund_sum(fh, d * DAY, (d + 1) * DAY)
            if d == d0:
                step_c -= TAKER
                step_h -= TAKER
            if last_day:
                step_c -= TAKER + (PEN if e["delisted"] else 0.0)
                step_h -= TAKER
            step = step_c + r["beta"] * step_h
            book.setdefault(d, []).append((step, r["v1"]))
            book_lot.setdefault(d, []).append((f"{r['sym']}USDT", step_c, step_h, r["p_c0"], r["p_h0"], r["beta"], r["v1"]))
            pc, ph = c1, h1
            if last_day:
                break
    curves, lots = {}, {}
    flts = st.filters()
    for name, use_v1 in (("V0", False), ("V1", True)):
        eq, peak, dd, rows = 1.0, 1.0, 0.0, []
        for d in sorted(book):
            w = min(POS_W, 1.0 / len(book[d]))
            v = w * sum(s * (sc if use_v1 else 1.0) for s, sc in book[d])
            eq *= 1 + v
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
            rows.append(dict(day=dstr(d), net=round(v, 6), equity=round(eq, 6), active=len(book[d])))
        curves[name] = dict(days=len(rows), equity=round(eq, 6), max_dd=round(dd, 4), daily=rows)
        lot_key = f"UNLOCK_{name}"
        lots[lot_key] = {}
        for start_eq in LOT_SIZES:
            leq, lpk, ldd = float(start_eq), float(start_eq), 0.0
            skipped, total_ed = 0, 0
            for d in sorted(book_lot):
                evs = book_lot[d]
                w = min(POS_W, 1.0 / len(evs))
                day_net = 0.0
                for sym_u, sc_s, sh_s, pc0, ph0, beta, v1 in evs:
                    total_ed += 1
                    sc = v1 if use_v1 else 1.0
                    q_c = target_qty(-w * sc, leq, pc0, symbol_filter(flts, sym_u))
                    q_h = target_qty(w * sc * beta, leq, ph0, symbol_filter(flts, HEDGE)) if beta > 0 else 0.0
                    if not q_c or (beta > 0 and not q_h):
                        skipped += 1
                        continue
                    day_net += (abs(q_c) * pc0 / leq) * sc_s + (abs(q_h) * ph0 / leq) * sh_s
                leq = max(0.0, leq * (1.0 + day_net))
                lpk = max(lpk, leq)
                ldd = min(ldd, (leq / lpk - 1.0) if lpk > 0 else -1.0)
            tot_pct = (leq / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
            lots[lot_key][str(int(start_eq))] = dict(
                start=start_eq, equity=round(leq, 2), total_pct=round(tot_pct, 2), max_dd_pct=round(ldd * 100.0, 2),
                days=len(book_lot), skipped_event_days=skipped, total_event_days=total_ed,
            )
    cl = [x for x in events if x["closed"]]
    summ = dict(closed=len(cl), open=len(events) - len(cl))
    if cl:
        nets = [x["net"] for x in cl]
        summ.update(mean_v0=round(statistics.fmean(nets), 5), mean_v1=round(statistics.fmean(x["net_v1"] for x in cl), 5),
                    mean_bucket=round(statistics.fmean(x["net_bucket"] for x in cl), 5), hit=round(sum(v > 0 for v in nets) / len(nets), 3),
                    t_day=day_t(nets, [x["T"] for x in cl]), mean_fund=round(statistics.fmean(x["fund_net"] for x in cl), 5))
    decs = read_jsonl(st.decisions)
    status_counts = {}
    for r in decs:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    out = dict(now=iso(now_ms), plan="analysis/reports/unlocks_wave2_20261125/PLAN_unlock_forward.md", summary=summ,
               decisions=status_counts, calendar_dropped=sum(1 for r in decs if r["status"] == "entered" and not r.get("in_today_copy")),
               books={k: {x: v[x] for x in ("days", "equity", "max_dd")} for k, v in curves.items()}, lots=lots, events=events, daily=curves)
    atomic_write(st.dir / "ledger.json", json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--universe", default=str(Path(__file__).with_name("unlock_paper_universe.json")))
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args(argv)
    now = a.now_ms or int(time.time() * 1000)
    st = Store(a.state)
    status = dict(now=iso(now), errors=[])
    if not a.no_fetch:
        uni = read_json(Path(a.universe), {})["slugs"]
        for step, fn in (("calendar", lambda: fetch_calendar(st, uni, now)),):
            try:
                status[step] = fn()
            except Exception as e:  # noqa: BLE001
                status["errors"].append(f"{step}: {e}")
        try:
            info = get("/fapi/v1/exchangeInfo")
            live = trading(info)
            st.save_filters(parse_exchange_filters(info))
            status["decided"] = decide(st, now, live)
            status["exits"] = do_exits(st, now, live)
            status["errors"] += update_held(st, now, live)
        except Exception as e:  # noqa: BLE001
            status["errors"].append(f"binance: {e}")
    lg = ledger(st, now)
    status.update(summary=lg["summary"], books=lg["books"], decisions=lg["decisions"])
    cal = st.cal(now // DAY)
    if cal is not None:
        bad = [s for s, v in cal["coins"].items() if not v.get("ok")]
        status["calendar_failed"] = len(bad)
        if len(bad) > 20:
            status["errors"].append(f"calendar: {len(bad)} slugs failed")
    atomic_write(st.dir / "run_status.json", json.dumps(status, indent=1))
    print(json.dumps(status))
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
