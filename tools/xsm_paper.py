"""XSM paper recorder: XSM_7D_K4 and XSM_ENS (42 sub-books) at zero portfolio weight. Public Binance data only: no keys, no orders.

Plan: analysis/reports/xsm_robust_20261123/PLAN_xsm_forward.md (commit dfdc3976, before any forward data).
Rules frozen from the research code:
  score at day d = r7 / sigma30 on daily closes (close at d = 1d kline opened d - 1); eligible = 30 closes present and 30-day median
  quote volume >= 10 M USD (binance_alts_study.eligible_mask / build_xs_momentum_weights); on the sub-book's weekday the top k long and
  the bottom k short at +-1/(2k), when at least 2k + 4 coins score.
  Each position is a 7-day leg from the open of kline d (smart_stops_study.simulate_leg_chandelier, fixed 50 % stop, taker 5 bps in and
  out, funding, 1 % delist penalty). Stop fill: first 1m bar crossing the level, a = min(level, open), fill = a - 0.5 * max(0, a - low)
  (long; short symmetric; xsm_stops_minute.minute_fill); daily level + 5 bps when minute data is missing.
  XSM_7D_K4 = (k 4, Sunday). XSM_ENS = k 3..8 x every weekday, daily net = mean of the 42 sub-books (no netting).
Modes: default = daily job (klines, decisions, funding, 1m on trigger days, ledger); --watch = one stop check (ticker every minute):
records the observed price, the minute bar and the top 20 book levels at the first crossing.
Python standard library only. Decisions and stop records are append-only.
Usage: python3 xsm_paper.py --state DIR [--watch] [--no-fetch] [--now-ms MS]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

API = "https://fapi.binance.com"
DAY = 86_400_000
TAKER, PEN, SLIP, STOP, MIN_VOL = 0.0005, 0.01, 0.0005, 0.50, 10e6
HORIZON, KEEP_DAYS, DECIDE_WINDOW = 7, 120, 6 * 3_600_000
BOOKS = {"XSM_7D_K4": [(4, 6)], "XSM_ENS": [(k, wd) for k in range(3, 9) for wd in range(7)]}


def weekday(d):
    return (d + 3) % 7  # day number since 1970-01-01 (a Thursday); Monday = 0 as in pandas


def iso(ms):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def get(path):
    req = urllib.request.Request(API + path, headers={"User-Agent": "tradebotu-xsm-paper"})
    with urllib.request.urlopen(req, timeout=30) as r:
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
def close_at(kl, t):
    r = kl.get(t - 1)
    return r[3] if r else None


def score(kl, d):
    """r7 / sigma30 at day d, or None when not eligible (kl: kline open day -> [o, h, l, c, quote volume])."""
    cs = [close_at(kl, t) for t in range(d - 29, d + 1)]
    if any(c is None for c in cs):
        return None
    if statistics.median(kl[t - 1][4] for t in range(d - 29, d + 1)) < MIN_VOL:
        return None
    prev = close_at(kl, d - 30)
    r1 = [(cs[i] / (cs[i - 1] if i else prev) - 1) for i in range(30) if (i or prev is not None)]
    if len(r1) < 20:
        return None
    sig = statistics.stdev(r1)
    s = (cs[-1] / cs[-8] - 1) / sig if sig > 0 else math.inf
    return s if math.isfinite(s) else None


def select(scores, k):
    """{symbol: signed weight}; ties broken by base-symbol order as pandas nlargest / nsmallest over sorted columns."""
    if len(scores) < 2 * k + 4:
        return {}
    base = lambda s: s[:-4] if s.endswith("USDT") else s  # noqa: E731
    top = sorted(scores, key=lambda s: (-scores[s], base(s)))[:k]
    bot = sorted(scores, key=lambda s: (scores[s], base(s)))[:k]
    w = {s: -1.0 / (2 * k) for s in bot}
    w.update({s: 1.0 / (2 * k) for s in top})
    return w


def minute_fill(bars, side, lvl, bound=False):
    """bars: [[open_ms, o, h, l, c], ...]; first bar crossing the level."""
    for _, o, h, lo, _c in bars:
        if side > 0 and lo <= lvl:
            a = min(lvl, o)
            return lo if bound else a - 0.5 * max(0.0, a - lo)
        if side < 0 and h >= lvl:
            a = max(lvl, o)
            return h if bound else a + 0.5 * max(0.0, h - a)
    return None


def leg(kl, fund, d0, side, fill=None, last_final=None):
    """Daily net per unit weight of one 7-day leg ({kline open day: net}, how, stop info). fill(t, level) -> minute fill or None."""
    if d0 not in kl:
        return {}, "missing", None
    entry = kl[d0][0]
    lvl = entry * (1 - STOP) if side > 0 else entry * (1 + STOP)
    pc, rows, how, info = entry, {}, "time", None
    for i in range(HORIZON):
        t = d0 + i
        if last_final is not None and t > last_final:
            return rows, "open", info
        if t not in kl:
            how = "delist"
            if rows:
                rows[max(rows)] -= PEN
            break
        o, h, lo, c = kl[t][:4]
        gap = i > 0 and (o <= lvl if side > 0 else o >= lvl)
        hit = gap or (lo <= lvl if side > 0 else h >= lvl)
        px, slip = c, 0.0
        if hit:
            px = (min(o, lvl) if side > 0 else max(o, lvl)) if gap else lvl
            m = fill(t, lvl) if fill else None
            if m is None:
                slip = SLIP
            info = dict(day=t, level=lvl, daily_px=px, minute_fill=m)
            px = m if m is not None else px
        net = side * (px / pc - 1) - side * fund.get(t, 0.0) - (TAKER if i == 0 else 0.0)
        if hit:
            rows[t] = net - TAKER - slip
            how = "stop"
            break
        rows[t] = net
        pc = c
    if not rows:
        return {}, "missing", None
    if how == "time":
        rows[max(rows)] -= TAKER
    return rows, how, info


# ---------- state ----------
class Store:
    def __init__(self, state):
        self.dir = Path(state) / "xsm_paper"
        for sub in ("klines", "funding", "m1"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.decisions = self.dir / "decisions.jsonl"
        self.stops = self.dir / "stops.jsonl"

    def kl(self, sym):
        return {int(t): v for t, v in read_json(self.dir / "klines" / f"{sym}.json", {}).items()}

    def save_kl(self, sym, kl):
        lo = max(kl) - KEEP_DAYS if kl else 0
        atomic_write(self.dir / "klines" / f"{sym}.json", json.dumps({str(t): kl[t] for t in sorted(kl) if t >= lo}, separators=(",", ":")))

    def fund(self, sym):
        """{kline open day t: sum of settlements in (t, t + 1]}"""
        raw = read_json(self.dir / "funding" / f"{sym}.json", {})
        out = {}
        for ms, r in raw.items():
            t = (int(ms) - 1) // DAY
            out[t] = out.get(t, 0.0) + r
        return out

    def m1(self, sym, t):
        return read_json(self.dir / "m1" / f"{sym}_{t}.json", None)


EXCLUDE = {"PAXGUSDT", "XAUTUSDT"}  # as tools/binance_um_1d_download.py (research universe: gold tokens out, ASCII symbols only)


def universe(info):
    return sorted(s["symbol"] for s in info["symbols"]
                  if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"
                  and s["symbol"].isascii() and s["symbol"] not in EXCLUDE)


def symbols():
    return universe(get("/fapi/v1/exchangeInfo"))


def update_klines(st, syms, now_ms):
    """Closed daily klines only (append-only per open day)."""
    n = 0
    for sym in syms:
        kl = st.kl(sym)
        last_closed = now_ms // DAY - 1
        if kl and max(kl) >= last_closed:
            continue
        limit = 45 if not kl else min(45, last_closed - max(kl) + 2)
        for r in get(f"/fapi/v1/klines?symbol={sym}&interval=1d&limit={limit}"):
            t = r[0] // DAY
            if (t + 1) * DAY <= now_ms and t not in kl:
                kl[t] = [float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])]
                n += 1
        st.save_kl(sym, kl)
        time.sleep(0.1)  # ~600 symbols: stay far below the 2400 weight / min limit (418 bans)
    return n


def update_funding(st, syms):
    for sym in syms:
        p = st.dir / "funding" / f"{sym}.json"
        raw = read_json(p, {})
        start = max((int(x) for x in raw), default=(int(time.time() * 1000) - 30 * DAY))
        for x in get(f"/fapi/v1/fundingRate?symbol={sym}&startTime={start + 1}&limit=1000"):
            raw.setdefault(str(x["fundingTime"]), float(x["fundingRate"]))
        atomic_write(p, json.dumps(raw, separators=(",", ":")))


def decide(st, syms, now_ms, fetch=True):
    """Log every sub-book whose weekday is today, once, within the decision window."""
    D = now_ms // DAY
    done = {(r["sub"], r["day"]) for r in read_jsonl(st.decisions)}
    subs = sorted({(k, wd) for v in BOOKS.values() for k, wd in v if wd == weekday(D) and (f"K{k}_W{wd}", D) not in done})
    if not subs:
        return 0
    if now_ms - D * DAY > DECIDE_WINDOW:
        for k, wd in subs:
            append_jsonl(st.decisions, dict(sub=f"K{k}_W{wd}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms), missed=True, legs={}))
        return 0
    KL = {s: st.kl(s) for s in syms}
    if any(D - 1 not in kl for kl in KL.values() if kl and max(kl) >= D - 3):
        return 0  # yesterday's kline not stored yet for some live symbol: wait for the next run
    scores = {s: x for s, kl in KL.items() if (x := score(kl, D)) is not None}
    opens = {}
    for k, wd in subs:
        w = select(scores, k)
        for s in w:
            if fetch and s not in opens:
                r = get(f"/fapi/v1/klines?symbol={s}&interval=1d&startTime={D * DAY}&limit=1")
                opens[s] = float(r[0][1]) if r and r[0][0] == D * DAY else None
        append_jsonl(st.decisions, dict(sub=f"K{k}_W{wd}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms), n_scored=len(scores),
                                        legs={s: dict(w=x, open=opens.get(s)) for s, x in w.items()}))
    return len(subs)


def open_legs(st, now_ms):
    D = now_ms // DAY
    seen = {(r["sub"], r["day0"], r["sym"]) for r in read_jsonl(st.stops)}
    for r in read_jsonl(st.decisions):
        if r.get("missed") or not (r["day"] <= D < r["day"] + HORIZON):
            continue
        for s, x in r["legs"].items():
            if x.get("open") and (r["sub"], r["day"], s) not in seen:
                side = 1.0 if x["w"] > 0 else -1.0
                yield r["sub"], r["day"], s, side, x["open"] * (1 - STOP) if side > 0 else x["open"] * (1 + STOP)


def watch(st, now_ms):
    legs = list(open_legs(st, now_ms))
    if not legs:
        return 0
    px = {x["symbol"]: float(x["price"]) for x in get("/fapi/v1/ticker/price")}
    n = 0
    for sub, d0, s, side, lvl in legs:
        p = px.get(s)
        if p is None or not (p <= lvl if side > 0 else p >= lvl):
            continue
        m = now_ms // 60_000 * 60_000
        bar = get(f"/fapi/v1/klines?symbol={s}&interval=1m&startTime={m - 60_000}&limit=2")
        book = get(f"/fapi/v1/depth?symbol={s}&limit=20")
        append_jsonl(st.stops, dict(sub=sub, day0=d0, sym=s, side=side, level=lvl, price=p, at=iso(now_ms), at_ms=now_ms,
                                    slip_bps=round(side * (lvl - p) / lvl * 1e4, 1), bars=bar, bids=book.get("bids"), asks=book.get("asks")))
        n += 1
    return n


def fetch_m1(st, sym, t):
    p = st.dir / "m1" / f"{sym}_{t}.json"
    if p.exists():
        return
    rows = []
    for start in (t * DAY, t * DAY + 1000 * 60_000):
        rows += [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4])] for r in
                 get(f"/fapi/v1/klines?symbol={sym}&interval=1m&startTime={start}&limit={1000 if start == t * DAY else 440}")]
    atomic_write(p, json.dumps(rows, separators=(",", ":")))


def ledger(st, now_ms, fetch=True):
    """Recompute both books from decisions + stored data. Day t is final once its kline is stored."""
    last_final = now_ms // DAY - 1
    stops_obs = {(r["sub"], r["day0"], r["sym"]): r for r in read_jsonl(st.stops)}
    cache, fcache = {}, {}
    sub_pnl, events = {}, []
    for r in read_jsonl(st.decisions):
        if r.get("missed"):
            continue
        for s, x in r["legs"].items():
            kl = cache.setdefault(s, st.kl(s))
            fd = fcache.setdefault(s, st.fund(s))
            side = 1.0 if x["w"] > 0 else -1.0

            def mfill(t, lvl, s=s, side=side):
                if fetch and t <= last_final:
                    try:
                        fetch_m1(st, s, t)
                    except Exception:  # noqa: BLE001  network: fall back to the daily model for now, retried next run
                        return None
                bars = st.m1(s, t)
                return minute_fill(bars, side, lvl) if bars else None

            rows, how, info = leg(kl, fd, r["day"], side, mfill, last_final)
            obs = stops_obs.get((r["sub"], r["day"], s))
            if info:
                events.append(dict(sub=r["sub"], day0=r["day"], sym=s, side=side, how=how, **info,
                                   watcher_price=obs["price"] if obs else None, watcher_at=obs["at"] if obs else None))
            sp = sub_pnl.setdefault(r["sub"], {})
            for t, v in rows.items():
                sp[t] = sp.get(t, 0.0) + abs(x["w"]) * v
    out = dict(now=iso(now_ms), last_final_day=iso(last_final * DAY)[:10], books={}, stop_events=events)
    for name, subs in BOOKS.items():
        keys = [f"K{k}_W{wd}" for k, wd in subs]
        days = sorted({t for kk in keys for t in sub_pnl.get(kk, {}) if t <= last_final})
        eq, peak, dd, rows = 1.0, 1.0, 0.0, []
        for t in days:
            v = sum(sub_pnl.get(kk, {}).get(t, 0.0) for kk in keys) / len(keys)
            eq *= 1 + v
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
            rows.append(dict(day=iso(t * DAY)[:10], net=round(v, 6), equity=round(eq, 6)))
        out["books"][name] = dict(days=len(rows), equity=round(eq, 6), max_dd=round(dd, 4), half_scale_dd=round(dd * 0.5, 4), daily=rows)
    atomic_write(st.dir / "ledger.json", json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args(argv)
    now = a.now_ms or int(time.time() * 1000)
    st = Store(a.state)
    if a.watch:
        print(json.dumps(dict(now=iso(now), stops=watch(st, now))))
        return 0
    status = dict(now=iso(now), errors=[])
    if not a.no_fetch:
        syms = symbols()
        held = sorted({s for r in read_jsonl(st.decisions) if not r.get("missed") and r["day"] >= now // DAY - HORIZON - 1 for s in r["legs"]})
        status["klines_added"] = update_klines(st, sorted(set(syms) | set(held)), now)
        status["decided_subs"] = decide(st, syms, now)
        try:
            update_funding(st, held)
        except Exception as e:  # noqa: BLE001
            status["errors"].append(f"funding: {e}")
    lg = ledger(st, now, fetch=not a.no_fetch)
    status["books"] = {k: {x: v[x] for x in ("days", "equity", "max_dd")} for k, v in lg["books"].items()}
    status["stop_events"] = len(lg["stop_events"])
    atomic_write(st.dir / "run_status.json", json.dumps(status, indent=1))
    print(json.dumps(status))
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
