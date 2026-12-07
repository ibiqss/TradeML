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
TAKER, MAKER_TP, PEN, SLIP, STOP, MIN_VOL = 0.0005, 0.00018, 0.01, 0.0005, 0.50, 10e6
INTRADAY_FUND_FRAC = 0.5
SPIKE_MULT, SPIKE_LO, SPIKE_HI, SPIKE_THROUGH_BPS = 3.0, 0.10, 0.45, 0.0050
HORIZON, KEEP_DAYS, DECIDE_WINDOW = 7, 120, 6 * 3_600_000
BOOKS = {"XSM_7D_K4": [(4, 6)], "XSM_ENS": [(k, wd) for k in range(3, 9) for wd in range(7)]}
SPIKE_BOOKS = {
    "XSM_7D_K4_SPK30": ([(4, 6)], "maker"),
    "XSM_ALL7_SPK30": ([(4, wd) for wd in range(7)], "maker"),
    "XSM_ALL7_SPK30_50BP": ([(4, wd) for wd in range(7)], "through50"),
    "XSM_ENS_SPK30": ([(k, wd) for k in range(3, 9) for wd in range(7)], "maker"),
}
FQ_BOOKS = {
    "XSM_7D_K4_SPK30_FQ": [(4, 6)],
    "XSM_ALL7_SPK30_FQ": [(4, wd) for wd in range(7)],
}
BTC_SYM = "BTCUSDT"
LCAP_R7 = 0.50
BTC_R30_THR = -0.07
BTC_VOL20_THR = 0.55
BH_MULT = 0.25
SHADOW_K = 4
SHADOW_SUB_TAGS = ("SBTC", "LCAP")
SHADOW_BOOKS = {
    "XSM_SBTC_BH": ("SBTC", True),
    "XSM_LCAP_BH": ("LCAP", True),
    "XSM_SBTC": ("SBTC", False),
    "XSM_LCAP": ("LCAP", False),
}
LOT_SIZES = (200.0, 1000.0)
DEFAULT_FILTERS = {"BTCUSDT": (0.001, 0.001, 50.0), "ETHUSDT": (0.001, 0.001, 20.0)}
ALT_DEFAULT_FILTER = (0.001, 0.001, 5.0)


def parse_exchange_filters(info):
    """Extract {symbol: [stepSize, minQty, minNotional]} from Binance /fapi/v1/exchangeInfo."""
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
    """Signed coin quantity for account weight w at equity eq (same rule as crowd_paper_lots.py / crowd_live.py)."""
    if not w or not px or px <= 0 or eq <= 0:
        return 0.0
    step, min_qty, min_notional = flt
    notional = abs(w) * eq
    q = round(math.floor(notional / px / step + 0.5) * step, 8)
    if q * px < min_notional or q < min_qty or q * px > 2.0 * notional:
        return 0.0
    return math.copysign(q, w)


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


def sigma30(kl, d):
    """30-day trailing close-to-close return sample stdev known strictly at day d 00:00 UTC, or None."""
    cs = [close_at(kl, t) for t in range(d - 29, d + 1)]
    prev = close_at(kl, d - 30)
    r1 = []
    for i, c in enumerate(cs):
        p = cs[i - 1] if i else prev
        if c is not None and p is not None and p > 0:
            r1.append(c / p - 1.0)
    if len(r1) < 20:
        return None
    sig = statistics.stdev(r1)
    return sig if (sig > 0 and math.isfinite(sig)) else None


def score(kl, d):
    """r7 / sigma30 at day d, or None when not eligible (kl: kline open day -> [o, h, l, c, quote volume])."""
    cs = [close_at(kl, t) for t in range(d - 29, d + 1)]
    if any(c is None for c in cs):
        return None
    if statistics.median(kl[t - 1][4] for t in range(d - 29, d + 1)) < MIN_VOL:
        return None
    sig = sigma30(kl, d)
    if sig is None:
        return None
    s = (cs[-1] / cs[-8] - 1) / sig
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


def ret7(kl, d):
    """7-day trailing close return known strictly at day d 00:00 UTC."""
    c0, c7 = close_at(kl, d), close_at(kl, d - 7)
    return (c0 / c7 - 1.0) if (c0 is not None and c7 is not None and c7 > 0) else None


def btc_regime(btc_kl, d):
    """(btc_r30, btc_v20, brake, bh_mult) known strictly at day d 00:00 UTC from bars <= d - 1."""
    if not btc_kl:
        return None, None, False, 1.0
    c0, c30 = close_at(btc_kl, d), close_at(btc_kl, d - 30)
    r30 = (c0 / c30 - 1.0) if (c0 is not None and c30 is not None and c30 > 0) else None
    rs = []
    for t in range(d - 19, d + 1):
        ct, cp = close_at(btc_kl, t), close_at(btc_kl, t - 1)
        if ct is not None and cp is not None and cp > 0:
            rs.append(ct / cp - 1.0)
    v20 = statistics.stdev(rs) * math.sqrt(365.0) if len(rs) >= 15 else None
    brake = (r30 is not None and r30 < BTC_R30_THR) or (v20 is not None and v20 > BTC_VOL20_THR)
    return r30, v20, brake, (BH_MULT if brake else 1.0)


def select_sbtc(scores, has_btc, k=SHADOW_K):
    """Short bottom-k non-BTC eligible coins (-1/(2k) each) + long BTC (+0.5)."""
    if not has_btc or len(scores) < 2 * k + 4:
        return {}
    base = lambda s: s[:-4] if s.endswith("USDT") else s  # noqa: E731
    non_btc = [s for s in scores if s != BTC_SYM]
    if len(non_btc) < k:
        return {}
    bot = sorted(non_btc, key=lambda s: (scores[s], base(s)))[:k]
    w = {s: -1.0 / (2 * k) for s in bot}
    w[BTC_SYM] = 0.5
    return w


def select_lcap(scores, r7s, k=SHADOW_K, r7_cap=LCAP_R7):
    """Short bottom-k eligible coins (-1/(2k)) + long top-k eligible coins with r7 <= r7_cap (+1/(2k))."""
    if len(scores) < 2 * k + 4:
        return {}
    base = lambda s: s[:-4] if s.endswith("USDT") else s  # noqa: E731
    bot = sorted(scores, key=lambda s: (scores[s], base(s)))[:k]
    bot_set = set(bot)
    long_pool = [s for s in scores if s not in bot_set and r7s.get(s) is not None and r7s[s] <= r7_cap]
    if len(long_pool) < k:
        return {}
    top = sorted(long_pool, key=lambda s: (-scores[s], base(s)))[:k]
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


def leg_spike(kl, fund, d0, side, sig30, fill=None, last_final=None, tp_cost=MAKER_TP, through_bps=0.0):
    """7-day XSM leg with STOP50 + causal daily resting LIMIT reduceOnly TP (BOTH_SPIKE_30S; stop-first tie-break)."""
    if d0 not in kl:
        return {}, "missing", None
    entry = kl[d0][0]
    if not entry or entry <= 0:
        return {}, "missing", None
    stop_lvl = entry * (1 - STOP) if side > 0 else entry * (1 + STOP)
    s30 = float(sig30) if (sig30 is not None and sig30 > 0 and math.isfinite(sig30)) else 0.05
    dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * s30))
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
        fr = fund.get(t, 0.0)
        # 1) STOP50 checked FIRST (conservative stop-first tie-break)
        gap = i > 0 and (o <= stop_lvl if side > 0 else o >= stop_lvl)
        stop_hit = gap or (lo <= stop_lvl if side > 0 else h >= stop_lvl)
        if stop_hit:
            px = (min(o, stop_lvl) if side > 0 else max(o, stop_lvl)) if gap else stop_lvl
            m = fill(t, stop_lvl) if fill else None
            slip = 0.0 if m is not None else SLIP
            info = dict(day=t, level=stop_lvl, kind="stop", daily_px=px, minute_fill=m)
            px = m if m is not None else px
            rows[t] = side * (px / pc - 1.0) - side * fr - (TAKER if i == 0 else 0.0) - TAKER - slip
            how = "stop"
            break
        # 2) Causal resting LIMIT reduceOnly TP relative to previous close pc
        tp_px = pc * (1.0 + side * dist)
        tp_thr = tp_px * (1.0 + side * through_bps)
        tp_hit = (h >= tp_thr) if side > 0 else (lo <= tp_thr)
        if tp_hit:
            rows[t] = side * (tp_px / pc - 1.0) - tp_cost - side * fr - (TAKER if i == 0 else 0.0)
            info = dict(day=t, level=tp_px, kind="tp", dist=round(dist, 4), through_bps=round(through_bps * 1e4, 1))
            how = "tp"
            break
        # 3) Normal hold day
        rows[t] = side * (c / pc - 1.0) - side * fr - (TAKER if i == 0 else 0.0)
        pc = c
    if not rows:
        return {}, "missing", None
    if how == "time":
        rows[max(rows)] -= TAKER
    return rows, how, info


def leg_spike_fq(kl, fund, d0, side, sig30, fill=None, last_final=None, tp_cost=MAKER_TP, through_bps=0.0, intraday_fund_frac=INTRADAY_FUND_FRAC):
    """7-day XSM leg with locked contract quantity (q = side / entry, zero daily notional reset) + STOP50 + resting 3-sigma TP."""
    if d0 not in kl:
        return {}, "missing", None
    entry = kl[d0][0]
    if not entry or not math.isfinite(entry) or entry <= 0:
        return {}, "missing", None
    side = float(side)
    q = side / entry
    stop_lvl = entry * (1 - STOP) if side > 0 else entry * (1 + STOP)
    s30 = float(sig30) if (sig30 is not None and sig30 > 0 and math.isfinite(sig30)) else 0.05
    dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * s30))
    pc, rows, how, info = entry, {}, "time", None
    for i in range(HORIZON):
        t = d0 + i
        if last_final is not None and t > last_final:
            return rows, "open", info
        if t not in kl:
            how = "delist"
            if rows:
                rows[max(rows)] -= (pc / entry) * PEN
            break
        o, h, lo, c = kl[t][:4]
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
            how = "delist"
            if rows:
                rows[max(rows)] -= (pc / entry) * PEN
            break
        raw_fr = fund.get(t, 0.0) if fund else 0.0
        fr = float(raw_fr) if (raw_fr is not None and math.isfinite(raw_fr)) else 0.0
        # 1) STOP50 checked FIRST (conservative stop-first tie-break)
        gap = i > 0 and (o <= stop_lvl if side > 0 else o >= stop_lvl)
        stop_hit = gap or (lo <= stop_lvl if side > 0 else h >= stop_lvl)
        if stop_hit:
            px = (min(o, stop_lvl) if side > 0 else max(o, stop_lvl)) if gap else stop_lvl
            m = fill(t, stop_lvl) if fill else None
            slip = 0.0 if m is not None else SLIP
            info = dict(day=t, level=stop_lvl, kind="stop", daily_px=px, minute_fill=m)
            px = m if m is not None else px
            day_net = (
                q * (px - pc)
                - side * (pc / entry) * fr * intraday_fund_frac
                - (px / entry) * (TAKER + slip)
            )
            if i == 0:
                day_net -= TAKER
            rows[t] = day_net
            how = "stop"
            break
        # 2) Causal resting LIMIT reduceOnly TP relative to previous close pc
        tp_px = pc * (1.0 + side * dist)
        tp_thr = tp_px * (1.0 + side * through_bps)
        tp_hit = (h >= tp_thr) if side > 0 else (lo <= tp_thr)
        if tp_hit:
            day_net = (
                q * (tp_px - pc)
                - side * (pc / entry) * fr * intraday_fund_frac
                - (tp_px / entry) * tp_cost
            )
            if i == 0:
                day_net -= TAKER
            rows[t] = day_net
            info = dict(day=t, level=tp_px, kind="tp", dist=round(dist, 4), through_bps=round(through_bps * 1e4, 1))
            how = "tp"
            break
        # 3) Normal hold / time exit at horizon end
        day_net = q * (c - pc) - side * (pc / entry) * fr * 1.0
        if i == 0:
            day_net -= TAKER
        if i == HORIZON - 1:
            day_net -= (c / entry) * TAKER
        rows[t] = day_net
        pc = c
    if not rows:
        return {}, "missing", None
    return rows, how, info


# ---------- state ----------
class Store:
    def __init__(self, state):
        self.dir = Path(state) / "xsm_paper"
        for sub in ("klines", "funding", "m1"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.decisions = self.dir / "decisions.jsonl"
        self.stops = self.dir / "stops.jsonl"
        self.tp_touches = self.dir / "tp_touches.jsonl"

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

    def filters(self):
        return read_json(self.dir / "filters.json", {})

    def save_filters(self, flts):
        cur = self.filters()
        cur.update(flts)
        atomic_write(self.dir / "filters.json", json.dumps(cur, separators=(",", ":")))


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
    wd_today = weekday(D)
    done = {(r["sub"], r["day"]) for r in read_jsonl(st.decisions)}
    subs = sorted({(k, wd) for v in BOOKS.values() for k, wd in v if wd == wd_today and (f"K{k}_W{wd}", D) not in done})
    shadow_subs = [tag for tag in SHADOW_SUB_TAGS if (f"{tag}_W{wd_today}", D) not in done]
    if not subs and not shadow_subs:
        return 0
    if now_ms - D * DAY > DECIDE_WINDOW:
        for k, wd in subs:
            append_jsonl(st.decisions, dict(sub=f"K{k}_W{wd}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms), missed=True, legs={}))
        for tag in shadow_subs:
            append_jsonl(st.decisions, dict(sub=f"{tag}_W{wd_today}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms), missed=True, legs={}))
        return 0
    KL = {s: st.kl(s) for s in syms}
    if any(D - 1 not in kl for kl in KL.values() if kl and max(kl) >= D - 3):
        return 0  # yesterday's kline not stored yet for some live symbol: wait for the next run
    scores = {s: x for s, kl in KL.items() if (x := score(kl, D)) is not None}
    sig30s = {s: sigma30(KL[s], D) for s in scores}
    opens = {}

    def ensure_opens(w):
        for s in w:
            if fetch and s not in opens:
                r = get(f"/fapi/v1/klines?symbol={s}&interval=1d&startTime={D * DAY}&limit=1")
                opens[s] = float(r[0][1]) if r and r[0][0] == D * DAY else None

    for k, wd in subs:
        w = select(scores, k)
        ensure_opens(w)
        append_jsonl(st.decisions, dict(sub=f"K{k}_W{wd}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms), n_scored=len(scores),
                                        legs={s: dict(w=x, open=opens.get(s), sig30=None if sig30s.get(s) is None else round(sig30s[s], 6))
                                              for s, x in w.items()}))
    if shadow_subs:
        btc_kl = KL.get(BTC_SYM)
        r30, v20, brake, bh_mult = btc_regime(btc_kl, D)
        has_btc = bool(btc_kl and close_at(btc_kl, D) is not None)
        r7s = {s: ret7(KL[s], D) for s in scores}
        reg_meta = dict(
            btc_r30=None if r30 is None else round(r30, 5),
            btc_v20=None if v20 is None else round(v20, 5),
            btc_brake=brake,
            bh_mult=bh_mult,
        )
        for tag in shadow_subs:
            w = select_sbtc(scores, has_btc, SHADOW_K) if tag == "SBTC" else select_lcap(scores, r7s, SHADOW_K, LCAP_R7)
            ensure_opens(w)
            append_jsonl(st.decisions, dict(sub=f"{tag}_W{wd_today}", day=D, date=iso(D * DAY)[:10], made_at=iso(now_ms),
                                            n_scored=len(scores), **reg_meta,
                                            legs={s: dict(w=x, open=opens.get(s)) for s, x in w.items()}))
    return len(subs) + len(shadow_subs)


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


def open_tp_legs(st, now_ms):
    """Active primary K* legs eligible for causal 3-sigma spike TP observation (never touches stops.jsonl)."""
    D = now_ms // DAY
    stopped = {(r["sub"], r["day0"], r["sym"]) for r in read_jsonl(st.stops)}
    seen_tp = {(r["sub"], r["day0"], r["sym"]) for r in read_jsonl(st.tp_touches)}
    kl_cache = {}
    for r in read_jsonl(st.decisions):
        if r.get("missed") or not r["sub"].startswith("K") or not (r["day"] <= D < r["day"] + HORIZON):
            continue
        for s, x in r["legs"].items():
            key = (r["sub"], r["day"], s)
            if not x.get("open") or key in stopped or key in seen_tp:
                continue
            kl = kl_cache.setdefault(s, st.kl(s))
            pc = kl[D - 1][3] if (D > r["day"] and (D - 1) in kl) else x["open"]
            if not pc or pc <= 0:
                continue
            s30 = x.get("sig30")
            if s30 is None:
                s30 = sigma30(kl, r["day"])
            s30 = float(s30) if (s30 is not None and s30 > 0 and math.isfinite(s30)) else 0.05
            dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * s30))
            side = 1.0 if x["w"] > 0 else -1.0
            tp_px = pc * (1.0 + side * dist)
            yield r["sub"], r["day"], s, side, tp_px, round(dist, 4)


def watch(st, now_ms):
    legs = list(open_legs(st, now_ms))
    tp_legs = list(open_tp_legs(st, now_ms))
    if not legs and not tp_legs:
        return 0, 0
    px = {x["symbol"]: float(x["price"]) for x in get("/fapi/v1/ticker/price")}
    m = now_ms // 60_000 * 60_000
    snap_cache = {}

    def fetch_snap(s):
        if s not in snap_cache:
            bar = get(f"/fapi/v1/klines?symbol={s}&interval=1m&startTime={m - 60_000}&limit=2")
            book = get(f"/fapi/v1/depth?symbol={s}&limit=20")
            snap_cache[s] = (bar, book)
        return snap_cache[s]

    n_stop = 0
    for sub, d0, s, side, lvl in legs:
        p = px.get(s)
        if p is None or not (p <= lvl if side > 0 else p >= lvl):
            continue
        bar, book = fetch_snap(s)
        append_jsonl(st.stops, dict(sub=sub, day0=d0, sym=s, side=side, level=lvl, price=p, at=iso(now_ms), at_ms=now_ms,
                                    slip_bps=round(side * (lvl - p) / lvl * 1e4, 1), bars=bar, bids=book.get("bids"), asks=book.get("asks")))
        n_stop += 1

    n_tp = 0
    for sub, d0, s, side, tp_px, dist in tp_legs:
        p = px.get(s)
        if p is None or not (p >= tp_px if side > 0 else p <= tp_px):
            continue
        bar, book = fetch_snap(s)
        append_jsonl(st.tp_touches, dict(sub=sub, day0=d0, sym=s, side=side, tp_px=round(tp_px, 8), price=p, dist=dist,
                                         through_bps=round(side * (p - tp_px) / tp_px * 1e4, 1),
                                         at=iso(now_ms), at_ms=now_ms, bars=bar, bids=book.get("bids"), asks=book.get("asks")))
        n_tp += 1
    return n_stop, n_tp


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
    """Recompute all books (frozen primary + zero-weight shadow books) from decisions + stored data."""
    last_final = now_ms // DAY - 1
    stops_obs = {(r["sub"], r["day0"], r["sym"]): r for r in read_jsonl(st.stops)}
    cache, fcache = {}, {}
    sub_pnl, sub_pnl_bh, sub_sym, events = {}, {}, {}, []
    spk_pnl = {"maker": {}, "through50": {}}
    spk_sym = {"maker": {}, "through50": {}}
    fq_subs = {f"K{k}_W{wd}" for subs in FQ_BOOKS.values() for k, wd in subs}
    fq_pnl, fq_sym = {}, {}
    tp_events = []
    latest_btc_reg = None
    for r in read_jsonl(st.decisions):
        if r.get("missed"):
            continue
        if "btc_brake" in r:
            latest_btc_reg = dict(date=r.get("date"), btc_r30=r.get("btc_r30"), btc_v20=r.get("btc_v20"),
                                  btc_brake=r.get("btc_brake"), bh_mult=r.get("bh_mult", 1.0))
        bh_mult = float(r.get("bh_mult", 1.0))
        is_primary_sub = r["sub"].startswith("K")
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
            sp_bh = sub_pnl_bh.setdefault(r["sub"], {})
            ss_raw = sub_sym.setdefault((r["sub"], False), {})
            ss_bh = sub_sym.setdefault((r["sub"], True), {})
            for t, v in rows.items():
                sp[t] = sp.get(t, 0.0) + abs(x["w"]) * v
                sp_bh[t] = sp_bh.get(t, 0.0) + abs(x["w"]) * bh_mult * v
                px = kl[t][0] if t in kl else x.get("open")
                ss_raw.setdefault(t, {}).setdefault(s, []).append((x["w"], v, px))
                ss_bh.setdefault(t, {}).setdefault(s, []).append((x["w"] * bh_mult, v, px))

            if is_primary_sub:
                s30 = x.get("sig30")
                if s30 is None:
                    s30 = sigma30(kl, r["day"])
                for mode, tc, tb in (("maker", MAKER_TP, 0.0), ("through50", TAKER, SPIKE_THROUGH_BPS)):
                    srows, show, sinfo = leg_spike(kl, fd, r["day"], side, s30, mfill, last_final, tp_cost=tc, through_bps=tb)
                    if mode == "maker" and show == "tp" and sinfo:
                        tp_events.append(dict(sub=r["sub"], day0=r["day"], sym=s, side=side, **sinfo))
                    ssp = spk_pnl[mode].setdefault(r["sub"], {})
                    sss = spk_sym[mode].setdefault(r["sub"], {})
                    for t, v in srows.items():
                        ssp[t] = ssp.get(t, 0.0) + abs(x["w"]) * v
                        px = kl[t][0] if t in kl else x.get("open")
                        sss.setdefault(t, {}).setdefault(s, []).append((x["w"], v, px))
                if r["sub"] in fq_subs:
                    fq_rows, _, _ = leg_spike_fq(kl, fd, r["day"], side, s30, mfill, last_final,
                                                 tp_cost=MAKER_TP, through_bps=0.0, intraday_fund_frac=INTRADAY_FUND_FRAC)
                    fqp = fq_pnl.setdefault(r["sub"], {})
                    fqs = fq_sym.setdefault(r["sub"], {})
                    for t, v in fq_rows.items():
                        fqp[t] = fqp.get(t, 0.0) + abs(x["w"]) * v
                        px = kl[t][0] if t in kl else x.get("open")
                        fqs.setdefault(t, {}).setdefault(s, []).append((x["w"], v, px))

    def summarize(keys, src):
        days = sorted({t for kk in keys for t in src.get(kk, {}) if t <= last_final})
        eq, peak, dd, rows = 1.0, 1.0, 0.0, []
        for t in days:
            v = sum(src.get(kk, {}).get(t, 0.0) for kk in keys) / len(keys)
            eq *= 1 + v
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
            rows.append(dict(day=iso(t * DAY)[:10], net=round(v, 6), equity=round(eq, 6)))
        return dict(days=len(rows), equity=round(eq, 6), max_dd=round(dd, 4), half_scale_dd=round(dd * 0.5, 4), daily=rows)

    flts = st.filters()

    def lot_book(keys, use_bh, start_eq, pnl_src=None, sym_src=None):
        src = pnl_src if pnl_src is not None else (sub_pnl_bh if use_bh else sub_pnl)
        days = sorted({t for kk in keys for t in src.get(kk, {}) if t <= last_final})
        n_sub = len(keys)
        eq, peak, dd = float(start_eq), float(start_eq), 0.0
        skipped, total_sd = 0, 0
        for t in days:
            by_sym = {}
            for kk in keys:
                smap = sym_src.get(kk, {}) if sym_src is not None else sub_sym.get((kk, use_bh), {})
                for sym, items in smap.get(t, {}).items():
                    by_sym.setdefault(sym, []).extend(items)
            day_net = 0.0
            for sym, items in by_sym.items():
                net_w = sum(sw for sw, _, _ in items) / n_sub
                if abs(net_w) < 1e-12:
                    continue
                total_sd += 1
                net_sign = 1.0 if net_w > 0 else -1.0
                same = [(abs(sw), vr, px) for sw, vr, px in items if (sw > 0) == (net_sign > 0)]
                w_same = sum(a for a, _, _ in same)
                if w_same <= 0:
                    continue
                r_eff = sum(a * vr for a, vr, _ in same) / w_same
                px = next((p for _, _, p in same if p and p > 0), None)
                q = target_qty(net_w, eq, px, symbol_filter(flts, sym)) if px else 0.0
                if not q:
                    skipped += 1
                    continue
                day_net += (abs(q) * px / eq) * r_eff
            eq = max(0.0, eq * (1.0 + day_net))
            peak = max(peak, eq)
            dd = min(dd, (eq / peak - 1.0) if peak > 0 else -1.0)
        tot_pct = (eq / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
        return dict(start=start_eq, equity=round(eq, 2), total_pct=round(tot_pct, 2), max_dd_pct=round(dd * 100.0, 2),
                    days=len(days), skipped_sym_days=skipped, total_sym_days=total_sd)

    out = dict(now=iso(now_ms), last_final_day=iso(last_final * DAY)[:10], books={}, lots={}, stop_events=events,
               tp_events=tp_events, btc_regime=latest_btc_reg)
    for name, subs in BOOKS.items():
        keys = [f"K{k}_W{wd}" for k, wd in subs]
        out["books"][name] = summarize(keys, sub_pnl)
        out["lots"][name] = {str(int(c)): lot_book(keys, False, c) for c in LOT_SIZES}
    for name, (subs, mode) in SPIKE_BOOKS.items():
        keys = [f"K{k}_W{wd}" for k, wd in subs]
        out["books"][name] = summarize(keys, spk_pnl[mode])
        out["lots"][name] = {str(int(c)): lot_book(keys, False, c, pnl_src=spk_pnl[mode], sym_src=spk_sym[mode]) for c in LOT_SIZES}
    for name, subs in FQ_BOOKS.items():
        keys = [f"K{k}_W{wd}" for k, wd in subs]
        out["books"][name] = summarize(keys, fq_pnl)
        out["lots"][name] = {str(int(c)): lot_book(keys, False, c, pnl_src=fq_pnl, sym_src=fq_sym) for c in LOT_SIZES}
    for name, (tag, use_bh) in SHADOW_BOOKS.items():
        keys = [f"{tag}_W{wd}" for wd in range(7)]
        out["books"][name] = summarize(keys, sub_pnl_bh if use_bh else sub_pnl)
        out["lots"][name] = {str(int(c)): lot_book(keys, use_bh, c) for c in LOT_SIZES}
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
        n_stop, n_tp = watch(st, now)
        print(json.dumps(dict(now=iso(now), stops=n_stop, tp_touches=n_tp)))
        return 0
    status = dict(now=iso(now), errors=[])
    if not a.no_fetch:
        info = get("/fapi/v1/exchangeInfo")
        syms = universe(info)
        st.save_filters(parse_exchange_filters(info))
        held = sorted({s for r in read_jsonl(st.decisions) if not r.get("missed") and r["day"] >= now // DAY - HORIZON - 1 for s in r["legs"]})
        status["klines_added"] = update_klines(st, sorted(set(syms) | set(held)), now)
        status["decided_subs"] = decide(st, syms, now)
        held = sorted({s for r in read_jsonl(st.decisions) if not r.get("missed") and r["day"] >= now // DAY - HORIZON - 1 for s in r["legs"]})
        try:
            update_funding(st, held)
        except Exception as e:  # noqa: BLE001
            status["errors"].append(f"funding: {e}")
    lg = ledger(st, now, fetch=not a.no_fetch)
    status["books"] = {k: {x: v[x] for x in ("days", "equity", "max_dd")} for k, v in lg["books"].items()}
    status["stop_events"] = len(lg["stop_events"])
    status["tp_events"] = len(lg["tp_events"])
    atomic_write(st.dir / "run_status.json", json.dumps(status, indent=1))
    print(json.dumps(status))
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
