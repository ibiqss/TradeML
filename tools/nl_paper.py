"""NL paper recorder: NL_D10_H28 + NL_TP50 + NL_DAILY_VT20 (BTC / ETH / SOL hedges) at zero weight.

Public Binance data only: no API keys, no orders. Python standard library only.
Plans:
  - analysis/reports/new_listing_20261122/PLAN_new_listing.md
  - analysis/reports/nl_quant_exits_20261206/PLAN_nl_quant_exits.md (commit 75954b5a)
  - analysis/reports/nl_dd_control_20261206/PLAN_nl_dd_control.md (commit 530c5e9c)

Rules frozen from the research code:
  - New Binance USD-M USDT perpetual listings (ASCII, not gold/major, not renamed, not relisted normalized base).
  - Entry at day E = L + 10 (00:00 UTC) when previous day (E - 1) closed quote_volume >= 10 M USD and funding exists.
  - Short coin / long hedge (BTCUSDT, ETHUSDT, SOLUSDT), horizon 28 days, fixed +50 % short stop (entry * 1.50).
  - NL_TP50: resting LIMIT reduceOnly coin TP at entry * 0.50 (-50 % coin drop, 1.8 bps maker; conservative stop-first tie-break).
  - NL_DAILY_VT20: causal 20-day realized portfolio vol target 20 % (min_periods=10, clip(0.20 / vol20(t-1), 0.25, 1.0))
    with full 20 bps (15 bps coin + 5 bps hedge) rebalance cost on every daily weight change.
  - Decisions are append-only and strictly forward from deployment day (no historical backfill).

Usage: python3 nl_paper.py --state DIR [--no-fetch] [--now-ms MS]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

API = "https://fapi.binance.com"
DAY = 86_400_000
D_DELAY = 10
H_DAYS = 28
STOP = 1.50
TP_DROP = 0.50
MIN_QV = 10e6
SLOT = 0.10
COIN_SIDE = 0.0015
HEDGE_SIDE = 0.0005
MAKER_TP = 0.00018
DELIST_PEN = 0.01
STOP_SLIP = 0.0015
INTRADAY_FUND_FRAC = 0.5
VT_TARGET = 0.20
VT_FLOOR = 0.25
VT_WIN = 20
VT_MIN = 10
KEEP_DAYS = 160
DECIDE_WINDOW = 6 * 3_600_000

HEDGES = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
EXCLUDE = {"PAXGUSDT", "XAUTUSDT"}
RENAMED = {"POL", "S", "RENDER", "BTTC", "VIC", "T", "G", "A", "LUNA2", "LUNC"}
LOT_SIZES = (200.0, 1000.0)
DEFAULT_FILTERS = {"BTCUSDT": (0.001, 0.001, 50.0), "ETHUSDT": (0.001, 0.001, 20.0)}
ALT_DEFAULT_FILTER = (0.001, 0.001, 5.0)

BOOKS = (
    ("NL_BASE_BTC",           "BTCUSDT", None,    False, MAKER_TP),
    ("NL_TP50_BTC",           "BTCUSDT", TP_DROP, False, MAKER_TP),
    ("NL_TP50_VT20_BTC",      "BTCUSDT", TP_DROP, True,  MAKER_TP),
    ("NL_TP50_VT20_ETH",      "ETHUSDT", TP_DROP, True,  MAKER_TP),
    ("NL_TP50_VT20_SOL",      "SOLUSDT", TP_DROP, True,  MAKER_TP),
    ("NL_TP50_VT20_BTC_TAKER", "BTCUSDT", TP_DROP, True, COIN_SIDE),
)
FQ_BOOKS = (
    ("NL_TP50_VT20_BTC_FQ", "BTCUSDT", TP_DROP, True, MAKER_TP),
    ("NL_TP50_VT20_SOL_FQ", "SOLUSDT", TP_DROP, True, MAKER_TP),
)


def norm(sym: str) -> str:
    base = sym[:-4] if sym.endswith("USDT") else sym
    return re.sub(r"^(1000000|1000|1M)", "", base)


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def get(path: str):
    req = urllib.request.Request(API + path, headers={"User-Agent": "tradebotu-nl-paper"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def parse_exchange_filters(info: dict) -> dict:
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


def symbol_filter(filters: dict, sym: str) -> tuple[float, float, float]:
    v = (filters or {}).get(sym)
    if v and len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    return DEFAULT_FILTERS.get(sym, ALT_DEFAULT_FILTER)


def target_qty(w: float, eq: float, px: float, flt: tuple[float, float, float]) -> float:
    if not w or not px or px <= 0 or eq <= 0:
        return 0.0
    step, min_qty, min_notional = flt
    notional = abs(w) * eq
    q = round(math.floor(notional / px / step + 0.5) * step, 8)
    if q * px < min_notional or q < min_qty or q * px > 2.0 * notional:
        return 0.0
    return math.copysign(q, w)


# ---------- pure rules ----------
def parse_listings(info: dict) -> dict:
    """Return {sym: dict(list_day=L, trading=bool, excluded=str|None)} from Binance exchangeInfo."""
    raw = {}
    for s in info.get("symbols", []):
        sym = s.get("symbol", "")
        if s.get("contractType") != "PERPETUAL" or s.get("quoteAsset") != "USDT":
            continue
        if not sym.isascii() or sym in EXCLUDE or sym in HEDGES:
            continue
        ob = s.get("onboardDate")
        if not ob:
            continue
        raw[sym] = dict(list_day=int(ob) // DAY, trading=(s.get("status") == "TRADING"))
    out = {}
    for sym, meta in raw.items():
        L = meta["list_day"]
        b = norm(sym)
        dup = any(norm(o) == b and raw[o]["list_day"] < L for o in raw if o != sym)
        excl = "renamed" if b in RENAMED else ("relisted" if dup else None)
        out[sym] = dict(list_day=L, trading=meta["trading"], excluded=excl)
    return out


def simulate_position(
    kl_coin: dict[int, list[float]],
    kl_hedge: dict[int, list[float]],
    fc: dict[int, float],
    fh: dict[int, float],
    d0: int,
    h_days: int = H_DAYS,
    stop: float = STOP,
    tp_drop: float | None = TP_DROP,
    last_final: int | None = None,
):
    """Unit short coin / long hedge from d0 00:00 UTC. Exact parity with tools/nl_quant_exits.simulate_position."""
    if d0 not in kl_coin or d0 not in kl_hedge:
        return None
    entry = float(kl_coin[d0][0])
    if not (entry > 0 and math.isfinite(entry)):
        return None
    pc = entry
    pb = float(kl_hedge[d0][0])
    stop_lvl = entry * stop
    tp_lvl = entry * (1.0 - tp_drop) if tp_drop is not None else None
    rows: dict[int, float] = {}
    how = "time"
    tp_day = None

    for i in range(h_days):
        t = d0 + i
        if last_final is not None and t > last_final:
            how = "open"
            break
        bar = kl_coin.get(t)
        if bar is None:
            # Missing bar on last_final itself may be a transient fetch lag -> keep open; only mark delist once t < last_final (or offline).
            how = "open" if (last_final is not None and t >= last_final) else "delist"
            break
        o, hi, lo, cl = float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3])
        hbar = kl_hedge.get(t)
        cb = float(hbar[3]) if hbar is not None else pb
        fr_c = float(fc.get(t, 0.0))
        fr_h = float(fh.get(t, 0.0))

        # 1) STOP50 checked FIRST (conservative stop-first tie-break)
        stop_hit = (i > 0 and o >= stop_lvl) or hi >= stop_lvl
        if stop_hit:
            px = o if (i > 0 and o >= stop_lvl) else stop_lvl
            rows[t] = -(px / pc - 1.0) + (cb / pb - 1.0) + fr_c - fr_h
            pc, pb = px, cb
            how = "stop"
            break

        # 2) Optional resting LIMIT reduceOnly coin TP
        if tp_lvl is not None and lo <= tp_lvl:
            rows[t] = -(tp_lvl / pc - 1.0) + (cb / pb - 1.0) + fr_c - fr_h
            tp_day = t
            pc, pb = cl, cb
            how = "tp"
            break

        # 3) Normal hold day
        rows[t] = -(cl / pc - 1.0) + (cb / pb - 1.0) + fr_c - fr_h
        pc, pb = cl, cb

    if not rows:
        return None
    return dict(pnl=rows, how=how, tp_day=tp_day)


def simulate_position_fq(
    kl_coin: dict[int, list[float]],
    kl_hedge: dict[int, list[float]],
    fc: dict[int, float],
    fh: dict[int, float],
    d0: int,
    h_days: int = H_DAYS,
    stop: float = STOP,
    tp_drop: float | None = TP_DROP,
    stop_slip: float = STOP_SLIP,
    intraday_fund_frac: float = INTRADAY_FUND_FRAC,
    last_final: int | None = None,
) -> dict | None:
    """True fixed-qty short coin / long hedge from d0 00:00 UTC (q_c = -1/entry_c, q_h = +1/entry_h; zero daily reset)."""
    if d0 not in kl_coin or d0 not in kl_hedge:
        return None
    entry_c = float(kl_coin[d0][0])
    entry_h = float(kl_hedge[d0][0])
    if not (entry_c > 0.0 and math.isfinite(entry_c) and entry_h > 0.0 and math.isfinite(entry_h)):
        return None
    q_c = -1.0 / entry_c
    q_h = 1.0 / entry_h
    pc, pb = entry_c, entry_h
    stop_lvl = entry_c * float(stop)
    tp_lvl = entry_c * (1.0 - float(tp_drop)) if tp_drop is not None else None
    rows: dict[int, float] = {}
    mark_c: dict[int, float] = {}
    mark_h: dict[int, float] = {}
    how = "time"
    tp_day = None
    exit_px_c = entry_c
    exit_px_h = entry_h

    for i in range(h_days):
        t = d0 + i
        if last_final is not None and t > last_final:
            how = "open"
            break
        bar = kl_coin.get(t)
        if bar is None:
            how = "open" if (last_final is not None and t >= last_final) else "delist"
            break
        o, hi, lo, cl = float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3])
        if not (math.isfinite(o) and math.isfinite(hi) and math.isfinite(lo) and math.isfinite(cl)):
            how = "open" if (last_final is not None and t >= last_final) else "delist"
            break
        hbar = kl_hedge.get(t)
        cb = float(hbar[3]) if (hbar is not None and math.isfinite(hbar[3])) else pb
        fr_c_raw = fc.get(t, 0.0) if fc else 0.0
        fr_h_raw = fh.get(t, 0.0) if fh else 0.0
        fr_c = float(fr_c_raw) if (fr_c_raw is not None and math.isfinite(fr_c_raw)) else 0.0
        fr_h = float(fr_h_raw) if (fr_h_raw is not None and math.isfinite(fr_h_raw)) else 0.0

        mark_c_start = pc / entry_c
        mark_h_start = pb / entry_h
        mark_c[t] = mark_c_start
        mark_h[t] = mark_h_start
        full_fund = mark_c_start * fr_c - mark_h_start * fr_h

        # 1) STOP50 checked FIRST (conservative stop-first tie-break)
        stop_hit = (i > 0 and o >= stop_lvl) or hi >= stop_lvl
        if stop_hit:
            px = o if (i > 0 and o >= stop_lvl) else stop_lvl
            coin_pnl = q_c * (px - pc)
            hedge_pnl = q_h * (cb - pb)
            fund_pnl = intraday_fund_frac * full_fund
            rows[t] = coin_pnl + hedge_pnl + fund_pnl
            exit_px_c, exit_px_h = px, cb
            how = "stop"
            break

        # 2) Optional resting LIMIT reduceOnly coin TP
        if tp_lvl is not None and lo <= tp_lvl:
            tp_px = tp_lvl
            coin_pnl = q_c * (tp_px - pc)
            hedge_pnl = q_h * (cb - pb)
            fund_pnl = intraday_fund_frac * full_fund
            rows[t] = coin_pnl + hedge_pnl + fund_pnl
            exit_px_c, exit_px_h = tp_px, cb
            tp_day = t
            how = "tp"
            break

        # 3) Normal hold day
        coin_pnl = q_c * (cl - pc)
        hedge_pnl = q_h * (cb - pb)
        rows[t] = coin_pnl + hedge_pnl + full_fund
        pc, pb = cl, cb
        exit_px_c, exit_px_h = cl, cb

    if not rows:
        return None
    return dict(
        pnl=rows,
        mark_c=mark_c,
        mark_h=mark_h,
        how=how,
        tp_day=tp_day,
        entry_c=entry_c,
        entry_h=entry_h,
        exit_c_notional=exit_px_c / entry_c,
        exit_h_notional=exit_px_h / entry_h,
        stop_slip=float(stop_slip),
    )


def compute_vol20_scale(daily_net: dict[int, float], days: list[int], target: float = VT_TARGET, floor: float = VT_FLOOR) -> dict[int, float]:
    """Causal 20-day realized portfolio vol scale for day t using returns strictly <= t - 1."""
    out = {}
    for idx, t in enumerate(days):
        # Match pandas daily_net.rolling(20, min_periods=10).std(ddof=1).shift(1) * sqrt(365)
        lo = max(0, idx - VT_WIN)
        win = [daily_net.get(days[j], 0.0) for j in range(lo, idx)]
        if len(win) < VT_MIN:
            out[t] = 1.0
            continue
        sd = statistics.stdev(win) * math.sqrt(365.0)
        if sd > 0 and math.isfinite(sd):
            out[t] = max(floor, min(1.0, target / sd))
        else:
            out[t] = 1.0
    return out


def build_book(
    positions: list[dict],
    days: list[int],
    daily_scale: dict[int, float] | None = None,
    coin_tp_cost: float = MAKER_TP,
    last_final: int | None = None,
) -> tuple[dict[int, float], dict[int, dict[int, float]]]:
    """Portfolio daily net & per-day weights {t: {pos_idx: w}} matching tools/nl_dd_control.build_scaled_book."""
    if not positions or not days:
        return {t: 0.0 for t in days}, {t: {} for t in days}
    weights: dict[int, dict[int, float]] = {}
    for t in days:
        active = [i for i, p in enumerate(positions) if t in p["pnl"]]
        n = len(active)
        if n == 0:
            weights[t] = {}
            continue
        w_base = min(SLOT, 1.0 / n)
        sc = daily_scale.get(t, 1.0) if daily_scale is not None else 1.0
        w_eff = w_base * sc
        weights[t] = {i: w_eff for i in active}

    side = COIN_SIDE + HEDGE_SIDE
    fee_diff = COIN_SIDE - coin_tp_cost
    net: dict[int, float] = {}
    n_days = len(days)
    for k, t in enumerate(days):
        wt = weights[t]
        w_prev = weights[days[k - 1]] if k > 0 else {}
        w_next = weights[days[k + 1]] if k + 1 < n_days else {}
        gross = 0.0
        cost = 0.0
        pen = 0.0
        for i, w in wt.items():
            p = positions[i]
            gross += w * p["pnl"][t]
            wp = w_prev.get(i, 0.0)
            tr = abs(w - wp)
            # Charge exit on last held day UNLESS position is still open at last_final
            is_last_held = (w_next.get(i, 0.0) == 0.0) and not (p["how"] == "open" and last_final is not None and t == last_final)
            if is_last_held:
                tr += w
            cost += tr * side
            if p.get("tp_day") == t and abs(fee_diff) > 1e-15:
                cost -= w * fee_diff
            if p["how"] == "delist" and is_last_held:
                pen += w * DELIST_PEN
        net[t] = gross - cost - pen
    return net, weights


def build_book_fq(
    positions: list[dict],
    days: list[int],
    daily_scale: dict[int, float] | None = None,
    coin_tp_cost: float = MAKER_TP,
    last_final: int | None = None,
    entry_mults: list[float] | None = None,
    coin_side: float = COIN_SIDE,
    hedge_side: float = HEDGE_SIDE,
    delist_pen: float = DELIST_PEN,
    cost_mult: float = 1.0,
) -> tuple[dict[int, float], dict[int, dict[int, float]]]:
    """Fixed-qty portfolio daily net & weights matching tools/nl_fixed_qty_audit.build_fixed_qty_book."""
    if not positions or not days:
        return {t: 0.0 for t in days}, {t: {} for t in days}

    weights: dict[int, dict[int, float]] = {}
    for t in days:
        active = [i for i, p in enumerate(positions) if t in p["pnl"]]
        if not active:
            weights[t] = {}
            continue
        sc_raw = daily_scale.get(t, 1.0) if daily_scale is not None else 1.0
        sc = float(sc_raw) if (sc_raw is not None and math.isfinite(sc_raw)) else 1.0
        if entry_mults is None:
            w_eff = min(SLOT, 1.0 / len(active)) * sc
            weights[t] = {i: w_eff for i in active}
        else:
            raw = [float(entry_mults[i]) * SLOT for i in active]
            gross_raw = sum(raw)
            cap = min(1.0, 1.0 / gross_raw) if gross_raw > 0.0 else 0.0
            weights[t] = {i: r * cap * sc for i, r in zip(active, raw)}

    gross: dict[int, float] = {t: 0.0 for t in days}
    cost: dict[int, float] = {t: 0.0 for t in days}
    pen: dict[int, float] = {t: 0.0 for t in days}

    for k, t in enumerate(days):
        wt = weights[t]
        w_prev = weights[days[k - 1]] if k > 0 else {}
        g_day = 0.0
        c_open = 0.0
        h_open = 0.0
        for i, w in wt.items():
            p = positions[i]
            g_day += w * p["pnl"][t]
            if w > 0.0:
                wp = w_prev.get(i, 0.0)
                if wp == 0.0:
                    c_open += w
                    h_open += w
                else:
                    dw = abs(w - wp)
                    c_open += dw * p["mark_c"][t]
                    h_open += dw * p["mark_h"][t]
        gross[t] = g_day
        cost[t] = (c_open * coin_side + h_open * hedge_side) * cost_mult

    for i, p in enumerate(positions):
        if p["how"] == "open" or not p["pnl"]:
            continue
        last_d = max(p["pnl"])
        if last_d not in weights:
            continue
        w_last = weights[last_d].get(i, 0.0)
        if w_last <= 0.0:
            continue
        c_not = w_last * p["exit_c_notional"]
        h_not = w_last * p["exit_h_notional"]
        if p["how"] == "tp":
            c_rate = coin_tp_cost
        elif p["how"] == "stop":
            c_rate = coin_side + p["stop_slip"]
        else:
            c_rate = coin_side
        cost[last_d] += (c_not * c_rate + h_not * hedge_side) * cost_mult
        if p["how"] == "delist":
            pen[last_d] += c_not * delist_pen

    net = {t: gross[t] - cost[t] - pen[t] for t in days}
    return net, weights


# ---------- state ----------
class Store:
    def __init__(self, state: str | Path):
        self.dir = Path(state) / "nl_paper"
        for sub in ("klines", "funding"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.decisions = self.dir / "decisions.jsonl"
        self.listings_path = self.dir / "listings.json"

    def kl(self, sym: str) -> dict[int, list[float]]:
        return {int(t): v for t, v in read_json(self.dir / "klines" / f"{sym}.json", {}).items()}

    def save_kl(self, sym: str, kl: dict[int, list[float]]) -> None:
        # Keep full append-only daily history so ledger() replay from first_day never drops older closed trades.
        atomic_write(self.dir / "klines" / f"{sym}.json", json.dumps({str(t): kl[t] for t in sorted(kl)}, separators=(",", ":")))

    def fund(self, sym: str) -> dict[int, float]:
        raw = read_json(self.dir / "funding" / f"{sym}.json", {})
        out: dict[int, float] = {}
        for ms, r in raw.items():
            t = (int(ms) - 1) // DAY
            out[t] = out.get(t, 0.0) + float(r)
        return out

    def fund_raw(self, sym: str) -> dict[str, float]:
        return read_json(self.dir / "funding" / f"{sym}.json", {})

    def filters(self) -> dict:
        return read_json(self.dir / "filters.json", {})

    def save_filters(self, flts: dict) -> None:
        cur = self.filters()
        cur.update(flts)
        atomic_write(self.dir / "filters.json", json.dumps(cur, separators=(",", ":")))


def update_klines(st: Store, syms: list[str], now_ms: int) -> int:
    n = 0
    last_closed = now_ms // DAY - 1
    for sym in syms:
        kl = st.kl(sym)
        if kl and max(kl) >= last_closed:
            continue
        limit = 45 if not kl else min(45, last_closed - max(kl) + 2)
        for r in get(f"/fapi/v1/klines?symbol={sym}&interval=1d&limit={limit}"):
            t = r[0] // DAY
            if (t + 1) * DAY <= now_ms and t not in kl:
                kl[t] = [float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])]
                n += 1
        st.save_kl(sym, kl)
        time.sleep(0.05)
    return n


def update_funding(st: Store, syms: list[str], now_ms: int) -> None:
    for sym in syms:
        p = st.dir / "funding" / f"{sym}.json"
        raw = read_json(p, {})
        start = max((int(x) for x in raw), default=(now_ms - 40 * DAY))
        for x in get(f"/fapi/v1/fundingRate?symbol={sym}&startTime={start + 1}&limit=1000"):
            raw.setdefault(str(x["fundingTime"]), float(x["fundingRate"]))
        atomic_write(p, json.dumps(raw, separators=(",", ":")))
        time.sleep(0.05)


def decide(st: Store, listings: dict, now_ms: int, fetch: bool = True) -> tuple[int, list[dict]]:
    """Log any newly eligible D=10 listing once on its entry day within DECIDE_WINDOW; return (n_added, upcoming)."""
    D = now_ms // DAY
    done = {(r["symbol"], r["entry_day"]) for r in read_jsonl(st.decisions)}
    upcoming = []
    added = 0

    for sym, meta in sorted(listings.items(), key=lambda x: (x[1]["list_day"], x[0])):
        if not meta["trading"] or meta["excluded"]:
            continue
        kl = st.kl(sym)
        # Canonical listing day: min(kl) if klines cover onboarding, else onboardDate day
        L = min(kl) if (kl and abs(min(kl) - meta["list_day"]) <= 2) else meta["list_day"]
        E = L + D_DELAY
        if D < E <= D + D_DELAY:
            upcoming.append(dict(symbol=sym, listed=iso(L * DAY)[:10], entry_date=iso(E * DAY)[:10], days_left=E - D))
        if E != D or (sym, E) in done:
            continue
        if now_ms - D * DAY > DECIDE_WINDOW:
            append_jsonl(st.decisions, dict(symbol=sym, list_day=L, entry_day=E, date=iso(E * DAY)[:10],
                                            made_at=iso(now_ms), status="missed_window"))
            continue
        prev = E - 1
        if prev not in kl:
            continue  # yesterday's closed kline not stored yet -> wait for next hourly retry
        qv = float(kl[prev][4])
        if qv < MIN_QV:
            append_jsonl(st.decisions, dict(symbol=sym, list_day=L, entry_day=E, date=iso(E * DAY)[:10],
                                            made_at=iso(now_ms), status="skipped_liquidity", prev_qv=round(qv, 1)))
            continue
        f_raw = st.fund_raw(sym)
        if not f_raw or min(int(k) for k in f_raw) > (E + 1) * DAY:
            append_jsonl(st.decisions, dict(symbol=sym, list_day=L, entry_day=E, date=iso(E * DAY)[:10],
                                            made_at=iso(now_ms), status="skipped_no_funding", prev_qv=round(qv, 1)))
            continue
        opens = {}
        if fetch:
            for s_op in (sym, *HEDGES):
                r = get(f"/fapi/v1/klines?symbol={s_op}&interval=1d&startTime={E * DAY}&limit=1")
                opens[s_op] = float(r[0][1]) if r and r[0][0] == E * DAY else None
        else:
            for s_op in (sym, *HEDGES):
                k_op = st.kl(s_op)
                opens[s_op] = float(k_op[E][0]) if E in k_op else None
        append_jsonl(st.decisions, dict(
            symbol=sym, list_day=L, entry_day=E, date=iso(E * DAY)[:10],
            made_at=iso(now_ms), status="active", prev_qv=round(qv, 1), opens=opens,
        ))
        added += 1
    return added, upcoming


def summarize_daily(net_map: dict[int, float], days: list[int]) -> dict:
    eq, peak, dd, rows = 1.0, 1.0, 0.0, []
    for t in days:
        v = net_map.get(t, 0.0)
        eq *= 1.0 + v
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1.0)
        rows.append(dict(day=iso(t * DAY)[:10], net=round(v, 6), equity=round(eq, 6)))
    return dict(days=len(rows), equity=round(eq, 6), max_dd=round(dd, 4), daily=rows)


def lot_simulate(
    positions: list[dict],
    pos_syms: list[str],
    hedge_sym: str,
    kl_cache: dict[str, dict[int, list[float]]],
    weights: dict[int, dict[int, float]],
    net_map: dict[int, float],
    days: list[int],
    flts: dict,
    start_eq: float,
) -> dict:
    """Realistic Binance min-notional/step-size lot check for $200 / $1000 accounts."""
    eq, peak, dd = float(start_eq), float(start_eq), 0.0
    skipped, total_legs = 0, 0
    for t in days:
        wt = weights.get(t, {})
        if not wt:
            continue
        # Check hedge total notional & each coin leg notional
        tot_w = sum(wt.values())
        h_px = kl_cache.get(hedge_sym, {}).get(t, [None])[0]
        h_ok = bool(h_px and target_qty(tot_w, eq, h_px, symbol_filter(flts, hedge_sym)))
        exec_w = 0.0
        for i, w in wt.items():
            total_legs += 1
            c_px = kl_cache.get(pos_syms[i], {}).get(t, [None])[0]
            c_ok = bool(c_px and target_qty(-w, eq, c_px, symbol_filter(flts, pos_syms[i])))
            if h_ok and c_ok:
                exec_w += w
            else:
                skipped += 1
        ratio = (exec_w / tot_w) if tot_w > 0 else 0.0
        eq = max(0.0, eq * (1.0 + net_map.get(t, 0.0) * ratio))
        peak = max(peak, eq)
        dd = min(dd, (eq / peak - 1.0) if peak > 0 else -1.0)
    tot_pct = (eq / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
    return dict(start=start_eq, equity=round(eq, 2), total_pct=round(tot_pct, 2),
                max_dd_pct=round(dd * 100.0, 2), days=len(days), skipped_leg_days=skipped, total_leg_days=total_legs)


def ledger(st: Store, now_ms: int) -> dict:
    last_final = now_ms // DAY - 1
    decs = [r for r in read_jsonl(st.decisions) if r.get("status") == "active"]
    kl_cache: dict[str, dict[int, list[float]]] = {h: st.kl(h) for h in HEDGES}
    fd_cache: dict[str, dict[int, float]] = {h: st.fund(h) for h in HEDGES}
    for r in decs:
        s = r["symbol"]
        if s not in kl_cache:
            kl_cache[s] = st.kl(s)
            fd_cache[s] = st.fund(s)

    if decs:
        first_day = min(r["entry_day"] for r in decs)
        days = list(range(first_day, last_final + 1)) if last_final >= first_day else []
    else:
        days = []

    flts = st.filters()
    out = dict(
        now=iso(now_ms),
        last_final_day=iso(last_final * DAY)[:10],
        active_decisions=len(decs),
        books={},
        lots={},
        positions=[],
        vt20_scale={},
    )

    # Precompute unscaled TP50 daily net per hedge so VT20 uses strictly causal realized vol of unscaled TP50
    tp50_base_net: dict[str, dict[int, float]] = {}
    for h_sym in HEDGES:
        ps = []
        for r in decs:
            p = simulate_position(kl_cache[r["symbol"]], kl_cache[h_sym], fd_cache[r["symbol"]], fd_cache[h_sym],
                                  r["entry_day"], H_DAYS, STOP, TP_DROP, last_final=last_final)
            if p is not None:
                ps.append(p)
        bnet, _ = build_book(ps, days, daily_scale=None, coin_tp_cost=MAKER_TP, last_final=last_final)
        tp50_base_net[h_sym] = bnet

    for name, h_sym, tp_drop, use_vt, tp_cost in BOOKS:
        ps, psyms = [], []
        for r in decs:
            p = simulate_position(kl_cache[r["symbol"]], kl_cache[h_sym], fd_cache[r["symbol"]], fd_cache[h_sym],
                                  r["entry_day"], H_DAYS, STOP, tp_drop, last_final=last_final)
            if p is not None:
                ps.append(p)
                psyms.append(r["symbol"])
                if name == "NL_TP50_VT20_BTC":
                    out["positions"].append(dict(
                        symbol=r["symbol"], entry=r["date"], how=p["how"],
                        days=len(p["pnl"]), tp_day=iso(p["tp_day"] * DAY)[:10] if p["tp_day"] else None,
                    ))
        dscale = compute_vol20_scale(tp50_base_net[h_sym], days + [last_final + 1]) if use_vt else None
        if use_vt and days and h_sym not in out["vt20_scale"]:
            out["vt20_scale"][h_sym] = round(dscale[last_final + 1], 4)
        net_m, w_m = build_book(ps, days, daily_scale=dscale, coin_tp_cost=tp_cost, last_final=last_final)
        out["books"][name] = summarize_daily(net_m, days)
        out["lots"][name] = {
            str(int(c)): lot_simulate(ps, psyms, h_sym, kl_cache, w_m, net_m, days, flts, c)
            for c in LOT_SIZES
        }

    for name, h_sym, tp_drop, use_vt, tp_cost in FQ_BOOKS:
        ps_fq, psyms_fq = [], []
        for r in decs:
            p = simulate_position_fq(
                kl_cache[r["symbol"]], kl_cache[h_sym], fd_cache[r["symbol"]], fd_cache[h_sym],
                r["entry_day"], H_DAYS, STOP, tp_drop, STOP_SLIP, INTRADAY_FUND_FRAC, last_final=last_final,
            )
            if p is not None:
                ps_fq.append(p)
                psyms_fq.append(r["symbol"])
        dscale_fq = None
        if use_vt:
            bnet_fq, _ = build_book_fq(ps_fq, days, daily_scale=None, coin_tp_cost=MAKER_TP, last_final=last_final)
            dscale_fq = compute_vol20_scale(bnet_fq, days + [last_final + 1])
        net_fq, w_fq = build_book_fq(ps_fq, days, daily_scale=dscale_fq, coin_tp_cost=tp_cost, last_final=last_final)
        out["books"][name] = summarize_daily(net_fq, days)
        out["lots"][name] = {
            str(int(c)): lot_simulate(ps_fq, psyms_fq, h_sym, kl_cache, w_fq, net_fq, days, flts, c)
            for c in LOT_SIZES
        }

    atomic_write(st.dir / "ledger.json", json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args(argv)
    now = a.now_ms or int(time.time() * 1000)
    D = now // DAY
    st = Store(a.state)
    status = dict(now=iso(now), errors=[], upcoming=[])

    listings = read_json(st.listings_path, {})
    if not a.no_fetch:
        info = get("/fapi/v1/exchangeInfo")
        st.save_filters(parse_exchange_filters(info))
        listings = parse_listings(info)
        atomic_write(st.listings_path, json.dumps(listings, separators=(",", ":")))

        # Only fetch klines/funding for hedges + recently listed candidates (<= 45d) + active/recent decisions
        recent_syms = [s for s, m in listings.items() if m["trading"] and not m["excluded"] and D - m["list_day"] <= 45]
        held_syms = [r["symbol"] for r in read_jsonl(st.decisions)
                     if r.get("status") == "active" and D - r["entry_day"] <= H_DAYS + 2]
        fetch_syms = sorted(set(HEDGES) | set(recent_syms) | set(held_syms))
        status["tracked_symbols"] = len(fetch_syms)
        status["klines_added"] = update_klines(st, fetch_syms, now)
        try:
            update_funding(st, fetch_syms, now)
        except Exception as e:  # noqa: BLE001
            status["errors"].append(f"funding: {e}")

    added, upcoming = decide(st, listings, now, fetch=not a.no_fetch)
    status["decisions_added"] = added
    status["upcoming"] = upcoming[:15]
    lg = ledger(st, now)
    status["active_decisions"] = lg["active_decisions"]
    status["books"] = {k: {x: v[x] for x in ("days", "equity", "max_dd")} for k, v in lg["books"].items()}
    status["vt20_scale"] = lg["vt20_scale"]
    atomic_write(st.dir / "run_status.json", json.dumps(status, indent=1))
    print(json.dumps(status))
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
