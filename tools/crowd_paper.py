"""CROWD_MA200 paper recorder: live public Binance data -> daily decisions + paper ledger. No keys, no orders.

Rule (frozen, identical to tools/crowd_forward.py at tag crowd-forward-source-20261014):
  z    = 90-day (2160 h, min 720) z-score of the Binance global account long/short ratio, as-of each hour close (value known
         at its API timestamp = Vision create_time + 5 min; stale after 2 h);
  z24  = 24-hour mean of z (min 12);  at 00:00 UTC: z24 > 0.5 -> short, z24 < -0.5 -> long, else flat;
  size = 1/3 of equity per coin when the side agrees with close vs 200-day SMA of 00:00 closes (min 60 days), else 1/6;
  held 24 h; paper cost 10 bps per side on weight changes; actual funding.
Python standard library only (runs on the 1 GB shadow host). Stores are append-only: an existing timestamp is never rewritten.
Decisions are appended once to decisions.jsonl with the time they were made; the ledger is recomputed from that log.

Usage: python3 crowd_paper.py --state DIR [--seed SEED.json] [--no-fetch]
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SYMBOLS = ("BTC", "ETH", "SOL")
START_MS = 1791936000000  # 2026-10-14T00:00:00Z, forward lockbox start
H = 3_600_000
DAY = 24 * H
Z_WIN, Z_MIN = 2160, 720
MAX_AGE = 2 * H
COST = 0.001
API = "https://fapi.binance.com"


def iso(ms):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def ms_iso(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")) * 1000


LATE_MIN = 60  # a decision recorded later than this after its 00:00 bar could not have traded at that bar


def entry_ms(d):
    """(bar close the position is booked from, late?). On time: the decision hour. Late (recorder down, inputs arrived late): the first bar
    close after the decision was recorded; the 00:00 price was not tradable then (2026-10-19 audit F3)."""
    t = ms_iso(d["time"])
    if (d.get("decision_delay_min") or 0) <= LATE_MIN:
        return t, False
    return -(-ms_iso(d["decided_at"]) // H) * H, True


def span(d, nxt, now_ms):
    """Booking span of a daily decision: (entry, end, final, late). The position runs until the next day's decision of the same coin enters
    (its entry, later than t + 24h when that one was late); final once the next decision is logged or can no longer appear."""
    t = ms_iso(d["time"])
    e, late = entry_ms(d)
    end = entry_ms(nxt)[0] if nxt is not None and ms_iso(nxt["time"]) == t + DAY else t + DAY
    return min(e, end), end, nxt is not None or now_ms >= t + DAY + 2 * H, late


def get(path):
    req = urllib.request.Request(API + path, headers={"User-Agent": "tradebotu-crowd-paper"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_store(state, s):
    p = state / f"store_{s}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: {int(t): v for t, v in d[k].items()} for k in ("ratio", "kline", "funding")}
    return dict(ratio={}, kline={}, funding={})


def save_store(state, s, st):
    atomic_write(state / f"store_{s}.json", json.dumps({k: {str(t): v for t, v in sorted(st[k].items())} for k in st}, separators=(",", ":")))


def add(d, key, value):
    """Append-only: never overwrite an existing timestamp."""
    if key not in d:
        d[key] = value
        return 1
    return 0


def fetch(st, s, now_ms):
    n = 0
    sym = f"{s}USDT"
    last_k = max(st["kline"]) if st["kline"] else now_ms - 1500 * H
    limit = int(min(1500, max(3, (now_ms - last_k) // H + 3)))
    for row in get(f"/fapi/v1/klines?symbol={sym}&interval=1h&limit={limit}"):
        o = int(row[0])
        if o + H <= now_ms:  # closed bars only
            n += add(st["kline"], o, float(row[4]))
    last_r = max(st["ratio"]) if st["ratio"] else 0
    end = None
    for _ in range(20):
        q = f"/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=500" + (f"&endTime={end}" if end else "")
        rows = get(q)
        if not rows:
            break
        for x in rows:
            t = int(x["timestamp"])
            if t <= now_ms:
                n += add(st["ratio"], t, float(x["longShortRatio"]))
        first = min(int(x["timestamp"]) for x in rows)
        if first <= last_r:
            break
        end = first - 1
    last_f = max(st["funding"]) if st["funding"] else now_ms - 30 * DAY
    for x in get(f"/fapi/v1/fundingRate?symbol={sym}&startTime={last_f + 1}&limit=1000"):
        t = int(x["fundingTime"])
        if t <= now_ms:
            n += add(st["funding"], t, float(x["fundingRate"]))
    return n


def frame(st, now_ms):
    """Hourly grid (bar close times) with close, as-of ratio, hourly funding, z, z24 and SMA regime (crowd_forward semantics)."""
    if not st["kline"]:
        return []
    t0 = max(min(st["kline"]) + H, START_MS - 230 * DAY)
    t1 = (now_ms // H) * H
    grid = list(range(t0, t1 + 1, H))
    rk = sorted(st["ratio"])
    fund = {}
    for ft, r in st["funding"].items():
        c = (ft // H) * H  # floor: the 00:00:00.002 settlement belongs to the position held over the bar ending 00:00 (2026-10-19 audit)
        fund[c] = fund.get(c, 0.0) + r
    rows, j = [], -1
    for t in grid:
        while j + 1 < len(rk) and rk[j + 1] <= t:
            j += 1
        g = st["ratio"][rk[j]] if j >= 0 and t - rk[j] <= MAX_AGE else None
        rows.append(dict(t=t, close=st["kline"].get(t - H), glob=g, fund=fund.get(t, 0.0)))
    # rolling z over the last 2160 grid points (non-missing values, min 720), sample std; computed only where z24 is needed
    vals = [r["glob"] for r in rows]
    need = set()
    for i, r in enumerate(rows):
        if (r["t"] >= START_MS - DAY and (r["t"] // H) % 24 == 0) or i == len(rows) - 1:
            need.update(range(max(0, i - 23), i + 1))
    for i, r in enumerate(rows):
        z = None
        v = vals[i]
        if i in need and v is not None:
            win = [x for x in vals[max(0, i - Z_WIN + 1):i + 1] if x is not None]
            if len(win) >= Z_MIN:
                m = sum(win) / len(win)
                sd = math.sqrt(sum((x - m) ** 2 for x in win) / (len(win) - 1))
                z = (v - m) / sd if sd > 0 else None
        r["z"] = z
    for i, r in enumerate(rows):
        w = [x["z"] for x in rows[max(0, i - 23):i + 1] if x["z"] is not None] if i in need else []
        r["z24"] = sum(w) / len(w) if len(w) >= 12 else None
    daily = [r for r in rows if (r["t"] // H) % 24 == 0]
    regime_by_t, last = {}, None
    for i, r in enumerate(daily):
        w = [x["close"] for x in daily[max(0, i - 199):i + 1] if x["close"] is not None]
        reg = None
        if r["close"] is not None and len(w) >= 60:
            sma = sum(w) / len(w)
            reg = (r["close"] > sma) - (r["close"] < sma)
        if reg is not None:
            last = float(reg)
        regime_by_t[r["t"]] = last
    for r in rows:
        r["regime"] = regime_by_t.get(r["t"])
    return rows


def telegram(text):
    """Send via the host's existing bot (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID from the systemd EnvironmentFile).
    Returns True (sent), False (failed, retry next run) or None (not configured). The token never enters logs or state."""
    box = os.environ.get("TELEGRAM_OUTBOX")
    if box:  # paper chain under crowd_paper_runner: collected and sent as one digest per run (2026-11-15)
        try:
            with open(box, "a", encoding="utf-8") as fh:
                fh.write(text.rstrip("\n") + "\n\x1e\n")
            return True
        except OSError:
            return False
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return None
    data = urllib.parse.urlencode(dict(chat_id=chat, text=text, disable_web_page_preview="true")).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data), timeout=20) as r:
            return bool(json.loads(r.read()).get("ok"))
    except Exception:
        return False


def fmt_pct(x):
    return f"{x:+.2f}%"


def decision_message(day, rows, ledger, summary):
    lines = [f"TradeBOTU CROWD_MA200 paper | {day} 00:00 UTC"]
    for r in sorted(rows, key=lambda x: SYMBOLS.index(x["symbol"])):
        w = r["CROWD_MA200"] / 3
        if w == 0:
            pos = "duz"
        else:
            pos = ("LONG " if w > 0 else "SHORT ") + ("1/3" if abs(r["CROWD_MA200"]) == 1 else "1/6")
            if abs(r["CROWD_MA200"]) == 0.5:
                pos += " (200g trendin tersi, yarim boyut)"
        lines.append(f"{r['symbol']}: {pos} | z24 {r['z24']:+.2f}" + ("" if r.get("inputs_complete", True) else " | veri eksikti"))
    prev_days = sorted({x["time"][:10] for x in ledger["CROWD_MA200"] if x["status"] == "DONE" and x["time"][:10] < day})
    if prev_days:
        last = prev_days[-1]
        net = sum(x["net_pct"] for x in ledger["CROWD_MA200"] if x["time"][:10] == last and x["status"] == "DONE")
        lines.append(f"Onceki gun ({last}): {fmt_pct(net)}")
    sm = summary["CROWD_MA200"]
    lines.append(f"Toplam: {fmt_pct(sm['total_pct'])} ({sm['days']} gun) | Maks DD: {sm['max_dd_pct']:.2f}%")
    lines.append("Paper kayit: emir yok, anahtar yok.")
    return "\n".join(lines)


def notify(state, all_rows, ledger, summary, now_ms, enabled):
    p = state / "notified.json"
    sent = set(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else set()
    out = {}
    by_day = {}
    for r in all_rows:
        by_day.setdefault(r["time"][:10], []).append(r)
    complete_days = sorted(d for d, rs in by_day.items() if len(rs) == len(SYMBOLS))
    for d in complete_days[:-1]:  # never back-send older days
        sent.add(f"decision:{d}")
    jobs = []
    if complete_days and f"decision:{complete_days[-1]}" not in sent:
        d = complete_days[-1]
        jobs.append((f"decision:{d}", decision_message(d, by_day[d], ledger, summary)))
    today = iso(now_ms)[:10]
    t0 = calendar.timegm(time.strptime(today, "%Y-%m-%d")) * 1000
    if t0 >= START_MS and now_ms >= t0 + H and today not in complete_days and f"alert:{today}" not in sent:
        jobs.append((f"alert:{today}", f"TradeBOTU CROWD_MA200 paper | UYARI: {today} 00:00 karari 01:00 UTC'ye kadar yazilamadi "
                                       f"(veri/baglanti). Kaydedici her saat yeniden deneyecek."))
    for key, text in jobs:
        res = telegram(text) if enabled else None
        out[key] = {True: "SENT", False: "FAILED_RETRY", None: "NOT_CONFIGURED"}[res]
        if res:
            sent.add(key)
    atomic_write(p, json.dumps(sorted(sent)))
    return out


def decide(r):
    z = r["z24"]
    side = 0.0 if z is None else (-1.0 if z > .5 else (1.0 if z < -.5 else 0.0))
    reg = r["regime"]
    weight = 0.0 if side == 0 else (1.0 if reg is not None and side * reg > 0 else 0.5)
    return side, side * weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--seed")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--now-ms", type=int)
    ap.add_argument("--start-ms", type=int, help="testing only: decisions from this time instead of the lockbox start")
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()
    global START_MS
    START_MS = a.start_ms or START_MS
    state = Path(a.state)
    state.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        import fcntl
        lock = open(state / ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    now_ms = a.now_ms or int(time.time() * 1000)
    status = dict(run_at=iso(int(time.time() * 1000)), now=iso(now_ms), code_sha256=code_sha, symbols={})
    log_p = state / "decisions.jsonl"
    logged = [json.loads(x) for x in log_p.read_text(encoding="utf-8").splitlines() if x.strip()] if log_p.exists() else []
    keys = {(d["symbol"], d["time"]) for d in logged}
    seed = json.loads(Path(a.seed).read_text(encoding="utf-8")) if a.seed else None
    frames, new = {}, []
    for s in SYMBOLS:
        st = load_store(state, s)
        added = 0
        if seed:
            for k in ("ratio", "kline", "funding"):
                for t, v in seed[s][k].items():
                    added += add(st[k], int(t), v)
        err = None
        if not a.no_fetch:
            try:
                added += fetch(st, s, now_ms)
            except Exception as e:  # network failure: keep the store, retry next run
                err = repr(e)[:300]
        save_store(state, s, st)
        rows = frame(st, now_ms)
        frames[s] = rows
        price = None
        if not a.no_fetch and err is None:
            try:
                price = float(get(f"/fapi/v1/ticker/price?symbol={s}USDT")["price"])
            except Exception as e:
                err = repr(e)[:300]
        for r in rows:
            t = r["t"]
            if t < START_MS or (t // H) % 24 or (s, iso(t)) in keys:
                continue
            complete = r["close"] is not None and t in st["ratio"]
            if not complete and now_ms < t + H:
                continue  # wait for the 00:00 bar close / ratio point, decide on a later run
            if r["z24"] is None:
                continue
            side, ma200 = decide(r)
            new.append(dict(symbol=s, time=iso(t), z24=round(r["z24"], 4), side=side, sma_regime=r["regime"], CROWD_MA200=ma200, CROWD_P1=side,
                            close_at_decision_time=r["close"], inputs_complete=complete, decided_at=iso(now_ms),
                            decision_delay_min=round((now_ms - t) / 60000, 1), ticker_price_at_record=price if now_ms < t + H else None,
                            code_sha256=code_sha))
        status["symbols"][s] = dict(added=added, error=err, ratio_last=iso(max(st["ratio"])) if st["ratio"] else None,
                                    kline_last_open=iso(max(st["kline"])) if st["kline"] else None,
                                    z24_now=None if not rows or rows[-1]["z24"] is None else round(rows[-1]["z24"], 4))
    if new:
        with log_p.open("a", encoding="utf-8") as fh:
            for row in sorted(new, key=lambda r: (r["time"], r["symbol"])):
                fh.write(json.dumps(row) + "\n")
    all_rows = sorted(logged + new, key=lambda r: (r["symbol"], r["time"]))
    ledger = {"CROWD_MA200": [], "CROWD_P1": []}
    prev = {(s, k): 0.0 for s in SYMBOLS for k in ledger}
    index = {s: {x["t"]: i for i, x in enumerate(frames[s])} for s in SYMBOLS}
    for i, r in enumerate(all_rows):
        rows, idx = frames[r["symbol"]], index[r["symbol"]]
        nxt = all_rows[i + 1] if i + 1 < len(all_rows) and all_rows[i + 1]["symbol"] == r["symbol"] else None
        e, end, final, late = span(r, nxt, now_ms)
        j = idx.get(e)
        if j is None or rows[j]["close"] is None:
            continue
        je = idx.get(end)
        done = final and je is not None and rows[je]["close"] is not None
        k = je if done else len(rows) - 1
        while rows[k]["close"] is None:
            k -= 1
        move = rows[k]["close"] / rows[j]["close"] - 1
        fund = sum(x["fund"] for x in rows[j + 1:k + 1])
        for name in ledger:
            w = r[name] / 3
            net = w * move - w * fund - abs(w - prev[(r["symbol"], name)]) * COST
            prev[(r["symbol"], name)] = w
            ledger[name].append(dict(symbol=r["symbol"], time=r["time"], weight=round(w, 4), status="DONE" if done else "PENDING", net_pct=round(net * 100, 4),
                                     **({"late_entry": iso(e)} if late else {})))
    summary = {}
    for name, items in ledger.items():
        daily = {}
        for x in items:
            if x["status"] == "DONE":
                daily[x["time"]] = daily.get(x["time"], 0.0) + x["net_pct"] / 100
        eq, peak, dd = 1.0, 1.0, 0.0
        for d in sorted(daily):
            eq *= 1 + daily[d]
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
        summary[name] = dict(days=len(daily), total_pct=round((eq - 1) * 100, 2), max_dd_pct=round(dd * 100, 2),
                             pending=sum(x["status"] == "PENDING" for x in items))
    status["summary"] = summary
    status["telegram"] = notify(state, all_rows, ledger, summary, now_ms, enabled=not a.no_telegram and not a.no_fetch)
    status["latest"] = {s: next((r for r in reversed(all_rows) if r["symbol"] == s), None) for s in SYMBOLS}
    atomic_write(state / "ledger.json", json.dumps(dict(schema_version="crowd_paper_ledger_v1", lockbox_start=iso(START_MS), **status,
                                                        logged_decisions=len(all_rows), new_decisions=len(new), ledger=ledger), indent=1))
    atomic_write(state / "status.json", json.dumps(status, indent=1))
    print(json.dumps(dict(now=status["now"], new=len(new), summary=summary, symbols=status["symbols"])))


if __name__ == "__main__":
    main()
