"""One clear daily paper message built from the paper state files (stdlib only, read-only).

Layout (user, 2026-11-20): today's position per coin, live vs paper G on SOL, every leg as one line (day | total | DD) in groups,
and a weekly ranking on Mondays. Step alerts (UYARI) and K2C4 trade lines from the step messages are appended unchanged.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

COINS = ("BTC", "ETH", "SOL")
F1_THRESHOLD = 0.75
GROUPS = (
    ("Ana", (("G", "G (canli)"),)),
    ("Adaylar", (("H", "H DXG"), ("B", "B"), ("D", "D"), ("E", "E"))),
    ("Temel", (("A", "A"), ("F", "F"), ("C", "C"))),
)
LOTS_ORDER = ("G", "H", "B", "D", "E", "A", "F", "C", "F_X2", "F_X3")
TR_MONTH = ("Oca", "Sub", "Mar", "Nis", "May", "Haz", "Tem", "Agu", "Eyl", "Eki", "Kas", "Ara")


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jsonl(p):
    try:
        return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    except OSError:
        return []


def tr_day(d):
    d = date.fromisoformat(d[:10])
    return f"{d.day} {TR_MONTH[d.month - 1]}"


def pct(x, nd=2):
    return "-" if x is None else f"{x:+.{nd}f}%"


def compound(vals):
    eq = 1.0
    for v in vals:
        eq *= 1 + v
    return (eq - 1) * 100


def leg_days(state):
    """{leg: {day: daily net (fraction)}} for DONE days of legs A B F G (legs.json) and C D E (ext.json)."""
    out = {}
    for f, legs in (("legs/legs.json", "ABFG"), ("ext/ext.json", "CDEH")):
        for r in (load(Path(state) / f, {}) or {}).get("days", []):
            if r.get("status") == "DONE":
                for k in legs:
                    if r.get(k) is not None:
                        out.setdefault(k, {})[r["time"][:10]] = r[k]
    return out


def summaries(state):
    s = {}
    for f in ("legs/legs.json", "ext/ext.json", "k2c4/k2c4.json"):
        s.update((load(Path(state) / f, {}) or {}).get("summary", {}))
    s.update((load(Path(state) / "status.json", {}) or {}).get("summary", {}))
    return s


def position_lines(status):
    lines = []
    latest = (status or {}).get("latest", {})
    for c in COINS:
        r = latest.get(c)
        if not r:
            lines.append(f"{c}: karar yok")
            continue
        w, z = r.get("CROWD_MA200", 0.0), r.get("z24")
        if not w:
            lines.append(f"{c}: duz | z {z:+.2f}" if z is not None else f"{c}: duz")
            continue
        pos = ("LONG " if w > 0 else "SHORT ") + ("1/3" if abs(w) == 1 else "1/6 (trend tersi)")
        in_g = z is not None and abs(z) >= F1_THRESHOLD
        lines.append(f"{c}: {pos} | z {z:+.2f} | G'de {'var' if in_g else 'yok (esik alti)'}")
    return lines


def live_vs_paper(state, live):
    """Live account change on SOL since the first live plan day vs paper G's SOL rows scaled to the live size (USD)."""
    if live is None or not Path(live).exists():
        return None
    st, lst = load(Path(live) / "state.json"), load(Path(live) / "status.json")
    plans = [e for e in jsonl(Path(live) / "events.jsonl") if e.get("kind") == "PLAN"]
    eq = jsonl(Path(live) / "equity.jsonl")
    if not st or not lst or not plans or not eq or st.get("equity_open") is None:
        return None
    first = min(e["day"][:10] for e in plans)
    start = next((x["equity"] for x in eq if x.get("day", "")[:10] >= first), None)
    legs = load(Path(state) / "legs/legs.json", {}) or {}
    rows = {r["time"][:10]: r for r in legs.get("ledger", {}).get("G", []) if r["symbol"] == "SOL"}
    today = lst.get("day", "")[:10]
    w_live = (lst.get("coins", {}).get("SOL") or {}).get("w")
    w_paper = (rows.get(today) or {}).get("weight")
    cap = st.get("equity_day")
    if start is None or not w_live or not w_paper or not cap:
        return None
    k = w_live / w_paper  # live weight per paper weight (same sign)
    done = [r for d, r in rows.items() if first <= d < today and r["status"] == "DONE"]
    paper_usd = sum(r["net_pct"] / 100 for r in done) * k * cap
    live_usd = st["equity_open"] - start
    return f"canli {live_usd:+.2f} USD | paper G ayni boyutta {paper_usd:+.2f} USD | fark {live_usd - paper_usd:+.2f} ({len(done)} gun, baslangic {tr_day(first)})"


def leg_lines(days, summ, last):
    lines = []
    for title, legs in GROUPS:
        lines.append(title)
        for k, label in legs:
            s = summ.get(k)
            if not s:
                continue
            day = days.get(k, {}).get(last)
            lines.append(f"  {label}: gun {pct(None if day is None else day * 100)} | toplam {pct(s['total_pct'], 1)} | DD {s['max_dd_pct']:.1f}%")
    pf = [(n, summ.get(k)) for k, n in (("PORTFOLIO_F1", "F1 + K2C4"), ("K2C4", "K2C4"), ("TREND_LONG", "TREND_LONG"), ("CROWD_MA200", "resmi v1 (taker)"))]
    pf = [f"{n} {pct(s['total_pct'], 1)}" for n, s in pf if s]
    if pf:
        lines.append("Portfoy / diger: " + " | ".join(pf))
    return lines


def _fmt_lot_cell(cell):
    if not isinstance(cell, dict) or cell.get("total_pct") is None:
        return "-"
    s = pct(cell["total_pct"], 1)
    tot = cell.get("total_sym_days") or cell.get("total_event_days") or cell.get("total_trades") or 0
    sk = cell.get("skipped_sym_days") or cell.get("skipped_event_days") or cell.get("skipped_trades") or 0
    if tot > 0 and sk >= tot:
        return f"{s} (lot alti)"
    return s


def lots_lines(state):
    """Account-size table: total % unlimited | 200 USD | 1000 USD across F1, XSM, UNLOCK and K2C4 paper books."""
    state = Path(state)
    lo = load(state / "lots/lots.json", {}) or {}
    un, legs = lo.get("unlimited", {}), lo.get("legs", {})
    rows = []
    for k in LOTS_ORDER:
        if k in legs and k in un:
            rows.append(f"  {k}: {pct(un[k]['total_pct'], 1)} | {pct(legs[k]['200']['total_pct'], 1)} | {pct(legs[k]['1000']['total_pct'], 1)}")
    xl = load(state / "xsm_paper/ledger.json") or {}
    x_books, x_lots = xl.get("books") or {}, xl.get("lots") or {}
    for k, _ in XSM_NEW_BOOKS:
        if k in x_books and k in x_lots:
            un_pct = (x_books[k].get("equity", 1.0) - 1.0) * 100.0
            rows.append(f"  {k}: {pct(un_pct, 1)} | {_fmt_lot_cell(x_lots[k].get('200'))} | {_fmt_lot_cell(x_lots[k].get('1000'))}")
    ul = load(state / "unlock_paper/ledger.json") or {}
    u_books, u_lots = ul.get("books") or {}, ul.get("lots") or {}
    for uk, lk in (("V0", "UNLOCK_V0"), ("V1", "UNLOCK_V1")):
        if uk in u_books and lk in u_lots:
            un_pct = (u_books[uk].get("equity", 1.0) - 1.0) * 100.0
            rows.append(f"  {lk}: {pct(un_pct, 1)} | {_fmt_lot_cell(u_lots[lk].get('200'))} | {_fmt_lot_cell(u_lots[lk].get('1000'))}")
    kl = load(state / "k2c4/k2c4.json") or {}
    k_sum, k_lots = (kl.get("summary") or {}).get("K2C4"), (kl.get("lots") or {}).get("K2C4")
    if k_sum and k_lots:
        rows.append(f"  K2C4: {pct(k_sum.get('total_pct'), 1)} | {_fmt_lot_cell(k_lots.get('200'))} | {_fmt_lot_cell(k_lots.get('1000'))}")
    return ["Hesap boyu (toplam): sinirsiz | 200$ | 1000$", *rows] if rows else []


def weekly_lines(days, last, extra_days=None):
    end = date.fromisoformat(last)
    week = [(end - timedelta(days=i)).isoformat() for i in range(7)]
    merged = dict(days)
    if extra_days:
        merged.update(extra_days)
    rank = []
    for k, d in merged.items():
        vals = [d[x] for x in sorted(week) if x in d]
        if vals:
            rank.append((compound(vals), k, len(vals)))
    if not rank:
        return []
    rank.sort(reverse=True)
    return [f"Hafta ({tr_day(week[-1])} - {tr_day(last)}) siralama:"] + [f"  {i + 1}. {k} {pct(v, 1)}" + ("" if n == 7 else f" ({n} gun)") for i, (v, k, n) in enumerate(rank)]


XSM_NEW_BOOKS = (
    ("XSM_ENS", "0 gun"),
    ("XSM_7D_K4", "0 gun (ilk Pazar bekleniyor)"),
    ("XSM_SBTC_BH", "0 gun (yeni)"),
    ("XSM_LCAP_BH", "0 gun (yeni)"),
    ("XSM_SBTC", "0 gun (yeni)"),
    ("XSM_LCAP", "0 gun (yeni)"),
)


def new_leg_days(state):
    """{book: {day: daily net (fraction)}} for zero-weight forward paper books (XSM primary + shadow variants)."""
    out = {}
    xl = load(Path(state) / "xsm_paper/ledger.json")
    if xl:
        for k, _ in XSM_NEW_BOOKS:
            daily = (xl.get("books") or {}).get(k, {}).get("daily") or []
            if daily:
                out[k] = {r["day"]: r["net"] for r in daily}
    return out


def new_legs_lines(state, last, decision):
    """Summary lines for the zero-weight forward paper books (XSM + UNLOCK) when present."""
    state = Path(state)
    lines = []
    xl = load(state / "xsm_paper/ledger.json")
    if xl:
        books = xl.get("books") or {}
        for k, empty_note in XSM_NEW_BOOKS:
            b = books.get(k)
            if not b:
                continue
            if not b.get("days"):
                lines.append(f"  {k}: {empty_note}")
            else:
                by_day = {r["day"]: r["net"] for r in b.get("daily") or []}
                dv = by_day.get(last)
                tot = (b["equity"] - 1.0) * 100.0
                dd = b["max_dd"] * 100.0
                lines.append(f"  {k} ({b['days']}g): gun {pct(None if dv is None else dv * 100)} | toplam {pct(tot, 1)} | DD {dd:.1f}%")
        reg = xl.get("btc_regime")
        if isinstance(reg, dict) and "btc_brake" in reg:
            r30_s = "-" if reg.get("btc_r30") is None else f"{reg['btc_r30'] * 100:+.1f}%"
            v20_s = "-" if reg.get("btc_v20") is None else f"{reg['btc_v20'] * 100:.1f}%"
            st_txt = f"ACIK ({reg.get('bh_mult', 0.25):g}x)" if reg["btc_brake"] else "KAPALI (1x)"
            lines.append(f"  XSM BTC freni: {st_txt} | r30 {r30_s} | v20 {v20_s}")
        decs = jsonl(state / "xsm_paper/decisions.jsonl")
        k4s = [r for r in decs if not r.get("missed") and r.get("sub", "").startswith("K4_")]
        pick = next((r for r in reversed(k4s) if decision and r.get("date") == decision), k4s[-1] if k4s else None)
        if pick and pick.get("legs"):
            longs = [s.removesuffix("USDT") for s, v in pick["legs"].items() if v.get("w", 0) > 0]
            shorts = [s.removesuffix("USDT") for s, v in pick["legs"].items() if v.get("w", 0) < 0]
            lines.append(f"  XSM {tr_day(pick['date'])} (K4): L {'/'.join(longs)} | S {'/'.join(shorts)}")
        lcaps = [r for r in decs if not r.get("missed") and r.get("sub", "").startswith("LCAP_")]
        lpick = next((r for r in reversed(lcaps) if decision and r.get("date") == decision), lcaps[-1] if lcaps else None)
        if lpick and lpick.get("legs"):
            llongs = [s.removesuffix("USDT") for s, v in lpick["legs"].items() if v.get("w", 0) > 0]
            lines.append(f"  XSM {tr_day(lpick['date'])} (LCAP): L {'/'.join(llongs)}")
        win = {x for x in (last, decision) if x}
        recent_stops = {}
        for s in jsonl(state / "xsm_paper/stops.jsonl"):
            if s.get("at", "")[:10] in win:
                key = (s.get("day0"), s.get("sym", ""))
                rec = recent_stops.setdefault(key, dict(sym=s.get("sym", "").removesuffix("USDT"), n=0, slip=s.get("slip_bps")))
                rec["n"] += 1
        if recent_stops:
            parts = [f"{v['sym']} ({v['n']} alt-kitap, kayma {v['slip']:+.1f} bps)" if v["slip"] is not None else f"{v['sym']} ({v['n']} alt-kitap)"
                     for v in recent_stops.values()]
            lines.append("  XSM stop: " + ", ".join(parts))

    ul = load(state / "unlock_paper/ledger.json")
    if ul:
        sm = ul.get("summary") or {}
        bk = ul.get("books") or {}
        v0, v1 = bk.get("V0") or {}, bk.get("V1") or {}
        us = load(state / "unlock_paper/run_status.json", {}) or {}
        cal = us.get("calendar")
        cal_txt = f" | takvim {cal[0]}/{cal[1]}" if isinstance(cal, list) and len(cal) == 2 else ""
        v0_tot = (v0.get("equity", 1.0) - 1.0) * 100.0
        v1_tot = (v1.get("equity", 1.0) - 1.0) * 100.0
        v0_dd = v0.get("max_dd", 0.0) * 100.0
        lines.append(f"  UNLOCK ({sm.get('open', 0)} acik, {sm.get('closed', 0)} kapali): V0 {pct(v0_tot, 1)} (DD {v0_dd:.1f}%) | V1 {pct(v1_tot, 1)}{cal_txt}")
        if sm.get("closed"):
            lines.append(f"  UNLOCK kapanan: ort V0 {pct(sm['mean_v0'] * 100)} | V1 {pct(sm['mean_v1'] * 100)} | isabet {sm['hit'] * 100:.0f}%")
        opens = [e for e in (ul.get("events") or []) if not e.get("closed")]
        if opens:
            shown = ", ".join(f"{e['sym']} (T {tr_day(e['T'])})" for e in opens[:6])
            more = f" +{len(opens) - 6}" if len(opens) > 6 else ""
            lines.append(f"  UNLOCK acik: {shown}{more}")
        win = {x for x in (last, decision) if x}
        recent = [r for r in jsonl(state / "unlock_paper/decisions.jsonl") if r.get("decided_at", "")[:10] in win]
        if recent:
            entered = [r["sym"] for r in recent if r.get("status") == "entered"]
            skips = {}
            for r in recent:
                if r.get("status") != "entered":
                    skips[r.get("status", "skip")] = skips.get(r.get("status", "skip"), 0) + 1
            parts = []
            if entered:
                parts.append("girdi: " + ", ".join(entered))
            if skips:
                parts.append("atlandi: " + ", ".join(f"{n} {k.removeprefix('skip_')}" for k, n in sorted(skips.items())))
            if parts:
                lines.append("  UNLOCK son karar: " + " | ".join(parts))

    return ["Yeni bacaklar (0 agirlik):", *lines] if lines else []


def build(state, live=None, extra=(), now=None):
    """The daily message, or None when no leg has a finished day yet."""
    state = Path(state)
    days, summ = leg_days(state), summaries(state)
    done = sorted({d for v in days.values() for d in v})
    if not done:
        return None
    last = done[-1]
    status = load(state / "status.json", {})
    decision = ((status or {}).get("latest", {}).get("SOL") or {}).get("time", "")[:10] or None
    head = f"📄 PAPER (gercek emir yok) | {tr_day(last)} gunu bitti" + (f" · {tr_day(decision)} karari" if decision else "")
    n = (summ.get("G") or {}).get("days")
    out = [head, "", "Pozisyon (00 UTC karari, resmi kayit):", *position_lines(status)]
    lv = live_vs_paper(state, live)
    if lv:
        out += ["", "Canli vs paper (SOL):", lv]
    nl = new_legs_lines(state, last, decision)
    if nl:
        out += ["", *nl]
    out += ["", f"Bacaklar: dun | toplam | DD" + (f" ({n} gun)" if n else ""), *leg_lines(days, summ, last)]
    lots = lots_lines(state)
    if lots:
        out += ["", *lots]
    now = now or time.gmtime()
    if time.strftime("%a", now) == "Mon":
        out += ["", *weekly_lines(days, last, extra_days=new_leg_days(state))]
    extra = [x for x in extra if x.strip()]
    if extra:
        out += ["", "Olaylar:", *extra]
    return "\n".join(out)


def events_from_steps(texts):
    """Step messages worth keeping as-is: alerts (UYARI) and K2C4 open/close lines."""
    keep = []
    for t in texts:
        for x in t.strip().splitlines():
            if "UYARI" in x or " acildi @ " in x or " kapandi (" in x:
                keep.append(x.removeprefix("TradeBOTU ").strip())
    return keep
