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


def lots_lines(state):
    """Account-size table from lots/lots.json: total % unlimited | 200 USD | 1000 USD (exchange lot limits applied)."""
    lo = load(Path(state) / "lots/lots.json", {}) or {}
    un, legs = lo.get("unlimited", {}), lo.get("legs", {})
    rows = []
    for k in LOTS_ORDER:
        if k in legs and k in un:
            rows.append(f"  {k}: {pct(un[k]['total_pct'], 1)} | {pct(legs[k]['200']['total_pct'], 1)} | {pct(legs[k]['1000']['total_pct'], 1)}")
    return ["Hesap boyu (toplam): sinirsiz | 200$ | 1000$", *rows] if rows else []


def weekly_lines(days, last):
    end = date.fromisoformat(last)
    week = [(end - timedelta(days=i)).isoformat() for i in range(7)]
    rank = []
    for k, d in days.items():
        vals = [d[x] for x in sorted(week) if x in d]
        if vals:
            rank.append((compound(vals), k, len(vals)))
    if not rank:
        return []
    rank.sort(reverse=True)
    return [f"Hafta ({tr_day(week[-1])} - {tr_day(last)}) siralama:"] + [f"  {i + 1}. {k} {pct(v, 1)}" + ("" if n == 7 else f" ({n} gun)") for i, (v, k, n) in enumerate(rank)]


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
    out += ["", f"Bacaklar: dun | toplam | DD" + (f" ({n} gun)" if n else ""), *leg_lines(days, summ, last)]
    lots = lots_lines(state)
    if lots:
        out += ["", *lots]
    now = now or time.gmtime()
    if time.strftime("%a", now) == "Mon":
        out += ["", *weekly_lines(days, last)]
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
