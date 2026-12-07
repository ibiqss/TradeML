"""One clean, mobile-friendly daily Telegram summary for all 3 active TradeBOTU engines + live SOL (stdlib only, read-only).

Layout (2026-12-07 cleanup):
  - Header: finished day + today's decision day
  - CANLI (SOL · H + SPK30): live equity, today's live target/TP, and 1:1 $25 SOL dry mirror (H_SOL vs H_SOL_SPK)
  - MOTOR 1 (CROWD BTC/ETH/SOL): concise 1-line coin signal + $1000 dry tracks (F/G/H/H_SPK/H_PB15) + paper G/H ref
  - MOTOR 2 (XSM 669 Altcoin): 7D_K4 vs 7D_K4_SPK30, ALL7_SPK30 vs 50bp stress, ENS_SPK30, latest K4 L/S, stops/TP touches
  - MOTOR 3 (NL Yeni Listeleme): active count, upcoming listings, NL_BASE vs NL_TP50_VT20 (BTC/ETH/SOL)
  - YAN BACAK (UNLOCK): open/closed count + V0/V1
  - Monday weekly ranking (active engines only) + any UYARI alerts from step outbox.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

COINS = ("BTC", "ETH", "SOL")
F1_THRESHOLD = 0.75
TR_MONTH = ("Oca", "Sub", "Mar", "Nis", "May", "Haz", "Tem", "Agu", "Eyl", "Eki", "Kas", "Ara")

XSM_PRIMARY_BOOKS = (
    ("XSM_7D_K4", "7D_K4"),
    ("XSM_7D_K4_SPK30", "7D_K4_SPK30"),
    ("XSM_ALL7_SPK30", "ALL7_SPK30"),
    ("XSM_ALL7_SPK30_50BP", "ALL7_50bp"),
    ("XSM_ENS_SPK30", "ENS_SPK30"),
)
ACTIVE_WEEKLY_LEGS = ("F", "G", "H")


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


def pct(x, nd=1):
    return "-" if x is None else f"{x:+.{nd}f}%"


def compound(vals):
    eq = 1.0
    for v in vals:
        eq *= 1 + v
    return (eq - 1) * 100


def leg_days(state):
    """{leg: {day: daily net (fraction)}} for DONE days of legs A B F G (legs.json) and C D E H (ext.json)."""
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


def _fmt_fleet_acct(accts, key, label):
    a = (accts or {}).get(key)
    if not a or a.get("equity") is None:
        return None
    kill = " KILL" if a.get("killed") else ""
    return f"{label} {a['equity']:.0f}$ ({pct(a.get('total_pct'), 1)}){kill}"


def _fmt_fleet_small(accts, key, label):
    a = (accts or {}).get(key)
    if not a or a.get("equity") is None:
        return None
    kill = " KILL" if a.get("killed") else ""
    return f"{label} {a['equity']:.2f}$ ({pct(a.get('total_pct'), 1)}){kill}"


def live_section(live, status):
    """Clean 1-2 line summary for live SOL + 1:1 $25 SOL dry mirror."""
    if live is None or not Path(live).exists():
        return []
    live = Path(live)
    lst = load(live / "status.json")
    if not lst:
        return []
    eq = lst.get("equity")
    sol = (lst.get("coins") or {}).get("SOL") or {}
    w = sol.get("w") or 0.0
    z = ((status or {}).get("latest") or {}).get("SOL", {}).get("z24")
    if abs(w) < 1e-9:
        pos_txt = f"duz (z {z:+.2f})" if z is not None else "duz"
    else:
        side = "LONG" if w > 0 else "SHORT"
        tp = f" · TP {sol['tp_price']:g}" if sol.get("tp_price") else ""
        vc = f" · vc {sol['volcap']:.2f}" if sol.get("volcap") is not None and sol["volcap"] < 0.999 else ""
        pos_txt = f"{side} {abs(w):.2f}x{tp}{vc}"
    kill_txt = " · KILLED" if lst.get("killed") else ""
    eq_txt = f"{eq:.2f}$" if eq is not None else "-"
    lines = [f"🔴 CANLI (SOL · H+SPK30): {eq_txt} | {pos_txt}{kill_txt}"]

    fleet = load(live / "fleet/fleet.json") or {}
    accts = fleet.get("accounts") or {}
    mirrors = [x for x in (
        _fmt_fleet_small(accts, "H_SOL_25", "H_SOL"),
        _fmt_fleet_small(accts, "H_SOL_SPK_25", "H_SOL_SPK"),
    ) if x]
    if mirrors:
        lines.append("  25$ ayna: " + " | ".join(mirrors))
    return lines


def motor1_section(state, live, status, days, summ, last):
    """Motor 1 (CROWD BTC/ETH/SOL): compact 1-line signal, $1000 dry comparison, and paper G/H reference."""
    latest = (status or {}).get("latest", {})
    sig_parts = []
    for c in COINS:
        r = latest.get(c)
        if not r:
            sig_parts.append(f"{c} -")
            continue
        w, z = r.get("CROWD_MA200", 0.0), r.get("z24")
        active = bool(w) and (z is not None and abs(z) >= F1_THRESHOLD)
        if not active:
            sig_parts.append(f"{c} duz")
        else:
            sig_parts.append(f"{c} {'L' if w > 0 else 'S'}")
    lines = ["1️⃣ MOTOR 1 — CROWD (BTC/ETH/SOL)", "  Sinyal: " + " · ".join(sig_parts)]

    fleet = load(Path(live) / "fleet/fleet.json") if (live is not None and Path(live).exists()) else None
    accts = (fleet or {}).get("accounts") or {}
    dry_parts = [x for x in (
        _fmt_fleet_acct(accts, "F_1000", "F"),
        _fmt_fleet_acct(accts, "G_1000", "G"),
        _fmt_fleet_acct(accts, "H_1000", "H"),
        _fmt_fleet_acct(accts, "H_SPK_1000", "H_SPK"),
        _fmt_fleet_acct(accts, "H_PB15_1000", "H_PB15"),
    ) if x]
    if dry_parts:
        lines.append("  1000$ dry: " + " | ".join(dry_parts))

    ref_parts = []
    for k in ("G", "H"):
        s = summ.get(k)
        if not s:
            continue
        dv = days.get(k, {}).get(last)
        d_txt = "" if dv is None else f" (dun {pct(dv * 100, 2)})"
        ref_parts.append(f"{k} {pct(s['total_pct'], 1)} DD {s['max_dd_pct']:.1f}%{d_txt}")
    if ref_parts:
        n_g = (summ.get("G") or {}).get("days")
        tag = f"Paper ({n_g}g): " if n_g else "Paper: "
        lines.append("  " + tag + " | ".join(ref_parts))
    return lines


def _fmt_book_line(books, key, label, last):
    b = (books or {}).get(key)
    if not b or not b.get("days"):
        return None
    by_day = {r["day"]: r["net"] for r in b.get("daily") or []}
    dv = by_day.get(last)
    tot = (b["equity"] - 1.0) * 100.0
    dd = b["max_dd"] * 100.0
    d_txt = f"dun {pct(dv * 100, 2)} | " if dv is not None else ""
    return f"{label} ({b['days']}g): {d_txt}{pct(tot, 1)} (DD {dd:.1f}%)"


def motor2_section(state, last, decision):
    """Motor 2 (XSM 669 Altcoin): base vs SPK30, ALL7 vs 50bp stress, latest K4 basket, stops & TP touches."""
    state = Path(state)
    xl = load(state / "xsm_paper/ledger.json")
    if not xl:
        return []
    books = xl.get("books") or {}
    lines = ["2️⃣ MOTOR 2 — XSM (669 Altcoin)"]

    b_sun = books.get("XSM_7D_K4") or {}
    b_sun_spk = books.get("XSM_7D_K4_SPK30") or {}
    if b_sun.get("days") and b_sun_spk.get("days"):
        t0, dd0 = (b_sun["equity"] - 1) * 100, b_sun["max_dd"] * 100
        t1, dd1 = (b_sun_spk["equity"] - 1) * 100, b_sun_spk["max_dd"] * 100
        lines.append(f"  7D_K4 ({b_sun['days']}g): {pct(t0, 1)} (DD {dd0:.1f}%) → SPK30 {pct(t1, 1)} (DD {dd1:.1f}%)")
    else:
        for k, lbl in (("XSM_7D_K4", "7D_K4"), ("XSM_7D_K4_SPK30", "7D_K4_SPK30")):
            s = _fmt_book_line(books, k, lbl, last)
            if s:
                lines.append("  " + s)

    b_all = books.get("XSM_ALL7_SPK30") or {}
    b_50 = books.get("XSM_ALL7_SPK30_50BP") or {}
    if b_all.get("days"):
        t_all, dd_all = (b_all["equity"] - 1) * 100, b_all["max_dd"] * 100
        s50 = f" | 50bp stres {pct((b_50['equity'] - 1) * 100, 1)}" if b_50.get("days") else ""
        lines.append(f"  ALL7_SPK30 ({b_all['days']}g): {pct(t_all, 1)} (DD {dd_all:.1f}%){s50}")
    elif books.get("XSM_ENS", {}).get("days"):
        s = _fmt_book_line(books, "XSM_ENS", "ENS", last)
        if s:
            lines.append("  " + s)

    decs = jsonl(state / "xsm_paper/decisions.jsonl")
    k4s = [r for r in decs if not r.get("missed") and r.get("sub", "").startswith("K4_")]
    pick = next((r for r in reversed(k4s) if decision and r.get("date") == decision), k4s[-1] if k4s else None)
    if pick and pick.get("legs"):
        longs = [s.removesuffix("USDT") for s, v in pick["legs"].items() if v.get("w", 0) > 0]
        shorts = [s.removesuffix("USDT") for s, v in pick["legs"].items() if v.get("w", 0) < 0]
        lines.append(f"  Sepet {tr_day(pick['date'])}: L {'/'.join(longs)} | S {'/'.join(shorts)}")

    win = {x for x in (last, decision) if x}
    stops = {s.get("sym", "").removesuffix("USDT") for s in jsonl(state / "xsm_paper/stops.jsonl") if s.get("at", "")[:10] in win}
    tps = {s.get("sym", "").removesuffix("USDT") for s in jsonl(state / "xsm_paper/tp_touches.jsonl") if s.get("at", "")[:10] in win}
    ev_parts = []
    if tps:
        ev_parts.append("TP: " + ", ".join(sorted(tps)))
    if stops:
        ev_parts.append("STOP: " + ", ".join(sorted(stops)))
    if ev_parts:
        lines.append("  Gun ici: " + " | ".join(ev_parts))
    return lines


def motor3_section(state):
    """Motor 3 (NL Yeni Listeleme): active positions, upcoming listings, and VT20 BTC/ETH/SOL performance."""
    state = Path(state)
    nl = load(state / "nl_paper/ledger.json")
    ns = load(state / "nl_paper/run_status.json")
    if not nl and not ns:
        return []
    lines = ["3️⃣ MOTOR 3 — NL (Yeni Listeleme)"]
    act = (nl or {}).get("active_decisions", 0)
    up = (ns or {}).get("upcoming") or []
    books = (nl or {}).get("books") or {}
    b_btc = books.get("NL_TP50_VT20_BTC") or {}
    if b_btc.get("days"):
        parts = []
        for k, lbl in (("NL_BASE_BTC", "Baz"), ("NL_TP50_VT20_BTC", "BTC"), ("NL_TP50_VT20_ETH", "ETH"), ("NL_TP50_VT20_SOL", "SOL")):
            b = books.get(k) or {}
            if b.get("days"):
                parts.append(f"{lbl} {pct((b['equity'] - 1) * 100, 1)} (DD {b['max_dd'] * 100:.1f}%)")
        lines.append(f"  TP50+VT20 ({act} karar): " + " | ".join(parts))
    else:
        up_txt = ", ".join(f"{u['symbol'].removesuffix('USDT')} ({u['days_left']}g)" for u in up[:4]) if up else "yeni perp yok"
        lines.append(f"  Aktif: {act} · Siradaki: {up_txt}")
    return lines


def unlock_section(state):
    """Side leg (UNLOCK): 1-2 compact lines."""
    ul = load(Path(state) / "unlock_paper/ledger.json")
    if not ul:
        return []
    sm = ul.get("summary") or {}
    bk = ul.get("books") or {}
    v0, v1 = bk.get("V0") or {}, bk.get("V1") or {}
    v0_tot = (v0.get("equity", 1.0) - 1.0) * 100.0
    v1_tot = (v1.get("equity", 1.0) - 1.0) * 100.0
    v0_dd = v0.get("max_dd", 0.0) * 100.0
    opens = [e for e in (ul.get("events") or []) if not e.get("closed")]
    open_txt = " · " + ", ".join(f"{e['sym']} ({tr_day(e['T'])})" for e in opens[:4]) if opens else ""
    return [f"📌 UNLOCK ({sm.get('open', 0)} acik, {sm.get('closed', 0)} kapali): V0 {pct(v0_tot, 1)} (DD {v0_dd:.1f}%) | V1 {pct(v1_tot, 1)}{open_txt}"]


def new_leg_days(state):
    """{book: {day: daily net}} for active XSM + NL forward books (used for Monday ranking)."""
    out = {}
    xl = load(Path(state) / "xsm_paper/ledger.json")
    if xl:
        for k in ("XSM_7D_K4_SPK30", "XSM_ALL7_SPK30"):
            daily = (xl.get("books") or {}).get(k, {}).get("daily") or []
            if daily:
                out[k] = {r["day"]: r["net"] for r in daily}
    nl = load(Path(state) / "nl_paper/ledger.json")
    if nl:
        daily = (nl.get("books") or {}).get("NL_TP50_VT20_BTC", {}).get("daily") or []
        if daily:
            out["NL_VT20"] = {r["day"]: r["net"] for r in daily}
    return out


def weekly_lines(days, last, extra_days=None):
    end = date.fromisoformat(last)
    week = [(end - timedelta(days=i)).isoformat() for i in range(7)]
    merged = {k: days[k] for k in ACTIVE_WEEKLY_LEGS if k in days}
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
    items = [f"{i + 1}.{k} {pct(v, 1)}" for i, (v, k, _n) in enumerate(rank)]
    return [f"🏆 Hafta ({tr_day(week[-1])}-{tr_day(last)}): " + " · ".join(items)]


def build(state, live=None, extra=(), now=None):
    """Compact daily Telegram summary across Live SOL + Motors 1, 2, 3 + Unlock."""
    state = Path(state)
    days, summ = leg_days(state), summaries(state)
    done = sorted({d for v in days.values() for d in v})
    if not done:
        return None
    last = done[-1]
    status = load(state / "status.json", {})
    decision = ((status or {}).get("latest", {}).get("SOL") or {}).get("time", "")[:10] or None
    head = f"📊 GUNLUK OZET | {tr_day(last)} bitti" + (f" · {tr_day(decision)} karari" if decision else "")

    out = [head]
    for sec in (
        live_section(live, status),
        motor1_section(state, live, status, days, summ, last),
        motor2_section(state, last, decision),
        motor3_section(state),
        unlock_section(state),
    ):
        if sec:
            out += ["", *sec]

    now = now or time.gmtime()
    if time.strftime("%a", now) == "Mon":
        wk = weekly_lines(days, last, extra_days=new_leg_days(state))
        if wk:
            out += ["", *wk]

    extra = [x for x in extra if x.strip()]
    if extra:
        out += ["", "⚠️ Olaylar:", *extra]
    return "\n".join(out)


def events_from_steps(texts):
    """Keep only genuine alerts (UYARI) from step outbox (drop legacy K2C4/A-E noise)."""
    keep = []
    for t in texts:
        for x in t.strip().splitlines():
            if "UYARI" in x:
                keep.append(x.removeprefix("TradeBOTU ").strip())
    return keep
