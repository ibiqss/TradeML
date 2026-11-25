"""SCREEN of Binance rule changes parsed from article bodies: collateral ratio cut / raise, leverage tier cut / raise, margin pair delist.

Plan: analysis/reports/forced_flow_screen_20261125/PLAN_rule_changes_screen.md (commit d1a6c735, before price data). Not evidence.
Windows: PRE (T_ann + 1 h -> T_eff) and POST (T_eff -> + 72 h), coin minus BTC, same-coin random control 7-45 days away.
Usage: py tools/rule_changes_screen.py [--download] [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import announce_events as ae  # noqa: E402
import forced_flow_screen as ff  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/forced_flow_screen_20261125/PLAN_rule_changes_screen.md"
BODIES = ROOT / "data/snapshots/binance_bodies_20261125/cache"
REP = ff.REP
H = pd.Timedelta(hours=1)
POST_H = 72
DRAWS = 100
STABLE = {"USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI", "USDP", "EUR", "TRY", "BRL", "U", "USD1", "AEUR", "PAXG"}
TIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ?\(UTC\)")


# ------------------------------------------------------------------ parsing (pure)
def first_time(text):
    m = TIME_RE.search(text)
    return pd.Timestamp(f"{m.group(1)} {m.group(2)}", tz="UTC") if m else None


def pct(x):
    m = re.search(r"([\d.]+)\s*%", str(x))
    return float(m.group(1)) if m else None


def max_lev(cell):
    m = re.findall(r"(\d+)\s*x", str(cell).replace(" ", ""))
    return max(int(v) for v in m) if m else None


def coll_changes(tables):
    out = []
    for t in tables:
        if not t or not any("Collateral Ratio (Before)" in c for c in t[0]):
            continue
        for row in t[1:]:
            if len(row) >= 3:
                a, b = pct(row[1]), pct(row[2])
                tk = re.sub(r"[^A-Z0-9]", "", row[0].upper())
                if a is not None and b is not None and a != b and tk:
                    out.append((tk, "COLL_CUT" if b < a else "COLL_RAISE"))
    return out


def lev_changes(text, tables):
    syms = re.findall(r"([A-Z0-9]{2,20}USDT) \(USDⓈ-M Perpetual Contract\)", text)
    syms = list(dict.fromkeys(syms))
    lt = [t for t in tables if t and any("Previous Leverage" in c for c in t[0])]
    if not syms or not lt:
        return []
    if len(syms) == 1:
        lt = lt[:1]
    if len(syms) != len(lt):
        return []
    out = []
    for s, t in zip(syms, lt):
        rows = [r for r in t[2:] if r]
        if not rows:
            continue
        before = max_lev(rows[0][0]) if rows[0] else None
        after = next((max_lev(r[3]) for r in rows if len(r) > 3 and max_lev(r[3])), None)
        if before and after and before != after:
            out.append((s[:-4], "LEV_CUT" if after < before else "LEV_RAISE"))
    return out


def mdel_changes(text):
    bases = re.findall(r"\b([A-Z0-9]{2,15})/(?:USDT|USDC|FDUSD|BUSD|BTC|ETH|BNB|TRY|EUR|DAI|TUSD|U)\b", text)
    return [(b, "MDEL") for b in dict.fromkeys(bases) if b not in STABLE]


def events_from(doc):
    t_ann = pd.Timestamp(int(doc["releaseDate"]), unit="ms", tz="UTC")
    text, tables = doc.get("text", ""), doc.get("tables", [])
    if "VIP Loan" in doc["title"]:
        return []
    t_eff = first_time(text)
    ch = coll_changes(tables) + lev_changes(text, tables)
    if doc["fam"] == "MDEL":
        ch += mdel_changes(text)
    affected = bool(re.search(r"will be affected", text)) and not re.search(r"will not be affected", text)
    return [dict(fam=f, ticker=tk, t_ann=t_ann, t_eff=t_eff, affected=affected, title=doc["title"]) for tk, f in ch]


# ------------------------------------------------------------------ study
def build(daily):
    raw = []
    for p in BODIES.glob("*.json"):
        raw += events_from(json.loads(p.read_text(encoding="utf-8")))
    raw.sort(key=lambda e: e["t_ann"])
    out, last = [], {}
    for e in raw:
        if not (rc.SEL0 <= e["t_ann"] < rc.END) or e["t_eff"] is None:
            continue
        sym = ae.perp_symbol(e["ticker"], e["t_ann"], daily)
        if sym is None or sym == "BTCUSDT":
            continue
        k = (e["fam"], sym)
        if k in last and e["t_ann"] - last[k] < pd.Timedelta(days=14):
            continue
        last[k] = e["t_ann"]
        out.append(dict(e, sym=sym))
    return out


def windows(e):
    pre_in, pre_out = ae.entry_hour(e["t_ann"]), e["t_eff"].floor("h")
    post_in = e["t_eff"].floor("h") + H
    return dict(PRE=(pre_in, int((pre_out - pre_in) / H)), POST=(post_in, POST_H))


def screen(evs, b, rng):
    res, frames = {}, []
    fams = sorted({e["fam"] for e in evs})
    for f in fams:
        for w in ("PRE", "POST"):
            rows, C = [], []
            for e in (x for x in evs if x["fam"] == f):
                c = ff.load(e["sym"])
                if c is None:
                    continue
                en, h = windows(e)[w]
                if h < 1:
                    continue
                v = ff.ar(c, b, en, h)
                if v is None:
                    continue
                rows.append(dict(fam=f, win=w, sym=e["sym"], t=e["t_ann"], t_eff=e["t_eff"], hours=h, affected=e["affected"], ar=v))
                cand = [en + o * H for o in list(range(-45 * 24, -7 * 24)) + list(range(7 * 24, 45 * 24))]
                cand = [x for x in cand if x in c.index and x + h * H in c.index]
                if cand:
                    pick = rng.choice(len(cand), size=DRAWS, replace=True)
                    C.append([np.nan if (r := ff.ar(c, b, cand[i], h)) is None else r for i in pick])
                else:
                    C.append([np.nan] * DRAWS)
            df = pd.DataFrame(rows)
            key = f"{f}_{w}"
            if df.empty:
                res[key] = dict(n=0)
                continue
            frames.append(df)
            cm = np.nanmean(np.array(C, float), axis=0)
            diff = float(df["ar"].mean() - np.nanmean(cm))
            p = float((1 + np.sum(np.abs(cm - np.nanmean(cm)) >= abs(diff))) / (1 + len(cm)))
            mid = df["t"].sort_values().iloc[len(df) // 2]
            h1, h2 = float(df.loc[df["t"] < mid, "ar"].mean()), float(df.loc[df["t"] >= mid, "ar"].mean())
            r = dict(n=int(len(df)), coins=int(df["sym"].nunique()), hours_median=float(df["hours"].median()), mean=round(float(df["ar"].mean()), 4),
                     median=round(float(df["ar"].median()), 4), hit_pos=round(float((df["ar"] > 0).mean()), 3), t_day=round(ff.day_t(df["ar"], df["t"]), 2),
                     ctrl_mean=round(float(np.nanmean(cm)), 4), p_ctrl=round(p, 3), half1=round(h1, 4), half2=round(h2, 4),
                     y2025_26=round(float(df.loc[df["t"] >= pd.Timestamp("2025-01-01", tz="UTC"), "ar"].mean()), 4),
                     affected_share=round(float(df["affected"].mean()), 2))
            r["survives"] = bool(r["n"] >= 20 and abs(r["mean"]) >= 0.01 and r["p_ctrl"] <= 0.05 and np.sign(h1) == np.sign(h2) != 0)
            res[key] = r
    return res, (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    daily = ae.load_daily()
    evs = build(daily)
    counts = pd.Series([e["fam"] for e in evs]).value_counts().to_dict()
    print("events", counts, "bodies", len(list(BODIES.glob("*.json"))), flush=True)
    if a.download:
        needs = set()
        for e in evs:
            ms = ff.months_around(e["t_ann"])
            needs |= {(e["sym"], m) for m in ms} | {("BTCUSDT", m) for m in ms}
        ff.download(sorted(needs))
    b = ff.load("BTCUSDT")
    res, df = screen(evs, b, np.random.default_rng(20261125))
    cells = [(k, v["p_ctrl"]) for k, v in res.items() if v.get("n")]
    q = ff.np.array([c[1] for c in cells])
    o = np.argsort(q)
    qq, prev = np.empty_like(q), 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, q[i] * len(q) / r)
        qq[i] = prev
    out = dict(plan=PLAN, status="SCREEN_NOT_EVIDENCE", counts=counts, bodies=len(list(BODIES.glob("*.json"))), cells=res,
               bh_q={k: round(float(v), 3) for (k, _), v in zip(cells, qq)})
    REP.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (REP / "raw/rule_changes_screen.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    df.to_csv(REP / "raw/rule_changes_events.csv", index=False)
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    print("bh", out["bh_q"])
    if not a.no_ledger:
        from datetime import datetime, timezone

        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for k, v in res.items():
            if v.get("n"):
                append_ledger(LEDGER, dict(at=now, name=f"FFS2_{k}", family="rule_changes_screen_v1", source="binance_cms_body", plan=PLAN, code_sha=sha,
                                           commit=commit, tool_dirty=dirty, hold=None, posthoc=False, trades=v["n"], sharpe=None, p=v["p_ctrl"],
                                           q=out["bh_q"][k], dsr=None, status="SCREEN_PASS" if v["survives"] else "SCREEN_FAIL", flags=["SCREEN"]))


if __name__ == "__main__":
    main()
