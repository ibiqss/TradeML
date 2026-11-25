"""Fast SCREEN of forced-flow / rule events from Binance CMS announcements (not evidence).

Plan: analysis/reports/forced_flow_screen_20261125/PLAN_forced_flow_screen.md (commit fb676f6d, before price data).
Families: NETUPG, SWAP, LEVTIER, MARGINADD, PERPLAUNCH (announcement events) and EXPIRY (calendar, BTC/ETH).
Usage: py tools/forced_flow_screen.py [--download] [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import announce_events as ae  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/forced_flow_screen_20261125/PLAN_forced_flow_screen.md"
OUT = ROOT / "data/snapshots/forced_flow_screen_20261125"
REP = ROOT / "analysis/reports/forced_flow_screen_20261125"
H = pd.Timedelta(hours=1)
HORIZONS = (24, 72, 168)
DRAWS = 100
FAMILIES = {
    "NETUPG": r"(?i)network upgrade|hard fork",
    "SWAP": r"(?i)token swap|rebrand|migration|redenomination|contract swap",
    "LEVTIER": r"(?i)leverage\s*&\s*margin tier|leverage and margin tier",
}
DATA_FAMILIES = ("PERPLAUNCH",)  # built from the first perp bar (plan amendment), not from titles
SKIP = {"USDT", "USDC", "BUSD", "FDUSD", "USD", "BTC", "ETH", "BNB", "TUSD", "DAI", "EUR", "TRY", "BRL", "UAH", "JPY", "AUD", "GBP", "ARS", "USD1",
        "UTC", "ATH", "VIP", "API", "NFT", "APR", "APY", "AMA", "FAQ", "BETA", "AI", "TRADFI", "CEO", "LTD", "BSC", "ERC", "BEP", "SPL", "TRC"}


# ------------------------------------------------------------------ parsing (pure)
def family_of(title):
    for f, pt in FAMILIES.items():
        if re.search(pt, title):
            if f == "LEVTIER" and re.search(r"(?i)delist", title):
                return None
            return f
    return None


def tickers(title, fam):
    out = []
    for grp in re.findall(r"\(([^()]*)\)", title):
        for w in re.split(r"[,\s/&]+", grp):
            if re.fullmatch(r"[A-Z0-9]{2,15}", w):
                out.append(w)
    for w in re.findall(r"\b([A-Z0-9]{2,20})USDT\b", title):
        out.append(w)
    if fam == "MARGINADD":
        m = re.search(r"(?i)will add\s+(.*?)(\s+on\s+|\s+as\s+|$)", title)
        if m:
            out += [w for w in re.split(r",\s*|\s+and\s+|\s*&\s*|\s+", m.group(1)) if re.fullmatch(r"[A-Z0-9]{2,15}", w)]
    seen, res = set(), []
    for w in out:
        if w not in SKIP and not w.isdigit() and w not in seen:
            seen.add(w)
            res.append(w)
    return res


def last_fridays(start, end):
    out = []
    for p in pd.period_range(start, end, freq="M"):
        d = p.end_time.normalize()
        while d.weekday() != 4:
            d -= pd.Timedelta(days=1)
        out.append(pd.Timestamp(d.date(), tz="UTC") + pd.Timedelta(hours=8))
    return out


def ar(c, b, entry, h, hedge=True):
    """Coin return minus BTC return from the open of entry to the open of entry + h; None when a bar is missing."""
    ex = entry + h * H
    if entry not in c.index or ex not in c.index:
        return None
    r = float(c.at[ex, "open"]) / float(c.at[entry, "open"]) - 1.0
    if not hedge:
        return r
    if entry not in b.index or ex not in b.index:
        return None
    return r - (float(b.at[ex, "open"]) / float(b.at[entry, "open"]) - 1.0)


def day_t(v, t):
    s = pd.Series(np.asarray(v, float), index=pd.DatetimeIndex(t))
    n = len(s)
    if n < 3:
        return float("nan")
    e = (s - s.mean()).groupby(s.index.floor("D")).sum()
    se = math.sqrt(float((e ** 2).sum())) / n
    return float(s.mean() / se) if se > 0 else float("nan")


# ------------------------------------------------------------------ data
def all_rows():
    rows = {}
    for d in (ROOT / "data/snapshots/announcements_20261125", ROOT / "data/snapshots/binance_cms_20261125"):
        for p in d.glob("*.json"):
            try:
                x = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(x, list):
                continue
            for a in x:
                if isinstance(a, dict) and "title" in a and a.get("releaseDate") and a.get("id") is not None:
                    rows[str(a["id"])] = (a["title"], pd.Timestamp(int(a["releaseDate"]), unit="ms", tz="UTC"))
    return rows


def build_events(daily):
    evs, last = [], {}
    for _id, (title, t) in sorted(all_rows().items(), key=lambda kv: kv[1][1]):
        if not (rc.SEL0 <= t < rc.END):
            continue
        fam = family_of(title)
        if fam is None:
            continue
        for tk in tickers(title, fam):
            sym = ae.perp_symbol(tk, t, daily)
            if sym is None:
                continue
            k = (fam, sym)
            if k in last and t - last[k] < pd.Timedelta(days=14):
                continue
            last[k] = t
            evs.append(dict(fam=fam, sym=sym, t=t, title=title))
    for sym, d in daily.items():
        if sym.endswith("USDT") and len(d) and rc.SEL0 <= d.index[0] < rc.END:
            evs.append(dict(fam="PERPLAUNCH", sym=sym, t=d.index[0], title="first perp bar"))
    return evs


def months_around(t, before=50, after=55):
    a, b = (t - pd.Timedelta(days=before)).tz_convert(None), (t + pd.Timedelta(days=after)).tz_convert(None)
    return [str(p) for p in pd.period_range(a.to_period("M"), b.to_period("M"), freq="M")]


def download(needs):
    from hourly_klines_download import S3, month_rows

    OUT.mkdir(parents=True, exist_ok=True)
    man_p = OUT / "manifest.json"
    missing = {tuple(x) for x in json.loads(man_p.read_text())["missing"]} if man_p.exists() else set()
    by = {}
    for s, m in needs:
        by.setdefault(s, set()).add(m)
    todo = []
    for s, ms in by.items():
        p = OUT / f"{s}_1h.parquet"
        got = set(pd.read_parquet(p).index.tz_convert(None).to_period("M").astype(str)) if p.exists() else set()
        todo += [(s, m) for m in ms if m not in got and (s, m) not in missing]
    print(f"download: {len(todo)} symbol-months", flush=True)
    res = {}
    with ThreadPoolExecutor(64) as ex:
        for k, (s, m, rows) in enumerate(ex.map(lambda x: month_rows(S3, *x), todo)):
            if rows is None:
                missing.add((s, m))
            else:
                res.setdefault(s, []).extend(rows)
            if k % 500 == 0:
                print(k, flush=True)
    for s, rows in res.items():
        df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]).astype(float)
        df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
        df = df[["open", "high", "low", "close", "volume", "quote_volume"]]
        p = OUT / f"{s}_1h.parquet"
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df])
        df[~df.index.duplicated(keep="last")].sort_index().to_parquet(p)
    man = dict(created_unix=int(time.time()), missing=sorted(missing),
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*_1h.parquet"))})
    man_p.write_text(json.dumps(man, indent=0), encoding="utf-8")


def load(sym):
    p = OUT / f"{sym}_1h.parquet"
    return pd.read_parquet(p) if p.exists() else None


# ------------------------------------------------------------------ screen
def screen_family(evs, b, rng):
    rows, ctrl = [], {h: [] for h in HORIZONS}
    for e in evs:
        c = load(e["sym"])
        if c is None or c.empty:
            continue
        hedge = e["sym"] != "BTCUSDT"
        en = c.index[0] + H if e["fam"] == "PERPLAUNCH" else ae.entry_hour(e["t"])
        vals = {h: ar(c, b, en, h, hedge) for h in HORIZONS}
        if vals[72] is None:
            continue
        rows.append(dict(fam=e["fam"], sym=e["sym"], t=e["t"], entry=en, title=e["title"], **{f"ar{h}": vals[h] for h in HORIZONS}))
        offs = list(range(7 * 24, 45 * 24)) if e["fam"] == "PERPLAUNCH" else list(range(-45 * 24, -7 * 24)) + list(range(7 * 24, 45 * 24))
        cand = [en + o * H for o in offs]
        cand = [x for x in cand if x in c.index and x + 168 * H in c.index]
        pick = rng.choice(len(cand), size=DRAWS, replace=True) if cand else None
        for h in HORIZONS:
            if pick is None:
                ctrl[h].append([np.nan] * DRAWS)
            else:
                v = [ar(c, b, cand[i], h, hedge) for i in pick]
                ctrl[h].append([np.nan if x is None else x for x in v])
    df = pd.DataFrame(rows)
    out = dict(n=int(len(df)))
    if df.empty:
        return out, df
    mid = df["t"].sort_values().iloc[len(df) // 2]
    for h in HORIZONS:
        v = df[f"ar{h}"]
        C = np.array(ctrl[h], float)
        cm = np.nanmean(C, axis=0)
        diff = float(v.mean() - np.nanmean(cm))
        p = float((1 + np.sum(np.abs(cm - np.nanmean(cm)) >= abs(diff))) / (1 + len(cm)))
        t = day_t(v, df["t"])
        out[f"h{h}"] = dict(mean=round(float(v.mean()), 4), median=round(float(v.median()), 4), hit_pos=round(float((v > 0).mean()), 3),
                            t_day=round(t, 2), ctrl_mean=round(float(np.nanmean(cm)), 4), p_ctrl=round(p, 3),
                            half1=round(float(v[df["t"] < mid].mean()), 4), half2=round(float(v[df["t"] >= mid].mean()), 4),
                            y2025_26=round(float(v[df["t"] >= pd.Timestamp("2025-01-01", tz="UTC")].mean()), 4))
    h = out["h72"]
    out["survives"] = bool(out["n"] >= 20 and abs(h["mean"]) >= 0.01 and h["p_ctrl"] <= 0.05 and np.sign(h["half1"]) == np.sign(h["half2"]) != 0)
    out["direction"] = "LONG" if h["mean"] > 0 else "SHORT"
    out["coins"] = int(df["sym"].nunique())
    return out, df


def screen_expiry():
    res, rows = {}, []
    fr = pd.date_range(rc.SEL0, rc.END, freq="W-FRI", tz="UTC") + pd.Timedelta(hours=8)
    lf = set(last_fridays(rc.SEL0.tz_convert(None), (rc.END - pd.Timedelta(days=1)).tz_convert(None)))
    for sym in ("BTCUSDT", "ETHUSDT"):
        c = load(sym)
        for T in fr:
            if T - 48 * H not in c.index or T + 72 * H not in c.index:
                continue
            pre = float(c.at[T, "open"]) / float(c.at[T - 48 * H, "open"]) - 1
            post = float(c.at[T + 72 * H, "open"]) / float(c.at[T, "open"]) - 1
            rows.append(dict(sym=sym, t=T, last=T in lf, quarterly=T in lf and T.month in (3, 6, 9, 12), pre=pre, post=post))
    df = pd.DataFrame(rows)
    for name, m in (("monthly", df["last"]), ("quarterly", df["quarterly"])):
        r = {}
        for w in ("pre", "post"):
            a, o = df.loc[m, w], df.loc[~df["last"], w]
            se = math.sqrt(a.var() / len(a) + o.var() / len(o))
            z = (a.mean() - o.mean()) / se
            r[w] = dict(n=int(len(a)), mean=round(float(a.mean()), 4), other_fridays=round(float(o.mean()), 4), z=round(float(z), 2),
                        p=round(float(math.erfc(abs(z) / math.sqrt(2))), 3), hit_pos=round(float((a > 0).mean()), 3))
        res[name] = r
    return res, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    daily = ae.load_daily()
    evs = build_events(daily)
    fams = list(FAMILIES) + list(DATA_FAMILIES)
    counts = {f: sum(e["fam"] == f for e in evs) for f in fams}
    print("events", counts, flush=True)
    if a.download:
        needs = set()
        for e in evs:
            ms = months_around(e["t"], 5, 55) if e["fam"] == "PERPLAUNCH" else months_around(e["t"])
            needs |= {(e["sym"], m) for m in ms} | {("BTCUSDT", m) for m in ms}
        allm = [str(p) for p in pd.period_range("2022-01", "2026-10", freq="M")]
        needs |= {(s, m) for s in ("BTCUSDT", "ETHUSDT") for m in allm}
        download(sorted(needs))
    b = load("BTCUSDT")
    rng = np.random.default_rng(20261125)
    res, frames = dict(plan=PLAN, status="SCREEN_NOT_EVIDENCE", counts=counts), []
    for f in fams:
        s, df = screen_family([e for e in evs if e["fam"] == f], b, rng)
        res[f] = s
        frames.append(df)
        print(f, json.dumps(s, default=str), flush=True)
    ex, exdf = screen_expiry()
    res["EXPIRY"] = ex
    print("EXPIRY", json.dumps(ex), flush=True)
    cells = [(f, h, res[f][f"h{h}"]["p_ctrl"]) for f in fams if res[f].get("n") for h in HORIZONS]
    p = np.array([c[2] for c in cells])
    o = np.argsort(p)
    q, prev = np.empty_like(p), 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, p[i] * len(p) / r)
        q[i] = prev
    res["bh_q"] = {f"{f}_h{h}": round(float(qq), 3) for (f, h, _), qq in zip(cells, q)}
    REP.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (REP / "raw/screen.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.concat(frames, ignore_index=True).to_csv(REP / "raw/events.csv", index=False)
    exdf.to_csv(REP / "raw/expiry.csv", index=False)
    if not a.no_ledger:
        from datetime import datetime, timezone

        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for f in fams:
            s = res[f]
            if not s.get("n"):
                continue
            append_ledger(LEDGER, dict(at=now, name=f"FFS_{f}", family="forced_flow_screen_v1", source="binance_cms", plan=PLAN, code_sha=sha, commit=commit,
                                       tool_dirty=dirty, hold=72, posthoc=False, trades=s["n"], sharpe=None, p=s["h72"]["p_ctrl"], q=res["bh_q"][f"{f}_h72"],
                                       dsr=None, status="SCREEN_PASS" if s["survives"] else "SCREEN_FAIL", flags=["SCREEN"]))


if __name__ == "__main__":
    main()
