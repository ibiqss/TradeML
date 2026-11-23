"""Data for analysis/reports/nl_stops_20261123/PLAN_nl_stops.md (commit 966894b3).

1. Full 28-day windows of every NL_D10_H28 event (designs may hold past the old stop day): 1h last-price + 1h mark-price klines (monthly).
2. Candidate days = held days whose 1h last or mark high >= entry x 1.5, plus the next day (close+TWAP exits in the next hour):
   1m last-price and 1m mark-price for the coin, 1m last-price for BTCUSDT (daily archives).
Output data/snapshots/nl_stops_20261123/{h1_last,h1_mark,m1_last,m1_mark}/<SYM>[_<DAY>].parquet + manifest.json (sha256).
Usage: py tools/nl_stops_data.py [--base URL]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gaps_study as gs  # noqa: E402
import hourly_klines_download as hk  # noqa: E402

OUT = ROOT / "data/snapshots/nl_stops_20261123"
H = 28
DIRECT = "https://data.binance.vision"


def parse(b):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = z.read(z.namelist()[0]).decode()
    x = pd.DataFrame([ln.split(",")[:5] for ln in raw.splitlines() if ln[:1].isdigit()], columns=["t", "open", "high", "low", "close"])
    x["time"] = pd.to_datetime(x.pop("t").astype("int64"), unit="ms", utc=True)
    return x.set_index("time").astype(float)


def events():
    _, _, _, rows, _, _ = gs.nl_positions()
    return [(r["symbol"], pd.Timestamp(r["entry"], tz="UTC")) for r in rows]


def fetch_monthly(base, kind, sym, months, sub):
    f = OUT / sub / f"{sym}.parquet"
    have = set(pd.read_parquet(f).index.strftime("%Y-%m")) if f.exists() else set()
    parts = []
    for m in sorted(set(months) - have):
        b = hk.get(f"{base}/data/futures/um/monthly/{kind}/{sym}/1h/{sym}-1h-{m}.zip")
        if b:
            parts.append(parse(b))
    if parts:
        d = pd.concat(([pd.read_parquet(f)] if f.exists() else []) + parts)
        f.parent.mkdir(parents=True, exist_ok=True)
        d[~d.index.duplicated()].sort_index().to_parquet(f)


def fetch_daily(base, kind, sym, day, sub):
    f = OUT / sub / f"{sym}_{day}.parquet"
    if f.exists():
        return True
    b = hk.get(f"{base}/data/futures/um/daily/{kind}/{sym}/1m/{sym}-1m-{day}.zip")
    if not b:
        return False
    f.parent.mkdir(parents=True, exist_ok=True)
    parse(b).to_parquet(f)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DIRECT)
    a = ap.parse_args()
    ev = events()
    months = {}
    for s, E in ev:
        for d in pd.date_range(E, periods=H, freq="D"):
            months.setdefault(s, set()).add(d.strftime("%Y-%m"))
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(lambda kv: fetch_monthly(a.base, "klines", kv[0], kv[1], "h1_last"), months.items()))
        list(ex.map(lambda kv: fetch_monthly(a.base, "markPriceKlines", kv[0], kv[1], "h1_mark"), months.items()))
    cands = set()
    for s, E in ev:
        entry = None
        for sub in ("h1_last", "h1_mark"):
            f = OUT / sub / f"{s}.parquet"
            if not f.exists():
                continue
            h = pd.read_parquet(f)
            w = h[(h.index >= E) & (h.index < E + pd.Timedelta(days=H))]
            if w.empty:
                continue
            if entry is None:
                last = OUT / "h1_last" / f"{s}.parquet"
                hl = pd.read_parquet(last) if last.exists() else h
                entry = float(hl["open"].get(E, w["open"].iloc[0]))
            hit = w[w["high"] >= entry * 1.5].index.floor("D").unique()
            for d in hit:
                cands |= {(s, str(d.date())), (s, str((d + pd.Timedelta(days=1)).date()))}
    jobs = [(a.base, "klines", s, d, "m1_last") for s, d in cands] + [(a.base, "markPriceKlines", s, d, "m1_mark") for s, d in cands]
    jobs += [(a.base, "klines", "BTCUSDT", d, "m1_last") for d in {d for _, d in cands}]
    with ThreadPoolExecutor(32) as ex:
        ok = list(ex.map(lambda j: fetch_daily(*j), jobs))
    files = sorted(p for p in OUT.rglob("*.parquet"))
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), source=a.base, plan="analysis/reports/nl_stops_20261123/PLAN_nl_stops.md",
               events=len(ev), candidate_days=len(cands), minute_jobs=len(jobs), minute_missing=[list(j[2:]) for j, o in zip(jobs, ok) if not o],
               sha256={str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("events", len(ev), "candidate days", len(cands), "minute jobs", len(jobs), "missing", len(man["minute_missing"]), "files", len(files))


if __name__ == "__main__":
    main()
