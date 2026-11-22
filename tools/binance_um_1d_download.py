"""Daily klines + funding for every Binance USD-M USDT perp of the 2026-10-15 universe (delisted included).

Plan: analysis/reports/xsm_full_universe_20261122/PLAN_xsm_full_universe.md.
Active symbols come from the public REST API (no key); symbols REST no longer serves come from Binance Vision monthly archives
(S3 mirror). Output OUT/<SYM>_1d.parquet (index = kline open time UTC), OUT/<SYM>_funding.parquet, OUT/manifest.json (sha256).
Usage: py tools/binance_um_1d_download.py data/snapshots/binance_um_1d_20261122 [--archive]
--archive: archive only (when fapi.binance.com does not resolve); months per symbol come from the universe volume table.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "data/snapshots/universe_20261015/daily_quote_volume.parquet"
EXCLUDE = {"PAXGUSDT", "XAUTUSDT"}
FAPI = "https://fapi.binance.com/fapi/v1"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
HDR = {"User-Agent": "research-client"}
START = pd.Timestamp("2021-12-01", tz="UTC")
END = pd.Timestamp("2026-10-16", tz="UTC")
LAST_MONTH = "2026-10"


class Bucket:
    """Simple request pacer (fundingRate allows 500 requests / 5 min per IP)."""

    def __init__(self, per_min):
        self.gap, self.next, self.lock = 60.0 / per_min, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


KL_PACE, FR_PACE = Bucket(600), Bucket(80)


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(5 * 2 ** k if e.code in (418, 429) else 2 * 2 ** k)
        except Exception:  # noqa: BLE001
            time.sleep(2 * 2 ** k)
    raise RuntimeError(url)


def ms(t):
    return int(t.timestamp() * 1000)


def rest_klines(sym):
    out, t = [], START
    while t < END:
        KL_PACE.wait()
        b = get(f"{FAPI}/klines?symbol={sym}&interval=1d&startTime={ms(t)}&endTime={ms(END) - 1}&limit=1500")
        if b is None:
            return None
        x = json.loads(b)
        if not x:
            break
        out += [(int(r[0]), float(r[4]), float(r[7])) for r in x]
        t = pd.Timestamp(x[-1][0], unit="ms", tz="UTC") + pd.Timedelta(days=1)
        if len(x) < 1500:
            break
    return out


def rest_funding(sym):
    out, t = [], START
    while t < END:
        FR_PACE.wait()
        b = get(f"{FAPI}/fundingRate?symbol={sym}&startTime={ms(t)}&endTime={ms(END) - 1}&limit=1000")
        if b is None:
            return None
        x = json.loads(b)
        if not x:
            break
        out += [(int(r["fundingTime"]), float(r["fundingRate"])) for r in x]
        t = pd.Timestamp(x[-1]["fundingTime"], unit="ms", tz="UTC") + pd.Timedelta(seconds=1)
        if len(x) < 1000:
            break
    return out


def s3_keys(prefix):
    out, marker = [], ""
    while True:
        x = get(f"{S3}?prefix={prefix}&marker={marker}").decode()
        ks = re.findall(r"<Key>([^<]+\.zip)</Key>", x)
        out += ks
        if "<IsTruncated>true</IsTruncated>" not in x or not ks:
            break
        marker = ks[-1]
    keep = []
    for k in out:
        m = re.search(r"(\d{4}-\d{2})\.zip$", k)
        if m and "2021-11" < m.group(1) <= LAST_MONTH:
            keep.append(k)
    return keep


def s3_rows(key):
    b = get(f"{S3}/{key}")
    if not b:
        return []
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = z.read(z.namelist()[0]).decode()
    return [line.split(",") for line in raw.splitlines() if line[:1].isdigit()]


ZIPS = ThreadPoolExecutor(192)  # archive requests are latency-bound (several seconds each from here)


def s3_klines(sym):
    rows = [r for x in ZIPS.map(s3_rows, s3_keys(f"data/futures/um/monthly/klines/{sym}/1d/")) for r in x]
    return [(int(r[0]), float(r[4]), float(r[7])) for r in rows]


def s3_funding(sym):
    rows = [r for x in ZIPS.map(s3_rows, s3_keys(f"data/futures/um/monthly/fundingRate/{sym}/")) for r in x]
    return [(int(r[0]), float(r[2])) for r in rows]


def months_of(vol):
    """Archive months covering the symbol's traded days (from the universe volume table), clipped to START..LAST_MONTH."""
    v = vol.dropna()
    v = v[v > 0]
    if v.empty:
        return []
    a = max(v.index[0], START).strftime("%Y-%m")
    b = min(v.index[-1].strftime("%Y-%m"), LAST_MONTH)
    return [p.strftime("%Y-%m") for p in pd.period_range(a, b, freq="M")]


def s3_direct(sym, months):
    kz = [f"data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{m}.zip" for m in months]
    fz = [f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip" for m in months]
    kr = [r for x in ZIPS.map(s3_rows, kz) for r in x]
    frr = [r for x in ZIPS.map(s3_rows, fz) for r in x]
    return [(int(r[0]), float(r[4]), float(r[7])) for r in kr], [(int(r[0]), float(r[2])) for r in frr]


def fetch(sym, out, months=None):
    kp, fp = out / f"{sym}_1d.parquet", out / f"{sym}_funding.parquet"
    if kp.exists() and fp.exists():  # resume
        return dict(symbol=sym, source="cached", kline_rows=len(pd.read_parquet(kp)), funding_rows=len(pd.read_parquet(fp)))
    if months is not None:  # fapi is not resolvable from this machine: archive only, months known in advance
        (kl, fr), src = s3_direct(sym, months), "s3"
    else:
        kl, src = rest_klines(sym), "rest"
        fr = rest_funding(sym) if kl is not None else None
        if kl is None or fr is None:
            kl, fr, src = s3_klines(sym), s3_funding(sym), "s3"
    d = pd.DataFrame(kl, columns=["t", "close", "quote_volume"])
    d["time"] = pd.to_datetime(d["t"], unit="ms", utc=True)
    d = d.drop_duplicates("time").sort_values("time").set_index("time").drop(columns="t")
    d = d[(d.index >= START) & (d.index < END)]
    f = pd.DataFrame(fr, columns=["t", "rate"])
    f["time"] = pd.to_datetime(f["t"], unit="ms", utc=True)
    f = f.drop_duplicates("time").sort_values("time").set_index("time")[["rate"]]
    f = f[(f.index >= START) & (f.index < END)]
    d.to_parquet(kp)
    f.to_parquet(fp)
    return dict(symbol=sym, source=src, kline_rows=len(d), funding_rows=len(f),
                first=str(d.index[0].date()) if len(d) else None, last=str(d.index[-1].date()) if len(d) else None)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    vol = pd.read_parquet(UNIVERSE)
    syms = [s for s in sorted(vol.columns) if s not in EXCLUDE]
    archive_only = "--archive" in sys.argv
    done = []

    def one(s):
        r = fetch(s, out, months_of(vol[s]) if archive_only else None)
        done.append(r)
        if len(done) % 25 == 0:
            print(len(done), "/", len(syms), flush=True)
        return r

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, syms))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.parquet"))}
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), plan="analysis/reports/xsm_full_universe_20261122/PLAN_xsm_full_universe.md",
               rest=FAPI, s3=S3, symbols=len(syms), excluded=sorted(EXCLUDE), from_s3=[r["symbol"] for r in res if r["source"] == "s3"],
               empty=[r["symbol"] for r in res if not r["kline_rows"]], per_symbol=res, sha256=files)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("symbols", len(syms), "from s3", len(man["from_s3"]), "empty", len(man["empty"]))


if __name__ == "__main__":
    main()
