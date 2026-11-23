"""Download Binance USD-M 1h klines for a list of (symbol, month) pairs from the Vision monthly archive.

Plan: analysis/reports/gaps_20261123/PLAN_gaps.md. Input: JSON list of [symbol, "YYYY-MM"]. Output: OUT/<SYM>_1h.parquet (open time index, UTC) +
OUT/manifest.json (sha256, missing months). Base URL is configurable (data.binance.vision does not resolve on this machine; the S3 mirror does).
Usage: py tools/hourly_klines_download.py NEEDS.json OUT_DIR [--base URL] [--workers 128]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
HDR = {"User-Agent": "research-client"}
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]


def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(min(60, 2 * 2 ** k))
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 2 * 2 ** k))
    raise RuntimeError(url)


def month_rows(base, sym, m):
    b = get(f"{base}/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip")
    if b is None:
        return sym, m, None
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = z.read(z.namelist()[0]).decode()
    return sym, m, [line.split(",")[:8] for line in raw.splitlines() if line[:1].isdigit()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("needs")
    ap.add_argument("out")
    ap.add_argument("--base", default=S3)
    ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    needs = sorted({(s, m) for s, m in json.loads(Path(a.needs).read_text(encoding="utf-8"))})
    have = set()
    for p in out.glob("*_1h.parquet"):
        d = pd.read_parquet(p)
        have |= {(p.name[:-11], m) for m in d.index.strftime("%Y-%m").unique()}
    todo = [x for x in needs if x not in have]
    print("needed", len(needs), "already", len(needs) - len(todo), "to fetch", len(todo), flush=True)
    by_sym, missing = {}, []
    with ThreadPoolExecutor(a.workers) as ex:
        for sym, m, rows in ex.map(lambda x: month_rows(a.base, *x), todo):
            if rows is None:
                missing.append([sym, m])
            else:
                by_sym.setdefault(sym, []).extend(rows)
    for sym, rows in by_sym.items():
        d = pd.DataFrame(rows, columns=COLS)
        d = d.astype({c: float for c in COLS if c not in ("open_time", "close_time")})
        d["time"] = pd.to_datetime(d["open_time"].astype("int64"), unit="ms", utc=True)
        d = d.drop(columns=["open_time", "close_time"]).set_index("time")
        p = out / f"{sym}_1h.parquet"
        if p.exists():
            d = pd.concat([pd.read_parquet(p), d])
        d[~d.index.duplicated(keep="last")].sort_index().to_parquet(p)
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), source=a.base, needs=len(needs), missing=missing,
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*_1h.parquet"))})
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("symbols", len(man["sha256"]), "missing months", len(missing))


if __name__ == "__main__":
    main()
