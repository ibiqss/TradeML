"""Announcement archives for event studies: Binance CMS catalog lists (delisting 161, new listings 48, latest news 49) and Upbit
"trade" notices (listings, caution designations). Titles and release times only; stored raw with a sha256 manifest.
Usage: py tools/announcements_data.py
"""
from __future__ import annotations

import hashlib
import json
import ssl
import time
import urllib.request
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/snapshots/announcements_20261125"
HDR = {"User-Agent": "Mozilla/5.0 research-client", "Accept": "application/json"}
CTX = ssl.create_default_context(cafile=certifi.where())
BINANCE = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={cat}&pageNo={p}&pageSize=50"
UPBIT = "https://api-manager.upbit.com/api/v1/announcements?os=web&page={p}&per_page=20&category=trade"


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=30, context=CTX) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            time.sleep(2 * 2 ** k)
    raise RuntimeError(url)


def binance(cat):
    rows, p = [], 1
    while True:
        try:
            d = get(BINANCE.format(cat=cat, p=p))["data"]["catalogs"]
        except RuntimeError:  # the CMS list stops serving deep pages (catalog 49 at page 77): keep what was served
            print(f"catalog {cat}: stopped at page {p}")
            return rows
        a = d[0]["articles"] if d else []
        if not a:
            return rows
        rows += a
        p += 1
        time.sleep(0.5)


def upbit():
    rows, p = [], 1
    while True:
        n = get(UPBIT.format(p=p))["data"]["notices"]
        if not n:
            return rows
        rows += n
        p += 1
        time.sleep(0.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {f"binance_{c}": binance(c) for c in (161, 48, 49)}
    out["upbit_trade"] = upbit()
    for k, v in out.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, indent=0), encoding="utf-8")
    man = dict(created_unix=int(time.time()), counts={k: len(v) for k, v in out.items()},
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.json")) if p.name != "manifest.json"})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(man["counts"])


if __name__ == "__main__":
    main()
