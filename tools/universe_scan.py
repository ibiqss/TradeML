"""Monthly dynamic altcoin universe from Binance USD-M daily quote volume (no returns used).

Plan: analysis/strategy_factory/ideas/alt_dynamic_universe_20261015/PLAN.md (commit 4b82ddd6).
Candidates: every USDT perpetual in the Binance Vision archive (delisted included). Crypto only: exchangeInfo underlyingType == COIN when known;
stablecoin / index names excluded; BTC/ETH/SOL excluded. Daily quote volume from fapi klines (listed/settling symbols) or Vision monthly 1d
archives (symbols no longer in exchangeInfo). Each month start: top-15 by trailing 90-day mean daily quote volume among symbols with >= 180 days
of history. Output: OUT/daily_quote_volume.parquet, OUT/universe.json, OUT/manifest.json.
Usage: python tools/universe_scan.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision/data/futures/um/monthly/klines"
API = "https://fapi.binance.com"
START = pd.Timestamp("2021-06-01", tz="UTC")
END = pd.Timestamp("2026-10-15", tz="UTC")
EXCLUDE = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "DAIUSDT", "USDEUSDT", "EURUSDT",
           "BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT"}
TOP, LOOKBACK, MIN_AGE = 15, 90, 180
HDR = {"User-Agent": "TradeBOTU-research"}


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * 2 ** k)
        except Exception:  # noqa: BLE001
            time.sleep(2 * 2 ** k)
    raise RuntimeError(url)


def vision_symbols():
    out, marker = [], ""
    while True:
        x = get(f"{S3}?prefix=data/futures/um/monthly/klines/&delimiter=/&marker={marker}").decode()
        out += re.findall(r"<Prefix>data/futures/um/monthly/klines/([A-Z0-9]+)/</Prefix>", x)
        nxt = re.search(r"<NextMarker>(.*?)</NextMarker>", x)
        if "<IsTruncated>true</IsTruncated>" not in x or not nxt:
            break
        marker = nxt.group(1)
    return sorted(set(out))


def api_daily(sym):
    rows, start = [], int(START.timestamp() * 1000)
    while True:
        b = get(f"{API}/fapi/v1/klines?symbol={sym}&interval=1d&startTime={start}&limit=1500")
        d = json.loads(b) if b else []
        if not d or isinstance(d, dict):
            break
        rows += d
        if len(d) < 1500:
            break
        start = int(d[-1][0]) + 1
    return pd.Series({pd.Timestamp(int(r[0]), unit="ms", tz="UTC"): float(r[7]) for r in rows}, dtype=float)


def vision_daily(sym):
    vals = {}
    for m in pd.period_range(START.tz_localize(None), END.tz_localize(None), freq="M"):
        b = get(f"{VISION}/{sym}/1d/{sym}-1d-{m}.zip")
        if not b:
            continue
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            raw = z.read(z.namelist()[0]).decode()
        for line in raw.splitlines():
            p = line.split(",")
            if not p[0].isdigit():
                continue
            vals[pd.Timestamp(int(p[0]), unit="ms", tz="UTC")] = float(p[7])
    return pd.Series(vals, dtype=float)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(get(f"{API}/fapi/v1/exchangeInfo"))["symbols"]
    utype = {s["symbol"]: s.get("underlyingType") for s in info}
    vis = [s for s in vision_symbols() if s.endswith("USDT")]
    cands = [s for s in vis if s not in EXCLUDE and utype.get(s, "COIN") == "COIN"]
    print("vision USDT symbols", len(vis), "crypto candidates", len(cands), "in exchangeInfo", sum(s in utype for s in cands), flush=True)

    def fetch(sym):
        try:
            x = api_daily(sym) if sym in utype else vision_daily(sym)
            return sym, x
        except Exception as e:  # noqa: BLE001
            return sym, repr(e)
    vols, failed = {}, {}
    saved = out / "daily_quote_volume.parquet"
    if saved.exists():  # resume: volumes already fetched in a previous run
        df = pd.read_parquet(saved)
        vols = {c: df[c].dropna() for c in df.columns}
        cands = []
    with ThreadPoolExecutor(6) as ex:
        for i, (sym, x) in enumerate(ex.map(fetch, cands)):
            if isinstance(x, str):
                failed[sym] = x
            elif len(x):
                vols[sym] = x
            if i % 50 == 0:
                print("  fetched", i, "/", len(cands), flush=True)
    df = pd.DataFrame(vols).sort_index()
    if not saved.exists():
        df.to_parquet(saved)
    first = df.apply(lambda c: c.first_valid_index())
    uni = {}
    for m0 in pd.date_range(pd.Timestamp("2022-01-01", tz="UTC"), END, freq="MS"):
        hist = df[(df.index >= m0 - pd.Timedelta(days=LOOKBACK)) & (df.index < m0)]
        age_ok = [s for s in df.columns if first[s] is not None and first[s] <= m0 - pd.Timedelta(days=MIN_AGE)]
        alive = [s for s in age_ok if hist[s].notna().sum() >= 60 and df[s][(df.index >= m0 - pd.Timedelta(days=7)) & (df.index < m0)].notna().any()]
        top = hist[alive].mean().sort_values(ascending=False).head(TOP)
        uni[str(m0.date())] = [dict(symbol=s, mean_daily_quote_volume_musd=round(float(v) / 1e6, 1)) for s, v in top.items()]
    members = sorted({x["symbol"] for v in uni.values() for x in v})
    (out / "universe.json").write_text(json.dumps(dict(rule=dict(top=TOP, lookback_days=LOOKBACK, min_age_days=MIN_AGE), members_ever=members,
                                                       months=uni, failed=failed), indent=1), encoding="utf-8")
    blob = (out / "daily_quote_volume.parquet").read_bytes()
    (out / "manifest.json").write_text(json.dumps(dict(created_utc=pd.Timestamp.now("UTC").isoformat(), candidates=len(df.columns), with_data=len(vols), failed=len(failed),
                                                       sha256_daily_quote_volume=hashlib.sha256(blob).hexdigest()), indent=1), encoding="utf-8")
    print("members ever", len(members), members)
    for m in ("2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01", "2026-10-01"):
        print(m, [x["symbol"].replace("USDT", "") for x in uni[m]])


if __name__ == "__main__":
    main()
