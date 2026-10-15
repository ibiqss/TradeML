"""Cross-exchange crowd positioning (account long/short ratio) fetcher -> new immutable snapshot directory.

Sources (public, key-free):
  gate    GET https://api.gateio.ws/api/v4/futures/usdt/contract_stats   (1h; `from` limited to the last 180 days)
          fields: lsr_account, long_users, short_users, top_lsr_account, top_long_account, top_short_account, lsr_taker,
          open_interest_usd, mark_price
  bitget  GET https://api.bitget.com/api/v2/mix/market/account-long-short  (1h; only the latest 30 rows are served)
  htx     GET https://api.hbdm.com/linear-swap-api/v1/swap_elite_account_ratio (60min; top-trader accounts only, latest 30 rows)
  bybit   GET https://api.bybit.com/v5/market/account-ratio  (1h; docs: earliest start 2020-07-20; limit 500)
  okx     GET https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract (1H and 1D; latest 1,440 entries)

Timestamps are stored exactly as served (`timestamp`, UTC). The study treats a row stamped T with period P as known at T + P.
Nothing before 2022-01-01 is kept. The output directory must not already contain any file; nothing is ever overwritten.

Usage: python tools/agent_crowd_xex_fetch.py --out data/snapshots/crowd_xex_20261013 --sources gate,bitget,htx[,bybit,okx]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
FLOOR = pd.Timestamp("2022-01-01", tz="UTC")
COINS = ("BTC", "ETH", "SOL")
HEADERS = {"User-Agent": "TradeBOTU-research/1.0"}
URLS = dict(
    gate="https://api.gateio.ws/api/v4/futures/usdt/contract_stats",
    bitget="https://api.bitget.com/api/v2/mix/market/account-long-short",
    htx="https://api.hbdm.com/linear-swap-api/v1/swap_elite_account_ratio",
    bybit="https://api.bybit.com/v5/market/account-ratio",
    okx="https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract",
)


def get(url, params, pause=0.35, retries=5):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                raise RuntimeError("429")
            time.sleep(pause)
            return r.status_code, r.json()
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  retry {attempt + 1} {url} {e} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url} {params}")


def ms(t):
    return int(pd.Timestamp(t).timestamp() * 1000)


def gate(coin, now):
    rows, start = [], int((now - pd.Timedelta(days=179)).timestamp())
    end = int(now.timestamp())
    while start < end:
        code, data = get(URLS["gate"], {"contract": f"{coin}_USDT", "interval": "1h", "from": start, "limit": 100})
        if code != 200 or not data:
            if code != 200:
                print("  gate", coin, code, data, flush=True)
            break
        rows += data
        last = max(int(x["time"]) for x in data)
        if last + 3600 <= start:
            break
        start = last + 3600
    d = pd.DataFrame(rows).drop_duplicates("time")
    d["timestamp"] = pd.to_datetime(d["time"], unit="s", utc=True)
    keep = ["timestamp", "lsr_account", "long_users", "short_users", "top_lsr_account", "top_long_account", "top_short_account",
            "lsr_taker", "top_lsr_size", "open_interest_usd", "mark_price"]
    d = d[[c for c in keep if c in d]]
    d["ratio"] = d["lsr_account"].astype(float)
    return d, dict(period="1h", ratio_field="lsr_account (long_users/short_users)")


def bitget(coin, now):
    code, j = get(URLS["bitget"], dict(symbol=f"{coin}USDT", period="1h"))
    d = pd.DataFrame(j.get("data") or [])
    d["timestamp"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms", utc=True)
    for c in ("longAccountRatio", "shortAccountRatio", "longShortAccountRatio"):
        d[c] = d[c].astype(float)
    d["ratio"] = d["longShortAccountRatio"]
    return d.drop(columns=["ts"]), dict(period="1h", ratio_field="longShortAccountRatio", note="endpoint serves only the latest 30 rows")


def htx(coin, now):
    code, j = get(URLS["htx"], dict(contract_code=f"{coin}-USDT", period="60min"))
    d = pd.DataFrame(j["data"]["list"])
    d["timestamp"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms", utc=True)
    d["ratio"] = d["buy_ratio"].astype(float) / d["sell_ratio"].astype(float)
    return d.drop(columns=["ts"]), dict(period="1h", ratio_field="buy_ratio/sell_ratio (elite = top-trader accounts, not global)",
                                        note="endpoint serves only the latest 30 rows")


def bybit(coin, now):
    rows, start, step = [], FLOOR, pd.Timedelta(hours=499)
    while start < now:
        stop = min(start + step, now)
        code, j = get(URLS["bybit"], dict(category="linear", symbol=f"{coin}USDT", period="1h", limit=500, startTime=ms(start), endTime=ms(stop)))
        if j.get("retCode") != 0:
            raise RuntimeError(f"bybit {coin}: {j.get('retMsg')}")
        rows += j["result"]["list"]
        start = stop + pd.Timedelta(hours=1)
    d = pd.DataFrame(rows).drop_duplicates("timestamp")
    d["timestamp"] = pd.to_datetime(d["timestamp"].astype("int64"), unit="ms", utc=True)
    d["buyRatio"], d["sellRatio"] = d["buyRatio"].astype(float), d["sellRatio"].astype(float)
    d["ratio"] = d["buyRatio"] / d["sellRatio"]
    return d.drop(columns=["symbol"]), dict(period="1h", ratio_field="buyRatio/sellRatio")


def okx(coin, now, period="1H"):
    rows, end = [], ms(now)
    for _ in range(20):
        code, j = get(URLS["okx"], dict(instId=f"{coin}-USDT-SWAP", period=period, end=end, limit=100))
        data = j.get("data") or []
        if j.get("code") != "0" or not data:
            break
        rows += data
        end = min(int(x[0]) for x in data) - 1
    d = pd.DataFrame(rows, columns=["ts", "ratio"]).drop_duplicates("ts")
    d["timestamp"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms", utc=True)
    d["ratio"] = d["ratio"].astype(float)
    return d[["timestamp", "ratio"]], dict(period=period, ratio_field="long/short account ratio (contract)", note="latest 1,440 entries only")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="gate,bitget,htx")
    ap.add_argument("--coins", default=",".join(COINS), help="comma list of base coins (default BTC,ETH,SOL)")
    args = ap.parse_args()
    coins = tuple(args.coins.split(","))
    out = (ROOT / args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; snapshots are immutable")
    out.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    jobs = []
    for src in args.sources.split(","):
        if src == "okx":
            jobs += [(f"okx_{p}", lambda c, n, p=p: okx(c, n, p)) for p in ("1H", "1D")]
        else:
            jobs.append((src, globals()[src]))
    manifest = dict(schema_version="crowd_xex_snapshot_v1", fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(), floor=str(FLOOR),
                    known_time_convention="row stamped T with period P is used only from T + P", files={}, failures={})
    for name, fn in jobs:
        for coin in coins:
            rel = f"{name}/{coin}USDT_account_ratio.parquet"
            print("fetch", rel, flush=True)
            try:
                d, meta = fn(coin, now)
            except Exception as e:  # noqa: BLE001
                manifest["failures"][rel] = str(e)[:300]
                print("  FAILED", e, flush=True)
                continue
            d = d[d["timestamp"] >= FLOOR].sort_values("timestamp").reset_index(drop=True)
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as fh:
                d.to_parquet(fh, index=False)
            blob = path.read_bytes()
            manifest["files"][rel] = dict(source=URLS[name.split("_")[0]], **meta, rows=len(d), first=str(d["timestamp"].min()),
                                          last=str(d["timestamp"].max()), sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
            print(" ", rel, len(d), d["timestamp"].min(), d["timestamp"].max(), flush=True)
    with (out / "manifest.json").open("x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)


if __name__ == "__main__":
    main()
