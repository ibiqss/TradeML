"""Download an immutable cross-coin snapshot (XRP/BNB/DOGE/ADA/LINK USD-M perps) for the crowd-generalisation study.

Sources (never before 2022-01-01):
- 1h perp klines: data.binance.vision futures/um/monthly/klines/{SYM}/1h (2022-01 .. last full month), daily files for the rest
- daily metrics: data.binance.vision futures/um/daily/metrics/{SYM}/{SYM}-metrics-YYYY-MM-DD.zip
- funding: fapi /fapi/v1/fundingRate paged by startTime

Raw zips are cached under OUT/raw/ (resume); parsed parquet under OUT/{SYM}_*.parquet; OUT/manifest.json with sha256.
Usage: python tools/agent_xcoins_download.py [--out data/snapshots/xcoins_20261013] [--workers 6]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.binance_vision import fetch_zip_bytes  # noqa: E402

SYMBOLS = ("XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT")
START = pd.Timestamp("2022-01-01")
LAST_DAY = pd.Timestamp("2026-10-10")  # data through 2026-10-10 23:59 (END = 2026-10-11 00:00)
VISION = "https://data.binance.vision/data/futures/um"
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "num_trades",
         "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def get(url, path: Path):
    if path.exists():
        return "cached"
    if path.with_suffix(".missing").exists():
        return "missing"
    try:
        payload = fetch_zip_bytes(url, retries=4, sleep_s=2.0, timeout_s=60)
    except urllib_error.HTTPError as exc:
        if exc.code == 404:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".missing").write_text(url)
            return "missing"
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return "ok"


def read_zip_csv(path: Path, header_names=None):
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        raw = z.read(name)
    d = pd.read_csv(io.BytesIO(raw), header=None)
    if not str(d.iloc[0, 0]).replace(".", "").isdigit() and not str(d.iloc[0, 0]).startswith("20"):
        d = d.iloc[1:]
    elif str(d.iloc[0, 0]) in ("create_time",):
        d = d.iloc[1:]
    if header_names is not None:
        d = d.iloc[:, :len(header_names)]
        d.columns = header_names
    return d


def kline_jobs(sym, raw):
    jobs = []
    last_month = pd.Period(LAST_DAY, "M") - 1
    for m in pd.period_range(pd.Period(START, "M"), last_month, freq="M"):
        url = f"{VISION}/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip"
        jobs.append((url, raw / "klines" / sym / f"{sym}-1h-{m}.zip"))
    for d in pd.date_range((last_month + 1).start_time, LAST_DAY, freq="D"):
        ds = d.strftime("%Y-%m-%d")
        jobs.append((f"{VISION}/daily/klines/{sym}/1h/{sym}-1h-{ds}.zip", raw / "klines" / sym / f"{sym}-1h-{ds}.zip"))
    return jobs


def metric_jobs(sym, raw):
    return [(f"{VISION}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip", raw / "metrics" / sym / f"{sym}-metrics-{d:%Y-%m-%d}.zip")
            for d in pd.date_range(START, LAST_DAY, freq="D")]


def funding(sym, raw):
    path = raw / "funding" / f"{sym}_funding.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, start = [], int(START.tz_localize("UTC").timestamp() * 1000)
    end = int((LAST_DAY + pd.Timedelta(days=1)).tz_localize("UTC").timestamp() * 1000)
    while start < end:
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={start}&endTime={end}&limit=1000"
        for attempt in range(5):
            try:
                with urllib_request.urlopen(urllib_request.Request(url, headers={"User-Agent": "TradeBOTU-research"}), timeout=60) as r:
                    batch = json.loads(r.read())
                break
            except Exception:  # noqa: BLE001
                time.sleep(2 * 2 ** attempt)
        else:
            raise RuntimeError(f"funding fetch failed {url}")
        if not batch:
            break
        rows += batch
        start = int(batch[-1]["fundingTime"]) + 1
        time.sleep(0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def rest_fill(sym, k, raw):
    """Fill hours missing from the Vision archives with fapi /fapi/v1/klines (cached as JSON under raw/klines_rest)."""
    hours = pd.date_range(START, LAST_DAY + pd.Timedelta(hours=23), freq="h")
    gap = hours.difference(pd.DatetimeIndex(k["timestamp"]))
    if len(gap) == 0:
        return k
    path = raw / "klines_rest" / f"{sym}_gapfill.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = []
        runs = pd.Series(gap).groupby((pd.Series(gap).diff() != pd.Timedelta(hours=1)).cumsum())
        for _, run in runs:
            t0 = int(run.iloc[0].tz_localize("UTC").timestamp() * 1000)
            url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1h&startTime={t0}&limit={min(1000, len(run))}"
            with urllib_request.urlopen(urllib_request.Request(url, headers={"User-Agent": "TradeBOTU-research"}), timeout=60) as r:
                rows += json.loads(r.read())
            time.sleep(0.5)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
    f = pd.DataFrame([r[:12] for r in rows], columns=KCOLS)
    f["timestamp"] = pd.to_datetime(f["open_time"].astype("int64"), unit="ms")
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]:
        f[c] = pd.to_numeric(f[c])
    f = f[f["timestamp"].isin(gap)][["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]]
    f["source"] = "fapi_rest_gapfill"
    return pd.concat([k, f]).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global SYMBOLS, LAST_DAY, START
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/snapshots/xcoins_20261013")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--symbols", default=",".join(SYMBOLS), help="comma list of USD-M symbols (default: the 2026-10-13 five)")
    ap.add_argument("--last-day", default=str(LAST_DAY.date()), help="last full UTC day to include")
    ap.add_argument("--windows", help="JSON file {symbol: [first_day, last_day]}; overrides --symbols/--last-day per symbol")
    a = ap.parse_args()
    SYMBOLS, LAST_DAY = tuple(a.symbols.split(",")), pd.Timestamp(a.last_day)
    windows = {}
    if a.windows:
        windows = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in json.loads(Path(a.windows).read_text(encoding="utf-8")).items()}
        SYMBOLS = tuple(windows)
    default_window = (START, LAST_DAY)
    out = (ROOT / a.out).resolve()
    raw = out / "raw"
    manifest = dict(schema_version="xcoins_snapshot_v1", created_utc=pd.Timestamp.now("UTC").isoformat(), start=str(START.date()),
                    last_day=str(LAST_DAY.date()), sources=dict(klines=f"{VISION}/(monthly|daily)/klines/SYM/1h",
                                                                 metrics=f"{VISION}/daily/metrics/SYM",
                                                                 funding="https://fapi.binance.com/fapi/v1/fundingRate"), files={}, gaps={})
    for sym in SYMBOLS:
        START, LAST_DAY = windows.get(sym, default_window)
        if all((out / f"{sym}_{kind}.parquet").exists() for kind in ("klines_1h", "metrics_5m", "funding")):
            print(sym, "already present, skipped", flush=True)
            continue
        t0 = time.time()
        jobs = kline_jobs(sym, raw) + metric_jobs(sym, raw)
        with ThreadPoolExecutor(a.workers) as ex:
            status = list(ex.map(lambda j: get(*j), jobs))
        missing = [j[0].rsplit("/", 1)[1] for j, s in zip(jobs, status) if s == "missing"]
        print(sym, "downloads", pd.Series(status).value_counts().to_dict(), f"{time.time() - t0:.0f}s", flush=True)
        # klines
        parts = [read_zip_csv(p, KCOLS) for _, p in kline_jobs(sym, raw) if p.exists()]
        k = pd.concat(parts, ignore_index=True)
        k = k[pd.to_numeric(k["open_time"], errors="coerce").notna()]
        k["timestamp"] = pd.to_datetime(pd.to_numeric(k["open_time"]).astype("int64"), unit="ms")
        for c in KCOLS[1:6] + ["quote_volume", "taker_buy_volume"]:
            k[c] = pd.to_numeric(k[c], errors="coerce")
        k = k[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]]
        k = k.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        k = k[(k["timestamp"] >= START) & (k["timestamp"] < LAST_DAY + pd.Timedelta(days=1))]
        k["source"] = "vision"
        try:
            k = rest_fill(sym, k, raw)
        except Exception as e:  # noqa: BLE001 - delisted symbols: REST gap fill unavailable
            print(sym, "rest_fill skipped:", repr(e)[:120], flush=True)
        # metrics
        mparts = []
        for _, p in metric_jobs(sym, raw):
            if p.exists():
                with zipfile.ZipFile(p) as z:
                    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
                    mparts.append(pd.read_csv(io.BytesIO(z.read(name))))
        m = pd.concat(mparts, ignore_index=True)
        m["create_time"] = pd.to_datetime(m["create_time"])
        m = m.drop_duplicates("create_time").sort_values("create_time").reset_index(drop=True)
        # funding
        try:
            fr = pd.DataFrame(funding(sym, raw))
        except Exception as e:  # noqa: BLE001
            print(sym, "funding unavailable:", repr(e)[:120], flush=True)
            fr = pd.DataFrame(dict(fundingTime=pd.Series(dtype="int64"), fundingRate=pd.Series(dtype=float)))
        fr = pd.DataFrame(dict(timestamp=pd.to_datetime(fr["fundingTime"].astype("int64"), unit="ms"), symbol=sym,
                               funding_rate=pd.to_numeric(fr["fundingRate"])))
        fr = fr.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        hours = pd.date_range(START, LAST_DAY + pd.Timedelta(hours=23), freq="h")
        kgap = hours.difference(pd.DatetimeIndex(k["timestamp"]))
        five = pd.date_range(START, LAST_DAY + pd.Timedelta(hours=23, minutes=55), freq="5min")
        mts = pd.DatetimeIndex(m["create_time"])
        mgap = five.difference(mts)
        long_gaps = mts.to_series().diff()
        long_gaps = long_gaps[long_gaps > pd.Timedelta(hours=2)]
        manifest["gaps"][sym] = dict(window=[str(START.date()), str(LAST_DAY.date())], missing_archives=missing, kline_rest_filled_hours=int((k["source"] != "vision").sum()),
                                     kline_missing_hours=int(len(kgap)),
                                     kline_missing_hours_sample=[str(x) for x in kgap[:20]],
                                     metrics_missing_5m_slots=int(len(mgap)),
                                     metrics_gaps_over_2h=[dict(after=str(i - g), until=str(i), hours=round(g / pd.Timedelta(hours=1), 1)) for i, g in long_gaps.items()],
                                     count_long_short_ratio_nan=int(m["count_long_short_ratio"].isna().sum()),
                                     funding_rows=int(len(fr)))
        for kind, df, tcol in (("klines_1h", k, "timestamp"), ("metrics_5m", m, "create_time"), ("funding", fr, "timestamp")):
            p = out / f"{sym}_{kind}.parquet"
            if not p.exists():
                df.to_parquet(p, index=False)
            manifest["files"][p.name] = dict(rows=int(len(df)), first=str(df[tcol].min()), last=str(df[tcol].max()), sha256=sha(p))
        print(sym, {kk: v for kk, v in manifest["gaps"][sym].items() if kk != "metrics_gaps_over_2h"}, "gaps>2h:", len(manifest["gaps"][sym]["metrics_gaps_over_2h"]), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
