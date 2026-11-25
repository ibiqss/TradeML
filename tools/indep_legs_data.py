"""Signal data for the independent legs (plan analysis/reports/indep_legs_20261125/PLAN_indep_legs.md, commit d83cd3a8).

Upbit KRW daily candles (live markets only), Coinbase USD daily candles (online + delisted products), DefiLlama daily fees / revenue / TVL for
protocols whose token has a Binance USDT perp. Raw JSON-derived parquet + sha256 manifest -> data/snapshots/indep_legs_20261125.
Usage: py tools/indep_legs_data.py [upbit|coinbase|defillama ...]
"""
from __future__ import annotations

import hashlib
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/snapshots/indep_legs_20261125"
UM = ROOT / "data/snapshots/binance_um_1d_20261122"
HDR = {"User-Agent": "Mozilla/5.0 research-client", "Accept": "application/json"}
CTX = ssl.create_default_context(cafile=certifi.where())
START = pd.Timestamp("2021-09-01", tz="UTC")
END = pd.Timestamp("2026-10-16", tz="UTC")


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60, context=CTX) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(min(30, 1.5 * 2 ** k))
        except Exception:  # noqa: BLE001
            time.sleep(min(30, 1.5 * 2 ** k))
    raise RuntimeError(url)


def perp_bases():
    out = set()
    for p in UM.glob("*USDT_1d.parquet"):
        s = p.name[: -len("USDT_1d.parquet")]
        for pre in ("1000000", "1000"):
            if s.startswith(pre) and len(s) > len(pre):
                s = s[len(pre):]
                break
        out.add(s)
    return out


# ------------------------------------------------------------------ Upbit
def upbit_market(m):
    rows, to = [], END
    while to > START:
        if to < pd.Timestamp("2021-09-01", tz="UTC"):
            break
        d = get(f"https://api.upbit.com/v1/candles/days?market={m}&count=200&to={to.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        time.sleep(0.12)
        if not d:
            break
        rows += d
        first = pd.Timestamp(d[-1]["candle_date_time_utc"], tz="UTC")
        if len(d) < 200 or first >= to:
            break
        to = first
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["candle_date_time_utc"], utc=True)
    df = df.drop_duplicates("day").set_index("day").sort_index()
    return df[["opening_price", "high_price", "low_price", "trade_price", "candle_acc_trade_price"]].rename(
        columns=dict(opening_price="open", high_price="high", low_price="low", trade_price="close", candle_acc_trade_price="quote_volume_krw"))


def upbit():
    o = OUT / "upbit"
    o.mkdir(parents=True, exist_ok=True)
    mk = [x["market"] for x in get("https://api.upbit.com/v1/market/all") if x["market"].startswith("KRW-")]
    todo = [m for m in mk if not (o / f"{m}.parquet").exists()]

    def one(m):  # requests are latency-bound (~3 s each); 4 workers stay under the 10 / s candle limit
        df = upbit_market(m)
        if df is not None:
            df.to_parquet(o / f"{m}.parquet")

    with ThreadPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if i % 25 == 0:
                print("upbit", i, len(todo), flush=True)


# ------------------------------------------------------------------ Coinbase
def coinbase_product(pid):
    rows, t = [], START
    while t < END:
        e = min(END, t + pd.Timedelta(days=299))
        d = get(f"https://api.exchange.coinbase.com/products/{pid}/candles?granularity=86400&start={t.strftime('%Y-%m-%dT%H:%M:%SZ')}"
                f"&end={e.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        time.sleep(0.15)
        if d:
            rows += d
        t = e
    if not rows:
        return pid, None
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"]).drop_duplicates("t")
    df.index = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.sort_index()[["open", "high", "low", "close", "volume"]]
    df["quote_volume"] = df["close"] * df["volume"]
    return pid, df


def coinbase():
    o = OUT / "coinbase"
    o.mkdir(parents=True, exist_ok=True)
    bases = perp_bases() | {"BTC"}
    prods = [x for x in get("https://api.exchange.coinbase.com/products") if x["quote_currency"] == "USD" and x["base_currency"] in bases]
    (o / "products.json").write_text(json.dumps(prods, indent=0), encoding="utf-8")
    todo = [x["id"] for x in prods if not (o / f"{x['id']}.parquet").exists()]
    print("coinbase products", len(prods), "todo", len(todo), flush=True)
    with ThreadPoolExecutor(3) as ex:
        for i, (pid, df) in enumerate(ex.map(coinbase_product, todo)):
            if df is not None:
                df.to_parquet(o / f"{pid}.parquet")
            if i % 25 == 0:
                print("coinbase", i, len(todo), flush=True)


# ------------------------------------------------------------------ DefiLlama
def defillama():
    o = OUT / "defillama"
    o.mkdir(parents=True, exist_ok=True)
    bases = perp_bases()
    protos = get("https://api.llama.fi/protocols")
    (o / "protocols.json").write_text(json.dumps(protos), encoding="utf-8")
    kids = defaultdict(list)
    for p in protos:
        if p.get("parentProtocol"):
            kids[p["parentProtocol"].split("#", 1)[1]].append(p)
    # token -> slugs: a parent (all children share its token) or a standalone protocol with its own symbol
    tok = defaultdict(set)
    for parent, ch in kids.items():
        syms = Counter(c["symbol"] for c in ch if c.get("symbol") not in (None, "-", ""))
        if syms:
            tok[syms.most_common(1)[0][0].upper()].add(parent)
    for p in protos:
        if not p.get("parentProtocol") and p.get("symbol") not in (None, "-", ""):
            tok[p["symbol"].upper()].add(p["slug"])
    tok = {s: sorted(v) for s, v in tok.items() if s in bases and s != "BTC"}
    (o / "token_slugs.json").write_text(json.dumps(tok, indent=1), encoding="utf-8")
    jobs = [(s, slug) for s, slugs in tok.items() for slug in slugs]
    print("defillama tokens", len(tok), "slugs", len(jobs), flush=True)

    def one(job):
        s, slug = job
        out = {}
        for kind in ("dailyFees", "dailyRevenue"):
            d = get(f"https://api.llama.fi/summary/fees/{slug}?dataType={kind}")
            out[kind] = d.get("totalDataChart", []) if isinstance(d, dict) else []
        d = get(f"https://api.llama.fi/protocol/{slug}")
        out["tvl"] = [[x["date"], x["totalLiquidityUSD"]] for x in d.get("tvl", [])] if isinstance(d, dict) else []
        time.sleep(0.2)
        return s, slug, out

    res = {}
    with ThreadPoolExecutor(4) as ex:
        for i, (s, slug, out) in enumerate(ex.map(one, jobs)):
            res[f"{s}|{slug}"] = out
            if i % 50 == 0:
                print("defillama", i, len(jobs), flush=True)
    frames = []
    for key, out in res.items():
        s, slug = key.split("|", 1)
        for kind, rows in out.items():
            if rows:
                df = pd.DataFrame(rows, columns=["t", "v"])
                frames.append(df.assign(symbol=s, slug=slug, kind=kind))
    allf = pd.concat(frames, ignore_index=True)
    allf["day"] = pd.to_datetime(allf["t"].astype("int64"), unit="s", utc=True).dt.floor("D")
    allf.drop(columns="t").to_parquet(o / "series_long.parquet")


def manifest():
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json")
    man = dict(created_unix=int(time.time()), sha256={str(p.relative_to(OUT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=0), encoding="utf-8")
    print("manifest", len(files))


if __name__ == "__main__":
    for job in sys.argv[1:] or ["upbit", "coinbase", "defillama"]:
        globals()[job]()
    manifest()
