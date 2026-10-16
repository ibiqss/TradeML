"""'Serious' alt universe: liquid Binance USD-M perps that are not memes, stablecoins or tokenized gold, are listed for USD spot on
Coinbase (US retail + institutional access) and have >= 2 years of futures history; ranked by median daily quote volume over 2 years.

Inputs: data/snapshots/universe_20261015/daily_quote_volume.parquet (Binance daily quote volume, 672 perps), Coinbase Exchange products,
CoinGecko categories meme-token / stablecoins / tokenized-gold (public, no keys; raw responses saved). The category lists are today's
labels (not point-in-time); the age and volume rules use history only up to AS_OF.
Usage: python tools/universe_serious.py [--out data/snapshots/universe_serious_20261016] [--top 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AS_OF = pd.Timestamp("2026-10-14", tz="UTC")
MIN_AGE = pd.Timedelta(days=730)
EXCLUDE_ALWAYS = {"BTC", "ETH", "SOL"}


def get(url):
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "TradeBOTU-research/1.0"}), timeout=30) as r:
                return r.read()
        except Exception:
            if i == 5:
                raise
            time.sleep(10 * (i + 1))


def gecko(category, raw, pages=5):
    out = []
    for page in range(1, pages + 1):
        cat = f"&category={category}" if category else ""
        body = get(f"https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd{cat}&order=market_cap_desc&per_page=250&page={page}")
        raw[f"coingecko_{category or 'all'}_p{page}.json"] = body
        rows = json.loads(body)
        out += rows
        if len(rows) < 250:
            break
        time.sleep(6)
    return out


def canonical(rows):
    """symbol -> CoinGecko id of the largest-market-cap coin with that symbol (symbols collide: a meme token named XRP is not XRP)."""
    best = {}
    for r in rows:
        s, mc = r["symbol"].upper(), r.get("market_cap") or 0
        if s not in best or mc > best[s][1]:
            best[s] = (r["id"], mc)
    return {s: v[0] for s, v in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/snapshots/universe_serious_20261016"))
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = {}
    body = get("https://api.exchange.coinbase.com/products")
    raw["coinbase_products.json"] = body
    coinbase = {p["base_currency"].upper() for p in json.loads(body) if p["quote_currency"] == "USD" and not p.get("trading_disabled")}
    allc = gecko(None, raw, pages=4)
    ids = canonical(allc + gecko("meme-token", raw) + gecko("stablecoins", raw, 2) + gecko("tokenized-gold", raw, 1))
    meme_ids, stable_ids, gold_ids = set(), set(), set()
    for k, v in raw.items():
        target = meme_ids if "meme-token" in k else stable_ids if "stablecoins" in k else gold_ids if "tokenized-gold" in k else None
        if target is not None:
            target |= {r["id"] for r in json.loads(v)}
    meme = {s for s, i in ids.items() if i in meme_ids}
    stable = {s for s, i in ids.items() if i in stable_ids}
    gold = {s for s, i in ids.items() if i in gold_ids}
    for k, v in raw.items():
        (out / k).write_bytes(v)
    vol = pd.read_parquet(ROOT / "data/snapshots/universe_20261015/daily_quote_volume.parquet")
    vol = vol[vol.index <= AS_OF]
    rows = []
    for sym in vol.columns:
        if not sym.endswith("USDT"):
            continue
        base = sym[:-4]
        prefixed = base.startswith("1000")
        core = base.lstrip("0123456789") if prefixed else base
        s = vol[sym].dropna()
        first = s.index.min() if len(s) else None
        recent = s[s.index > AS_OF - MIN_AGE]
        rows.append(dict(symbol=sym, base=core, first_day=first, age_ok=bool(first is not None and first <= AS_OF - MIN_AGE),
                         alive=bool(len(s) and s.index.max() >= AS_OF - pd.Timedelta(days=3)),
                         meme=prefixed or core in meme, stable_or_gold=core in stable or core in gold, coinbase_usd=core in coinbase,
                         median_vol_musd_2y=float(recent.median() / 1e6) if len(recent) else 0.0,
                         days_2y=int(len(recent))))
    t = pd.DataFrame(rows)
    ok = t[(t.age_ok) & (t.alive) & (~t.meme) & (~t.stable_or_gold) & (t.coinbase_usd) & (~t.base.isin(EXCLUDE_ALWAYS))]
    ok = ok.sort_values("median_vol_musd_2y", ascending=False)
    top = ok.head(a.top)
    t.to_parquet(out / "candidates.parquet", index=False)
    res = dict(schema_version="universe_serious_v1", as_of=str(AS_OF.date()),
               rule="Binance USDT perp, alive, >= 730 days of history, not meme (CoinGecko meme-token or 1000x prefix), not stablecoin/tokenized "
                    "gold, Coinbase USD spot listed; rank by median daily quote volume over the last 730 days",
               counts=dict(candidates=len(t), age_ok=int(t.age_ok.sum()), not_meme=int((~t.meme).sum()), coinbase=int(t.coinbase_usd.sum()),
                           passing=len(ok)),
               top=[dict(symbol=r.symbol, median_vol_musd_2y=round(r.median_vol_musd_2y, 1), first_day=str(r.first_day.date())) for r in top.itertuples()],
               excluded_big_memes=t[t.meme & t.age_ok].sort_values("median_vol_musd_2y", ascending=False).head(10)["symbol"].tolist(),
               excluded_big_not_on_coinbase=t[t.age_ok & ~t.meme & ~t.coinbase_usd & ~t.stable_or_gold].sort_values(
                   "median_vol_musd_2y", ascending=False).head(10)["symbol"].tolist(),
               raw_sha256={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()})
    (out / "universe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("counts", "top", "excluded_big_memes", "excluded_big_not_on_coinbase")}, indent=1))


if __name__ == "__main__":
    main()
