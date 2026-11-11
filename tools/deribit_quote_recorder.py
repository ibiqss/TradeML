"""Hourly recorder of Deribit BTC / ETH option quotes (public, key-free endpoint), stdlib only.

Why: analysis/reports/option_selling_20261111 assumed the sale price is 3 % below mark; the result turns on that number and our
trade history has no bid / ask. This records the best bid and ask of near-dated options so the real spread can be measured.
Each run asks public/get_book_summary_by_currency once per coin, keeps options that expire within MAX_DAYS and whose strike is
within STRIKE_BAND of the underlying, and appends one JSON line per coin (fetched_at, currency, http status, total rows, kept rows)
to <out>/<UTC date>.jsonl. Nothing is ever rewritten. A failed request is recorded with its status and body. No orders, no keys.

Usage: python3 deribit_quote_recorder.py --out /var/lib/tradebot/deribit_quotes
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

COINS = ("BTC", "ETH")
URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={c}&kind=option"
MAX_DAYS, STRIKE_BAND = 15, 0.20
FIELDS = ("instrument_name", "bid_price", "ask_price", "mark_price", "mid_price", "mark_iv", "underlying_price", "open_interest", "volume_usd")


def parse_name(name):
    """'BTC-14NOV26-80000-P' -> (expiry at 08:00 UTC, strike, 'P'); None when the name is not an option."""
    try:
        _, day, strike, kind = name.split("-")
        expiry = dt.datetime.strptime(day, "%d%b%y").replace(hour=8, tzinfo=dt.timezone.utc)
        return expiry, float(strike), kind
    except (ValueError, AttributeError):
        return None


def select(rows, now, max_days=MAX_DAYS, band=STRIKE_BAND):
    """Unexpired options within max_days and with strike within band of their own underlying price; listed fields only."""
    out = []
    for r in rows:
        p, under = parse_name(r.get("instrument_name")), r.get("underlying_price")
        if p is None or not under:
            continue
        days = (p[0] - now).total_seconds() / 86400
        if 0 < days <= max_days and abs(p[1] / under - 1) <= band:
            out.append({k: r.get(k) for k in FIELDS})
    return sorted(out, key=lambda x: x["instrument_name"])


def fetch(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tradebot-research-recorder/1"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(30)
                continue
            return e.code, e.read().decode("utf-8", "replace")[:2000]
        except Exception as e:  # network errors are recorded, not fatal
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            return 0, f"{type(e).__name__}: {e}"[:500]


def record(coin, status, body, now):
    """One output line: kept rows on success, the error text otherwise."""
    line = dict(fetched_at=now.isoformat(), currency=coin, status=status)
    try:
        rows = json.loads(body)["result"] if status == 200 else None
    except (ValueError, KeyError, TypeError):
        rows = None
    if rows is None:
        return dict(line, ok=False, error=body[:2000])
    return dict(line, ok=True, total=len(rows), rows=select(rows, now))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = dt.datetime.now(dt.timezone.utc)
    lines = []
    for c in COINS:
        status, body = fetch(URL.format(c=c))
        lines.append(record(c, status, body, dt.datetime.now(dt.timezone.utc)))
        time.sleep(0.5)
    with (out / f"{start:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + "\n")
    print(f"{start:%Y-%m-%dT%H:%M}Z " + ", ".join(f"{x['currency']} {len(x['rows']) if x['ok'] else 'FAILED ' + str(x['status'])}" for x in lines))
    if not any(x["ok"] for x in lines):
        raise SystemExit(1)  # both coins failed: let systemd raise the unit alert


if __name__ == "__main__":
    main()
