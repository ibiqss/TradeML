"""Hourly recorder of cross-exchange crowd positioning (public, key-free endpoints), stdlib only.

Why: OKX keeps ~60 days of hourly long/short ratios, Gate 180 days, Bitget and HTX only the latest 30 rows, so their history
exists only if we record it (spec: analysis/strategy_factory/ideas/agent_crowd_xex_20261013/COLLECTOR_SPEC.md).
Each run requests the latest page of every endpoint for BTC, ETH, SOL USDT perpetuals and appends one JSON line per request
(fetched_at, exchange, name, symbol, url, http status, raw body) to <out>/<UTC date>.jsonl. Nothing is ever rewritten; research
dedupes by (exchange, name, symbol, timestamp) and uses fetched_at to check that a value existed when it is used.
Binance 5m futures/data series (top-trader account and position ratios, global ratio, OI history, taker ratio) are recorded too.
No orders, no keys. ~48 requests per run.

Usage: python3 xex_crowd_recorder.py --out /var/lib/tradebot/xex_crowd
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

COINS = ("BTC", "ETH", "SOL")


def endpoints(c):
    return [
        ("okx", "account_ratio_contract_1H", f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract?instId={c}-USDT-SWAP&period=1H&limit=5"),
        ("okx", "account_ratio_contract_5m", f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract?instId={c}-USDT-SWAP&period=5m&limit=24"),
        ("okx", "top_account_ratio_contract_1H", f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader?instId={c}-USDT-SWAP&period=1H&limit=5"),
        ("okx", "top_position_ratio_contract_1H", f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-position-ratio-contract-top-trader?instId={c}-USDT-SWAP&period=1H&limit=5"),
        ("okx", "account_ratio_ccy_1H", f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy={c}&period=1H"),
        ("gate", "contract_stats_1h", f"https://api.gateio.ws/api/v4/futures/usdt/contract_stats?contract={c}_USDT&interval=1h&limit=5"),
        ("bitget", "account_long_short_1h", f"https://api.bitget.com/api/v2/mix/market/account-long-short?symbol={c}USDT&period=1h"),
        ("bitget", "position_long_short_1h", f"https://api.bitget.com/api/v2/mix/market/position-long-short?symbol={c}USDT&period=1h"),
        ("htx", "elite_account_ratio_60min", f"https://api.hbdm.com/linear-swap-api/v1/swap_elite_account_ratio?contract_code={c}-USDT&period=60min"),
        ("htx", "elite_position_ratio_60min", f"https://api.hbdm.com/linear-swap-api/v1/swap_elite_position_ratio?contract_code={c}-USDT&period=60min"),
        ("bybit", "account_ratio_1h", f"https://api.bybit.com/v5/market/account-ratio?category=linear&symbol={c}USDT&period=1h&limit=5"),
        # Binance keeps these only 30 days; the daily vision archive arrives ~1 day late, too late for a 00 UTC decision
        # (size-side rule, analysis/reports/f1_context_audit_20261120/RESULTS_f1_size_side.md). 5m rows, 18 per hourly run (1.5 h overlap).
        *[("binance", f"{n}_5m", f"https://fapi.binance.com/futures/data/{p}?symbol={c}USDT&period=5m&limit={BINANCE_LIMIT}") for n, p in BINANCE_5M],
    ]


BINANCE_LIMIT = 18
BINANCE_5M = (
    ("top_account_ratio", "topLongShortAccountRatio"),
    ("top_position_ratio", "topLongShortPositionRatio"),
    ("global_account_ratio", "globalLongShortAccountRatio"),
    ("open_interest_hist", "openInterestHist"),
    ("taker_buy_sell_ratio", "takerlongshortRatio"),
)


def fetch(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tradebot-research-recorder/1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(60)
                continue
            return e.code, e.read().decode("utf-8", "replace")[:2000]
        except Exception as e:  # network errors are recorded, not fatal
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            return 0, f"{type(e).__name__}: {e}"[:500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    lines = []
    for c in COINS:
        for exchange, name, url in endpoints(c):
            status, body = fetch(url)
            lines.append(json.dumps(dict(fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(), exchange=exchange, name=name, symbol=c,
                                         url=url, status=status, body=body)))
            time.sleep(0.4)
    with (out / f"{now:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    ok = sum(json.loads(x)["status"] == 200 for x in lines)
    print(f"{now:%Y-%m-%dT%H:%M}Z recorded {len(lines)} requests, {ok} ok")


if __name__ == "__main__":
    main()
