# -*- coding: utf-8 -*-
"""Read-only Binance Futures testnet connectivity/contract smoke test."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ccxt.async_support as ccxt

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


async def run(symbol: str) -> dict:
    if load_dotenv:
        load_dotenv(ROOT / ".env")
    key = os.getenv("BINANCE_API_KEY", "")
    secret = os.getenv("BINANCE_API_SECRET", "")
    if not key or not secret:
        raise RuntimeError("BINANCE_API_KEY/BINANCE_API_SECRET missing")
    exchange = ccxt.binance({
        "apiKey": key,
        "secret": secret,
        "enableRateLimit": True,
        "options": {"defaultType": "future", "defaultSubType": "linear"},
    })
    try:
        exchange.set_sandbox_mode(True)
        await exchange.load_markets()
        market = exchange.market(symbol)
        server_ms = await exchange.fetch_time()
        skew = abs(int(time.time() * 1000) - int(server_ms)) / 1000.0
        balance = await exchange.fetch_balance({"type": "future"})
        positions = await exchange.fetch_positions([symbol])
        return {
            "environment": "testnet",
            "symbol": symbol,
            "market_id": market.get("id"),
            "active": market.get("active"),
            "linear": market.get("linear"),
            "quote": market.get("quote"),
            "server_clock_skew_seconds": round(skew, 3),
            "balance_available": balance.get("free", {}).get("USDT"),
            "open_positions": sum(1 for p in positions or [] if abs(float(p.get("contracts", 0) or 0)) > 0),
            "orders_placed": False,
        }
    finally:
        await exchange.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Binance Futures testnet smoke")
    parser.add_argument("--symbol", default="SOL/USDT")
    args = parser.parse_args()
    try:
        report = asyncio.run(run(args.symbol))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"environment": "testnet", "ready": False, "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
