# -*- coding: utf-8 -*-
"""Collect Binance Futures microstructure snapshots.

This starts the forward-looking data layer that OHLCV cannot reconstruct:
order-book imbalance, recent aggressive flow, open interest, funding, and
long/short context. Output is JSONL under logs/orderflow/ and is intentionally
append-only.

Usage:
    py scripts/collect_orderflow_snapshot.py --symbol SOL --samples 1
    py scripts/collect_orderflow_snapshot.py --symbol SOL --samples 120 --interval 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.context_features import order_book_imbalance, summarize_agg_trades  # noqa: E402


SYMBOLS = {
    "SOL": "SOLUSDT",
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
}


def _exchange() -> ccxt.Exchange:
    return ccxt.binance(
        {
            "enableRateLimit": True,
            "timeout": 30000,
            "options": {"defaultType": "future"},
        }
    )


def _safe_call(default: Any, fn, *args, **kwargs) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return {"error": str(exc)} if isinstance(default, dict) else default


def collect_snapshot(exchange: ccxt.Exchange, symbol: str, depth_limit: int, trades_limit: int) -> dict[str, Any]:
    binance_symbol = SYMBOLS.get(symbol.upper(), symbol.upper().replace("/", "").replace(":USDT", ""))
    ccxt_symbol = binance_symbol.replace("USDT", "/USDT")

    depth = _safe_call({}, exchange.fapiPublicGetDepth, {"symbol": binance_symbol, "limit": depth_limit})
    depth_error = depth.get("error") if isinstance(depth, dict) else None
    bids = [[float(p), float(q)] for p, q in depth.get("bids", [])] if isinstance(depth, dict) else []
    asks = [[float(p), float(q)] for p, q in depth.get("asks", [])] if isinstance(depth, dict) else []
    imbalance = order_book_imbalance(bids, asks, levels=min(depth_limit, 50))
    if depth_error:
        imbalance["error"] = depth_error

    trades = _safe_call(
        [],
        exchange.fapiPublicGetAggTrades,
        {"symbol": binance_symbol, "limit": trades_limit},
    )
    if not isinstance(trades, list):
        trades = []
    flow = summarize_agg_trades(trades)

    open_interest = _safe_call({}, exchange.fapiPublicGetOpenInterest, {"symbol": binance_symbol})
    funding = _safe_call({}, exchange.fapiPublicGetPremiumIndex, {"symbol": binance_symbol})
    ticker = _safe_call({}, exchange.fetch_ticker, ccxt_symbol)

    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "symbol": binance_symbol,
        "ticker": {
            "last": _to_float(ticker.get("last")) if isinstance(ticker, dict) else 0.0,
            "bid": _to_float(ticker.get("bid")) if isinstance(ticker, dict) else 0.0,
            "ask": _to_float(ticker.get("ask")) if isinstance(ticker, dict) else 0.0,
        },
        "order_book": imbalance,
        "agg_trades": flow,
        "open_interest": {
            "value": _to_float(open_interest.get("openInterest")) if isinstance(open_interest, dict) else 0.0,
            "error": open_interest.get("error") if isinstance(open_interest, dict) else None,
        },
        "funding": {
            "mark_price": _to_float(funding.get("markPrice")) if isinstance(funding, dict) else 0.0,
            "index_price": _to_float(funding.get("indexPrice")) if isinstance(funding, dict) else 0.0,
            "last_funding_rate": _to_float(funding.get("lastFundingRate")) if isinstance(funding, dict) else 0.0,
            "error": funding.get("error") if isinstance(funding, dict) else None,
        },
    }


def _to_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def append_snapshot(path: Path, snapshot: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Binance Futures orderflow snapshots")
    parser.add_argument("--symbol", default="SOL", help="SOL, BTC, ETH or Binance symbol")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between samples")
    parser.add_argument("--depth-limit", type=int, default=100)
    parser.add_argument("--trades-limit", type=int, default=500)
    parser.add_argument("--out", default="", help="Optional output JSONL path")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    out = Path(args.out) if args.out else ROOT / "logs" / "orderflow" / f"{symbol}_orderflow.jsonl"
    exchange = _exchange()

    for idx in range(max(1, int(args.samples))):
        snapshot = collect_snapshot(exchange, symbol, depth_limit=int(args.depth_limit), trades_limit=int(args.trades_limit))
        append_snapshot(out, snapshot)
        print(
            f"[{idx + 1}/{args.samples}] {snapshot['symbol']} "
            f"imb={snapshot['order_book']['imbalance']:+.3f} "
            f"delta={snapshot['agg_trades']['delta_ratio']:+.3f} "
            f"spread={snapshot['order_book']['spread_bps']:.2f}bps"
        )
        if idx < int(args.samples) - 1:
            time.sleep(max(0.5, float(args.interval)))

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
