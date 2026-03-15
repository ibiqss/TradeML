# -*- coding: utf-8 -*-
"""Binance symbol normalization helpers.

Keeps REST raw-klines, WebSocket streams, leverage calls, and exposure keys on
the same canonical symbol representation.
"""

from __future__ import annotations


def normalize_binance_symbol(symbol: str) -> str:
    """Normalize symbols like `SOL/USDT:USDT` to `SOLUSDT`.

    Accepted examples:
    - `SOL/USDT`
    - `SOL/USDT:USDT`
    - `SOLUSDT`
    - `SOLUSDT:USDT`
    """

    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""

    if "/" in raw:
        base, rest = raw.split("/", 1)
        quote = rest.split(":", 1)[0]
        return f"{base}{quote}"

    compact = raw.replace("/", "").replace("-", "").replace("_", "")
    if ":" in compact:
        left, right = compact.split(":", 1)
        if right and left.endswith(right):
            return left
        return f"{left}{right}"
    return compact


def normalize_stream_symbol(symbol: str) -> str:
    """Normalize a symbol for Binance websocket stream names."""

    return normalize_binance_symbol(symbol).lower()
