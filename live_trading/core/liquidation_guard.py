# -*- coding: utf-8 -*-
"""Liquidation-buffer guard for paper/live research promotion.

The default model is intentionally conservative and explicitly not exchange
exact. Live approval must provide Binance maintenance bracket data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .symbols import normalize_binance_symbol


DEFAULT_MAINTENANCE_RATE = 0.025
DEFAULT_FEE_BUFFER_RATE = 0.002


@dataclass(frozen=True)
class LiquidationGuardResult:
    allowed: bool
    reason: str
    liquidation_distance_bps: float
    buffer_bps: float
    buffer_pct: float
    exact_exchange_model: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "liquidation_distance_bps": self.liquidation_distance_bps,
            "buffer_bps": self.buffer_bps,
            "buffer_pct": self.buffer_pct,
            "exact_exchange_model": self.exact_exchange_model,
        }


def liquidation_distance_bps(
    leverage: float,
    *,
    maintenance_rate: float = DEFAULT_MAINTENANCE_RATE,
    fee_buffer_rate: float = DEFAULT_FEE_BUFFER_RATE,
) -> float:
    if leverage <= 0:
        raise ValueError("leverage must be positive")
    distance = (1.0 / float(leverage)) - float(maintenance_rate) - float(fee_buffer_rate)
    return max(0.0, distance * 10000.0)


def maintenance_rate_from_brackets(notional: float, brackets: list[dict[str, Any]]) -> float | None:
    """Extract Binance maintenance margin ratio for a position notional.

    Supports both raw ``leverageBracket`` style rows and already-normalized test
    dictionaries. Returns None when no usable bracket is available.
    """
    if not brackets:
        return None
    value = abs(float(notional))
    for row in brackets:
        floor = float(row.get("notionalFloor", row.get("floor", 0.0)) or 0.0)
        cap = float(row.get("notionalCap", row.get("cap", float("inf"))) or float("inf"))
        if floor <= value <= cap:
            raw_rate = row.get("maintMarginRatio", row.get("maintenance_rate"))
            if raw_rate is None:
                return None
            return float(raw_rate)
    return None


async def fetch_binance_leverage_brackets(exchange, symbol: str) -> list[dict[str, Any]]:
    """Fetch USD-M futures leverage brackets through ccxt's raw Binance method.

    The function is intentionally tiny and testable. It returns the bracket list
    for the requested symbol or an empty list when the exchange object does not
    expose the raw endpoint.
    """
    method = getattr(exchange, "fapiPrivateGetLeverageBracket", None)
    if method is None:
        return []
    payload = await method({"symbol": normalize_binance_symbol(symbol)})
    rows = payload if isinstance(payload, list) else [payload]
    for row in rows:
        if normalize_binance_symbol(str(row.get("symbol", symbol))) == normalize_binance_symbol(symbol):
            brackets = row.get("brackets") or []
            return brackets if isinstance(brackets, list) else []
    return []


def evaluate_liquidation_buffer(
    *,
    leverage: float,
    expected_adverse_bps: float,
    min_buffer_pct: float,
    exact_exchange_model: bool = False,
    maintenance_rate: float = DEFAULT_MAINTENANCE_RATE,
    fee_buffer_rate: float = DEFAULT_FEE_BUFFER_RATE,
    require_exact_for_live: bool = True,
) -> LiquidationGuardResult:
    distance = liquidation_distance_bps(
        leverage,
        maintenance_rate=maintenance_rate,
        fee_buffer_rate=fee_buffer_rate,
    )
    buffer_bps = distance - max(float(expected_adverse_bps), 0.0)
    buffer_pct = (buffer_bps / distance * 100.0) if distance > 0 else -100.0
    if require_exact_for_live and not exact_exchange_model:
        return LiquidationGuardResult(
            allowed=False,
            reason="exact_exchange_liquidation_model_missing",
            liquidation_distance_bps=float(distance),
            buffer_bps=float(buffer_bps),
            buffer_pct=float(buffer_pct),
            exact_exchange_model=False,
        )
    if buffer_bps <= 0:
        reason = "liquidation_distance_breached"
        allowed = False
    elif buffer_pct < min_buffer_pct:
        reason = "liquidation_buffer_too_small"
        allowed = False
    else:
        reason = "ok"
        allowed = True
    return LiquidationGuardResult(
        allowed=allowed,
        reason=reason,
        liquidation_distance_bps=float(distance),
        buffer_bps=float(buffer_bps),
        buffer_pct=float(buffer_pct),
        exact_exchange_model=bool(exact_exchange_model),
    )


def evaluate_liquidation_buffer_with_brackets(
    *,
    leverage: float,
    expected_adverse_bps: float,
    min_buffer_pct: float,
    position_notional: float,
    brackets: list[dict[str, Any]],
    fee_buffer_rate: float = DEFAULT_FEE_BUFFER_RATE,
    require_exact_for_live: bool = True,
) -> LiquidationGuardResult:
    rate = maintenance_rate_from_brackets(position_notional, brackets)
    if rate is None:
        return evaluate_liquidation_buffer(
            leverage=leverage,
            expected_adverse_bps=expected_adverse_bps,
            min_buffer_pct=min_buffer_pct,
            exact_exchange_model=False,
            fee_buffer_rate=fee_buffer_rate,
            require_exact_for_live=require_exact_for_live,
        )
    return evaluate_liquidation_buffer(
        leverage=leverage,
        expected_adverse_bps=expected_adverse_bps,
        min_buffer_pct=min_buffer_pct,
        exact_exchange_model=True,
        maintenance_rate=rate,
        fee_buffer_rate=fee_buffer_rate,
        require_exact_for_live=require_exact_for_live,
    )
