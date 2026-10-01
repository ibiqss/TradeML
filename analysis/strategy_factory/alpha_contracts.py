# -*- coding: utf-8 -*-
"""Research-only contracts shared by the Enhanced Trader alpha families.

The contracts deliberately stop at evidence-backed decisions.  An alpha family
can describe an entry, invalidation and exit profile, but it cannot place an
order or mutate an active strategy registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping

import pandas as pd


class Action(StrEnum):
    WATCH = "WATCH"
    ENTER = "ENTER"
    EXIT = "EXIT"
    INVALID = "INVALID"


class Side(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass(frozen=True)
class StrategyContext:
    """Immutable point-in-time context for one closed candle."""

    symbol: str
    timeframe: str
    timestamp: pd.Timestamp
    closed_candle_features: Mapping[str, Any] = field(default_factory=dict)
    market_structure_features: Mapping[str, Any] = field(default_factory=dict)
    volatility_features: Mapping[str, Any] = field(default_factory=dict)
    flow_positioning_context: Mapping[str, Any] = field(default_factory=dict)
    cross_coin_context: Mapping[str, Any] = field(default_factory=dict)
    portfolio_state: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SignalDecision:
    """A family decision; this is never an execution instruction."""

    family: str
    symbol: str
    timeframe: str
    side: Side
    action: Action
    entry_archetype: str
    invalidation: str
    exit_profile: str
    confidence: float
    evidence: Mapping[str, Any] = field(default_factory=dict)
    invalidation_price: float | None = None
    stop_distance_atr: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "side": self.side.value,
            "action": self.action.value,
            "entry_archetype": self.entry_archetype,
            "invalidation": self.invalidation,
            "exit_profile": self.exit_profile,
            "confidence": float(self.confidence),
            "evidence": dict(self.evidence),
            "invalidation_price": self.invalidation_price,
            "stop_distance_atr": self.stop_distance_atr,
        }


DECISION_COLUMNS = [
    "family",
    "symbol",
    "timeframe",
    "action",
    "side",
    "entry_archetype",
    "invalidation",
    "exit_profile",
    "confidence",
    "evidence_json",
    "invalidation_price",
    "stop_distance_atr",
    "stop_distance_pct",
]


def empty_decisions(index: pd.Index, family: str, symbol: str, timeframe: str) -> pd.DataFrame:
    """Return a typed decision frame aligned to ``index``."""

    out = pd.DataFrame(index=index)
    out["family"] = family
    out["symbol"] = symbol
    out["timeframe"] = timeframe
    out["action"] = Action.WATCH.value
    out["side"] = Side.FLAT.value
    out["entry_archetype"] = "none"
    out["invalidation"] = "none"
    out["exit_profile"] = "none"
    out["confidence"] = 0.0
    out["evidence_json"] = "{}"
    out["invalidation_price"] = pd.NA
    out["stop_distance_atr"] = pd.NA
    out["stop_distance_pct"] = pd.NA
    return out[DECISION_COLUMNS]


def make_context(
    row: pd.Series,
    *,
    symbol: str,
    timeframe: str,
    portfolio_state: Mapping[str, Any] | None = None,
    cross_coin_context: Mapping[str, Any] | None = None,
) -> StrategyContext:
    """Build a context from one feature row without future data access."""

    values = row.to_dict()
    market_keys = {
        key for key in values if key.startswith(("prior_", "range_", "sweep_", "pa_"))
    }
    volatility_keys = {
        key for key in values if key.startswith(("atr", "volatility", "range_pct", "rvol"))
    }
    flow_keys = {
        key for key in values if key.startswith(("delta", "cvd", "funding", "basis", "open_interest", "oi_", "agg_"))
    }
    return StrategyContext(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=pd.Timestamp(row.name),
        closed_candle_features=values,
        market_structure_features={key: values[key] for key in market_keys},
        volatility_features={key: values[key] for key in volatility_keys},
        flow_positioning_context={key: values[key] for key in flow_keys},
        cross_coin_context=cross_coin_context or {},
        portfolio_state=portfolio_state or {},
    )
