# -*- coding: utf-8 -*-
"""Canonical SHORT research scope for the two-active-sleeve program.

The historical four-label classifier remains available for diagnostics, but
the SHORT program deliberately operates on two active sleeves from the three
declared labels below.
``SIDEWAYS_SHOCK`` is not silently treated as a fourth target.  In the
BTC/ETH/SOL breadth search it is outside this program.  ``HIGH_VOL_TREND`` is
also outside the active SHORT objective; it is retained only as a declared
diagnostic slot so old evidence can be labelled and excluded rather than
silently mixed into the active results.
"""

from __future__ import annotations

from typing import Final


SHORT_REGIME_SCOPE_VERSION: Final[str] = "short_three_regime_scope_v1"
SHORT_DECLARED_REGIMES: Final[tuple[str, ...]] = (
    "SIDEWAYS_LOWVOL",
    "TRANSITION",
    "HIGH_VOL_TREND",
)
SHORT_ACTIVE_REGIMES: Final[tuple[str, ...]] = (
    "SIDEWAYS_LOWVOL",
    "TRANSITION",
)
# Kept for compatibility with legacy reports; no target or candidate decision
# is made for this slot until a separate research scope is explicitly opened.
SHORT_EMPTY_SLOT_REGIMES: Final[tuple[str, ...]] = ("HIGH_VOL_TREND",)
SHORT_TARGET_BPS: Final[float] = 70_000.0
SHORT_SYMBOLS: Final[tuple[str, ...]] = ("BTC", "ETH", "SOL")


def validate_short_regimes(regimes: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize and validate a caller-provided research selection."""

    normalized = tuple(str(item).upper() for item in regimes)
    invalid = tuple(item for item in normalized if item not in SHORT_DECLARED_REGIMES)
    if invalid:
        raise ValueError(
            "unsupported three-regime SHORT scope: " + ", ".join(invalid)
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate regime in three-regime SHORT scope")
    return normalized


__all__ = [
    "SHORT_ACTIVE_REGIMES",
    "SHORT_DECLARED_REGIMES",
    "SHORT_EMPTY_SLOT_REGIMES",
    "SHORT_REGIME_SCOPE_VERSION",
    "SHORT_SYMBOLS",
    "SHORT_TARGET_BPS",
    "validate_short_regimes",
]
