# -*- coding: utf-8 -*-
"""Mechanism-specific context contracts for 1h alpha discovery.

These contracts describe which observations are allowed into a family-level
research question. They do not define entry thresholds or produce orders.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ContextBlock:
    block_id: str
    role: str
    feature_ids: tuple[str, ...]
    causal_question: str


@dataclass(frozen=True)
class MechanismContextContract:
    family_id: str
    mechanism: str
    baseline_feature_ids: tuple[str, ...]
    context_blocks: tuple[ContextBlock, ...]
    excluded_context: tuple[str, ...]

    @property
    def feature_ids(self) -> tuple[str, ...]:
        ordered = list(self.baseline_feature_ids)
        for block in self.context_blocks:
            for feature_id in block.feature_ids:
                if feature_id not in ordered:
                    ordered.append(feature_id)
        return tuple(ordered)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _block(block_id: str, role: str, feature_ids: tuple[str, ...], question: str) -> ContextBlock:
    return ContextBlock(block_id, role, feature_ids, question)


_PRICE_STRUCTURE = ("price_vs_ema200", "ema50_slope", "ema200_slope")
_PARTICIPATION = ("relative_volume", "volume_percentile")
_POSITIONING = ("funding_rate", "oi_change", "basis", "premium")
_CROSS_ASSET = ("relative_strength", "relative_strength_z")


CONTEXT_CONTRACTS: dict[str, MechanismContextContract] = {
    "trend_continuation": MechanismContextContract(
        "trend_continuation",
        "Directional structure persists when a pullback is accepted and participation confirms continuation.",
        ("price_vs_ema200", "ema50_slope", "ema200_slope", "range_position", "impulse_signed_atr", "close_location_signed"),
        (
            _block("volatility", "state", ("range_width_atr", "atr_percentile", "volatility_change"), "Does continuation depend on expansion or controlled volatility?"),
            _block("participation", "confirmation", _PARTICIPATION, "Does participation distinguish accepted continuation from a thin break?"),
            _block("flow", "confirmation", ("delta_flow",), "Does aggressive flow add information beyond price structure?"),
            _block("positioning", "veto_or_modifier", _POSITIONING, "Does positioning identify fuel or crowded continuation risk?"),
            _block("cross_asset", "confirmation", _CROSS_ASSET, "Does leadership or lag explain continuation quality?"),
        ),
        ("macro_news_as_hard_trigger", "5m_as_primary_alpha_source"),
    ),
    "volatility_expansion": MechanismContextContract(
        "volatility_expansion",
        "A compressed auction releases into directional displacement only when breakout acceptance and participation expand.",
        ("range_width_atr", "atr_percentile", "volatility_change", "impulse_signed_atr", "close_location_signed", "range_position"),
        (
            _block("structure", "trigger_context", _PRICE_STRUCTURE, "Does directional structure bias which side accepts the expansion?"),
            _block("participation", "confirmation", _PARTICIPATION, "Is the expansion supported by real participation?"),
            _block("flow", "confirmation", ("delta_flow",), "Does aggressive flow distinguish acceptance from a wick?"),
            _block("positioning", "veto_or_modifier", _POSITIONING, "Does positioning show fuel or a crowded false breakout?"),
            _block("cross_asset", "confirmation", _CROSS_ASSET, "Does cross-coin leadership improve expansion selection?"),
        ),
        ("macro_news_as_hard_trigger", "5m_as_primary_alpha_source"),
    ),
    "liquidity_reversal": MechanismContextContract(
        "liquidity_reversal",
        "A liquidity sweep reverses when price reclaims the swept level and trapped flow fails to continue.",
        ("sweep_low_reclaim", "sweep_high_rejection", "range_position", "close_location_signed", "body_to_range"),
        (
            _block("structure", "location", ("price_vs_ema200", "range_width_atr"), "Does surrounding structure identify reversal versus continuation?"),
            _block("volatility", "state", ("atr_percentile", "volatility_change"), "Does reversal quality depend on the sweep volatility state?"),
            _block("participation", "confirmation", _PARTICIPATION, "Does abnormal participation identify a stop run?"),
            _block("flow", "confirmation", ("delta_flow",), "Does flow disagreement support trapped-position reversal?"),
            _block("positioning", "modifier", _POSITIONING, "Does positioning confirm crowdedness without becoming the trigger?"),
        ),
        ("macro_news_as_hard_trigger", "5m_as_primary_alpha_source"),
    ),
    "balance_rotation": MechanismContextContract(
        "balance_rotation",
        "Price rotates from a balance edge toward fair value when the edge rejects and volatility remains contained.",
        ("range_position", "range_width_atr", "close_location_signed", "body_to_range"),
        (
            _block("volatility", "state", ("atr_percentile", "volatility_change"), "Is the market sufficiently balanced for mean reversion?"),
            _block("structure", "location", _PRICE_STRUCTURE, "Does directional structure warn against fading the edge?"),
            _block("participation", "confirmation", _PARTICIPATION, "Does participation distinguish rejection from weak drift?"),
            _block("flow", "confirmation", ("delta_flow",), "Does flow absorption improve edge rotation quality?"),
            _block("positioning", "modifier", _POSITIONING, "Does crowded positioning amplify or invalidate the rotation?"),
        ),
        ("macro_news_as_hard_trigger", "5m_as_primary_alpha_source"),
    ),
    "relative_strength": MechanismContextContract(
        "relative_strength",
        "A leader-laggard or basket residual can mean-revert when the laggard stabilizes without a broad market breakdown.",
        ("relative_strength", "relative_strength_z", "cross_sectional_rank_24"),
        (
            _block("market_structure", "directional_filter", _PRICE_STRUCTURE, "Does market structure determine whether residual weakness recovers?"),
            _block("volatility", "state", ("atr_percentile", "volatility_change", "range_width_atr"), "Does dispersion behave differently in calm and stressed markets?"),
            _block("participation", "confirmation", _PARTICIPATION, "Does participation validate leadership rotation?"),
            _block("flow", "confirmation", ("delta_flow",), "Does local flow support residual recovery?"),
            _block("positioning", "modifier", _POSITIONING, "Does positioning explain or distort the relative move?"),
        ),
        ("single_coin_absolute_price_level", "macro_news_as_hard_trigger", "5m_as_primary_alpha_source"),
    ),
}


def get_context_contract(family_id: str) -> MechanismContextContract:
    try:
        return CONTEXT_CONTRACTS[family_id]
    except KeyError as exc:
        valid = ", ".join(sorted(CONTEXT_CONTRACTS))
        raise ValueError(f"unknown alpha family {family_id!r}; expected one of: {valid}") from exc
