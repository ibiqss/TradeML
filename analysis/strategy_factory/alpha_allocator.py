# -*- coding: utf-8 -*-
"""Research allocator and leverage/risk checks for the alpha portfolio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AllocatorConfig:
    per_trade_risk_fraction: float = 0.0025
    max_portfolio_risk_fraction: float = 0.0075
    exchange_leverage: float = 10.0
    maintenance_margin_rate: float = 0.005
    liquidation_buffer_multiple: float = 2.0
    min_confidence: float = 0.55
    correlation_threshold: float = 0.75
    correlation_risk_penalty: float = 0.75
    isolated_margin: bool = True


@dataclass(frozen=True)
class AllocationResult:
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    total_risk_fraction: float
    total_risk_charge_fraction: float
    config: AllocatorConfig

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted.to_dict(orient="records"),
            "rejected": self.rejected.to_dict(orient="records"),
            "total_risk_fraction": self.total_risk_fraction,
            "total_risk_charge_fraction": self.total_risk_charge_fraction,
            "risk_model": {
                "per_trade_risk_fraction": self.config.per_trade_risk_fraction,
                "max_portfolio_risk_fraction": self.config.max_portfolio_risk_fraction,
                "exchange_leverage": self.config.exchange_leverage,
                "isolated_margin": self.config.isolated_margin,
            },
        }


def estimated_liquidation_distance_pct(
    leverage: float,
    maintenance_margin_rate: float = 0.005,
) -> float:
    """Conservative research estimate, not an exchange liquidation quote."""

    if leverage <= 0.0:
        return 0.0
    return max(0.0, (1.0 / leverage) - maintenance_margin_rate)


def validate_leverage_plan(
    stop_distance_pct: float,
    *,
    leverage: float = 10.0,
    maintenance_margin_rate: float = 0.005,
    buffer_multiple: float = 2.0,
) -> tuple[bool, str, float]:
    if not np.isfinite(stop_distance_pct) or stop_distance_pct <= 0.0:
        return False, "INVALID_STOP_DISTANCE", 0.0
    liquidation_distance = estimated_liquidation_distance_pct(leverage, maintenance_margin_rate)
    required = stop_distance_pct * buffer_multiple
    if liquidation_distance < required:
        return False, "LIQUIDATION_BUFFER_BELOW_INVALIDATION", liquidation_distance
    return True, "OK", liquidation_distance


def _corr_value(
    correlation: pd.DataFrame | Mapping[tuple[str, str], float] | None,
    left: str,
    right: str,
) -> float:
    if left == right or correlation is None:
        return 0.0 if left != right else 1.0
    if isinstance(correlation, pd.DataFrame):
        try:
            return float(correlation.loc[left, right])
        except (KeyError, TypeError, ValueError):
            try:
                return float(correlation.loc[right, left])
            except (KeyError, TypeError, ValueError):
                return 0.0
    return float(correlation.get((left, right), correlation.get((right, left), 0.0)))


def allocate_decisions(
    decisions: pd.DataFrame,
    *,
    config: AllocatorConfig | None = None,
    correlation: pd.DataFrame | Mapping[tuple[str, str], float] | None = None,
    portfolio_state: Mapping[str, object] | None = None,
) -> AllocationResult:
    """Select compatible entries and size them from invalidation distance.

    The allocator is deterministic.  It never creates an entry when no alpha
    family emitted one and it never places an order.
    """

    cfg = config or AllocatorConfig()
    portfolio_state = portfolio_state or {}
    required = {"action", "symbol", "side", "confidence", "stop_distance_pct"}
    missing = sorted(required - set(decisions.columns))
    if missing:
        raise ValueError(f"allocator input missing columns: {missing}")
    candidates = decisions.copy()
    candidates = candidates[candidates["action"].astype(str).eq("ENTER")].copy()
    candidates["confidence"] = pd.to_numeric(candidates["confidence"], errors="coerce")
    candidates["stop_distance_pct"] = pd.to_numeric(candidates["stop_distance_pct"], errors="coerce")
    candidates = candidates[candidates["confidence"].ge(cfg.min_confidence)]
    candidates = candidates.sort_values(["confidence", "symbol", "family"], ascending=[False, True, True])

    open_symbols = set(str(item).upper() for item in portfolio_state.get("open_symbols", []))
    blocked_symbols = set(str(item).upper() for item in portfolio_state.get("blocked_symbols", []))
    accepted_rows: list[dict[str, object]] = []
    rejected_rows: list[dict[str, object]] = []
    accepted_by_symbol: dict[str, dict[str, object]] = {}
    total_risk = float(portfolio_state.get("open_risk_fraction", 0.0) or 0.0)
    total_charge = float(portfolio_state.get("open_risk_charge_fraction", 0.0) or 0.0)

    for _, raw in candidates.iterrows():
        row = raw.to_dict()
        symbol = str(row.get("symbol", "")).upper()
        side = str(row.get("side", "")).upper()
        reason: str | None = None
        if symbol in open_symbols or symbol in blocked_symbols:
            reason = "SYMBOL_ALREADY_OPEN_OR_BLOCKED"
        elif symbol in accepted_by_symbol:
            prior_side = str(accepted_by_symbol[symbol].get("side", ""))
            reason = "SAME_SYMBOL_CONFLICT" if prior_side != side else "SAME_SYMBOL_DUPLICATE"
        stop_pct = float(row.get("stop_distance_pct", np.nan))
        leverage_ok, leverage_reason, liquidation_distance = validate_leverage_plan(
            stop_pct,
            leverage=cfg.exchange_leverage,
            maintenance_margin_rate=cfg.maintenance_margin_rate,
            buffer_multiple=cfg.liquidation_buffer_multiple,
        )
        if reason is None and not leverage_ok:
            reason = leverage_reason

        risk_fraction = cfg.per_trade_risk_fraction
        correlated_same_side = [
            item for item in accepted_rows
            if str(item.get("side", "")).upper() == side
            and abs(_corr_value(correlation, symbol, str(item.get("symbol", "")).upper())) >= cfg.correlation_threshold
        ]
        max_corr = max(
            [abs(_corr_value(correlation, symbol, str(item.get("symbol", "")).upper())) for item in correlated_same_side]
            or [0.0]
        )
        risk_charge = risk_fraction * (1.0 + cfg.correlation_risk_penalty * max_corr)
        if reason is None and total_charge + risk_charge > cfg.max_portfolio_risk_fraction + 1e-12:
            reason = "PORTFOLIO_RISK_CAP"

        if reason is not None:
            row["rejected_reason"] = reason
            rejected_rows.append(row)
            continue

        stop_pct = max(stop_pct, 1e-12)
        row["risk_fraction"] = risk_fraction
        row["risk_charge_fraction"] = risk_charge
        row["position_notional_fraction"] = risk_fraction / stop_pct
        row["margin_fraction_at_leverage"] = risk_fraction / stop_pct / cfg.exchange_leverage
        row["exchange_leverage"] = cfg.exchange_leverage
        row["isolated_margin"] = cfg.isolated_margin
        row["estimated_liquidation_distance_pct"] = liquidation_distance
        row["liquidation_buffer_ok"] = True
        accepted_rows.append(row)
        accepted_by_symbol[symbol] = row
        total_risk += risk_fraction
        total_charge += risk_charge

    accepted_columns = list(decisions.columns) + [
        "risk_fraction",
        "risk_charge_fraction",
        "position_notional_fraction",
        "margin_fraction_at_leverage",
        "exchange_leverage",
        "isolated_margin",
        "estimated_liquidation_distance_pct",
        "liquidation_buffer_ok",
    ]
    rejected_columns = list(decisions.columns) + ["rejected_reason"]
    return AllocationResult(
        accepted=pd.DataFrame(accepted_rows, columns=list(dict.fromkeys(accepted_columns))),
        rejected=pd.DataFrame(rejected_rows, columns=list(dict.fromkeys(rejected_columns))),
        total_risk_fraction=float(total_risk),
        total_risk_charge_fraction=float(total_charge),
        config=cfg,
    )
