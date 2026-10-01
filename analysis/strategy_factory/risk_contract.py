# -*- coding: utf-8 -*-
"""Shared 10x paper-risk contract for research and shadow.

The research return is still kept in price-return bps.  This module adds the
wallet-sized view that the runtime must use: a protective stop defines the
maximum risk distance and the notional multiple is capped by both leverage and
the per-trade wallet budget.  It is deliberately dependency-light so the
backtest and runtime adapters can use the same formula.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


RISK_CONTRACT_VERSION = "risk_budgeted_margin_v1"
DEFAULT_RISK_BUDGET_PCT = 0.005  # 50 bps of wallet equity per trade.
# Provisional upper-bound research/shadow scenario for the current incubation
# phase. Risk/leverage selection belongs to the economic optimization lab.
# Keep the generic contract default above for legacy reports and tests; active
# runs must pass this explicit profile rather than silently inheriting 0.5%.
DEFAULT_RESEARCH_RISK_BUDGET_PCT = 0.05
DEFAULT_WALLET_UTILIZATION = 0.85
DEFAULT_COST_BUFFER_PCT = 0.004  # fee + two-sided slippage + stress buffer.
DEFAULT_MAX_STOP_PCT = 0.065  # conservative 10x protective-stop ceiling.
DEFAULT_MAX_DRAWDOWN_PCT = 0.10
DEFAULT_RISK_PROFILE_ID = "shadow_10x_risk5"
DEFAULT_RISK_PROFILE_PATH = Path(__file__).resolve().parent / "risk_profiles" / "shadow_10x_risk5.json"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def validate_risk_profile(payload: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate the serializable 10x/%5 wallet-risk profile.

    The profile is intentionally separate from a research return report.  A
    report may remain useful evidence even when it has no protective stop;
    that evidence must not be treated as an executable leveraged profile.
    """

    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return False, ["profile_not_an_object"]
    if str(payload.get("schema_version", "")) != "strategy_risk_profile_v1":
        errors.append("schema_version_invalid")
    if not str(payload.get("id", "")).strip():
        errors.append("profile_id_missing")
    if payload.get("research_only") is not True:
        errors.append("research_only_must_be_true")
    if payload.get("live_promotion") is not False:
        errors.append("live_promotion_must_be_false")
    execution = payload.get("execution")
    safety = payload.get("safety")
    if not isinstance(execution, Mapping):
        errors.append("execution_missing")
        execution = {}
    if not isinstance(safety, Mapping):
        errors.append("safety_missing")
        safety = {}

    def finite_number(name: str, minimum: float, maximum: float | None = None) -> None:
        try:
            value = float(execution.get(name))
        except (TypeError, ValueError):
            errors.append(f"execution_{name}_invalid")
            return
        if not np.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
            errors.append(f"execution_{name}_invalid")

    finite_number("leverage_cap", 1.0, 20.0)
    finite_number("wallet_utilization", 0.000001, 1.0)
    finite_number("risk_budget_pct", 0.000001, 0.05)
    finite_number("cost_buffer_pct", 0.0, 1.0)
    finite_number("catastrophic_stop_pct", 0.0, 1.0)
    finite_number("max_account_drawdown_pct", 0.0, 1.0)
    if str(execution.get("sizing_mode", "")) != "risk_budgeted_margin_paper_only":
        errors.append("execution_sizing_mode_invalid")
    if str(execution.get("stop_gap_policy", "")) not in {"adverse_open_or_guard", "adverse_open"}:
        errors.append("execution_stop_gap_policy_invalid")
    if safety.get("live_execution_enabled") is not False:
        errors.append("safety_live_execution_enabled_invalid")
    if safety.get("missing_stop") != "block_fill":
        errors.append("safety_missing_stop_policy_invalid")
    if safety.get("wide_stop") != "block_fill":
        errors.append("safety_wide_stop_policy_invalid")
    try:
        if float(safety.get("max_risk_budget_pct")) > 0.05 + 1e-12:
            errors.append("safety_max_risk_budget_exceeds_5pct")
    except (TypeError, ValueError):
        errors.append("safety_max_risk_budget_invalid")
    return not errors, errors


def load_risk_profile(path: str | Path = DEFAULT_RISK_PROFILE_PATH) -> dict[str, Any]:
    """Load and validate an immutable research/shadow risk profile."""

    profile_path = Path(path)
    if not profile_path.is_absolute():
        profile_path = PROJECT_ROOT / profile_path
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"risk profile unreadable: {profile_path}") from exc
    valid, errors = validate_risk_profile(payload)
    if not valid:
        raise ValueError("invalid risk profile: " + ",".join(errors))
    # Expose the resolved source without making it part of the signed profile
    # content.  Callers can display lineage while hashes remain deterministic.
    result = dict(payload)
    result["_source_path"] = str(profile_path.resolve())
    return result


def risk_profile_hash(profile: Mapping[str, Any]) -> str:
    """Return the deterministic hash of profile content (excluding loader metadata)."""

    unsigned = {key: value for key, value in profile.items() if key != "_source_path"}
    raw = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def risk_profile_config(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Return BotConfig overrides for an explicitly opted-in paper runtime.

    This function never enables live execution and intentionally does not
    mutate a config object; the entrypoint applies these values only after an
    immutable bundle has passed its own contract validation.
    """

    valid, errors = validate_risk_profile(profile)
    if not valid:
        raise ValueError("invalid risk profile: " + ",".join(errors))
    execution = profile["execution"]
    return {
        "leverage": int(float(execution["leverage_cap"])),
        "research_paper_risk_sizing_enabled": True,
        "research_paper_risk_budget_pct": float(execution["risk_budget_pct"]),
        "research_paper_wallet_utilization": float(execution["wallet_utilization"]),
        "research_paper_catastrophic_stop_pct": float(execution["catastrophic_stop_pct"]),
        "research_paper_risk_cost_buffer_pct": float(execution["cost_buffer_pct"]),
        "research_paper_max_drawdown_pct": float(execution["max_account_drawdown_pct"]),
        "research_live_execution_enabled": False,
        "dry_run": True,
        "exchange_environment": "paper",
    }


def stop_distance_pct(entry_price: float, stop_price: float, side: str | None = None) -> float:
    """Return the price distance to a protective stop.

    When ``side`` is supplied, the stop must be on the loss side of the
    entry.  Using ``abs(entry-stop)`` without this directional check can make
    a LONG stop above entry (or a SHORT stop below entry) look risk-valid.
    """

    entry = float(entry_price)
    stop = float(stop_price)
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(stop):
        return float("nan")
    normalized_side = str(side or "").upper().strip()
    if normalized_side == "LONG" and stop >= entry:
        return float("nan")
    if normalized_side == "SHORT" and stop <= entry:
        return float("nan")
    if normalized_side not in {"", "LONG", "SHORT"}:
        return float("nan")
    return abs(entry - stop) / entry


def size_for_stop(
    *,
    entry_price: float,
    stop_price: float,
    leverage_cap: float,
    side: str | None = None,
    risk_budget_pct: float = DEFAULT_RISK_BUDGET_PCT,
    wallet_utilization: float = DEFAULT_WALLET_UTILIZATION,
    cost_buffer_pct: float = DEFAULT_COST_BUFFER_PCT,
) -> dict[str, float | bool]:
    """Calculate the deterministic wallet-risk position size.

    ``risk_budget_pct`` is a fraction of wallet equity (0.005 = 0.5%,
    0.05 = 5%), while
    all returned ``*_pct`` values are also fractions, not display percentages.
    """

    stop_pct = stop_distance_pct(entry_price, stop_price, side=side)
    valid = bool(np.isfinite(stop_pct) and stop_pct > 0)
    risk_distance = stop_pct + max(float(cost_buffer_pct), 0.0) if valid else float("nan")
    leverage_cap = max(float(leverage_cap), 0.0)
    wallet_utilization = max(float(wallet_utilization), 0.0)
    risk_budget_pct = float(risk_budget_pct)
    if not np.isfinite(risk_budget_pct) or not 0.0 < risk_budget_pct <= 0.05:
        raise ValueError("risk_budget_pct must be in (0, 0.05] for the active risk contract")
    multiple = min(leverage_cap * wallet_utilization, risk_budget_pct / risk_distance) if valid and risk_distance > 0 else 0.0
    return {
        "valid": valid,
        "stop_pct": float(stop_pct),
        "risk_distance_pct": float(risk_distance),
        "risk_budget_pct": float(risk_budget_pct),
        "wallet_utilization": float(wallet_utilization),
        "cost_buffer_pct": float(cost_buffer_pct),
        "leverage_cap": float(leverage_cap),
        "notional_multiple": float(max(multiple, 0.0)),
        "risk_loss_bps": float(-risk_distance * max(multiple, 0.0) * 10000.0) if valid else float("nan"),
    }


def _summary(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if len(array):
        wins = float(array[array > 0].sum())
        losses = abs(float(array[array < 0].sum()))
        pf = wins / losses if losses > 0 else (float("inf") if wins > 0 else None)
        # Include the starting wallet (zero cumulative return) in the path;
        # otherwise a first losing trade makes the initial peak negative and
        # incorrectly reports ``max_dd_bps == 0``.
        equity = np.concatenate(([0.0], np.cumsum(array)))
        peak = np.maximum.accumulate(equity)
        max_dd_bps = float(np.max(peak - equity)) if len(equity) else 0.0
    else:
        pf = None
        max_dd_bps = 0.0
    return {
        "trade_count": int(len(array)),
        "net_return_bps": float(array.sum()) if len(array) else 0.0,
        "pf": pf,
        "max_dd_bps": max_dd_bps,
        "max_dd_pct": max_dd_bps / 100.0,
        "worst_trade_bps": float(array.min()) if len(array) else None,
        "positive_trades": int((array > 0).sum()) if len(array) else 0,
        "negative_trades": int((array < 0).sum()) if len(array) else 0,
    }


def _compound_summary(values: Iterable[float]) -> dict[str, Any]:
    """Summarize wallet returns with equity compounding.

    ``risk_return_bps`` is a return on the wallet for the trade that was
    sized from its entry equity.  A cumulative bps sum is still useful for
    parity, but it can materially overstate the ending wallet after a long
    sequence of wins/losses.  This projection keeps the exact trade order and
    reports the equity path separately.
    """

    equity = 1.0
    peak = 1.0
    max_dd_pct = 0.0
    worst_trade_pct = 0.0
    for raw in values:
        try:
            bps = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(bps):
            continue
        trade_return = bps / 10000.0
        worst_trade_pct = min(worst_trade_pct, trade_return * 100.0)
        equity = max(0.0, equity * (1.0 + trade_return))
        peak = max(peak, equity)
        if peak > 0.0:
            max_dd_pct = max(max_dd_pct, (peak - equity) / peak * 100.0)
    return {
        "initial_equity_multiple": 1.0,
        "final_equity_multiple": float(equity),
        "compound_net_return_pct": float((equity - 1.0) * 100.0),
        "max_compound_drawdown_pct": float(max_dd_pct),
        "worst_trade_pct": float(worst_trade_pct),
    }


def _drawdown_limited_summary(
    values: list[float], *, max_drawdown_pct: float
) -> dict[str, Any]:
    """Project the wallet until the account circuit breaker is hit.

    This is not a synthetic loss cap: the losing trade that reaches the
    circuit breaker is retained, and only *later* trades are excluded.  It
    mirrors the runtime's fail-closed behaviour after the wallet has breached
    its account-level drawdown limit.
    """

    equity = 1.0
    peak = 1.0
    kept: list[float] = []
    halt_index: int | None = None
    for index, raw in enumerate(values):
        try:
            bps = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(bps):
            continue
        kept.append(bps)
        equity = max(0.0, equity * (1.0 + bps / 10000.0))
        peak = max(peak, equity)
        drawdown = (peak - equity) / peak if peak > 0.0 else 0.0
        if drawdown >= float(max_drawdown_pct):
            halt_index = index
            break
    return {
        "triggered": halt_index is not None,
        "trigger_index": halt_index,
        "trades_observed_before_halt": int(len(kept)),
        "trades_suppressed_after_halt": int(max(0, len(values) - len(kept))),
        "max_drawdown_pct_allowed": float(max_drawdown_pct) * 100.0,
        "compound": _compound_summary(kept),
    }


def apply_risk_sizing(
    rows: Iterable[Mapping[str, Any]],
    *,
    leverage: float,
    risk_budget_pct: float = DEFAULT_RISK_BUDGET_PCT,
    wallet_utilization: float = DEFAULT_WALLET_UTILIZATION,
    cost_buffer_pct: float = DEFAULT_COST_BUFFER_PCT,
    max_stop_pct: float = DEFAULT_MAX_STOP_PCT,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Annotate trades and return ``(rows, metrics, gates)``.

    Missing or invalid stops are hard failures for a leveraged candidate.  A
    wide stop is also a hard safety failure even though the budgeted size would
    make it smaller: at 10x such a stop is not an acceptable exchange safety
    boundary and should be researched again.
    """

    if not np.isfinite(float(risk_budget_pct)) or not 0.0 < float(risk_budget_pct) <= 0.05:
        raise ValueError("risk_budget_pct must be in (0, 0.05] for the active risk contract")

    annotated: list[dict[str, Any]] = []
    risk_returns: list[float] = []
    missing = 0
    violations = 0
    stops: list[float] = []
    multiples: list[float] = []
    risk_losses: list[float] = []
    risk_budget_breaches = 0
    for raw in rows:
        row = dict(raw)
        stop = row.get("initial_stop_price", row.get("stop_price"))
        entry = row.get("entry_price")
        try:
            sizing = size_for_stop(
                entry_price=float(entry),
                stop_price=float(stop),
                leverage_cap=float(leverage),
                side=row.get("side"),
                risk_budget_pct=risk_budget_pct,
                wallet_utilization=wallet_utilization,
                cost_buffer_pct=cost_buffer_pct,
            )
        except (TypeError, ValueError):
            sizing = {"valid": False, "stop_pct": float("nan"), "risk_distance_pct": float("nan"), "notional_multiple": 0.0, "risk_loss_bps": float("nan")}
        valid = bool(sizing.get("valid"))
        stop_pct = float(sizing.get("stop_pct", float("nan")))
        multiple = float(sizing.get("notional_multiple", 0.0))
        net_bps = float(row.get("net_return_bps", 0.0) or 0.0)
        risk_bps = net_bps * multiple if valid else 0.0
        risk_budget_breach = bool(
            valid
            and risk_bps < -(float(risk_budget_pct) * 10000.0) - 1e-6
        )
        row.update(
            {
                "risk_contract_version": RISK_CONTRACT_VERSION,
                "risk_stop_pct": stop_pct,
                "risk_distance_pct": float(sizing.get("risk_distance_pct", float("nan"))),
                "risk_notional_multiple": multiple,
                "risk_return_bps": risk_bps,
                "risk_loss_at_stop_bps": float(sizing.get("risk_loss_bps", float("nan"))),
                "risk_budget_pct": float(risk_budget_pct),
                "risk_cost_buffer_pct": float(cost_buffer_pct),
                "risk_stop_valid": valid,
                "risk_stop_side_valid": bool(valid),
                "risk_budget_breach": risk_budget_breach,
            }
        )
        if not valid:
            missing += 1
        else:
            stops.append(stop_pct)
            multiples.append(multiple)
            risk_losses.append(float(sizing.get("risk_loss_bps", 0.0)))
            risk_returns.append(risk_bps)
            if risk_budget_breach:
                risk_budget_breaches += 1
            if abs(float(sizing.get("risk_loss_bps", 0.0))) > float(risk_budget_pct) * 10000.0 + 1e-6:
                violations += 1
        # Preserve invalid rows in the ledger; they are evidence and must not
        # be silently dropped from the research artifact.
        annotated.append(row)
    metrics = {
        "contract_version": RISK_CONTRACT_VERSION,
        "leverage": float(leverage),
        "risk_budget_pct": float(risk_budget_pct),
        "wallet_utilization": float(wallet_utilization),
        "cost_buffer_pct": float(cost_buffer_pct),
        "max_stop_pct_allowed": float(max_stop_pct),
        "max_drawdown_pct_allowed": float(max_drawdown_pct),
        "full": _summary(risk_returns),
        "max_stop_pct": float(max(stops)) if stops else None,
        "min_stop_pct": float(min(stops)) if stops else None,
        "max_full_margin_stop_loss_pct": float(max(stops) * float(leverage) * 100.0) if stops else None,
        "max_risk_loss_bps": float(min(risk_losses)) if risk_losses else None,
        "max_notional_multiple": float(max(multiples)) if multiples else 0.0,
        "missing_stop_count": int(missing),
        "risk_budget_violation_count": int(violations),
        "risk_budget_breach_count": int(risk_budget_breaches),
        "compound": _compound_summary(risk_returns),
        "drawdown_halt": _drawdown_limited_summary(
            risk_returns, max_drawdown_pct=float(max_drawdown_pct)
        ),
    }
    risk_budget_ok = bool(metrics["full"]["trade_count"] > 0) and missing == 0 and violations == 0 and risk_budget_breaches == 0 and metrics["max_notional_multiple"] <= float(leverage) * float(wallet_utilization) + 1e-9
    liquidation_ok = bool(
        missing == 0
        and metrics["max_stop_pct"] is not None
        and float(metrics["max_stop_pct"]) <= float(max_stop_pct) + 1e-12
    )
    performance = metrics["full"]
    risk_performance_status = "PASS" if (
        performance["trade_count"] > 0
        and (performance["pf"] is None or float(performance["pf"]) >= 1.20)
        and float(performance["net_return_bps"]) > 0
        and float(performance["max_dd_bps"]) <= float(max_drawdown_pct) * 10000.0
    ) else "WARN"
    gates = {
        "risk_budget": {"status": "PASS" if risk_budget_ok else "FAIL", "reason": "protective-stop distance and realized returns stay within the declared wallet-risk budget", "metrics": {"missing_stop_count": missing, "risk_budget_violation_count": violations, "risk_budget_breach_count": risk_budget_breaches, "max_notional_multiple": metrics["max_notional_multiple"]}},
        "liquidation_safety": {"status": "PASS" if liquidation_ok else "FAIL", "reason": "all leveraged stops are inside the conservative 10x safety ceiling", "max_stop_pct": metrics["max_stop_pct"], "max_stop_pct_allowed": max_stop_pct},
        "account_drawdown": {
            "status": "HALT" if metrics["drawdown_halt"]["triggered"] else "PASS",
            "reason": "the runtime stops new entries after the configured wallet drawdown limit; the triggering trade remains in the ledger",
            "summary": metrics["drawdown_halt"],
        },
        "risk_performance": {"status": risk_performance_status, "reason": "wallet-sized return is reported separately from price-return profitability", "summary": performance},
    }
    return annotated, metrics, gates


def risk_profile(
    *,
    leverage: float,
    risk_budget_pct: float = DEFAULT_RISK_BUDGET_PCT,
    wallet_utilization: float = DEFAULT_WALLET_UTILIZATION,
    cost_buffer_pct: float = DEFAULT_COST_BUFFER_PCT,
    max_stop_pct: float = DEFAULT_MAX_STOP_PCT,
) -> dict[str, Any]:
    """Return the serializable bundle/runtime risk policy."""

    if float(leverage) > 1.0 and (
        not np.isfinite(float(risk_budget_pct)) or not 0.0 < float(risk_budget_pct) <= 0.05
    ):
        raise ValueError("risk_budget_pct must be in (0, 0.05] for leveraged profiles")

    if float(leverage) <= 1.0:
        return {"sizing_mode": "fixed_notional_paper_only", "risk_sizing": False, "leverage": float(leverage), "max_loss_pct": None, "max_symbol_exposure": 1.0, "max_sleeve_exposure": 1.0, "profile_id": "fixed_notional_paper_only_v1"}
    return {
        "profile_id": DEFAULT_RISK_PROFILE_ID if float(leverage) == 10.0 and abs(float(risk_budget_pct) - DEFAULT_RESEARCH_RISK_BUDGET_PCT) <= 1e-12 else "risk_budgeted_margin_paper_only_v1",
        "sizing_mode": "risk_budgeted_margin_paper_only",
        "risk_sizing": True,
        "leverage": float(leverage),
        "risk_budget_pct": float(risk_budget_pct),
        "wallet_utilization": float(wallet_utilization),
        "cost_buffer_pct": float(cost_buffer_pct),
        "max_stop_pct": float(max_stop_pct),
        "max_loss_pct": float(risk_budget_pct) * 100.0,
        "max_symbol_exposure": 1.0,
        "max_sleeve_exposure": 1.0,
    }
