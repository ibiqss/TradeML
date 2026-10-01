# -*- coding: utf-8 -*-
"""Fail-closed controls for the live execution boundary.

The research/shadow runtime is intentionally permissive about observing
signals.  Real orders are not.  This module keeps the final live decision in
one place so a CLI flag, a stale config file, or a shadow adapter cannot
silently turn into an executable strategy.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping


LIVE_STRATEGY_ALLOWLIST = {
    "regime_live_candidates",
    "live_risk_candidate_v1",
}
LIVE_ENVIRONMENTS = {"testnet", "mainnet"}


def normalize_environment(value: str | None) -> str:
    raw = str(value or "paper").strip().lower()
    aliases = {"dry": "paper", "dry-run": "paper", "shadow": "paper", "demo": "testnet"}
    return aliases.get(raw, raw)


def _manifest_status(path: Path, strategy: str, candidate_id: str = "") -> tuple[bool, str, dict[str, Any]]:
    if not path.exists():
        return False, f"live approval manifest missing: {path}", {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"live approval manifest unreadable: {exc}", {}
    if not isinstance(data, dict):
        return False, "live approval manifest must be a JSON object", {}
    status = str(data.get("status", "")).upper()
    allowed = data.get("approved_strategies", [])
    if status != "APPROVED_FOR_LIVE":
        return False, f"manifest status is {status or 'missing'}, expected APPROVED_FOR_LIVE", data
    if not isinstance(allowed, list):
        return False, "approved_strategies must be a JSON array", data
    if strategy not in {str(item).strip().lower() for item in allowed if item}:
        return False, f"strategy {strategy} is not approved by manifest", data
    approved_candidates = data.get("approved_candidates")
    if candidate_id:
        if not isinstance(approved_candidates, list):
            return False, "approved_candidates must be a JSON array for candidate live execution", data
        if candidate_id not in {str(item).strip() for item in approved_candidates if item}:
            return False, f"candidate {candidate_id} is not approved by manifest", data
    return True, "ok", data


def validate_live_configuration(
    config: Any,
    *,
    api_key: str,
    api_secret: str,
    telegram_token: str | None = None,
    telegram_chat_id: str | None = None,
) -> dict[str, Any]:
    """Return a complete live startup audit; raise on any unsafe condition."""

    if getattr(config, "dry_run", True) is not False:
        return {"ready": True, "environment": "paper", "checks": {"dry_run": True}}

    environment = normalize_environment(getattr(config, "exchange_environment", "paper"))
    strategy = str(getattr(config, "strategy_mode", "no_trade")).strip().lower()
    checks: dict[str, Any] = {"dry_run": False, "environment": environment, "strategy": strategy}
    errors: list[str] = []

    freeze_path = Path(str(getattr(config, "pipeline_freeze_path", "config/pipeline_freeze.json")))
    if not freeze_path.is_absolute():
        freeze_path = Path(__file__).resolve().parents[2] / freeze_path
    # Fail closed when the safety control plane is absent, malformed, or does
    # not explicitly allow live orders.  Missing is never equivalent to an
    # unfrozen/approved state.
    if not freeze_path.exists():
        errors.append(f"pipeline freeze manifest missing: {freeze_path}")
    else:
        try:
            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"pipeline freeze manifest unreadable: {exc}")
        else:
            if not isinstance(freeze, dict):
                errors.append("pipeline freeze manifest must be a JSON object")
            elif str(freeze.get("status", "")).startswith("FROZEN_") or freeze.get("allow_live_orders") is not True:
                errors.append("pipeline freeze blocks live orders")

    if environment not in LIVE_ENVIRONMENTS:
        errors.append("live execution requires exchange_environment=testnet or mainnet")
    if not api_key or not api_secret:
        errors.append("BINANCE_API_KEY and BINANCE_API_SECRET are required")
    if strategy not in LIVE_STRATEGY_ALLOWLIST:
        errors.append(f"strategy {strategy!r} is not on the live allowlist")
    if getattr(config, "hedge_mode", False) is not False:
        errors.append("hedge_mode is not supported by the current order contract; use one-way mode")
    if getattr(config, "research_live_execution_enabled", False) is not True:
        errors.append("research_live_execution_enabled must be true")

    manifest_path = Path(str(getattr(config, "live_strategy_manifest_path", "config/live_approval.json")))
    if not manifest_path.is_absolute():
        manifest_path = Path(__file__).resolve().parents[2] / manifest_path
    approved, reason, manifest = _manifest_status(
        manifest_path,
        strategy,
        str(getattr(config, "live_candidate_id", "") or "").strip(),
    )
    checks["manifest"] = {"path": str(manifest_path), "approved": approved, "reason": reason}
    if not approved:
        errors.append(reason)

    if environment == "mainnet":
        if getattr(config, "live_mainnet_approved", False) is not True:
            errors.append("mainnet requires live_mainnet_approved=true")
        expected = str(getattr(config, "live_approval_token", "") or "")
        supplied = str(getattr(config, "live_operator_token", "") or "")
        if not expected or not supplied or not hmac.compare_digest(expected, supplied):
            errors.append("mainnet operator approval token is missing or invalid")
    if getattr(config, "live_require_telegram", True) is not False and not (
        telegram_token and telegram_chat_id
    ):
        errors.append("Telegram token and chat id are required for live monitoring")

    checks["mainnet_approved"] = bool(getattr(config, "live_mainnet_approved", False))
    checks["telegram_present"] = bool(telegram_token and telegram_chat_id)
    result = {"ready": not errors, "environment": environment, "checks": checks, "errors": errors}
    if errors:
        raise RuntimeError("LIVE START BLOCKED: " + "; ".join(errors))
    return result


def manifest_fingerprint(path: str | Path) -> str | None:
    """Return a stable audit hash without exposing manifest contents."""
    target = Path(path)
    if not target.exists():
        return None
    return hashlib.sha256(target.read_bytes()).hexdigest()


def validate_market_contract(exchange: Any, config: Any) -> dict[str, Any]:
    """Validate that the configured symbol is an active linear USDT contract."""
    symbol = str(getattr(config, "symbol", ""))
    try:
        market = exchange.market(symbol)
    except Exception as exc:
        raise RuntimeError(f"exchange contract validation failed for {symbol}: {exc}") from exc
    if not isinstance(market, dict):
        raise RuntimeError(f"exchange contract metadata missing for {symbol}")
    if market.get("active") is not True:
        raise RuntimeError(f"exchange contract is inactive: {symbol}")
    if market.get("contract") is not True or market.get("linear") is not True:
        raise RuntimeError(f"{symbol} is not an active linear futures contract")
    quote = str(market.get("quote", "")).upper()
    if quote not in {"USDT", "USDC"}:
        raise RuntimeError(f"unsupported quote currency for live contract: {quote}")
    amount_limits = (market.get("limits") or {}).get("amount") or {}
    min_amount = amount_limits.get("min")
    try:
        min_amount = float(min_amount)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"quantity minimum is invalid for live contract: {symbol}") from exc
    if not math.isfinite(min_amount) or min_amount <= 0:
        raise RuntimeError(f"quantity minimum is missing for live contract: {symbol}")
    try:
        contract_size = float(market.get("contractSize", 1))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"contract size is invalid for live contract: {symbol}") from exc
    if not math.isfinite(contract_size) or contract_size <= 0:
        raise RuntimeError(f"contract size is invalid for live contract: {symbol}")
    return {
        "symbol": symbol,
        "id": market.get("id"),
        "quote": quote,
        "min_amount": min_amount,
        "precision_amount": (market.get("precision") or {}).get("amount"),
        "contract_size": contract_size,
    }


async def validate_exchange_clock(exchange: Any, config: Any) -> dict[str, Any]:
    """Check local/server time drift before accepting a live order."""
    fetch_time = getattr(exchange, "fetch_time", None)
    if not callable(fetch_time):
        raise RuntimeError("exchange adapter does not expose server time")
    server_ms = await fetch_time()
    if server_ms is None:
        raise RuntimeError("exchange server time unavailable")
    local_ms = int(time.time() * 1000)
    try:
        server_ms = int(server_ms)
        max_skew = float(getattr(config, "live_clock_skew_max_seconds", 5.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("exchange clock validation received invalid numeric data") from exc
    if server_ms <= 0 or not math.isfinite(max_skew) or max_skew <= 0:
        raise RuntimeError("exchange clock validation received invalid numeric data")
    skew_seconds = abs(local_ms - server_ms) / 1000.0
    if skew_seconds > max_skew:
        raise RuntimeError(
            f"clock skew {skew_seconds:.3f}s exceeds {max_skew:.3f}s live limit"
        )
    return {
        "server_ms": server_ms,
        "local_ms": local_ms,
        "skew_seconds": round(skew_seconds, 3),
        "max_skew_seconds": max_skew,
    }
