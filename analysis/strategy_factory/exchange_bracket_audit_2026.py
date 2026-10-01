# -*- coding: utf-8 -*-
"""Read-only Binance maintenance-bracket evidence for the frozen live candidate."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from live_trading.core.liquidation_guard import fetch_binance_leverage_brackets  # noqa: E402
from live_trading.core.symbols import normalize_binance_symbol  # noqa: E402


SYMBOLS = ("BTC/USDT", "ETH/USDT")


def build_audit_exchange(
    ccxt_module: Any,
    api_key: str,
    api_secret: str,
    *,
    session: Any | None = None,
):
    """Build the same USD-M client contract used by the live bot.

    The bracket audit is evidence for a future live entry gate.  It must not
    use a different CCXT transport/time-signing configuration, otherwise an
    audit failure could be an artifact of the audit client rather than the
    executable runtime.
    """
    config = {
        "apiKey": api_key,
        "secret": api_secret,
        "enableRateLimit": True,
        "timeout": 30_000,
        "aiohttp_trust_env": True,
        "options": {
            "defaultType": "future",
            "defaultSubType": "linear",
            "fetchMarkets": {"types": ["linear"]},
            "adjustForTimeDifference": True,
            "recvWindow": 60_000,
            "fetchCurrencies": False,
        },
    }
    if session is not None:
        config["session"] = session
    return ccxt_module.binance(config)


async def synchronize_audit_clock(exchange: Any) -> None:
    """Load CCXT's signing offset before a direct raw private request.

    ``adjustForTimeDifference`` is only an option. A direct raw endpoint does
    not necessarily trigger CCXT's ordinary market bootstrap, so explicitly
    load the offset before signing the maintenance-bracket request.
    """
    load_difference = getattr(exchange, "load_time_difference", None)
    if callable(load_difference):
        await load_difference()


async def probe_futures_private_read(exchange: Any) -> dict[str, str]:
    """Prove USD-M signed-read access without persisting account data.

    A failed leverage-bracket request alone cannot distinguish a key/IP
    problem from an endpoint-specific restriction.  The account payload is
    deliberately discarded; only the pass/fail evidence is retained.
    """
    method = getattr(exchange, "fapiPrivateV2GetAccount", None)
    if not callable(method):
        return {"status": "UNAVAILABLE", "reason": "ccxt_raw_account_read_missing"}
    await method({})
    return {"status": "PASS", "reason": "usd_m_private_read_verified"}


def classify_bracket_exception(exc: Exception) -> dict[str, Any]:
    """Return actionable, non-sensitive diagnostics for a signed Binance read.

    CCXT exceptions can include the complete signed request URL.  Keep only
    stable status/code categories so the report is useful without recording a
    signature, key material, or the server's full response body.
    """
    message = str(exc).lower()
    http_status = getattr(exc, "http_status", None)
    if http_status is None:
        http_status = getattr(exc, "status", None)
    code = None
    for known in ("-2015", "-2014", "-1021", "-1003", "451", "418"):
        if known in message:
            code = known
            break

    if code == "-1003" or "too many requests" in message or "banned until" in message:
        category = "FUTURES_RATE_LIMIT_OR_IP_BAN"
        action = "Wait for Binance's ban window to expire and reduce REST polling; do not retry private endpoints from this IP until then."
    elif code in {"-2014", "-2015"} or "invalid api-key" in message or "permissions" in message:
        category = "API_KEY_PERMISSION_OR_IP_WHITELIST"
        action = "Enable USD-M Futures read permission and allow the current public IP in the Binance API key settings."
    elif code == "-1021" or "timestamp" in message or "recvwindow" in message:
        category = "CLOCK_OR_RECVWINDOW"
        action = "Synchronize the system clock, then retry the read-only audit."
    elif code == "451" or "restricted location" in message or "unavailable from a restricted" in message:
        category = "BINANCE_GEO_OR_HOST_RESTRICTION"
        action = "Use a lawful network/account configuration that Binance permits for USD-M Futures API access."
    elif "exchange not available" in message or "unavailable" in message or "cloudflare" in message:
        category = "FUTURES_PRIVATE_ENDPOINT_UNAVAILABLE"
        action = "Retry later; public REST is reachable but Binance rejected the signed USD-M endpoint."
    else:
        category = "UNKNOWN_PRIVATE_ENDPOINT_FAILURE"
        action = "Inspect Binance API permissions and retry the read-only audit; no live execution can proceed without exact brackets."
    return {
        "exception_type": type(exc).__name__,
        "http_status": int(http_status) if isinstance(http_status, int) else None,
        "binance_error_code": code,
        "diagnostic_category": category,
        "operator_action": action,
    }


def summarize_brackets(symbol: str, brackets: list[dict[str, Any]]) -> dict[str, Any]:
    normalized = normalize_binance_symbol(symbol)
    valid = [
        row for row in brackets
        if row.get("maintMarginRatio") is not None
        and row.get("notionalCap") is not None
    ]
    return {
        "symbol": normalized,
        "bracket_count": int(len(brackets)),
        "usable_bracket_count": int(len(valid)),
        "first_bracket": valid[0] if valid else None,
        "status": "PASS" if valid else "FAIL",
    }


async def fetch_audit() -> dict[str, Any]:
    try:
        import aiohttp
        from dotenv import load_dotenv
        import ccxt.async_support as ccxt
    except ImportError as exc:  # pragma: no cover - environment dependency
        return {"status": "BLOCKED_DEPENDENCY", "reason": str(exc), "symbols": []}

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        return {"status": "BLOCKED_CREDENTIALS", "reason": "BINANCE_API_KEY/API_SECRET unavailable", "symbols": []}

    # Keep the audit transport identical to the live bot. In particular, WARP
    # can leave aiodns unable to reach Windows DNS while the OS resolver works.
    connector = aiohttp.TCPConnector(
        resolver=aiohttp.ThreadedResolver(),
        enable_cleanup_closed=True,
    )
    session = aiohttp.ClientSession(connector=connector, trust_env=True)
    exchange = build_audit_exchange(ccxt, api_key, api_secret, session=session)
    exchange.own_session = True
    exchange.tcp_connector = connector
    stage = "clock_sync"
    try:
        await synchronize_audit_clock(exchange)
        stage = "private_account_read"
        private_read = await probe_futures_private_read(exchange)
        if private_read["status"] != "PASS":
            return {
                "status": "BLOCKED_PRIVATE_READ",
                "reason": private_read["reason"],
                "audit_stage": stage,
                "diagnostic": {"diagnostic_category": "CCXT_PRIVATE_READ_UNAVAILABLE"},
                "symbols": [],
            }
        stage = "leverage_bracket"
        rows = []
        for symbol in SYMBOLS:
            brackets = await fetch_binance_leverage_brackets(exchange, symbol)
            rows.append(summarize_brackets(symbol, brackets))
        status = "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL"
        return {"status": status, "private_read": private_read, "symbols": rows}
    except Exception as exc:
        # ccxt may include a signed URL in its exception text. Keep evidence
        # useful without persisting request signatures or query parameters.
        return {
            "status": "BLOCKED_NETWORK_OR_API",
            "reason": f"{type(exc).__name__}: private endpoint unavailable or rejected during {stage}",
            "audit_stage": stage,
            "diagnostic": classify_bracket_exception(exc),
            "symbols": [],
        }
    finally:
        await exchange.close()
        if not session.closed:
            await session.close()


def build_report(*, fetch: bool = False) -> dict[str, Any]:
    payload = asyncio.run(fetch_audit()) if fetch else {
        "status": "NOT_FETCHED",
        "reason": "Run with --fetch for read-only Binance bracket evidence.",
        "symbols": [],
    }
    return {
        "schema_version": "exchange_bracket_audit_2026_v1",
        "report": "EXCHANGE_BRACKET_AUDIT_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "candidate_id": "CANDIDATE_SINGLE_SLEEVE_01_LIVE_RISK_V1",
        "read_only": True,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Read leverage brackets only; never changes account state.")
    parser.add_argument("--save", default="analysis/reports/exchange_bracket_audit_2026_report.json")
    args = parser.parse_args()
    report = build_report(fetch=args.fetch)
    target = ROOT / args.save
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXCHANGE_BRACKET_AUDIT_2026 status={report['status']} saved={target}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
