# -*- coding: utf-8 -*-
"""Fail-closed, network-free preflight for the live boundary.

This command validates the local contract and approval manifest.  It never
places an order and deliberately does not treat a shadow/paper process as live
approval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dependency is checked by preflight itself
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.config import BotConfig
from live_trading.core.live_guard import validate_live_configuration


def main() -> int:
    parser = argparse.ArgumentParser(description="TradeBOTU live execution preflight")
    parser.add_argument("--environment", choices=("paper", "testnet", "mainnet"), default=None)
    parser.add_argument("--strategy", default=None)
    args = parser.parse_args()

    if load_dotenv:
        load_dotenv(ROOT / ".env")

    cfg = BotConfig.from_project_config()
    cfg.exchange_environment = args.environment or os.getenv("TRADING_ENVIRONMENT", "paper")
    cfg.live_approval_token = os.getenv("LIVE_APPROVAL_TOKEN", "")
    cfg.live_operator_token = os.getenv("LIVE_OPERATOR_TOKEN", "")
    cfg.live_mainnet_approved = os.getenv("LIVE_MAINNET_APPROVED", "").lower() in {"1", "true", "yes"}
    if args.strategy:
        cfg.strategy_mode = args.strategy
    if cfg.exchange_environment != "paper":
        cfg.dry_run = False

    report = {
        "environment": cfg.exchange_environment,
        "strategy": cfg.strategy_mode,
        "manifest": cfg.live_strategy_manifest_path,
        "ready": False,
        "errors": [],
    }
    try:
        audit = validate_live_configuration(
            cfg,
            api_key=os.getenv("BINANCE_API_KEY", ""),
            api_secret=os.getenv("BINANCE_API_SECRET", ""),
            telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        )
        report.update(audit)
    except Exception as exc:
        report["errors"] = [str(exc)]

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
