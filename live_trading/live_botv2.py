# -*- coding: utf-8 -*-
"""
Live Trading Bot v5 — Entry point.
==================================
Indicator combo strategy for Binance Futures.

Entry point only — all logic lives in core/ package.

Usage:
    python live_botv2.py           # Dry-run mode (default, safe)
    python live_botv2.py --live    # REAL trading
    python live_botv2.py --risk 0.001 --leverage 5
"""

from __future__ import annotations

import asyncio
import signal
from pathlib import Path

from core import LiveTradingBot, BotConfig
from core.config import logger


async def main():
    import os
    from dotenv import load_dotenv

    # Load .env from script dir or parent
    script_dir = Path(__file__).parent
    env_path = script_dir / ".env"
    if not env_path.exists():
        env_path = script_dir.parent / ".env"
    load_dotenv(env_path)

    # Parse CLI args
    import argparse

    parser = argparse.ArgumentParser(description="Live Trading Bot v5")
    parser.add_argument(
        "--live", action="store_true", help="Enable LIVE trading (real money)"
    )
    parser.add_argument(
        "--risk", type=float, default=None, help="Risk per trade (e.g. 0.001 = 0.1%%)"
    )
    parser.add_argument("--leverage", type=int, default=None, help="Leverage (e.g. 5)")
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="Strategy mode (indicator_combo, ml_rules)",
    )
    parser.add_argument(
        "--ml-shadow",
        action="store_true",
        help="Enable ML shadow-mode observation",
    )
    parser.add_argument(
        "--no-ml-shadow",
        action="store_true",
        help="Disable ML shadow-mode observation",
    )
    parser.add_argument(
        "--ml-min-confidence",
        type=float,
        default=None,
        help="Minimum ML confidence threshold (0.0-1.0)",
    )

    args, _ = parser.parse_known_args()

    live_mode = args.live or os.getenv("LIVE_MODE", "").lower() in ("true", "1", "yes")
    config = BotConfig.from_project_config(dry_run_override=not live_mode)

    # CLI overrides
    if args.risk is not None:
        config.risk_per_trade = args.risk
    if args.leverage is not None:
        config.leverage = args.leverage
    if args.strategy is not None:
        config.strategy_mode = args.strategy
    if args.ml_shadow:
        config.ml_shadow_mode = True
    if args.no_ml_shadow:
        config.ml_shadow_mode = False
    if args.ml_min_confidence is not None:
        config.ml_min_confidence = max(0.0, min(1.0, float(args.ml_min_confidence)))


    mode_str = "LIVE" if not config.dry_run else "DRY-RUN"
    logger.info(f"")
    logger.info(f"{'=' * 50}")
    logger.info(
        f"  BOT v5 | {mode_str} | Leverage: {config.leverage}x | Risk: {config.risk_per_trade * 100:.2f}%"
    )
    logger.info(
        f"  Strategy: {config.strategy_mode}"
    )
    logger.info(f"{'=' * 50}")
    logger.info(f"")

    if not config.dry_run:
        logger.warning("LIVE TRADING — REAL MONEY AT RISK")

    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY"),
        api_secret=os.getenv("BINANCE_API_SECRET"),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        config=config,
    )

    # Graceful shutdown
    loop = asyncio.get_event_loop()
    _shutdown_triggered = False

    def signal_handler(signum, frame):
        nonlocal _shutdown_triggered
        if _shutdown_triggered:
            return  # Avoid double-shutdown
        _shutdown_triggered = True
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(bot.stop()))

    signal.signal(signal.SIGINT, signal_handler)
    try:
        signal.signal(signal.SIGTERM, signal_handler)
    except (OSError, AttributeError):
        pass  # SIGTERM not available on Windows

    try:
        await bot.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
    finally:
        if not _shutdown_triggered:
            await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
