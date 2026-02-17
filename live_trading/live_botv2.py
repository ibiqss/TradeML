# -*- coding: utf-8 -*-
"""
PRODUCTION LIVE TRADING BOT v5.0 (GENETIC_V2 + Production Hardening)
====================================================================
15M WAE + T3 + EMA scalping strategy for Binance Futures

Entry point only — all logic lives in core/ package.

Usage:
    python live_botv2.py           # Dry-run mode (default, safe)
    python live_botv2.py --live    # REAL trading
    python live_botv2.py --risk 0.001 --leverage 5
"""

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

    parser = argparse.ArgumentParser(description="Live Trading Bot v5.0")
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
        help="Strategy mode (t3_wae_ema | ml_rules)",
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
    parser.add_argument(
        "--auto-discovery",
        action="store_true",
        help="Enable automatic ML strategy discovery",
    )
    parser.add_argument(
        "--no-auto-discovery",
        action="store_true",
        help="Disable automatic ML strategy discovery",
    )
    parser.add_argument(
        "--discovery-interval-min",
        type=int,
        default=None,
        help="Auto-discovery interval in minutes",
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
    if args.auto_discovery:
        config.auto_strategy_discovery = True
    if args.no_auto_discovery:
        config.auto_strategy_discovery = False
    if args.discovery_interval_min is not None:
        config.discovery_interval_minutes = max(5, int(args.discovery_interval_min))

    mode_str = "LIVE" if not config.dry_run else "DRY-RUN"
    logger.info(f"")
    logger.info(f"{'=' * 50}")
    logger.info(
        f"  BOT v5.0 | {mode_str} | Leverage: {config.leverage}x | Risk: {config.risk_per_trade * 100:.2f}%"
    )
    logger.info(
        f"  Strategy: {config.strategy_mode} | ML Shadow: {'ON' if config.ml_shadow_mode else 'OFF'}"
    )
    logger.info(
        f"  Auto Discovery: {'ON' if config.auto_strategy_discovery else 'OFF'} "
        f"({config.discovery_interval_minutes}m)"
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
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        asyncio.create_task(bot.stop())

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    try:
        await bot.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
        await bot.stop()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
