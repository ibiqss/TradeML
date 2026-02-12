# -*- coding: utf-8 -*-
"""
PRODUCTION LIVE TRADING BOT v5.0 (GENETIC_V2 + Production Hardening)
====================================================================
15M WAE + T3 + ADX Scalping Strategy for Binance Futures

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
    parser = argparse.ArgumentParser(description='Live Trading Bot v5.0')
    parser.add_argument('--live', action='store_true', help='Enable LIVE trading (real money)')
    parser.add_argument('--risk', type=float, default=None, help='Risk per trade (e.g. 0.001 = 0.1%%)')
    parser.add_argument('--leverage', type=int, default=None, help='Leverage (e.g. 5)')
    args, _ = parser.parse_known_args()

    live_mode = args.live or os.getenv('LIVE_MODE', '').lower() in ('true', '1', 'yes')
    config = BotConfig(dry_run=not live_mode)

    # CLI overrides
    if args.risk is not None:
        config = BotConfig(**{**vars(config), 'risk_per_trade': args.risk, 'dry_run': config.dry_run})
    if args.leverage is not None:
        config = BotConfig(**{**vars(config), 'leverage': args.leverage, 'dry_run': config.dry_run})

    mode_str = "LIVE" if not config.dry_run else "DRY-RUN"
    logger.info(f"")
    logger.info(f"{'='*50}")
    logger.info(f"  BOT v5.0 | {mode_str} | Leverage: {config.leverage}x | Risk: {config.risk_per_trade*100:.2f}%")
    logger.info(f"{'='*50}")
    logger.info(f"")

    if not config.dry_run:
        logger.warning("LIVE TRADING — REAL MONEY AT RISK")

    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY"),
        api_secret=os.getenv("BINANCE_API_SECRET"),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        config=config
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
