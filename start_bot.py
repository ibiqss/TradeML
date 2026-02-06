# -*- coding: utf-8 -*-
"""
TradeML Live Trading Bot - Quick Start

Usage:
    python start_bot.py              # Demo mode (default)
    python start_bot.py --live       # Live mode (real money!)
"""

import asyncio
import sys
import os
from pathlib import Path

# Fix Windows console encoding
if sys.platform == 'win32':
    os.system('chcp 65001 > nul 2>&1')
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║           TradeML Live Trading Bot v2.0                  ║
║                                                          ║
║   Strategy: ScalpingStrategy EMA 9/21 (15m BTC)          ║
║   Risk: 1% per trade | Leverage: 5x                      ║
╚══════════════════════════════════════════════════════════╝
    """)


async def run_bot(live_mode: bool = False):
    from live_trading.live_bot import LiveTradingBot
    
    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY", ""),
        api_secret=os.getenv("BINANCE_API_SECRET", ""),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        demo_mode=not live_mode,
        initial_balance=10000.0,
    )
    
    try:
        await bot.start()
    except KeyboardInterrupt:
        print("\n[STOP] Shutting down...")
        await bot.stop()


if __name__ == "__main__":
    print_banner()
    
    # Check for --live flag
    live_mode = "--live" in sys.argv
    
    if live_mode:
        print("⚠️  LIVE MODE - Real money will be used!")
        confirm = input("Type 'YES' to confirm: ")
        if confirm != "YES":
            print("Cancelled.")
            sys.exit(0)
    else:
        print("🧪 DEMO MODE - No real money")
    
    print("\nPress Ctrl+C to stop\n")
    print("=" * 60)
    
    try:
        asyncio.run(run_bot(live_mode))
    except KeyboardInterrupt:
        print("\n✅ Bot stopped by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
