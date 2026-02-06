# -*- coding: utf-8 -*-
"""
TradeBOTU - WAE+T3+ADX Live Trading Bot
Strategy: I_data_driven (backtest: +670% PnL, 69.9% WR, PF 1.98)

Usage:
    python start_bot.py              # Live mode
    python start_bot.py --demo       # Demo mode (no real trades)
"""

import asyncio
import sys
import os
from pathlib import Path

# Fix Windows console encoding
if sys.platform == 'win32':
    os.system('chcp 65001 > nul 2>&1')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()


def print_banner(live_mode: bool):
    mode = "LIVE TRADING" if live_mode else "DEMO MODE"
    color_start = "\033[91m" if live_mode else "\033[92m"
    color_end = "\033[0m"
    print(f"""
{color_start}
 ╔══════════════════════════════════════════════════════╗
 ║          TradeBOTU v4.0 - WAE Strategy              ║
 ║                                                      ║
 ║   Mode: {mode:<42} ║
 ║   Pair: SOL/USDT | TF: 15m | Leverage: 10x         ║
 ║   Strategy: I_data_driven (WAE+T3+ADX+Vol+ATR)     ║
 ║   Risk: 8% per trade | DD limit: 10%               ║
 ╚══════════════════════════════════════════════════════╝
{color_end}""")


async def run_bot():
    from live_trading.live_botv2 import LiveTradingBot

    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")

    if not api_key or not api_secret:
        print("HATA: BINANCE_API_KEY ve BINANCE_API_SECRET .env dosyasinda tanimlanmali!")
        sys.exit(1)

    bot = LiveTradingBot(
        api_key=api_key,
        api_secret=api_secret,
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
    )

    try:
        await bot.start()
    except KeyboardInterrupt:
        print("\n[STOP] Bot durduruluyor...")


if __name__ == "__main__":
    live_mode = "--demo" not in sys.argv
    print_banner(live_mode)

    if live_mode:
        print("  DIKKAT: LIVE MODE - Gercek para kullanilacak!")
        confirm = input("  Devam etmek icin 'EVET' yazin: ")
        if confirm != "EVET":
            print("  Iptal edildi.")
            sys.exit(0)
    else:
        print("  Demo mode - Gercek islem yapilmaz")

    print("\n  Durdurmak icin Ctrl+C basin\n")
    print("=" * 56)

    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        print("\n  Bot kullanici tarafindan durduruldu")
    except Exception as e:
        print(f"\n  HATA: {e}")
        import traceback
        traceback.print_exc()
