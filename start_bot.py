"""
Quick Start Script for Live Trading Bot

Run this to start the bot easily.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from live_trading.live_bot import main

if __name__ == "__main__":
    print("🤖 Starting TradeML Live Trading Bot...")
    print("Press Ctrl+C to stop")
    print()
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n✅ Bot stopped by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
