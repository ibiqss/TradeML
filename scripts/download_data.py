"""
Download Binance Data Script

Quick script to download historical data from Binance.
Run: python scripts/download_data.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed.binance_fetcher import BinanceDataFetcher


def main():
    """Download BTCUSDT and ETHUSDT historical data."""
    
    print("=" * 50)
    print("  Binance Historical Data Downloader")
    print("=" * 50)
    
    # Initialize fetcher (no API key needed for public data)
    fetcher = BinanceDataFetcher()
    
    if not fetcher.connect():
        print("\nFailed to connect to Binance API")
        print("Make sure you have internet connection and python-binance installed:")
        print("  pip install python-binance")
        return
    
    # Symbols to download
    symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT']
    
    # Timeframes to download
    timeframes = ['1h', '4h', '1d']
    
    # Start date
    start_date = '2024-01-01'
    
    # Output directory
    output_dir = 'data/historical'
    
    print(f"\nSymbols: {', '.join(symbols)}")
    print(f"Timeframes: {', '.join(timeframes)}")
    print(f"Start Date: {start_date}")
    print(f"Output: {output_dir}/")
    print("-" * 50)
    
    for timeframe in timeframes:
        for symbol in symbols:
            print(f"\n📊 Downloading {symbol} ({timeframe})...")
            
            try:
                bars = fetcher.fetch_all_historical(
                    symbol=symbol,
                    interval=timeframe,
                    start_date=start_date,
                )
                
                if bars:
                    filepath = f"{output_dir}/{symbol}_{timeframe}.csv"
                    fetcher.save_to_csv(bars, filepath)
                    
            except Exception as e:
                print(f"✗ Error: {e}")
            
            # Rate limiting
            import time
            time.sleep(0.3)
    
    print("\n" + "=" * 50)
    print("  Download Complete!")
    print("=" * 50)
    
    # Show current prices
    print("\n💰 Current Prices:")
    for symbol in symbols:
        try:
            price = fetcher.get_current_price(symbol)
            print(f"   {symbol}: ${price:,.2f}")
        except:
            pass


if __name__ == '__main__':
    main()
