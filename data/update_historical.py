# -*- coding: utf-8 -*-
"""
Historical Data Updater — Multi-Symbol, Multi-Timeframe
========================================================
Binance Futures'tan OHLCV verilerini çeker.

Usage:
    python data/update_historical.py                      # SOL+BTC 15m (default)
    python data/update_historical.py --symbol SOL
    python data/update_historical.py --timeframe 1m       # 1m data for intra-bar resolution
    python data/update_historical.py --days 180
"""

import ccxt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

SYMBOLS = {
    'SOL': 'SOL/USDT',
    'BTC': 'BTC/USDT',
    'ETH': 'ETH/USDT',
}


def update_symbol(symbol_key: str, days: int = 360, timeframe: str = '15m') -> pd.DataFrame | None:
    """
    Belirtilen sembolün verilerini Binance Futures'tan çeker.
    
    Args:
        symbol_key: 'SOL' veya 'BTC'
        days: Kaç günlük veri çekilecek (default: 360)
        timeframe: '15m' veya '1m' (default: '15m')
    """
    ccxt_symbol = SYMBOLS.get(symbol_key.upper())
    if not ccxt_symbol:
        logger.error(f"❌ Bilinmeyen sembol: {symbol_key}. Desteklenen: {list(SYMBOLS.keys())}")
        return None
    
    # Binance Futures bağlantısı
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'}
    })
    
    output_path = Path(__file__).parent / "historical"
    output_path.mkdir(parents=True, exist_ok=True)
    
    since = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    
    logger.info(f"📡 {symbol_key}USDT {timeframe} verileri çekiliyor ({days} gün)...")
    
    all_candles = []
    current_since = since
    
    while True:
        try:
            candles = exchange.fetch_ohlcv(
                ccxt_symbol,
                timeframe=timeframe,
                since=current_since,
                limit=1000
            )
            
            if not candles:
                break
            
            all_candles.extend(candles)
            current_since = candles[-1][0] + 1
            
            if len(candles) < 1000:
                break
                
            if len(all_candles) % 10000 < 1000:
                logger.info(f"  ✓ {len(all_candles):,} mum çekildi...")
            
        except Exception as e:
            logger.error(f"❌ API hatası: {e}")
            break
    
    if not all_candles:
        logger.error(f"❌ {symbol_key} verisi çekilemedi!")
        return None
    
    # DataFrame oluştur
    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    
    # Kaydet
    filename = f"{symbol_key.upper()}USDT_{timeframe}.csv"
    filepath = output_path / filename
    df.to_csv(filepath, index=False)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"✅ {symbol_key}USDT {timeframe} verileri güncellendi!")
    logger.info(f"   Dosya: {filepath}")
    logger.info(f"   Mum sayısı: {len(df):,}")
    logger.info(f"   Başlangıç: {df['timestamp'].iloc[0]}")
    logger.info(f"   Bitiş: {df['timestamp'].iloc[-1]}")
    logger.info(f"   Fiyat: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    logger.info(f"{'='*60}")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Historical Data Updater')
    parser.add_argument('--symbol', type=str, default='ALL',
                        help='Symbol to update: SOL, BTC, or ALL (default)')
    parser.add_argument('--days', type=int, default=360,
                        help='Days of historical data (default: 360)')
    parser.add_argument('--timeframe', type=str, default='15m',
                        help='Timeframe: 15m or 1m (default: 15m)')
    args = parser.parse_args()
    
    if args.symbol.upper() == 'ALL':
        for sym in SYMBOLS:
            update_symbol(sym, days=args.days, timeframe=args.timeframe)
    else:
        update_symbol(args.symbol, days=args.days, timeframe=args.timeframe)
