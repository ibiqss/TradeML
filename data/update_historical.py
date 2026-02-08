# -*- coding: utf-8 -*-
"""
SOLUSDT 15m Historical Data Updater
====================================
Binance Futures'tan sadece SOLUSDT 15m verilerini çeker.

Usage:
    python data/update_historical.py
"""

import ccxt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def update_solusdt_15m(days: int = 360):
    """
    SOLUSDT 15m verilerini Binance Futures'tan çeker.
    
    Args:
        days: Kaç günlük veri çekilecek (default: 360)
    """
    
    # Binance Futures bağlantısı
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'}
    })
    
    output_path = Path(__file__).parent / "historical"
    output_path.mkdir(parents=True, exist_ok=True)
    
    since = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    
    logger.info(f"📡 SOLUSDT 15m verileri çekiliyor ({days} gün)...")
    
    all_candles = []
    current_since = since
    
    while True:
        try:
            candles = exchange.fetch_ohlcv(
                'SOL/USDT',
                timeframe='15m',
                since=current_since,
                limit=1000
            )
            
            if not candles:
                break
            
            all_candles.extend(candles)
            current_since = candles[-1][0] + 1
            
            if len(candles) < 1000:
                break
                
            logger.info(f"  ✓ {len(all_candles)} mum çekildi...")
            
        except Exception as e:
            logger.error(f"❌ API hatası: {e}")
            break
    
    if not all_candles:
        logger.error("❌ Veri çekilemedi!")
        return None
    
    # DataFrame oluştur
    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    
    # Kaydet
    filepath = output_path / "SOLUSDT_15m.csv"
    df.to_csv(filepath, index=False)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"✅ SOLUSDT 15m verileri güncellendi!")
    logger.info(f"   Dosya: {filepath}")
    logger.info(f"   Mum sayısı: {len(df):,}")
    logger.info(f"   Başlangıç: {df['timestamp'].iloc[0]}")
    logger.info(f"   Bitiş: {df['timestamp'].iloc[-1]}")
    logger.info(f"{'='*60}")
    
    return df


if __name__ == "__main__":
    update_solusdt_15m(days=360)
