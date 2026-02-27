# -*- coding: utf-8 -*-
"""
Historical Data Updater — Multi-Symbol, Multi-Timeframe
========================================================
Binance Futures'tan OHLCV + taker_buy_volume verilerini çeker.
taker_buy_volume sayesinde gerçek CVD hesaplanabilir.

Usage:
    python data/update_historical.py                      # SOL+BTC+ETH 15m (default)
    python data/update_historical.py --symbol SOL
    python data/update_historical.py --timeframe 1m       # 1m data
    python data/update_historical.py --days 180
"""

import ccxt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import logging
import argparse
import time

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

SYMBOLS = {
    'SOL': 'SOL/USDT',
    'BTC': 'BTC/USDT',
    'ETH': 'ETH/USDT',
}

# Binance Futures klines response column indices:
# [0] open_time, [1] open, [2] high, [3] low, [4] close, [5] volume,
# [6] close_time, [7] quote_volume, [8] num_trades,
# [9] taker_buy_base_volume,  ← real buy volume!
# [10] taker_buy_quote_volume, [11] ignore
KLINES_COLUMNS = [
    "timestamp", "open", "high", "low", "close", "volume",
    "_close_time", "_quote_vol", "_num_trades",
    "taker_buy_volume",   # ← gerçek alıcı hacmi
    "_taker_buy_quote_vol", "_ignore",
]


def update_symbol(symbol_key: str, days: int = 700, timeframe: str = '15m') -> pd.DataFrame | None:
    """
    Belirtilen sembolün OHLCV + taker_buy_volume verilerini Binance Futures'tan çeker.

    Args:
        symbol_key: 'SOL', 'BTC' veya 'ETH'
        days: Kaç günlük veri (default: 360)
        timeframe: '15m' veya '1m' (default: '15m')
    """
    ccxt_symbol = SYMBOLS.get(symbol_key.upper())
    if not ccxt_symbol:
        logger.error(f"❌ Bilinmeyen sembol: {symbol_key}. Desteklenen: {list(SYMBOLS.keys())}")
        return None

    # Binance Futures bağlantısı (raw API erişimi için)
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'}
    })

    output_path = Path(__file__).parent / "historical"
    output_path.mkdir(parents=True, exist_ok=True)

    since_ms = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)

    # Binance symbol format: SOL/USDT → SOLUSDT
    binance_symbol = ccxt_symbol.replace("/", "")

    logger.info(f"📡 {symbol_key}USDT {timeframe} verileri çekiliyor ({days} gün) — taker_buy_volume dahil...")

    all_candles = []
    current_since = since_ms

    while True:
        try:
            # Binance raw klines endpoint — taker_buy_volume için zorunlu
            raw = exchange.fapiPublicGetKlines({
                'symbol': binance_symbol,
                'interval': timeframe,
                'startTime': current_since,
                'limit': 1000,
            })

            if not raw:
                break

            all_candles.extend(raw)
            last_open_time = int(raw[-1][0])
            current_since = last_open_time + 1

            if len(raw) < 1000:
                break

            if len(all_candles) % 10000 < 1000:
                logger.info(f"  ✓ {len(all_candles):,} mum çekildi...")

            time.sleep(0.1)  # rate limit

        except Exception as e:
            logger.error(f"❌ API hatası: {e}")
            break

    if not all_candles:
        logger.error(f"❌ {symbol_key} verisi çekilemedi!")
        return None

    # DataFrame oluştur — 12 kolon (taker_buy_volume [9] dahil)
    df = pd.DataFrame(all_candles, columns=KLINES_COLUMNS)
    df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')

    # Gereksiz kolonları bırak, sadece kullanacaklarımızı al
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'taker_buy_volume']].copy()

    # Sayısal tip dönüşümleri
    for col in ['open', 'high', 'low', 'close', 'volume', 'taker_buy_volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    # Kaydet
    filename = f"{symbol_key.upper()}USDT_{timeframe}.csv"
    filepath = output_path / filename
    df.to_csv(filepath, index=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"✅ {symbol_key}USDT {timeframe} verileri güncellendi!")
    logger.info(f"   Dosya: {filepath}")
    logger.info(f"   Mum sayısı: {len(df):,}")
    logger.info(f"   Kolonlar: {df.columns.tolist()}")
    logger.info(f"   Başlangıç: {df['timestamp'].iloc[0]}")
    logger.info(f"   Bitiş: {df['timestamp'].iloc[-1]}")
    logger.info(f"   Fiyat: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    logger.info(f"   taker_buy_volume NaN: {df['taker_buy_volume'].isna().sum()}")
    logger.info(f"{'='*60}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Historical Data Updater (OHLCV + taker_buy_volume)')
    parser.add_argument('--symbol', type=str, default='ALL',
                        help='Symbol to update: SOL, BTC, ETH or ALL (default)')
    parser.add_argument('--days', type=int, default=700,
                        help='Days of historical data (default: 360)')
    parser.add_argument('--timeframe', type=str, default='15m',
                        help='Timeframe: 15m or 1m (default: 15m)')
    args = parser.parse_args()

    if args.symbol.upper() == 'ALL':
        for sym in SYMBOLS:
            update_symbol(sym, days=args.days, timeframe=args.timeframe)
    else:
        update_symbol(args.symbol, days=args.days, timeframe=args.timeframe)
