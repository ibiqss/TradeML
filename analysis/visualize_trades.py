"""
Backtest Trade Visualizer - PNG Version
Seçilen preset'in trade'lerini grafik üzerinde gösterir.
"""

import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import argparse
import os
import sys

def load_trades(preset_name):
    """CSV'den trade'leri yükle"""
    csv_path = f'analysis/all_trades_{preset_name}.csv'
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found!")
        print("Available presets:")
        for f in os.listdir('analysis'):
            if f.startswith('all_trades_'):
                preset = f.replace('all_trades_', '').replace('.csv', '')
                print(f"  - {preset}")
        return None
    
    df = pd.read_csv(csv_path)
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df['exit_time'] = pd.to_datetime(df['exit_time'])
    return df

def load_price_data():
    """Fiyat verisini yükle"""
    paths = [
        'data/historical/SOLUSDT_15m.csv',
        'C:/Users/ibiş/Desktop/TradeBOTU/data/historical/SOLUSDT_15m.csv',
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            return df
    return None

def create_chart(trades_df, price_df, preset_name, start_date=None, end_date=None):
    """Chart oluştur ve PNG olarak kaydet"""
    
    # Filter by date range
    if start_date:
        price_df = price_df[price_df.index >= start_date]
        trades_df = trades_df[trades_df['entry_time'] >= start_date]
    if end_date:
        price_df = price_df[price_df.index <= end_date]
        trades_df = trades_df[trades_df['entry_time'] <= end_date]
    
    # Prepare markers
    long_entries = trades_df[trades_df['side'] == 'LONG']
    short_entries = trades_df[trades_df['side'] == 'SHORT']
    
    # Create marker series
    long_entry_prices = pd.Series(index=price_df.index, dtype=float)
    short_entry_prices = pd.Series(index=price_df.index, dtype=float)
    long_win_prices = pd.Series(index=price_df.index, dtype=float)
    long_loss_prices = pd.Series(index=price_df.index, dtype=float)
    short_win_prices = pd.Series(index=price_df.index, dtype=float)
    short_loss_prices = pd.Series(index=price_df.index, dtype=float)
    
    # Match trades to candles
    for _, trade in long_entries.iterrows():
        entry_idx = price_df.index.get_indexer([trade['entry_time']], method='nearest')[0]
        if entry_idx < len(price_df):
            long_entry_prices.iloc[entry_idx] = trade['entry_price']
        
        exit_idx = price_df.index.get_indexer([trade['exit_time']], method='nearest')[0]
        if exit_idx < len(price_df):
            if trade['pnl'] > 0:
                long_win_prices.iloc[exit_idx] = trade['exit_price']
            else:
                long_loss_prices.iloc[exit_idx] = trade['exit_price']
    
    for _, trade in short_entries.iterrows():
        entry_idx = price_df.index.get_indexer([trade['entry_time']], method='nearest')[0]
        if entry_idx < len(price_df):
            short_entry_prices.iloc[entry_idx] = trade['entry_price']
        
        exit_idx = price_df.index.get_indexer([trade['exit_time']], method='nearest')[0]
        if exit_idx < len(price_df):
            if trade['pnl'] > 0:
                short_win_prices.iloc[exit_idx] = trade['exit_price']
            else:
                short_loss_prices.iloc[exit_idx] = trade['exit_price']
    
    # Create addplots
    ap = []
    
    if long_entry_prices.notna().any():
        ap.append(mpf.make_addplot(long_entry_prices, type='scatter', marker='^', markersize=80, color='lime'))
    if short_entry_prices.notna().any():
        ap.append(mpf.make_addplot(short_entry_prices, type='scatter', marker='v', markersize=80, color='red'))
    if long_win_prices.notna().any():
        ap.append(mpf.make_addplot(long_win_prices, type='scatter', marker='o', markersize=50, color='green'))
    if long_loss_prices.notna().any():
        ap.append(mpf.make_addplot(long_loss_prices, type='scatter', marker='x', markersize=60, color='orange'))
    if short_win_prices.notna().any():
        ap.append(mpf.make_addplot(short_win_prices, type='scatter', marker='o', markersize=50, color='darkred'))
    if short_loss_prices.notna().any():
        ap.append(mpf.make_addplot(short_loss_prices, type='scatter', marker='x', markersize=60, color='pink'))
    
    # Stats
    total_pnl = trades_df['pnl'].sum()
    wins = len(trades_df[trades_df['pnl'] > 0])
    total = len(trades_df)
    wr = wins / total * 100 if total > 0 else 0
    
    # Chart style
    mc = mpf.make_marketcolors(up='green', down='red', edge='inherit', wick='inherit', volume='in')
    style = mpf.make_mpf_style(marketcolors=mc, base_mpf_style='nightclouds')
    
    # Create chart
    output_file = f'analysis/chart_{preset_name}.png'
    
    fig, axes = mpf.plot(
        price_df,
        type='candle',
        style=style,
        title=f'{preset_name} | {total} trades | WR: {wr:.1f}% | PnL: ${total_pnl:,.0f}',
        volume=True,
        addplot=ap if ap else None,
        figsize=(20, 10),
        returnfig=True,
        savefig=output_file
    )
    
    plt.close(fig)
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Backtest Trade Visualizer (PNG)')
    parser.add_argument('preset', nargs='?', default='J2_entry_optimize',
                        help='Preset name (e.g., J2_entry_optimize)')
    parser.add_argument('--start', type=str, default=None, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--days', type=int, default=7, help='Last N days (default: 7)')
    args = parser.parse_args()
    
    print(f"Loading trades for: {args.preset}")
    trades_df = load_trades(args.preset)
    if trades_df is None:
        return
    
    print(f"Loaded {len(trades_df)} trades")
    
    price_df = load_price_data()
    if price_df is None:
        print("ERROR: Price data not found!")
        return
    
    # Handle date filtering
    start_date = args.start
    end_date = args.end
    
    if args.days and not args.start:
        end_date = price_df.index.max()
        start_date = end_date - pd.Timedelta(days=args.days)
    
    print(f"Date range: {start_date} -> {end_date}")
    print(f"Creating chart...")
    
    output = create_chart(trades_df, price_df, args.preset, start_date, end_date)
    print(f"✅ Chart saved to: {output}")
    
    # Open image
    os.startfile(output)

if __name__ == "__main__":
    main()
