"""
TradingView Lightweight Charts - Trade Visualizer
Uses actual TradingView charting library for professional look.
"""

import pandas as pd
import json
import argparse
import os

def load_trades(preset_name):
    """Load trades from CSV"""
    csv_path = f'analysis/all_trades_{preset_name}.csv'
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found!")
        return None
    
    df = pd.read_csv(csv_path)
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df['exit_time'] = pd.to_datetime(df['exit_time'])
    return df

def load_price_data():
    """Load price data from CSV"""
    paths = [
        'data/historical/SOLUSDT_15m.csv',
        'C:/Users/ibiş/Desktop/TradeBOTU/data/historical/SOLUSDT_15m.csv',
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
    return None

def calc_t3(series, period=8, vfactor=0.7):
    """Tillson T3"""
    def ema(s, p):
        return s.ewm(span=p, adjust=False).mean()
    e1 = ema(series, period)
    e2 = ema(e1, period)
    e3 = ema(e2, period)
    e4 = ema(e3, period)
    e5 = ema(e4, period)
    e6 = ema(e5, period)
    c1 = -vfactor ** 3
    c2 = 3 * vfactor ** 2 + 3 * vfactor ** 3
    c3 = -6 * vfactor ** 2 - 3 * vfactor - 3 * vfactor ** 3
    c4 = 1 + 3 * vfactor + vfactor ** 3 + 3 * vfactor ** 2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3

def generate_html(price_df, trades_df, preset_name):
    """Generate HTML with TradingView Lightweight Charts"""
    
    # Filter to trade range
    if trades_df is not None and not trades_df.empty:
        start_dt = trades_df['entry_time'].min() - pd.Timedelta(days=2)
        end_dt = trades_df['exit_time'].max() + pd.Timedelta(days=1)
        price_df = price_df[(price_df['timestamp'] >= start_dt) & (price_df['timestamp'] <= end_dt)].copy()
    
    # Calculate T3
    t3 = calc_t3(price_df['close'])
    
    # Convert to TradingView format (Unix timestamp in seconds)
    candles = []
    for _, row in price_df.iterrows():
        candles.append({
            "time": int(row['timestamp'].timestamp()),
            "open": round(row['open'], 4),
            "high": round(row['high'], 4),
            "low": round(row['low'], 4),
            "close": round(row['close'], 4)
        })
    
    volumes = []
    for _, row in price_df.iterrows():
        color = '#26a69a80' if row['close'] >= row['open'] else '#ef535080'
        volumes.append({
            "time": int(row['timestamp'].timestamp()),
            "value": row['volume'],
            "color": color
        })
    
    t3_data = []
    for i, (ts, val) in enumerate(zip(price_df['timestamp'], t3)):
        if pd.notna(val):
            t3_data.append({
                "time": int(ts.timestamp()),
                "value": round(val, 4)
            })
    
    # Trade markers
    markers = []
    if trades_df is not None:
        for _, trade in trades_df.iterrows():
            # Entry marker
            entry_time = int(trade['entry_time'].timestamp())
            is_long = trade['side'] == 'LONG'
            markers.append({
                "time": entry_time,
                "position": "belowBar" if is_long else "aboveBar",
                "color": "#00e676" if is_long else "#ff5252",
                "shape": "arrowUp" if is_long else "arrowDown",
                "text": f"{trade['side']} Entry"
            })
            
            # Exit marker
            exit_time = int(trade['exit_time'].timestamp())
            is_win = trade['pnl'] > 0
            pnl_pct = trade['pnl_pct'].replace('%', '') if isinstance(trade['pnl_pct'], str) else trade['pnl_pct']
            markers.append({
                "time": exit_time,
                "position": "aboveBar" if is_long else "belowBar",
                "color": "#00e676" if is_win else "#ff5252",
                "shape": "circle",
                "text": f"{'✅' if is_win else '❌'} {pnl_pct}%"
            })
    
    # Stats
    total_trades = len(trades_df) if trades_df is not None else 0
    wins = len(trades_df[trades_df['pnl'] > 0]) if trades_df is not None else 0
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    total_pnl = trades_df['pnl'].sum() if trades_df is not None else 0
    
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>{preset_name} - TradingView Chart</title>
    <meta charset="UTF-8">
    <script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            background: #131722; 
            color: #d1d4dc; 
            font-family: -apple-system, BlinkMacSystemFont, 'Trebuchet MS', sans-serif;
        }}
        .header {{
            padding: 15px 20px;
            background: #1e222d;
            border-bottom: 1px solid #2a2e39;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .title {{ font-size: 18px; font-weight: 600; }}
        .stats {{
            display: flex;
            gap: 25px;
        }}
        .stat {{
            text-align: center;
        }}
        .stat-value {{
            font-size: 20px;
            font-weight: 700;
        }}
        .stat-label {{
            font-size: 11px;
            color: #787b86;
            text-transform: uppercase;
        }}
        .win {{ color: #26a69a; }}
        .loss {{ color: #ef5350; }}
        #chart-container {{
            width: 100%;
            height: calc(100vh - 70px);
        }}
        .legend {{
            position: absolute;
            top: 85px;
            left: 20px;
            background: #1e222d99;
            padding: 10px 15px;
            border-radius: 4px;
            font-size: 12px;
            z-index: 100;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 4px 0;
        }}
        .legend-color {{
            width: 12px;
            height: 12px;
            border-radius: 2px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <div class="title">📊 {preset_name} | SOL/USDT 15m</div>
        <div class="stats">
            <div class="stat">
                <div class="stat-value">{total_trades}</div>
                <div class="stat-label">Trades</div>
            </div>
            <div class="stat">
                <div class="stat-value {'win' if win_rate >= 50 else 'loss'}">{win_rate:.1f}%</div>
                <div class="stat-label">Win Rate</div>
            </div>
            <div class="stat">
                <div class="stat-value {'win' if total_pnl >= 0 else 'loss'}">${total_pnl:,.0f}</div>
                <div class="stat-label">Total P&L</div>
            </div>
        </div>
    </div>
    
    <div class="legend">
        <div class="legend-item"><div class="legend-color" style="background:#2962ff"></div> T3 (8)</div>
        <div class="legend-item"><div class="legend-color" style="background:#00e676"></div> LONG Entry / Win</div>
        <div class="legend-item"><div class="legend-color" style="background:#ff5252"></div> SHORT Entry / Loss</div>
    </div>
    
    <div id="chart-container"></div>
    
    <script>
        const container = document.getElementById('chart-container');
        
        const chart = LightweightCharts.createChart(container, {{
            layout: {{
                background: {{ type: 'solid', color: '#131722' }},
                textColor: '#d1d4dc',
            }},
            grid: {{
                vertLines: {{ color: '#1e222d' }},
                horzLines: {{ color: '#1e222d' }},
            }},
            crosshair: {{
                mode: LightweightCharts.CrosshairMode.Normal,
            }},
            rightPriceScale: {{
                borderColor: '#2a2e39',
            }},
            timeScale: {{
                borderColor: '#2a2e39',
                timeVisible: true,
                secondsVisible: false,
            }},
        }});
        
        // Candlestick series
        const candleSeries = chart.addCandlestickSeries({{
            upColor: '#26a69a',
            downColor: '#ef5350',
            borderUpColor: '#26a69a',
            borderDownColor: '#ef5350',
            wickUpColor: '#26a69a',
            wickDownColor: '#ef5350',
        }});
        
        candleSeries.setData({json.dumps(candles)});
        
        // T3 line
        const t3Series = chart.addLineSeries({{
            color: '#2962ff',
            lineWidth: 2,
            priceLineVisible: false,
            lastValueVisible: false,
        }});
        
        t3Series.setData({json.dumps(t3_data)});
        
        // Volume
        const volumeSeries = chart.addHistogramSeries({{
            priceFormat: {{ type: 'volume' }},
            priceScaleId: '',
            scaleMargins: {{
                top: 0.85,
                bottom: 0,
            }},
        }});
        
        volumeSeries.setData({json.dumps(volumes)});
        
        // Trade markers
        candleSeries.setMarkers({json.dumps(markers)});
        
        // Fit content
        chart.timeScale().fitContent();
        
        // Resize handler
        window.addEventListener('resize', () => {{
            chart.applyOptions({{ width: container.clientWidth, height: container.clientHeight }});
        }});
    </script>
</body>
</html>'''
    
    return html

def main():
    parser = argparse.ArgumentParser(description='TradingView Lightweight Charts Visualizer')
    parser.add_argument('preset', nargs='?', default='J2_entry_optimizenin_optimizesi')
    args = parser.parse_args()
    
    print(f"🔍 Loading trades: {args.preset}")
    trades_df = load_trades(args.preset)
    
    print("📥 Loading price data...")
    price_df = load_price_data()
    if price_df is None:
        print("❌ Price data not found!")
        return
    
    print("📊 Generating TradingView chart...")
    html = generate_html(price_df, trades_df, args.preset)
    
    output_file = f'analysis/tv_chart_{args.preset}.html'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ Chart saved: {output_file}")
    print("🌐 Opening...")
    os.startfile(output_file)

if __name__ == "__main__":
    main()
