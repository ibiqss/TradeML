import sys
sys.path.insert(0, '/home/opc')
sys.path.insert(0, '/home/opc/live_trading')
import json
import pandas as pd
from ml.indicator_signals import compute_combo_signals

combo = json.load(open('/home/opc/strategies/active.json'))['combo']

import ccxt
exchange = ccxt.binanceusdm({'options': {'defaultType': 'future'}})
ohlcv = exchange.fetch_ohlcv('SOL/USDT', '15m', limit=1500)
df = pd.DataFrame(ohlcv, columns=['timestamp','open','high','low','close','volume'])
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

signals = compute_combo_signals(df, combo)

# Son sinyal ne zaman?
signal_mask = signals.isin(['LONG', 'SHORT'])
if signal_mask.any():
    last_sig_idx = signal_mask[signal_mask].index[-1]
    print(f'Son sinyal: {df["timestamp"].iloc[last_sig_idx]} -> {signals.iloc[last_sig_idx]}')
    print(f'Son sinyalden beri kac mum gecti: {len(df) - last_sig_idx - 1}')
else:
    print('Hic sinyal yok!')

# Bot donemindeki sinyaller
bot_start = pd.Timestamp('2026-03-01 22:02:00')
start_idx = df[df['timestamp'] >= bot_start].index[0] if len(df[df['timestamp'] >= bot_start]) > 0 else None
if start_idx:
    print(f'\nBot basladi: {df["timestamp"].iloc[start_idx]}')
    print(f'Bot doneminde {len(df) - start_idx} mum islendi')

# Son 100 mum sinyal dagiliMI
sig_last100 = signals.tail(100)
print(f'\nSon 100 mum sinyal: LONG={(sig_last100=="LONG").sum()}, SHORT={(sig_last100=="SHORT").sum()}, nan={sig_last100.isna().sum()}')

# Sinyal olan son 10 mum
sigs_found = [(df['timestamp'].iloc[i], signals.iloc[i]) for i in range(len(df)) if signals.iloc[i] in ('LONG', 'SHORT')]
print(f'\nTum sinyaller ({len(sigs_found)} adet), son 10 tanesi:')
for ts, s in sigs_found[-10:]:
    print(f'  {ts} -> {s}')
