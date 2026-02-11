"""Loss Analysis Script - GENETIC_V2 Backtest"""
import pandas as pd

df = pd.read_csv('analysis/all_trades_GENETIC_V2 (150gen\u00d7100pop).csv')
losses = df[df['pnl'] < 0].copy()

print('=' * 60)
print('LOSS ANALYSIS - GENETIC_V2 (31 losing trades)')
print('=' * 60)

# 1. By exit reason
print('\n1. LOSSES BY EXIT REASON:')
for reason, grp in losses.groupby('reason'):
    total = grp['pnl'].sum()
    avg = grp['pnl'].mean()
    worst = grp['pnl'].min()
    print(f'   {reason}: {len(grp)} trades | Total: ${total:.2f} | Avg: ${avg:.2f} | Worst: ${worst:.2f}')

# 2. By side
print('\n2. LOSSES BY SIDE:')
for side, grp in losses.groupby('side'):
    total = grp['pnl'].sum()
    avg = grp['pnl'].mean()
    print(f'   {side}: {len(grp)} trades | Total: ${total:.2f} | Avg: ${avg:.2f}')

# 3. Duration
losses['entry_time'] = pd.to_datetime(losses['entry_time'])
losses['exit_time'] = pd.to_datetime(losses['exit_time'])
losses['duration_min'] = (losses['exit_time'] - losses['entry_time']).dt.total_seconds() / 60
print(f'\n3. LOSS DURATION:')
print(f'   Avg: {losses["duration_min"].mean():.0f} min | Shortest: {losses["duration_min"].min():.0f} min | Longest: {losses["duration_min"].max():.0f} min')

# 4. Hour analysis (UTC)
losses['hour'] = losses['entry_time'].dt.hour
print('\n4. LOSSES BY HOUR (UTC):')
by_hour = losses.groupby('hour')['pnl'].agg(['count', 'sum'])
for hour, row in by_hour.iterrows():
    bar = '#' * int(row['count'])
    print(f'   {hour:02d}:00  {bar} {int(row["count"])} trades (${row["sum"]:.0f})')

# 5. Consecutive loss clusters
print('\n5. CONSECUTIVE LOSS CLUSTERS:')
streak = 0
clusters = []
current_cluster = []
for i, row in df.iterrows():
    if row['pnl'] < 0:
        streak += 1
        current_cluster.append(row)
    else:
        if streak >= 2:
            total_loss = sum(r['pnl'] for _, r in pd.DataFrame(current_cluster).iterrows())
            clusters.append((streak, total_loss, current_cluster[0]['entry_time']))
        streak = 0
        current_cluster = []

for s, loss, entry in sorted(clusters, key=lambda x: x[1])[:5]:
    print(f'   {s}x streak at {entry} | Combined: ${loss:.2f}')

# 6. Top 5 worst
print('\n6. TOP 5 WORST TRADES:')
worst5 = losses.nsmallest(5, 'pnl')
for _, t in worst5.iterrows():
    move = abs(t.exit_price - t.entry_price) / t.entry_price * 100
    dur = int(t.duration_min)
    print(f'   ${t.pnl:.2f} ({t.pnl_pct}) | {t.side} {t.entry_time.strftime("%m/%d %H:%M")} | {move:.2f}% against in {dur}min | {t.reason}')

# 7. Recovery after loss
print('\n7. RECOVERY AFTER LOSS:')
recovered = 0
for i in range(len(df) - 1):
    if df.iloc[i]['pnl'] < 0 and df.iloc[i + 1]['pnl'] > 0:
        recovered += 1
total_losses = len(losses)
print(f'   {recovered}/{total_losses} ({recovered/total_losses*100:.0f}%) -> next trade was a WIN')

# 8. STALE analysis
stale_losses = losses[losses['reason'] == 'STALE'].copy()
stale_losses['move_against_pct'] = stale_losses.apply(
    lambda t: (-(t.exit_price - t.entry_price) / t.entry_price * 100) if t.side == 'SHORT'
    else ((t.entry_price - t.exit_price) / t.entry_price * 100), axis=1
)
print(f'\n8. STALE LOSSES DETAIL (30/31 losses are STALE!):')
print(f'   Avg move against: {stale_losses["move_against_pct"].mean():.3f}%')
print(f'   Max move against: {stale_losses["move_against_pct"].max():.3f}%')
small_moves = stale_losses[stale_losses['move_against_pct'] < 0.5]
print(f'   Close calls (<0.5% move): {len(small_moves)}/{len(stale_losses)} trades')

# 9. Summary & Recommendations
print('\n' + '=' * 60)
print('CONCLUSIONS & RECOMMENDATIONS')
print('=' * 60)
sl_count = len(losses[losses['reason'] == 'SL'])
stale_count = len(stale_losses)
print(f'''
   [1] 30/31 losses are STALE exits (time-based, not SL)
       -> Only 1 SL hit! Strategy is good at avoiding big losses
       -> STALE exits happen when price doesn't move enough in time

   [2] 26/31 losses are SHORT side
       -> LONG entries lose less ($-27.94 total vs SHORT $-1201.77)
       -> SHORT entries in choppy/ranging markets create most losses

   [3] Avg losing duration: {losses["duration_min"].mean():.0f} min
       -> Losses close quickly, not holding losers too long

   [4] Close calls: {len(small_moves)} trades lost with <0.5% move against
       -> These nearly broke even, slight spread or timing issue

   [5] Recovery rate: {recovered}/{total_losses} ({recovered/total_losses*100:.0f}%)
       -> Strategy recovers well after losses
''')
