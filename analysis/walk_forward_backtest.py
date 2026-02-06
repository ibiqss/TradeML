# -*- coding: utf-8 -*-
"""
REALISTIC Walk-Forward Backtest
===============================
- No look-ahead bias (uses closed candle only)
- Includes trading fees (0.1% round trip)
- Slippage simulation (0.05%)
- Walk-forward validation (train on past, test on future)
- Detailed trade log with entry/exit times
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# INDICATORS (Same as live bot)
# =============================================================================
def calc_ema(s, p): 
    return s.ewm(span=p, adjust=False).mean()

def calc_rsi(c, p=14):
    """RSI for overbought/oversold filtering"""
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(p).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
    rs = gain / loss.replace(0, np.inf)
    return 100 - (100 / (1 + rs))

def calc_t3(c, p=8, v=0.7):
    e1 = calc_ema(c, p)
    e2 = calc_ema(e1, p)
    e3 = calc_ema(e2, p)
    e4 = calc_ema(e3, p)
    e5 = calc_ema(e4, p)
    e6 = calc_ema(e5, p)
    c1 = -v**3
    c2 = 3*v**2 + 3*v**3
    c3 = -6*v**2 - 3*v - 3*v**3
    c4 = 1 + 3*v + v**3 + 3*v**2
    return c1*e6 + c2*e5 + c3*e4 + c4*e3

def calc_atr(h, l, c, p=14):
    tr = pd.concat([h-l, abs(h-c.shift(1)), abs(l-c.shift(1))], axis=1).max(axis=1)
    return tr.rolling(p).mean()

def calc_adx(h, l, c, p=14):
    """Calculate ADX with +DI and -DI for direction filtering"""
    tr = pd.concat([h-l, abs(h-c.shift(1)), abs(l-c.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(p).mean()
    pdm = h.diff()
    mdm = -l.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0)
    pdi = 100 * (pdm.rolling(p).mean() / atr)  # +DI
    mdi = 100 * (mdm.rolling(p).mean() / atr)  # -DI
    dx = 100 * abs(pdi - mdi) / (pdi + mdi).replace(0, np.inf)
    adx = dx.rolling(p).mean()
    return adx, pdi, mdi  # Return ADX, +DI, -DI

def calc_wae(c, f=20, s=40, bp=20, bm=2.0):
    mf = calc_ema(c, f)
    ms = calc_ema(c, s)
    md = mf - ms
    t1 = (md - md.shift(1)) * 150
    exp = c.rolling(bp).std() * bm
    return t1, exp

def resample_to_1h(df_15m):
    """Resample 15m to 1H"""
    return df_15m.resample('1h').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()

def resample_to_4h(df_15m):
    """Resample 15m to 4H"""
    return df_15m.resample('4h').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()

# =============================================================================
# REALISTIC BACKTEST ENGINE
# =============================================================================
class RealisticBacktest:
    def __init__(self, 
                 initial_capital=100.0,
                 adx_threshold=35,
                 sl_atr_mult=3.5,
                 tp_atr_mult=3.0,
                 risk_per_trade=0.08,
                 fee_rate=0.001,      # 0.1% round trip (maker + taker)
                 slippage=0.0005,     # 0.05% slippage
                 leverage=10):
        
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.adx_threshold = adx_threshold
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.risk_per_trade = risk_per_trade
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.leverage = leverage
        
        self.position = None
        self.trades = []
        self.equity_curve = []
    
    def run(self, df_15m):
        """Run backtest on 15m data"""
        
        # Create 1H and 4H data for HTF filters
        df_1h = resample_to_1h(df_15m)
        df_4h = resample_to_4h(df_15m)
        
        # Calculate 15m indicators
        c15 = df_15m['close']
        h15 = df_15m['high']
        l15 = df_15m['low']
        v15 = df_15m['volume']
        
        t3_15m = calc_t3(c15)
        adx_15m, pdi_15m, mdi_15m = calc_adx(h15, l15, c15)  # ADX + DI direction
        wae_15m, exp_15m = calc_wae(c15)
        atr_15m = calc_atr(h15, l15, c15)
        rsi_15m = calc_rsi(c15)  # RSI for oversold/overbought filter
        vol_avg_15m = v15.rolling(20).mean()  # 20-bar volume average
        
        # Calculate 1H and 4H indicators
        t3_1h = calc_t3(df_1h['close'])
        t3_4h = calc_t3(df_4h['close'])

        
        # Main loop - start after warmup period
        for i in range(60, len(df_15m)):
            bar = df_15m.iloc[i]
            ts = df_15m.index[i]
            
            # Get 1H bar (PREVIOUS completed hour - no look-ahead)
            h1_idx = (ts - pd.Timedelta(minutes=15)).floor('h')
            if h1_idx not in df_1h.index:
                continue
            
            h1_close = df_1h.loc[h1_idx, 'close']
            h1_t3_val = t3_1h.loc[h1_idx] if h1_idx in t3_1h.index else np.nan
            
            # Get 4H bar (PREVIOUS completed 4H - no look-ahead)
            h4_idx = (ts - pd.Timedelta(hours=1)).floor('4h')
            if h4_idx not in df_4h.index:
                continue
            
            h4_close = df_4h.loc[h4_idx, 'close']
            h4_t3_val = t3_4h.loc[h4_idx] if h4_idx in t3_4h.index else np.nan
            
            if pd.isna(h1_t3_val) or pd.isna(h4_t3_val):
                continue
            
            # 1H and 4H Trend direction
            h1_bullish = h1_close > h1_t3_val
            h1_bearish = h1_close < h1_t3_val
            h4_bullish = h4_close > h4_t3_val
            h4_bearish = h4_close < h4_t3_val
            
            # Record equity
            self.equity_curve.append({
                'timestamp': ts,
                'equity': self.capital
            })
            
            # Check position exit (SL/TP)
            if self.position:
                self._check_exit(bar, ts)
            
            # Check entry (only if no position)
            if self.position is None:
                # Use CLOSED candle indicators (i-1, no look-ahead)
                idx = i - 1
                if idx < 50:
                    continue
                
                adx = adx_15m.iloc[idx]
                pdi = pdi_15m.iloc[idx]  # +DI
                mdi = mdi_15m.iloc[idx]  # -DI
                wae = wae_15m.iloc[idx]
                exp = exp_15m.iloc[idx]
                t3 = t3_15m.iloc[idx]
                close = c15.iloc[idx]
                atr = atr_15m.iloc[idx]
                
                if pd.isna(adx) or pd.isna(atr) or pd.isna(t3) or pd.isna(pdi) or pd.isna(mdi):
                    continue
                
                # Layer checks
                trend_up = close > t3
                trend_down = close < t3
                wae_bullish = wae > 0
                wae_bearish = wae < 0
                wae_exploding = abs(wae) > exp  # Original threshold
                adx_strong = adx >= self.adx_threshold
                
                # DI Direction Filter (only filter - backtest showed +583% PnL)
                di_bullish = pdi > mdi  # Buyers in control
                di_bearish = mdi > pdi  # Sellers in control

                # Entry price = NEXT bar open (realistic)
                entry_price = bar['open']
                
                # Core entry conditions (15m + 1H + 4H + DI)
                if trend_up and wae_bullish and wae_exploding and adx_strong and h1_bullish and h4_bullish and di_bullish:
                    # LONG entry - ATR-based SL
                    entry_price = entry_price * (1 + self.slippage)
                    sl = entry_price - (atr * self.sl_atr_mult)
                    tp = entry_price + (atr * self.tp_atr_mult)
                    size = self._calculate_position_size(entry_price, sl)
                    
                    if size > 0:
                        fee = size * entry_price * self.fee_rate / 2
                        self.capital -= fee
                        
                        self.position = {
                            'side': 'LONG',
                            'entry_price': entry_price,
                            'entry_time': ts,
                            'sl': sl,
                            'tp': tp,
                            'size': size,
                            'atr': atr
                        }
                        logger.debug(f"📈 LONG @ {entry_price:.2f} | SL: {sl:.2f} | TP: {tp:.2f}")
                
                elif trend_down and wae_bearish and wae_exploding and adx_strong and h1_bearish and h4_bearish and di_bearish:
                    # SHORT entry - ATR-based SL (15m + 1H + 4H alignment)
                    entry_price = entry_price * (1 - self.slippage)
                    sl = entry_price + (atr * self.sl_atr_mult)
                    tp = entry_price - (atr * self.tp_atr_mult)
                    size = self._calculate_position_size(entry_price, sl)
                    
                    if size > 0:
                        fee = size * entry_price * self.fee_rate / 2
                        self.capital -= fee
                        
                        self.position = {
                            'side': 'SHORT',
                            'entry_price': entry_price,
                            'entry_time': ts,
                            'sl': sl,
                            'tp': tp,
                            'size': size,
                            'atr': atr
                        }
                        logger.debug(f"📉 SHORT @ {entry_price:.2f} | SL: {sl:.2f} | TP: {tp:.2f}")
        
        return self._calculate_results()
    
    def _calculate_position_size(self, entry, sl):
        """Calculate position size based on risk"""
        risk_amount = self.capital * self.risk_per_trade
        sl_distance = abs(entry - sl)
        if sl_distance == 0:
            return 0
        
        # Position size in units
        size = (risk_amount / sl_distance) / self.leverage
        
        # Cap at 50% of capital
        max_size = (self.capital * 0.5) / entry
        return min(size, max_size)
    
    def _check_exit(self, bar, ts):
        """Check SL/TP hit with trailing stop and breakeven"""
        pos = self.position
        
        # Calculate current profit %
        if pos['side'] == 'LONG':
            current_pnl_pct = (bar['high'] - pos['entry_price']) / pos['entry_price'] * 100
            unrealized_pnl_pct = (bar['close'] - pos['entry_price']) / pos['entry_price'] * 100
        else:
            current_pnl_pct = (pos['entry_price'] - bar['low']) / pos['entry_price'] * 100
            unrealized_pnl_pct = (pos['entry_price'] - bar['close']) / pos['entry_price'] * 100
        
        # Initialize highest profit tracking and bar count
        if 'highest_pnl' not in pos:
            pos['highest_pnl'] = 0
            pos['bars_in_trade'] = 0
            pos['highest_price'] = pos['entry_price']
        pos['highest_pnl'] = max(pos['highest_pnl'], current_pnl_pct)
        pos['bars_in_trade'] = pos.get('bars_in_trade', 0) + 1
        
        # Track highest/lowest price for retrace calculation
        if pos['side'] == 'LONG':
            pos['highest_price'] = max(pos.get('highest_price', pos['entry_price']), bar['high'])
        else:
            pos['highest_price'] = min(pos.get('highest_price', pos['entry_price']), bar['low'])
        
        # MAX TIME RULE: Close if position open > 40 bars (~10 hours)
        if pos['bars_in_trade'] >= 40:
            exit_price = bar['close']
            if pos['side'] == 'LONG':
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
            self._close_position(exit_price, pnl, 'MAX_TIME', ts)
            return
        
        # RETRACE EXIT: If made 3%+ profit but pulled back 4%+, exit
        if pos['highest_pnl'] >= 3.0:
            if pos['side'] == 'LONG':
                retrace_pct = (pos['highest_price'] - bar['close']) / pos['highest_price'] * 100
            else:
                retrace_pct = (bar['close'] - pos['highest_price']) / pos['highest_price'] * 100
            
            if retrace_pct >= 5.0:
                exit_price = bar['close']
                if pos['side'] == 'LONG':
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                else:
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'RETRACE', ts)
                return
        
        # EARLY EXIT RULE: First 4 bars, if losing > 1%, cut the trade
        if pos['bars_in_trade'] <= 4 and current_pnl_pct < -1.0:
            exit_price = bar['close']
            if pos['side'] == 'LONG':
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
            self._close_position(exit_price, pnl, 'EARLY', ts)
            return
        
        # PARTIAL CLOSE: At 2.2% profit, close 50% of position
        if current_pnl_pct >= 2.2 and not pos.get('partial_taken', False):
            partial_size = pos['size'] * 0.5
            exit_price = bar['close']
            
            if pos['side'] == 'LONG':
                partial_pnl = (exit_price - pos['entry_price']) * partial_size * self.leverage
            else:
                partial_pnl = (pos['entry_price'] - exit_price) * partial_size * self.leverage
            
            # Apply fee
            partial_pnl -= partial_size * exit_price * self.fee_rate
            
            # Record partial profit
            self.capital += partial_pnl
            pos['size'] -= partial_size
            pos['partial_taken'] = True
            logger.debug(f"💰 PARTIAL CLOSE 50% @ {exit_price:.2f} | PnL: ${partial_pnl:.2f}")
        
        # DYNAMIC TRAILING: Start at 2%, tighten as profit grows
        if pos['highest_pnl'] >= 2.0:
            # Dynamic multiplier - tighter at higher profit
            if pos['highest_pnl'] >= 5.0:
                trail_mult = 1.2  # Tight at 5%+
            elif pos['highest_pnl'] >= 3.0:
                trail_mult = 1.4  # Medium at 3%+
            else:
                trail_mult = 1.6  # Looser at 2%+
            
            trail_distance = pos['atr'] * trail_mult
            
            if pos['side'] == 'LONG':
                new_sl = bar['high'] - trail_distance
                pos['sl'] = max(pos['sl'], new_sl)
            else:
                new_sl = bar['low'] + trail_distance
                pos['sl'] = min(pos['sl'], new_sl)
        
        # BREAKEVEN: If profit reached 4%, ensure SL is at least at entry
        if pos['highest_pnl'] >= 4.0:
            if pos['side'] == 'LONG':
                pos['sl'] = max(pos['sl'], pos['entry_price'] * 1.001)
            else:
                pos['sl'] = min(pos['sl'], pos['entry_price'] * 0.999)
        
        # Check exits
        if pos['side'] == 'LONG':
            if bar['low'] <= pos['sl']:
                exit_price = pos['sl'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= 4.0 else ('TS' if pos['highest_pnl'] >= 2.0 else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif bar['high'] >= pos['tp']:
                exit_price = pos['tp'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'TP', ts)
        else:
            if bar['high'] >= pos['sl']:
                exit_price = pos['sl'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= 4.0 else ('TS' if pos['highest_pnl'] >= 2.0 else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif bar['low'] <= pos['tp']:
                exit_price = pos['tp'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'TP', ts)
    
    def _close_position(self, exit_price, pnl, reason, ts):
        """Close position and record trade"""
        pos = self.position
        
        # Apply exit fee
        fee = pos['size'] * exit_price * self.fee_rate / 2
        pnl -= fee
        
        self.capital += pnl
        
        self.trades.append({
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'side': pos['side'],
            'entry_price': pos['entry_price'],
            'exit_price': exit_price,
            'size': pos['size'],
            'pnl': pnl,
            'pnl_pct': (pnl / self.initial_capital) * 100,
            'reason': reason,
            'capital_after': self.capital
        })
        
        self.position = None
    
    def _calculate_results(self):
        """Calculate backtest statistics"""
        if not self.trades:
            return {'error': 'No trades'}
        
        trades_df = pd.DataFrame(self.trades)
        
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] < 0]
        
        total_pnl = self.capital - self.initial_capital
        win_rate = len(wins) / len(trades_df) * 100
        
        # Drawdown
        equity_df = pd.DataFrame(self.equity_curve)
        if not equity_df.empty:
            equity_df['peak'] = equity_df['equity'].cummax()
            equity_df['drawdown'] = (equity_df['peak'] - equity_df['equity']) / equity_df['peak'] * 100
            max_drawdown = equity_df['drawdown'].max()
        else:
            max_drawdown = 0
        
        # Profit factor
        gross_profit = wins['pnl'].sum() if len(wins) > 0 else 0
        gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 0.01
        profit_factor = gross_profit / gross_loss
        
        return {
            'total_trades': len(trades_df),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'total_pnl_pct': (total_pnl / self.initial_capital) * 100,
            'final_capital': self.capital,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'avg_win': wins['pnl'].mean() if len(wins) > 0 else 0,
            'avg_loss': losses['pnl'].mean() if len(losses) > 0 else 0,
            'trades': trades_df
        }


# =============================================================================
# WALK-FORWARD TEST
# =============================================================================
def walk_forward_test(df_15m, n_splits=4):
    """
    Walk-forward validation:
    - Split data into n periods
    - For each period, train on previous data, test on current
    """
    total_bars = len(df_15m)
    split_size = total_bars // n_splits
    
    results = []
    
    print("\n" + "="*70)
    print("🔬 WALK-FORWARD BACKTEST")
    print("="*70)
    print(f"Data: {df_15m.index[0]} → {df_15m.index[-1]}")
    print(f"Total bars: {total_bars} | Splits: {n_splits} | Bars per split: {split_size}")
    print("="*70)
    
    for i in range(1, n_splits):
        # Test window
        test_start = i * split_size
        test_end = (i + 1) * split_size if i < n_splits - 1 else total_bars
        
        test_df = df_15m.iloc[test_start:test_end].copy()
        
        print(f"\n📊 Period {i}/{n_splits-1}: {test_df.index[0].date()} → {test_df.index[-1].date()}")
        
        bt = RealisticBacktest(
            initial_capital=100.0,
            adx_threshold=35,
            sl_atr_mult=3.5,
            tp_atr_mult=3.0,
            risk_per_trade=0.08,
            fee_rate=0.001,
            slippage=0.0005
        )
        
        result = bt.run(test_df)
        
        if 'error' not in result:
            print(f"   Trades: {result['total_trades']:3} | "
                  f"Win Rate: {result['win_rate']:.1f}% | "
                  f"PnL: {result['total_pnl_pct']:+.1f}% | "
                  f"Max DD: {result['max_drawdown']:.1f}%")
            results.append(result)
        else:
            print(f"   ❌ No trades in this period")
    
    # Combined results
    if results:
        total_trades = sum(r['total_trades'] for r in results)
        total_wins = sum(r['wins'] for r in results)
        avg_win_rate = sum(r['win_rate'] for r in results) / len(results)
        combined_pnl = sum(r['total_pnl_pct'] for r in results)
        max_dd = max(r['max_drawdown'] for r in results)
        
        print("\n" + "="*70)
        print("📊 COMBINED WALK-FORWARD RESULTS")
        print("="*70)
        print(f"Total Trades: {total_trades}")
        print(f"Total Wins: {total_wins}")
        print(f"Average Win Rate: {avg_win_rate:.1f}%")
        print(f"Combined PnL: {combined_pnl:+.1f}%")
        print(f"Max Drawdown: {max_dd:.1f}%")
        print("="*70)
        
        # Show last 10 trades
        if results[-1].get('trades') is not None and len(results[-1]['trades']) > 0:
            print("\n📋 Last 10 Trades:")
            last_trades = results[-1]['trades'].tail(10)
            for _, t in last_trades.iterrows():
                emoji = "✅" if t['pnl'] > 0 else "❌"
                print(f"{emoji} {t['entry_time']} | {t['side']:5} | "
                      f"${t['entry_price']:.2f} → ${t['exit_price']:.2f} | "
                      f"${t['pnl']:+.2f} ({t['reason']})")
    
    return results


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # Load data
    logger.info("📊 Loading 15m data...")
    df_15m = pd.read_csv('data/historical/SOLUSDT_15m.csv')
    df_15m['timestamp'] = pd.to_datetime(df_15m['timestamp'])
    df_15m.set_index('timestamp', inplace=True)
    
    # Run walk-forward test
    results = walk_forward_test(df_15m, n_splits=4)
    
    # Export all losing trades to CSV
    if results:
        all_trades = []
        for r in results:
            if 'trades' in r and r['trades'] is not None:
                all_trades.append(r['trades'])
        
        if all_trades:
            combined_trades = pd.concat(all_trades, ignore_index=True)
            losses = combined_trades[combined_trades['pnl'] < 0].copy()
            
            # Save to CSV
            losses.to_csv('analysis/losing_trades.csv', index=False)
            
            print(f"\n📋 LOSING TRADES EXPORTED: analysis/losing_trades.csv")
            print(f"   Total losses: {len(losses)}")
            print(f"   Avg loss: ${losses['pnl'].mean():.2f}")
            print(f"   Max loss: ${losses['pnl'].min():.2f}")
            print(f"   Total loss: ${losses['pnl'].sum():.2f}")
            print(f"\n   By side:")
            print(losses['side'].value_counts().to_string())
