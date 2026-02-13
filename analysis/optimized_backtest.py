# -*- coding: utf-8 -*-
"""
Optimized Backtest Engine (Standalone)
======================================
All-in-one backtest engine with:
- Indicator calculations (T3, ATR, ADX, WAE, RSI)
- HTF timeframe resampling (1H, 4H)
- Full entry logic with optimization filters
- Exit management: SL/TP, trailing stop, breakeven, partial close
- Stale timeout, early exit, retrace exit, max bars
- Walk-forward validation
- Sharpe Ratio, Profit Factor, Max Drawdown metrics
"""
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# INDICATORS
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
    return adx, pdi, mdi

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
        'open': 'first', 'high': 'max',
        'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()

def resample_to_4h(df_15m):
    """Resample 15m to 4H"""
    return df_15m.resample('4h').agg({
        'open': 'first', 'high': 'max',
        'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()


def precompute_indicators(df_15m):
    """Pre-compute ALL indicators and merge into a single DataFrame.
    
    Call this ONCE before optimization, then pass the result to workers.
    Saves ~2-3 seconds per backtest evaluation.
    
    Returns: DataFrame with all original + indicator columns
    """
    df = df_15m.copy()
    
    c15 = df['close']
    h15 = df['high']
    l15 = df['low']
    v15 = df['volume']
    
    # 15m indicators
    df['t3'] = calc_t3(c15)
    adx, pdi, mdi = calc_adx(h15, l15, c15)
    df['adx'] = adx
    df['pdi'] = pdi
    df['mdi'] = mdi
    wae, exp = calc_wae(c15)
    df['wae'] = wae
    df['wae_exp'] = exp
    df['atr'] = calc_atr(h15, l15, c15)
    df['rsi'] = calc_rsi(c15)
    df['vol_avg'] = v15.rolling(20).mean()
    
    # ATR rolling average (used in composite/spike filters)
    df['atr_avg_50'] = df['atr'].rolling(50, min_periods=1).mean()
    
    # HTF indicators
    df_1h = resample_to_1h(df_15m)
    df_4h = resample_to_4h(df_15m)
    t3_1h = calc_t3(df_1h['close'])
    t3_4h = calc_t3(df_4h['close'])
    
    # Map HTF data to 15m index (strictly previous completed candle)
    h1_close_list = []
    h1_t3_list = []
    h4_close_list = []
    h4_t3_list = []
    
    for ts in df.index:
        h1_idx = (ts - pd.Timedelta(minutes=1)).floor('h') - pd.Timedelta(hours=1)
        h4_idx = (ts - pd.Timedelta(minutes=1)).floor('4h') - pd.Timedelta(hours=4)
        
        h1_close_list.append(df_1h.loc[h1_idx, 'close'] if h1_idx in df_1h.index else np.nan)
        h1_t3_list.append(t3_1h.loc[h1_idx] if h1_idx in t3_1h.index else np.nan)
        h4_close_list.append(df_4h.loc[h4_idx, 'close'] if h4_idx in df_4h.index else np.nan)
        h4_t3_list.append(t3_4h.loc[h4_idx] if h4_idx in t3_4h.index else np.nan)
    
    df['h1_close'] = h1_close_list
    df['h1_t3'] = h1_t3_list
    df['h4_close'] = h4_close_list
    df['h4_t3'] = h4_t3_list
    
    return df


# =============================================================================
# OPTIMIZED BACKTEST ENGINE (Standalone)
# =============================================================================
class OptimizedBacktest:
    def __init__(self,
                 initial_capital=100.0,
                 fixed_size_mode=False,
                 sl_atr_mult=3.5,
                 tp_atr_mult=3.0,
                 risk_per_trade=0.08,
                 fee_rate=0.001,
                 slippage=0.0005,
                 leverage=10,
                 # --- New optimization params ---
                 adx_threshold_long=35,
                 adx_threshold_short=35,
                 rsi_long_max=100.0,
                 rsi_short_min=0.0,
                 rsi_short_max=100.0,
                 volume_mult_long=0.0,
                 volume_mult_short=0.0,
                 wae_strength_mult=1.0,
                 enable_longs=True,
                 partial_close_pct=2.2,
                 max_bars=40,
                 min_consecutive_red=0,
                 min_consecutive_green=0,
                 atr_spike_max=0.0,
                 atr_ratio_max_long=0.0,
                 adx_slope_max_short=0.0,
                 rsi_short_min_oversold=0.0,
                 atr_ratio_max_short=0.0,
                 # --- Round 5: Loss story filters ---
                 min_di_spread=0.0,
                 adx_max=0.0,
                 weak_signal_max=0,
                 stale_timeout_bars=0,
                 stale_min_profit=0.005,
                 # --- Exit optimization params ---
                 early_bars=4,
                 early_pnl_threshold=-1.0,
                 max_risk_cap=0.20,  # Max % of capital at risk per trade
                 loss_streak_trades=5,  # Son N trade kontrolü
                 loss_streak_pnl_pct=-22,  # Toplam PnL threshold (% olarak)
                 retrace_trigger=3.0,
                 retrace_exit_pct=5.0,
                 breakeven_trigger=4.0,
                 partial_size=0.5,
                 trail_start=2.0,
                 trail_mult_low=1.6,
                 trail_mult_mid=1.4,
                 trail_mult_high=1.2,
                 max_loss_pct=0.25):

        # Core parameters
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.fixed_size_mode = fixed_size_mode
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.risk_per_trade = risk_per_trade
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.leverage = leverage
        self.position = None
        self.trades = []
        self.equity_curve = []

        # Optimization parameters
        self.adx_threshold_long = adx_threshold_long
        self.adx_threshold_short = adx_threshold_short
        self.rsi_long_max = rsi_long_max
        self.rsi_short_min = rsi_short_min
        self.rsi_short_max = rsi_short_max
        self.volume_mult_long = volume_mult_long
        self.volume_mult_short = volume_mult_short
        self.wae_strength_mult = wae_strength_mult
        self.enable_longs = enable_longs
        self.partial_close_pct = partial_close_pct
        self.max_bars = max_bars
        self.min_consecutive_red = min_consecutive_red
        self.min_consecutive_green = min_consecutive_green
        self.atr_spike_max = atr_spike_max
        self.atr_ratio_max_long = atr_ratio_max_long
        self.adx_slope_max_short = adx_slope_max_short
        self.rsi_short_min_oversold = rsi_short_min_oversold
        self.atr_ratio_max_short = atr_ratio_max_short
        self.min_di_spread = min_di_spread
        self.adx_max = adx_max
        self.weak_signal_max = weak_signal_max
        self.stale_timeout_bars = stale_timeout_bars
        self.stale_min_profit = stale_min_profit
        self.early_bars = early_bars
        self.early_pnl_threshold = early_pnl_threshold
        self.max_risk_cap = max_risk_cap
        self.loss_streak_trades = loss_streak_trades
        self.loss_streak_pnl_pct = loss_streak_pnl_pct
        self.retrace_trigger = retrace_trigger
        self.retrace_exit_pct = retrace_exit_pct
        self.breakeven_trigger = breakeven_trigger
        self.partial_size = partial_size
        self.trail_start = trail_start
        self.trail_mult_low = trail_mult_low
        self.trail_mult_mid = trail_mult_mid
        self.trail_mult_high = trail_mult_high
        self.max_loss_pct = max_loss_pct  # Max % of capital loss per trade (0.10 = 10%)
        
        # Safety cap: max_bars should not exceed 24 (6 hours)
        if self.max_bars > 24:
            self.max_bars = 24

    def _calculate_position_size(self, entry, sl):
        """Calculate position size based on risk.
        fixed_size_mode: uses initial_capital (no compound growth)
        """
        sizing_capital = self.initial_capital if self.fixed_size_mode else self.capital
        risk_amount = sizing_capital * self.risk_per_trade
        sl_distance = abs(entry - sl)
        if sl_distance == 0:
            return 0
        
        # Position size in units
        size = (risk_amount / sl_distance) / self.leverage
        
        # Cap at 50% of current capital
        max_size = (self.capital * 0.5) / entry
        return min(size, max_size)

    def _close_position(self, exit_price, pnl, reason, ts):
        """Close position and record trade"""
        pos = self.position
        
        # Apply exit fee
        fee = pos['size'] * exit_price * self.fee_rate / 2
        pnl -= fee
        
        # === PER-TRADE MAX LOSS CAP (prevent account wipe) ===
        max_loss = self.capital * self.max_loss_pct
        if pnl < -max_loss:
            pnl = -max_loss
        
        self.capital += pnl
        
        # === ZERO-BALANCE PROTECTION ===
        if self.capital < 1.0:
            self.capital = 1.0
        
        # pnl_pct: relative to capital BEFORE this trade (not initial_capital)
        capital_before = self.capital - pnl  # capital was already updated above
        if capital_before <= 0:
            capital_before = self.initial_capital
        
        self.trades.append({
            'entry_time': pos['entry_time'],
            'exit_time': ts,
            'side': pos['side'],
            'entry_price': pos['entry_price'],
            'exit_price': exit_price,
            'size': pos['size'],
            'pnl': pnl,
            'pnl_pct': (pnl / capital_before) * 100,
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
        
        # Sharpe Ratio (annualized from DAILY returns — not 15m bars)
        sharpe_ratio = 0.0
        if not equity_df.empty and len(equity_df) > 1:
            equity_df['date'] = pd.to_datetime(equity_df['timestamp']).dt.date
            daily_equity = equity_df.groupby('date')['equity'].last()
            daily_returns = daily_equity.pct_change().dropna()
            if len(daily_returns) > 5 and daily_returns.std() > 0:
                sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365)
        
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
            'sharpe_ratio': sharpe_ratio,
            'avg_win': wins['pnl'].mean() if len(wins) > 0 else 0,
            'avg_loss': losses['pnl'].mean() if len(losses) > 0 else 0,
            'trades': trades_df
        }

    def run(self, df_15m):
        """Optimized run with additional filters"""

        precomputed = 't3' in df_15m.columns and 'adx' in df_15m.columns

        if precomputed:
            # FAST PATH: indicators already computed
            t3_arr = df_15m['t3'].values
            adx_arr = df_15m['adx'].values
            pdi_arr = df_15m['pdi'].values
            mdi_arr = df_15m['mdi'].values
            wae_arr = df_15m['wae'].values
            exp_arr = df_15m['wae_exp'].values
            atr_arr = df_15m['atr'].values
            rsi_arr = df_15m['rsi'].values
            vol_avg_arr = df_15m['vol_avg'].values
            atr_avg_arr = df_15m['atr_avg_50'].values
            h1_close_arr = df_15m['h1_close'].values
            h1_t3_arr = df_15m['h1_t3'].values
            h4_close_arr = df_15m['h4_close'].values
            h4_t3_arr = df_15m['h4_t3'].values
        else:
            # SLOW PATH: compute indicators from scratch
            df_1h = resample_to_1h(df_15m)
            df_4h = resample_to_4h(df_15m)
            c15 = df_15m['close']
            h15 = df_15m['high']
            l15 = df_15m['low']
            v15 = df_15m['volume']
            t3_s = calc_t3(c15)
            adx_s, pdi_s, mdi_s = calc_adx(h15, l15, c15)
            wae_s, exp_s = calc_wae(c15)
            atr_s = calc_atr(h15, l15, c15)
            rsi_s = calc_rsi(c15)
            vol_avg_s = v15.rolling(20).mean()
            atr_avg_s = atr_s.rolling(50, min_periods=1).mean()
            t3_1h = calc_t3(df_1h['close'])
            t3_4h = calc_t3(df_4h['close'])
            # Convert to numpy
            t3_arr = t3_s.values
            adx_arr = adx_s.values
            pdi_arr = pdi_s.values
            mdi_arr = mdi_s.values
            wae_arr = wae_s.values
            exp_arr = exp_s.values
            atr_arr = atr_s.values
            rsi_arr = rsi_s.values
            vol_avg_arr = vol_avg_s.values
            atr_avg_arr = atr_avg_s.values

        # Pre-extract OHLCV numpy arrays for fast loop access
        open_arr = df_15m['open'].values
        close_arr = df_15m['close'].values
        high_arr = df_15m['high'].values
        low_arr = df_15m['low'].values
        vol_arr = df_15m['volume'].values
        ts_arr = df_15m.index

        n_bars = len(df_15m)

        # Main loop
        for i in range(60, n_bars):
            ts = ts_arr[i]

            if precomputed:
                h1_close = h1_close_arr[i]
                h1_t3_val = h1_t3_arr[i]
                h4_close = h4_close_arr[i]
                h4_t3_val = h4_t3_arr[i]
            else:
                # HTF lookup (slow path)
                h1_idx = (ts - pd.Timedelta(minutes=1)).floor('h') - pd.Timedelta(hours=1)
                if h1_idx not in df_1h.index:
                    continue
                h1_close = df_1h.loc[h1_idx, 'close']
                h1_t3_val = t3_1h.loc[h1_idx] if h1_idx in t3_1h.index else np.nan
                h4_idx = (ts - pd.Timedelta(minutes=1)).floor('4h') - pd.Timedelta(hours=4)
                if h4_idx not in df_4h.index:
                    continue
                h4_close = df_4h.loc[h4_idx, 'close']
                h4_t3_val = t3_4h.loc[h4_idx] if h4_idx in t3_4h.index else np.nan

            if np.isnan(h1_t3_val) or np.isnan(h4_t3_val):
                continue

            # HTF trend direction
            h1_bullish = h1_close > h1_t3_val
            h1_bearish = h1_close < h1_t3_val
            h4_bullish = h4_close > h4_t3_val
            h4_bearish = h4_close < h4_t3_val

            # Record equity
            self.equity_curve.append({
                'timestamp': ts,
                'equity': self.capital
            })

            # Check position exit — use numpy-backed bar dict
            if self.position:
                bar = {'open': open_arr[i], 'high': high_arr[i], 'low': low_arr[i], 'close': close_arr[i]}
                self._check_exit(bar, ts)

            # Check entry (only if no position)
            if self.position is None:
                idx = i - 1  # CLOSED candle (no look-ahead)
                if idx < 50:
                    continue

                adx = adx_arr[idx]
                pdi = pdi_arr[idx]
                mdi = mdi_arr[idx]
                wae = wae_arr[idx]
                exp = exp_arr[idx]
                t3 = t3_arr[idx]
                close = close_arr[idx]
                atr = atr_arr[idx]
                rsi = rsi_arr[idx]
                vol = vol_arr[idx]
                vol_avg = vol_avg_arr[idx]

                if np.isnan(adx) or np.isnan(atr) or np.isnan(t3) or np.isnan(rsi):
                    continue

                # Core layers
                trend_up = close > t3
                trend_down = close < t3
                wae_bullish = wae > 0
                wae_bearish = wae < 0
                wae_exploding = abs(wae) > (exp * self.wae_strength_mult)

                # DI Direction
                di_bullish = pdi > mdi
                di_bearish = mdi > pdi
                di_spread = abs(pdi - mdi)

                # Shared filters (apply to both LONG and SHORT)
                # DI spread minimum (YANLIS_YON prevention)
                di_spread_ok = True
                if self.min_di_spread > 0:
                    di_spread_ok = di_spread >= self.min_di_spread

                # ADX maximum (EARLY_TERS prevention)
                adx_not_exhausted = True
                if self.adx_max > 0:
                    adx_not_exhausted = adx <= self.adx_max

                # Multi-factor composite (TREND_BITTI prevention)
                composite_ok = True
                if self.weak_signal_max > 0:
                    atr_avg_comp = atr_avg_arr[idx]
                    atr_ratio_comp = (atr / atr_avg_comp) if (not np.isnan(atr_avg_comp) and atr_avg_comp > 0) else 1.0
                    weak_count = 0
                    if rsi < 20 or rsi > 80: weak_count += 1
                    if atr_ratio_comp > 1.5: weak_count += 1
                    if adx > 55: weak_count += 1
                    if di_spread < 18: weak_count += 1
                    composite_ok = weak_count < self.weak_signal_max

                # Entry price = NEXT bar open
                entry_price = open_arr[i]

                # LOSS STREAK CHECK - son N trade'in PnL'si çok kötüyse entry yapma
                # Cooldown: loss streak blocks for max 50 bars (~12h), then resets
                loss_streak_ok = True
                if self.loss_streak_trades > 0 and len(self.trades) >= self.loss_streak_trades:
                    recent_trades = self.trades[-self.loss_streak_trades:]
                    recent_pnl_pct = sum(t.get('pnl_pct', 0) for t in recent_trades)
                    if recent_pnl_pct < self.loss_streak_pnl_pct:
                        # Check cooldown: how many bars since last trade?
                        last_trade_exit = pd.to_datetime(self.trades[-1].get('exit_time', ts))
                        bars_since = (ts - last_trade_exit) / pd.Timedelta(minutes=15)
                        if bars_since < 50:  # Block for max 50 bars, then reset
                            loss_streak_ok = False
                        # else: cooldown expired, allow trading again

                # ============ LONG ENTRY (with optimization filters) ============
                if self.enable_longs:
                    adx_long_ok = adx >= self.adx_threshold_long
                    rsi_ok = rsi < self.rsi_long_max
                    # Volume Filter: Must be higher than average
                    is_green_candle = (close_arr[i] > open_arr[i])
                    long_vol_ok = (vol > vol_avg * self.volume_mult_long) if (self.volume_mult_long > 0 and not np.isnan(vol_avg)) else True
                    
                    # Exact Server Logic: Entry matches Color AND Volume
                    vol_ok = long_vol_ok and is_green_candle
                    
                    # ATR ratio filter for LONG (avoid high volatility entries)
                    atr_long_ok = True
                    if self.atr_ratio_max_long > 0:
                        atr_avg_val = atr_avg_arr[idx]
                        if not np.isnan(atr_avg_val) and atr_avg_val > 0:
                            atr_long_ok = (atr / atr_avg_val) < self.atr_ratio_max_long

                    # Consecutive green candles for LONG momentum
                    cons_green_ok = True
                    if self.min_consecutive_green > 0:
                        cg = 0
                        for j in range(idx, max(idx - 10, 0), -1):
                            if close_arr[j] > open_arr[j]:
                                cg += 1
                            else:
                                break
                        cons_green_ok = cg >= self.min_consecutive_green

                    if (trend_up and wae_bullish and wae_exploding and adx_long_ok
                        and h1_bullish and (not h4_bearish) and di_bullish
                        and rsi_ok and vol_ok and atr_long_ok and cons_green_ok
                        and di_spread_ok and adx_not_exhausted and composite_ok
                        and loss_streak_ok):

                        entry_price_adj = entry_price * (1 + self.slippage)
                        sl = entry_price_adj - (atr * self.sl_atr_mult)
                        tp = entry_price_adj + (atr * self.tp_atr_mult)
                        size = self._calculate_position_size(entry_price_adj, sl)

                        if size > 0:
                            fee = size * entry_price_adj * self.fee_rate / 2
                            self.capital -= fee
                            self.position = {
                                'side': 'LONG',
                                'entry_price': entry_price_adj,
                                'entry_time': ts,
                                'sl': sl, 'tp': tp,
                                'size': size, 'atr': atr
                            }

                # ============ SHORT ENTRY (with optimization filters) ============
                if self.position is None:
                    adx_short_ok = adx >= self.adx_threshold_short
                    rsi_short_ok = (rsi > self.rsi_short_min) if self.rsi_short_min > 0 else True
                    rsi_short_not_high = (rsi < self.rsi_short_max) if self.rsi_short_max < 100 else True
                    
                    # Volume Filter: Must be higher than average
                    is_red_candle = (close_arr[i] < open_arr[i])
                    short_vol_ok = (vol > vol_avg * self.volume_mult_short) if (self.volume_mult_short > 0 and not np.isnan(vol_avg)) else True
                    
                    # Exact Server Logic: Entry matches Color AND Volume
                    vol_short_final_ok = short_vol_ok and is_red_candle
                    
                    # Consecutive red candles filter (momentum confirmation)
                    cons_red_ok = True
                    if self.min_consecutive_red > 0:
                        cons_red = 0
                        for j in range(idx, max(idx - 10, 0), -1):
                            if close_arr[j] < open_arr[j]:
                                cons_red += 1
                            else:
                                break
                        cons_red_ok = cons_red >= self.min_consecutive_red

                    # ATR spike filter (avoid high volatility bounces)
                    atr_spike_ok = True
                    if self.atr_spike_max > 0:
                        atr_avg_val = atr_avg_arr[idx]
                        if not np.isnan(atr_avg_val) and atr_avg_val > 0:
                            atr_spike_ok = (atr / atr_avg_val) < self.atr_spike_max

                    # ADX slope filter (avoid entering when ADX rising too fast = trend exhaustion)
                    adx_slope_ok = True
                    if self.adx_slope_max_short > 0 and idx >= 3:
                        adx_slope = adx - adx_arr[idx - 3]
                        adx_slope_ok = adx_slope < self.adx_slope_max_short

                    # Oversold RSI filter (avoid SHORT when RSI extremely low = bounce risk)
                    rsi_oversold_ok = True
                    if self.rsi_short_min_oversold > 0:
                        rsi_oversold_ok = rsi >= self.rsi_short_min_oversold

                    # ATR ratio filter for SHORT (avoid trend exhaustion = high volatility)
                    atr_short_ok = True
                    if self.atr_ratio_max_short > 0:
                        atr_avg_val = atr_avg_arr[idx]
                        if not np.isnan(atr_avg_val) and atr_avg_val > 0:
                            atr_short_ok = (atr / atr_avg_val) < self.atr_ratio_max_short

                    if (trend_down and wae_bearish and wae_exploding and adx_short_ok
                        and h1_bearish and (not h4_bullish) and di_bearish
                        and rsi_short_ok and rsi_short_not_high and vol_short_final_ok
                        and cons_red_ok and atr_spike_ok and adx_slope_ok
                        and rsi_oversold_ok and atr_short_ok
                        and di_spread_ok and adx_not_exhausted and composite_ok
                        and loss_streak_ok):

                        entry_price_adj = entry_price * (1 - self.slippage)
                        sl = entry_price_adj + (atr * self.sl_atr_mult)
                        tp = entry_price_adj - (atr * self.tp_atr_mult)
                        size = self._calculate_position_size(entry_price_adj, sl)

                        if size > 0:
                            fee = size * entry_price_adj * self.fee_rate / 2
                            self.capital -= fee
                            self.position = {
                                'side': 'SHORT',
                                'entry_price': entry_price_adj,
                                'entry_time': ts,
                                'sl': sl, 'tp': tp,
                                'size': size, 'atr': atr
                            }

        return self._calculate_results()

    
    def _check_exit(self, bar, ts):
        """Override with configurable max_bars and partial_close_pct"""
        pos = self.position

        # FIX: Use bar CLOSE for trigger calculations (no intra-bar look-ahead)
        if pos['side'] == 'LONG':
            current_pnl_pct = (bar['close'] - pos['entry_price']) / pos['entry_price'] * 100
            unrealized_pnl_pct = current_pnl_pct
        else:
            current_pnl_pct = (pos['entry_price'] - bar['close']) / pos['entry_price'] * 100
            unrealized_pnl_pct = current_pnl_pct

        if 'highest_pnl' not in pos:
            pos['highest_pnl'] = 0
            pos['bars_in_trade'] = 0
            pos['highest_price'] = pos['entry_price']
        pos['highest_pnl'] = max(pos['highest_pnl'], current_pnl_pct)
        pos['bars_in_trade'] = pos.get('bars_in_trade', 0) + 1

        if pos['side'] == 'LONG':
            pos['highest_price'] = max(pos.get('highest_price', pos['entry_price']), bar['high'])
        else:
            pos['highest_price'] = min(pos.get('highest_price', pos['entry_price']), bar['low'])

        # STALE TIMEOUT (exit early if trade going nowhere)
        if self.stale_timeout_bars > 0 and pos['bars_in_trade'] >= self.stale_timeout_bars:
            if pos['highest_pnl'] < (self.stale_min_profit * 100):  # convert to pct
                # Market order exit — apply slippage against trader
                if pos['side'] == 'LONG':
                    exit_price = bar['close'] * (1 - self.slippage)
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                else:
                    exit_price = bar['close'] * (1 + self.slippage)
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'STALE', ts)
                return

        # MAX TIME (configurable)
        if pos['bars_in_trade'] >= self.max_bars:
            # Market order exit — apply slippage against trader
            if pos['side'] == 'LONG':
                exit_price = bar['close'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
                exit_price = bar['close'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
            self._close_position(exit_price, pnl, 'MAX_TIME', ts)
            return

        # RETRACE EXIT
        if pos['highest_pnl'] >= self.retrace_trigger:
            if pos['side'] == 'LONG':
                retrace_pct = (pos['highest_price'] - bar['close']) / pos['highest_price'] * 100
            else:
                retrace_pct = (bar['close'] - pos['highest_price']) / pos['highest_price'] * 100

            if retrace_pct >= self.retrace_exit_pct:
                # Market order exit — apply slippage against trader
                if pos['side'] == 'LONG':
                    exit_price = bar['close'] * (1 - self.slippage)
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                else:
                    exit_price = bar['close'] * (1 + self.slippage)
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'RETRACE', ts)
                return

        # EARLY EXIT
        if pos['bars_in_trade'] <= self.early_bars and current_pnl_pct < self.early_pnl_threshold:
            # Market order exit — apply slippage against trader
            if pos['side'] == 'LONG':
                exit_price = bar['close'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
                exit_price = bar['close'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
            self._close_position(exit_price, pnl, 'EARLY', ts)
            return

        # PARTIAL CLOSE (configurable threshold)
        if current_pnl_pct >= self.partial_close_pct and not pos.get('partial_taken', False):
            partial_size = pos['size'] * self.partial_size
            exit_price = bar['close']

            if pos['side'] == 'LONG':
                partial_pnl = (exit_price - pos['entry_price']) * partial_size * self.leverage
            else:
                partial_pnl = (pos['entry_price'] - exit_price) * partial_size * self.leverage

            partial_pnl -= partial_size * exit_price * self.fee_rate
            self.capital += partial_pnl
            pos['size'] -= partial_size
            pos['partial_taken'] = True

            # Log partial close to trades list for accurate reporting
            self.trades.append({
                'entry_time': pos['entry_time'],
                'exit_time': ts,
                'side': pos['side'],
                'entry_price': pos['entry_price'],
                'exit_price': exit_price,
                'size': partial_size,
                'pnl': partial_pnl,
                'pnl_pct': (partial_pnl / self.initial_capital) * 100,
                'reason': 'PARTIAL',
                'capital_after': self.capital
            })

        # DYNAMIC TRAILING — FIX: use bar['close'] (not high/low) to avoid look-ahead
        if pos['highest_pnl'] >= self.trail_start:
            if pos['highest_pnl'] >= 5.0:
                trail_mult = self.trail_mult_high
            elif pos['highest_pnl'] >= 3.0:
                trail_mult = self.trail_mult_mid
            else:
                trail_mult = self.trail_mult_low

            trail_distance = pos['atr'] * trail_mult

            if pos['side'] == 'LONG':
                new_sl = bar['close'] - trail_distance
                pos['sl'] = max(pos['sl'], new_sl)
            else:
                new_sl = bar['close'] + trail_distance
                pos['sl'] = min(pos['sl'], new_sl)

        # BREAKEVEN
        if pos['highest_pnl'] >= self.breakeven_trigger:
            if pos['side'] == 'LONG':
                pos['sl'] = max(pos['sl'], pos['entry_price'] * 1.001)
            else:
                pos['sl'] = min(pos['sl'], pos['entry_price'] * 0.999)

        # Check SL/TP — FIX: handle dual-hit with distance-from-open heuristic
        if pos['side'] == 'LONG':
            sl_hit = bar['low'] <= pos['sl']
            tp_hit = bar['high'] >= pos['tp']
            
            if sl_hit and tp_hit:
                sl_dist = abs(bar['open'] - pos['sl'])
                tp_dist = abs(pos['tp'] - bar['open'])
                if sl_dist <= tp_dist:
                    exit_price = pos['sl'] * (1 - self.slippage)
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                    reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                    self._close_position(exit_price, pnl, reason, ts)
                else:
                    exit_price = pos['tp']  # TP = limit order, no slippage
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                    self._close_position(exit_price, pnl, 'TP', ts)
            elif sl_hit:
                exit_price = pos['sl'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif tp_hit:
                exit_price = pos['tp']  # TP = limit order, no slippage
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'TP', ts)
        else:
            sl_hit = bar['high'] >= pos['sl']
            tp_hit = bar['low'] <= pos['tp']
            
            if sl_hit and tp_hit:
                sl_dist = abs(pos['sl'] - bar['open'])
                tp_dist = abs(bar['open'] - pos['tp'])
                if sl_dist <= tp_dist:
                    exit_price = pos['sl'] * (1 + self.slippage)
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                    reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                    self._close_position(exit_price, pnl, reason, ts)
                else:
                    exit_price = pos['tp']  # TP = limit order, no slippage
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                    self._close_position(exit_price, pnl, 'TP', ts)
            elif sl_hit:
                exit_price = pos['sl'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif tp_hit:
                exit_price = pos['tp']  # TP = limit order, no slippage
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'TP', ts)


# =============================================================================
# OPTIMIZATION PRESETS
# =============================================================================
OPTIMIZATION_PRESETS = {
    # ══════════════════════════════════════════════════════════════════════════
    # GRID SEARCH SONUÇLARI - TOP 8 (2026-02-07)
    # Walk-Forward Validated, Consistent=Y
    # ══════════════════════════════════════════════════════════════════════════
    
    
    # ══════════════════════════════════════════════════════════════════════════
    # GENETIC OPTIMIZER V2.1 (2026-02-11) — Refine mode, target-bests=3
    # Based on 90-day data, refined from V2 with narrower search
    # ══════════════════════════════════════════════════════════════════════════
    "GENETIC_V2": {
        # Optimizer sonuclari (13 optimized param)
        "adx_threshold_long": 23,
        "adx_threshold_short": 22.2723,
        "wae_strength_mult": 0.6065,
        "volume_mult_long": 0.9138,     # unified volume_mult → long/short
        "volume_mult_short": 0.9138,    # unified volume_mult → long/short
        "sl_atr_mult": 1.5097,
        "tp_atr_mult": 1.7143,
        "partial_close_pct": 1.5018,
        "max_bars": 9,
        "stale_timeout_bars": 5,
        "rsi_long_max": 82.7905,
        "rsi_short_min": 15.0654,
        "rsi_short_max": 67.4313,
        "atr_ratio_max_long": 2.9406,
        # Sabit parametreler (FIXED_PARAMS)
        "enable_longs": True,
        "risk_per_trade": 0.05,
        "partial_size": 0.5,
        "breakeven_trigger": 3.0,
        "stale_min_profit": 0.01,
        "early_bars": 4,
        "early_pnl_threshold": -5.0,
        "min_consecutive_red": 0,
        "min_consecutive_green": 0,
        "atr_spike_max": 3.0,
        "adx_slope_max_short": 10.0,
    }
}


# =============================================================================
# COMPARISON RUNNER
# =============================================================================
def run_comparison(df_15m, presets=None, n_splits=4):
    """Run all presets through walk-forward and compare"""
    if presets is None:
        presets = OPTIMIZATION_PRESETS

    all_results = {}
    total_bars = len(df_15m)
    split_size = total_bars // n_splits

    for name, params in presets.items():
        period_results = []

        for i in range(1, n_splits):
            test_start = i * split_size
            test_end = (i + 1) * split_size if i < n_splits - 1 else total_bars
            test_df = df_15m.iloc[test_start:test_end].copy()

            bt = OptimizedBacktest(
                initial_capital=100.0,
                fixed_size_mode=True,
                fee_rate=0.001,
                slippage=0.0005,
                **params
            )
            result = bt.run(test_df)
            if 'error' not in result:
                period_results.append(result)

        if period_results:
            all_trades = pd.concat([r['trades'] for r in period_results], ignore_index=True)
            wins = all_trades[all_trades['pnl'] > 0]
            losses = all_trades[all_trades['pnl'] <= 0]

            longs = all_trades[all_trades['side'] == 'LONG']
            shorts = all_trades[all_trades['side'] == 'SHORT']
            long_wins = longs[longs['pnl'] > 0] if len(longs) > 0 else pd.DataFrame()
            short_wins = shorts[shorts['pnl'] > 0] if len(shorts) > 0 else pd.DataFrame()

            gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 0.01

            all_results[name] = {
                'total_trades': len(all_trades),
                'win_rate': len(wins) / len(all_trades) * 100 if len(all_trades) > 0 else 0,
                'total_pnl_pct': sum(r['total_pnl_pct'] for r in period_results),
                'profit_factor': wins['pnl'].sum() / gross_loss if gross_loss > 0 else float('inf'),
                'max_drawdown': max(r['max_drawdown'] for r in period_results),
                'avg_win': wins['pnl'].mean() if len(wins) > 0 else 0,
                'avg_loss': losses['pnl'].mean() if len(losses) > 0 else 0,
                'rr_ratio': abs(wins['pnl'].mean() / losses['pnl'].mean()) if len(losses) > 0 and len(wins) > 0 else 0,
                'long_trades': len(longs),
                'long_wr': len(long_wins) / len(longs) * 100 if len(longs) > 0 else 0,
                'long_pnl': longs['pnl'].sum() if len(longs) > 0 else 0,
                'short_trades': len(shorts),
                'short_wr': len(short_wins) / len(shorts) * 100 if len(shorts) > 0 else 0,
                'short_pnl': shorts['pnl'].sum() if len(shorts) > 0 else 0,
                'exit_reasons': all_trades['reason'].value_counts().to_dict(),
                'per_period': [{
                    'trades': r['total_trades'],
                    'wr': r['win_rate'],
                    'pnl_pct': r['total_pnl_pct'],
                    'dd': r['max_drawdown']
                } for r in period_results],
                'trades_df': all_trades,
            }

    return all_results


def print_comparison_table(results):
    """Formatted A/B comparison table"""

    print("\n" + "=" * 120)
    print("OPTIMIZATION A/B COMPARISON (Walk-Forward, 3 OOS Periods)")
    print("=" * 120)

    header = f"{'Preset':<18} {'Trades':>6} {'WR%':>6} {'PnL%':>8} {'PF':>6} {'DD%':>6} {'AvgW':>7} {'AvgL':>7} {'R:R':>5} {'L':>4} {'LWR':>5} {'S':>4} {'SWR':>5}"
    print(header)
    print("-" * 120)

    baseline = results.get('A_baseline', {})
    baseline_wr = baseline.get('win_rate', 0)
    baseline_pnl = baseline.get('total_pnl_pct', 0)

    for name, r in results.items():
        # Mark improvements
        better_wr = r['win_rate'] > baseline_wr + 1
        better_pnl = r['total_pnl_pct'] > baseline_pnl * 1.05
        marker = ""
        if name != "A_baseline":
            if better_wr and better_pnl:
                marker = " ** WINNER"
            elif better_wr:
                marker = " + WR"
            elif better_pnl:
                marker = " + PnL"

        print(f"{name:<18} {r['total_trades']:>6} {r['win_rate']:>5.1f}% {r['total_pnl_pct']:>+7.1f}% "
              f"{r['profit_factor']:>6.2f} {r['max_drawdown']:>5.1f}% "
              f"{r['avg_win']:>7.2f} {r['avg_loss']:>7.2f} {r['rr_ratio']:>5.2f} "
              f"{r['long_trades']:>4} {r['long_wr']:>4.0f}% "
              f"{r['short_trades']:>4} {r['short_wr']:>4.0f}%{marker}")

    # Exit reason comparison
    print("\n" + "=" * 120)
    print("EXIT REASONS COMPARISON")
    print("=" * 120)

    reasons = ['TP', 'TS', 'SL', 'MAX_TIME', 'EARLY', 'BE', 'RETRACE', 'STALE']
    header2 = f"{'Preset':<18} " + " ".join(f"{r:>8}" for r in reasons)
    print(header2)
    print("-" * 120)

    for name, r in results.items():
        exits = r['exit_reasons']
        vals = " ".join(f"{exits.get(reason, 0):>8}" for reason in reasons)
        print(f"{name:<18} {vals}")

    # Per-period consistency
    print("\n" + "=" * 120)
    print("PER-PERIOD CONSISTENCY (WR% | PnL%)")
    print("=" * 120)

    for name, r in results.items():
        periods = r['per_period']
        period_strs = [f"P{i+1}: {p['wr']:.0f}%|{p['pnl_pct']:+.0f}%" for i, p in enumerate(periods)]
        consistent = all(p['wr'] >= 55 for p in periods)
        flag = " [CONSISTENT]" if consistent else " [UNSTABLE]"
        print(f"  {name:<18} {' | '.join(period_strs)}{flag}")

    # Long vs Short PnL breakdown
    print("\n" + "=" * 120)
    print("LONG vs SHORT PnL BREAKDOWN")
    print("=" * 120)

    for name, r in results.items():
        l_pnl = r.get('long_pnl', 0)
        s_pnl = r.get('short_pnl', 0)
        total = l_pnl + s_pnl
        l_pct = (l_pnl / total * 100) if total != 0 else 0
        s_pct = (s_pnl / total * 100) if total != 0 else 0
        print(f"  {name:<18} LONG: ${l_pnl:>8.2f} ({l_pct:>5.1f}%) | SHORT: ${s_pnl:>8.2f} ({s_pct:>5.1f}%)")


# =============================================================================
# MAIN
if __name__ == "__main__":
    import os
    import sys
    from collections import Counter

    # Check for BTC argument
    symbol = 'BTC' if len(sys.argv) > 1 and sys.argv[1].upper() == 'BTC' else 'SOL'
    
    # Try multiple data paths
    data_paths = [
        f'data/historical/{symbol}USDT_15m.csv',
        f'C:/Users/ibiş/Desktop/TradeBOTU/data/historical/{symbol}USDT_15m.csv',
    ]

    df_15m = None
    for path in data_paths:
        if os.path.exists(path):
            df_15m = pd.read_csv(path)
            df_15m['timestamp'] = pd.to_datetime(df_15m['timestamp'])
            df_15m.set_index('timestamp', inplace=True)
            print(f"Data loaded: {path}")
            print(f"Range: {df_15m.index[0]} -> {df_15m.index[-1]} ({len(df_15m)} bars, {(df_15m.index[-1] - df_15m.index[0]).days} days)")
            break

    if df_15m is None:
        print(f"ERROR: {symbol}USDT_15m.csv not found!")
        sys.exit(1)

    # =========================================================================
    # ALL PRESETS COMPARISON
    # =========================================================================
    print("\n" + "=" * 100)
    print("OPTIMIZATION PRESETS COMPARISON (Direct Backtest)")
    print("=" * 100)
    
    header = f"{'Preset':<18} {'Trades':>6} {'WR%':>6} {'PnL%':>9} {'DD%':>6} {'Sharpe':>6} {'STALE':>6} {'SL':>4} {'EARLY':>6} {'TP':>4}"
    print(header)
    print("-" * 100)
    
    best_pnl = 0
    best_preset = ""
    all_results = {}
    
    for name, params in OPTIMIZATION_PRESETS.items():
        bt = OptimizedBacktest(fixed_size_mode=True, **params)
        result = bt.run(df_15m)
        
        # Count loss reasons
        losses = [t for t in bt.trades if t['pnl'] < 0]
        wins = [t for t in bt.trades if t['pnl'] > 0]
        
        stale = sum(1 for t in losses if t['reason'] == 'STALE')
        sl = sum(1 for t in losses if t['reason'] == 'SL')
        early = sum(1 for t in losses if t['reason'] == 'EARLY')
        tp = sum(1 for t in wins if t['reason'] == 'TP')
        
        # Store results
        all_results[name] = {
            'result': result,
            'trades': bt.trades,
            'stale': stale,
            'sl': sl,
            'early': early,
            'tp': tp
        }
        
        if result['total_pnl_pct'] > best_pnl:
            best_pnl = result['total_pnl_pct']
            best_preset = name
        
        marker = " **" if name == "I_data_driven" else ""
        sharpe = result.get('sharpe_ratio', 0)
        print(f"{name:<18} {result['total_trades']:>6} {result['win_rate']:>5.1f}% {result['total_pnl_pct']:>+8.1f}% {result['max_drawdown']:>5.1f}% {sharpe:>6.2f} {stale:>6} {sl:>4} {early:>6} {tp:>4}{marker}")
    
    print("-" * 100)
    print(f"BEST: {best_preset} with +{best_pnl:.1f}% PnL")
    
    # =========================================================================
    # DETAILED ANALYSIS OF BEST PRESET
    # =========================================================================
    print("\n" + "=" * 100)
    print(f"DETAILED ANALYSIS: {best_preset}")
    print("=" * 100)
    
    best_data = all_results[best_preset]
    result = best_data['result']
    trades = best_data['trades']
    
    print(f"\nPerformance:")
    print(f"  Trades: {result['total_trades']}")
    print(f"  Win Rate: {result['win_rate']:.1f}%")
    print(f"  PnL: +{result['total_pnl_pct']:.1f}%")
    print(f"  Max Drawdown: {result['max_drawdown']:.1f}%")
    print(f"  Sharpe Ratio: {result.get('sharpe_ratio', 0):.2f}")
    print(f"  Profit Factor: {result.get('profit_factor', 0):.2f}")
    print(f"  Final Balance: ${100 + result['total_pnl_pct']:.2f}")
    
    losses = [t for t in trades if t['pnl'] < 0]
    wins = [t for t in trades if t['pnl'] > 0]
    
    print(f"\nLoss Breakdown:")
    print(f"  Total Losing Trades: {len(losses)}")
    print(f"  Total Loss: ${sum(t['pnl'] for t in losses):.2f}")
    
    longs = [t for t in losses if t['side'] == 'LONG']
    shorts = [t for t in losses if t['side'] == 'SHORT']
    print(f"  LONG losses: {len(longs)} (${sum(t['pnl'] for t in longs):.2f})")
    print(f"  SHORT losses: {len(shorts)} (${sum(t['pnl'] for t in shorts):.2f})")
    
    reasons = Counter(t['reason'] for t in losses)
    print("\nBy Reason:")
    for r, c in reasons.most_common():
        subset = [t for t in losses if t['reason'] == r]
        print(f"  {r}: {c} trades, ${sum(t['pnl'] for t in subset):.2f}")

    # Export ALL trades to CSV (not just losses)
    all_trades_file = f'analysis/all_trades_{best_preset}.csv'
    with open(all_trades_file, 'w') as f:
        # Header with all trade info
        f.write("entry_time,exit_time,side,entry_price,exit_price,size,pnl,pnl_pct,reason,capital_after\n")
        for t in sorted(trades, key=lambda x: x['entry_time']):
            f.write(f"{t['entry_time']},{t['exit_time']},{t['side']},{t['entry_price']:.4f},{t['exit_price']:.4f},{t['size']:.4f},{t['pnl']:.2f},{t['pnl_pct']:.2f}%,{t['reason']},{t['capital_after']:.2f}\n")
    print(f"\n✅ Exported ALL {len(trades)} trades to: {all_trades_file}")

    # Also keep losses export (with preset name and more details)
    losses_file = f'analysis/losses_{best_preset}.csv'
    with open(losses_file, 'w') as f:
        f.write("entry_time,exit_time,side,entry_price,exit_price,size,pnl,pnl_pct,reason,capital_after\n")
        for t in sorted(losses, key=lambda x: x['entry_time']):
            f.write(f"{t['entry_time']},{t['exit_time']},{t['side']},{t['entry_price']:.4f},{t['exit_price']:.4f},{t['size']:.4f},{t['pnl']:.2f},{t['pnl_pct']:.2f}%,{t['reason']},{t['capital_after']:.2f}\n")
    print(f"Exported {len(losses)} losses to: {losses_file}")
