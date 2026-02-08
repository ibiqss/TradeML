# -*- coding: utf-8 -*-
"""
Optimized Walk-Forward Backtest - A/B Comparison
=================================================
Inherits from RealisticBacktest, adds:
- RSI filter (overbought/oversold)
- Volume filter (momentum confirmation)
- WAE strength multiplier
- Side-specific ADX thresholds
- Long enable/disable switch
- Configurable partial close & max bars

8 preset ile A/B karsilastirma yapar.
"""
import pandas as pd
import numpy as np
import sys
import importlib.util

# Direct import to avoid __init__.py issues
spec = importlib.util.spec_from_file_location(
    'wfb',
    __file__.replace('optimized_backtest.py', 'walk_forward_backtest.py')
)
wfb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wfb)

# Import everything we need
RealisticBacktest = wfb.RealisticBacktest
calc_t3 = wfb.calc_t3
calc_atr = wfb.calc_atr
calc_adx = wfb.calc_adx
calc_wae = wfb.calc_wae
calc_rsi = wfb.calc_rsi
resample_to_1h = wfb.resample_to_1h
resample_to_4h = wfb.resample_to_4h


# =============================================================================
# OPTIMIZED BACKTEST ENGINE
# =============================================================================
class OptimizedBacktest(RealisticBacktest):
    def __init__(self,
                 initial_capital=100.0,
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
                 trail_mult_high=1.2):

        super().__init__(
            initial_capital=initial_capital,
            adx_threshold=adx_threshold_long,  # parent uses single threshold
            sl_atr_mult=sl_atr_mult,
            tp_atr_mult=tp_atr_mult,
            risk_per_trade=risk_per_trade,
            fee_rate=fee_rate,
            slippage=slippage,
            leverage=leverage
        )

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

    def run(self, df_15m):
        """Optimized run with additional filters"""

        # Create 1H and 4H data for HTF filters
        df_1h = resample_to_1h(df_15m)
        df_4h = resample_to_4h(df_15m)

        # Calculate 15m indicators
        c15 = df_15m['close']
        h15 = df_15m['high']
        l15 = df_15m['low']
        v15 = df_15m['volume']

        t3_15m = calc_t3(c15)
        adx_15m, pdi_15m, mdi_15m = calc_adx(h15, l15, c15)
        wae_15m, exp_15m = calc_wae(c15)
        atr_15m = calc_atr(h15, l15, c15)
        rsi_15m = calc_rsi(c15)
        vol_avg_15m = v15.rolling(20).mean()

        # Calculate 1H and 4H indicators
        t3_1h = calc_t3(df_1h['close'])
        t3_4h = calc_t3(df_4h['close'])

        # Main loop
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

            # Check position exit
            if self.position:
                self._check_exit(bar, ts)

            # Check entry (only if no position)
            if self.position is None:
                idx = i - 1  # CLOSED candle (no look-ahead)
                if idx < 50:
                    continue

                adx = adx_15m.iloc[idx]
                pdi = pdi_15m.iloc[idx]
                mdi = mdi_15m.iloc[idx]
                wae = wae_15m.iloc[idx]
                exp = exp_15m.iloc[idx]
                t3 = t3_15m.iloc[idx]
                close = c15.iloc[idx]
                atr = atr_15m.iloc[idx]
                rsi = rsi_15m.iloc[idx]
                vol = v15.iloc[idx]
                vol_avg = vol_avg_15m.iloc[idx]

                if pd.isna(adx) or pd.isna(atr) or pd.isna(t3) or pd.isna(rsi):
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
                    atr_avg_comp = atr_15m.iloc[max(0, idx-50):idx].mean()
                    atr_ratio_comp = (atr / atr_avg_comp) if (not pd.isna(atr_avg_comp) and atr_avg_comp > 0) else 1.0
                    weak_count = 0
                    if rsi < 20 or rsi > 80: weak_count += 1
                    if atr_ratio_comp > 1.5: weak_count += 1
                    if adx > 55: weak_count += 1
                    if di_spread < 18: weak_count += 1
                    composite_ok = weak_count < self.weak_signal_max

                # Entry price = NEXT bar open
                entry_price = bar['open']

                # LOSS STREAK CHECK - son N trade'in PnL'si çok kötüyse entry yapma
                loss_streak_ok = True
                if self.loss_streak_trades > 0 and len(self.trades) >= self.loss_streak_trades:
                    recent_trades = self.trades[-self.loss_streak_trades:]
                    recent_pnl_pct = sum(t.get('pnl_pct', 0) for t in recent_trades)
                    if recent_pnl_pct < self.loss_streak_pnl_pct:
                        loss_streak_ok = False

                # ============ LONG ENTRY (with optimization filters) ============
                if self.enable_longs:
                    adx_long_ok = adx >= self.adx_threshold_long
                    rsi_ok = rsi < self.rsi_long_max
                    vol_ok = (vol > vol_avg * self.volume_mult_long) if (self.volume_mult_long > 0 and not pd.isna(vol_avg)) else True

                    # ATR ratio filter for LONG (avoid high volatility entries)
                    atr_long_ok = True
                    if self.atr_ratio_max_long > 0:
                        atr_avg_val = atr_15m.iloc[max(0, idx-50):idx].mean()
                        if not pd.isna(atr_avg_val) and atr_avg_val > 0:
                            atr_long_ok = (atr / atr_avg_val) < self.atr_ratio_max_long

                    # Consecutive green candles for LONG momentum
                    cons_green_ok = True
                    if self.min_consecutive_green > 0:
                        cg = 0
                        for j in range(idx, max(idx - 10, 0), -1):
                            if c15.iloc[j] > df_15m['open'].iloc[j]:
                                cg += 1
                            else:
                                break
                        cons_green_ok = cg >= self.min_consecutive_green

                    if (trend_up and wae_bullish and wae_exploding and adx_long_ok
                        and h1_bullish and (not h4_bearish) and di_bullish
                        and rsi_ok and vol_ok and atr_long_ok and cons_green_ok
                        and di_spread_ok and adx_not_exhausted and composite_ok):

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
                    vol_short_ok = (vol > vol_avg * self.volume_mult_short) if (self.volume_mult_short > 0 and not pd.isna(vol_avg)) else True

                    # Consecutive red candles filter (momentum confirmation)
                    cons_red_ok = True
                    if self.min_consecutive_red > 0:
                        cons_red = 0
                        for j in range(idx, max(idx - 10, 0), -1):
                            if c15.iloc[j] < df_15m['open'].iloc[j]:
                                cons_red += 1
                            else:
                                break
                        cons_red_ok = cons_red >= self.min_consecutive_red

                    # ATR spike filter (avoid high volatility bounces)
                    atr_spike_ok = True
                    if self.atr_spike_max > 0:
                        atr_avg_val = atr_15m.iloc[max(0, idx-50):idx].mean()
                        if not pd.isna(atr_avg_val) and atr_avg_val > 0:
                            atr_spike_ok = (atr / atr_avg_val) < self.atr_spike_max

                    # ADX slope filter (avoid entering when ADX rising too fast = trend exhaustion)
                    adx_slope_ok = True
                    if self.adx_slope_max_short > 0 and idx >= 3:
                        adx_slope = adx - adx_15m.iloc[idx - 3]
                        adx_slope_ok = adx_slope < self.adx_slope_max_short

                    # Oversold RSI filter (avoid SHORT when RSI extremely low = bounce risk)
                    rsi_oversold_ok = True
                    if self.rsi_short_min_oversold > 0:
                        rsi_oversold_ok = rsi >= self.rsi_short_min_oversold

                    # ATR ratio filter for SHORT (avoid trend exhaustion = high volatility)
                    atr_short_ok = True
                    if self.atr_ratio_max_short > 0:
                        atr_avg_val = atr_15m.iloc[max(0, idx-50):idx].mean()
                        if not pd.isna(atr_avg_val) and atr_avg_val > 0:
                            atr_short_ok = (atr / atr_avg_val) < self.atr_ratio_max_short

                    if (trend_down and wae_bearish and wae_exploding and adx_short_ok
                        and h1_bearish and (not h4_bullish) and di_bearish
                        and rsi_short_ok and rsi_short_not_high and vol_short_ok
                        and cons_red_ok and atr_spike_ok and adx_slope_ok
                        and rsi_oversold_ok and atr_short_ok
                        and di_spread_ok and adx_not_exhausted and composite_ok):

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

        if pos['side'] == 'LONG':
            current_pnl_pct = (bar['high'] - pos['entry_price']) / pos['entry_price'] * 100
            unrealized_pnl_pct = (bar['close'] - pos['entry_price']) / pos['entry_price'] * 100
        else:
            current_pnl_pct = (pos['entry_price'] - bar['low']) / pos['entry_price'] * 100
            unrealized_pnl_pct = (pos['entry_price'] - bar['close']) / pos['entry_price'] * 100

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
                exit_price = bar['close']
                if pos['side'] == 'LONG':
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                else:
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'STALE', ts)
                return

        # MAX TIME (configurable)
        if pos['bars_in_trade'] >= self.max_bars:
            exit_price = bar['close']
            if pos['side'] == 'LONG':
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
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
                exit_price = bar['close']
                if pos['side'] == 'LONG':
                    pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                else:
                    pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'RETRACE', ts)
                return

        # EARLY EXIT
        if pos['bars_in_trade'] <= self.early_bars and current_pnl_pct < self.early_pnl_threshold:
            exit_price = bar['close']
            if pos['side'] == 'LONG':
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
            else:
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

        # DYNAMIC TRAILING
        if pos['highest_pnl'] >= self.trail_start:
            if pos['highest_pnl'] >= 5.0:
                trail_mult = self.trail_mult_high
            elif pos['highest_pnl'] >= 3.0:
                trail_mult = self.trail_mult_mid
            else:
                trail_mult = self.trail_mult_low

            trail_distance = pos['atr'] * trail_mult

            if pos['side'] == 'LONG':
                new_sl = bar['high'] - trail_distance
                pos['sl'] = max(pos['sl'], new_sl)
            else:
                new_sl = bar['low'] + trail_distance
                pos['sl'] = min(pos['sl'], new_sl)

        # BREAKEVEN
        if pos['highest_pnl'] >= self.breakeven_trigger:
            if pos['side'] == 'LONG':
                pos['sl'] = max(pos['sl'], pos['entry_price'] * 1.001)
            else:
                pos['sl'] = min(pos['sl'], pos['entry_price'] * 0.999)

        # Check SL/TP
        if pos['side'] == 'LONG':
            if bar['low'] <= pos['sl']:
                exit_price = pos['sl'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif bar['high'] >= pos['tp']:
                exit_price = pos['tp'] * (1 - self.slippage)
                pnl = (exit_price - pos['entry_price']) * pos['size'] * self.leverage
                self._close_position(exit_price, pnl, 'TP', ts)
        else:
            if bar['high'] >= pos['sl']:
                exit_price = pos['sl'] * (1 + self.slippage)
                pnl = (pos['entry_price'] - exit_price) * pos['size'] * self.leverage
                reason = 'BE' if pos['highest_pnl'] >= self.breakeven_trigger else ('TS' if pos['highest_pnl'] >= self.trail_start else 'SL')
                self._close_position(exit_price, pnl, reason, ts)
            elif bar['low'] <= pos['tp']:
                exit_price = pos['tp'] * (1 + self.slippage)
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
    
    # #1: +1424% PnL, 64.1% WR, 33.8% DD, PF=1.69
    "J1_best": {
        "adx_threshold_long": 35, "adx_threshold_short": 35,
        "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.0, "volume_mult_short": 0,
        "wae_strength_mult": 1.0, "enable_longs": True,
        "partial_close_pct": 2.0, "max_bars": 20,
        "min_consecutive_red": 1, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.5, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2, "stale_timeout_bars": 18, "stale_min_profit": 0.01,
    },
    
    # Entry Grid #8 (adx=30, DD=%21.4, tüm periodlar pozitif) + Exit optimized
    "J1_entry_optimized": {
        "adx_threshold_long": 30, "adx_threshold_short": 30,
        "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.5, "volume_mult_short": 0,
        "wae_strength_mult": 0.9, "enable_longs": True,
        "partial_close_pct": 2.0, "max_bars": 20,
        "min_consecutive_red": 0, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2,"stale_timeout_bars": 18, "stale_min_profit": 0.01,
        "partial_size": 0.6, "breakeven_trigger": 3.0,
    },

    # ── ESKİ REFERANS ──
    "I_combo_old": {
        "adx_threshold_long": 35, "adx_threshold_short": 35,
        "sl_atr_mult": 3.5, "tp_atr_mult": 3.0,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.0, "volume_mult_short": 0,
        "wae_strength_mult": 1.0, "enable_longs": True,
        "partial_close_pct": 2.2, "max_bars": 48,
        "min_consecutive_red": 1, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.5, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2, "stale_timeout_bars": 12, "stale_min_profit": 0.01,
    },

    "J1_entry_deneme": {
        "adx_threshold_long": 20, "adx_threshold_short": 20,
        "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.5, "volume_mult_short": 0,
        "wae_strength_mult": 0.9, "enable_longs": True,
        "partial_close_pct": 2.0, "max_bars": 56,
        "min_consecutive_red": 0, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2,"stale_timeout_bars": 18, "stale_min_profit": 0.01,
        "partial_size": 0.6, "breakeven_trigger": 3.0,
    },

    "J2_entry_optimize": {
        "adx_threshold_long": 15, "adx_threshold_short": 15,
        "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.5, "volume_mult_short": 0,
        "wae_strength_mult": 0.9, "enable_longs": True,
        "partial_close_pct": 2.0, "max_bars": 20,
        "min_consecutive_red": 0, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2,"stale_timeout_bars": 18, "stale_min_profit": 0.01,
        "partial_size": 0.6, "breakeven_trigger": 3.0,
        "early_pnl_threshold": -0.9,     
    }, 

    "J2_entry_optimizenin_optimizesi": {
        "adx_threshold_long": 15, "adx_threshold_short": 15,
        "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
        "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
        "volume_mult_long": 1.5, "volume_mult_short": 0,
        "wae_strength_mult": 0.9, "enable_longs": True,
        "partial_close_pct": 2.0, "max_bars": 20,
        "min_consecutive_red": 0, "min_consecutive_green": 0,
        "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
        "risk_per_trade": 0.2,"stale_timeout_bars": 18, "stale_min_profit": 0.01,
        "partial_size": 0.6, "breakeven_trigger": 3.0,
        "early_bars": 6,
        "early_pnl_threshold": -1.30
    }, 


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
    
    header = f"{'Preset':<18} {'Trades':>6} {'WR%':>6} {'PnL%':>9} {'DD%':>6} {'STALE':>6} {'SL':>4} {'EARLY':>6} {'TP':>4}"
    print(header)
    print("-" * 100)
    
    best_pnl = 0
    best_preset = ""
    all_results = {}
    
    for name, params in OPTIMIZATION_PRESETS.items():
        bt = OptimizedBacktest(**params)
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
        print(f"{name:<18} {result['total_trades']:>6} {result['win_rate']:>5.1f}% {result['total_pnl_pct']:>+8.1f}% {result['max_drawdown']:>5.1f}% {stale:>6} {sl:>4} {early:>6} {tp:>4}{marker}")
    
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
        for t in sorted(losses, key=lambda x: x['pnl']):
            f.write(f"{t['entry_time']},{t['exit_time']},{t['side']},{t['entry_price']:.4f},{t['exit_price']:.4f},{t['size']:.4f},{t['pnl']:.2f},{t['pnl_pct']:.2f}%,{t['reason']},{t['capital_after']:.2f}\n")
    print(f"Exported {len(losses)} losses to: {losses_file}")


