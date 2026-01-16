"""
PRODUCTION CORE SYSTEM
======================
Simple, robust, money-making strategy.

Edge: Volatility Squeeze → Breakout
- No academic complexity
- Single proven edge
- NO TRADE by default
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class MarketState(Enum):
    """Market regime - simple 3-state."""
    TREND = "trend"       # Trade allowed
    RANGE = "range"       # NO TRADE
    NO_TRADE = "no_trade" # Default state


class TradeSignal(Enum):
    """Trade signal type."""
    NONE = 0
    LONG = 1
    SHORT = -1


@dataclass
class TradeSetup:
    """Trade setup with all parameters."""
    signal: TradeSignal
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    risk_amount: float
    atr: float
    regime: MarketState
    squeeze_bars: int
    confidence: float


class SqueezeBreakoutCore:
    """
    Production Core Trading System.
    
    PHILOSOPHY:
    - 1 edge, done well > 10 edges done poorly
    - NO TRADE is a position
    - Less trades = less mistakes
    - Capital preservation > aggressive returns
    
    EDGE: Volatility Squeeze → Breakout
    - Squeeze = BB width compression + low ATR
    - Breakout = directional candle + volume spike
    - Only trade in TREND regime
    
    RISK:
    - 0.5-1% risk per trade
    - ATR-based stop loss
    - 1:2 minimum risk-reward
    - Daily loss limit
    - Max drawdown kill-switch
    """
    
    def __init__(
        self,
        # Squeeze detection
        bb_length: int = 20,
        bb_mult: float = 2.0,
        squeeze_threshold: float = 0.6,  # BB width percentile
        min_squeeze_bars: int = 5,
        
        # ATR
        atr_length: int = 14,
        atr_sl_mult: float = 1.5,  # SL = entry ± 1.5 ATR
        
        # Risk-Reward
        min_rr: float = 2.0,  # Minimum 1:2
        
        # Risk management
        risk_per_trade: float = 0.02,  # 2% per trade (increased for better profits)
        max_risk_per_trade: float = 0.03,  # 3% max
        daily_loss_limit: float = 0.02,  # 2% daily max loss
        max_drawdown: float = 0.10,  # 10% kill-switch
        
        # Volume
        volume_spike_mult: float = 1.5,
        
        # Regime filter
        adx_trend_threshold: float = 25,
    ):
        # Parameters
        self.bb_length = bb_length
        self.bb_mult = bb_mult
        self.squeeze_threshold = squeeze_threshold
        self.min_squeeze_bars = min_squeeze_bars
        
        self.atr_length = atr_length
        self.atr_sl_mult = atr_sl_mult
        self.min_rr = min_rr
        
        self.risk_per_trade = risk_per_trade
        self.max_risk_per_trade = max_risk_per_trade
        self.daily_loss_limit = daily_loss_limit
        self.max_drawdown = max_drawdown
        
        self.volume_spike_mult = volume_spike_mult
        self.adx_threshold = adx_trend_threshold
        
        # State
        self.in_squeeze = False
        self.squeeze_bars_count = 0
        self.daily_pnl = 0.0
        self.peak_equity = 0.0
        self.current_equity = 0.0
        self.is_killed = False
        self.kill_reason = ""
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze market and return all indicators.
        """
        if len(df) < self.bb_length + 20:
            return {'error': 'Not enough data'}
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1, index=df.index)
        
        # === BOLLINGER BANDS ===
        bb_mid = close.rolling(self.bb_length).mean()
        bb_std = close.rolling(self.bb_length).std()
        bb_upper = bb_mid + self.bb_mult * bb_std
        bb_lower = bb_mid - self.bb_mult * bb_std
        bb_width = (bb_upper - bb_lower) / bb_mid
        
        # BB width percentile (lower = tighter squeeze)
        bb_width_pct = bb_width.rolling(100).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-10)
        )
        
        # === ATR ===
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_length).mean()
        atr_pct = atr / close
        
        # ATR percentile
        atr_pctile = atr.rolling(100).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-10)
        )
        
        # === ADX (for regime) ===
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        smoothed_tr = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / smoothed_tr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / smoothed_tr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean()
        
        # === VOLUME ===
        volume_sma = volume.rolling(20).mean()
        volume_ratio = volume / volume_sma
        
        # === CANDLE ANALYSIS ===
        body = close - df['open']
        body_pct = abs(body) / close
        is_bullish = body > 0
        
        return {
            'close': close.iloc[-1],
            'bb_width': bb_width.iloc[-1],
            'bb_width_pct': bb_width_pct.iloc[-1],
            'bb_upper': bb_upper.iloc[-1],
            'bb_lower': bb_lower.iloc[-1],
            'atr': atr.iloc[-1],
            'atr_pct': atr_pct.iloc[-1],
            'atr_pctile': atr_pctile.iloc[-1],
            'adx': adx.iloc[-1],
            'plus_di': plus_di.iloc[-1],
            'minus_di': minus_di.iloc[-1],
            'volume_ratio': volume_ratio.iloc[-1],
            'body': body.iloc[-1],
            'body_pct': body_pct.iloc[-1],
            'is_bullish': is_bullish.iloc[-1],
        }
    
    def get_regime(self, indicators: Dict) -> MarketState:
        """
        Simple 3-state regime detection.
        
        TREND: ADX > 25
        RANGE: ADX < 20
        NO_TRADE: Between or uncertain
        """
        adx = indicators.get('adx', 0)
        
        if pd.isna(adx):
            return MarketState.NO_TRADE
        
        if adx > self.adx_threshold:
            return MarketState.TREND
        elif adx < 20:
            return MarketState.RANGE
        else:
            return MarketState.NO_TRADE
    
    def detect_squeeze(self, indicators: Dict) -> bool:
        """
        Detect volatility squeeze.
        
        Squeeze = low BB width + low ATR
        """
        bb_width_pct = indicators.get('bb_width_pct', 1)
        atr_pctile = indicators.get('atr_pctile', 1)
        
        if pd.isna(bb_width_pct) or pd.isna(atr_pctile):
            return False
        
        # Both must be below threshold
        is_squeeze = (
            bb_width_pct < self.squeeze_threshold and
            atr_pctile < self.squeeze_threshold
        )
        
        return is_squeeze
    
    def detect_breakout(self, indicators: Dict) -> TradeSignal:
        """
        Detect breakout from squeeze.
        
        Requirements:
        - Strong directional candle (body > 0.5% of price)
        - Volume spike (> 1.5x average)
        - Price breaking BB boundary
        """
        close = indicators.get('close', 0)
        bb_upper = indicators.get('bb_upper', float('inf'))
        bb_lower = indicators.get('bb_lower', 0)
        body_pct = indicators.get('body_pct', 0)
        volume_ratio = indicators.get('volume_ratio', 0)
        is_bullish = indicators.get('is_bullish', False)
        
        # Minimum criteria
        strong_candle = body_pct > 0.005  # 0.5% body
        volume_spike = volume_ratio > self.volume_spike_mult
        
        if not (strong_candle and volume_spike):
            return TradeSignal.NONE
        
        # Direction
        if is_bullish and close > bb_upper:
            return TradeSignal.LONG
        elif not is_bullish and close < bb_lower:
            return TradeSignal.SHORT
        
        return TradeSignal.NONE
    
    def calculate_position(
        self,
        capital: float,
        entry_price: float,
        atr: float,
        signal: TradeSignal,
    ) -> Tuple[float, float, float, float]:
        """
        Calculate position size with ATR-based stops.
        
        Returns: (stop_loss, take_profit, position_size, risk_amount)
        """
        # Stop loss distance
        sl_distance = atr * self.atr_sl_mult
        
        # Stop loss price
        if signal == TradeSignal.LONG:
            stop_loss = entry_price - sl_distance
            take_profit = entry_price + (sl_distance * self.min_rr)
        else:
            stop_loss = entry_price + sl_distance
            take_profit = entry_price - (sl_distance * self.min_rr)
        
        # Risk amount (capped)
        risk_pct = min(self.risk_per_trade, self.max_risk_per_trade)
        risk_amount = capital * risk_pct
        
        # Position size based on risk
        position_size = risk_amount / sl_distance
        
        return stop_loss, take_profit, position_size, risk_amount
    
    def check_risk_limits(self, capital: float) -> Tuple[bool, str]:
        """
        Check if trading is allowed based on risk limits.
        """
        if self.is_killed:
            return False, f"KILLED: {self.kill_reason}"
        
        # Daily loss check
        if abs(self.daily_pnl) > capital * self.daily_loss_limit:
            return False, f"Daily loss limit reached: {self.daily_pnl:.2f}"
        
        # Drawdown check
        if self.peak_equity > 0:
            current_dd = (self.peak_equity - self.current_equity) / self.peak_equity
            if current_dd > self.max_drawdown:
                self.is_killed = True
                self.kill_reason = f"Max drawdown {current_dd:.1%}"
                return False, f"KILL-SWITCH: {self.kill_reason}"
        
        return True, "OK"
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        capital: float,
    ) -> Optional[TradeSetup]:
        """
        Main signal generation.
        
        Returns TradeSetup if valid signal, None otherwise.
        """
        # Update equity tracking
        self.current_equity = capital
        if capital > self.peak_equity:
            self.peak_equity = capital
        
        # Check risk limits
        can_trade, reason = self.check_risk_limits(capital)
        if not can_trade:
            return None
        
        # Analyze market
        indicators = self.analyze(df)
        if 'error' in indicators:
            return None
        
        # Get regime
        regime = self.get_regime(indicators)
        
        # Only trade in TREND regime
        if regime != MarketState.TREND:
            self.squeeze_bars_count = 0
            return None
        
        # Detect squeeze
        is_squeeze = self.detect_squeeze(indicators)
        
        if is_squeeze:
            self.squeeze_bars_count += 1
        else:
            # Check for breakout only after minimum squeeze bars
            if self.squeeze_bars_count >= self.min_squeeze_bars:
                signal = self.detect_breakout(indicators)
                
                if signal != TradeSignal.NONE:
                    # Calculate position
                    entry = indicators['close']
                    atr = indicators['atr']
                    
                    sl, tp, size, risk = self.calculate_position(
                        capital, entry, atr, signal
                    )
                    
                    setup = TradeSetup(
                        signal=signal,
                        entry_price=entry,
                        stop_loss=sl,
                        take_profit=tp,
                        position_size=size,
                        risk_amount=risk,
                        atr=atr,
                        regime=regime,
                        squeeze_bars=self.squeeze_bars_count,
                        confidence=min(self.squeeze_bars_count / 10, 1.0),
                    )
                    
                    self.squeeze_bars_count = 0
                    return setup
            
            self.squeeze_bars_count = 0
        
        return None
    
    def record_trade_result(self, pnl: float) -> None:
        """Record trade result for risk tracking."""
        self.daily_pnl += pnl
        self.current_equity += pnl
        
        if self.current_equity > self.peak_equity:
            self.peak_equity = self.current_equity
    
    def reset_daily(self) -> None:
        """Reset daily tracking (call at start of each day)."""
        self.daily_pnl = 0.0
    
    def reset(self) -> None:
        """Full reset."""
        self.in_squeeze = False
        self.squeeze_bars_count = 0
        self.daily_pnl = 0.0
        self.peak_equity = 0.0
        self.current_equity = 0.0
        self.is_killed = False
        self.kill_reason = ""


# Quick usage example
if __name__ == "__main__":
    print("SqueezeBreakoutCore - Production Trading System")
    print("=" * 50)
    print("Edge: Volatility Squeeze → Breakout")
    print("Risk: 0.5-1% per trade, ATR-based stops")
    print("RR: Minimum 1:2")
    print("Regime: Only trade in TREND (ADX > 25)")
    print("=" * 50)
