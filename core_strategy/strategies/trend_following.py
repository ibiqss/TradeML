# -*- coding: utf-8 -*-
"""
Trend Following Strategy - 1h Only

Optimized for 1h timeframe. 15m proven unprofitable.
Best params: ATR=1.0, R:R=2.0, PF=2.08, Win=57%
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal
from core_strategy.premium_stop_loss import PremiumStopLossManager


class TrendFollowingStrategy(StrategyBase):
    """
    Simple Trend Following Strategy.
    
    Logic:
    1. Determine trend on 1h (EMA 20/50 alignment)
    2. Enter on 15m when price breaks recent high/low
    3. Stop loss below recent swing
    4. Take profit at 2R
    
    This is a proven, simple approach for crypto.
    """
    
    DEFAULT_PARAMS = {
        "ema_fast": 20,
        "ema_slow": 50,
        "breakout_lookback": 10,
        "atr_period": 14,
        "atr_sl_mult": 1.0,
        "risk_reward": 2.0,
        # RSI filter
        "rsi_filter_enabled": True,
        "rsi_period": 14,
        "rsi_long_max": 80,
        "rsi_short_min": 20,
        # Partial TP
        "partial_tp_enabled": True,
        "partial_tp_pct": 0.5,
        "partial_tp_r": 1.0,
        # Phase 2-D: Market Regime (ADX) - DISABLED, too aggressive
        "regime_filter_enabled": False,
        "adx_period": 14,
        "adx_trend_threshold": 25,
        "adx_range_threshold": 20,
        # Phase 2-F: Session Filter - DISABLED, too aggressive
        "session_filter_enabled": False,
        "active_sessions": ["us", "eu"],
        # Phase 3-I: Funding Rate Filter
        "funding_filter_enabled": True,
        "funding_long_max": 0.0005,   # Don't long if funding > 0.05%
        "funding_short_min": -0.0005, # Don't short if funding < -0.05%
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
        
        # Premium stop loss manager
        self.sl_manager = PremiumStopLossManager(
            max_loss_pct=0.005,      # 0.5% max loss per trade
            initial_atr_mult=self.params.get('atr_sl_mult', 1.2),
            min_rr_ratio=self.params.get('risk_reward', 2.5),
            trailing_after_r=1.0,
        )
    
    def get_name(self) -> str:
        return "trend_following"
    
    def _get_trend(self, df: pd.DataFrame) -> str:
        """Determine trend direction."""
        ema_fast = df['close'].ewm(span=self.params["ema_fast"], adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.params["ema_slow"], adjust=False).mean()
        
        if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
            return "UP"
        elif ema_fast.iloc[-1] < ema_slow.iloc[-1]:
            return "DOWN"
        return "NEUTRAL"
    
    def _get_swing_high(self, df: pd.DataFrame, lookback: int) -> float:
        """Get recent swing high."""
        return df['high'].iloc[-lookback-1:-1].max()
    
    def _get_swing_low(self, df: pd.DataFrame, lookback: int) -> float:
        """Get recent swing low."""
        return df['low'].iloc[-lookback-1:-1].min()
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ADX for market regime detection."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        plus_dm = high.diff()
        minus_dm = low.diff().abs() * -1
        
        plus_dm = plus_dm.where((plus_dm > minus_dm.abs()) & (plus_dm > 0), 0)
        minus_dm = minus_dm.abs().where((minus_dm.abs() > plus_dm) & (minus_dm < 0), 0)
        
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 0.0001))
        adx = dx.rolling(period).mean()
        
        return adx.iloc[-1] if not np.isnan(adx.iloc[-1]) else 0
    
    def _is_active_session(self, df: pd.DataFrame) -> bool:
        """Check if current time is in active trading session."""
        if not self.params.get("session_filter_enabled", True):
            return True
        
        # Get last candle timestamp
        if hasattr(df.index, 'hour'):
            hour = df.index[-1].hour
        else:
            from datetime import datetime
            hour = datetime.utcnow().hour
        
        active = self.params.get("active_sessions", ["us", "eu"])
        
        # Session definitions (UTC)
        sessions = {
            "us": range(13, 21),   # 13:00-20:00 UTC (NY open)
            "eu": range(7, 16),    # 07:00-15:00 UTC (London)
            "asia": range(0, 9),   # 00:00-08:00 UTC (Tokyo/HK)
        }
        
        for session in active:
            if hour in sessions.get(session, []):
                return True
        
        return False
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT",
        htf_df: pd.DataFrame = None,  # Higher timeframe for trend
        funding_rate: float = 0.0     # Phase 3-I: Funding rate
    ) -> Optional[TradeSetup]:
        """Generate signal based on trend and breakout."""
        
        if len(df) < self.params["ema_slow"] + 20:
            return None
        
        # Phase 2-D: Market Regime Filter (ADX)
        if self.params.get("regime_filter_enabled", True):
            adx = self._calculate_adx(df, self.params.get("adx_period", 14))
            # Skip ranging markets (ADX < 20)
            if adx < self.params.get("adx_range_threshold", 20):
                return None
        
        # Phase 2-F: Session Filter
        if not self._is_active_session(df):
            return None
        
        # Use HTF for trend if provided, otherwise use current df
        trend_df = htf_df if htf_df is not None else df
        trend = self._get_trend(trend_df)
        
        if trend == "NEUTRAL":
            return None
        
        current_price = df['close'].iloc[-1]
        lookback = self.params["breakout_lookback"]
        
        swing_high = self._get_swing_high(df, lookback)
        swing_low = self._get_swing_low(df, lookback)
        
        # Calculate ATR for stops
        atr = self.get_atr(df, self.params["atr_period"])
        
        signal = None
        direction = None
        
        # LONG: Uptrend + price breaks above swing high
        if trend == "UP" and current_price > swing_high:
            signal = TradeSignal.LONG
            direction = 'long'
        
        # SHORT: Downtrend + price breaks below swing low
        elif trend == "DOWN" and current_price < swing_low:
            signal = TradeSignal.SHORT
            direction = 'short'
        
        if signal is None:
            return None
        
        # Phase 3-I: Funding Rate Filter
        if self.params.get("funding_filter_enabled", True) and funding_rate != 0:
            # Don't long when funding is too high (crowded long)
            if direction == 'long' and funding_rate > self.params.get("funding_long_max", 0.0005):
                return None
            # Don't short when funding is too negative (crowded short)
            if direction == 'short' and funding_rate < self.params.get("funding_short_min", -0.0005):
                return None
        
        # RSI filter (Phase 1 optimization)
        if self.params.get("rsi_filter_enabled", True):
            rsi = self._calculate_rsi(df['close'], self.params.get("rsi_period", 14))
            
            # Don't buy when overbought
            if direction == 'long' and rsi > self.params.get("rsi_long_max", 70):
                return None
            
            # Don't short when oversold
            if direction == 'short' and rsi < self.params.get("rsi_short_min", 30):
                return None
        
        # Volume confirmation
        vol_avg = df['volume'].rolling(20).mean().iloc[-1]
        if df['volume'].iloc[-1] < vol_avg * 0.8:
            return None  # Low volume breakout
        
        # Calculate premium stop loss levels
        stop_level = self.sl_manager.calculate_stop_loss(
            entry_price=current_price,
            balance=balance,
            atr=atr,
            direction=direction,
            df=df,
        )
        
        stop_loss = stop_level.initial_stop
        take_profit = current_price + (current_price - stop_loss) * self.params["risk_reward"] if direction == 'long' else current_price - (stop_loss - current_price) * self.params["risk_reward"]
        
        # Position size with hard max loss limit
        position_size = self.sl_manager.get_position_size(
            balance=balance,
            entry_price=current_price,
            stop_loss=stop_loss,
            leverage=1,
        )
        
        # Confidence based on trend strength
        ema_fast = df['close'].ewm(span=self.params["ema_fast"], adjust=False).mean().iloc[-1]
        ema_slow = df['close'].ewm(span=self.params["ema_slow"], adjust=False).mean().iloc[-1]
        trend_strength = abs(ema_fast - ema_slow) / current_price
        
        confidence = min(0.85, 0.55 + trend_strength * 100)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "trend": trend,
                "swing_high": swing_high,
                "swing_low": swing_low,
                "atr": atr,
                "volume_ratio": df['volume'].iloc[-1] / vol_avg,
                "max_loss_usd": stop_level.max_loss_usd,
                "breakeven_price": stop_level.breakeven_price,
                "time_exit": stop_level.time_exit.isoformat(),
            }
        )


class PullbackStrategy(StrategyBase):
    """
    Pullback Entry Strategy.
    
    Logic:
    1. Determine trend on 1h (EMA alignment)
    2. Wait for pullback to EMA20 on 15m
    3. Enter when RSI oversold/overbought in trend direction
    4. Tight stop, 2R target
    """
    
    DEFAULT_PARAMS = {
        "ema_fast": 20,
        "ema_slow": 50,
        "pullback_ema": 20,         # Pullback to this EMA
        "rsi_period": 14,
        "rsi_oversold": 40,         # Less extreme for pullbacks
        "rsi_overbought": 60,
        "atr_period": 14,
        "atr_sl_mult": 1.0,
        "risk_reward": 2.0,
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "pullback"
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def _get_trend(self, df: pd.DataFrame) -> str:
        ema_fast = df['close'].ewm(span=self.params["ema_fast"], adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.params["ema_slow"], adjust=False).mean()
        
        if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
            return "UP"
        elif ema_fast.iloc[-1] < ema_slow.iloc[-1]:
            return "DOWN"
        return "NEUTRAL"
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT",
        htf_df: pd.DataFrame = None
    ) -> Optional[TradeSetup]:
        """Generate signal based on trend pullback."""
        
        if len(df) < self.params["ema_slow"] + 20:
            return None
        
        trend_df = htf_df if htf_df is not None else df
        trend = self._get_trend(trend_df)
        
        if trend == "NEUTRAL":
            return None
        
        current_price = df['close'].iloc[-1]
        ema_pullback = df['close'].ewm(span=self.params["pullback_ema"], adjust=False).mean().iloc[-1]
        rsi = self._calculate_rsi(df['close'], self.params["rsi_period"])
        
        # Check if price near pullback EMA
        ema_distance = abs(current_price - ema_pullback) / current_price
        if ema_distance > 0.005:  # More than 0.5% away from EMA
            return None
        
        atr = self.get_atr(df, self.params["atr_period"])
        signal = None
        
        # LONG: Uptrend, pulled back to EMA, RSI oversold
        if trend == "UP" and rsi < self.params["rsi_oversold"]:
            signal = TradeSignal.LONG
            sl_distance = atr * self.params["atr_sl_mult"]
            stop_loss = current_price - sl_distance
            take_profit = current_price + sl_distance * self.params["risk_reward"]
        
        # SHORT: Downtrend, pulled back to EMA, RSI overbought
        elif trend == "DOWN" and rsi > self.params["rsi_overbought"]:
            signal = TradeSignal.SHORT
            sl_distance = atr * self.params["atr_sl_mult"]
            stop_loss = current_price + sl_distance
            take_profit = current_price - sl_distance * self.params["risk_reward"]
        
        if signal is None:
            return None
        
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.01,
            leverage=1
        )
        
        confidence = 0.65 + min(0.2, abs(50 - rsi) / 100)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "trend": trend,
                "rsi": rsi,
                "ema_distance": ema_distance,
                "atr": atr,
            }
        )


def get_trend_following_strategy() -> TrendFollowingStrategy:
    return TrendFollowingStrategy()


def get_pullback_strategy() -> PullbackStrategy:
    return PullbackStrategy()
