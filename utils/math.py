"""
Math Utilities Module

Technical indicator calculations and statistical utilities.
"""

from typing import List, Optional
import math


def sma(values: List[float], period: int) -> Optional[float]:
    """
    Calculate Simple Moving Average.
    
    Args:
        values: List of values
        period: SMA period
        
    Returns:
        SMA value or None if insufficient data
    """
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def ema(values: List[float], period: int) -> Optional[float]:
    """
    Calculate Exponential Moving Average.
    
    Args:
        values: List of values
        period: EMA period
        
    Returns:
        EMA value or None if insufficient data
    """
    if len(values) < period:
        return None
    
    multiplier = 2 / (period + 1)
    ema_value = sum(values[:period]) / period
    
    for value in values[period:]:
        ema_value = (value - ema_value) * multiplier + ema_value
    
    return ema_value


def rsi(prices: List[float], period: int = 14) -> Optional[float]:
    """
    Calculate Relative Strength Index.
    
    Args:
        prices: List of prices
        period: RSI period
        
    Returns:
        RSI value (0-100) or None
    """
    if len(prices) < period + 1:
        return None
    
    deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    
    if avg_loss == 0:
        return 100.0
    
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def bollinger_bands(
    prices: List[float],
    period: int = 20,
    num_std: float = 2.0
) -> Optional[tuple[float, float, float]]:
    """
    Calculate Bollinger Bands.
    
    Args:
        prices: List of prices
        period: Period for middle band (SMA)
        num_std: Number of standard deviations
        
    Returns:
        Tuple of (upper, middle, lower) bands or None
    """
    if len(prices) < period:
        return None
    
    middle = sma(prices, period)
    if middle is None:
        return None
    
    # Standard deviation
    variance = sum((p - middle) ** 2 for p in prices[-period:]) / period
    std = math.sqrt(variance)
    
    upper = middle + (num_std * std)
    lower = middle - (num_std * std)
    
    return upper, middle, lower


def atr(
    highs: List[float],
    lows: List[float],
    closes: List[float],
    period: int = 14
) -> Optional[float]:
    """
    Calculate Average True Range.
    
    Args:
        highs: List of high prices
        lows: List of low prices
        closes: List of close prices
        period: ATR period
        
    Returns:
        ATR value or None
    """
    if len(closes) < period + 1:
        return None
    
    true_ranges = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i-1]),
            abs(lows[i] - closes[i-1])
        )
        true_ranges.append(tr)
    
    return sum(true_ranges[-period:]) / period


def macd(
    prices: List[float],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> Optional[tuple[float, float, float]]:
    """
    Calculate MACD.
    
    Args:
        prices: List of prices
        fast_period: Fast EMA period
        slow_period: Slow EMA period
        signal_period: Signal line EMA period
        
    Returns:
        Tuple of (macd_line, signal_line, histogram) or None
    """
    if len(prices) < slow_period + signal_period:
        return None
    
    fast_ema = ema(prices, fast_period)
    slow_ema = ema(prices, slow_period)
    
    if fast_ema is None or slow_ema is None:
        return None
    
    macd_line = fast_ema - slow_ema
    
    # Calculate MACD history for signal line
    macd_values = []
    for i in range(slow_period, len(prices) + 1):
        fast = ema(prices[:i], fast_period)
        slow = ema(prices[:i], slow_period)
        if fast is not None and slow is not None:
            macd_values.append(fast - slow)
    
    if len(macd_values) < signal_period:
        return None
    
    signal_line = ema(macd_values, signal_period)
    
    if signal_line is None:
        return None
    
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def stochastic(
    highs: List[float],
    lows: List[float],
    closes: List[float],
    k_period: int = 14,
    d_period: int = 3
) -> Optional[tuple[float, float]]:
    """
    Calculate Stochastic Oscillator.
    
    Args:
        highs: List of high prices
        lows: List of low prices
        closes: List of close prices
        k_period: %K period
        d_period: %D period
        
    Returns:
        Tuple of (%K, %D) or None
    """
    if len(closes) < k_period + d_period:
        return None
    
    # Calculate %K values
    k_values = []
    for i in range(k_period - 1, len(closes)):
        highest = max(highs[i-k_period+1:i+1])
        lowest = min(lows[i-k_period+1:i+1])
        
        if highest == lowest:
            k = 50.0
        else:
            k = 100 * (closes[i] - lowest) / (highest - lowest)
        k_values.append(k)
    
    if len(k_values) < d_period:
        return None
    
    # %K is the latest value
    k = k_values[-1]
    
    # %D is SMA of %K
    d = sum(k_values[-d_period:]) / d_period
    
    return k, d


def standard_deviation(values: List[float]) -> float:
    """
    Calculate standard deviation.
    
    Args:
        values: List of values
        
    Returns:
        Standard deviation
    """
    if len(values) < 2:
        return 0.0
    
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def percent_change(old_value: float, new_value: float) -> float:
    """
    Calculate percentage change.
    
    Args:
        old_value: Previous value
        new_value: Current value
        
    Returns:
        Percentage change
    """
    if old_value == 0:
        return 0.0
    return ((new_value - old_value) / old_value) * 100


def round_to_tick(value: float, tick_size: float) -> float:
    """
    Round value to nearest tick size.
    
    Args:
        value: Value to round
        tick_size: Minimum tick size
        
    Returns:
        Rounded value
    """
    if tick_size == 0:
        return value
    return round(value / tick_size) * tick_size


def round_to_lot(quantity: float, lot_size: float) -> float:
    """
    Round quantity to nearest lot size.
    
    Args:
        quantity: Quantity to round
        lot_size: Minimum lot size
        
    Returns:
        Rounded quantity
    """
    if lot_size == 0:
        return quantity
    return math.floor(quantity / lot_size) * lot_size
