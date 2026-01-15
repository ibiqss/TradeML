"""
Market Microstructure Analysis

Volume Profile, Support/Resistance Detection, and Order Flow Analysis.

Features:
- Volume Profile with HVN/LVN detection
- Dynamic Support/Resistance zones
- Order flow imbalance detection
- Large order detection
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class PriceLevel:
    """Represents a significant price level."""
    price: float
    volume: float
    level_type: str  # 'support', 'resistance', 'hvn', 'lvn'
    strength: float  # 0-1 strength score
    touches: int = 0
    last_touch: Optional[datetime] = None


@dataclass
class VolumeProfileResult:
    """Result of volume profile analysis."""
    poc: float  # Point of Control (highest volume price)
    value_area_high: float
    value_area_low: float
    high_volume_nodes: List[PriceLevel]
    low_volume_nodes: List[PriceLevel]
    profile: Dict[float, float]  # price -> volume


@dataclass
class OrderFlowAnalysis:
    """Order flow analysis result."""
    buy_volume: float
    sell_volume: float
    imbalance_ratio: float  # >1 = bullish, <1 = bearish
    large_orders_detected: int
    aggressive_buy_ratio: float
    trend_bias: str  # 'bullish', 'bearish', 'neutral'


class VolumeProfile:
    """
    Volume Profile Analysis.
    
    Calculates volume distribution at price levels to identify:
    - Point of Control (POC): Price with most volume
    - Value Area (VA): 70% of volume range
    - High Volume Nodes (HVN): Potential S/R levels
    - Low Volume Nodes (LVN): Potential breakout zones
    """
    
    def __init__(self, num_bins: int = 50, value_area_pct: float = 0.7):
        self.num_bins = num_bins
        self.value_area_pct = value_area_pct
    
    def calculate(self, df: pd.DataFrame) -> VolumeProfileResult:
        """
        Calculate volume profile from OHLCV data.
        
        Args:
            df: DataFrame with 'high', 'low', 'close', 'volume' columns
            
        Returns:
            VolumeProfileResult with POC, VA, HVN, LVN
        """
        # Price range
        price_min = df['low'].min()
        price_max = df['high'].max()
        price_range = price_max - price_min
        
        if price_range == 0:
            price_range = 1
        
        bin_size = price_range / self.num_bins
        
        # Calculate volume at each price level
        profile = {price_min + i * bin_size: 0.0 for i in range(self.num_bins)}
        
        for _, row in df.iterrows():
            # Distribute volume across the candle's price range
            candle_low = row['low']
            candle_high = row['high']
            candle_volume = row['volume']
            
            for price_level in profile.keys():
                if candle_low <= price_level <= candle_high:
                    # Volume weighted by how much of candle is at this level
                    profile[price_level] += candle_volume / max(1, (candle_high - candle_low) / bin_size)
        
        # Find POC (Point of Control)
        poc = max(profile, key=profile.get)
        
        # Calculate Value Area (70% of volume)
        total_volume = sum(profile.values())
        target_volume = total_volume * self.value_area_pct
        
        sorted_by_volume = sorted(profile.items(), key=lambda x: x[1], reverse=True)
        cumulative = 0
        value_area_prices = []
        
        for price, vol in sorted_by_volume:
            cumulative += vol
            value_area_prices.append(price)
            if cumulative >= target_volume:
                break
        
        value_area_high = max(value_area_prices)
        value_area_low = min(value_area_prices)
        
        # Identify HVN and LVN
        volume_threshold_high = np.percentile(list(profile.values()), 80)
        volume_threshold_low = np.percentile(list(profile.values()), 20)
        
        hvn = []
        lvn = []
        
        for price, volume in profile.items():
            if volume >= volume_threshold_high:
                hvn.append(PriceLevel(
                    price=price,
                    volume=volume,
                    level_type='hvn',
                    strength=min(1.0, volume / (volume_threshold_high * 1.5))
                ))
            elif volume <= volume_threshold_low and volume > 0:
                lvn.append(PriceLevel(
                    price=price,
                    volume=volume,
                    level_type='lvn',
                    strength=1.0 - (volume / volume_threshold_low) if volume_threshold_low > 0 else 0.5
                ))
        
        return VolumeProfileResult(
            poc=poc,
            value_area_high=value_area_high,
            value_area_low=value_area_low,
            high_volume_nodes=hvn,
            low_volume_nodes=lvn,
            profile=profile
        )
    
    def get_nearest_levels(
        self, 
        current_price: float, 
        result: VolumeProfileResult,
        num_levels: int = 3
    ) -> Dict[str, List[PriceLevel]]:
        """Get nearest support and resistance levels."""
        support = []
        resistance = []
        
        for node in result.high_volume_nodes:
            if node.price < current_price:
                support.append(node)
            else:
                resistance.append(node)
        
        # Sort by distance
        support.sort(key=lambda x: current_price - x.price)
        resistance.sort(key=lambda x: x.price - current_price)
        
        return {
            'support': support[:num_levels],
            'resistance': resistance[:num_levels]
        }


class SupportResistanceDetector:
    """
    Dynamic Support/Resistance Detection.
    
    Uses multiple methods:
    - Swing highs/lows
    - Volume clusters
    - Price congestion zones
    """
    
    def __init__(self, lookback: int = 50, touch_tolerance: float = 0.002):
        self.lookback = lookback
        self.touch_tolerance = touch_tolerance  # 0.2% tolerance
    
    def detect_swing_levels(self, df: pd.DataFrame, window: int = 5) -> List[PriceLevel]:
        """Detect swing highs and lows as S/R levels."""
        levels = []
        
        highs = df['high'].values
        lows = df['low'].values
        
        for i in range(window, len(df) - window):
            # Swing high
            if highs[i] == max(highs[i-window:i+window+1]):
                levels.append(PriceLevel(
                    price=highs[i],
                    volume=df['volume'].iloc[i],
                    level_type='resistance',
                    strength=0.5,
                    touches=1,
                    last_touch=df.index[i] if hasattr(df.index[i], 'timestamp') else None
                ))
            
            # Swing low
            if lows[i] == min(lows[i-window:i+window+1]):
                levels.append(PriceLevel(
                    price=lows[i],
                    volume=df['volume'].iloc[i],
                    level_type='support',
                    strength=0.5,
                    touches=1,
                    last_touch=df.index[i] if hasattr(df.index[i], 'timestamp') else None
                ))
        
        return self._merge_close_levels(levels)
    
    def _merge_close_levels(self, levels: List[PriceLevel]) -> List[PriceLevel]:
        """Merge levels that are very close together."""
        if not levels:
            return []
        
        sorted_levels = sorted(levels, key=lambda x: x.price)
        merged = [sorted_levels[0]]
        
        for level in sorted_levels[1:]:
            last = merged[-1]
            
            # Check if within tolerance
            if abs(level.price - last.price) / last.price < self.touch_tolerance:
                # Merge: increase strength and touches
                last.touches += level.touches
                last.strength = min(1.0, last.strength + 0.1)
                last.volume += level.volume
            else:
                merged.append(level)
        
        return merged
    
    def count_touches(self, df: pd.DataFrame, levels: List[PriceLevel]) -> List[PriceLevel]:
        """Count how many times price touched each level."""
        for level in levels:
            touches = 0
            
            for _, row in df.iterrows():
                # Check if price touched level within tolerance
                if (abs(row['high'] - level.price) / level.price < self.touch_tolerance or
                    abs(row['low'] - level.price) / level.price < self.touch_tolerance):
                    touches += 1
            
            level.touches = touches
            level.strength = min(1.0, touches / 10)  # More touches = stronger level
        
        return sorted(levels, key=lambda x: x.strength, reverse=True)
    
    def get_key_levels(self, df: pd.DataFrame, num_levels: int = 5) -> Dict[str, List[PriceLevel]]:
        """Get the most significant S/R levels."""
        swing_levels = self.detect_swing_levels(df)
        swing_levels = self.count_touches(df, swing_levels)
        
        current_price = df['close'].iloc[-1]
        
        support = [l for l in swing_levels if l.price < current_price]
        resistance = [l for l in swing_levels if l.price > current_price]
        
        return {
            'support': sorted(support, key=lambda x: x.strength, reverse=True)[:num_levels],
            'resistance': sorted(resistance, key=lambda x: x.strength, reverse=True)[:num_levels]
        }


class OrderFlowAnalyzer:
    """
    Order Flow Analysis.
    
    Analyzes volume and price action to detect:
    - Buy/sell imbalance
    - Large order detection
    - Aggressive vs passive orders
    """
    
    def __init__(self, large_order_threshold: float = 3.0):
        self.large_order_threshold = large_order_threshold  # 3x average
    
    def analyze(self, df: pd.DataFrame) -> OrderFlowAnalysis:
        """
        Analyze order flow from OHLCV data.
        
        Uses price action to infer buy/sell pressure.
        """
        df = df.copy()
        
        # Estimate buy/sell volume based on candle close position
        # Close > Open = buying pressure, Close < Open = selling pressure
        df['body'] = df['close'] - df['open']
        df['range'] = df['high'] - df['low']
        
        # Buy volume: proportion of volume that's buying
        df['buy_ratio'] = (df['close'] - df['low']) / (df['range'] + 1e-10)
        df['buy_volume'] = df['volume'] * df['buy_ratio']
        df['sell_volume'] = df['volume'] * (1 - df['buy_ratio'])
        
        total_buy = df['buy_volume'].sum()
        total_sell = df['sell_volume'].sum()
        
        imbalance = total_buy / total_sell if total_sell > 0 else 1.0
        
        # Detect large orders
        avg_volume = df['volume'].mean()
        large_orders = (df['volume'] > avg_volume * self.large_order_threshold).sum()
        
        # Aggressive buy ratio (close near high)
        df['aggressive_buy'] = (df['close'] - df['open']) / (df['range'] + 1e-10)
        aggressive_ratio = df['aggressive_buy'].mean()
        
        # Trend bias
        if imbalance > 1.2:
            bias = 'bullish'
        elif imbalance < 0.8:
            bias = 'bearish'
        else:
            bias = 'neutral'
        
        return OrderFlowAnalysis(
            buy_volume=total_buy,
            sell_volume=total_sell,
            imbalance_ratio=imbalance,
            large_orders_detected=int(large_orders),
            aggressive_buy_ratio=aggressive_ratio,
            trend_bias=bias
        )
    
    def get_volume_delta(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate cumulative volume delta."""
        df = df.copy()
        
        df['buy_ratio'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        df['delta'] = df['volume'] * (2 * df['buy_ratio'] - 1)
        
        return df['delta'].rolling(period).sum()


class MarketMicrostructure:
    """
    Combined Market Microstructure Analysis.
    
    Integrates Volume Profile, S/R Detection, and Order Flow.
    """
    
    def __init__(self):
        self.volume_profile = VolumeProfile()
        self.sr_detector = SupportResistanceDetector()
        self.order_flow = OrderFlowAnalyzer()
    
    def full_analysis(self, df: pd.DataFrame) -> Dict:
        """Run complete microstructure analysis."""
        current_price = df['close'].iloc[-1]
        
        # Volume Profile
        vp_result = self.volume_profile.calculate(df)
        nearest_levels = self.volume_profile.get_nearest_levels(current_price, vp_result)
        
        # S/R Levels
        sr_levels = self.sr_detector.get_key_levels(df)
        
        # Order Flow
        of_result = self.order_flow.analyze(df)
        volume_delta = self.order_flow.get_volume_delta(df)
        
        return {
            'current_price': current_price,
            'volume_profile': {
                'poc': vp_result.poc,
                'value_area': (vp_result.value_area_low, vp_result.value_area_high),
                'hvn_count': len(vp_result.high_volume_nodes),
                'lvn_count': len(vp_result.low_volume_nodes),
            },
            'support_resistance': {
                'nearest_support': [l.price for l in (nearest_levels['support'] + sr_levels['support'])[:3]],
                'nearest_resistance': [l.price for l in (nearest_levels['resistance'] + sr_levels['resistance'])[:3]],
            },
            'order_flow': {
                'imbalance': of_result.imbalance_ratio,
                'bias': of_result.trend_bias,
                'large_orders': of_result.large_orders_detected,
                'volume_delta': volume_delta.iloc[-1] if len(volume_delta) > 0 else 0,
            }
        }
    
    def should_avoid_entry(self, df: pd.DataFrame, side: str) -> Tuple[bool, str]:
        """
        Check if entry should be avoided based on microstructure.
        
        Returns:
            (should_avoid, reason)
        """
        analysis = self.full_analysis(df)
        current = analysis['current_price']
        
        # Check if near strong resistance (for longs)
        if side == 'long':
            for res in analysis['support_resistance']['nearest_resistance']:
                distance_pct = (res - current) / current
                if 0 < distance_pct < 0.005:  # Within 0.5%
                    return True, f"Near resistance @ {res:.2f}"
        
        # Check if near strong support (for shorts)
        if side == 'short':
            for sup in analysis['support_resistance']['nearest_support']:
                distance_pct = (current - sup) / current
                if 0 < distance_pct < 0.005:
                    return True, f"Near support @ {sup:.2f}"
        
        # Check order flow against trade direction
        bias = analysis['order_flow']['bias']
        if side == 'long' and bias == 'bearish':
            return True, "Order flow bearish"
        if side == 'short' and bias == 'bullish':
            return True, "Order flow bullish"
        
        return False, ""
    
    def get_summary_report(self, df: pd.DataFrame) -> str:
        """Get formatted analysis report."""
        analysis = self.full_analysis(df)
        
        report = """
╔══════════════════════════════════════════════════════════════╗
║           MARKET MICROSTRUCTURE ANALYSIS                     ║
╠══════════════════════════════════════════════════════════════╣
"""
        report += f"║  Current Price:      ${analysis['current_price']:,.2f}\n"
        report += "╠══════════════════════════════════════════════════════════════╣\n"
        report += "║  VOLUME PROFILE                                              ║\n"
        report += f"║  POC:                ${analysis['volume_profile']['poc']:,.2f}\n"
        report += f"║  Value Area:         ${analysis['volume_profile']['value_area'][0]:,.2f} - ${analysis['volume_profile']['value_area'][1]:,.2f}\n"
        report += f"║  HVN Zones:          {analysis['volume_profile']['hvn_count']}\n"
        report += f"║  LVN Zones:          {analysis['volume_profile']['lvn_count']}\n"
        report += "╠══════════════════════════════════════════════════════════════╣\n"
        report += "║  SUPPORT/RESISTANCE                                          ║\n"
        
        for i, sup in enumerate(analysis['support_resistance']['nearest_support'][:3], 1):
            report += f"║  Support {i}:          ${sup:,.2f}\n"
        for i, res in enumerate(analysis['support_resistance']['nearest_resistance'][:3], 1):
            report += f"║  Resistance {i}:       ${res:,.2f}\n"
        
        report += "╠══════════════════════════════════════════════════════════════╣\n"
        report += "║  ORDER FLOW                                                  ║\n"
        report += f"║  Imbalance:          {analysis['order_flow']['imbalance']:.2f}x\n"
        report += f"║  Bias:               {analysis['order_flow']['bias'].upper()}\n"
        report += f"║  Large Orders:       {analysis['order_flow']['large_orders']}\n"
        report += f"║  Volume Delta:       {analysis['order_flow']['volume_delta']:+,.0f}\n"
        report += "╚══════════════════════════════════════════════════════════════╝"
        
        return report


# Example usage
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=100, freq='5min')
    
    price = 50000
    data = []
    for _ in range(100):
        change = np.random.randn() * 50
        open_p = price
        close_p = price + change
        high_p = max(open_p, close_p) + abs(np.random.randn() * 20)
        low_p = min(open_p, close_p) - abs(np.random.randn() * 20)
        volume = np.random.randint(100, 1000)
        data.append([open_p, high_p, low_p, close_p, volume])
        price = close_p
    
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'], index=dates)
    
    # Run analysis
    mm = MarketMicrostructure()
    print(mm.get_summary_report(df))
    
    # Check entry
    avoid, reason = mm.should_avoid_entry(df, 'long')
    print(f"\nAvoid long entry: {avoid} ({reason})")
