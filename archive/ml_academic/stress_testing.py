"""
Adversarial Stress Testing

Generates challenging scenarios to stress test trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import random


@dataclass
class StressTestResult:
    """Result from stress testing."""
    scenario_name: str
    survived: bool
    max_drawdown: float
    final_equity: float
    trades_during_stress: int
    recovery_bars: int
    notes: str


@dataclass
class MonteCarloResult:
    """Monte Carlo simulation results."""
    mean_final_equity: float
    median_final_equity: float
    std_final_equity: float
    percentile_5: float
    percentile_95: float
    worst_case: float
    best_case: float
    probability_profit: float
    probability_ruin: float
    worst_max_drawdown: float


class AdversarialTester:
    """
    Adversarial Stress Testing for Trading Strategies.
    
    Generates synthetic scenarios designed to break the strategy:
    1. Flash Crash: Sudden large price drop
    2. Low Liquidity: Wide spreads during off-hours
    3. Fake Breakouts: False breakout patterns
    4. Trending then Chop: Trend followed by ranging
    
    Purpose:
    - Identify strategy weaknesses
    - Validate risk management
    - Estimate worst-case scenarios
    """
    
    def __init__(self, base_spread_pct: float = 0.0001):
        self.base_spread = base_spread_pct
    
    def apply_flash_crash(
        self,
        df: pd.DataFrame,
        crash_pct: float = 0.05,
        crash_bar: Optional[int] = None,
        duration_bars: int = 3,
        recovery_bars: int = 20,
    ) -> pd.DataFrame:
        """
        Simulate a flash crash event.
        
        Args:
            df: Original OHLCV data
            crash_pct: Size of crash (0.05 = 5%)
            crash_bar: Bar index for crash (random if None)
            duration_bars: How many bars the crash takes
            recovery_bars: How many bars to recover
        """
        result = df.copy()
        
        if crash_bar is None:
            crash_bar = random.randint(len(df) // 4, len(df) * 3 // 4)
        
        crash_start = crash_bar
        crash_end = min(crash_bar + duration_bars, len(df))
        recovery_end = min(crash_end + recovery_bars, len(df))
        
        base_price = result['close'].iloc[crash_start]
        crash_target = base_price * (1 - crash_pct)
        
        # Apply crash
        for i in range(crash_start, crash_end):
            progress = (i - crash_start + 1) / duration_bars
            crash_factor = 1 - (crash_pct * progress)
            
            result.loc[result.index[i], 'high'] *= crash_factor
            result.loc[result.index[i], 'low'] = base_price * (1 - crash_pct * 1.2 * progress)
            result.loc[result.index[i], 'close'] = base_price * crash_factor
            result.loc[result.index[i], 'open'] = result['close'].iloc[i-1] if i > crash_start else base_price
        
        # Apply recovery
        for i in range(crash_end, recovery_end):
            progress = (i - crash_end) / recovery_bars
            recovery_factor = (1 - crash_pct) + (crash_pct * 0.7 * progress)  # 70% recovery
            
            result.loc[result.index[i], 'open'] = result['close'].iloc[i-1]
            result.loc[result.index[i], 'close'] = base_price * recovery_factor
            result.loc[result.index[i], 'high'] = max(result['open'].iloc[i], result['close'].iloc[i]) * 1.005
            result.loc[result.index[i], 'low'] = min(result['open'].iloc[i], result['close'].iloc[i]) * 0.995
        
        return result
    
    def apply_low_liquidity(
        self,
        df: pd.DataFrame,
        spread_multiplier: float = 5.0,
        volume_reduction: float = 0.2,
        start_pct: float = 0.3,
        duration_pct: float = 0.2,
    ) -> Tuple[pd.DataFrame, float]:
        """
        Simulate low liquidity conditions.
        
        Returns modified data and the actual spread applied.
        """
        result = df.copy()
        
        start_idx = int(len(df) * start_pct)
        duration = int(len(df) * duration_pct)
        end_idx = start_idx + duration
        
        # Reduce volume
        result.iloc[start_idx:end_idx, result.columns.get_loc('volume')] *= volume_reduction
        
        # Widen spread (reflected in high-low range)
        for i in range(start_idx, end_idx):
            mid_price = (result['high'].iloc[i] + result['low'].iloc[i]) / 2
            current_range = result['high'].iloc[i] - result['low'].iloc[i]
            widened_range = current_range * spread_multiplier
            
            result.loc[result.index[i], 'high'] = mid_price + widened_range / 2
            result.loc[result.index[i], 'low'] = mid_price - widened_range / 2
        
        actual_spread = self.base_spread * spread_multiplier
        
        return result, actual_spread
    
    def apply_fake_breakouts(
        self,
        df: pd.DataFrame,
        n_fakeouts: int = 5,
        magnitude: float = 0.01,
    ) -> pd.DataFrame:
        """
        Insert fake breakout patterns.
        
        Creates scenarios where price breaks resistance/support
        but immediately reverses.
        """
        result = df.copy()
        
        # Find potential breakout points (local highs/lows)
        lookback = 20
        
        potential_points = []
        for i in range(lookback, len(df) - lookback):
            is_local_high = result['high'].iloc[i] == result['high'].iloc[i-lookback:i+1].max()
            is_local_low = result['low'].iloc[i] == result['low'].iloc[i-lookback:i+1].min()
            
            if is_local_high or is_local_low:
                potential_points.append((i, 'high' if is_local_high else 'low'))
        
        # Select random points for fakeouts
        if len(potential_points) > n_fakeouts:
            selected = random.sample(potential_points, n_fakeouts)
        else:
            selected = potential_points
        
        for idx, break_type in selected:
            if idx + 5 >= len(result):
                continue
            
            base_price = result['close'].iloc[idx]
            
            if break_type == 'high':
                # Fake bullish breakout
                result.loc[result.index[idx + 1], 'high'] = base_price * (1 + magnitude * 1.5)
                result.loc[result.index[idx + 1], 'close'] = base_price * (1 + magnitude)
                
                # Reversal
                result.loc[result.index[idx + 2], 'open'] = result['close'].iloc[idx + 1]
                result.loc[result.index[idx + 2], 'close'] = base_price * (1 - magnitude * 0.5)
                result.loc[result.index[idx + 2], 'low'] = base_price * (1 - magnitude)
            else:
                # Fake bearish breakout
                result.loc[result.index[idx + 1], 'low'] = base_price * (1 - magnitude * 1.5)
                result.loc[result.index[idx + 1], 'close'] = base_price * (1 - magnitude)
                
                # Reversal
                result.loc[result.index[idx + 2], 'open'] = result['close'].iloc[idx + 1]
                result.loc[result.index[idx + 2], 'close'] = base_price * (1 + magnitude * 0.5)
                result.loc[result.index[idx + 2], 'high'] = base_price * (1 + magnitude)
        
        return result
    
    def apply_trend_then_chop(
        self,
        df: pd.DataFrame,
        trend_bars: int = 50,
        chop_bars: int = 150,
        trend_magnitude: float = 0.05,
    ) -> pd.DataFrame:
        """
        Create strong trend followed by choppy range.
        
        Designed to trap trend-following strategies.
        """
        result = df.copy()
        
        start_idx = len(df) // 4
        trend_end = start_idx + trend_bars
        chop_end = min(trend_end + chop_bars, len(df))
        
        base_price = result['close'].iloc[start_idx]
        
        # Strong uptrend
        for i in range(start_idx, trend_end):
            progress = (i - start_idx) / trend_bars
            trend_factor = 1 + (trend_magnitude * progress)
            
            result.loc[result.index[i], 'close'] = base_price * trend_factor
            result.loc[result.index[i], 'open'] = result['close'].iloc[i-1] if i > start_idx else base_price
            result.loc[result.index[i], 'high'] = result['close'].iloc[i] * 1.003
            result.loc[result.index[i], 'low'] = result['open'].iloc[i] * 0.997
        
        # Choppy range (with slight downtrend)
        top_price = result['close'].iloc[trend_end - 1]
        range_size = trend_magnitude * 0.3  # 30% of trend as range
        
        for i in range(trend_end, chop_end):
            # Random walk within range
            random_pct = random.uniform(-range_size, range_size)
            # Slight mean reversion
            current = result['close'].iloc[i-1]
            reversion = (top_price * 0.98 - current) / top_price * 0.05
            
            new_close = current * (1 + random_pct + reversion)
            
            result.loc[result.index[i], 'open'] = current
            result.loc[result.index[i], 'close'] = new_close
            result.loc[result.index[i], 'high'] = max(current, new_close) * (1 + abs(random_pct) * 0.5)
            result.loc[result.index[i], 'low'] = min(current, new_close) * (1 - abs(random_pct) * 0.5)
        
        return result
    
    def run_all_scenarios(
        self,
        df: pd.DataFrame,
        backtest_func,  # Function(df) -> BacktestResult
    ) -> List[StressTestResult]:
        """
        Run all stress test scenarios.
        
        Args:
            df: Original data
            backtest_func: Function that runs backtest and returns result
        """
        results = []
        
        scenarios = [
            ('Flash Crash 5%', self.apply_flash_crash(df, crash_pct=0.05)),
            ('Flash Crash 10%', self.apply_flash_crash(df, crash_pct=0.10)),
            ('Low Liquidity', self.apply_low_liquidity(df, spread_multiplier=5)[0]),
            ('Fake Breakouts', self.apply_fake_breakouts(df, n_fakeouts=10)),
            ('Trend then Chop', self.apply_trend_then_chop(df)),
        ]
        
        for name, stressed_df in scenarios:
            try:
                bt_result = backtest_func(stressed_df)
                
                survived = bt_result.max_drawdown_pct < 30  # Less than 30% DD
                
                results.append(StressTestResult(
                    scenario_name=name,
                    survived=survived,
                    max_drawdown=bt_result.max_drawdown_pct,
                    final_equity=bt_result.total_return + 10000,
                    trades_during_stress=bt_result.trade_count,
                    recovery_bars=0,  # TODO: Calculate
                    notes=f"Sharpe: {bt_result.sharpe_ratio:.2f}",
                ))
            except Exception as e:
                results.append(StressTestResult(
                    scenario_name=name,
                    survived=False,
                    max_drawdown=100.0,
                    final_equity=0.0,
                    trades_during_stress=0,
                    recovery_bars=0,
                    notes=f"Error: {str(e)}",
                ))
        
        return results
    
    def monte_carlo_stress(
        self,
        trades: List[Dict],
        n_simulations: int = 10000,
        initial_capital: float = 10000.0,
        slippage_noise: float = 0.1,
    ) -> MonteCarloResult:
        """
        Monte Carlo simulation for equity curve stress testing.
        
        Randomizes trade order and adds noise to estimate
        worst-case scenarios.
        """
        if not trades:
            return MonteCarloResult(
                mean_final_equity=initial_capital,
                median_final_equity=initial_capital,
                std_final_equity=0,
                percentile_5=initial_capital,
                percentile_95=initial_capital,
                worst_case=initial_capital,
                best_case=initial_capital,
                probability_profit=0.5,
                probability_ruin=0,
                worst_max_drawdown=0,
            )
        
        pnls = [t.get('pnl', t.get('pnl_pct', 0) * initial_capital) for t in trades]
        
        final_equities = []
        max_drawdowns = []
        
        for _ in range(n_simulations):
            # Shuffle trade order
            shuffled = pnls.copy()
            random.shuffle(shuffled)
            
            # Add slippage noise
            noisy = [p * (1 + random.uniform(-slippage_noise, slippage_noise)) for p in shuffled]
            
            # Calculate equity curve
            equity = [initial_capital]
            peak = initial_capital
            max_dd = 0
            
            for pnl in noisy:
                new_equity = equity[-1] + pnl
                equity.append(new_equity)
                
                if new_equity > peak:
                    peak = new_equity
                
                dd = (peak - new_equity) / peak
                if dd > max_dd:
                    max_dd = dd
            
            final_equities.append(equity[-1])
            max_drawdowns.append(max_dd)
        
        return MonteCarloResult(
            mean_final_equity=np.mean(final_equities),
            median_final_equity=np.median(final_equities),
            std_final_equity=np.std(final_equities),
            percentile_5=np.percentile(final_equities, 5),
            percentile_95=np.percentile(final_equities, 95),
            worst_case=min(final_equities),
            best_case=max(final_equities),
            probability_profit=sum(1 for e in final_equities if e > initial_capital) / len(final_equities),
            probability_ruin=sum(1 for e in final_equities if e < initial_capital * 0.5) / len(final_equities),
            worst_max_drawdown=max(max_drawdowns) * 100,
        )
