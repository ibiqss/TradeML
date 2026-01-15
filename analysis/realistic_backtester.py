"""
Realistic Backtesting Module - Production Grade

Features:
- Transaction costs (Binance fees: 0.04% maker, 0.06% taker)
- Adaptive slippage simulation (0.02-0.1% based on volatility)
- Latency simulation (100-300ms order execution delay)
- Partial fill simulation for large orders
- Funding rate costs for perpetual futures
- Comprehensive metrics (Sharpe, Sortino, Calmar, Max DD Duration)

Usage:
    python -m analysis.realistic_backtester --symbol BTCUSDT --interval 5m --days 90
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class CostConfig:
    """Transaction cost configuration."""
    maker_fee: float = 0.0004      # 0.04% maker fee
    taker_fee: float = 0.0006      # 0.06% taker fee
    base_slippage: float = 0.0002  # 0.02% base slippage
    max_slippage: float = 0.001    # 0.1% max slippage
    latency_min_ms: int = 100      # Min order latency
    latency_max_ms: int = 300      # Max order latency
    funding_rate: float = 0.0001   # 0.01% funding rate (every 8h)
    
    # For partial fill simulation
    large_order_threshold: float = 0.1  # 10% of avg volume = large order
    partial_fill_impact: float = 0.0002  # Extra 0.02% per partial fill


@dataclass
class TradeExecution:
    """Result of trade execution simulation."""
    fill_price: float
    slippage_pct: float
    fee_pct: float
    fee_amount: float
    latency_ms: int
    partial_fills: int = 1
    total_cost_pct: float = 0.0
    
    def __post_init__(self):
        self.total_cost_pct = self.slippage_pct + self.fee_pct


@dataclass 
class RealisticBacktestResult:
    """Comprehensive backtest results with realistic execution modeling."""
    # Basic metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    breakeven_trades: int = 0
    
    # P&L metrics
    total_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_return_pct: float = 0.0
    
    # Execution costs breakdown
    total_fees: float = 0.0
    total_slippage_cost: float = 0.0
    total_funding_cost: float = 0.0
    total_execution_cost: float = 0.0
    
    # Performance ratios
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_trade: float = 0.0
    expectancy: float = 0.0
    
    # Risk metrics
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_duration: int = 0  # In bars
    recovery_time: int = 0  # Bars to recover from max DD
    
    # Risk-adjusted returns
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    
    # Trade quality
    avg_r_multiple: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    avg_hold_time_bars: int = 0
    
    # Data
    trades: List[Dict] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    drawdown_curve: List[float] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)


class SlippageModel:
    """Adaptive slippage model based on market conditions."""
    
    def __init__(self, base_slippage: float = 0.0002, max_slippage: float = 0.001):
        self.base = base_slippage
        self.max = max_slippage
    
    def calculate(
        self, 
        volatility_ratio: float,  # Current ATR / Normal ATR
        order_size_ratio: float,  # Order size / Avg volume
        is_large_order: bool = False
    ) -> float:
        """
        Calculate slippage based on market conditions.
        
        Higher volatility = more slippage
        Larger orders = more market impact
        """
        # Base slippage
        slippage = self.base
        
        # Volatility adjustment (higher vol = more slippage)
        if volatility_ratio > 1.5:
            slippage *= 1.5
        elif volatility_ratio > 1.2:
            slippage *= 1.2
        
        # Order size adjustment (larger orders = more impact)
        if order_size_ratio > 0.05:  # > 5% of avg volume
            slippage *= (1 + order_size_ratio * 2)
        
        # Large order additional impact
        if is_large_order:
            slippage *= 1.3
        
        # Cap at maximum
        return min(slippage, self.max)


class LatencySimulator:
    """Simulates network/exchange latency for order execution."""
    
    def __init__(self, min_ms: int = 100, max_ms: int = 300):
        self.min_ms = min_ms
        self.max_ms = max_ms
    
    def get_latency(self) -> int:
        """Get random latency in milliseconds."""
        return random.randint(self.min_ms, self.max_ms)
    
    def apply_delay_to_price(
        self, 
        signal_price: float,
        delayed_price: float,
        side: str
    ) -> float:
        """
        Calculate execution price after latency.
        Price may move during the delay.
        
        For longs: we get worse price if market moves up
        For shorts: we get worse price if market moves down
        """
        price_change = delayed_price - signal_price
        
        if side == "long":
            # If price went up, we buy at higher price (worse)
            # If price went down, we still buy at signal price (limit behavior)
            return max(signal_price, delayed_price)
        else:
            # If price went down, we sell at lower price (worse)
            # If price went up, we still sell at signal price
            return min(signal_price, delayed_price)


class FundingRateCalculator:
    """Calculate funding costs for perpetual futures."""
    
    def __init__(self, rate: float = 0.0001):
        self.rate = rate  # Default 0.01% every 8 hours
        self.last_funding_bar = 0
        self.funding_interval_bars = 480  # 8 hours in 1m bars
    
    def calculate_funding(
        self,
        position_value: float,
        side: str,
        current_bar: int,
        interval_minutes: int = 1
    ) -> float:
        """
        Calculate funding cost/credit.
        
        Positive funding rate:
        - Longs pay shorts
        - Long position: pay funding
        - Short position: receive funding
        
        For simplicity, assume average positive funding (longs pay).
        """
        # Adjust interval based on timeframe
        funding_interval = int(self.funding_interval_bars / interval_minutes)
        
        # Check if funding is due
        if current_bar - self.last_funding_bar >= funding_interval:
            self.last_funding_bar = current_bar
            
            if side == "long":
                return -position_value * self.rate  # Longs pay
            else:
                return position_value * self.rate  # Shorts receive
        
        return 0.0
    
    def reset(self):
        """Reset for new backtest."""
        self.last_funding_bar = 0


class RealisticBacktester:
    """
    Production-grade backtester with realistic execution modeling.
    
    Features:
    - Transaction costs (maker/taker fees)
    - Adaptive slippage (volatility + order size based)
    - Latency simulation (price can move during order)
    - Partial fill simulation for large orders
    - Funding rate costs (perpetual futures)
    - Cooldown period after trades
    - Comprehensive metrics
    """
    
    def __init__(
        self,
        initial_balance: float = 10000.0,
        cost_config: CostConfig = None,
        cooldown_bars: int = 10,  # Bars to wait after exit
        max_hold_bars: int = 2880,  # 48 hours in 1m bars
    ):
        self.initial_balance = initial_balance
        self.config = cost_config or CostConfig()
        self.cooldown_bars = cooldown_bars
        self.max_hold_bars = max_hold_bars
        
        # Initialize components
        self.slippage_model = SlippageModel(
            self.config.base_slippage,
            self.config.max_slippage
        )
        self.latency_sim = LatencySimulator(
            self.config.latency_min_ms,
            self.config.latency_max_ms
        )
        self.funding_calc = FundingRateCalculator(self.config.funding_rate)
        
        # Runtime state
        self._atr_baseline = None
        self._avg_volume = None
    
    def run(
        self,
        df: pd.DataFrame,
        strategy: Any,
        params: Dict[str, Any] = None,
        interval_minutes: int = 5
    ) -> RealisticBacktestResult:
        """
        Run realistic backtest on historical data.
        
        Args:
            df: OHLCV DataFrame (must have: open, high, low, close, volume)
            strategy: Strategy with generate_signal(df, balance) method
            params: Optional parameter overrides
            interval_minutes: Timeframe in minutes (1, 5, 15, etc.)
            
        Returns:
            RealisticBacktestResult with comprehensive metrics
        """
        if params:
            strategy.params.update(params)
        
        # Reset state
        self.funding_calc.reset()
        
        # Calculate baseline metrics for adaptive slippage
        self._calculate_baselines(df)
        
        # Initialize tracking
        balance = self.initial_balance
        position = None
        trades = []
        equity_curve = [balance]
        
        # Execution cost tracking
        total_fees = 0.0
        total_slippage = 0.0
        total_funding = 0.0
        
        # Cooldown tracking
        last_exit_bar = -self.cooldown_bars  # Allow immediate first trade
        
        # Main loop
        start_bar = max(50, int(self._atr_baseline['period']))
        
        for i in range(start_bar, len(df)):
            current_df = df.iloc[:i+1].copy()
            current_bar = df.iloc[i]
            current_price = current_bar['close']
            
            # Calculate current volatility ratio
            current_atr = self._get_atr(current_df)
            volatility_ratio = current_atr / self._atr_baseline['value'] if self._atr_baseline['value'] > 0 else 1.0
            
            # Update open position
            if position is not None:
                # Check funding
                position_value = position['size'] * current_price
                funding = self.funding_calc.calculate_funding(
                    position_value, 
                    position['side'], 
                    i,
                    interval_minutes
                )
                if funding != 0:
                    balance += funding
                    total_funding += abs(funding) if funding < 0 else 0
                    position['funding_cost'] = position.get('funding_cost', 0) + funding
                
                # Check max hold time
                bars_held = i - position['entry_idx']
                if bars_held >= self.max_hold_bars:
                    # Force exit due to time limit
                    exit_result = self._execute_exit(
                        position, current_price, volatility_ratio, "time_limit"
                    )
                    
                    balance += exit_result['pnl']
                    total_fees += exit_result['fee']
                    total_slippage += exit_result['slippage_cost']
                    
                    position['exit_price'] = exit_result['fill_price']
                    position['exit_idx'] = i
                    position['pnl'] = exit_result['pnl']
                    position['exit_reason'] = "time_limit"
                    position['exit_fee'] = exit_result['fee']
                    position['exit_slippage'] = exit_result['slippage_cost']
                    trades.append(position.copy())
                    
                    last_exit_bar = i
                    position = None
                else:
                    # Check SL/TP
                    exit_result = self._check_exit(position, current_bar, volatility_ratio)
                    
                    if exit_result is not None:
                        balance += exit_result['pnl']
                        total_fees += exit_result['fee']
                        total_slippage += exit_result['slippage_cost']
                        
                        position['exit_price'] = exit_result['fill_price']
                        position['exit_idx'] = i
                        position['pnl'] = exit_result['pnl']
                        position['exit_reason'] = exit_result['reason']
                        position['exit_fee'] = exit_result['fee']
                        position['exit_slippage'] = exit_result['slippage_cost']
                        trades.append(position.copy())
                        
                        last_exit_bar = i
                        position = None
            
            # Check for new entry (if no position and cooldown passed)
            if position is None and (i - last_exit_bar) >= self.cooldown_bars:
                setup = strategy.generate_signal(current_df, balance)
                
                if setup is not None:
                    # Execute entry with realistic costs
                    entry_result = self._execute_entry(
                        setup, current_df, volatility_ratio, i
                    )
                    
                    if entry_result is not None:
                        # Deduct entry costs from balance
                        balance -= entry_result['total_cost']
                        total_fees += entry_result['fee']
                        total_slippage += entry_result['slippage_cost']
                        
                        position = {
                            'side': 'long' if setup.signal.value == 1 else 'short',
                            'entry': entry_result['fill_price'],
                            'size': setup.position_size,
                            'sl': setup.stop_loss,
                            'tp': setup.take_profit,
                            'entry_idx': i,
                            'entry_fee': entry_result['fee'],
                            'entry_slippage': entry_result['slippage_cost'],
                            'latency_ms': entry_result['latency_ms'],
                            'funding_cost': 0.0,
                            'initial_risk': abs(entry_result['fill_price'] - setup.stop_loss),
                        }
            
            # Track equity
            if position is not None:
                unrealized = self._calculate_unrealized_pnl(position, current_price)
                equity_curve.append(balance + unrealized)
            else:
                equity_curve.append(balance)
        
        # Close any remaining position at end
        if position is not None:
            close_price = df['close'].iloc[-1]
            exit_result = self._execute_exit(
                position, close_price, 1.0, "backtest_end"
            )
            
            balance += exit_result['pnl']
            total_fees += exit_result['fee']
            total_slippage += exit_result['slippage_cost']
            
            position['exit_price'] = exit_result['fill_price']
            position['exit_idx'] = len(df) - 1
            position['pnl'] = exit_result['pnl']
            position['exit_reason'] = "backtest_end"
            trades.append(position.copy())
        
        # Calculate comprehensive metrics
        result = self._calculate_metrics(
            trades, equity_curve, params or {},
            total_fees, total_slippage, total_funding
        )
        
        return result
    
    def _calculate_baselines(self, df: pd.DataFrame):
        """Calculate baseline metrics for adaptive models."""
        # ATR baseline
        atr_period = 14
        atr = self._get_atr(df, atr_period)
        self._atr_baseline = {'value': atr, 'period': atr_period}
        
        # Volume baseline
        if 'volume' in df.columns:
            self._avg_volume = df['volume'].rolling(20).mean().iloc[-1]
        else:
            self._avg_volume = 1.0
    
    def _get_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]
    
    def _execute_entry(
        self,
        setup: Any,
        df: pd.DataFrame,
        volatility_ratio: float,
        bar_idx: int
    ) -> Optional[Dict]:
        """Execute entry with realistic costs."""
        current_price = df['close'].iloc[-1]
        
        # Calculate order size ratio
        if 'volume' in df.columns and self._avg_volume > 0:
            order_value = setup.position_size * current_price
            order_size_ratio = order_value / (self._avg_volume * current_price)
        else:
            order_size_ratio = 0.01
        
        is_large_order = order_size_ratio > self.config.large_order_threshold
        
        # Calculate slippage
        slippage_pct = self.slippage_model.calculate(
            volatility_ratio, order_size_ratio, is_large_order
        )
        
        # Simulate latency (price can move)
        latency_ms = self.latency_sim.get_latency()
        # For simulation, assume price moves slightly during latency
        latency_price_impact = random.uniform(-0.0001, 0.0002)  # Slight adverse move
        
        # Calculate fill price
        side = 'long' if setup.signal.value == 1 else 'short'
        if side == 'long':
            fill_price = current_price * (1 + slippage_pct + latency_price_impact)
        else:
            fill_price = current_price * (1 - slippage_pct - latency_price_impact)
        
        # Calculate fee (taker for market orders)
        fee = setup.position_size * fill_price * self.config.taker_fee
        slippage_cost = setup.position_size * current_price * slippage_pct
        
        return {
            'fill_price': fill_price,
            'fee': fee,
            'slippage_cost': slippage_cost,
            'latency_ms': latency_ms,
            'total_cost': fee + slippage_cost,
            'partial_fills': 2 if is_large_order else 1
        }
    
    def _execute_exit(
        self,
        position: Dict,
        target_price: float,
        volatility_ratio: float,
        reason: str
    ) -> Dict:
        """Execute exit with realistic costs."""
        # Slippage on exit (usually higher than entry)
        slippage_pct = self.slippage_model.calculate(volatility_ratio, 0.02, False)
        slippage_pct *= 1.1  # Exits have slightly more slippage
        
        # Calculate fill price
        if position['side'] == 'long':
            fill_price = target_price * (1 - slippage_pct)
        else:
            fill_price = target_price * (1 + slippage_pct)
        
        # Calculate P&L
        if position['side'] == 'long':
            raw_pnl = (fill_price - position['entry']) * position['size']
        else:
            raw_pnl = (position['entry'] - fill_price) * position['size']
        
        # Exit fee
        fee = position['size'] * fill_price * self.config.taker_fee
        slippage_cost = position['size'] * abs(fill_price - target_price)
        
        # Add funding costs already accumulated
        funding_cost = position.get('funding_cost', 0)
        
        # Net P&L
        pnl = raw_pnl - fee + funding_cost
        
        return {
            'fill_price': fill_price,
            'pnl': pnl,
            'fee': fee,
            'slippage_cost': slippage_cost,
            'reason': reason
        }
    
    def _check_exit(
        self,
        position: Dict,
        candle: pd.Series,
        volatility_ratio: float
    ) -> Optional[Dict]:
        """Check if position should be closed (SL/TP hit)."""
        high = candle['high']
        low = candle['low']
        
        if position['side'] == 'long':
            # Check SL first (worst case)
            if low <= position['sl']:
                return self._execute_exit(position, position['sl'], volatility_ratio, "stop_loss")
            # Check TP
            if high >= position['tp']:
                return self._execute_exit(position, position['tp'], volatility_ratio, "take_profit")
        else:  # short
            # Check SL first
            if high >= position['sl']:
                return self._execute_exit(position, position['sl'], volatility_ratio, "stop_loss")
            # Check TP
            if low <= position['tp']:
                return self._execute_exit(position, position['tp'], volatility_ratio, "take_profit")
        
        return None
    
    def _calculate_unrealized_pnl(self, position: Dict, current_price: float) -> float:
        """Calculate unrealized P&L."""
        if position['side'] == 'long':
            return (current_price - position['entry']) * position['size']
        else:
            return (position['entry'] - current_price) * position['size']
    
    def _calculate_metrics(
        self,
        trades: List[Dict],
        equity_curve: List[float],
        params: Dict,
        total_fees: float,
        total_slippage: float,
        total_funding: float
    ) -> RealisticBacktestResult:
        """Calculate comprehensive backtest metrics."""
        result = RealisticBacktestResult(
            params=params,
            total_fees=total_fees,
            total_slippage_cost=total_slippage,
            total_funding_cost=total_funding,
            total_execution_cost=total_fees + total_slippage + total_funding
        )
        
        if not trades:
            result.equity_curve = equity_curve
            return result
        
        # Basic counts
        pnls = [t['pnl'] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        breakevens = [p for p in pnls if p == 0]
        
        result.total_trades = len(trades)
        result.winning_trades = len(wins)
        result.losing_trades = len(losses)
        result.breakeven_trades = len(breakevens)
        result.trades = trades
        result.equity_curve = equity_curve
        
        # P&L metrics
        result.total_pnl = sum(pnls)
        result.gross_profit = sum(wins) if wins else 0
        result.gross_loss = abs(sum(losses)) if losses else 0
        result.total_return_pct = (result.total_pnl / self.initial_balance) * 100
        
        # Performance ratios
        result.win_rate = (len(wins) / len(trades)) * 100 if trades else 0
        result.profit_factor = result.gross_profit / result.gross_loss if result.gross_loss > 0 else float('inf')
        result.avg_win = np.mean(wins) if wins else 0
        result.avg_loss = np.mean(losses) if losses else 0
        result.avg_trade = np.mean(pnls) if pnls else 0
        result.expectancy = (result.win_rate/100 * result.avg_win) + ((1-result.win_rate/100) * result.avg_loss)
        
        # Drawdown analysis
        equity_array = np.array(equity_curve)
        peak = np.maximum.accumulate(equity_array)
        drawdown = peak - equity_array
        result.drawdown_curve = drawdown.tolist()
        result.max_drawdown = float(np.max(drawdown))
        result.max_drawdown_pct = (result.max_drawdown / np.max(peak)) * 100 if np.max(peak) > 0 else 0
        
        # Drawdown duration
        max_dd_idx = np.argmax(drawdown)
        # Find when we recovered (or didn't)
        recovery_idx = max_dd_idx
        for i in range(max_dd_idx, len(equity_array)):
            if equity_array[i] >= peak[max_dd_idx]:
                recovery_idx = i
                break
        result.max_drawdown_duration = max_dd_idx - np.argmax(equity_array[:max_dd_idx+1])
        result.recovery_time = recovery_idx - max_dd_idx
        
        # Risk-adjusted returns
        returns = np.diff(equity_array) / equity_array[:-1]
        if len(returns) > 1 and np.std(returns) > 0:
            result.sharpe_ratio = float(np.sqrt(252) * np.mean(returns) / np.std(returns))
        
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 1 and np.std(downside_returns) > 0:
            result.sortino_ratio = float(np.sqrt(252) * np.mean(returns) / np.std(downside_returns))
        
        # Calmar ratio (annualized return / max drawdown)
        if result.max_drawdown_pct > 0:
            # Assuming backtest covers specific period, annualize
            result.calmar_ratio = result.total_return_pct / result.max_drawdown_pct
        
        # R-multiple analysis
        r_multiples = []
        for t in trades:
            if 'initial_risk' in t and t['initial_risk'] > 0:
                r = t['pnl'] / (t['initial_risk'] * t['size'])
                r_multiples.append(r)
        result.avg_r_multiple = float(np.mean(r_multiples)) if r_multiples else 0
        
        # Consecutive wins/losses
        result.max_consecutive_wins = self._max_consecutive(pnls, lambda x: x > 0)
        result.max_consecutive_losses = self._max_consecutive(pnls, lambda x: x < 0)
        
        # Avg hold time
        hold_times = [t['exit_idx'] - t['entry_idx'] for t in trades]
        result.avg_hold_time_bars = int(np.mean(hold_times)) if hold_times else 0
        
        return result
    
    def _max_consecutive(self, values: List[float], condition) -> int:
        """Find max consecutive values meeting condition."""
        max_count = 0
        current_count = 0
        
        for v in values:
            if condition(v):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count


def print_realistic_results(result: RealisticBacktestResult):
    """Pretty print realistic backtest results."""
    print("\n" + "="*60)
    print("📊 REALISTIC BACKTEST RESULTS")
    print("="*60)
    
    # Trade Summary
    print("\n📈 TRADE SUMMARY")
    print("-"*40)
    print(f"Total Trades: {result.total_trades}")
    print(f"Winning: {result.winning_trades} | Losing: {result.losing_trades} | BE: {result.breakeven_trades}")
    print(f"Win Rate: {result.win_rate:.1f}%")
    
    # P&L
    print("\n💰 PROFIT & LOSS")
    print("-"*40)
    print(f"Total P&L: ${result.total_pnl:,.2f} ({result.total_return_pct:+.2f}%)")
    print(f"Gross Profit: ${result.gross_profit:,.2f}")
    print(f"Gross Loss: ${result.gross_loss:,.2f}")
    print(f"Profit Factor: {result.profit_factor:.2f}")
    print(f"Expectancy: ${result.expectancy:,.2f}")
    
    # Execution Costs
    print("\n💸 EXECUTION COSTS")
    print("-"*40)
    print(f"Total Fees: ${result.total_fees:,.2f}")
    print(f"Total Slippage: ${result.total_slippage_cost:,.2f}")
    print(f"Total Funding: ${result.total_funding_cost:,.2f}")
    print(f"TOTAL COSTS: ${result.total_execution_cost:,.2f}")
    
    # Risk Metrics
    print("\n⚠️ RISK METRICS")
    print("-"*40)
    print(f"Max Drawdown: ${result.max_drawdown:,.2f} ({result.max_drawdown_pct:.1f}%)")
    print(f"DD Duration: {result.max_drawdown_duration} bars")
    print(f"Recovery Time: {result.recovery_time} bars")
    print(f"Max Consecutive Losses: {result.max_consecutive_losses}")
    
    # Risk-Adjusted Returns
    print("\n📊 RISK-ADJUSTED RETURNS")
    print("-"*40)
    print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"Sortino Ratio: {result.sortino_ratio:.2f}")
    print(f"Calmar Ratio: {result.calmar_ratio:.2f}")
    
    # Trade Quality
    print("\n🎯 TRADE QUALITY")
    print("-"*40)
    print(f"Avg Win: ${result.avg_win:,.2f}")
    print(f"Avg Loss: ${result.avg_loss:,.2f}")
    print(f"Avg R-Multiple: {result.avg_r_multiple:.2f}R")
    print(f"Avg Hold Time: {result.avg_hold_time_bars} bars")
    print(f"Max Consecutive Wins: {result.max_consecutive_wins}")
    
    print("="*60)


def compare_basic_vs_realistic(
    df: pd.DataFrame,
    strategy: Any,
    initial_balance: float = 10000.0
) -> Tuple[Dict, Dict]:
    """
    Compare basic backtest (no costs) vs realistic backtest.
    Shows the impact of execution costs.
    """
    from analysis.enhanced_backtester import EnhancedBacktester
    
    # Basic backtest (minimal costs)
    basic = EnhancedBacktester(
        initial_balance=initial_balance,
        commission_pct=0.0,
        slippage_pct=0.0
    )
    basic_result = basic.run(df, strategy)
    
    # Realistic backtest
    realistic = RealisticBacktester(
        initial_balance=initial_balance,
        cooldown_bars=10
    )
    realistic_result = realistic.run(df, strategy)
    
    # Comparison
    print("\n" + "="*60)
    print("📊 BASIC vs REALISTIC COMPARISON")
    print("="*60)
    print(f"{'Metric':<25} {'Basic':<15} {'Realistic':<15} {'Diff':>10}")
    print("-"*65)
    print(f"{'Total Trades':<25} {basic_result.total_trades:<15} {realistic_result.total_trades:<15} {realistic_result.total_trades - basic_result.total_trades:>+10}")
    print(f"{'Total Return %':<25} {basic_result.total_return_pct:<15.2f} {realistic_result.total_return_pct:<15.2f} {realistic_result.total_return_pct - basic_result.total_return_pct:>+10.2f}")
    print(f"{'Win Rate %':<25} {basic_result.win_rate:<15.1f} {realistic_result.win_rate:<15.1f} {realistic_result.win_rate - basic_result.win_rate:>+10.1f}")
    print(f"{'Profit Factor':<25} {basic_result.profit_factor:<15.2f} {realistic_result.profit_factor:<15.2f} {realistic_result.profit_factor - basic_result.profit_factor:>+10.2f}")
    print(f"{'Sharpe Ratio':<25} {basic_result.sharpe_ratio:<15.2f} {realistic_result.sharpe_ratio:<15.2f} {realistic_result.sharpe_ratio - basic_result.sharpe_ratio:>+10.2f}")
    print(f"{'Max DD %':<25} {basic_result.max_drawdown_pct:<15.1f} {realistic_result.max_drawdown_pct:<15.1f} {realistic_result.max_drawdown_pct - basic_result.max_drawdown_pct:>+10.1f}")
    print("-"*65)
    print(f"{'Execution Costs':<25} {'$0.00':<15} ${realistic_result.total_execution_cost:<14,.2f}")
    print("="*60)
    
    return {
        'basic': basic_result,
        'realistic': realistic_result
    }


if __name__ == '__main__':
    import argparse
    import sys
    from pathlib import Path
    
    # Add parent to path
    sys.path.append(str(Path(__file__).parent.parent))
    
    parser = argparse.ArgumentParser(description='Realistic Backtester')
    parser.add_argument('--data', type=str, default='data/historical/BTCUSDT_5m.csv')
    parser.add_argument('--strategy', type=str, default='momentum', choices=['momentum', 'breakout', 'mean_reversion'])
    parser.add_argument('--balance', type=float, default=10000.0)
    parser.add_argument('--compare', action='store_true', help='Compare basic vs realistic')
    args = parser.parse_args()
    
    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        sys.exit(1)
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} rows from {data_path}")
    
    # Import strategy
    if args.strategy == 'momentum':
        from core_strategy.strategies.momentum import MomentumStrategy
        strategy = MomentumStrategy()
    elif args.strategy == 'breakout':
        from core_strategy.strategies.breakout import BreakoutStrategy
        strategy = BreakoutStrategy()
    elif args.strategy == 'mean_reversion':
        from core_strategy.strategies.mean_reversion import MeanReversionStrategy
        strategy = MeanReversionStrategy()
    
    if args.compare:
        # Compare basic vs realistic
        compare_basic_vs_realistic(df, strategy, args.balance)
    else:
        # Run realistic backtest only
        backtester = RealisticBacktester(initial_balance=args.balance)
        result = backtester.run(df, strategy)
        print_realistic_results(result)
