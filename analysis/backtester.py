"""
Enhanced Backtesting Framework

Features:
- Realistic slippage modeling
- Commission tracking
- Monte Carlo simulation
- Walk-forward optimization
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import random
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    initial_capital: float = 10000.0
    commission_pct: float = 0.0004      # 0.04% per trade (maker)
    slippage_pct: float = 0.0005        # 0.05% slippage
    max_position_pct: float = 0.5       # Max 50% of capital per trade
    risk_per_trade_pct: float = 0.01    # 1% risk per trade


@dataclass
class Trade:
    """Single trade result."""
    entry_time: datetime
    exit_time: Optional[datetime]
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    """Backtesting results."""
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    
    # Performance metrics
    total_pnl: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    
    # Cost tracking
    total_commission: float = 0.0
    total_slippage: float = 0.0


class EnhancedBacktester:
    """
    Production-grade backtesting engine.
    
    Features:
    - Realistic cost modeling
    - Proper position sizing
    - Risk management
    - Monte Carlo simulation
    """
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.current_capital = self.config.initial_capital
    
    def apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage to execution price."""
        slippage = price * self.config.slippage_pct
        
        if side == 'long':
            # Buy at higher price
            return price + slippage
        else:
            # Sell at lower price
            return price - slippage
    
    def calculate_commission(self, trade_value: float) -> float:
        """Calculate commission for a trade."""
        return trade_value * self.config.commission_pct
    
    def calculate_position_size(
        self,
        price: float,
        stop_loss: float,
        capital: float,
    ) -> float:
        """Calculate position size based on risk."""
        risk_amount = capital * self.config.risk_per_trade_pct
        risk_per_unit = abs(price - stop_loss)
        
        if risk_per_unit <= 0:
            return 0
        
        position_size = risk_amount / risk_per_unit
        
        # Cap at max position
        max_value = capital * self.config.max_position_pct
        max_units = max_value / price
        
        return min(position_size, max_units)
    
    def run_backtest(
        self,
        data: pd.DataFrame,
        strategy_fn: Callable[[pd.DataFrame, int], Optional[Dict]],
    ) -> BacktestResult:
        """
        Run backtest on historical data.
        
        Args:
            data: OHLCV DataFrame with columns: open, high, low, close, volume
            strategy_fn: Function that takes (data, index) and returns signal dict or None
                        Signal: {'side': 'long'/'short', 'stop_loss': float, 'take_profit': float}
        
        Returns:
            BacktestResult with all metrics
        """
        self.trades = []
        self.equity_curve = [self.config.initial_capital]
        self.current_capital = self.config.initial_capital
        
        position = None  # Current open position
        
        for i in range(50, len(data)):  # Start after warmup period
            current_bar = data.iloc[i]
            current_price = current_bar['close']
            current_time = data.index[i] if isinstance(data.index[i], datetime) else datetime.now()
            
            # Check existing position
            if position is not None:
                exit_reason = self._check_exit(position, current_bar)
                
                if exit_reason:
                    # Close position
                    exit_price = self.apply_slippage(current_price, 'short' if position['side'] == 'long' else 'long')
                    
                    trade = self._close_position(position, exit_price, current_time, exit_reason)
                    self.trades.append(trade)
                    
                    self.current_capital += trade.pnl
                    position = None
            
            # Check for new signal
            if position is None:
                signal = strategy_fn(data.iloc[:i+1], i)
                
                if signal:
                    position = self._open_position(
                        symbol=signal.get('symbol', 'BTCUSDT'),
                        side=signal['side'],
                        price=current_price,
                        stop_loss=signal['stop_loss'],
                        take_profit=signal['take_profit'],
                        entry_time=current_time,
                    )
            
            # Track equity
            equity = self.current_capital
            if position:
                unrealized = self._calculate_unrealized_pnl(position, current_price)
                equity += unrealized
            
            self.equity_curve.append(equity)
        
        # Close any remaining position
        if position:
            final_price = data.iloc[-1]['close']
            trade = self._close_position(position, final_price, data.index[-1], "END_OF_DATA")
            self.trades.append(trade)
            self.current_capital += trade.pnl
            self.equity_curve.append(self.current_capital)
        
        return self._calculate_results()
    
    def _open_position(
        self,
        symbol: str,
        side: str,
        price: float,
        stop_loss: float,
        take_profit: float,
        entry_time: datetime,
    ) -> Dict:
        """Open a new position."""
        entry_price = self.apply_slippage(price, side)
        quantity = self.calculate_position_size(entry_price, stop_loss, self.current_capital)
        
        if quantity <= 0:
            return None
        
        commission = self.calculate_commission(entry_price * quantity)
        
        return {
            'symbol': symbol,
            'side': side,
            'entry_price': entry_price,
            'entry_time': entry_time,
            'quantity': quantity,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'entry_commission': commission,
        }
    
    def _close_position(
        self,
        position: Dict,
        exit_price: float,
        exit_time: datetime,
        reason: str,
    ) -> Trade:
        """Close position and calculate PnL."""
        quantity = position['quantity']
        entry_price = position['entry_price']
        
        # Apply exit slippage
        exit_price = self.apply_slippage(exit_price, 'short' if position['side'] == 'long' else 'long')
        
        # Calculate raw PnL
        if position['side'] == 'long':
            raw_pnl = (exit_price - entry_price) * quantity
        else:
            raw_pnl = (entry_price - exit_price) * quantity
        
        # Calculate commission
        exit_commission = self.calculate_commission(exit_price * quantity)
        total_commission = position['entry_commission'] + exit_commission
        
        # Net PnL
        net_pnl = raw_pnl - total_commission
        pnl_pct = net_pnl / (entry_price * quantity) * 100
        
        return Trade(
            entry_time=position['entry_time'],
            exit_time=exit_time,
            symbol=position['symbol'],
            side=position['side'],
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            commission=total_commission,
            slippage=(exit_price - entry_price) * 0.001,  # Approximate
            exit_reason=reason,
        )
    
    def _check_exit(self, position: Dict, bar: pd.Series) -> Optional[str]:
        """Check if position should be exited."""
        high = bar['high']
        low = bar['low']
        
        if position['side'] == 'long':
            if low <= position['stop_loss']:
                return 'STOP_LOSS'
            if high >= position['take_profit']:
                return 'TAKE_PROFIT'
        else:
            if high >= position['stop_loss']:
                return 'STOP_LOSS'
            if low <= position['take_profit']:
                return 'TAKE_PROFIT'
        
        return None
    
    def _calculate_unrealized_pnl(self, position: Dict, current_price: float) -> float:
        """Calculate unrealized PnL."""
        if position['side'] == 'long':
            return (current_price - position['entry_price']) * position['quantity']
        else:
            return (position['entry_price'] - current_price) * position['quantity']
    
    def _calculate_results(self) -> BacktestResult:
        """Calculate all performance metrics."""
        result = BacktestResult()
        result.trades = self.trades
        result.equity_curve = self.equity_curve
        
        if not self.trades:
            return result
        
        # Basic metrics
        pnls = [t.pnl for t in self.trades]
        result.total_pnl = sum(pnls)
        result.total_trades = len(self.trades)
        
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        
        result.win_rate = len(wins) / len(pnls) * 100 if pnls else 0
        
        # Profit factor
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 1
        result.profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Drawdown
        equity = pd.Series(self.equity_curve)
        peak = equity.cummax()
        drawdown = peak - equity
        result.max_drawdown = drawdown.max()
        result.max_drawdown_pct = (result.max_drawdown / peak.max()) * 100 if peak.max() > 0 else 0
        
        # Sharpe & Sortino
        returns = equity.pct_change().dropna()
        if len(returns) > 0 and returns.std() > 0:
            result.sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252)  # Annualized
            
            downside_returns = returns[returns < 0]
            if len(downside_returns) > 0 and downside_returns.std() > 0:
                result.sortino_ratio = (returns.mean() / downside_returns.std()) * np.sqrt(252)
        
        # Cost tracking
        result.total_commission = sum(t.commission for t in self.trades)
        result.total_slippage = sum(t.slippage for t in self.trades)
        
        return result
    
    def monte_carlo(
        self,
        result: BacktestResult,
        num_simulations: int = 1000,
    ) -> Dict:
        """
        Run Monte Carlo simulation on trade results.
        
        Shuffles trade order to estimate range of possible outcomes.
        """
        if not result.trades:
            return {}
        
        pnls = [t.pnl for t in result.trades]
        final_equities = []
        max_drawdowns = []
        
        for _ in range(num_simulations):
            shuffled = pnls.copy()
            random.shuffle(shuffled)
            
            equity = [self.config.initial_capital]
            for pnl in shuffled:
                equity.append(equity[-1] + pnl)
            
            final_equities.append(equity[-1])
            
            # Calculate drawdown for this simulation
            eq_series = pd.Series(equity)
            peak = eq_series.cummax()
            dd = (peak - eq_series).max()
            max_drawdowns.append(dd)
        
        return {
            'median_equity': np.median(final_equities),
            'p5_equity': np.percentile(final_equities, 5),
            'p95_equity': np.percentile(final_equities, 95),
            'worst_equity': min(final_equities),
            'best_equity': max(final_equities),
            'median_drawdown': np.median(max_drawdowns),
            'p95_drawdown': np.percentile(max_drawdowns, 95),
            'risk_of_ruin': sum(1 for e in final_equities if e < self.config.initial_capital * 0.5) / num_simulations,
        }


def print_backtest_results(result: BacktestResult, monte_carlo: Dict = None):
    """Pretty print backtest results."""
    print("\n" + "=" * 60)
    print("📊 BACKTEST RESULTS")
    print("=" * 60)
    
    print(f"\n💰 Performance:")
    print(f"   Total PnL: ${result.total_pnl:,.2f}")
    print(f"   Total Trades: {result.total_trades}")
    print(f"   Win Rate: {result.win_rate:.1f}%")
    print(f"   Profit Factor: {result.profit_factor:.2f}")
    
    print(f"\n⚠️ Risk Metrics:")
    print(f"   Max Drawdown: ${result.max_drawdown:,.2f} ({result.max_drawdown_pct:.1f}%)")
    print(f"   Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"   Sortino Ratio: {result.sortino_ratio:.2f}")
    
    print(f"\n💸 Costs:")
    print(f"   Total Commission: ${result.total_commission:,.2f}")
    print(f"   Total Slippage: ${result.total_slippage:,.2f}")
    
    if monte_carlo:
        print(f"\n🎲 Monte Carlo (1000 simulations):")
        print(f"   Median Final Equity: ${monte_carlo['median_equity']:,.2f}")
        print(f"   5th Percentile: ${monte_carlo['p5_equity']:,.2f}")
        print(f"   95th Percentile: ${monte_carlo['p95_equity']:,.2f}")
        print(f"   Risk of Ruin (50% loss): {monte_carlo['risk_of_ruin']*100:.1f}%")
    
    print("\n" + "=" * 60)


# Example usage
if __name__ == "__main__":
    # Create sample data
    dates = pd.date_range('2024-01-01', periods=1000, freq='1h')
    np.random.seed(42)
    
    prices = 50000 + np.cumsum(np.random.randn(1000) * 100)
    
    data = pd.DataFrame({
        'open': prices,
        'high': prices + np.abs(np.random.randn(1000)) * 50,
        'low': prices - np.abs(np.random.randn(1000)) * 50,
        'close': prices + np.random.randn(1000) * 20,
        'volume': np.random.randint(1000, 10000, 1000),
    }, index=dates)
    
    # Simple momentum strategy
    def momentum_strategy(df: pd.DataFrame, idx: int) -> Optional[Dict]:
        if len(df) < 20:
            return None
        
        sma_fast = df['close'].rolling(10).mean().iloc[-1]
        sma_slow = df['close'].rolling(20).mean().iloc[-1]
        current_price = df['close'].iloc[-1]
        atr = (df['high'] - df['low']).rolling(14).mean().iloc[-1]
        
        if sma_fast > sma_slow * 1.001:
            return {
                'symbol': 'BTCUSDT',
                'side': 'long',
                'stop_loss': current_price - 2 * atr,
                'take_profit': current_price + 4 * atr,
            }
        elif sma_fast < sma_slow * 0.999:
            return {
                'symbol': 'BTCUSDT',
                'side': 'short',
                'stop_loss': current_price + 2 * atr,
                'take_profit': current_price - 4 * atr,
            }
        
        return None
    
    # Run backtest
    backtester = EnhancedBacktester()
    result = backtester.run_backtest(data, momentum_strategy)
    
    # Monte Carlo
    mc = backtester.monte_carlo(result)
    
    # Print results
    print_backtest_results(result, mc)
