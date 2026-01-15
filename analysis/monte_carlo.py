"""
Monte Carlo Simulation & Stress Testing Framework

Provides:
- Monte Carlo simulation (1000+ runs with random trade reordering)
- Confidence interval calculations (95%, 99%)
- Worst-case scenario stress tests
- Drawdown path simulations
- Recovery time analysis

Usage:
    from analysis.monte_carlo import MonteCarloSimulator
    
    mc = MonteCarloSimulator(trade_results)
    results = mc.run_simulation(n_runs=1000)
    print(mc.get_summary())
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class TradeResult:
    """Single trade result for simulation."""
    pnl: float
    pnl_pct: float
    duration_bars: int
    is_winner: bool


@dataclass
class MonteCarloResult:
    """Results from a single Monte Carlo run."""
    final_equity: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    total_trades: int
    win_rate: float
    profit_factor: float
    recovery_bars: int  # Bars to recover from worst drawdown
    drawdown_duration: int  # Max bars in drawdown


@dataclass
class SimulationSummary:
    """Summary of all Monte Carlo runs."""
    n_runs: int
    
    # Equity statistics
    median_final_equity: float
    mean_final_equity: float
    std_final_equity: float
    ci_95_lower: float
    ci_95_upper: float
    ci_99_lower: float
    ci_99_upper: float
    worst_case_equity: float
    best_case_equity: float
    
    # Drawdown statistics
    median_max_dd: float
    mean_max_dd: float
    worst_case_dd: float
    ci_95_dd: float  # 95th percentile DD
    
    # Risk metrics
    probability_of_ruin: float  # % of runs ending below threshold
    bankruptcy_runs: int
    median_recovery_bars: float
    max_drawdown_duration: int


class MonteCarloSimulator:
    """
    Monte Carlo simulation engine for trading strategy analysis.
    
    Features:
    - Random reordering of trades (1000+ simulations)
    - Confidence intervals (95%, 99%)
    - Stress testing (worst-case scenarios)
    - Drawdown path analysis
    - Recovery time estimation
    """
    
    def __init__(
        self,
        trade_results: List[TradeResult] = None,
        trade_pnls: List[float] = None,
        initial_equity: float = 10000.0,
        ruin_threshold_pct: float = 0.50  # 50% of initial = ruin
    ):
        """
        Initialize with either TradeResult objects or simple PnL list.
        """
        if trade_results:
            self.trades = trade_results
            self.trade_pnls = [t.pnl for t in trade_results]
        elif trade_pnls:
            self.trade_pnls = trade_pnls
            self.trades = [
                TradeResult(
                    pnl=pnl,
                    pnl_pct=pnl / initial_equity * 100,
                    duration_bars=1,
                    is_winner=pnl > 0
                )
                for pnl in trade_pnls
            ]
        else:
            self.trades = []
            self.trade_pnls = []
        
        self.initial_equity = initial_equity
        self.ruin_threshold = initial_equity * ruin_threshold_pct
        self.results: List[MonteCarloResult] = []
        self.summary: Optional[SimulationSummary] = None
    
    def run_simulation(self, n_runs: int = 1000, seed: int = None) -> List[MonteCarloResult]:
        """
        Run Monte Carlo simulation with trade reordering.
        
        Args:
            n_runs: Number of simulation runs
            seed: Random seed for reproducibility
            
        Returns:
            List of MonteCarloResult for each run
        """
        if not self.trade_pnls:
            logger.warning("No trades to simulate")
            return []
        
        if seed is not None:
            np.random.seed(seed)
        
        logger.info(f"Running Monte Carlo: {n_runs} simulations with {len(self.trade_pnls)} trades")
        
        self.results = []
        
        for i in range(n_runs):
            # Shuffle trades
            shuffled_pnls = np.random.permutation(self.trade_pnls)
            
            # Run equity curve simulation
            result = self._simulate_equity_curve(shuffled_pnls)
            self.results.append(result)
        
        # Generate summary
        self.summary = self._generate_summary()
        
        logger.info(f"Monte Carlo complete. Median final equity: ${self.summary.median_final_equity:,.2f}")
        
        return self.results
    
    def _simulate_equity_curve(self, pnls: np.ndarray) -> MonteCarloResult:
        """Simulate equity curve for a sequence of trades."""
        equity = self.initial_equity
        equity_curve = [equity]
        peak_equity = equity
        max_dd = 0.0
        max_dd_pct = 0.0
        
        # Drawdown tracking
        in_drawdown = False
        drawdown_start = 0
        max_drawdown_duration = 0
        current_dd_duration = 0
        recovery_bars = 0
        worst_dd_start = 0
        
        winners = 0
        losers = 0
        gross_profit = 0.0
        gross_loss = 0.0
        
        for i, pnl in enumerate(pnls):
            equity += pnl
            equity_curve.append(equity)
            
            # Track wins/losses
            if pnl > 0:
                winners += 1
                gross_profit += pnl
            else:
                losers += 1
                gross_loss += abs(pnl)
            
            # Drawdown calculation
            if equity > peak_equity:
                peak_equity = equity
                if in_drawdown:
                    # Recovered from drawdown
                    recovery_bars = i - worst_dd_start
                    in_drawdown = False
                    current_dd_duration = 0
            else:
                dd = peak_equity - equity
                dd_pct = dd / peak_equity if peak_equity > 0 else 0
                
                if not in_drawdown:
                    in_drawdown = True
                    drawdown_start = i
                
                current_dd_duration = i - drawdown_start
                
                if dd > max_dd:
                    max_dd = dd
                    max_dd_pct = dd_pct
                    worst_dd_start = drawdown_start
                
                max_drawdown_duration = max(max_drawdown_duration, current_dd_duration)
        
        # Calculate metrics
        equity_array = np.array(equity_curve)
        returns = np.diff(equity_array) / equity_array[:-1]
        
        sharpe = 0.0
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)  # Annualized
        
        win_rate = winners / len(pnls) * 100 if len(pnls) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        return MonteCarloResult(
            final_equity=equity,
            max_drawdown=max_dd,
            max_drawdown_pct=max_dd_pct * 100,
            sharpe_ratio=sharpe,
            total_trades=len(pnls),
            win_rate=win_rate,
            profit_factor=profit_factor,
            recovery_bars=recovery_bars,
            drawdown_duration=max_drawdown_duration
        )
    
    def _generate_summary(self) -> SimulationSummary:
        """Generate summary statistics from all runs."""
        final_equities = [r.final_equity for r in self.results]
        max_dds = [r.max_drawdown_pct for r in self.results]
        recovery_bars = [r.recovery_bars for r in self.results]
        dd_durations = [r.drawdown_duration for r in self.results]
        
        # Sort for percentile calculations
        sorted_equities = np.sort(final_equities)
        sorted_dds = np.sort(max_dds)
        
        n = len(self.results)
        
        # Confidence intervals
        ci_95_idx = int(0.025 * n), int(0.975 * n)
        ci_99_idx = int(0.005 * n), int(0.995 * n)
        
        # Count bankruptcy runs
        bankruptcy = sum(1 for e in final_equities if e < self.ruin_threshold)
        
        return SimulationSummary(
            n_runs=n,
            median_final_equity=np.median(final_equities),
            mean_final_equity=np.mean(final_equities),
            std_final_equity=np.std(final_equities),
            ci_95_lower=sorted_equities[ci_95_idx[0]],
            ci_95_upper=sorted_equities[ci_95_idx[1]],
            ci_99_lower=sorted_equities[ci_99_idx[0]],
            ci_99_upper=sorted_equities[ci_99_idx[1]],
            worst_case_equity=sorted_equities[0],
            best_case_equity=sorted_equities[-1],
            median_max_dd=np.median(max_dds),
            mean_max_dd=np.mean(max_dds),
            worst_case_dd=sorted_dds[-1],
            ci_95_dd=np.percentile(max_dds, 95),
            probability_of_ruin=bankruptcy / n * 100,
            bankruptcy_runs=bankruptcy,
            median_recovery_bars=np.median(recovery_bars),
            max_drawdown_duration=max(dd_durations)
        )
    
    def get_summary(self) -> str:
        """Get human-readable summary."""
        if not self.summary:
            return "No simulation run yet. Call run_simulation() first."
        
        s = self.summary
        
        return f"""
╔══════════════════════════════════════════════════════════════╗
║           MONTE CARLO SIMULATION RESULTS                     ║
╠══════════════════════════════════════════════════════════════╣
║  Runs: {s.n_runs:,}  |  Trades per run: {len(self.trade_pnls)}
║  Initial Equity: ${self.initial_equity:,.2f}
╠══════════════════════════════════════════════════════════════╣
║  EQUITY OUTCOMES                                             ║
╠══════════════════════════════════════════════════════════════╣
║  Median Final:     ${s.median_final_equity:>12,.2f}
║  Mean Final:       ${s.mean_final_equity:>12,.2f}
║  Std Deviation:    ${s.std_final_equity:>12,.2f}
║
║  95% CI:           ${s.ci_95_lower:>12,.2f} - ${s.ci_95_upper:,.2f}
║  99% CI:           ${s.ci_99_lower:>12,.2f} - ${s.ci_99_upper:,.2f}
║
║  Worst Case:       ${s.worst_case_equity:>12,.2f}
║  Best Case:        ${s.best_case_equity:>12,.2f}
╠══════════════════════════════════════════════════════════════╣
║  RISK METRICS                                                ║
╠══════════════════════════════════════════════════════════════╣
║  Median Max DD:    {s.median_max_dd:>12.1f}%
║  Mean Max DD:      {s.mean_max_dd:>12.1f}%
║  Worst Case DD:    {s.worst_case_dd:>12.1f}%
║  95th Pctl DD:     {s.ci_95_dd:>12.1f}%
║
║  Probability of Ruin (<50%): {s.probability_of_ruin:>6.2f}%  ({s.bankruptcy_runs} runs)
║  Median Recovery:  {s.median_recovery_bars:>12.0f} bars
║  Max DD Duration:  {s.max_drawdown_duration:>12} bars
╚══════════════════════════════════════════════════════════════╝
"""
    
    def run_stress_test(
        self,
        losing_streak_length: int = 10,
        adverse_conditions_factor: float = 1.5
    ) -> Dict:
        """
        Run stress tests with extreme scenarios.
        
        Tests:
        1. Extended losing streak
        2. Adverse market conditions (amplified losses)
        3. Combined worst case
        """
        if not self.trade_pnls:
            return {'error': 'No trades available'}
        
        results = {}
        
        # 1. Extended losing streak
        losses = [p for p in self.trade_pnls if p < 0]
        if losses:
            worst_losses = sorted(losses)[:losing_streak_length]
            streak_pnls = worst_losses + list(np.random.permutation(self.trade_pnls))
            streak_result = self._simulate_equity_curve(np.array(streak_pnls))
            results['losing_streak'] = {
                'scenario': f'{losing_streak_length} worst losses first',
                'final_equity': streak_result.final_equity,
                'max_drawdown_pct': streak_result.max_drawdown_pct,
                'survived': streak_result.final_equity > self.ruin_threshold
            }
        
        # 2. Adverse conditions (losses amplified)
        adverse_pnls = [
            p * adverse_conditions_factor if p < 0 else p 
            for p in self.trade_pnls
        ]
        adverse_result = self._simulate_equity_curve(np.array(adverse_pnls))
        results['adverse_conditions'] = {
            'scenario': f'Losses amplified by {adverse_conditions_factor}x',
            'final_equity': adverse_result.final_equity,
            'max_drawdown_pct': adverse_result.max_drawdown_pct,
            'survived': adverse_result.final_equity > self.ruin_threshold
        }
        
        # 3. Combined worst case
        if losses:
            worst_case_pnls = worst_losses + [
                p * adverse_conditions_factor if p < 0 else p 
                for p in np.random.permutation(self.trade_pnls)
            ]
            worst_result = self._simulate_equity_curve(np.array(worst_case_pnls))
            results['combined_worst'] = {
                'scenario': 'Losing streak + amplified losses',
                'final_equity': worst_result.final_equity,
                'max_drawdown_pct': worst_result.max_drawdown_pct,
                'survived': worst_result.final_equity > self.ruin_threshold
            }
        
        return results
    
    def get_percentile_equity(self, percentile: float) -> float:
        """Get equity at given percentile."""
        if not self.results:
            return 0.0
        equities = sorted([r.final_equity for r in self.results])
        idx = int(percentile / 100 * len(equities))
        return equities[min(idx, len(equities) - 1)]
    
    def get_var(self, confidence: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR).
        
        Returns the maximum expected loss at given confidence level.
        """
        if not self.results:
            return 0.0
        
        returns = [(r.final_equity - self.initial_equity) / self.initial_equity 
                   for r in self.results]
        returns_sorted = np.sort(returns)
        
        var_idx = int((1 - confidence) * len(returns_sorted))
        return -returns_sorted[var_idx] * 100  # Return as positive percentage
    
    def get_cvar(self, confidence: float = 0.95) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).
        
        Average loss in worst (1-confidence)% of cases.
        """
        if not self.results:
            return 0.0
        
        returns = [(r.final_equity - self.initial_equity) / self.initial_equity 
                   for r in self.results]
        returns_sorted = np.sort(returns)
        
        var_idx = int((1 - confidence) * len(returns_sorted))
        worst_returns = returns_sorted[:var_idx]
        
        if len(worst_returns) == 0:
            return 0.0
        
        return -np.mean(worst_returns) * 100  # Return as positive percentage


def quick_monte_carlo(
    trade_pnls: List[float],
    initial_equity: float = 10000.0,
    n_runs: int = 1000
) -> str:
    """Quick Monte Carlo analysis with default settings."""
    mc = MonteCarloSimulator(trade_pnls=trade_pnls, initial_equity=initial_equity)
    mc.run_simulation(n_runs=n_runs)
    return mc.get_summary()


if __name__ == "__main__":
    # Example usage with random trades
    np.random.seed(42)
    
    # Generate sample trades
    sample_trades = []
    for _ in range(100):
        # 55% win rate, avg win 2R, avg loss 1R
        if np.random.random() < 0.55:
            pnl = np.random.uniform(0.5, 3.0) * 100  # Win
        else:
            pnl = -np.random.uniform(0.5, 1.5) * 100  # Loss
        sample_trades.append(pnl)
    
    # Run simulation
    mc = MonteCarloSimulator(trade_pnls=sample_trades, initial_equity=10000)
    mc.run_simulation(n_runs=1000)
    
    print(mc.get_summary())
    
    # Run stress tests
    stress = mc.run_stress_test()
    print("\n--- STRESS TEST RESULTS ---")
    for scenario, result in stress.items():
        print(f"\n{scenario}:")
        print(f"  {result['scenario']}")
        print(f"  Final Equity: ${result['final_equity']:,.2f}")
        print(f"  Max Drawdown: {result['max_drawdown_pct']:.1f}%")
        print(f"  Survived: {'✅' if result['survived'] else '❌'}")
    
    print(f"\n95% VaR: {mc.get_var(0.95):.1f}%")
    print(f"95% CVaR: {mc.get_cvar(0.95):.1f}%")
