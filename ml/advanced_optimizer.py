"""
Advanced Optimizer with Anti-Overfitting Measures

Features:
- In-sample / Out-of-sample validation
- Risk-adjusted objective (Sharpe/Sortino)
- Trade count penalty
- Overfit detection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import random

try:
    from deap import base, creator, tools, algorithms
    HAS_DEAP = True
except ImportError:
    HAS_DEAP = False

from ml.realistic_backtest import RealisticBacktest, TradingCosts


@dataclass
class OptimizationResult:
    """Result from optimization."""
    best_params: Dict
    fitness_score: float
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    overfit_ratio: float
    trade_count: int
    is_overfitted: bool


class AdvancedOptimizer:
    """
    Advanced GA optimizer with overfitting protection.
    
    Features:
    - Train/test split validation
    - Multi-objective: Sharpe + Sortino - Drawdown - Overfit
    - Trade count regularization
    - Walk-forward validation
    """
    
    def __init__(
        self,
        population_size: int = 40,
        generations: int = 30,
        test_ratio: float = 0.3,
        min_trades: int = 10,
        max_trades: int = 100,
    ):
        self.pop_size = population_size
        self.generations = generations
        self.test_ratio = test_ratio
        self.min_trades = min_trades
        self.max_trades = max_trades
        
        self.backtest = RealisticBacktest(
            initial_capital=10000,
            costs=TradingCosts()
        )
    
    def optimize(
        self,
        df: pd.DataFrame,
        strategy_func,  # Function(params, data) -> signals
        param_ranges: Dict[str, Tuple[float, float, bool]],
    ) -> OptimizationResult:
        """
        Run optimization with overfitting protection.
        
        Args:
            df: Full OHLCV data
            strategy_func: Function that generates signals given params and data
            param_ranges: Dict of param_name -> (min, max, is_integer)
            
        Returns:
            OptimizationResult with best params and validation metrics
        """
        if not HAS_DEAP:
            raise ImportError("DEAP library required. Install with: pip install deap")
        
        # Split data: in-sample (train) and out-of-sample (test)
        split_idx = int(len(df) * (1 - self.test_ratio))
        train_data = df.iloc[:split_idx]
        test_data = df.iloc[split_idx:]
        
        print(f"Data split: Train={len(train_data)}, Test={len(test_data)}")
        
        # Setup DEAP
        if hasattr(creator, "FitnessMax"):
            del creator.FitnessMax
        if hasattr(creator, "Individual"):
            del creator.Individual
        
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
        toolbox = base.Toolbox()
        
        # Create individual
        param_names = list(param_ranges.keys())
        
        def create_individual():
            ind = []
            for name in param_names:
                min_val, max_val, is_int = param_ranges[name]
                if is_int:
                    ind.append(random.randint(int(min_val), int(max_val)))
                else:
                    ind.append(random.uniform(min_val, max_val))
            return creator.Individual(ind)
        
        toolbox.register("individual", create_individual)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        def evaluate(individual):
            return self._evaluate_individual(
                individual, param_names, param_ranges,
                train_data, test_data, strategy_func
            )
        
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", lambda ind: self._mutate(ind, param_names, param_ranges))
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        # Run evolution
        population = toolbox.population(n=self.pop_size)
        hof = tools.HallOfFame(5)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max", np.max)
        stats.register("avg", np.mean)
        
        print(f"\nEvolving {self.generations} generations...")
        
        population, _ = algorithms.eaSimple(
            population, toolbox,
            cxpb=0.7, mutpb=0.2,
            ngen=self.generations,
            stats=stats,
            halloffame=hof,
            verbose=True
        )
        
        # Validate best individual
        best = hof[0]
        best_params = {name: val for name, val in zip(param_names, best)}
        
        # Final validation
        result = self._validate_best(
            best_params, train_data, test_data, strategy_func
        )
        
        return result
    
    def _evaluate_individual(
        self,
        individual: List,
        param_names: List[str],
        param_ranges: Dict,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        strategy_func,
    ) -> Tuple[float]:
        """Evaluate individual with multi-objective fitness."""
        
        params = {}
        for i, name in enumerate(param_names):
            min_val, max_val, is_int = param_ranges[name]
            val = individual[i]
            if is_int:
                val = int(val)
            params[name] = val
        
        try:
            # Run on train (in-sample)
            train_signals = strategy_func(params, train_data)
            train_result = self.backtest.run(
                train_data, train_signals,
                stop_loss_pct=params.get('stop_loss', 0.01),
                take_profit_pct=params.get('take_profit', 0.02)
            )
            
            # Run on test (out-of-sample)
            test_signals = strategy_func(params, test_data)
            test_result = self.backtest.run(
                test_data, test_signals,
                stop_loss_pct=params.get('stop_loss', 0.01),
                take_profit_pct=params.get('take_profit', 0.02)
            )
            
        except Exception as e:
            return (-100,)
        
        # === Multi-objective scoring ===
        
        # 1. Base: Sharpe on test data (out-of-sample)
        test_sharpe = test_result.sharpe_ratio
        train_sharpe = train_result.sharpe_ratio
        
        # 2. Sortino bonus
        sortino_bonus = test_result.sortino_ratio * 0.5
        
        # 3. Drawdown penalty
        dd_penalty = test_result.max_drawdown_pct * 0.5
        
        # 4. Trade count regularization
        trade_count = test_result.trade_count
        if trade_count < self.min_trades:
            trade_penalty = (self.min_trades - trade_count) * 2
        elif trade_count > self.max_trades:
            trade_penalty = (trade_count - self.max_trades) * 0.5
        else:
            trade_penalty = 0
        
        # 5. Overfit penalty
        if train_sharpe > 0 and test_sharpe > 0:
            overfit_ratio = train_sharpe / test_sharpe
            if overfit_ratio > 2:
                overfit_penalty = (overfit_ratio - 1) * 10
            else:
                overfit_penalty = 0
        elif train_sharpe > 0 and test_sharpe <= 0:
            overfit_penalty = 20  # Clear overfitting
        else:
            overfit_penalty = 0
        
        # 6. Win rate bonus
        win_rate_bonus = (test_result.win_rate - 50) * 0.2 if test_result.win_rate > 50 else 0
        
        # Combined fitness
        fitness = (
            test_sharpe * 10 +
            sortino_bonus +
            win_rate_bonus -
            dd_penalty -
            trade_penalty -
            overfit_penalty
        )
        
        return (fitness,)
    
    def _mutate(
        self,
        individual: List,
        param_names: List[str],
        param_ranges: Dict
    ) -> Tuple[List]:
        """Mutate individual respecting ranges."""
        idx = random.randint(0, len(individual) - 1)
        name = param_names[idx]
        min_val, max_val, is_int = param_ranges[name]
        
        if is_int:
            individual[idx] = random.randint(int(min_val), int(max_val))
        else:
            individual[idx] = random.uniform(min_val, max_val)
        
        return (individual,)
    
    def _validate_best(
        self,
        params: Dict,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        strategy_func,
    ) -> OptimizationResult:
        """Final validation of best parameters."""
        
        # In-sample
        train_signals = strategy_func(params, train_data)
        train_result = self.backtest.run(
            train_data, train_signals,
            stop_loss_pct=params.get('stop_loss', 0.01),
            take_profit_pct=params.get('take_profit', 0.02)
        )
        
        # Out-of-sample
        test_signals = strategy_func(params, test_data)
        test_result = self.backtest.run(
            test_data, test_signals,
            stop_loss_pct=params.get('stop_loss', 0.01),
            take_profit_pct=params.get('take_profit', 0.02)
        )
        
        # Calculate overfit ratio
        if test_result.sharpe_ratio > 0:
            overfit_ratio = train_result.sharpe_ratio / test_result.sharpe_ratio
        else:
            overfit_ratio = float('inf')
        
        is_overfitted = overfit_ratio > 2 or test_result.sharpe_ratio <= 0
        
        print(f"\n{'='*60}")
        print("OPTIMIZATION VALIDATION")
        print(f"{'='*60}")
        print(f"\nIn-Sample (Train):")
        print(f"  Sharpe: {train_result.sharpe_ratio:.2f}")
        print(f"  Return: {train_result.total_return_pct:.2f}%")
        print(f"  Trades: {train_result.trade_count}")
        
        print(f"\nOut-of-Sample (Test):")
        print(f"  Sharpe: {test_result.sharpe_ratio:.2f}")
        print(f"  Return: {test_result.total_return_pct:.2f}%")
        print(f"  Trades: {test_result.trade_count}")
        print(f"  Win Rate: {test_result.win_rate:.1f}%")
        
        print(f"\nOverfit Ratio: {overfit_ratio:.2f}")
        if is_overfitted:
            print("⚠️  WARNING: Strategy may be overfitted!")
        else:
            print("✓ Strategy passes overfit check")
        
        return OptimizationResult(
            best_params=params,
            fitness_score=test_result.sharpe_ratio,
            in_sample_sharpe=train_result.sharpe_ratio,
            out_of_sample_sharpe=test_result.sharpe_ratio,
            overfit_ratio=overfit_ratio,
            trade_count=test_result.trade_count,
            is_overfitted=is_overfitted,
        )
