"""
Portfolio Optimization with Volatility Parity

Multi-asset allocation with correlation-aware risk management.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PortfolioWeights:
    """Portfolio allocation result."""
    weights: Dict[str, float]
    method: str
    expected_risk: float
    correlation_penalty_applied: float
    notes: str


class PortfolioOptimizer:
    """
    Multi-Asset Portfolio Optimization.
    
    Methods:
    1. Equal Weight: Simple 1/n allocation
    2. Volatility Parity: Equal risk contribution
    3. Correlation Adjusted: Penalize correlated assets
    
    Mathematical Basis:
    - Volatility Parity: w_i = (1/σ_i) / Σ(1/σ_j)
    - Each asset contributes equally to portfolio risk
    - Correlation penalty reduces exposure to clustered assets
    
    Risk Distribution Model:
    Total Risk Budget → Allocated based on:
    - Inverse volatility (higher vol = smaller position)
    - Correlation (higher corr = smaller position)
    """
    
    def __init__(
        self,
        risk_budget: float = 0.02,  # 2% daily VaR target
        max_single_weight: float = 0.4,  # Max 40% in single asset
        correlation_lookback: int = 30,
    ):
        self.risk_budget = risk_budget
        self.max_weight = max_single_weight
        self.corr_lookback = correlation_lookback
    
    def equal_weight(self, assets: List[str]) -> PortfolioWeights:
        """Simple equal weight allocation."""
        n = len(assets)
        weight = 1.0 / n
        
        return PortfolioWeights(
            weights={asset: weight for asset in assets},
            method='equal_weight',
            expected_risk=0.0,  # Unknown without data
            correlation_penalty_applied=0.0,
            notes=f"Equal weight across {n} assets",
        )
    
    def volatility_parity(
        self,
        returns: pd.DataFrame,
    ) -> PortfolioWeights:
        """
        Volatility parity allocation.
        
        Each asset contributes equally to portfolio risk.
        
        Formula: w_i = (1/σ_i) / Σ(1/σ_j)
        """
        volatilities = returns.std()
        
        if (volatilities == 0).any():
            # Fallback to equal weight if any vol is 0
            return self.equal_weight(list(returns.columns))
        
        # Inverse volatility weights
        inv_vol = 1.0 / volatilities
        weights = inv_vol / inv_vol.sum()
        
        # Apply max weight constraint
        weights = self._apply_weight_constraints(weights)
        
        # Expected portfolio volatility
        portfolio_vol = np.sqrt(
            (weights ** 2 * volatilities ** 2).sum()
        )
        
        return PortfolioWeights(
            weights=weights.to_dict(),
            method='volatility_parity',
            expected_risk=portfolio_vol,
            correlation_penalty_applied=0.0,
            notes="Inverse volatility weighting",
        )
    
    def correlation_adjusted(
        self,
        returns: pd.DataFrame,
        correlation_penalty_strength: float = 0.5,
    ) -> PortfolioWeights:
        """
        Volatility parity with correlation penalty.
        
        Reduces allocation to assets highly correlated with others.
        
        Formula: 
        w_i = (1/σ_i) * corr_penalty_i / Σ((1/σ_j) * corr_penalty_j)
        
        Where:
        corr_penalty_i = 1 - penalty_strength * max(|corr_ij|) for all j≠i
        """
        volatilities = returns.std()
        correlation_matrix = returns.corr()
        
        # Calculate correlation penalty for each asset
        penalties = {}
        for asset in returns.columns:
            # Get correlations with other assets
            other_corrs = correlation_matrix[asset].drop(asset).abs()
            max_corr = other_corrs.max() if len(other_corrs) > 0 else 0
            
            penalty = 1 - correlation_penalty_strength * max_corr
            penalties[asset] = max(penalty, 0.1)  # Min penalty of 0.1
        
        penalty_series = pd.Series(penalties)
        
        # Adjusted inverse volatility weights
        if (volatilities == 0).any():
            return self.equal_weight(list(returns.columns))
        
        inv_vol = 1.0 / volatilities
        adjusted = inv_vol * penalty_series
        weights = adjusted / adjusted.sum()
        
        # Apply constraints
        weights = self._apply_weight_constraints(weights)
        
        # Expected risk (simplified)
        portfolio_vol = np.sqrt(
            (weights ** 2 * volatilities ** 2).sum()
        )
        
        avg_penalty = 1 - penalty_series.mean()
        
        return PortfolioWeights(
            weights=weights.to_dict(),
            method='correlation_adjusted',
            expected_risk=portfolio_vol,
            correlation_penalty_applied=avg_penalty,
            notes=f"Vol parity with {avg_penalty:.1%} avg correlation penalty",
        )
    
    def _apply_weight_constraints(self, weights: pd.Series) -> pd.Series:
        """Apply max weight constraints."""
        # Cap at max weight
        capped = weights.clip(upper=self.max_weight)
        
        # Redistribute excess
        if capped.sum() < 1.0:
            deficit = 1.0 - capped.sum()
            uncapped_mask = weights < self.max_weight
            if uncapped_mask.any():
                uncapped_sum = capped[uncapped_mask].sum()
                if uncapped_sum > 0:
                    capped[uncapped_mask] += deficit * (capped[uncapped_mask] / uncapped_sum)
        
        # Normalize
        return capped / capped.sum()
    
    def optimize(
        self,
        returns: pd.DataFrame,
        method: str = 'correlation_adjusted',
    ) -> PortfolioWeights:
        """
        Run portfolio optimization.
        
        Args:
            returns: DataFrame with asset returns (columns = assets)
            method: 'equal', 'volatility_parity', or 'correlation_adjusted'
        """
        if method == 'equal':
            return self.equal_weight(list(returns.columns))
        elif method == 'volatility_parity':
            return self.volatility_parity(returns)
        else:
            return self.correlation_adjusted(returns)
    
    def get_position_sizes(
        self,
        weights: Dict[str, float],
        total_capital: float,
        prices: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Convert weights to actual position sizes.
        
        Returns quantity for each asset.
        """
        positions = {}
        
        for asset, weight in weights.items():
            dollar_allocation = total_capital * weight
            if asset in prices and prices[asset] > 0:
                positions[asset] = dollar_allocation / prices[asset]
            else:
                positions[asset] = 0.0
        
        return positions
    
    def rebalance_check(
        self,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
        threshold: float = 0.05,  # 5% drift triggers rebalance
    ) -> Tuple[bool, Dict[str, float]]:
        """
        Check if rebalancing is needed.
        
        Returns (needs_rebalance, weight_diffs)
        """
        diffs = {}
        max_drift = 0.0
        
        for asset in target_weights:
            current = current_weights.get(asset, 0.0)
            target = target_weights[asset]
            diff = current - target
            diffs[asset] = diff
            max_drift = max(max_drift, abs(diff))
        
        needs_rebalance = max_drift > threshold
        
        return needs_rebalance, diffs
