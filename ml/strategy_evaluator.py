# -*- coding: utf-8 -*-
"""
Strategy Evaluator — Walk-forward backtest scoring.
=====================================================
Takes a model candidate's extracted rules, runs them through
the existing OptimizedBacktest engine, and returns a composite
score for ranking.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Ensure project root on path for backtest imports
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ml.model_zoo import ModelCandidate

logger = logging.getLogger(__name__)


# =============================================================================
# SCORING
# =============================================================================

@dataclass(frozen=True)
class StrategyScore:
    """Evaluation result for a single candidate strategy."""

    candidate_name: str
    target_config: str
    sharpe: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    total_trades: int
    total_pnl_pct: float
    avg_holding_bars: float
    composite_score: float


def composite_score(
    sharpe: float,
    max_drawdown: float,
    profit_factor: float,
    win_rate: float,
    total_trades: int,
    *,
    min_trades: int = 30,
) -> float:
    """Compute a single score for strategy ranking.

    Components:
        - Sharpe ratio (35% weight) — risk-adjusted return
        - Profit factor (25% weight) — capped at 5
        - Win rate (20% weight) — consistency
        - Drawdown penalty (20% weight) — risk control

    A strategy with fewer than `min_trades` receives a heavy penalty.
    """
    if total_trades < min_trades:
        return -999.0

    dd_penalty = max(0.0, max_drawdown - 15.0) * 0.5

    score = (
        sharpe * 0.35
        + min(profit_factor, 5.0) * 0.25
        + (win_rate / 100.0) * 0.20
        - dd_penalty * 0.20
    )

    # Bonus for more trades (statistical significance)
    if total_trades > 100:
        score += 0.1

    return round(score, 4)


# =============================================================================
# RULE => SIGNAL HELPERS
# =============================================================================

def _determine_rule_directions(
    features: pd.DataFrame,
    target: pd.Series,
    rules: list[dict],
    top_n: int = 8,
) -> tuple[list[dict], list[dict]]:
    """Convert raw tree rules into directional LONG/SHORT rules.

    For each top rule, checks whether feature above/below threshold
    correlates with LONG or SHORT outcomes.
    """
    top_rules = rules[:top_n]
    long_rules: list[dict] = []
    short_rules: list[dict] = []

    clean_mask = features.notna().all(axis=1) & target.notna()
    feat_clean = features[clean_mask]
    tgt_clean = target[clean_mask]

    for rule in top_rules:
        feat_name = rule["feature"]
        threshold = rule["median_threshold"]

        if feat_name not in feat_clean.columns:
            continue

        above = tgt_clean[feat_clean[feat_name] > threshold]
        below = tgt_clean[feat_clean[feat_name] <= threshold]

        if len(above) < 50 or len(below) < 50:
            continue

        long_rate_above = float((above == 1).mean())
        long_rate_below = float((below == 1).mean())
        short_rate_above = float((above == -1).mean())
        short_rate_below = float((below == -1).mean())

        long_op = ">" if long_rate_above > long_rate_below else "<"
        short_op = "<" if short_rate_below > short_rate_above else ">"

        importance = rule.get("split_count", 0)

        long_rules.append({
            "feature": feat_name,
            "op": long_op,
            "value": round(threshold, 6),
            "importance": importance,
        })
        short_rules.append({
            "feature": feat_name,
            "op": short_op,
            "value": round(threshold, 6),
            "importance": importance,
        })

    return long_rules, short_rules


# =============================================================================
# EVALUATOR
# =============================================================================

class StrategyEvaluator:
    """Evaluate candidate strategies via walk-forward backtest.

    Uses the existing OptimizedBacktest engine to run each candidate's
    extracted rules against historical data.
    """

    def __init__(
        self,
        *,
        initial_capital: float = 100.0,
        risk_per_trade: float = 0.02,
        leverage: int = 10,
        top_n_rules: int = 8,
        min_rules_match: int = 3,
        min_trades: int = 30,
    ) -> None:
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.leverage = leverage
        self.top_n_rules = top_n_rules
        self.min_rules_match = min_rules_match
        self.min_trades = min_trades

    def evaluate(
        self,
        candidate: ModelCandidate,
        df: pd.DataFrame,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> Optional[StrategyScore]:
        """Run walk-forward backtest for a candidate and return score.

        Args:
            candidate: Trained model with extracted rules.
            df: OHLCV DataFrame for backtesting.
            features: Pre-computed features matching df.
            target: Target labels matching df.

        Returns:
            StrategyScore if evaluation succeeds, None on failure.
        """
        try:
            long_rules, short_rules = _determine_rule_directions(
                features, target, candidate.rules, self.top_n_rules,
            )

            if len(long_rules) < self.min_rules_match:
                logger.debug(
                    f"  {candidate.name}: insufficient rules "
                    f"({len(long_rules)} < {self.min_rules_match})"
                )
                return None

            strategy_rules = {
                "long_rules": long_rules,
                "short_rules": short_rules,
                "min_rules_match": self.min_rules_match,
            }

            return self._run_backtest(candidate, df, strategy_rules)
        except Exception as e:
            logger.warning(f"  {candidate.name} evaluation failed: {e}")
            return None

    def _run_backtest(
        self,
        candidate: ModelCandidate,
        df: pd.DataFrame,
        strategy_rules: dict,
    ) -> Optional[StrategyScore]:
        """Execute backtest with given rules."""
        from analysis.optimized_backtest import OptimizedBacktest

        bt = OptimizedBacktest(
            initial_capital=self.initial_capital,
            risk_per_trade=self.risk_per_trade,
            leverage=self.leverage,
            sl_atr_mult=2.0,
            tp_atr_mult=2.5,
            max_bars=48,
            fee_rate=0.001,
            slippage=0.0005,
        )
        bt._strategy_rules = strategy_rules

        result = bt.run(df)

        if isinstance(result, dict) and "error" in result:
            return None

        total_trades = result.get("total_trades", 0)
        sharpe = float(result.get("sharpe_ratio", 0.0))
        max_dd = float(result.get("max_drawdown", 100.0))
        pf = float(result.get("profit_factor", 0.0))
        wr = float(result.get("win_rate", 0.0))
        pnl_pct = float(result.get("total_pnl_pct", 0.0))
        avg_hold = float(result.get("avg_holding_bars", 0.0))

        score = composite_score(
            sharpe, max_dd, pf, wr, total_trades,
            min_trades=self.min_trades,
        )

        logger.info(
            f"  {candidate.name}/{candidate.target_config}: "
            f"trades={total_trades} | sharpe={sharpe:.2f} | "
            f"dd={max_dd:.1f}% | pf={pf:.2f} | wr={wr:.1f}% | "
            f"score={score:.4f}"
        )

        return StrategyScore(
            candidate_name=candidate.name,
            target_config=candidate.target_config,
            sharpe=round(sharpe, 4),
            max_drawdown=round(max_dd, 2),
            profit_factor=round(pf, 4),
            win_rate=round(wr, 2),
            total_trades=total_trades,
            total_pnl_pct=round(pnl_pct, 2),
            avg_holding_bars=round(avg_hold, 1),
            composite_score=score,
        )
