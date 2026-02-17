# -*- coding: utf-8 -*-
"""
Auto Discoverer — Self-learning strategy discovery orchestrator.
=================================================================
Combines feature engine, model zoo, regime detection, backtest
evaluation, and result archiving into one autonomous pipeline.

Usage:
    # Standalone
    python ml/auto_discoverer.py --symbol SOL --top-n 6

    # In live bot (via AutoStrategyBuilder)
    discoverer = AutoDiscoverer(config)
    result = discoverer.run_cycle(ohlcv_df)
"""
from __future__ import annotations

import json
import logging
import sys
import time
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ml.feature_engine import generate_features, generate_target
from ml.model_zoo import ModelZoo, ModelCandidate
from ml.regime_detector import RegimeDetector, RegimeSnapshot
from ml.strategy_evaluator import StrategyEvaluator, StrategyScore
from ml.discovery_store import DiscoveryStore, DiscoveryRecord

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class DiscoveryConfig:
    """Parameters for one discovery cycle."""

    # Target horizons and thresholds to try
    horizons: tuple[int, ...] = (6, 12)
    thresholds: tuple[float, ...] = (0.3,)

    # Model zoo
    max_candidates: int = 6

    # Evaluation
    top_n_rules: int = 8
    min_rules_match: int = 3
    min_trades: int = 30
    initial_capital: float = 100.0
    risk_per_trade: float = 0.02
    leverage: int = 10

    # Deployment
    min_improvement: float = 0.1  # Min score improvement over current
    deploy_path: str = "analysis/strategy_rules.json"


# =============================================================================
# DISCOVERY RESULT
# =============================================================================

@dataclass(frozen=True)
class DiscoveryResult:
    """Outcome of a single discovery cycle."""

    action: str  # "deploy", "keep_current", "no_valid_candidates"
    regime: str
    best_score: Optional[StrategyScore]
    current_score: float
    all_scores: list[StrategyScore]
    elapsed_seconds: float


# =============================================================================
# ORCHESTRATOR
# =============================================================================

class AutoDiscoverer:
    """End-to-end strategy discovery pipeline.

    Flow:
        1. Generate features from OHLCV data
        2. Create multi-horizon targets
        3. Detect current market regime
        4. Train model zoo (LightGBM + XGBoost)
        5. Evaluate each candidate via walk-forward backtest
        6. Compare best candidate vs current strategy
        7. Deploy if improvement threshold met
    """

    def __init__(self, config: Optional[DiscoveryConfig] = None) -> None:
        self.config = config or DiscoveryConfig()
        self.model_zoo = ModelZoo(max_candidates=self.config.max_candidates)
        self.regime_detector = RegimeDetector()
        self.evaluator = StrategyEvaluator(
            initial_capital=self.config.initial_capital,
            risk_per_trade=self.config.risk_per_trade,
            leverage=self.config.leverage,
            top_n_rules=self.config.top_n_rules,
            min_rules_match=self.config.min_rules_match,
            min_trades=self.config.min_trades,
        )
        self.store = DiscoveryStore()

    # =========================================================================
    # HELPERS
    # =========================================================================


    def _build_targets_from_close(
        self, close: pd.Series
    ) -> list[tuple[str, pd.Series]]:
        """Generate all target combinations."""
        targets: list[tuple[str, pd.Series]] = []
        for bars in self.config.horizons:
            for thresh in self.config.thresholds:
                label = f"{bars}b_{thresh}pct"
                target = generate_target(close, bars, thresh)
                targets.append((label, target))
        return targets

    def _get_target_for_config(
        self, close: pd.Series, target_config: str
    ) -> Optional[pd.Series]:
        """Recreate target series from config string like '6b_0.3pct'."""
        try:
            parts = target_config.replace("pct", "").split("_")
            bars = int(parts[0].replace("b", ""))
            thresh = float(parts[1])
            return generate_target(close, bars, thresh)
        except Exception:
            return None

    def _get_current_score(self, regime: str) -> float:
        """Get best historical score for this regime."""
        best_records = self.store.best_for_regime(regime, top_n=1)
        if best_records:
            return best_records[0].composite_score
        return 0.0

    def _archive_results(
        self,
        scores: list[StrategyScore],
        regime: RegimeSnapshot,
        deployed: bool,
    ) -> None:
        """Save all evaluation results to store."""
        now = datetime.now(timezone.utc).isoformat()
        for i, score in enumerate(scores):
            record = DiscoveryRecord(
                timestamp=now,
                candidate_name=score.candidate_name,
                target_config=score.target_config,
                regime=regime.regime,
                sharpe=score.sharpe,
                max_drawdown=score.max_drawdown,
                profit_factor=score.profit_factor,
                win_rate=score.win_rate,
                total_trades=score.total_trades,
                composite_score=score.composite_score,
                rules_count=0,
                deployed=(deployed and i == 0),  # Only best gets deployed flag
            )
            self.store.append(record)

    def _deploy_best(
        self,
        best: StrategyScore,
        candidates: list[ModelCandidate],
        df: pd.DataFrame,
        features: pd.DataFrame,
        regime: RegimeSnapshot,
    ) -> None:
        """Deploy the best candidate's rules to strategy_rules.json."""
        # Find matching candidate
        matching = [
            c for c in candidates
            if c.name == best.candidate_name
            and c.target_config == best.target_config
        ]
        if not matching:
            logger.warning("Could not find matching candidate for deployment")
            return

        candidate = matching[0]
        target = self._get_target_for_config(df["close"], candidate.target_config)
        if target is None:
            return

        from ml.strategy_evaluator import _determine_rule_directions

        long_rules, short_rules = _determine_rule_directions(
            features, target, candidate.rules, self.config.top_n_rules,
        )

        # Build param_ranges for optimizer compatibility
        param_ranges: dict = {}
        for rule in long_rules:
            feat = rule["feature"]
            val = rule["value"]
            spread = max(abs(val) * 0.3, 0.01)
            param_ranges[f"{feat}_thresh"] = [
                round(val - spread, 6),
                round(val + spread, 6),
                "float",
            ]
        param_ranges["min_rules_match"] = [
            max(1, self.config.min_rules_match - 1),
            min(len(long_rules), self.config.min_rules_match + 2),
            "int",
        ]

        strategy_data = {
            "long_rules": long_rules,
            "short_rules": short_rules,
            "min_rules_match": self.config.min_rules_match,
            "param_ranges": param_ranges,
            "diagnostics": {
                "model": candidate.name,
                "target_config": candidate.target_config,
                "regime": regime.regime,
                "regime_confidence": regime.confidence,
                "composite_score": best.composite_score,
                "sharpe": best.sharpe,
                "max_drawdown": best.max_drawdown,
                "profit_factor": best.profit_factor,
                "win_rate": best.win_rate,
                "total_trades": best.total_trades,
            },
            "meta": {
                "auto_generated": True,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "pipeline": "auto_discoverer",
            },
        }

        deploy_path = Path(_PROJECT_ROOT) / self.config.deploy_path
        deploy_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path = deploy_path.with_suffix(deploy_path.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(strategy_data, f, indent=2, ensure_ascii=False)
            tmp_path.replace(deploy_path)
            logger.info(f"✅ Deployed strategy to {deploy_path}")
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    def run_cycle(self, df: pd.DataFrame) -> DiscoveryResult:
        """Execute one full discovery cycle."""
        t0 = time.perf_counter()

        logger.info("=" * 70)
        logger.info("AUTO DISCOVERER — New Cycle")
        logger.info("=" * 70)
        logger.info(f"Data: {len(df):,} bars ({df.index[0]} → {df.index[-1]})")

        # Step 1: Features
        logger.info("\n[1/6] Generating features...")
        features = generate_features(df)
        features = features.ffill().fillna(0)
        logger.info(f"  Generated {features.shape[1]} features")

        # Step 2: Regime
        logger.info("\n[2/6] Detecting market regime...")
        regime = self.regime_detector.detect(df)
        logger.info(
            f"  Regime: {regime.regime} | ADX={regime.adx:.1f} | "
            f"ATR%={regime.atr_percentile:.2f} | conf={regime.confidence:.2f}"
        )

        # Step 3: Multi-horizon targets
        logger.info("\n[3/6] Creating targets...")
        target_configs = self._build_targets_from_close(df["close"])
        logger.info(f"  Target configs: {len(target_configs)}")

        # Step 4: Train models
        logger.info("\n[4/6] Training model zoo...")
        all_candidates: list[ModelCandidate] = []

        for target_label, target_series in target_configs:
            clean_mask = features.notna().all(axis=1) & target_series.notna()
            X_clean = features[clean_mask]
            y_clean = target_series[clean_mask]

            if len(X_clean) < 1000:
                logger.info(
                    f"  {target_label}: skipped ({len(X_clean)} clean rows)"
                )
                continue

            candidates = self.model_zoo.train_all(X_clean, y_clean, target_label)
            all_candidates.extend(candidates)
            logger.info(f"  {target_label}: {len(candidates)} candidates")

        if not all_candidates:
            elapsed = time.perf_counter() - t0
            logger.warning("No valid candidates generated")
            return DiscoveryResult(
                action="no_valid_candidates",
                regime=regime.regime,
                best_score=None,
                current_score=0.0,
                all_scores=[],
                elapsed_seconds=round(elapsed, 2),
            )

        # Step 5: Evaluate via backtest
        logger.info(
            f"\n[5/6] Evaluating {len(all_candidates)} candidates via backtest..."
        )
        all_scores: list[StrategyScore] = []

        for candidate in all_candidates:
            target_series = self._get_target_for_config(
                df["close"], candidate.target_config,
            )
            if target_series is None:
                continue

            score = self.evaluator.evaluate(candidate, df, features, target_series)
            if score is not None:
                all_scores.append(score)

        if not all_scores:
            elapsed = time.perf_counter() - t0
            logger.warning("No candidates passed evaluation")
            return DiscoveryResult(
                action="no_valid_candidates",
                regime=regime.regime,
                best_score=None,
                current_score=0.0,
                all_scores=[],
                elapsed_seconds=round(elapsed, 2),
            )

        # Step 6: Compare and decide
        logger.info(f"\n[6/6] Comparing {len(all_scores)} evaluated candidates...")
        all_scores.sort(key=lambda s: s.composite_score, reverse=True)
        best = all_scores[0]

        current_score = self._get_current_score(regime.regime)
        improvement = best.composite_score - current_score
        should_deploy = improvement >= self.config.min_improvement

        logger.info(f"\n{'=' * 50}")
        logger.info(f"  Best:    {best.candidate_name}/{best.target_config}")
        logger.info(f"  Score:   {best.composite_score:.4f}")
        logger.info(f"  Current: {current_score:.4f}")
        logger.info(f"  Δ:       {improvement:+.4f}")
        logger.info(f"  Deploy:  {'YES' if should_deploy else 'NO'}")
        logger.info(f"{'=' * 50}")

        action = "deploy" if should_deploy else "keep_current"
        self._archive_results(all_scores, regime, deployed=should_deploy)

        if should_deploy:
            self._deploy_best(best, all_candidates, df, features, regime)

        elapsed = time.perf_counter() - t0
        logger.info(f"\nDiscovery cycle complete in {elapsed:.1f}s")

        return DiscoveryResult(
            action=action,
            regime=regime.regime,
            best_score=best,
            current_score=current_score,
            all_scores=all_scores,
            elapsed_seconds=round(elapsed, 2),
        )


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Auto Strategy Discoverer")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="6,12", help="Forward bar horizons")
    parser.add_argument("--thresholds", default="0.3", help="% thresholds")
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--min-improvement", type=float, default=0.1)
    parser.add_argument("--risk", type=float, default=0.02)
    parser.add_argument("--leverage", type=int, default=10)
    args = parser.parse_args()

    # Load data
    data_path = Path(_PROJECT_ROOT) / "data" / "historical" / f"{args.symbol}USDT_15m.csv"
    if not data_path.exists():
        logger.error(f"Data not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")

    config = DiscoveryConfig(
        horizons=tuple(int(x) for x in args.horizons.split(",")),
        thresholds=tuple(float(x) for x in args.thresholds.split(",")),
        max_candidates=args.max_candidates,
        min_improvement=args.min_improvement,
        risk_per_trade=args.risk,
        leverage=args.leverage,
    )

    discoverer = AutoDiscoverer(config)
    result = discoverer.run_cycle(df)

    logger.info(f"\n{'=' * 70}")
    logger.info(f"RESULT: {result.action}")
    logger.info(f"REGIME: {result.regime}")
    if result.best_score:
        logger.info(f"BEST:   {result.best_score.candidate_name}")
        logger.info(f"SCORE:  {result.best_score.composite_score:.4f}")
    logger.info(f"TIME:   {result.elapsed_seconds:.1f}s")
    logger.info(f"{'=' * 70}")


if __name__ == "__main__":
    main()
