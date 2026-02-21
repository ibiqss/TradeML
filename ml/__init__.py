# -*- coding: utf-8 -*-
"""Machine-learning modules for strategy research and live routing.

This package hosts three connected layers:

- Research: feature generation, indicator analysis, discovery pipeline.
- Governance: candidate/active strategy artifacts + promotion gates.
- Runtime: signal utilities reused by live strategy adapters.

Design goal:
Keep train/backtest/live feature semantics aligned to minimize data skew.
"""

from .feature_engine import generate_features, generate_target, generate_multi_targets

__all__ = [
    "generate_features",
    "generate_target",
    "generate_multi_targets",
]
