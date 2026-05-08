# -*- coding: utf-8 -*-
"""Machine-learning modules for strategy research and live routing.

Runtime: indicator_signals, regime_detector are used by live bot.
Research: feature_engine, indicator_analyzer are used locally only.
"""

from __future__ import annotations

# Lazy imports — feature_engine may not exist on deploy server
try:
    from .feature_engine import generate_features, generate_target, generate_multi_targets

    __all__ = ["generate_features", "generate_target", "generate_multi_targets"]
except ImportError:
    __all__ = []
