"""
ML Module

Contains:
- RegimeClassifier: Market regime detection
- FeaturePipeline: Technical indicator calculation
- AdvancedFeatureSelector: SHAP-based feature selection
- RealisticBacktest: Backtest with costs
- OnlineLearner: Incremental learning
- ModelVersionManager: Model versioning
"""

from ml.regime_classifier import RegimeClassifier
from ml.feature_pipeline import FeaturePipeline, AdvancedFeatureSelector
from ml.realistic_backtest import RealisticBacktest
from ml.online_learning import OnlineLearner, TradeFeatures, ModelVersionManager, WeeklyRetrainer

__all__ = [
    'RegimeClassifier',
    'FeaturePipeline',
    'AdvancedFeatureSelector',
    'RealisticBacktest',
    'OnlineLearner',
    'TradeFeatures',
    'ModelVersionManager',
    'WeeklyRetrainer',
]

