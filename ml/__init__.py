"""ML Module - TradeML Professional Components"""

from ml.feature_pipeline import (
    FeaturePipeline,
    FeatureConfig,
    TripleBarrierLabeler,
)

from ml.regime_classifier import (
    RegimeClassifier,
    MarketRegime,
    RegimePrediction,
)

from ml.position_sizing import (
    AdvancedPositionSizer,
    PositionSizeResult,
)

from ml.realistic_backtest import (
    RealisticBacktest,
    TradingCosts,
    BacktestResult,
    BacktestTrade,
    WalkForwardAnalyzer,
    MonteCarloSimulator,
)

from ml.advanced_optimizer import (
    AdvancedOptimizer,
    OptimizationResult,
)

from ml.meta_learner import (
    MetaLearner,
    StrategyChoice,
    StrategyPrediction,
)

from ml.drift_detector import (
    ConceptDriftDetector,
    DriftStatus,
)

from ml.stress_testing import (
    AdversarialTester,
    StressTestResult,
    MonteCarloResult,
)

from ml.portfolio_optimizer import (
    PortfolioOptimizer,
    PortfolioWeights,
)

from ml.rl_agent import (
    PPOAgent,
    TradingEnvironment,
    RLAction,
    RLState,
)

from ml.academic_report import (
    AcademicReportGenerator,
    ReportMetrics,
)


__all__ = [
    # Feature engineering
    'FeaturePipeline',
    'FeatureConfig',
    'TripleBarrierLabeler',
    
    # Regime classification
    'RegimeClassifier',
    'MarketRegime',
    'RegimePrediction',
    
    # Position sizing
    'AdvancedPositionSizer',
    'PositionSizeResult',
    
    # Backtesting
    'RealisticBacktest',
    'TradingCosts',
    'BacktestResult',
    'BacktestTrade',
    'WalkForwardAnalyzer',
    'MonteCarloSimulator',
    
    # Optimization
    'AdvancedOptimizer',
    'OptimizationResult',
    
    # Meta-learning
    'MetaLearner',
    'StrategyChoice',
    'StrategyPrediction',
    
    # Drift detection
    'ConceptDriftDetector',
    'DriftStatus',
    
    # Stress testing
    'AdversarialTester',
    'StressTestResult',
    'MonteCarloResult',
    
    # Portfolio
    'PortfolioOptimizer',
    'PortfolioWeights',
    
    # RL
    'PPOAgent',
    'TradingEnvironment',
    'RLAction',
    'RLState',
    
    # Reporting
    'AcademicReportGenerator',
    'ReportMetrics',
]
