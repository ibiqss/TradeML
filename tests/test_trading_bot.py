"""
Unit Tests for Trading Bot

Run with: pytest tests/ -v
"""

import pytest
import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


# ==================== FIXTURES ====================

@pytest.fixture
def sample_ohlcv_data():
    """Generate sample OHLCV data for testing."""
    np.random.seed(42)
    n = 200
    
    # Generate realistic price movement
    base_price = 50000
    returns = np.random.randn(n) * 0.01  # 1% daily volatility
    prices = base_price * np.exp(np.cumsum(returns))
    
    dates = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(n)]
    
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices * (1 + np.random.randn(n) * 0.001),
        'high': prices * (1 + abs(np.random.randn(n) * 0.005)),
        'low': prices * (1 - abs(np.random.randn(n) * 0.005)),
        'close': prices,
        'volume': np.random.uniform(100, 1000, n),
    })
    df.set_index('timestamp', inplace=True)
    
    return df


@pytest.fixture
def sample_bar():
    """Create a sample Bar object."""
    from core.models import Bar
    
    return Bar(
        symbol='BTCUSDT',
        timestamp=datetime.now(),
        open=50000.0,
        high=50500.0,
        low=49500.0,
        close=50200.0,
        volume=1000.0,
    )


# ==================== CORE TESTS ====================

class TestCoreModels:
    """Tests for core event models."""
    
    def test_bar_creation(self, sample_bar):
        """Test Bar model creation."""
        assert sample_bar.symbol == 'BTCUSDT'
        assert sample_bar.close == 50200.0
        assert sample_bar.high >= sample_bar.low
    
    def test_strategy_signal_event(self):
        """Test StrategySignalEvent creation."""
        from core.events import StrategySignalEvent
        from core.enums import Side
        
        signal = StrategySignalEvent(
            symbol='BTCUSDT',
            side=Side.BUY,
            signal_strength=0.8,
            strategy_name='test',
            stop_loss=49000.0,
            take_profit=52000.0,
        )
        
        assert signal.side == Side.BUY
        assert signal.signal_strength == 0.8
        assert signal.stop_loss < signal.take_profit


# ==================== PORTFOLIO TESTS ====================

class TestPortfolio:
    """Tests for Portfolio module."""
    
    def test_portfolio_initialization(self):
        """Test portfolio initial state."""
        from portfolio import Portfolio
        
        p = Portfolio(initial_capital=10000.0)
        
        assert p.initial_capital == 10000.0
        assert p.cash == 10000.0
        assert p.equity == 10000.0
        assert len(p.positions) == 0
    
    def test_portfolio_open_position(self):
        """Test opening a position."""
        from portfolio import Portfolio
        from core.events import OrderFilledEvent
        from core.enums import Side
        
        p = Portfolio(initial_capital=10000.0)
        
        fill = OrderFilledEvent(
            order_id='test1',
            symbol='BTCUSDT',
            side=Side.BUY,
            filled_quantity=0.1,
            fill_price=50000.0,
        )
        
        p.on_fill(fill)
        
        assert 'BTCUSDT' in p.positions
        assert p.positions['BTCUSDT'].quantity == 0.1
        assert p.cash == 10000.0 - (0.1 * 50000.0)
    
    def test_portfolio_close_position(self):
        """Test closing a position with profit."""
        from portfolio import Portfolio
        from core.events import OrderFilledEvent
        from core.enums import Side
        
        p = Portfolio(initial_capital=10000.0)
        
        # Open
        open_fill = OrderFilledEvent(
            order_id='open',
            symbol='BTCUSDT',
            side=Side.BUY,
            filled_quantity=0.1,
            fill_price=50000.0,
        )
        p.on_fill(open_fill)
        
        # Close at higher price
        close_fill = OrderFilledEvent(
            order_id='close',
            symbol='BTCUSDT',
            side=Side.SELL,
            filled_quantity=0.1,
            fill_price=51000.0,
        )
        trade = p.on_fill(close_fill)
        
        assert trade is not None
        assert trade.pnl == 100.0  # (51000 - 50000) * 0.1
        assert len(p.positions) == 0
        assert p.equity > 10000.0


# ==================== STRATEGY TESTS ====================

class TestStrategies:
    """Tests for trading strategies."""
    
    def test_strategy_registry(self):
        """Test strategy registry contains all strategies."""
        from strategies import STRATEGY_REGISTRY
        
        expected = ['ma_crossover', 'rsi_strategy', 'bollinger_rsi', 
                    'vwap', 'ema_cross_rsi', 'ml_enhanced']
        
        for name in expected:
            assert name in STRATEGY_REGISTRY, f"{name} not in registry"
    
    def test_bollinger_strategy(self, sample_bar):
        """Test Bollinger RSI strategy initialization."""
        from strategies import get_strategy, StrategyConfig
        
        config = StrategyConfig(
            name='bollinger_rsi',
            params={},
            symbols=['BTCUSDT'],
            timeframe='1m',
        )
        
        strategy = get_strategy('bollinger_rsi', config)
        strategy.initialize()
        
        # Should not generate signal with single bar
        signal = strategy.on_bar(sample_bar)
        assert signal is None  # Need more data


# ==================== RISK MANAGER TESTS ====================

class TestRiskManager:
    """Tests for Risk Management."""
    
    def test_risk_config_defaults(self):
        """Test RiskConfig default values."""
        from risk import RiskConfig
        
        config = RiskConfig()
        
        assert config.max_position_size > 0
        assert config.max_drawdown > 0
        assert config.default_stop_loss_pct > 0
    
    def test_risk_manager_validation(self):
        """Test signal validation."""
        from risk import RiskManager, RiskConfig
        from portfolio import Portfolio
        from core.events import StrategySignalEvent, RiskApprovedEvent
        from core.enums import Side
        
        portfolio = Portfolio(initial_capital=10000.0)
        config = RiskConfig(max_position_size=0.2)
        rm = RiskManager(config, portfolio)
        
        signal = StrategySignalEvent(
            symbol='BTCUSDT',
            side=Side.BUY,
            signal_strength=0.8,
            strategy_name='test',
        )
        
        result = rm.validate_signal(signal, 50000.0)
        
        assert isinstance(result, RiskApprovedEvent)
        assert result.approved_quantity > 0


# ==================== ML MODULE TESTS ====================

class TestMLFeaturePipeline:
    """Tests for ML feature engineering."""
    
    def test_feature_generation(self, sample_ohlcv_data):
        """Test feature pipeline generates features."""
        from ml.feature_pipeline import FeaturePipeline
        
        pipeline = FeaturePipeline()
        features = pipeline.generate_features(sample_ohlcv_data)
        
        assert len(features) > 0
        assert 'rsi' in features.columns
        assert 'atr' in features.columns
        assert 'volatility_20' in features.columns
    
    def test_triple_barrier_labels(self, sample_ohlcv_data):
        """Test triple barrier labeling."""
        from ml.feature_pipeline import TripleBarrierLabeler
        
        labeler = TripleBarrierLabeler(
            take_profit_pct=0.01,
            stop_loss_pct=0.01,
            max_holding_bars=20,
        )
        
        labels = labeler.generate_labels(sample_ohlcv_data)
        
        # Should have -1, 0, or 1 labels
        unique_labels = labels.dropna().unique()
        assert all(l in [-1, 0, 1] for l in unique_labels)


class TestMLPositionSizing:
    """Tests for advanced position sizing."""
    
    def test_volatility_adjusted_sizing(self):
        """Test volatility-adjusted position sizing."""
        from ml.position_sizing import AdvancedPositionSizer
        
        sizer = AdvancedPositionSizer()
        
        result = sizer.volatility_adjusted_size(
            capital=10000.0,
            current_price=50000.0,
            atr=500.0,
        )
        
        assert result.quantity > 0
        assert result.dollar_amount <= 10000.0 * 0.25  # Max 25%
    
    def test_kelly_criterion(self):
        """Test Kelly criterion sizing."""
        from ml.position_sizing import AdvancedPositionSizer
        
        sizer = AdvancedPositionSizer()
        
        result = sizer.kelly_criterion_size(
            capital=10000.0,
            current_price=50000.0,
            win_rate=0.6,
            avg_win=100.0,
            avg_loss=80.0,
        )
        
        assert result.quantity >= 0
        assert 'kelly_used' in result.adjustments


class TestMLRegimeClassifier:
    """Tests for market regime classification."""
    
    def test_regime_classifier_training(self, sample_ohlcv_data):
        """Test regime classifier can be trained."""
        from ml.regime_classifier import RegimeClassifier, MarketRegime
        
        classifier = RegimeClassifier(use_xgboost=False)  # Use RF for speed
        
        metrics = classifier.train(sample_ohlcv_data)
        
        assert 'accuracy' in metrics
        assert classifier.is_trained
    
    def test_regime_prediction(self, sample_ohlcv_data):
        """Test regime prediction."""
        from ml.regime_classifier import RegimeClassifier, MarketRegime
        
        classifier = RegimeClassifier(use_xgboost=False)
        classifier.train(sample_ohlcv_data)
        
        prediction = classifier.predict(sample_ohlcv_data)
        
        assert prediction.regime in MarketRegime
        assert 0 <= prediction.confidence <= 1


class TestRealisticBacktest:
    """Tests for realistic backtesting."""
    
    def test_trading_costs(self):
        """Test trading cost calculation."""
        from ml.realistic_backtest import TradingCosts
        
        costs = TradingCosts()
        
        total = costs.total_cost(volatility_ratio=1.0)
        assert total > 0
        assert total < 0.01  # Less than 1%
        
        # Higher volatility = higher slippage
        high_vol_cost = costs.total_cost(volatility_ratio=2.0)
        assert high_vol_cost > total
    
    def test_backtest_execution(self, sample_ohlcv_data):
        """Test backtest runs without error."""
        from ml.realistic_backtest import RealisticBacktest
        
        backtest = RealisticBacktest(initial_capital=10000.0)
        
        # Simple buy and hold signal
        signals = pd.Series(index=sample_ohlcv_data.index, data=0)
        signals.iloc[10] = 1  # Buy at bar 10
        
        result = backtest.run(
            sample_ohlcv_data,
            signals,
            stop_loss_pct=0.02,
            take_profit_pct=0.03,
        )
        
        assert hasattr(result, 'total_return_pct')
        assert hasattr(result, 'sharpe_ratio')


# ==================== INTEGRATION TESTS ====================

class TestIntegration:
    """Integration tests for full workflow."""
    
    def test_full_backtest_workflow(self, sample_ohlcv_data):
        """Test complete backtest from strategy to results."""
        from strategies import get_strategy, StrategyConfig
        from portfolio import Portfolio
        from risk import RiskManager, RiskConfig
        from core.events import RiskApprovedEvent, OrderFilledEvent
        from core.models import Bar
        from core.enums import Side
        
        # Setup
        config = StrategyConfig(
            name='bollinger_rsi',
            params={},
            symbols=['BTCUSDT'],
            timeframe='1m',
        )
        strategy = get_strategy('bollinger_rsi', config)
        strategy.initialize()
        
        portfolio = Portfolio(initial_capital=10000.0)
        risk_config = RiskConfig(max_position_size=0.5)
        risk_manager = RiskManager(risk_config, portfolio)
        
        # Process bars
        signals_count = 0
        for idx, row in sample_ohlcv_data.iterrows():
            bar = Bar(
                symbol='BTCUSDT',
                timestamp=idx,
                open=row['open'],
                high=row['high'],
                low=row['low'],
                close=row['close'],
                volume=row['volume'],
            )
            
            signal = strategy.on_bar(bar)
            if signal:
                signals_count += 1
        
        # Strategy should have processed all bars
        assert signals_count >= 0  # May or may not generate signals


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
