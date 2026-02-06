"""
Unit Tests for Phase 5 Modules

Tests for:
- AdvancedFeatureSelector
- DataValidator
- OnlineLearner & ModelVersionManager
- MarketMicrostructure
- MonteCarloSimulator
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestAdvancedFeatureSelector:
    """Tests for AdvancedFeatureSelector."""
    
    @pytest.fixture
    def sample_features(self):
        """Create sample feature DataFrame."""
        np.random.seed(42)
        n = 100
        return pd.DataFrame({
            'feature_a': np.random.randn(n),
            'feature_b': np.random.randn(n),
            'feature_c': np.random.randn(n) * 0.5 + np.random.randn(n),  # Correlated with a
            'feature_d': np.random.randn(n),
        })
    
    @pytest.fixture
    def sample_labels(self):
        """Create sample labels."""
        np.random.seed(42)
        return pd.Series(np.random.choice([0, 1], 100))
    
    def test_import(self):
        """Test module import."""
        from ml.feature_pipeline import AdvancedFeatureSelector
        selector = AdvancedFeatureSelector()
        assert selector is not None
    
    def test_clip_outliers(self, sample_features):
        """Test outlier clipping."""
        from ml.feature_pipeline import AdvancedFeatureSelector
        
        selector = AdvancedFeatureSelector(outlier_multiplier=3.0)
        
        # Add outliers
        features = sample_features.copy()
        features.iloc[0, 0] = 100  # Extreme outlier
        
        clipped = selector.clip_outliers(features)
        
        assert clipped.iloc[0, 0] < 100  # Should be clipped
        assert clipped.iloc[0, 0] < features['feature_a'].mean() + 10 * features['feature_a'].std()
    
    def test_remove_correlated_features(self, sample_features):
        """Test correlation removal."""
        from ml.feature_pipeline import AdvancedFeatureSelector
        
        # Create highly correlated features
        features = sample_features.copy()
        features['corr_a'] = features['feature_a'] * 1.01 + 0.001  # Very correlated
        
        selector = AdvancedFeatureSelector(correlation_threshold=0.9)
        result = selector.remove_correlated_features(features)
        
        # Should have fewer columns
        assert len(result.columns) < len(features.columns)
    
    def test_fit_transform(self, sample_features, sample_labels):
        """Test full fit_transform pipeline."""
        from ml.feature_pipeline import AdvancedFeatureSelector
        
        selector = AdvancedFeatureSelector(max_features=3)
        result = selector.fit_transform(sample_features, sample_labels)
        
        assert selector.is_fitted
        assert len(result.columns) <= 3


class TestDataValidator:
    """Tests for DataValidator."""
    
    @pytest.fixture
    def sample_ohlcv(self):
        """Create sample OHLCV DataFrame."""
        dates = pd.date_range(start='2024-01-01', periods=100, freq='5min')
        np.random.seed(42)
        
        price = 50000
        data = []
        for _ in range(100):
            change = np.random.randn() * 50
            open_p = price
            close_p = price + change
            high_p = max(open_p, close_p) + abs(np.random.randn() * 20)
            low_p = min(open_p, close_p) - abs(np.random.randn() * 20)
            volume = np.random.randint(100, 1000)
            data.append([open_p, high_p, low_p, close_p, volume])
            price = close_p
        
        df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = dates
        return df
    
    def test_import(self):
        """Test module import."""
        from data.update_historical import DataValidator
        validator = DataValidator()
        assert validator is not None
    
    def test_check_ohlc_integrity_valid(self, sample_ohlcv):
        """Test OHLC integrity check with valid data."""
        from data.update_historical import DataValidator
        
        validator = DataValidator()
        is_valid, invalid_rows = validator.check_ohlc_integrity(sample_ohlcv)
        
        assert is_valid
        assert len(invalid_rows) == 0
    
    def test_check_ohlc_integrity_invalid(self, sample_ohlcv):
        """Test OHLC integrity check with invalid data."""
        from data.update_historical import DataValidator
        
        df = sample_ohlcv.copy()
        df.iloc[0, df.columns.get_loc('high')] = df.iloc[0, df.columns.get_loc('low')] - 1  # high < low
        
        validator = DataValidator()
        is_valid, invalid_rows = validator.check_ohlc_integrity(df)
        
        assert not is_valid
        assert 0 in invalid_rows
    
    def test_auto_fix(self, sample_ohlcv):
        """Test auto-fix functionality."""
        from data.update_historical import DataValidator
        
        df = sample_ohlcv.copy()
        # Corrupt data
        df.iloc[0, df.columns.get_loc('high')] = df.iloc[0, df.columns.get_loc('low')] - 1
        
        validator = DataValidator()
        fixed = validator.auto_fix(df)
        
        # Should be fixed now
        is_valid, _ = validator.check_ohlc_integrity(fixed)
        assert is_valid


class TestOnlineLearner:
    """Tests for OnlineLearner."""
    
    def test_import(self):
        """Test module import."""
        from ml.online_learning import OnlineLearner, TradeFeatures
        learner = OnlineLearner()
        assert learner is not None
    
    def test_predict(self):
        """Test prediction."""
        from ml.online_learning import OnlineLearner, TradeFeatures
        
        learner = OnlineLearner()
        
        features = TradeFeatures(
            price_change_1m=0.01,
            price_change_5m=0.02,
            price_change_15m=0.03,
            volatility_ratio=1.0,
            volume_ratio=1.0,
            signal_confidence=0.7,
            regime='trend',
            strategy='momentum',
            hour=10,
            day_of_week=2,
        )
        
        prob = learner.predict(features)
        assert 0 <= prob <= 1
    
    def test_update(self):
        """Test model update."""
        from ml.online_learning import OnlineLearner, TradeFeatures
        
        learner = OnlineLearner()
        initial_samples = learner.n_samples
        
        features = TradeFeatures(
            price_change_1m=0.01,
            price_change_5m=0.02,
            price_change_15m=0.03,
            volatility_ratio=1.0,
            volume_ratio=1.0,
            signal_confidence=0.7,
            regime='trend',
            strategy='momentum',
            hour=10,
            day_of_week=2,
        )
        
        learner.update(features, outcome=True)
        
        assert learner.n_samples == initial_samples + 1


class TestModelVersionManager:
    """Tests for ModelVersionManager."""
    
    def test_import(self):
        """Test module import."""
        from ml.online_learning import ModelVersionManager
        vm = ModelVersionManager(models_dir='models/test_versions')
        assert vm is not None
    
    def test_get_version(self):
        """Test version counting."""
        from ml.online_learning import ModelVersionManager
        
        vm = ModelVersionManager(models_dir='models/test_versions')
        version = vm.get_current_version()
        
        assert version >= 0


class TestMarketMicrostructure:
    """Tests for MarketMicrostructure."""
    
    @pytest.fixture
    def sample_ohlcv(self):
        """Create sample OHLCV DataFrame."""
        np.random.seed(42)
        dates = pd.date_range(start='2024-01-01', periods=100, freq='5min')
        
        price = 50000
        data = []
        for _ in range(100):
            change = np.random.randn() * 50
            open_p = price
            close_p = price + change
            high_p = max(open_p, close_p) + abs(np.random.randn() * 20)
            low_p = min(open_p, close_p) - abs(np.random.randn() * 20)
            volume = np.random.randint(100, 1000)
            data.append([open_p, high_p, low_p, close_p, volume])
            price = close_p
        
        return pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'], index=dates)
    
    def test_import(self):
        """Test module import."""
        from analysis.market_microstructure import MarketMicrostructure
        mm = MarketMicrostructure()
        assert mm is not None
    
    def test_volume_profile(self, sample_ohlcv):
        """Test volume profile calculation."""
        from analysis.market_microstructure import VolumeProfile
        
        vp = VolumeProfile(num_bins=50)
        result = vp.calculate(sample_ohlcv)
        
        assert result.poc > 0
        assert result.value_area_high >= result.value_area_low
        assert len(result.high_volume_nodes) > 0
    
    def test_order_flow(self, sample_ohlcv):
        """Test order flow analysis."""
        from analysis.market_microstructure import OrderFlowAnalyzer
        
        ofa = OrderFlowAnalyzer()
        result = ofa.analyze(sample_ohlcv)
        
        assert result.imbalance_ratio > 0
        assert result.trend_bias in ['bullish', 'bearish', 'neutral']
    
    def test_full_analysis(self, sample_ohlcv):
        """Test full microstructure analysis."""
        from analysis.market_microstructure import MarketMicrostructure
        
        mm = MarketMicrostructure()
        result = mm.full_analysis(sample_ohlcv)
        
        assert 'volume_profile' in result
        assert 'support_resistance' in result
        assert 'order_flow' in result


class TestMonteCarloSimulator:
    """Tests for MonteCarloSimulator."""
    
    def test_import(self):
        """Test module import."""
        from analysis.monte_carlo import MonteCarloSimulator
        mc = MonteCarloSimulator(trade_pnls=[100, -50, 200])
        assert mc is not None
    
    def test_run_simulation(self):
        """Test simulation run."""
        from analysis.monte_carlo import MonteCarloSimulator
        
        np.random.seed(42)
        trades = [np.random.uniform(-100, 200) for _ in range(30)]
        
        mc = MonteCarloSimulator(trade_pnls=trades)
        mc.run_simulation(n_runs=50)
        
        assert mc.summary is not None
        assert mc.summary.median_final_equity > 0
    
    def test_var_calculation(self):
        """Test VaR/CVaR calculation."""
        from analysis.monte_carlo import MonteCarloSimulator
        
        np.random.seed(42)
        trades = [np.random.uniform(-100, 200) for _ in range(30)]
        
        mc = MonteCarloSimulator(trade_pnls=trades)
        mc.run_simulation(n_runs=100)
        
        # Use get_var() and get_cvar() methods
        var_95 = mc.get_var(0.95)
        cvar_95 = mc.get_cvar(0.95)
        
        assert var_95 is not None
        assert cvar_95 is not None
        # VaR can be negative if strategy is profitable (gain instead of loss)


if __name__ == "__main__":
    pytest.main([__file__, '-v', '--tb=short'])
