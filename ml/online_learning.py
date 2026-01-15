"""
Online Learning Module

Implements incremental model updates for real-time learning.
Uses River library for streaming ML.
"""

from typing import Dict, Optional, List, Any
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pickle
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import River, fallback to simple implementation if not available
try:
    from river import linear_model, preprocessing, metrics, compose
    RIVER_AVAILABLE = True
except ImportError:
    RIVER_AVAILABLE = False
    logger.warning("⚠️ River not installed. Using simple online learning implementation.")


@dataclass
class TradeFeatures:
    """Features extracted from a trade for learning."""
    # Market features
    price_change_1m: float
    price_change_5m: float
    price_change_15m: float
    volatility_ratio: float
    volume_ratio: float
    
    # Signal features
    signal_confidence: float
    regime: str
    strategy: str
    
    # Time features
    hour: int
    day_of_week: int
    
    # Outcome
    pnl: Optional[float] = None
    is_win: Optional[bool] = None


class OnlineLearner:
    """
    Online learning model for trade outcome prediction.
    
    Features:
    - Incremental updates after each trade
    - No retraining needed
    - Adapts to market changes
    """
    
    def __init__(self, model_path: str = "models/online_learner.pkl"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.accuracy_metric = None
        self.n_samples = 0
        
        self._init_model()
    
    def _init_model(self):
        """Initialize or load the online model."""
        if Path(self.model_path).exists():
            self.load_model()
        else:
            self._create_new_model()
    
    def _create_new_model(self):
        """Create a new online learning model."""
        if RIVER_AVAILABLE:
            # River-based model
            self.scaler = preprocessing.StandardScaler()
            self.model = compose.Pipeline(
                self.scaler,
                linear_model.LogisticRegression(l2=0.01)
            )
            self.accuracy_metric = metrics.Accuracy()
            logger.info("✅ Created new River online model")
        else:
            # Simple fallback implementation
            self.model = SimpleOnlineLogisticRegression()
            logger.info("✅ Created simple online model")
        
        self.n_samples = 0
    
    def _extract_features(self, trade_features: TradeFeatures) -> Dict:
        """Extract feature dictionary from TradeFeatures."""
        return {
            'price_change_1m': trade_features.price_change_1m,
            'price_change_5m': trade_features.price_change_5m,
            'price_change_15m': trade_features.price_change_15m,
            'volatility_ratio': trade_features.volatility_ratio,
            'volume_ratio': trade_features.volume_ratio,
            'signal_confidence': trade_features.signal_confidence,
            'hour': trade_features.hour / 24.0,  # Normalize
            'day_of_week': trade_features.day_of_week / 7.0,
            # One-hot encode regime
            'regime_trend': 1 if 'trend' in trade_features.regime.lower() else 0,
            'regime_range': 1 if 'range' in trade_features.regime.lower() else 0,
            'regime_volatile': 1 if 'volatile' in trade_features.regime.lower() else 0,
            # One-hot encode strategy
            'strategy_momentum': 1 if 'momentum' in trade_features.strategy.lower() else 0,
            'strategy_breakout': 1 if 'breakout' in trade_features.strategy.lower() else 0,
            'strategy_mean_rev': 1 if 'mean' in trade_features.strategy.lower() else 0,
        }
    
    def predict(self, trade_features: TradeFeatures) -> float:
        """
        Predict win probability for a trade.
        
        Returns:
            float: Win probability between 0 and 1
        """
        features = self._extract_features(trade_features)
        
        if RIVER_AVAILABLE:
            try:
                proba = self.model.predict_proba_one(features)
                return proba.get(True, 0.5) if proba else 0.5
            except:
                return 0.5
        else:
            return self.model.predict(features)
    
    def update(self, trade_features: TradeFeatures, outcome: bool):
        """
        Update model with new trade outcome.
        
        Args:
            trade_features: Features of the trade
            outcome: True if trade was profitable
        """
        features = self._extract_features(trade_features)
        
        if RIVER_AVAILABLE:
            # Update River model
            y_pred = self.model.predict_proba_one(features)
            self.accuracy_metric.update(outcome, y_pred.get(True, 0.5) > 0.5 if y_pred else False)
            self.model.learn_one(features, outcome)
        else:
            # Update simple model
            self.model.update(features, outcome)
        
        self.n_samples += 1
        
        if self.n_samples % 10 == 0:
            self.save_model()
            logger.info(f"📊 Online model updated: {self.n_samples} samples")
    
    def get_accuracy(self) -> float:
        """Get current model accuracy."""
        if RIVER_AVAILABLE and self.accuracy_metric:
            return self.accuracy_metric.get()
        else:
            return self.model.get_accuracy() if hasattr(self.model, 'get_accuracy') else 0.5
    
    def save_model(self):
        """Save model to disk."""
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'model': self.model,
            'scaler': self.scaler,
            'accuracy_metric': self.accuracy_metric,
            'n_samples': self.n_samples,
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"💾 Model saved: {self.model_path}")
    
    def load_model(self):
        """Load model from disk."""
        try:
            with open(self.model_path, 'rb') as f:
                state = pickle.load(f)
            
            self.model = state['model']
            self.scaler = state.get('scaler')
            self.accuracy_metric = state.get('accuracy_metric')
            self.n_samples = state.get('n_samples', 0)
            
            logger.info(f"✅ Model loaded: {self.n_samples} samples trained")
        except Exception as e:
            logger.warning(f"⚠️ Could not load model: {e}. Creating new model.")
            self._create_new_model()
    
    def get_stats(self) -> Dict:
        """Get model statistics."""
        return {
            'n_samples': self.n_samples,
            'accuracy': self.get_accuracy(),
            'model_type': 'river' if RIVER_AVAILABLE else 'simple',
        }


class SimpleOnlineLogisticRegression:
    """
    Simple online logistic regression implementation.
    Fallback when River is not available.
    """
    
    def __init__(self, learning_rate: float = 0.01):
        self.lr = learning_rate
        self.weights = {}
        self.bias = 0.0
        self.n_correct = 0
        self.n_total = 0
    
    def _sigmoid(self, z: float) -> float:
        """Sigmoid activation."""
        z = max(-500, min(500, z))  # Prevent overflow
        return 1 / (1 + np.exp(-z))
    
    def predict(self, features: Dict) -> float:
        """Predict probability."""
        z = self.bias
        for key, value in features.items():
            z += self.weights.get(key, 0.0) * value
        return self._sigmoid(z)
    
    def update(self, features: Dict, outcome: bool):
        """Update weights with new sample."""
        pred = self.predict(features)
        y = 1.0 if outcome else 0.0
        error = y - pred
        
        # Update weights
        for key, value in features.items():
            if key not in self.weights:
                self.weights[key] = 0.0
            self.weights[key] += self.lr * error * value
        
        self.bias += self.lr * error
        
        # Track accuracy
        if (pred > 0.5) == outcome:
            self.n_correct += 1
        self.n_total += 1
    
    def get_accuracy(self) -> float:
        """Get current accuracy."""
        return self.n_correct / self.n_total if self.n_total > 0 else 0.5


class SignalFilter:
    """
    Uses online model to filter trade signals.
    """
    
    def __init__(self, min_win_probability: float = 0.55):
        self.learner = OnlineLearner()
        self.min_probability = min_win_probability
    
    def should_take_trade(self, features: TradeFeatures) -> bool:
        """
        Check if trade should be taken based on model prediction.
        """
        probability = self.learner.predict(features)
        return probability >= self.min_probability
    
    def record_outcome(self, features: TradeFeatures, outcome: bool):
        """Record trade outcome for learning."""
        self.learner.update(features, outcome)
    
    def get_probability(self, features: TradeFeatures) -> float:
        """Get win probability for a trade."""
        return self.learner.predict(features)


# Example usage
if __name__ == "__main__":
    # Create learner
    learner = OnlineLearner()
    
    # Simulate some trades
    for i in range(20):
        features = TradeFeatures(
            price_change_1m=np.random.randn() * 0.01,
            price_change_5m=np.random.randn() * 0.02,
            price_change_15m=np.random.randn() * 0.03,
            volatility_ratio=0.8 + np.random.rand() * 0.4,
            volume_ratio=0.5 + np.random.rand(),
            signal_confidence=0.5 + np.random.rand() * 0.5,
            regime='trend' if np.random.rand() > 0.5 else 'range',
            strategy='momentum' if np.random.rand() > 0.5 else 'breakout',
            hour=np.random.randint(0, 24),
            day_of_week=np.random.randint(0, 7),
        )
        
        # Simulate outcome (biased toward wins for good features)
        win_prob = 0.5 + features.signal_confidence * 0.2
        outcome = np.random.rand() < win_prob
        
        # Predict then update
        pred = learner.predict(features)
        learner.update(features, outcome)
        
        print(f"Trade {i+1}: Predicted={pred:.2f}, Actual={'WIN' if outcome else 'LOSS'}")
    
    print(f"\nModel stats: {learner.get_stats()}")
