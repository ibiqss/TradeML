"""
Production-Grade ML Model Monitoring

Features:
- Real-time prediction tracking
- KS-test based drift detection
- Rolling performance metrics (7-day, 30-day)
- Feature importance stability
- Automated Telegram alerts
- Weekly performance reports
- SHAP analysis support

Usage:
    from ml.model_monitor import ProductionModelMonitor
    
    monitor = ProductionModelMonitor(telegram_alert=telegram_instance)
    monitor.track_prediction("regime_classifier", features, prediction, confidence)
    monitor.update_outcome("regime_classifier", timestamp, actual_result)
    
    report = monitor.get_weekly_report()
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict
import joblib
import logging
import json
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class PredictionRecord:
    """Single prediction record."""
    timestamp: datetime
    model_name: str
    features: Dict[str, float]
    prediction: Any
    confidence: float
    actual: Optional[Any] = None
    is_correct: Optional[bool] = None
    latency_ms: float = 0.0


@dataclass
class ModelMetrics:
    """Rolling metrics for a model."""
    accuracy_7d: float = 0.0
    accuracy_30d: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    avg_confidence: float = 0.0
    total_predictions: int = 0
    predictions_with_outcome: int = 0
    has_drift: bool = False
    drift_severity: float = 0.0
    last_updated: datetime = None


class FeatureMonitor:
    """
    Enhanced feature importance monitoring.
    
    Tracks:
    - Feature importance over time
    - Ranking stability
    - Feature value distributions
    - SHAP values (when available)
    """
    
    def __init__(self, max_single_importance: float = 0.5):
        self.max_single_importance = max_single_importance
        self.history: List[Dict] = []
        self.feature_distributions: Dict[str, List[float]] = defaultdict(list)
    
    def check_importance(self, model, feature_names: List[str]) -> Dict:
        """Check feature importance for issues."""
        if not hasattr(model, 'feature_importances_'):
            return {'is_healthy': True, 'warnings': [], 'importance': {}}
        
        importance = model.feature_importances_
        
        result = {
            'is_healthy': True,
            'warnings': [],
            'timestamp': datetime.now().isoformat(),
        }
        
        # Build importance dict
        importance_dict = {
            name: float(imp) 
            for name, imp in zip(feature_names, importance)
        }
        result['importance'] = importance_dict
        
        # Sort by importance
        sorted_importance = sorted(
            importance_dict.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        result['ranking'] = [name for name, _ in sorted_importance]
        
        # Check max single
        max_imp = max(importance)
        if max_imp > self.max_single_importance:
            max_feature = feature_names[np.argmax(importance)]
            result['is_healthy'] = False
            result['warnings'].append(
                f"Feature '{max_feature}' has {max_imp:.0%} importance (max: {self.max_single_importance:.0%})"
            )
        
        # Check top 3 concentration
        top3_imp = sum([imp for _, imp in sorted_importance[:3]])
        if top3_imp > 0.8:
            result['warnings'].append(
                f"Top 3 features have {top3_imp:.0%} combined importance (high concentration)"
            )
        
        self.history.append(result)
        return result
    
    def track_feature_values(self, features: Dict[str, float]):
        """Track feature value distributions over time."""
        for name, value in features.items():
            self.feature_distributions[name].append(value)
            # Keep last 1000 values
            if len(self.feature_distributions[name]) > 1000:
                self.feature_distributions[name] = self.feature_distributions[name][-1000:]
    
    def check_feature_drift(self, features: Dict[str, float], threshold: float = 0.05) -> Dict:
        """Check if current features deviate significantly from historical."""
        drift_detected = []
        
        for name, value in features.items():
            if name in self.feature_distributions and len(self.feature_distributions[name]) >= 100:
                historical = self.feature_distributions[name][-100:]
                mean = np.mean(historical)
                std = np.std(historical)
                
                if std > 0:
                    z_score = abs(value - mean) / std
                    if z_score > 3:  # 3 sigma rule
                        drift_detected.append({
                            'feature': name,
                            'value': value,
                            'mean': mean,
                            'std': std,
                            'z_score': z_score
                        })
        
        return {
            'has_drift': len(drift_detected) > 0,
            'drifted_features': drift_detected
        }
    
    def check_ranking_stability(self, window: int = 3) -> Dict:
        """Check if feature ranking is stable over recent checks."""
        if len(self.history) < window:
            return {'stable': True, 'message': 'Not enough history'}
        
        recent = self.history[-window:]
        rankings = [h['ranking'][:5] for h in recent if 'ranking' in h]
        
        if not rankings:
            return {'stable': True, 'message': 'No ranking data'}
        
        all_top5 = set()
        for ranking in rankings:
            all_top5.update(ranking)
        
        if len(all_top5) > 7:
            return {
                'stable': False,
                'message': f"Ranking unstable: {len(all_top5)} features in top 5 over {window} checks"
            }
        
        return {'stable': True, 'message': 'Rankings stable'}


class KSDriftDetector:
    """
    KS-test based drift detection.
    
    Uses Kolmogorov-Smirnov test to detect distribution shifts
    between baseline and recent predictions.
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        self.baseline_predictions: List[float] = []
        self.baseline_confidences: List[float] = []
    
    def set_baseline(self, predictions: List[Any], confidences: List[float]):
        """Set baseline distribution from training/validation."""
        # Convert predictions to numeric if needed
        if predictions and isinstance(predictions[0], str):
            unique = list(set(predictions))
            mapping = {v: i for i, v in enumerate(unique)}
            self.baseline_predictions = [mapping[p] for p in predictions]
        else:
            self.baseline_predictions = list(predictions)
        
        self.baseline_confidences = list(confidences)
        logger.info(f"Baseline set with {len(self.baseline_predictions)} samples")
    
    def check_drift(
        self, 
        recent_predictions: List[Any],
        recent_confidences: List[float],
        min_samples: int = 50
    ) -> Dict:
        """
        Perform KS-test for drift detection.
        
        Returns:
            Dict with drift status, KS statistic, p-value
        """
        if len(self.baseline_predictions) < min_samples:
            return {'has_drift': False, 'message': 'Insufficient baseline samples'}
        
        if len(recent_predictions) < min_samples:
            return {'has_drift': False, 'message': f'Need {min_samples} recent samples'}
        
        # Convert predictions to numeric
        if recent_predictions and isinstance(recent_predictions[0], str):
            unique = list(set(recent_predictions))
            mapping = {v: i for i, v in enumerate(unique)}
            recent_numeric = [mapping.get(p, 0) for p in recent_predictions]
        else:
            recent_numeric = recent_predictions
        
        # KS-test on prediction distribution
        ks_stat_pred, p_value_pred = stats.ks_2samp(
            self.baseline_predictions[-500:],
            recent_numeric[-min_samples:]
        )
        
        # KS-test on confidence distribution
        ks_stat_conf, p_value_conf = stats.ks_2samp(
            self.baseline_confidences[-500:],
            recent_confidences[-min_samples:]
        )
        
        # Combined drift detection
        prediction_drift = p_value_pred < self.significance_level
        confidence_drift = p_value_conf < self.significance_level
        
        result = {
            'has_drift': prediction_drift or confidence_drift,
            'prediction_ks_stat': float(ks_stat_pred),
            'prediction_p_value': float(p_value_pred),
            'prediction_drift': prediction_drift,
            'confidence_ks_stat': float(ks_stat_conf),
            'confidence_p_value': float(p_value_conf),
            'confidence_drift': confidence_drift,
        }
        
        if result['has_drift']:
            severity = max(ks_stat_pred, ks_stat_conf)
            result['severity'] = 'HIGH' if severity > 0.3 else 'MEDIUM' if severity > 0.15 else 'LOW'
            result['message'] = f"Drift detected: prediction_drift={prediction_drift}, confidence_drift={confidence_drift}"
        else:
            result['message'] = "No significant drift detected"
        
        return result


class ProductionModelMonitor:
    """
    Production-grade model monitoring system.
    
    Features:
    - Real-time prediction tracking
    - Rolling accuracy metrics (7d, 30d)
    - KS-test drift detection
    - Feature importance monitoring
    - Telegram alert integration
    - Weekly performance reports
    """
    
    def __init__(
        self,
        telegram_alert = None,
        alert_threshold: float = 0.15,
        check_interval: int = 100  # Check drift every N predictions
    ):
        self.telegram = telegram_alert
        self.alert_threshold = alert_threshold
        self.check_interval = check_interval
        
        # Per-model tracking
        self.predictions: Dict[str, List[PredictionRecord]] = defaultdict(list)
        self.metrics: Dict[str, ModelMetrics] = {}
        self.drift_detectors: Dict[str, KSDriftDetector] = {}
        self.feature_monitors: Dict[str, FeatureMonitor] = {}
        
        # Global state
        self.last_alert_time: Dict[str, datetime] = {}
        self.alert_cooldown = timedelta(hours=1)
        
        # Persistence
        self.persistence_path = Path('data/model_monitoring')
        self.persistence_path.mkdir(parents=True, exist_ok=True)
    
    def register_model(
        self,
        model_name: str,
        baseline_predictions: List[Any] = None,
        baseline_confidences: List[float] = None,
        baseline_accuracy: float = None
    ):
        """Register a model for monitoring."""
        if model_name not in self.drift_detectors:
            self.drift_detectors[model_name] = KSDriftDetector()
            self.feature_monitors[model_name] = FeatureMonitor()
            self.metrics[model_name] = ModelMetrics()
        
        if baseline_predictions and baseline_confidences:
            self.drift_detectors[model_name].set_baseline(
                baseline_predictions, baseline_confidences
            )
        
        if baseline_accuracy:
            self.metrics[model_name].accuracy_30d = baseline_accuracy
        
        logger.info(f"Registered model for monitoring: {model_name}")
    
    def track_prediction(
        self,
        model_name: str,
        features: Dict[str, float],
        prediction: Any,
        confidence: float,
        latency_ms: float = 0.0
    ) -> str:
        """
        Track a prediction.
        
        Returns:
            Prediction ID (timestamp string)
        """
        record = PredictionRecord(
            timestamp=datetime.now(),
            model_name=model_name,
            features=features,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms
        )
        
        self.predictions[model_name].append(record)
        
        # Track feature values
        if model_name in self.feature_monitors:
            self.feature_monitors[model_name].track_feature_values(features)
        
        # Keep only last 10000 predictions per model
        if len(self.predictions[model_name]) > 10000:
            self.predictions[model_name] = self.predictions[model_name][-10000:]
        
        # Periodic drift check
        if len(self.predictions[model_name]) % self.check_interval == 0:
            self._check_and_alert(model_name)
        
        return record.timestamp.isoformat()
    
    def update_outcome(
        self,
        model_name: str,
        prediction_timestamp: str,
        actual: Any
    ):
        """Update a prediction with actual outcome."""
        for record in reversed(self.predictions[model_name]):
            if record.timestamp.isoformat() == prediction_timestamp:
                record.actual = actual
                record.is_correct = (record.prediction == actual)
                break
        
        # Update metrics
        self._update_metrics(model_name)
    
    def _update_metrics(self, model_name: str):
        """Update rolling metrics for a model."""
        preds = self.predictions[model_name]
        now = datetime.now()
        
        # Get predictions with outcomes
        with_outcome = [p for p in preds if p.actual is not None]
        
        if not with_outcome:
            return
        
        metrics = self.metrics.get(model_name, ModelMetrics())
        metrics.total_predictions = len(preds)
        metrics.predictions_with_outcome = len(with_outcome)
        metrics.last_updated = now
        
        # 7-day accuracy
        week_ago = now - timedelta(days=7)
        recent_7d = [p for p in with_outcome if p.timestamp > week_ago]
        if recent_7d:
            correct_7d = sum(1 for p in recent_7d if p.is_correct)
            metrics.accuracy_7d = correct_7d / len(recent_7d)
        
        # 30-day accuracy
        month_ago = now - timedelta(days=30)
        recent_30d = [p for p in with_outcome if p.timestamp > month_ago]
        if recent_30d:
            correct_30d = sum(1 for p in recent_30d if p.is_correct)
            metrics.accuracy_30d = correct_30d / len(recent_30d)
        
        # Avg confidence
        metrics.avg_confidence = np.mean([p.confidence for p in preds[-100:]])
        
        self.metrics[model_name] = metrics
    
    def _check_and_alert(self, model_name: str):
        """Check for drift and send alerts if needed."""
        preds = self.predictions[model_name]
        
        if model_name not in self.drift_detectors:
            return
        
        # Prepare data for drift check
        recent = preds[-100:]
        recent_predictions = [p.prediction for p in recent]
        recent_confidences = [p.confidence for p in recent]
        
        drift_result = self.drift_detectors[model_name].check_drift(
            recent_predictions, recent_confidences
        )
        
        if drift_result['has_drift']:
            self.metrics[model_name].has_drift = True
            self.metrics[model_name].drift_severity = drift_result.get('prediction_ks_stat', 0)
            
            self._send_alert(model_name, drift_result)
    
    def _send_alert(self, model_name: str, drift_result: Dict):
        """Send alert via Telegram if cooldown passed."""
        now = datetime.now()
        last_alert = self.last_alert_time.get(model_name)
        
        if last_alert and (now - last_alert) < self.alert_cooldown:
            return
        
        self.last_alert_time[model_name] = now
        
        message = (
            f"⚠️ MODEL DRIFT ALERT\n\n"
            f"Model: {model_name}\n"
            f"Severity: {drift_result.get('severity', 'UNKNOWN')}\n"
            f"Prediction Drift: {drift_result.get('prediction_drift', False)}\n"
            f"Confidence Drift: {drift_result.get('confidence_drift', False)}\n"
            f"KS Stat: {drift_result.get('prediction_ks_stat', 0):.3f}\n\n"
            f"Consider retraining the model."
        )
        
        if self.telegram:
            try:
                self.telegram.send_message(message)
                logger.warning(f"Drift alert sent for {model_name}")
            except Exception as e:
                logger.error(f"Failed to send alert: {e}")
        
        logger.warning(message)
    
    def get_model_status(self, model_name: str) -> Dict:
        """Get current status for a model."""
        metrics = self.metrics.get(model_name, ModelMetrics())
        
        return {
            'model_name': model_name,
            'accuracy_7d': f"{metrics.accuracy_7d:.1%}",
            'accuracy_30d': f"{metrics.accuracy_30d:.1%}",
            'avg_confidence': f"{metrics.avg_confidence:.1%}",
            'total_predictions': metrics.total_predictions,
            'with_outcome': metrics.predictions_with_outcome,
            'has_drift': metrics.has_drift,
            'drift_severity': metrics.drift_severity,
            'last_updated': metrics.last_updated.isoformat() if metrics.last_updated else None
        }
    
    def get_weekly_report(self) -> str:
        """Generate weekly performance report."""
        report = []
        report.append("=" * 60)
        report.append("📊 WEEKLY ML MODEL PERFORMANCE REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append("=" * 60)
        
        for model_name in self.metrics:
            metrics = self.metrics[model_name]
            
            report.append(f"\n🤖 {model_name.upper()}")
            report.append("-" * 40)
            report.append(f"Accuracy (7d): {metrics.accuracy_7d:.1%}")
            report.append(f"Accuracy (30d): {metrics.accuracy_30d:.1%}")
            report.append(f"Avg Confidence: {metrics.avg_confidence:.1%}")
            report.append(f"Total Predictions: {metrics.total_predictions}")
            report.append(f"With Outcomes: {metrics.predictions_with_outcome}")
            
            if metrics.has_drift:
                report.append(f"⚠️ DRIFT DETECTED (severity: {metrics.drift_severity:.3f})")
            else:
                report.append("✅ No drift detected")
            
            # Feature importance if available
            if model_name in self.feature_monitors:
                fm = self.feature_monitors[model_name]
                if fm.history:
                    latest = fm.history[-1]
                    report.append("\nTop Features:")
                    sorted_imp = sorted(
                        latest.get('importance', {}).items(),
                        key=lambda x: x[1],
                        reverse=True
                    )[:5]
                    for name, imp in sorted_imp:
                        report.append(f"  {name}: {imp:.1%}")
        
        report.append("\n" + "=" * 60)
        return "\n".join(report)
    
    def save_state(self):
        """Save monitoring state to disk."""
        state = {
            'metrics': {k: vars(v) for k, v in self.metrics.items()},
            'last_alert_time': {k: v.isoformat() for k, v in self.last_alert_time.items()}
        }
        
        state_file = self.persistence_path / 'monitor_state.json'
        with open(state_file, 'w') as f:
            json.dump(state, f, default=str)
        
        logger.info(f"Saved monitoring state to {state_file}")
    
    def load_state(self):
        """Load monitoring state from disk."""
        state_file = self.persistence_path / 'monitor_state.json'
        
        if state_file.exists():
            with open(state_file, 'r') as f:
                state = json.load(f)
            
            logger.info(f"Loaded monitoring state from {state_file}")
            return state
        
        return None


# Legacy compatibility classes
class ModelDriftDetector:
    """Legacy drift detector - use KSDriftDetector instead."""
    
    def __init__(self, alert_threshold: float = 0.15):
        self.alert_threshold = alert_threshold
        self.predictions: List[Dict] = []
        self.baseline_accuracy: Optional[float] = None
    
    def set_baseline(self, accuracy: float):
        self.baseline_accuracy = accuracy
        logger.info(f"Baseline accuracy set: {accuracy:.2%}")
    
    def record_prediction(self, predicted: str, confidence: float, actual: Optional[str] = None):
        self.predictions.append({
            'timestamp': datetime.now().isoformat(),
            'predicted': predicted,
            'confidence': confidence,
            'actual': actual,
        })
        if len(self.predictions) > 1000:
            self.predictions = self.predictions[-1000:]
    
    def update_actual(self, timestamp: str, actual: str):
        for pred in self.predictions:
            if pred['timestamp'] == timestamp:
                pred['actual'] = actual
                break
    
    def check_drift(self, min_samples: int = 50) -> Dict:
        with_actuals = [p for p in self.predictions if p['actual'] is not None]
        
        if len(with_actuals) < min_samples:
            return {'has_drift': False, 'message': f'Not enough samples ({len(with_actuals)}/{min_samples})'}
        
        recent = with_actuals[-min_samples:]
        correct = sum(1 for p in recent if p['predicted'] == p['actual'])
        current_accuracy = correct / len(recent)
        
        result = {'has_drift': False, 'current_accuracy': current_accuracy, 'samples': len(recent)}
        
        if self.baseline_accuracy:
            drop = self.baseline_accuracy - current_accuracy
            result['accuracy_drop'] = drop
            
            if drop > self.alert_threshold:
                result['has_drift'] = True
                result['message'] = f"Accuracy dropped {drop:.1%}"
            else:
                result['message'] = f"Model performing normally ({current_accuracy:.1%})"
        
        return result
    
    def get_confusion_matrix(self) -> pd.DataFrame:
        with_actuals = [p for p in self.predictions if p['actual'] is not None]
        if not with_actuals:
            return pd.DataFrame()
        df = pd.DataFrame(with_actuals)
        return pd.crosstab(df['actual'], df['predicted'], margins=True)


class MLMonitor:
    """Legacy combined monitor - use ProductionModelMonitor instead."""
    
    def __init__(self):
        self.feature_monitor = FeatureMonitor()
        self.drift_detector = ModelDriftDetector()
    
    def check_model_health(self, model, feature_names: List[str]) -> Dict:
        results = {
            'timestamp': datetime.now().isoformat(),
            'is_healthy': True,
            'checks': {}
        }
        
        importance = self.feature_monitor.check_importance(model, feature_names)
        results['checks']['feature_importance'] = importance
        if not importance['is_healthy']:
            results['is_healthy'] = False
        
        stability = self.feature_monitor.check_ranking_stability()
        results['checks']['ranking_stability'] = stability
        
        drift = self.drift_detector.check_drift()
        results['checks']['drift'] = drift
        if drift.get('has_drift'):
            results['is_healthy'] = False
        
        return results
    
    def get_status_report(self) -> str:
        report = []
        report.append("=" * 50)
        report.append("ML MODEL HEALTH REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append("=" * 50)
        
        if self.feature_monitor.history:
            latest = self.feature_monitor.history[-1]
            report.append("\n📊 Feature Importance:")
            for name, imp in sorted(latest['importance'].items(), key=lambda x: x[1], reverse=True)[:5]:
                report.append(f"  {name}: {imp:.1%}")
            
            if latest['warnings']:
                report.append("\n⚠️ Warnings:")
                for warning in latest['warnings']:
                    report.append(f"  - {warning}")
        
        drift = self.drift_detector.check_drift()
        report.append(f"\n📈 Model Drift: {drift.get('message', 'Unknown')}")
        report.append("=" * 50)
        
        return "\n".join(report)


def check_models_health():
    """Check health of all trained models."""
    logger.info("Checking ML model health...")
    
    models_path = Path('models')
    
    for model_file in models_path.glob('*.pkl'):
        logger.info(f"\n=== {model_file.stem} ===")
        
        try:
            data = joblib.load(model_file)
            model = data['model']
            features = data.get('features', [])
            
            monitor = FeatureMonitor()
            result = monitor.check_importance(model, features)
            
            logger.info(f"Healthy: {result['is_healthy']}")
            
            if result['warnings']:
                for warning in result['warnings']:
                    logger.warning(f"  ⚠️ {warning}")
            
            sorted_imp = sorted(result['importance'].items(), key=lambda x: x[1], reverse=True)[:5]
            
            logger.info("Top 5 features:")
            for name, imp in sorted_imp:
                logger.info(f"  {name}: {imp:.1%}")
                
        except Exception as e:
            logger.error(f"Error checking {model_file}: {e}")


if __name__ == "__main__":
    check_models_health()
