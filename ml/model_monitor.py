"""
Feature Importance & Model Monitoring

Tracks feature importance over time and detects model drift.
Alerts when model quality degrades.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import joblib
import logging

logger = logging.getLogger(__name__)


class FeatureMonitor:
    """
    Monitors feature importance to detect issues.
    
    Rules:
    - No single feature > 50% importance
    - Top 3 features < 80% combined importance
    - Feature ranking stability check
    """
    
    def __init__(self, max_single_importance: float = 0.5):
        self.max_single_importance = max_single_importance
        self.history: List[Dict] = []
    
    def check_importance(self, model, feature_names: List[str]) -> Dict:
        """
        Check feature importance for issues.
        
        Returns:
            Dict with 'is_healthy', 'warnings', 'importance'
        """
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
                f"Feature '{max_feature}' has {max_imp:.0%} importance (max allowed: {self.max_single_importance:.0%})"
            )
        
        # Check top 3 concentration
        top3_imp = sum([imp for _, imp in sorted_importance[:3]])
        if top3_imp > 0.8:
            result['warnings'].append(
                f"Top 3 features have {top3_imp:.0%} combined importance (high concentration)"
            )
        
        # Store in history
        self.history.append(result)
        
        return result
    
    def check_ranking_stability(self, window: int = 3) -> Dict:
        """Check if feature ranking is stable over recent checks."""
        if len(self.history) < window:
            return {'stable': True, 'message': 'Not enough history'}
        
        recent = self.history[-window:]
        rankings = [h['ranking'][:5] for h in recent]  # Top 5 features
        
        # Check if same features in top 5
        all_top5 = set()
        for ranking in rankings:
            all_top5.update(ranking)
        
        if len(all_top5) > 7:  # Too much variation in top 5
            return {
                'stable': False,
                'message': f"Ranking unstable: {len(all_top5)} different features in top 5 over {window} checks"
            }
        
        return {'stable': True, 'message': 'Rankings stable'}


class ModelDriftDetector:
    """
    Detects when model performance degrades.
    
    Tracks predictions and actual outcomes to detect drift.
    """
    
    def __init__(self, alert_threshold: float = 0.15):
        self.alert_threshold = alert_threshold  # 15% accuracy drop
        self.predictions: List[Dict] = []
        self.baseline_accuracy: Optional[float] = None
    
    def set_baseline(self, accuracy: float):
        """Set baseline accuracy from training."""
        self.baseline_accuracy = accuracy
        logger.info(f"Baseline accuracy set: {accuracy:.2%}")
    
    def record_prediction(
        self,
        predicted: str,
        confidence: float,
        actual: Optional[str] = None,
    ):
        """Record a prediction for drift tracking."""
        self.predictions.append({
            'timestamp': datetime.now().isoformat(),
            'predicted': predicted,
            'confidence': confidence,
            'actual': actual,
        })
        
        # Keep only last 1000
        if len(self.predictions) > 1000:
            self.predictions = self.predictions[-1000:]
    
    def update_actual(self, timestamp: str, actual: str):
        """Update prediction with actual outcome."""
        for pred in self.predictions:
            if pred['timestamp'] == timestamp:
                pred['actual'] = actual
                break
    
    def check_drift(self, min_samples: int = 50) -> Dict:
        """
        Check for model drift.
        
        Returns:
            Dict with 'has_drift', 'current_accuracy', 'message'
        """
        # Get predictions with actuals
        with_actuals = [p for p in self.predictions if p['actual'] is not None]
        
        if len(with_actuals) < min_samples:
            return {
                'has_drift': False,
                'message': f'Not enough samples ({len(with_actuals)}/{min_samples})'
            }
        
        # Calculate recent accuracy
        recent = with_actuals[-min_samples:]
        correct = sum(1 for p in recent if p['predicted'] == p['actual'])
        current_accuracy = correct / len(recent)
        
        result = {
            'has_drift': False,
            'current_accuracy': current_accuracy,
            'samples': len(recent),
        }
        
        # Compare to baseline
        if self.baseline_accuracy:
            drop = self.baseline_accuracy - current_accuracy
            result['accuracy_drop'] = drop
            
            if drop > self.alert_threshold:
                result['has_drift'] = True
                result['message'] = (
                    f"Accuracy dropped {drop:.1%} "
                    f"(baseline: {self.baseline_accuracy:.1%}, "
                    f"current: {current_accuracy:.1%})"
                )
            else:
                result['message'] = f"Model performing normally ({current_accuracy:.1%})"
        
        return result
    
    def get_confusion_matrix(self) -> pd.DataFrame:
        """Get confusion matrix from predictions."""
        with_actuals = [p for p in self.predictions if p['actual'] is not None]
        
        if not with_actuals:
            return pd.DataFrame()
        
        df = pd.DataFrame(with_actuals)
        return pd.crosstab(df['actual'], df['predicted'], margins=True)


class MLMonitor:
    """
    Combined monitoring for all ML models.
    """
    
    def __init__(self):
        self.feature_monitor = FeatureMonitor()
        self.drift_detector = ModelDriftDetector()
    
    def check_model_health(self, model, feature_names: List[str]) -> Dict:
        """Run all health checks on a model."""
        results = {
            'timestamp': datetime.now().isoformat(),
            'is_healthy': True,
            'checks': {}
        }
        
        # Feature importance
        importance = self.feature_monitor.check_importance(model, feature_names)
        results['checks']['feature_importance'] = importance
        if not importance['is_healthy']:
            results['is_healthy'] = False
        
        # Ranking stability
        stability = self.feature_monitor.check_ranking_stability()
        results['checks']['ranking_stability'] = stability
        
        # Drift detection
        drift = self.drift_detector.check_drift()
        results['checks']['drift'] = drift
        if drift.get('has_drift'):
            results['is_healthy'] = False
        
        return results
    
    def get_status_report(self) -> str:
        """Generate human-readable status report."""
        report = []
        report.append("=" * 50)
        report.append("ML MODEL HEALTH REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append("=" * 50)
        
        # Feature importance
        if self.feature_monitor.history:
            latest = self.feature_monitor.history[-1]
            report.append("\n📊 Feature Importance:")
            for name, imp in sorted(
                latest['importance'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:5]:
                report.append(f"  {name}: {imp:.1%}")
            
            if latest['warnings']:
                report.append("\n⚠️ Warnings:")
                for warning in latest['warnings']:
                    report.append(f"  - {warning}")
        
        # Drift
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
            
            # Top 5 features
            sorted_imp = sorted(
                result['importance'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            
            logger.info("Top 5 features:")
            for name, imp in sorted_imp:
                logger.info(f"  {name}: {imp:.1%}")
                
        except Exception as e:
            logger.error(f"Error checking {model_file}: {e}")


if __name__ == "__main__":
    check_models_health()
