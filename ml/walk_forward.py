"""
Walk-Forward Validation Framework

Rolling train/test splits with monthly retraining for ML models.
Prevents overfitting by validating on future unseen data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Callable, List, Dict, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WalkForwardValidator:
    """
    Walk-forward validation for time-series ML models.
    
    Structure:
    |----Train----|-Test-|----Train----|-Test-|----Train----|-Test-|
       6 months    1mo      6 months    1mo      6 months    1mo
    
    Usage:
        validator = WalkForwardValidator(train_months=6, test_months=1)
        
        for period in validator.split_periods(df):
            model = train_model(period['train'])
            score = evaluate_model(model, period['test'])
            results.append(score)
    """
    
    def __init__(
        self,
        train_months: int = 6,
        test_months: int = 1,
        date_column: str = 'timestamp',
    ):
        self.train_months = train_months
        self.test_months = test_months
        self.date_column = date_column
    
    def split_periods(self, df: pd.DataFrame) -> List[Dict]:
        """
        Generate train/test splits.
        
        Yields:
            Dict with 'train', 'test', 'period_start', 'period_end'
        """
        # Ensure datetime
        if not pd.api.types.is_datetime64_any_dtype(df[self.date_column]):
            df[self.date_column] = pd.to_datetime(df[self.date_column])
        
        df = df.sort_values(self.date_column).reset_index(drop=True)
        
        start = df[self.date_column].min()
        end = df[self.date_column].max()
        
        # First train period ends here
        current = start + timedelta(days=30 * self.train_months)
        
        periods = []
        
        while current + timedelta(days=30 * self.test_months) <= end:
            train_start = current - timedelta(days=30 * self.train_months)
            train_end = current
            test_start = current
            test_end = current + timedelta(days=30 * self.test_months)
            
            # Filter data
            train_df = df[
                (df[self.date_column] >= train_start) & 
                (df[self.date_column] < train_end)
            ].copy()
            
            test_df = df[
                (df[self.date_column] >= test_start) & 
                (df[self.date_column] < test_end)
            ].copy()
            
            if len(train_df) > 0 and len(test_df) > 0:
                periods.append({
                    'train': train_df,
                    'test': test_df,
                    'period_start': test_start.strftime('%Y-%m-%d'),
                    'period_end': test_end.strftime('%Y-%m-%d'),
                    'train_size': len(train_df),
                    'test_size': len(test_df),
                })
            
            # Roll forward
            current = test_end
        
        logger.info(f"Generated {len(periods)} walk-forward periods")
        return periods
    
    def validate_model(
        self,
        df: pd.DataFrame,
        train_func: Callable,
        eval_func: Callable,
    ) -> pd.DataFrame:
        """
        Run walk-forward validation.
        
        Args:
            df: Full dataset
            train_func: Function(train_df) -> model
            eval_func: Function(model, test_df) -> Dict[metric_name, value]
        
        Returns:
            DataFrame with results per period
        """
        results = []
        
        for period in self.split_periods(df):
            logger.info(f"Validating period: {period['period_start']} to {period['period_end']}")
            
            # Train
            model = train_func(period['train'])
            
            # Evaluate
            metrics = eval_func(model, period['test'])
            
            results.append({
                'period': f"{period['period_start']} to {period['period_end']}",
                'train_size': period['train_size'],
                'test_size': period['test_size'],
                **metrics,
            })
        
        return pd.DataFrame(results)
    
    def get_summary(self, results: pd.DataFrame) -> Dict:
        """Get summary statistics across all periods."""
        numeric_cols = results.select_dtypes(include=[np.number]).columns
        
        summary = {
            'periods': len(results),
        }
        
        for col in numeric_cols:
            if col not in ['train_size', 'test_size']:
                summary[f'{col}_mean'] = results[col].mean()
                summary[f'{col}_std'] = results[col].std()
                summary[f'{col}_min'] = results[col].min()
                summary[f'{col}_max'] = results[col].max()
        
        return summary


class ModelRetrainer:
    """
    Automated monthly model retraining.
    
    Tracks model versions and schedules retraining.
    """
    
    def __init__(self, models_dir: str = 'models'):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
    
    def should_retrain(self, model_path: str, max_age_days: int = 30) -> bool:
        """Check if model needs retraining based on age."""
        path = Path(model_path)
        
        if not path.exists():
            return True
        
        modified_time = datetime.fromtimestamp(path.stat().st_mtime)
        age = datetime.now() - modified_time
        
        return age.days >= max_age_days
    
    def get_model_info(self, model_path: str) -> Dict:
        """Get model metadata."""
        path = Path(model_path)
        
        if not path.exists():
            return {'exists': False}
        
        modified_time = datetime.fromtimestamp(path.stat().st_mtime)
        age = datetime.now() - modified_time
        
        return {
            'exists': True,
            'path': str(path),
            'modified': modified_time.strftime('%Y-%m-%d %H:%M'),
            'age_days': age.days,
            'needs_retrain': age.days >= 30,
        }
    
    def list_models(self) -> List[Dict]:
        """List all models and their status."""
        models = []
        
        for model_file in self.models_dir.glob('*.pkl'):
            info = self.get_model_info(str(model_file))
            info['name'] = model_file.stem
            models.append(info)
        
        return models


def validate_regime_classifier():
    """
    Walk-forward validation for regime classifier.
    """
    from ml.training.train_regime_classifier import (
        FeatureGenerator, RegimeLabeler
    )
    from xgboost import XGBClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score, f1_score
    
    logger.info("Running walk-forward validation for regime classifier...")
    
    # Load data
    data_path = Path('data/historical')
    dfs = []
    
    for file in data_path.glob("*_5m_180d.csv"):
        df = pd.read_csv(file)
        dfs.append(df)
    
    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Total data: {len(df)} rows")
    
    # Generate features and labels
    feature_gen = FeatureGenerator()
    features = feature_gen.generate(df)
    
    labeler = RegimeLabeler()
    labels = labeler.label(df)
    
    # Merge
    df['label'] = labels
    for col in features.columns:
        df[col] = features[col]
    
    df = df.dropna()
    
    # Define train and eval functions
    feature_cols = list(features.columns)
    
    def train_func(train_df):
        X = train_df[feature_cols].values
        y = train_df['label'].values
        
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            eval_metric='mlogloss',
        )
        model.fit(X, y_encoded)
        
        return {'model': model, 'encoder': le}
    
    def eval_func(model_dict, test_df):
        model = model_dict['model']
        le = model_dict['encoder']
        
        X = test_df[feature_cols].values
        y = test_df['label'].values
        
        y_encoded = le.transform(y)
        y_pred = model.predict(X)
        
        return {
            'accuracy': accuracy_score(y_encoded, y_pred),
            'f1_macro': f1_score(y_encoded, y_pred, average='macro'),
        }
    
    # Run validation
    validator = WalkForwardValidator(train_months=4, test_months=1)
    results = validator.validate_model(df, train_func, eval_func)
    
    logger.info(f"\n=== Walk-Forward Results ===")
    logger.info(f"\n{results}")
    
    summary = validator.get_summary(results)
    logger.info(f"\n=== Summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            logger.info(f"{k}: {v:.2%}")
        else:
            logger.info(f"{k}: {v}")
    
    return results


if __name__ == "__main__":
    validate_regime_classifier()
