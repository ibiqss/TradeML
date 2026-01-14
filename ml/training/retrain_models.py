"""
ML Model Retraining Script

Monthly automated retraining of all ML models.
Run via cron job or Windows Task Scheduler.
"""

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime
import logging
from ml.training.train_regime_classifier import train_regime_classifier
from ml.training.train_signal_scorer import train_signal_scorer
from ml.walk_forward import ModelRetrainer
from ml.model_monitor import check_models_health

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


def retrain_all_models(force: bool = False):
    """
    Retrain all ML models if they need retraining.
    
    Args:
        force: If True, retrain regardless of age
    """
    logger.info("=" * 60)
    logger.info("ML MODEL RETRAINING")
    logger.info(f"Timestamp: {datetime.now()}")
    logger.info("=" * 60)
    
    retrainer = ModelRetrainer()
    
    # Check model ages
    models = retrainer.list_models()
    
    for model in models:
        logger.info(f"\n{model['name']}: Age {model.get('age_days', 'N/A')} days")
    
    # Regime Classifier
    regime_path = 'models/regime_classifier.pkl'
    if force or retrainer.should_retrain(regime_path, max_age_days=30):
        logger.info("\n🔄 Retraining Regime Classifier...")
        try:
            train_regime_classifier()
            logger.info("✅ Regime Classifier retrained")
        except Exception as e:
            logger.error(f"❌ Failed: {e}")
    else:
        logger.info("✅ Regime Classifier up to date")
    
    # Signal Scorer
    scorer_path = 'models/signal_scorer.pkl'
    if force or retrainer.should_retrain(scorer_path, max_age_days=30):
        logger.info("\n🔄 Retraining Signal Scorer...")
        try:
            train_signal_scorer()
            logger.info("✅ Signal Scorer retrained")
        except Exception as e:
            logger.error(f"❌ Failed: {e}")
    else:
        logger.info("✅ Signal Scorer up to date")
    
    # Health check after retraining
    logger.info("\n📊 Running health checks...")
    check_models_health()
    
    logger.info("\n" + "=" * 60)
    logger.info("RETRAINING COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true', help='Force retrain')
    args = parser.parse_args()
    
    retrain_all_models(force=args.force)
