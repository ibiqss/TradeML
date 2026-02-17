# -*- coding: utf-8 -*-
"""
Model Zoo — Multiple ML model training and rule extraction.
============================================================
Trains LightGBM and XGBoost variants, extracts decision rules
from tree splits, and returns ranked model candidates.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass(frozen=True)
class ModelCandidate:
    """One trained model with extracted rules and metrics."""

    name: str
    target_config: str
    rules: list[dict]
    feature_importance: dict[str, float]
    metrics: dict[str, float]
    model_obj: Any = field(repr=False)


# =============================================================================
# TREE RULE EXTRACTION
# =============================================================================

def _extract_lgbm_rules(model: Any, feature_names: list[str]) -> list[dict]:
    """Extract split rules from LightGBM booster trees."""
    from collections import defaultdict

    booster = model.booster_
    tree_info = booster.dump_model()["tree_info"]
    feature_splits: dict[str, list[dict]] = defaultdict(list)

    def _walk(node: dict, depth: int = 0) -> None:
        if "split_feature" not in node:
            return
        idx = node["split_feature"]
        name = feature_names[idx] if idx < len(feature_names) else f"f_{idx}"
        feature_splits[name].append({
            "threshold": node["threshold"],
            "depth": depth,
        })
        if "left_child" in node:
            _walk(node["left_child"], depth + 1)
        if "right_child" in node:
            _walk(node["right_child"], depth + 1)

    for tree in tree_info:
        _walk(tree["tree_structure"])

    rules = []
    for feat, splits in feature_splits.items():
        thresholds = [s["threshold"] for s in splits]
        rules.append({
            "feature": feat,
            "split_count": len(splits),
            "median_threshold": float(np.median(thresholds)),
            "q25_threshold": float(np.percentile(thresholds, 25)),
            "q75_threshold": float(np.percentile(thresholds, 75)),
            "mean_depth": float(np.mean([s["depth"] for s in splits])),
        })

    rules.sort(key=lambda r: r["split_count"], reverse=True)
    return rules


def _extract_xgb_rules(model: Any, feature_names: list[str]) -> list[dict]:
    """Extract split rules from XGBoost booster trees."""
    from collections import defaultdict
    import json

    booster = model.get_booster()
    tree_dumps = booster.get_dump(dump_format="json")
    feature_splits: dict[str, list[dict]] = defaultdict(list)

    def _walk(node: dict, depth: int = 0) -> None:
        if "split" not in node:
            return
        name = node["split"]
        feature_splits[name].append({
            "threshold": node.get("split_condition", 0.0),
            "depth": depth,
        })
        for child in node.get("children", []):
            _walk(child, depth + 1)

    for dump in tree_dumps:
        tree = json.loads(dump)
        _walk(tree)

    rules = []
    for feat, splits in feature_splits.items():
        thresholds = [s["threshold"] for s in splits]
        rules.append({
            "feature": feat,
            "split_count": len(splits),
            "median_threshold": float(np.median(thresholds)),
            "q25_threshold": float(np.percentile(thresholds, 25)),
            "q75_threshold": float(np.percentile(thresholds, 75)),
            "mean_depth": float(np.mean([s["depth"] for s in splits])),
        })

    rules.sort(key=lambda r: r["split_count"], reverse=True)
    return rules


# =============================================================================
# MODEL CONFIGURATIONS
# =============================================================================

_LGBM_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "lgbm_shallow",
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "num_leaves": 8,
            "min_child_samples": 60,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
        },
    },
    {
        "name": "lgbm_deep",
        "params": {
            "n_estimators": 400,
            "learning_rate": 0.03,
            "max_depth": 6,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.75,
            "colsample_bytree": 0.5,
            "reg_alpha": 0.3,
            "reg_lambda": 2.0,
        },
    },
]

_XGB_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "xgb_default",
        "params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.3,
            "reg_lambda": 2.0,
            "gamma": 0.1,
        },
    },
    {
        "name": "xgb_conservative",
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 80,
            "subsample": 0.7,
            "colsample_bytree": 0.5,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "gamma": 0.3,
        },
    },
]


# =============================================================================
# MODEL ZOO
# =============================================================================

class ModelZoo:
    """Train multiple model variants and extract rules from each."""

    def __init__(
        self,
        *,
        max_candidates: int = 6,
        val_fraction: float = 0.2,
        early_stopping_rounds: int = 30,
        random_state: int = 42,
    ) -> None:
        self.max_candidates = max_candidates
        self.val_fraction = val_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def train_all(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        target_config: str,
    ) -> list[ModelCandidate]:
        """Train all configured models and return candidates."""
        candidates: list[ModelCandidate] = []
        feature_names = list(X.columns)

        # Train/val split (time-based, no shuffle)
        val_idx = int(len(X) * (1 - self.val_fraction))
        X_train, y_train = X.iloc[:val_idx], y.iloc[:val_idx]
        X_val, y_val = X.iloc[val_idx:], y.iloc[val_idx:]

        # Class weights for imbalanced targets
        counts = y_train.value_counts()
        total = len(y_train)
        class_weight = {
            cls: total / (len(counts) * cnt)
            for cls, cnt in counts.items()
        }

        for cfg in _LGBM_CONFIGS:
            candidate = self._train_lgbm(
                cfg, X_train, y_train, X_val, y_val,
                class_weight, feature_names, target_config,
            )
            if candidate is not None:
                candidates.append(candidate)

        for cfg in _XGB_CONFIGS:
            candidate = self._train_xgb(
                cfg, X_train, y_train, X_val, y_val,
                class_weight, feature_names, target_config,
            )
            if candidate is not None:
                candidates.append(candidate)

        # Limit to max_candidates by validation accuracy
        candidates.sort(
            key=lambda c: c.metrics.get("val_accuracy", 0), reverse=True
        )
        return candidates[: self.max_candidates]

    def _train_lgbm(
        self,
        cfg: dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        class_weight: dict,
        feature_names: list[str],
        target_config: str,
    ) -> Optional[ModelCandidate]:
        try:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(
                **cfg["params"],
                class_weight=class_weight,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )

            val_preds = model.predict(X_val)
            val_acc = float(np.mean(val_preds == y_val))
            importance = dict(zip(feature_names, model.feature_importances_.tolist()))
            rules = _extract_lgbm_rules(model, feature_names)

            logger.info(
                f"  {cfg['name']}: val_acc={val_acc:.4f} | rules={len(rules)}"
            )

            return ModelCandidate(
                name=cfg["name"],
                target_config=target_config,
                rules=rules,
                feature_importance=importance,
                metrics={"val_accuracy": val_acc},
                model_obj=model,
            )
        except Exception as e:
            logger.warning(f"  {cfg['name']} training failed: {e}")
            return None

    def _train_xgb(
        self,
        cfg: dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        class_weight: dict,
        feature_names: list[str],
        target_config: str,
    ) -> Optional[ModelCandidate]:
        try:
            import xgboost as xgb

            # XGBoost uses sample_weight instead of class_weight
            sample_weights = y_train.map(class_weight).values

            # XGBoost needs labels 0, 1, 2 (not -1, 0, 1)
            label_map = {-1: 0, 0: 1, 1: 2}
            y_t = y_train.map(label_map)
            y_v = y_val.map(label_map)

            model = xgb.XGBClassifier(
                **cfg["params"],
                objective="multi:softmax",
                num_class=3,
                random_state=self.random_state,
                verbosity=0,
                n_jobs=-1,
                eval_metric="mlogloss",
                early_stopping_rounds=self.early_stopping_rounds,
            )
            model.fit(
                X_train, y_t,
                sample_weight=sample_weights,
                eval_set=[(X_val, y_v)],
                verbose=False,
            )

            val_preds = model.predict(X_val)
            val_acc = float(np.mean(val_preds == y_v))
            importance = dict(zip(
                feature_names,
                model.feature_importances_.tolist(),
            ))
            rules = _extract_xgb_rules(model, feature_names)

            logger.info(
                f"  {cfg['name']}: val_acc={val_acc:.4f} | rules={len(rules)}"
            )

            return ModelCandidate(
                name=cfg["name"],
                target_config=target_config,
                rules=rules,
                feature_importance=importance,
                metrics={"val_accuracy": val_acc},
                model_obj=model,
            )
        except Exception as e:
            logger.warning(f"  {cfg['name']} training failed: {e}")
            return None
