# -*- coding: utf-8 -*-
"""
Indicator Analyzer — ML-powered indicator understanding.
=========================================================
Uses LightGBM walk-forward to answer:
  1. Which indicators are most predictive of profitable trades?
  2. What parameter/threshold ranges work best?
  3. Which indicator combinations amplify each other?

Output: analysis/indicator_analysis.json
Usage:  python ml/indicator_analyzer.py --symbol SOL
"""
from __future__ import annotations

import sys
import os
import json
import time
import logging
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report

from ml.feature_engine import generate_features, generate_target

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(_PROJECT_ROOT)

# =============================================================================
# FEATURE → INDICATOR GROUP MAPPING
# =============================================================================
# Maps each feature_engine feature to its parent indicator group.
# This lets us aggregate individual feature importance to indicator level.

INDICATOR_GROUPS: dict[str, list[str]] = {
    "rsi": ["rsi_7", "rsi_14", "rsi_21", "rsi_slope_5", "rsi_price_diverge",
            "rsi_14_lag1", "rsi_14_lag2", "rsi_14_lag3"],
    "stochastic": ["stoch_k", "stoch_d", "stoch_diff"],
    "williams_r": ["williams_r_14"],
    "cci": ["cci_20"],
    "mfi": ["mfi_14"],
    "macd": ["macd_line", "macd_signal", "macd_hist", "macd_hist_slope"],
    "ema": ["ema_10_dist", "ema_10_slope", "ema_20_dist", "ema_20_slope",
            "ema_50_dist", "ema_50_slope", "ema_100_dist", "ema_100_slope",
            "ema_200_dist", "ema_200_slope"],
    "t3": ["t3_dist", "t3_slope"],
    "adx": ["adx_14"],
    "bollinger": ["bb_width", "bb_position", "bb_squeeze",
                  "bb_position_lag1", "bb_position_lag2", "bb_position_lag3"],
    "atr": ["atr_7", "atr_7_pct", "atr_14", "atr_14_pct",
            "atr_20", "atr_20_pct"],
    "volatility": ["hist_vol_10", "hist_vol_20", "vol_ratio",
                   "gk_vol", "range_pct", "range_ma_ratio"],
    "wae": ["wae_trend", "wae_explosion", "wae_ratio", "wae_signal",
            "wae_trend_slope", "wae_trend_accel", "wae_sign",
            "wae_sign_change", "wae_streak", "wae_max_trend_10",
            "wae_trend_lag1", "wae_trend_lag2", "wae_trend_lag3"],
    "volume": ["volume_sma_10", "volume_sma_20", "volume_spike",
               "obv_slope_5", "obv_slope_10", "vwap_dist",
               "ad_line_slope", "buying_pressure", "dollar_volume",
               "volume_sma_10_lag1", "volume_sma_10_lag2", "volume_sma_10_lag3"],
    "price_action": ["return_1", "return_3", "return_5", "return_10", "return_20",
                     "log_return_1", "log_return_3", "log_return_5",
                     "log_return_10", "log_return_20",
                     "body_ratio", "upper_wick", "lower_wick",
                     "close_position", "gap",
                     "return_1_lag1", "return_1_lag2", "return_1_lag3"],
    "momentum": ["roc_5", "roc_10", "roc_20",
                 "momentum_5", "momentum_10", "momentum_20",
                 "price_slope_5"],
    "microstructure": ["bar_direction", "consecutive_up",
                       "high_touch_prev", "low_touch_prev",
                       "inside_bar", "outside_bar",
                       "higher_high", "lower_low", "higher_close",
                       "range_expansion", "range_vs_avg"],
    "time": ["hour_sin", "hour_cos", "day_of_week"],
    # ── NEW CRYPTO-NATIVE GROUPS ──────────────────────────────────────────────
    "stochrsi": ["stochrsi_k", "stochrsi_d", "stochrsi_diff",
                 "stochrsi_k_lag1", "stochrsi_k_lag2", "stochrsi_k_lag3"],
    "cvd": ["cvd_slope_5", "cvd_slope_10", "cvd_slope_20", "cvd_diverge",
            "cvd_slope_10_lag1", "cvd_slope_10_lag2", "cvd_slope_10_lag3"],
    "keltner": ["keltner_width", "keltner_position",
                "keltner_breakout_up", "keltner_breakout_dn"],
    "fvg": ["fvg_bull_count_10", "fvg_bear_count_10", "fvg_net_10"],
    "order_block": ["ob_bull_count_20", "ob_bear_count_20"],
    "hull": ["hull_9_dist", "hull_9_slope", "hull_21_dist", "hull_21_slope"],
    "supertrend": ["supertrend_dist_upper", "supertrend_dist_lower"],
    "chop": ["chop_index", "chop_trending",
             "chop_index_lag1", "chop_index_lag2", "chop_index_lag3"],
    "vwap": ["vwap_48_dist", "vwap_48_slope",
             "vwap_96_dist", "vwap_96_slope",
             "vwap_192_dist", "vwap_192_slope"],
    "ema_ribbon": ["ema_ribbon_spread", "ema_ribbon_aligned_up"],
    "market_structure": ["swing_high_count_20", "swing_low_count_20"],
}

# Reverse map: feature → group
_FEATURE_TO_GROUP: dict[str, str] = {}
for group, features in INDICATOR_GROUPS.items():
    for feat in features:
        _FEATURE_TO_GROUP[feat] = group


def _get_group(feature_name: str) -> str:
    """Get indicator group for a feature name."""
    return _FEATURE_TO_GROUP.get(feature_name, "other")


# =============================================================================
# ANALYSIS RESULT
# =============================================================================

@dataclass(frozen=True)
class IndicatorRanking:
    """One indicator group's analysis result."""
    name: str
    importance_pct: float
    rank: int
    top_features: list[dict]
    optimal_thresholds: dict  # feature → {median, q25, q75}
    consistency: float  # How consistently important across windows (0-1)


# =============================================================================
# WALK-FORWARD LGBM TRAINER
# =============================================================================

def _train_walk_forward(
    features: pd.DataFrame,
    target: pd.Series,
    train_days: int = 90,
    test_days: int = 30,
) -> tuple[list[dict], list[lgb.LGBMClassifier]]:
    """Walk-forward LightGBM training.

    Returns:
        List of per-window results (importances, rules, metrics) and models.
    """
    bars_per_day = 96  # 15m bars
    train_bars = train_days * bars_per_day
    test_bars = test_days * bars_per_day

    windows = []
    models = []
    start = 0

    while start + train_bars + test_bars <= len(features):
        train_end = start + train_bars
        test_end = min(start + train_bars + test_bars, len(features))

        x_train = features.iloc[start:train_end]
        y_train = target.iloc[start:train_end]
        x_test = features.iloc[train_end:test_end]
        y_test = target.iloc[train_end:test_end]

        # Clean NaN
        train_mask = x_train.notna().all(axis=1) & y_train.notna()
        test_mask = x_test.notna().all(axis=1) & y_test.notna()
        x_tr, y_tr = x_train[train_mask], y_train[train_mask]
        x_te, y_te = x_test[test_mask], y_test[test_mask]

        if len(x_tr) < 500 or len(x_te) < 100:
            start += test_bars
            continue

        # Train/val split (80/20) within train
        val_idx = int(len(x_tr) * 0.8)
        x_t, y_t = x_tr.iloc[:val_idx], y_tr.iloc[:val_idx]
        x_v, y_v = x_tr.iloc[val_idx:], y_tr.iloc[val_idx:]

        # Class weights
        counts = y_t.value_counts()
        total = len(y_t)
        class_weight = {
            cls: total / (len(counts) * cnt)
            for cls, cnt in counts.items()
        }

        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=25,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.3,
            reg_lambda=2.0,
            class_weight=class_weight,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )

        model.fit(
            x_t, y_t,
            eval_set=[(x_v, y_v)],
            callbacks=[
                lgb.early_stopping(30, verbose=False),
                lgb.log_evaluation(0),
            ],
        )

        # Feature importance (gain-based)
        feat_names = list(x_tr.columns)
        importances = dict(zip(feat_names, model.feature_importances_))

        # Test accuracy
        y_pred = model.predict(x_te)
        accuracy = (y_pred == y_te).mean()

        # Extract tree split thresholds
        thresholds = _extract_thresholds(model, feat_names)

        windows.append({
            "train_end": str(features.index[train_end].date()),
            "test_end": str(features.index[test_end - 1].date()),
            "importances": importances,
            "thresholds": thresholds,
            "accuracy": float(accuracy),
            "n_train": len(x_tr),
            "n_test": len(x_te),
        })
        models.append(model)

        start += test_bars

    return windows, models


def _extract_thresholds(
    model: lgb.LGBMClassifier,
    feature_names: list[str],
) -> dict[str, list[float]]:
    """Extract split thresholds from all trees for each feature."""
    booster = model.booster_
    tree_info = booster.dump_model()["tree_info"]

    feature_thresholds: dict[str, list[float]] = defaultdict(list)

    def _walk(node: dict) -> None:
        if "split_feature" not in node:
            return
        feat_idx = node["split_feature"]
        if feat_idx < len(feature_names):
            feature_thresholds[feature_names[feat_idx]].append(
                node["threshold"]
            )
        if "left_child" in node:
            _walk(node["left_child"])
        if "right_child" in node:
            _walk(node["right_child"])

    for tree in tree_info:
        _walk(tree["tree_structure"])

    return dict(feature_thresholds)


# =============================================================================
# INTERACTION ANALYSIS
# =============================================================================

def _analyze_interactions(
    models: list[lgb.LGBMClassifier],
    feature_names: list[str],
    top_n: int = 10,
) -> list[dict]:
    """Find which feature pairs co-occur in tree paths (interaction proxy).

    When two features appear in the same tree branch repeatedly,
    they interact (one conditions the other's effect).
    """
    pair_counts: Counter = Counter()

    for model in models:
        tree_info = model.booster_.dump_model()["tree_info"]
        for tree in tree_info:
            # Collect features on each root-to-leaf path
            paths = _collect_paths(tree["tree_structure"], [], feature_names)
            for path_features in paths:
                # Count co-occurrences within path
                unique_feats = list(set(path_features))
                for i in range(len(unique_feats)):
                    for j in range(i + 1, len(unique_feats)):
                        pair = tuple(sorted([unique_feats[i], unique_feats[j]]))
                        pair_counts[pair] += 1

    # Convert to group-level interactions
    group_pairs: Counter = Counter()
    for (f1, f2), count in pair_counts.items():
        g1 = _get_group(f1)
        g2 = _get_group(f2)
        if g1 != g2:  # Skip same-group pairs
            pair = tuple(sorted([g1, g2]))
            group_pairs[pair] += count

    interactions = []
    for (g1, g2), count in group_pairs.most_common(top_n):
        interactions.append({
            "indicator_a": g1,
            "indicator_b": g2,
            "interaction_strength": count,
        })

    return interactions


def _collect_paths(
    node: dict,
    current_path: list[str],
    feature_names: list[str],
) -> list[list[str]]:
    """Collect all root-to-leaf paths as lists of feature names."""
    if "split_feature" not in node:
        return [current_path[:]]  # Leaf — return copy of path

    feat_idx = node["split_feature"]
    feat_name = (
        feature_names[feat_idx]
        if feat_idx < len(feature_names)
        else f"f_{feat_idx}"
    )
    new_path = current_path + [feat_name]

    paths = []
    if "left_child" in node:
        paths.extend(_collect_paths(node["left_child"], new_path, feature_names))
    if "right_child" in node:
        paths.extend(_collect_paths(node["right_child"], new_path, feature_names))
    return paths


# =============================================================================
# MAIN ANALYZER
# =============================================================================

def analyze_indicators(
    df: pd.DataFrame,
    forward_bars: int = 4,
    threshold_pct: float = 0.0,  # 0 = auto-compute from ATR
    train_days: int = 90,
    test_days: int = 30,
    top_n_indicators: int = 10,
) -> dict:
    """Full indicator analysis pipeline.

    threshold_pct=0 triggers ATR-normalized dynamic threshold.

    Returns:
        Analysis dict with indicator rankings, thresholds, interactions.
    """
    t0 = time.perf_counter()

    logger.info("=" * 70)
    logger.info("ML INDICATOR ANALYZER")
    logger.info("=" * 70)
    logger.info(f"Data: {len(df):,} bars ({df.index[0].date()} → {df.index[-1].date()})")

    # Dynamic threshold: ATR-normalized if not specified
    if threshold_pct <= 0:
        atr_pct = df["close"].pct_change().rolling(20).std().mean() * 100
        threshold_pct = round(max(0.1, atr_pct * 0.5), 2)
        logger.info(f"  Auto threshold_pct = {threshold_pct}% (ATR-normalized)")

    # Step 1: Generate features + target
    logger.info("\n[1/4] Generating 150+ features...")
    features = generate_features(df)
    target = generate_target(df["close"], forward_bars, threshold_pct)

    target_dist = target.value_counts().to_dict()
    logger.info(f"  Features: {features.shape[1]}")
    logger.info(f"  Target distribution: {target_dist}")

    # Step 2: Walk-forward training
    logger.info(f"\n[2/4] Walk-forward LightGBM (train={train_days}d, test={test_days}d)...")
    windows, models = _train_walk_forward(
        features, target, train_days, test_days
    )

    if not windows:
        return {"error": "no_valid_windows"}

    avg_acc = np.mean([w["accuracy"] for w in windows])
    logger.info(f"  Windows: {len(windows)} | Avg accuracy: {avg_acc:.1%}")

    for i, w in enumerate(windows, 1):
        logger.info(f"    W{i}: → {w['test_end']} | Acc: {w['accuracy']:.1%}")

    # Step 3: Aggregate feature importance → indicator group level
    logger.info(f"\n[3/4] Aggregating importance to indicator groups...")

    # Sum importance across all windows per feature
    feature_importance: Counter = Counter()
    feature_window_count: dict[str, int] = defaultdict(int)

    for w in windows:
        for feat, imp in w["importances"].items():
            feature_importance[feat] += imp
            if imp > 0:
                feature_window_count[feat] += 1

    # Normalize to percentages
    total_imp = sum(feature_importance.values()) or 1
    feature_pct = {k: v / total_imp * 100 for k, v in feature_importance.items()}

    # Aggregate to indicator group level
    group_importance: dict[str, float] = defaultdict(float)
    group_features: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for feat, pct in feature_pct.items():
        group = _get_group(feat)
        group_importance[group] += pct
        group_features[group].append((feat, pct))

    # Sort groups and features within groups
    sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)

    for group in group_features:
        group_features[group].sort(key=lambda x: x[1], reverse=True)

    # Aggregate thresholds per feature across windows
    all_thresholds: dict[str, list[float]] = defaultdict(list)
    for w in windows:
        for feat, thresh_list in w["thresholds"].items():
            all_thresholds[feat].extend(thresh_list)

    # Build rankings
    rankings = []
    for rank, (group, imp_pct) in enumerate(sorted_groups[:top_n_indicators], 1):
        top_feats = group_features[group][:5]

        # Consistency: in how many windows was this group important?
        group_feat_names = [f for f, _ in group_features[group]]
        window_presence = sum(
            1 for w in windows
            if any(w["importances"].get(f, 0) > 0 for f in group_feat_names)
        )
        consistency = window_presence / len(windows)

        # Optimal thresholds for top features
        optimal_thresh = {}
        for feat, _ in top_feats[:3]:
            if feat in all_thresholds and all_thresholds[feat]:
                vals = all_thresholds[feat]
                optimal_thresh[feat] = {
                    "median": round(float(np.median(vals)), 4),
                    "q25": round(float(np.percentile(vals, 25)), 4),
                    "q75": round(float(np.percentile(vals, 75)), 4),
                    "count": len(vals),
                }

        ranking = IndicatorRanking(
            name=group,
            importance_pct=round(imp_pct, 2),
            rank=rank,
            top_features=[
                {"name": f, "importance_pct": round(p, 2)} for f, p in top_feats
            ],
            optimal_thresholds=optimal_thresh,
            consistency=round(consistency, 2),
        )
        rankings.append(ranking)

        bar = "█" * int(imp_pct / sorted_groups[0][1] * 30)
        logger.info(
            f"  {rank:>2}. {group:<15s} {imp_pct:>5.1f}%  "
            f"(consistency: {consistency:.0%})  {bar}"
        )
        for feat, pct in top_feats[:3]:
            logger.info(f"      └─ {feat:<30s} {pct:>5.2f}%")

    # Step 4: Interaction analysis
    logger.info(f"\n[4/4] Analyzing indicator interactions...")
    all_feat_names = list(features.columns)
    interactions = _analyze_interactions(models, all_feat_names, top_n=15)

    logger.info(f"  Top interactions:")
    for inter in interactions[:8]:
        logger.info(
            f"    {inter['indicator_a']:<15s} × {inter['indicator_b']:<15s} "
            f"| strength: {inter['interaction_strength']}"
        )

    elapsed = time.perf_counter() - t0

    # Build output
    result = {
        "symbol": "unknown",
        "analysis_date": pd.Timestamp.now().isoformat(),
        "data_bars": len(df),
        "data_range": f"{df.index[0].date()} → {df.index[-1].date()}",
        "forward_bars": forward_bars,
        "threshold_pct": threshold_pct,
        "windows": len(windows),
        "avg_accuracy": round(avg_acc, 4),
        "elapsed_seconds": round(elapsed, 1),
        "indicator_rankings": [asdict(r) for r in rankings],
        "interactions": interactions,
        "recommended_indicators": [r.name for r in rankings[:6]],
        "recommended_pairs": [
            [inter["indicator_a"], inter["indicator_b"]]
            for inter in interactions[:5]
        ],
    }

    logger.info(f"\n{'=' * 70}")
    logger.info(f"ANALYSIS COMPLETE in {elapsed:.1f}s")
    logger.info(f"Recommended indicators: {result['recommended_indicators']}")
    logger.info(f"{'=' * 70}")

    return result


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="ML Indicator Analyzer")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--forward-bars", type=int, default=6)
    parser.add_argument("--threshold-pct", type=float, default=0.3)
    parser.add_argument("--train-days", type=int, default=90)
    parser.add_argument("--test-days", type=int, default=30)
    args = parser.parse_args()

    symbol = args.symbol.upper().replace("USDT", "")
    csv_path = ROOT / "data" / "historical" / f"{symbol}USDT_15m.csv"

    if not csv_path.exists():
        logger.error(f"Data not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
    logger.info(f"Loaded {len(df):,} bars from {csv_path.name}")

    result = analyze_indicators(
        df,
        forward_bars=args.forward_bars,
        threshold_pct=args.threshold_pct,
        train_days=args.train_days,
        test_days=args.test_days,
    )

    result["symbol"] = f"{symbol}USDT"

    out_path = ROOT / "analysis" / "indicator_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    logger.info(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
