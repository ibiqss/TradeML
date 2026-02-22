# -*- coding: utf-8 -*-
"""
Strategy Discoverer — ML finds trading rules from indicators.
==============================================================
1. Generates 200+ features from OHLCV
2. Trains LightGBM per walk-forward window
3. Extracts top features (which indicators matter)
4. Extracts split thresholds from trees (what values to use)
5. Outputs strategy_rules.json for backtester + optimizer

Optionally seeds rule extraction with best combos from indicator_discoverer.

Usage:
    python ml/strategy_discoverer.py --symbol SOL
    python ml/strategy_discoverer.py --symbol SOL --top-n 15 --forward-bars 4
"""
from __future__ import annotations

import sys
import os
import json
import time
import logging
import argparse
from collections import Counter, defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
import lightgbm as lgb

from ml.feature_engine import generate_features, generate_target

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# TREE RULE EXTRACTION
# =============================================================================

def extract_tree_rules(model: lgb.LGBMClassifier, feature_names: list[str]) -> list[dict]:
    """Extract decision rules (feature + threshold + direction) from LightGBM trees.

    Walks through all trees, collects split points for each feature.
    Returns rules with median threshold values.
    """
    booster = model.booster_
    tree_info = booster.dump_model()["tree_info"]

    # Collect all splits per feature
    feature_splits = defaultdict(list)  # {feature_name: [(threshold, direction), ...]}

    def _walk_tree(node, depth=0):
        if "split_feature" not in node:
            return  # Leaf node

        feat_idx = node["split_feature"]
        if feat_idx < len(feature_names):
            feat_name = feature_names[feat_idx]
        else:
            feat_name = f"feature_{feat_idx}"

        threshold = node["threshold"]
        decision_type = node.get("decision_type", "<=")

        feature_splits[feat_name].append({
            "threshold": threshold,
            "decision_type": decision_type,
            "depth": depth,
        })

        # Recurse into children
        if "left_child" in node:
            _walk_tree(node["left_child"], depth + 1)
        if "right_child" in node:
            _walk_tree(node["right_child"], depth + 1)

    for tree in tree_info:
        _walk_tree(tree["tree_structure"])

    # For each feature, compute median threshold and split count
    rules = []
    for feat_name, splits in feature_splits.items():
        thresholds = [s["threshold"] for s in splits]
        depths = [s["depth"] for s in splits]

        rules.append({
            "feature": feat_name,
            "split_count": len(splits),
            "median_threshold": float(np.median(thresholds)),
            "q25_threshold": float(np.percentile(thresholds, 25)),
            "q75_threshold": float(np.percentile(thresholds, 75)),
            "mean_depth": float(np.mean(depths)),  # Lower = more important
        })

    # Sort by split count (most splits = most important in trees)
    rules.sort(key=lambda r: r["split_count"], reverse=True)
    return rules


def determine_rule_direction(
    df: pd.DataFrame,
    feature_name: str,
    target: pd.Series,
    threshold: float,
) -> dict:
    """Determine whether 'above threshold' or 'below threshold' is better for LONG/SHORT.

    Looks at actual distribution of LONG/SHORT targets around the threshold.
    """
    mask_above = df[feature_name] > threshold
    mask_below = df[feature_name] <= threshold

    target_above = target[mask_above]
    target_below = target[mask_below]

    n_above = len(target_above)
    n_below = len(target_below)

    if n_above < 50 or n_below < 50:
        return {"long_op": ">", "short_op": "<", "confidence": 0.0}

    # Long rate above vs below
    long_rate_above = (target_above == 1).mean()
    long_rate_below = (target_below == 1).mean()

    # Short rate above vs below
    short_rate_above = (target_above == -1).mean()
    short_rate_below = (target_below == -1).mean()

    # If more longs happen above threshold → LONG when feature > threshold
    if long_rate_above > long_rate_below:
        long_op = ">"
    else:
        long_op = "<"

    # If more shorts happen below threshold → SHORT when feature < threshold
    if short_rate_below > short_rate_above:
        short_op = "<"
    else:
        short_op = ">"

    confidence = abs(long_rate_above - long_rate_below) + abs(short_rate_above - short_rate_below)

    return {
        "long_op": long_op,
        "short_op": short_op,
        "confidence": round(float(confidence), 4),
        "long_rate_above": round(float(long_rate_above), 4),
        "long_rate_below": round(float(long_rate_below), 4),
        "short_rate_above": round(float(short_rate_above), 4),
        "short_rate_below": round(float(short_rate_below), 4),
    }


# =============================================================================
# STRATEGY DISCOVERY PIPELINE
# =============================================================================

def discover_strategy(
    df: pd.DataFrame,
    train_days: int = 90,
    test_days: int = 30,
    forward_bars: int = 4,
    threshold_pct: float = 0.0,    # 0 = auto-compute from ATR
    top_n_features: int = 15,      # raised from 8 — matches 200+ feature pool
    min_rules: int = 3,
    best_combo: dict | None = None, # optional: seed from indicator_discoverer
) -> dict:
    """Full strategy discovery pipeline.

    threshold_pct=0 triggers ATR-normalized dynamic threshold.
    best_combo: if provided, logs the GA winning combo for reference.

    Returns:
        Dict with long_rules, short_rules, param_ranges, diagnostics,
        and DiscoveryRecord-compatible metadata fields.
    """
    t0 = time.time()
    bars_per_day = 96
    train_bars = train_days * bars_per_day
    test_bars = test_days * bars_per_day

    logger.info("=" * 70)
    logger.info("ML STRATEGY DISCOVERER")
    logger.info("=" * 70)
    logger.info(f"Data: {len(df):,} bars ({df.index[0].date()} → {df.index[-1].date()})")
    if best_combo:
        logger.info(f"  GA best seed: {best_combo.get('trend')}+{best_combo.get('momentum')}+{best_combo.get('volatility')}")

    # Auto threshold: ATR-normalized if not given
    if threshold_pct <= 0:
        atr_pct = df["close"].pct_change().rolling(20).std().mean() * 100
        threshold_pct = round(max(0.1, atr_pct * 0.5), 2)
        logger.info(f"  Auto threshold_pct = {threshold_pct}% (ATR-normalized)")

    # Step 1: Generate features + target
    logger.info("\n[1/5] Generating features...")
    features = generate_features(df)
    target = generate_target(df["close"], forward_bars, threshold_pct)
    logger.info(f"  Features: {features.shape[1]}")
    logger.info(f"  Target: {target.value_counts().to_dict()}")

    # Step 2: Walk-forward training + rule extraction
    logger.info(f"\n[2/5] Walk-forward training (train {train_days}d, test {test_days}d)...")

    all_importances = Counter()
    all_rules_per_window = []
    all_models = []
    window = 0
    start = 0

    while start + train_bars + test_bars <= len(df):
        window += 1
        train_end = start + train_bars
        test_end = min(start + train_bars + test_bars, len(df))

        X_train = features.iloc[start:train_end]
        y_train = target.iloc[start:train_end]

        # Clean NaN
        mask = X_train.notna().all(axis=1) & y_train.notna()
        X_clean = X_train[mask]
        y_clean = y_train[mask]

        if len(X_clean) < 500:
            start += test_bars
            continue

        # Split train/val (80/20)
        val_idx = int(len(X_clean) * 0.8)
        X_t, y_t = X_clean.iloc[:val_idx], y_clean.iloc[:val_idx]
        X_v, y_v = X_clean.iloc[val_idx:], y_clean.iloc[val_idx:]

        # Class weights
        counts = y_t.value_counts()
        total = len(y_t)
        class_weight = {
            cls: total / (len(counts) * cnt) for cls, cnt in counts.items()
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
            X_t, y_t,
            eval_set=[(X_v, y_v)],
            callbacks=[
                lgb.early_stopping(30, verbose=False),
                lgb.log_evaluation(0),
            ],
        )

        # Feature importance
        feat_names = list(X_clean.columns)
        importances = dict(zip(feat_names, model.feature_importances_))
        all_importances.update(importances)

        # Tree rules
        tree_rules = extract_tree_rules(model, feat_names)
        all_rules_per_window.append(tree_rules)
        all_models.append((model, feat_names))

        top3 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]
        logger.info(
            f"  W{window}: {df.index[train_end].date()} → {df.index[test_end-1].date()} | "
            f"Top: {', '.join(f'{n}({v:.0f})' for n, v in top3)}"
        )

        start += test_bars

    if not all_rules_per_window:
        return {"error": "no_valid_windows"}

    # Step 3: Aggregate — find consistently important features
    logger.info(f"\n[3/5] Aggregating feature importance across {window} windows...")

    # Normalize importance
    total_imp = sum(all_importances.values()) or 1
    normalized = {k: v / total_imp * 100 for k, v in all_importances.items()}
    sorted_features = sorted(normalized.items(), key=lambda x: x[1], reverse=True)

    # Top N features
    top_features = [f[0] for f in sorted_features[:top_n_features]]

    logger.info(f"  Top {top_n_features} features:")
    for i, (feat, imp) in enumerate(sorted_features[:top_n_features], 1):
        bar = "█" * int(imp / sorted_features[0][1] * 25)
        logger.info(f"    {i:>2}. {feat:<30s} {imp:>5.2f}%  {bar}")

    # Step 4: Extract rules for top features
    logger.info(f"\n[4/5] Extracting rules for top features...")

    # Aggregate thresholds across windows for each top feature
    feature_thresholds = defaultdict(list)
    for window_rules in all_rules_per_window:
        for rule in window_rules:
            if rule["feature"] in top_features:
                feature_thresholds[rule["feature"]].append(rule)

    # Determine direction (LONG above/below, SHORT above/below)
    # Use full dataset to determine since this is about indicator behavior
    clean_mask = features.notna().all(axis=1) & target.notna()
    feat_clean = features[clean_mask]
    tgt_clean = target[clean_mask]

    long_rules = []
    short_rules = []
    param_ranges = {}

    for feat_name in top_features:
        if feat_name not in feature_thresholds:
            continue

        rules_for_feat = feature_thresholds[feat_name]
        if not rules_for_feat:
            continue

        # Median threshold across all windows
        all_thresholds = []
        for r in rules_for_feat:
            all_thresholds.append(r["median_threshold"])

        median_thresh = float(np.median(all_thresholds))
        q25 = float(np.percentile(all_thresholds, 25))
        q75 = float(np.percentile(all_thresholds, 75))
        total_splits = sum(r["split_count"] for r in rules_for_feat)

        # Determine direction
        if feat_name in feat_clean.columns:
            direction = determine_rule_direction(feat_clean, feat_name, tgt_clean, median_thresh)
        else:
            direction = {"long_op": ">", "short_op": "<", "confidence": 0}

        importance = normalized.get(feat_name, 0)

        long_rules.append({
            "feature": feat_name,
            "op": direction["long_op"],
            "value": round(median_thresh, 6),
            "importance": round(importance, 2),
            "total_splits": total_splits,
        })

        short_rules.append({
            "feature": feat_name,
            "op": direction["short_op"],
            "value": round(median_thresh, 6),
            "importance": round(importance, 2),
            "total_splits": total_splits,
        })

        # Param range for optimizer (q10 to q90)
        all_flat = [r["median_threshold"] for r in rules_for_feat]
        range_lo = float(np.percentile(all_flat, 10))
        range_hi = float(np.percentile(all_flat, 90))

        # Widen range slightly for optimizer exploration
        spread = max(abs(range_hi - range_lo) * 0.3, abs(median_thresh) * 0.3, 0.01)
        range_lo = round(range_lo - spread, 6)
        range_hi = round(range_hi + spread, 6)

        if range_lo >= range_hi:
            range_hi = range_lo + abs(range_lo) * 0.5 + 0.01

        param_ranges[f"{feat_name}_thresh"] = [range_lo, range_hi, "float"]

        logger.info(
            f"  {feat_name:<30s} | {direction['long_op']} {median_thresh:>10.4f} (LONG) | "
            f"Range: [{range_lo:.4f}, {range_hi:.4f}] | Splits: {total_splits}"
        )

    # Scalping-tuned param ranges
    param_ranges["min_rules_match"] = [max(1, min_rules - 1), min(len(top_features), min_rules + 2), "int"]
    param_ranges["sl_atr_mult"] = [0.8, 3.0, "float"]     # tighter SL for scalping
    param_ranges["tp_atr_mult"] = [0.5, 2.5, "float"]     # tighter TP for scalping
    param_ranges["max_bars"] = [4, 36, "int"]              # short holds
    param_ranges["breakeven_trigger"] = [0.8, 3.0, "float"]
    param_ranges["partial_close_pct"] = [2.0, 8.0, "float"]
    param_ranges["partial_size"] = [0.3, 0.7, "float"]

    # Step 5: Output
    logger.info(f"\n[5/5] Writing strategy_rules.json...")

    strategy = {
        # DiscoveryRecord-compatible metadata
        "candidate_name": "strategy_discoverer",
        "target_config": f"{forward_bars}b_{threshold_pct}pct",
        "rules_count": len(long_rules),
        "ga_best_combo": best_combo or {},
        # Core output
        "long_rules": long_rules,
        "short_rules": short_rules,
        "min_rules_match": min_rules,
        "param_ranges": param_ranges,
        "diagnostics": {
            "total_windows": window,
            "top_features": top_features,
            "feature_importance": dict(sorted_features[:20]),
            "forward_bars": forward_bars,
            "threshold_pct": threshold_pct,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
    }

    return strategy


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="ML Strategy Discoverer")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--train-days", type=int, default=90)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--forward-bars", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.0, help="0 = auto ATR-normalized")
    parser.add_argument("--top-n", type=int, default=15, help="Top N features to use as rules")
    parser.add_argument("--min-rules", type=int, default=3, help="Min rules to match for signal")
    parser.add_argument("--best-combo", type=str, default=None, help="Path to latest.json from GA")
    args = parser.parse_args()

    # Load data
    data_paths = [
        os.path.join(_PROJECT_ROOT, f"data/historical/{args.symbol}USDT_15m.csv"),
        f"data/historical/{args.symbol}USDT_15m.csv",
    ]
    df = None
    for path in data_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)
            break

    if df is None:
        logger.error("Data not found!")
        sys.exit(1)

    # Optional: load best combo from GA latest.json
    best_combo: dict | None = None
    if args.best_combo and os.path.exists(args.best_combo):
        try:
            with open(args.best_combo, encoding="utf-8") as f:
                latest = json.load(f)
            best_combo = latest.get("combo") or latest
            logger.info(f"Loaded GA best combo from {args.best_combo}")
        except Exception as e:
            logger.warning(f"Could not load best combo: {e}")

    # Discover strategy
    result = discover_strategy(
        df,
        train_days=args.train_days,
        test_days=args.test_days,
        forward_bars=args.forward_bars,
        threshold_pct=args.threshold,
        top_n_features=args.top_n,
        min_rules=args.min_rules,
        best_combo=best_combo,
    )

    if "error" in result:
        logger.error(f"Discovery failed: {result['error']}")
        sys.exit(1)

    # Save
    out_path = os.path.join(_PROJECT_ROOT, "analysis", "strategy_rules.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info(f"\n✅ Strategy saved to: {out_path}")
    logger.info(f"   Long rules: {len(result['long_rules'])}")
    logger.info(f"   Short rules: {len(result['short_rules'])}")
    logger.info(f"   Optimizer params: {len(result['param_ranges'])}")
    logger.info(f"   Time: {result['diagnostics']['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
