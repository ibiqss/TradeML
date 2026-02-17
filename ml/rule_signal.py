# -*- coding: utf-8 -*-
"""
Rule Signal — Generate trade signals from ML-discovered rules.
===============================================================
Reads strategy_rules.json and evaluates rules against current bar's features.
"""
import json
import os
from typing import Optional

import numpy as np
import pandas as pd


def load_strategy_rules(path: str) -> dict:
    """Load strategy rules from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_rule(feature_value: float, op: str, threshold: float) -> bool:
    """Evaluate a single rule: feature_value <op> threshold."""
    if np.isnan(feature_value):
        return False
    if op == ">":
        return feature_value > threshold
    elif op == "<":
        return feature_value < threshold
    elif op == ">=":
        return feature_value >= threshold
    elif op == "<=":
        return feature_value <= threshold
    return False


def generate_rule_signal(
    features_row: dict,
    long_rules: list[dict],
    short_rules: list[dict],
    min_rules_match: int = 3,
    param_overrides: Optional[dict] = None,
) -> Optional[str]:
    """Generate trade signal by evaluating ML-discovered rules.

    Args:
        features_row: Dict of {feature_name: value} for current bar.
        long_rules: List of rule dicts with 'feature', 'op', 'value'.
        short_rules: List of rule dicts with 'feature', 'op', 'value'.
        min_rules_match: Minimum rules that must match for a signal.
        param_overrides: Optional dict of {feature_thresh: value} from optimizer.

    Returns:
        "LONG", "SHORT", or None.
    """
    # Count matching long rules
    long_matches = 0
    for rule in long_rules:
        feat = rule["feature"]
        if feat not in features_row:
            continue

        # Use optimizer override if available
        thresh_key = f"{feat}_thresh"
        if param_overrides and thresh_key in param_overrides:
            threshold = param_overrides[thresh_key]
        else:
            threshold = rule["value"]

        if evaluate_rule(features_row[feat], rule["op"], threshold):
            long_matches += 1

    # Count matching short rules
    short_matches = 0
    for rule in short_rules:
        feat = rule["feature"]
        if feat not in features_row:
            continue

        thresh_key = f"{feat}_thresh"
        if param_overrides and thresh_key in param_overrides:
            threshold = param_overrides[thresh_key]
        else:
            threshold = rule["value"]

        if evaluate_rule(features_row[feat], rule["op"], threshold):
            short_matches += 1

    # Override min_rules if optimizer provides it
    actual_min = min_rules_match
    if param_overrides and "min_rules_match" in param_overrides:
        actual_min = int(param_overrides["min_rules_match"])

    # Signal: whichever side has more matches, if above minimum
    if long_matches >= actual_min and short_matches >= actual_min:
        # Both sides match — pick stronger one
        if long_matches > short_matches:
            return "LONG"
        elif short_matches > long_matches:
            return "SHORT"
        return None  # Tie — no signal

    if long_matches >= actual_min:
        return "LONG"

    if short_matches >= actual_min:
        return "SHORT"

    return None


def precompute_signals(
    df: pd.DataFrame,
    features: pd.DataFrame,
    strategy_rules: dict,
    param_overrides: Optional[dict] = None,
) -> pd.Series:
    """Pre-compute signals for entire DataFrame.

    Returns:
        Series with values "LONG", "SHORT", or None for each bar.
    """
    long_rules = strategy_rules["long_rules"]
    short_rules = strategy_rules["short_rules"]
    min_match = strategy_rules.get("min_rules_match", 3)

    signals = pd.Series(None, index=df.index, dtype=object)

    for i in range(len(df)):
        row = features.iloc[i]
        feat_dict = row.to_dict()

        signal = generate_rule_signal(
            feat_dict, long_rules, short_rules,
            min_rules_match=min_match,
            param_overrides=param_overrides,
        )
        signals.iloc[i] = signal

    return signals
