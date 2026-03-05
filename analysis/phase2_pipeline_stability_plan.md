# Phase-2 Pipeline Stability Plan

## Objective
Increase strategy promotion quality by enforcing robust gates, stability checks, and explainable rejection reasons.

## Scope
- `ml/walk_forward_validator.py`
- `ml/strategy_pipeline.py`
- `analysis/pipeline_runs/*/phase4_walkforward.json` output schema
- Minimal tests for gate logic

## Implementation Steps

### 1) Promotion Gates (hard requirements)
A strategy is promoted only if all pass:
- `avg_test_score > MIN_TEST_SCORE`
- `robustness_valid == True` and `robustness_ratio > ROBUSTNESS_THRESHOLD`
- `stress_test_score > MIN_STRESS_SCORE`
- `valid_windows >= MIN_VALID_WINDOWS`
- `each_valid_window_trades >= MIN_TRADES_PER_WINDOW`

### 2) Stability Metrics
Compute per-strategy:
- `test_score_std`
- `test_pnl_std`
- `test_sharpe_std`
- `trade_count_cv`

Apply limits:
- `test_score_std <= MAX_TEST_SCORE_STD`
- `trade_count_cv <= MAX_TRADE_COUNT_CV`

### 3) Reason Trace (explainability)
For each combo output:
- `gate_results` (boolean map)
- `reject_reasons` (list)
- `promote_reason_summary` (string)

### 4) Pipeline Summary Expansion
Add to `pipeline_summary.json`:
- gate thresholds snapshot
- promoted/rejected counts
- top reject reasons histogram
- holdout performance summary

### 5) Threshold Constants (single source)
In `ml/walk_forward_validator.py`:
- `MIN_TEST_SCORE`
- `MIN_STRESS_SCORE`
- `MIN_TRADES_PER_WINDOW`
- `MIN_VALID_WINDOWS_RATIO`
- `MAX_TEST_SCORE_STD`
- `MAX_TRADE_COUNT_CV`

### 6) Tests
Add/adjust tests:
- train <= 0 => `robustness_valid=False`
- low trades per window => reject + reason present
- unstable std/cv => reject + reason present

## Done Criteria
- Promotion decisions are explainable from JSON artifacts.
- Unstable/low-sample combos are rejected by default.
- Existing pipeline still runs end-to-end with new schema.
