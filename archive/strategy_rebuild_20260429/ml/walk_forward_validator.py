# -*- coding: utf-8 -*-
"""
Walk-Forward Validator — Phase 4 of Strategy Discovery Pipeline V2.
====================================================================
Runs rolling walk-forward validation on optimized combos to detect
overfitting. Only strategies that perform consistently out-of-sample
are promoted.

Usage:
    python analysis/walk_forward_validator.py --symbol SOL
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.scoring import score_result, run_combo_backtest  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("WalkForwardValidator")

# Gate thresholds (single source)
ROBUSTNESS_THRESHOLD = 0.55
MIN_TEST_SCORE = 0.08
MIN_STRESS_SCORE = 0.02
MIN_TRADES_PER_WINDOW = 3
MIN_VALID_WINDOWS_RATIO = 0.60
MAX_TEST_SCORE_STD = 0.35
MAX_TRADE_COUNT_CV = 0.80
MAX_PARAM_DRIFT = 0.80


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass(frozen=True)
class WindowResult:
    """Result for one walk-forward window."""

    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_score: float
    test_score: float
    train_pnl: float
    test_pnl: float
    train_sharpe: float
    test_sharpe: float
    train_trades: int
    test_trades: int
    nested_score: float = 0.0
    param_drift: float = 0.0


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated walk-forward result for one combo."""

    combo_label: str
    combo: dict
    windows: list[dict]
    avg_train_score: float
    avg_test_score: float
    robustness_ratio: float  # avg_test / avg_train
    avg_test_pnl: float
    avg_test_sharpe: float
    stress_test_score: float  # with harsh execution params
    valid_windows: int
    min_window_trades: int
    test_score_std: float
    test_pnl_std: float
    test_sharpe_std: float
    trade_count_cv: float
    avg_param_drift: float
    promotion_score: float
    promotion_pnl: float
    promotion_sharpe: float
    promotion_trades: int
    validation_regime_summary: dict
    promotion_regime_summary: dict
    gate_results: dict
    reject_reasons: list[str]
    promote_reason_summary: str
    promoted: bool  # passes all gates


# ============================================================================
# BACKTEST HELPERS
# ============================================================================


def _backtest_combo(
    df: pd.DataFrame,
    combo: dict,
    stress: bool = False,
) -> Optional[dict]:
    """Delegate to shared backtest runner."""
    return run_combo_backtest(df, combo, stress=stress)


def _score_result(result: Optional[dict], n_bars: int = 10000) -> float:
    """Delegate to shared scoring."""
    return score_result(result, n_bars=n_bars)


def _summarize_regimes(df: Optional[pd.DataFrame]) -> dict:
    if df is None or len(df) == 0:
        return {"counts": {}, "distinct_regimes": 0, "dominant_regime": None}
    detector = RegimeDetector()
    history = detector.detect_history(df, step=4)
    if not history:
        return {"counts": {}, "distinct_regimes": 0, "dominant_regime": None}
    counts: dict[str, int] = {}
    for _ts, snap in history:
        regime = str(getattr(snap, "regime", "any"))
        counts[regime] = counts.get(regime, 0) + 1
    dominant = max(counts, key=counts.get) if counts else None
    return {
        "counts": counts,
        "distinct_regimes": len(counts),
        "dominant_regime": dominant,
    }


def _retune_combo_for_train(df: pd.DataFrame, combo: dict) -> tuple[dict, float, float]:
    """Lightweight nested re-tune on train slice only.

    Keeps the signal structure fixed and searches a tiny local neighborhood of
    exit params so the validator better approximates production retraining.
    """
    base_combo = deepcopy(combo)
    candidates: list[dict] = [deepcopy(base_combo)]

    base_sl = float(base_combo.get("hard_stop_loss_atr", 2.5))
    base_tp = float(base_combo.get("tp_atr_mult", 4.0))
    base_trail = float(base_combo.get("trailing_activation_atr", 2.5))
    base_step = float(base_combo.get("trailing_step_atr", 0.5))
    base_max_bars = int(base_combo.get("max_bars", 30))

    for sl_scale in (0.9, 1.0, 1.1):
        for tp_scale in (0.9, 1.0, 1.1):
            tuned = deepcopy(base_combo)
            tuned["hard_stop_loss_atr"] = round(base_sl * sl_scale, 4)
            tuned["tp_atr_mult"] = round(base_tp * tp_scale, 4)
            tuned["trailing_activation_atr"] = round(
                base_trail * (0.95 if tp_scale < 1.0 else 1.05), 4
            )
            tuned["trailing_step_atr"] = round(
                max(0.2, base_step * (0.95 if sl_scale < 1.0 else 1.05)), 4
            )
            tuned["max_bars"] = max(
                10, int(round(base_max_bars * (0.9 if sl_scale > 1.0 else 1.05)))
            )
            candidates.append(tuned)

    scored: list[tuple[float, dict]] = []
    for candidate in candidates:
        train_result = _backtest_combo(df, candidate)
        score = _score_result(train_result, n_bars=len(df))
        scored.append((score, candidate))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_combo = scored[0]

    drift = 0.0
    for key, base_val in {
        "hard_stop_loss_atr": base_sl,
        "tp_atr_mult": base_tp,
        "trailing_activation_atr": base_trail,
        "trailing_step_atr": base_step,
        "max_bars": float(base_max_bars),
    }.items():
        tuned_val = float(best_combo.get(key, base_val) or base_val)
        denom = abs(base_val) if abs(base_val) > 1e-9 else 1.0
        drift += abs(tuned_val - base_val) / denom
    drift /= 5.0
    return best_combo, float(best_score), round(float(drift), 6)


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================


def validate_walk_forward(
    combo: dict,
    df: pd.DataFrame,
    n_windows: int = 6,
    promotion_df: Optional[pd.DataFrame] = None,
) -> WalkForwardResult:
    """Run walk-forward validation on a single combo.

    Splits data into n_windows+1 segments. For each window i:
    - Train: segments 0..i
    - Test: segment i+1
    """
    combo_label = _combo_label(combo)
    total_bars = len(df)
    segment_size = total_bars // (n_windows + 1)

    if segment_size < 500:
        logger.warning(f"Segments too small ({segment_size} bars), reducing windows")
        n_windows = max(2, total_bars // 500 - 1)
        segment_size = total_bars // (n_windows + 1)

    windows: list[WindowResult] = []

    for i in range(n_windows):
        train_end_idx = (i + 1) * segment_size
        test_start_idx = train_end_idx
        test_end_idx = min(test_start_idx + segment_size, total_bars)

        train_df = df.iloc[:train_end_idx].copy()
        test_df = df.iloc[test_start_idx:test_end_idx].copy()

        if len(train_df) < 200 or len(test_df) < 200:
            continue

        tuned_combo, nested_score, param_drift = _retune_combo_for_train(
            train_df, combo
        )
        train_result = _backtest_combo(train_df, tuned_combo)
        test_result = _backtest_combo(test_df, tuned_combo)

        train_score = _score_result(train_result, n_bars=len(train_df))
        test_score = _score_result(test_result, n_bars=len(test_df))

        windows.append(
            WindowResult(
                window_id=i + 1,
                train_start=str(train_df.index[0]),
                train_end=str(train_df.index[-1]),
                test_start=str(test_df.index[0]),
                test_end=str(test_df.index[-1]),
                train_score=round(train_score, 6),
                test_score=round(test_score, 6),
                train_pnl=round(float((train_result or {}).get("total_pnl_pct", 0)), 2),
                test_pnl=round(float((test_result or {}).get("total_pnl_pct", 0)), 2),
                train_sharpe=round(
                    float((train_result or {}).get("sharpe_ratio", 0)), 4
                ),
                test_sharpe=round(float((test_result or {}).get("sharpe_ratio", 0)), 4),
                train_trades=int((train_result or {}).get("total_trades", 0)),
                test_trades=int((test_result or {}).get("total_trades", 0)),
                nested_score=round(float(nested_score), 6),
                param_drift=round(float(param_drift), 6),
            )
        )

    # Aggregate all scoreable windows; do not hide losing windows from averages.
    scoreable_windows = [
        w for w in windows if w.train_score > -999 and w.test_score > -999
    ]

    if not scoreable_windows:
        return WalkForwardResult(
            combo_label=combo_label,
            combo=combo,
            windows=[asdict(w) for w in windows],
            avg_train_score=-999,
            avg_test_score=-999,
            robustness_ratio=0,
            avg_test_pnl=0,
            avg_test_sharpe=0,
            stress_test_score=-999,
            valid_windows=0,
            min_window_trades=0,
            test_score_std=0,
            test_pnl_std=0,
            test_sharpe_std=0,
            trade_count_cv=0,
            avg_param_drift=0,
            promotion_score=-999,
            promotion_pnl=0,
            promotion_sharpe=0,
            promotion_trades=0,
            validation_regime_summary=_summarize_regimes(df),
            promotion_regime_summary=_summarize_regimes(promotion_df),
            gate_results={"has_scoreable_windows": False},
            reject_reasons=["no_scoreable_windows"],
            promote_reason_summary="rejected:no_scoreable_windows",
            promoted=False,
        )

    avg_train = sum(w.train_score for w in scoreable_windows) / len(scoreable_windows)
    avg_test = sum(w.test_score for w in scoreable_windows) / len(scoreable_windows)

    # Robustness must only be computed when train score is meaningfully positive.
    if avg_train <= 0.0:
        robustness = 0.0
        robustness_valid = False
    else:
        robustness = avg_test / avg_train
        robustness_valid = True

    avg_test_pnl = sum(w.test_pnl for w in scoreable_windows) / len(scoreable_windows)
    avg_test_sharpe = sum(w.test_sharpe for w in scoreable_windows) / len(
        scoreable_windows
    )

    test_scores = [float(w.test_score) for w in scoreable_windows]
    test_pnls = [float(w.test_pnl) for w in scoreable_windows]
    test_sharpes = [float(w.test_sharpe) for w in scoreable_windows]
    test_trades = [int(w.test_trades) for w in scoreable_windows]

    test_score_std = float(np.std(test_scores)) if len(test_scores) > 1 else 0.0
    test_pnl_std = float(np.std(test_pnls)) if len(test_pnls) > 1 else 0.0
    test_sharpe_std = float(np.std(test_sharpes)) if len(test_sharpes) > 1 else 0.0
    mean_trades = float(np.mean(test_trades)) if test_trades else 0.0
    trade_count_cv = (
        float(np.std(test_trades) / mean_trades) if mean_trades > 0 else 0.0
    )
    min_window_trades = min(test_trades) if test_trades else 0
    avg_param_drift = (
        float(np.mean([float(w.param_drift) for w in scoreable_windows]))
        if scoreable_windows
        else 0.0
    )
    bad_window_count = sum(
        1 for w in scoreable_windows if w.test_pnl <= 0 or w.test_sharpe <= 0
    )
    bad_window_rate = bad_window_count / max(len(scoreable_windows), 1)

    # Stress test on OOS data (promotion_df if available, else last test segment)
    stress_df = (
        promotion_df if promotion_df is not None and len(promotion_df) >= 200 else df
    )
    stress_result = _backtest_combo(stress_df, combo, stress=True)
    stress_score = _score_result(stress_result, n_bars=len(stress_df))

    promotion_result = (
        _backtest_combo(promotion_df, combo)
        if promotion_df is not None and len(promotion_df) >= 200
        else None
    )
    promotion_score = (
        _score_result(promotion_result, n_bars=len(promotion_df))
        if promotion_result is not None and promotion_df is not None
        else -999.0
    )
    promotion_pnl = float((promotion_result or {}).get("total_pnl_pct", 0.0) or 0.0)
    promotion_sharpe = float((promotion_result or {}).get("sharpe_ratio", 0.0) or 0.0)
    promotion_trades = int((promotion_result or {}).get("total_trades", 0) or 0)
    validation_regime_summary = _summarize_regimes(df)
    promotion_regime_summary = _summarize_regimes(promotion_df)

    min_valid_windows = max(1, int(np.ceil(n_windows * MIN_VALID_WINDOWS_RATIO)))

    gate_results = {
        "scoreable_windows": len(scoreable_windows) >= min_valid_windows,
        "test_pnl_positive": avg_test_pnl > 0,
        "test_sharpe_positive": avg_test_sharpe > 0,
        "test_score": avg_test > MIN_TEST_SCORE,
        "robustness_valid": robustness_valid,
        "robustness_ratio": robustness > ROBUSTNESS_THRESHOLD,
        "stress_score": stress_score > MIN_STRESS_SCORE,
        "bad_window_rate": bad_window_rate <= 0.50,
        "min_trades_per_window": min_window_trades >= MIN_TRADES_PER_WINDOW,
        "test_score_std": test_score_std <= MAX_TEST_SCORE_STD,
        "trade_count_cv": trade_count_cv <= MAX_TRADE_COUNT_CV,
        "param_drift": avg_param_drift <= MAX_PARAM_DRIFT,
        "promotion_pnl_positive": promotion_pnl > 0,
        "promotion_sharpe_positive": promotion_sharpe > 0,
        "promotion_trades": promotion_trades >= 5,
        "promotion_score": promotion_score > MIN_TEST_SCORE,
        "validation_regime_coverage": validation_regime_summary.get(
            "distinct_regimes", 0
        )
        >= 2,
        "promotion_regime_present": promotion_regime_summary.get("distinct_regimes", 0)
        >= 1,
    }

    reject_reasons: list[str] = []
    if not gate_results["scoreable_windows"]:
        reject_reasons.append("insufficient_scoreable_windows")
    if not gate_results["test_pnl_positive"]:
        reject_reasons.append("negative_test_pnl")
    if not gate_results["test_sharpe_positive"]:
        reject_reasons.append("negative_test_sharpe")
    if not gate_results["test_score"]:
        reject_reasons.append("low_test_score")
    if not gate_results["robustness_valid"]:
        reject_reasons.append("invalid_robustness_train_nonpositive")
    elif not gate_results["robustness_ratio"]:
        reject_reasons.append("low_robustness_ratio")
    if not gate_results["stress_score"]:
        reject_reasons.append("low_stress_score")
    if not gate_results["bad_window_rate"]:
        reject_reasons.append("excess_bad_windows")
    if not gate_results["min_trades_per_window"]:
        reject_reasons.append("low_trades_per_window")
    if not gate_results["test_score_std"]:
        reject_reasons.append("unstable_test_score_std")
    if not gate_results["trade_count_cv"]:
        reject_reasons.append("unstable_trade_count_cv")
    if not gate_results["param_drift"]:
        reject_reasons.append("high_param_drift")
    if not gate_results["promotion_pnl_positive"]:
        reject_reasons.append("negative_promotion_pnl")
    if not gate_results["promotion_sharpe_positive"]:
        reject_reasons.append("negative_promotion_sharpe")
    if not gate_results["promotion_trades"]:
        reject_reasons.append("low_promotion_trades")
    if not gate_results["promotion_score"]:
        reject_reasons.append("low_promotion_score")
    if not gate_results["validation_regime_coverage"]:
        reject_reasons.append("low_validation_regime_coverage")
    if not gate_results["promotion_regime_present"]:
        reject_reasons.append("missing_promotion_regime_data")

    promoted = len(reject_reasons) == 0
    promote_reason_summary = (
        "promoted:all_gates_passed"
        if promoted
        else "rejected:" + ",".join(reject_reasons)
    )

    logger.info(
        f"  {combo_label:40s} | train={avg_train:.4f} test={avg_test:.4f} "
        f"ratio={robustness:.2f} | stress={stress_score:.4f} | "
        f"std={test_score_std:.3f} cv={trade_count_cv:.2f} | "
        f"{'✓ PROMOTED' if promoted else '✗ rejected'}"
    )

    return WalkForwardResult(
        combo_label=combo_label,
        combo=combo,
        windows=[asdict(w) for w in windows],
        avg_train_score=round(avg_train, 6),
        avg_test_score=round(avg_test, 6),
        robustness_ratio=round(robustness, 4),
        avg_test_pnl=round(avg_test_pnl, 2),
        avg_test_sharpe=round(avg_test_sharpe, 4),
        stress_test_score=round(stress_score, 6),
        valid_windows=len(scoreable_windows),
        min_window_trades=min_window_trades,
        test_score_std=round(test_score_std, 6),
        test_pnl_std=round(test_pnl_std, 6),
        test_sharpe_std=round(test_sharpe_std, 6),
        trade_count_cv=round(trade_count_cv, 6),
        avg_param_drift=round(avg_param_drift, 6),
        promotion_score=round(float(promotion_score), 6),
        promotion_pnl=round(float(promotion_pnl), 2),
        promotion_sharpe=round(float(promotion_sharpe), 4),
        promotion_trades=int(promotion_trades),
        validation_regime_summary=validation_regime_summary,
        promotion_regime_summary=promotion_regime_summary,
        gate_results=gate_results,
        reject_reasons=reject_reasons,
        promote_reason_summary=promote_reason_summary,
        promoted=promoted,
    )


def _combo_label(combo: dict) -> str:
    primary = combo.get("signal_trigger", "?")
    extra = combo.get("extra_triggers", [])
    regime = combo.get("regime_target", "any")
    signals = f"{primary}+{'+'.join(str(t) for t in extra)}" if extra else primary
    return f"{regime.upper()}:{signals}"


# ============================================================================
# BATCH VALIDATION
# ============================================================================


def validate_batch(
    combos: list[dict],
    df: pd.DataFrame,
    n_windows: int = 6,
    promotion_df: Optional[pd.DataFrame] = None,
) -> list[WalkForwardResult]:
    """Run walk-forward on multiple combos and return results."""
    logger.info(
        f"Walk-forward validating {len(combos)} combos ({n_windows} windows)..."
    )

    results = []
    for i, combo in enumerate(combos):
        logger.info(f"  [{i + 1}/{len(combos)}] {_combo_label(combo)}")
        result = validate_walk_forward(
            combo,
            df,
            n_windows=n_windows,
            promotion_df=promotion_df,
        )
        results.append(result)

    promoted = [r for r in results if r.promoted]
    logger.info(f"Walk-forward complete: {len(promoted)}/{len(results)} promoted")

    return sorted(results, key=lambda r: r.avg_test_score, reverse=True)


# ============================================================================
# I/O
# ============================================================================


def save_walkforward(results: list[WalkForwardResult], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase4_walkforward.json"

    reject_hist: dict[str, int] = {}
    for r in results:
        for reason in r.reject_reasons:
            reject_hist[reason] = int(reject_hist.get(reason, 0)) + 1

    payload = {
        "phase": 4,
        "total_validated": len(results),
        "promoted_count": sum(1 for r in results if r.promoted),
        "rejected_count": sum(1 for r in results if not r.promoted),
        "gate_thresholds": {
            "robustness_threshold": ROBUSTNESS_THRESHOLD,
            "min_test_score": MIN_TEST_SCORE,
            "min_stress_score": MIN_STRESS_SCORE,
            "min_trades_per_window": MIN_TRADES_PER_WINDOW,
            "min_valid_windows_ratio": MIN_VALID_WINDOWS_RATIO,
            "max_test_score_std": MAX_TEST_SCORE_STD,
            "max_trade_count_cv": MAX_TRADE_COUNT_CV,
            "max_param_drift": MAX_PARAM_DRIFT,
            "promotion_min_trades": 5,
        },
        "reject_reason_histogram": reject_hist,
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved walk-forward to {output_path}")
    return output_path


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward Validator — Phase 4")
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument(
        "--input", type=str, default=None, help="Phase 3 optimized JSON"
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--windows", type=int, default=6)
    args = parser.parse_args()

    input_path = (
        Path(args.input)
        if args.input
        else ROOT / "analysis" / "pipeline_runs" / "latest" / "phase3_optimized.json"
    )
    if not input_path.exists():
        logger.error(f"Phase 3 results not found: {input_path}")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    combos = [entry["combo"] for entry in data.get("optimized", [])]
    logger.info(f"Loaded {len(combos)} optimized combos")

    data_path = ROOT / "data" / "historical" / f"{args.symbol}USDT_15m.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()

    split_idx = int(len(df) * 0.70)
    validation_df = df.iloc[:split_idx].copy()
    promotion_df = df.iloc[split_idx:].copy()
    results = validate_batch(
        combos,
        validation_df,
        n_windows=args.windows,
        promotion_df=promotion_df,
    )

    output_dir = (
        Path(args.output)
        if args.output
        else ROOT / "analysis" / "pipeline_runs" / "latest"
    )
    save_walkforward(results, output_dir)


if __name__ == "__main__":
    main()
