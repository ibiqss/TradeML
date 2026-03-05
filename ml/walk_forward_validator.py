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

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.scoring import score_result, run_combo_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("WalkForwardValidator")

# Minimum acceptable ratio: test_score / train_score
ROBUSTNESS_THRESHOLD = 0.55  # test/train ratio — tightened from 0.40 to reduce overfitting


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


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated walk-forward result for one combo."""

    combo_label: str
    combo: dict
    windows: list[WindowResult]
    avg_train_score: float
    avg_test_score: float
    robustness_ratio: float  # avg_test / avg_train
    avg_test_pnl: float
    avg_test_sharpe: float
    stress_test_score: float  # with harsh execution params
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


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================

def validate_walk_forward(
    combo: dict,
    df: pd.DataFrame,
    n_windows: int = 6,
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

        train_result = _backtest_combo(train_df, combo)
        test_result = _backtest_combo(test_df, combo)

        train_score = _score_result(train_result, n_bars=len(train_df))
        test_score = _score_result(test_result, n_bars=len(test_df))

        windows.append(WindowResult(
            window_id=i + 1,
            train_start=str(train_df.index[0]),
            train_end=str(train_df.index[-1]),
            test_start=str(test_df.index[0]),
            test_end=str(test_df.index[-1]),
            train_score=round(train_score, 6),
            test_score=round(test_score, 6),
            train_pnl=round(float((train_result or {}).get("total_pnl_pct", 0)), 2),
            test_pnl=round(float((test_result or {}).get("total_pnl_pct", 0)), 2),
            train_sharpe=round(float((train_result or {}).get("sharpe_ratio", 0)), 4),
            test_sharpe=round(float((test_result or {}).get("sharpe_ratio", 0)), 4),
            train_trades=int((train_result or {}).get("total_trades", 0)),
            test_trades=int((test_result or {}).get("total_trades", 0)),
        ))

    # Aggregate
    valid_windows = [w for w in windows if w.train_score > -999 and w.test_score > -999]

    if not valid_windows:
        return WalkForwardResult(
            combo_label=combo_label, combo=combo, windows=windows,
            avg_train_score=-999, avg_test_score=-999,
            robustness_ratio=0, avg_test_pnl=0, avg_test_sharpe=0,
            stress_test_score=-999, promoted=False,
        )

    avg_train = sum(w.train_score for w in valid_windows) / len(valid_windows)
    avg_test = sum(w.test_score for w in valid_windows) / len(valid_windows)

    # Robustness must only be computed when train score is meaningfully positive.
    # If train <= 0, treat as non-robust (prevents inflated ratios from tiny denominator).
    if avg_train <= 0.0:
        robustness = 0.0
        robustness_valid = False
    else:
        robustness = avg_test / avg_train
        robustness_valid = True
    avg_test_pnl = sum(w.test_pnl for w in valid_windows) / len(valid_windows)
    avg_test_sharpe = sum(w.test_sharpe for w in valid_windows) / len(valid_windows)

    # Stress test on full data
    stress_result = _backtest_combo(df, combo, stress=True)
    stress_score = _score_result(stress_result)

    # Promotion gates
    promoted = (
        avg_test > 0.08   # was 0.05 — more meaningful OOS performance
        and robustness_valid
        and robustness > ROBUSTNESS_THRESHOLD  # was 0.40, now 0.55
        and stress_score > 0.02   # was 0.0 — stress test must be meaningful
        and len(valid_windows) >= max(3, n_windows // 2)
    )

    logger.info(
        f"  {combo_label:40s} | train={avg_train:.4f} test={avg_test:.4f} "
        f"ratio={robustness:.2f} | stress={stress_score:.4f} | "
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
) -> list[WalkForwardResult]:
    """Run walk-forward on multiple combos and return results."""
    logger.info(f"Walk-forward validating {len(combos)} combos ({n_windows} windows)...")

    results = []
    for i, combo in enumerate(combos):
        logger.info(f"  [{i+1}/{len(combos)}] {_combo_label(combo)}")
        result = validate_walk_forward(combo, df, n_windows=n_windows)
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

    payload = {
        "phase": 4,
        "total_validated": len(results),
        "promoted_count": sum(1 for r in results if r.promoted),
        "robustness_threshold": ROBUSTNESS_THRESHOLD,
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
    parser.add_argument("--input", type=str, default=None, help="Phase 3 optimized JSON")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--windows", type=int, default=6)
    args = parser.parse_args()

    input_path = (
        Path(args.input) if args.input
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

    results = validate_batch(combos, df, n_windows=args.windows)

    output_dir = Path(args.output) if args.output else ROOT / "analysis" / "pipeline_runs" / "latest"
    save_walkforward(results, output_dir)


if __name__ == "__main__":
    main()
