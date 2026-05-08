# -*- coding: utf-8 -*-
"""
Strategy Validator — 3-Stage Validation Pipeline.
===================================================
Takes a strategy JSON and runs 3 validation stages:
  1. Walk-Forward (OOS consistency)
  2. OOS Holdout (last 20% performance)
  3. Monte Carlo (edge confidence)

Usage:
    python analysis/validate_strategy.py --input analysis/strategy_optimized_cvd_divergence_fvg.json --symbol SOL
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.walk_forward_validator import validate_walk_forward  # noqa: E402
from ml.monte_carlo import run_monte_carlo, print_report as mc_print_report  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("StrategyValidator")


# ============================================================================
# MAIN VALIDATION PIPELINE
# ============================================================================


def validate_strategy(
    combo: dict,
    df: pd.DataFrame,
    label: str = "strategy",
    n_wf_windows: int = 6,
    n_mc_sims: int = 1000,
    holdout_pct: float = 0.20,
) -> dict:
    """Run all 3 validation stages and return combined report."""

    report = {
        "label": label,
        "n_bars": len(df),
        "stages": {},
        "verdict": "PENDING",
    }

    split_idx = int(len(df) * (1.0 - holdout_pct))
    validation_df = df.iloc[:split_idx].copy()
    promotion_df = df.iloc[split_idx:].copy()
    if len(validation_df) < 500 or len(promotion_df) < 200:
        report["verdict"] = "FAIL — Holdout Split"
        report["stages"]["split"] = {
            "passed": False,
            "validation_bars": len(validation_df),
            "promotion_bars": len(promotion_df),
        }
        return report

    report["stages"]["split"] = {
        "passed": True,
        "validation_bars": len(validation_df),
        "promotion_bars": len(promotion_df),
        "validation_start": str(validation_df.index[0]),
        "validation_end": str(validation_df.index[-1]),
        "promotion_start": str(promotion_df.index[0]),
        "promotion_end": str(promotion_df.index[-1]),
    }

    # ===== STAGE 1: WALK-FORWARD =====
    print("\n" + "=" * 70)
    print("STAGE 1: WALK-FORWARD VALIDATION")
    print("=" * 70)

    wf_result = validate_walk_forward(
        combo,
        validation_df,
        n_windows=n_wf_windows,
        promotion_df=promotion_df,
    )
    wf_passed = wf_result.promoted

    report["stages"]["walk_forward"] = {
        "passed": wf_passed,
        "avg_train_score": wf_result.avg_train_score,
        "avg_test_score": wf_result.avg_test_score,
        "robustness_ratio": wf_result.robustness_ratio,
        "stress_test_score": wf_result.stress_test_score,
        "n_windows": len(wf_result.windows),
    }

    print(f"\n  Train Score : {wf_result.avg_train_score:.4f}")
    print(f"  Test Score  : {wf_result.avg_test_score:.4f}")
    print(f"  Robustness  : {wf_result.robustness_ratio:.2f}")
    print(f"  Stress Score: {wf_result.stress_test_score:.4f}")
    print(f"  Verdict     : {'✅ PASS' if wf_passed else '❌ FAIL'}")

    if not wf_passed:
        report["verdict"] = "FAIL — Walk-Forward"
        print(f"\n❌ STRATEJI WALK-FORWARD'DAN GEÇEMEDİ")
        return report

    # ===== STAGE 2: PROMOTION SLICE =====
    print("\n" + "=" * 70)
    print("STAGE 2: PROMOTION SLICE")
    print("=" * 70)

    oos_result = {
        "passed": wf_result.promotion_pnl > 0
        and wf_result.promotion_sharpe > 0
        and wf_result.promotion_trades >= 5,
        "reason": "PASS"
        if (
            wf_result.promotion_pnl > 0
            and wf_result.promotion_sharpe > 0
            and wf_result.promotion_trades >= 5
        )
        else "promotion slice failed",
        "n_bars": len(promotion_df),
        "period_start": str(promotion_df.index[0]),
        "period_end": str(promotion_df.index[-1]),
        "pnl_pct": round(wf_result.promotion_pnl, 2),
        "sharpe": round(wf_result.promotion_sharpe, 4),
        "win_rate": 0.0,
        "max_drawdown": 0.0,
        "total_trades": int(wf_result.promotion_trades),
    }
    oos_passed = oos_result["passed"]
    report["stages"]["promotion_slice"] = oos_result

    print(
        f"\n  Period      : {oos_result.get('period_start', '?')} → {oos_result.get('period_end', '?')}"
    )
    print(f"  PnL         : {oos_result.get('pnl_pct', 0):+.2f}%")
    print(f"  Sharpe      : {oos_result.get('sharpe', 0):.4f}")
    print(f"  Win Rate    : {oos_result.get('win_rate', 0):.1f}%")
    print(f"  Max DD      : {oos_result.get('max_drawdown', 0):.2f}%")
    print(f"  Trades      : {oos_result.get('total_trades', 0)}")
    print(
        f"  Verdict     : {'✅ PASS' if oos_passed else '❌ FAIL'} ({oos_result['reason']})"
    )

    if not oos_passed:
        report["verdict"] = "FAIL — Promotion Slice"
        print(f"\n❌ STRATEJI PROMOTION SLICE'TAN GEÇEMEDİ")
        return report

    # ===== STAGE 3: MONTE CARLO =====
    print("\n" + "=" * 70)
    print("STAGE 3: MONTE CARLO SİMÜLASYON")
    print("=" * 70)

    mc_result = run_monte_carlo(combo, validation_df, n_sims=n_mc_sims)

    if mc_result is None:
        report["stages"]["monte_carlo"] = {"passed": False, "reason": "MC failed"}
        report["verdict"] = "FAIL — Monte Carlo"
        return report

    mc_passed = mc_result.pct_profitable >= 80 and mc_result.p5_pnl_pct > 0
    report["stages"]["monte_carlo"] = {
        "passed": mc_passed,
        **asdict(mc_result),
    }

    mc_print_report(mc_result)

    if not mc_passed:
        report["verdict"] = "FAIL — Monte Carlo"
        print(f"\n❌ STRATEJI MONTE CARLO'DAN GEÇEMEDİ")
        return report

    # ===== ALL PASSED =====
    report["verdict"] = "PASS ✅"

    print("\n" + "=" * 70)
    print("🏆 TÜM AŞAMALAR GEÇTİ — STRATEJİ DOĞRULANDI")
    print("=" * 70)
    print(f"  Walk-Forward : ✅ (robustness={wf_result.robustness_ratio:.2f})")
    print(f"  Promotion    : ✅ (PnL={oos_result.get('pnl_pct', 0):+.1f}%)")
    print(
        f"  Monte Carlo  : ✅ (profitable={mc_result.pct_profitable:.0f}%, p5={mc_result.p5_pnl_pct:+.1f}%)"
    )
    print(f"\n  → strategy_candidate.json'a kopyalanabilir!")
    print("=" * 70)

    return report


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strategy Validator — 3-stage validation pipeline"
    )
    parser.add_argument("--input", type=str, required=True, help="Strategy JSON path")
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument("--wf-windows", type=int, default=6)
    parser.add_argument("--mc-sims", type=int, default=1000)
    parser.add_argument("--holdout", type=float, default=0.20)
    parser.add_argument("--save", action="store_true", help="Save report JSON")
    args = parser.parse_args()

    # Load strategy
    input_path = Path(args.input)
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    combo = data.get("combo")
    if not combo:
        logger.error("No 'combo' key in strategy JSON")
        sys.exit(1)

    trigger = combo.get("signal_trigger", "?")
    extra = combo.get("extra_triggers", [])
    label = f"{trigger}+{'+'.join(str(t) for t in extra)}" if extra else trigger
    logger.info(f"Validating: {label}")

    # Load data
    data_path = ROOT / "data" / "historical" / f"{args.symbol.upper()}USDT_15m.csv"
    if not data_path.exists():
        logger.error(f"Data not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars from {data_path.name}")

    # Run validation
    report = validate_strategy(
        combo,
        df,
        label=label,
        n_wf_windows=args.wf_windows,
        n_mc_sims=args.mc_sims,
        holdout_pct=args.holdout,
    )

    # Save report
    if args.save:
        report_path = (
            ROOT / "analysis" / f"validation_report_{label.replace('+', '_')}.json"
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
