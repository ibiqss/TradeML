# -*- coding: utf-8 -*-
"""
Strategy Pipeline V2 — Orchestrator.
======================================
Replaces the GA-based indicator_discoverer with a systematic 4-phase pipeline:

  Phase 1: Signal Screening   → Test all 18 signals individually
  Phase 2: Combo Building     → Combine uncorrelated signals
  Phase 3: Optuna Optimization → Fine-tune numeric parameters
  Phase 4: Walk-Forward        → Validate out-of-sample robustness

Usage:
    python ml/strategy_pipeline.py --symbol SOL
    python ml/strategy_pipeline.py --symbol SOL --trials 300 --skip-to 3
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("StrategyPipeline")


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ============================================================================
# PIPELINE
# ============================================================================

def run_pipeline(
    symbol: str = "SOL",
    n_trials: int = 200,
    n_wf_windows: int = 6,
    top_combos: int = 20,
    top_optimize: int = 10,
    skip_to: int = 1,
    run_dir: Optional[Path] = None,
    holdout_ratio: float = 0.2,
    max_phase2_candidates: int = 700,
    min_primary_events: int = 300,
    min_confirm_avg_events: int = 120,
    resume_auto: bool = False,
) -> dict:
    """Run the full strategy discovery pipeline.

    Args:
        symbol: Trading symbol.
        n_trials: Optuna trials per combo (Phase 3).
        n_wf_windows: Walk-forward windows (Phase 4).
        top_combos: Top combos from Phase 2.
        top_optimize: Top combos to optimize in Phase 3.
        skip_to: Skip to phase N (for resuming).
        run_dir: Output directory for this run.

    Returns:
        Pipeline summary dict.
    """
    # Setup run directory
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if run_dir is None:
        run_dir = ROOT / "analysis" / "pipeline_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Also symlink 'latest'
    latest_link = ROOT / "analysis" / "pipeline_runs" / "latest"
    if latest_link.exists():
        if latest_link.is_symlink() or latest_link.is_dir():
            shutil.rmtree(latest_link, ignore_errors=True)
    try:
        latest_link.symlink_to(run_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows may not support symlinks; copy later
        pass

    logger.info("=" * 70)
    logger.info(f"STRATEGY PIPELINE V2 — {symbol}USDT")
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Output: {run_dir}")
    logger.info("=" * 70)

    # Load data once
    data_path = ROOT / "data" / "historical" / f"{symbol}USDT_15m.csv"
    if not data_path.exists():
        logger.error(f"Data not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars ({df.index[0]} → {df.index[-1]})")

    # Anti-lookahead split: pipeline optimization on dev set only,
    # final walk-forward validation on unseen holdout set.
    holdout_ratio = max(0.05, min(float(holdout_ratio), 0.40))
    split_idx = int(len(df) * (1.0 - holdout_ratio))
    df_dev = df.iloc[:split_idx].copy()
    df_holdout = df.iloc[split_idx:].copy()
    logger.info(
        f"Data split | dev={len(df_dev):,} bars ({df_dev.index[0]} → {df_dev.index[-1]}) | "
        f"holdout={len(df_holdout):,} bars ({df_holdout.index[0]} → {df_holdout.index[-1]})"
    )

    pipeline_result = {
        "run_id": run_id,
        "symbol": symbol,
        "holdout_ratio": holdout_ratio,
        "dev_bars": len(df_dev),
        "holdout_bars": len(df_holdout),
        "max_phase2_candidates": int(max_phase2_candidates),
        "min_primary_events": int(min_primary_events),
        "min_confirm_avg_events": int(min_confirm_avg_events),
    }

    manifest = {
        "run_id": run_id,
        "symbol": symbol,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "params": {
            "n_trials": int(n_trials),
            "n_wf_windows": int(n_wf_windows),
            "top_combos": int(top_combos),
            "top_optimize": int(top_optimize),
            "holdout_ratio": float(holdout_ratio),
            "max_phase2_candidates": int(max_phase2_candidates),
            "min_primary_events": int(min_primary_events),
            "min_confirm_avg_events": int(min_confirm_avg_events),
        },
        "data": {
            "source": str(data_path.relative_to(ROOT)).replace("\\", "/"),
            "start": str(df.index[0]),
            "end": str(df.index[-1]),
            "bars": int(len(df)),
            "dev_bars": int(len(df_dev)),
            "holdout_bars": int(len(df_holdout)),
        },
        "phase_outputs": {},
    }

    phase_metrics = {
        "run_id": run_id,
        "symbol": symbol,
        "phases": {},
    }

    _write_json(run_dir / "manifest.json", manifest)
    _write_json(run_dir / "metrics.json", phase_metrics)

    def _save_run_state(last_completed_phase: int) -> None:
        state = {
            "run_id": run_id,
            "last_completed_phase": int(last_completed_phase),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(run_dir / "run_state.json", "w", encoding="utf-8") as sf:
            json.dump(state, sf, indent=2, ensure_ascii=False)

    if resume_auto and skip_to <= 1:
        phase_files = {
            4: run_dir / "phase4_walkforward.json",
            3: run_dir / "phase3_optimized.json",
            2: run_dir / "phase2_combos.json",
            1: run_dir / "phase1_screening.json",
        }
        for phase in [4, 3, 2, 1]:
            if phase_files[phase].exists():
                skip_to = min(phase + 1, 4)
                logger.info(f"Resume-auto active: detected phase {phase} output, skip_to set to {skip_to}")
                break

    # ===== PHASE 1: SIGNAL SCREENING =====
    if skip_to <= 1:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: SIGNAL SCREENING")
        logger.info("=" * 70)

        from ml.signal_screener import screen_all_signals, save_screening

        reports, summaries = screen_all_signals(df_dev)
        save_screening(reports, summaries, run_dir)

        viable_count = sum(1 for s in summaries if s.viable)
        pipeline_result["phase1"] = {
            "total_signals": len(summaries),
            "viable": viable_count,
        }
        manifest["phase_outputs"]["phase1"] = "phase1_screening.json"
        phase_metrics["phases"]["phase1"] = {
            "total_signals": int(len(summaries)),
            "viable": int(viable_count),
        }
        _write_json(run_dir / "manifest.json", manifest)
        _write_json(run_dir / "metrics.json", phase_metrics)
        _save_run_state(1)
        logger.info(f"Phase 1 done: {viable_count} viable signals")
    else:
        logger.info("Skipping Phase 1 (--skip-to)")

    # ===== PHASE 2: COMBO BUILDING =====
    if skip_to <= 2:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: COMBO BUILDING")
        logger.info("=" * 70)

        from ml.signal_screener import load_screening
        from ml.combo_builder import (
            compute_signal_correlation,
            generate_combos,
            rank_combos,
            save_combos,
        )

        p1_path = run_dir / "phase1_screening.json"
        _, summaries = load_screening(p1_path)
        viable = [s for s in summaries if s.viable]

        corr_matrix = compute_signal_correlation(df_dev, viable)
        candidates = generate_combos(
            viable,
            corr_matrix,
            min_primary_events=min_primary_events,
            min_confirm_avg_events=min_confirm_avg_events,
        )
        ranked = rank_combos(
            candidates,
            df_dev,
            top_n=top_combos,
            max_candidates=max_phase2_candidates,
        )
        save_combos(ranked, corr_matrix, run_dir)

        pipeline_result["phase2"] = {
            "candidates_generated": len(candidates),
            "candidates_evaluated": min(len(candidates), int(max_phase2_candidates)),
            "top_combos": len(ranked),
        }
        manifest["phase_outputs"]["phase2"] = "phase2_combos.json"
        phase_metrics["phases"]["phase2"] = {
            "candidates_generated": int(len(candidates)),
            "candidates_evaluated": int(min(len(candidates), int(max_phase2_candidates))),
            "top_combos": int(len(ranked)),
        }
        _write_json(run_dir / "manifest.json", manifest)
        _write_json(run_dir / "metrics.json", phase_metrics)
        _save_run_state(2)
        logger.info(f"Phase 2 done: {len(ranked)} combos ranked")
    else:
        logger.info("Skipping Phase 2 (--skip-to)")

    # ===== PHASE 3: OPTUNA OPTIMIZATION =====
    if skip_to <= 3:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3: OPTUNA PARAMETER OPTIMIZATION")
        logger.info("=" * 70)

        from ml.combo_builder import load_combos
        from ml.parameter_optimizer import optimize

        p2_path = run_dir / "phase2_combos.json"
        combos = load_combos(p2_path)

        # Take top N for optimization
        to_optimize = combos[:top_optimize]
        optimized_results = []

        for i, combo_candidate in enumerate(to_optimize):
            label = f"{combo_candidate.primary}+{'+'.join(combo_candidate.confirmations)}"
            logger.info(f"  [{i+1}/{len(to_optimize)}] Optimizing {label}...")

            # Build combo dict for optimizer
            combo_dict = {
                "signal_trigger": combo_candidate.primary,
                "extra_triggers": list(combo_candidate.confirmations),
                "signal_period": combo_candidate.primary_period,
                "extra_periods": list(combo_candidate.confirm_periods),
                "regime_target": combo_candidate.regime,
                "confirm_window": 3,
                "hard_stop_loss_atr": 2.5,
                "tp_atr_mult": 4.0,
                "trailing_activation_atr": 2.5,
                "trailing_step_atr": 0.5,
                "signal_fast_period": combo_candidate.primary_period,
                "signal_slow_period": combo_candidate.primary_period * 3,
                "signal_mult": 3.0,
                "max_bars": 30,
                "cooldown_bars": 3,
            }

            # Write temp strategy file for optimizer
            temp_path = run_dir / f"_temp_combo_{i}.json"
            with open(temp_path, "w") as f:
                json.dump({"strategy_type": "indicator_combo", "combo": combo_dict}, f)

            try:
                best_combo = optimize(
                    input_path=temp_path,
                    symbol=symbol,
                    n_trials=n_trials,
                    n_windows=4,
                    df_override=df_dev,
                )
                optimized_results.append({
                    "rank": i + 1,
                    "label": label,
                    "combo": best_combo,
                    "original_score": combo_candidate.score,
                })
            except Exception as e:
                logger.error(f"Optimization failed for {label}: {e}")

            # Cleanup temp
            temp_path.unlink(missing_ok=True)

        # Save Phase 3 results
        p3_path = run_dir / "phase3_optimized.json"
        with open(p3_path, "w", encoding="utf-8") as f:
            json.dump({
                "phase": 3,
                "n_trials": n_trials,
                "optimized": optimized_results,
            }, f, indent=2, ensure_ascii=False)

        pipeline_result["phase3"] = {
            "optimized_count": len(optimized_results),
        }
        manifest["phase_outputs"]["phase3"] = "phase3_optimized.json"
        phase_metrics["phases"]["phase3"] = {
            "optimized_count": int(len(optimized_results)),
        }
        _write_json(run_dir / "manifest.json", manifest)
        _write_json(run_dir / "metrics.json", phase_metrics)
        _save_run_state(3)
        logger.info(f"Phase 3 done: {len(optimized_results)} combos optimized")
    else:
        logger.info("Skipping Phase 3 (--skip-to)")

    # ===== PHASE 4: WALK-FORWARD VALIDATION =====
    if skip_to <= 4:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 4: WALK-FORWARD VALIDATION")
        logger.info("=" * 70)

        from ml.walk_forward_validator import (
            validate_batch,
            save_walkforward,
            ROBUSTNESS_THRESHOLD,
            MIN_TEST_SCORE,
            MIN_STRESS_SCORE,
            MIN_TRADES_PER_WINDOW,
            MIN_VALID_WINDOWS_RATIO,
            MAX_TEST_SCORE_STD,
            MAX_TRADE_COUNT_CV,
        )

        p3_path = run_dir / "phase3_optimized.json"
        with open(p3_path, "r", encoding="utf-8") as f:
            p3_data = json.load(f)

        combos = [entry["combo"] for entry in p3_data.get("optimized", [])]
        wf_dataset = df_holdout if len(df_holdout) >= 500 else df_dev.tail(max(2000, len(df_dev) // 2))
        wf_results = validate_batch(combos, wf_dataset, n_windows=n_wf_windows)
        save_walkforward(wf_results, run_dir)

        promoted = [r for r in wf_results if r.promoted]
        rejected = [r for r in wf_results if not r.promoted]
        reject_hist = Counter()
        for r in rejected:
            for reason in r.reject_reasons:
                reject_hist[reason] += 1

        avg_holdout_test = (
            sum(float(r.avg_test_score) for r in wf_results) / len(wf_results)
            if wf_results
            else 0.0
        )
        gate_thresholds = {
            "robustness_threshold": ROBUSTNESS_THRESHOLD,
            "min_test_score": MIN_TEST_SCORE,
            "min_stress_score": MIN_STRESS_SCORE,
            "min_trades_per_window": MIN_TRADES_PER_WINDOW,
            "min_valid_windows_ratio": MIN_VALID_WINDOWS_RATIO,
            "max_test_score_std": MAX_TEST_SCORE_STD,
            "max_trade_count_cv": MAX_TRADE_COUNT_CV,
        }
        pipeline_result["phase4"] = {
            "validated": len(wf_results),
            "promoted": len(promoted),
            "rejected": len(rejected),
            "avg_holdout_test_score": round(avg_holdout_test, 6),
            "top_reject_reasons": dict(reject_hist.most_common(10)),
            "gate_thresholds": gate_thresholds,
        }

        deploy_gate = {
            "run_id": run_id,
            "go_candidate": len(promoted) > 0,
            "promoted_count": len(promoted),
            "rejected_count": len(rejected),
            "avg_holdout_test_score": round(avg_holdout_test, 6),
            "top_reject_reasons": dict(reject_hist.most_common(10)),
            "gate_thresholds": gate_thresholds,
            "notes": "GO-CANDIDATE requires parity/risk checks before live activation",
        }
        with open(run_dir / "deploy_gate_report.json", "w", encoding="utf-8") as f:
            json.dump(deploy_gate, f, indent=2, ensure_ascii=False)

        # Write best promoted strategy
        if promoted:
            best = promoted[0]
            strategy = {
                "strategy_type": "indicator_combo",
                "combo": best.combo,
                "meta": {
                    "pipeline": "strategy_pipeline_v2",
                    "run_id": run_id,
                    "avg_test_score": best.avg_test_score,
                    "robustness_ratio": best.robustness_ratio,
                    "stress_test_score": best.stress_test_score,
                    "deploy_gate_report": "analysis/pipeline_runs/{}/deploy_gate_report.json".format(run_id),
                },
            }

            # Save as candidate
            candidate_path = ROOT / "analysis" / "strategy_candidate.json"
            with open(candidate_path, "w", encoding="utf-8") as f:
                json.dump(strategy, f, indent=2, ensure_ascii=False)
            logger.info(f"Best strategy saved to {candidate_path}")

            # Also save in run dir
            with open(run_dir / "strategy_final.json", "w", encoding="utf-8") as f:
                json.dump(strategy, f, indent=2, ensure_ascii=False)

            pipeline_result["best_strategy"] = best.combo_label
        else:
            logger.warning("No strategy passed walk-forward validation!")
            pipeline_result["best_strategy"] = None

        manifest["phase_outputs"]["phase4"] = "phase4_walkforward.json"
        manifest["phase_outputs"]["gate_report"] = "deploy_gate_report.json"
        phase_metrics["phases"]["phase4"] = {
            "validated": int(len(wf_results)),
            "promoted": int(len(promoted)),
            "rejected": int(len(rejected)),
            "avg_holdout_test_score": round(avg_holdout_test, 6),
        }
        _write_json(run_dir / "manifest.json", manifest)
        _write_json(run_dir / "metrics.json", phase_metrics)
        _save_run_state(4)
        logger.info(f"Phase 4 done: {len(promoted)} promoted")

    # ===== SUMMARY =====
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info(json.dumps(pipeline_result, indent=2))

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_dir / "manifest.json", manifest)

    # Save pipeline summary
    with open(run_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(pipeline_result, f, indent=2, ensure_ascii=False)

    return pipeline_result


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strategy Pipeline V2 — Systematic strategy discovery"
    )
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument("--trials", type=int, default=200, help="Optuna trials per combo")
    parser.add_argument("--wf-windows", type=int, default=6, help="Walk-forward windows")
    parser.add_argument("--top-combos", type=int, default=20, help="Top combos from Phase 2")
    parser.add_argument("--top-optimize", type=int, default=10, help="Combos to optimize")
    parser.add_argument("--skip-to", type=int, default=1, help="Skip to phase N")
    parser.add_argument("--output", type=str, default=None, help="Run output dir")
    parser.add_argument("--holdout-ratio", type=float, default=0.2, help="Final unseen holdout ratio (0.05-0.40)")
    parser.add_argument("--max-phase2-candidates", type=int, default=700, help="Speed cap for expensive phase2 backtests")
    parser.add_argument("--min-primary-events", type=int, default=300, help="Minimum event count for primary signal in combo generation")
    parser.add_argument("--min-confirm-avg-events", type=int, default=120, help="Minimum average event count across confirmation signals")
    parser.add_argument("--resume-auto", action="store_true", help="Auto-detect latest completed phase files and resume")
    args = parser.parse_args()

    run_dir = Path(args.output) if args.output else None
    run_pipeline(
        symbol=args.symbol,
        n_trials=args.trials,
        n_wf_windows=args.wf_windows,
        top_combos=args.top_combos,
        top_optimize=args.top_optimize,
        skip_to=args.skip_to,
        run_dir=run_dir,
        holdout_ratio=args.holdout_ratio,
        max_phase2_candidates=args.max_phase2_candidates,
        min_primary_events=args.min_primary_events,
        min_confirm_avg_events=args.min_confirm_avg_events,
        resume_auto=args.resume_auto,
    )


if __name__ == "__main__":
    main()
