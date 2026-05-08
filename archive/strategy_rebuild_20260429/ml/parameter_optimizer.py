# -*- coding: utf-8 -*-
"""
Parameter Optimizer — Optuna-based fine-tuning for GA-discovered strategies.
============================================================================
Phase 2 of the optimization pipeline:
  1. GA (indicator_discoverer.py) → finds best signal combination
  2. THIS FILE → fine-tunes numeric parameters (SL/TP/trailing/period/etc.)

Usage:
    python analysis/parameter_optimizer.py                    # auto-load latest
    python analysis/parameter_optimizer.py --input strategy_candidate.json
    python analysis/parameter_optimizer.py --trials 500 --symbol SOL
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from copy import deepcopy
from pathlib import Path
from typing import Optional

import optuna
import pandas as pd

# Project root setup
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.scoring import (  # noqa: E402
    FIXED_PARAMS,
    run_combo_backtest,
    score_result as _score_result,
)
from ml.indicator_signals import compute_combo_signals  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402
from strategy.active_strategy import load_strategy_payload, strategy_file_candidates  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ParameterOptimizer")

# Suppress optuna noise
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================================
# PARAMETER SEARCH RANGES (wider than GA for fine-tuning)
# ============================================================================

# Phase A: Signal parameters (~6 dimensions, optimized first)
SIGNAL_SEARCH_SPACE = {
    "signal_period": {"type": "int", "low": 5, "high": 30},
    "signal_fast_period": {"type": "int", "low": 3, "high": 18},
    "signal_slow_period": {"type": "int", "low": 15, "high": 70},
    "signal_mult": {"type": "float", "low": 1.0, "high": 5.0, "step": 0.1},
    "confirm_window": {"type": "int", "low": 1, "high": 4},
    "cooldown_bars": {"type": "int", "low": 1, "high": 8},
}

# Phase B: Exit parameters (~10 dimensions, optimized with fixed signal params)
EXIT_SEARCH_SPACE = {
    "hard_stop_loss_atr": {"type": "float", "low": 1.5, "high": 3.5, "step": 0.1},
    "tp_atr_mult": {"type": "float", "low": 2.0, "high": 6.0, "step": 0.1},
    "trailing_activation_atr": {"type": "float", "low": 1.0, "high": 2.5, "step": 0.1},
    "trailing_step_atr": {"type": "float", "low": 0.2, "high": 1.0, "step": 0.05},
    "max_bars": {"type": "int", "low": 10, "high": 40},
    "stale_timeout_bars": {"type": "int", "low": 0, "high": 20},
    "stale_min_profit": {"type": "float", "low": 0.001, "high": 0.01, "step": 0.001},
    "partial_close_pct": {
        "type": "float",
        "low": 3.0,
        "high": 12.0,
        "step": 0.5,
    },
    "partial_size": {"type": "float", "low": 0.0, "high": 0.7, "step": 0.1},
    "retrace_trigger": {"type": "float", "low": 2.0, "high": 8.0, "step": 0.5},
    "retrace_exit_pct": {"type": "float", "low": 2.0, "high": 8.0, "step": 0.5},
}

# Combined (for backward compat — used by single-phase callers)
PARAM_SEARCH_SPACE = {**SIGNAL_SEARCH_SPACE, **EXIT_SEARCH_SPACE}

# FIXED_PARAMS imported from analysis.scoring — single source of truth

# Extra trigger periods (optimized per-trigger)
EXTRA_PERIOD_RANGE = {"type": "int", "low": 5, "high": 30}

# Entry quality filter search space — only high-impact filters
# Low-impact filters (wick_rejection, body_quality, exit_vol_dryup,
# exit_mom_fade) removed to reduce dimensionality and overfitting.
FILTER_SEARCH_SPACE = {
    "filter_volume_confirm": {"type": "cat", "choices": [True, False]},
    "filter_volume_min_ratio": {"type": "float", "low": 0.4, "high": 1.2, "step": 0.1},
    "filter_atr_regime": {"type": "cat", "choices": [True, False]},
    "filter_atr_min_ratio": {"type": "float", "low": 0.3, "high": 0.8, "step": 0.1},
    "filter_atr_max_ratio": {"type": "float", "low": 1.5, "high": 3.5, "step": 0.5},
}


# ============================================================================
# STRATEGY LOADER
# ============================================================================


def _load_strategy(path: Path) -> dict:
    """Load strategy JSON and extract combo dict."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    combo = data.get("combo")
    if combo is None:
        raise ValueError(f"No 'combo' key found in {path}")
    return combo


def _auto_find_strategy() -> Path:
    """Find best available strategy file."""
    analysis_dir = ROOT / "analysis"
    candidates = [analysis_dir / "strategy_candidate.json"]
    candidates.extend(strategy_file_candidates(ROOT, require_active=False))

    for path in candidates:
        if path.exists():
            try:
                data, source_path, _pointer_path = load_strategy_payload(path, ROOT)
                if "combo" in data:
                    return source_path
            except Exception:
                continue

    raise FileNotFoundError("No strategy file found to optimize")


# ============================================================================
# SIGNAL CACHE — avoid recomputing signals when only exit params change
# ============================================================================

# Keys that affect signal generation (if these change → must recompute)
_SIGNAL_AFFECTING_KEYS = frozenset(
    {
        "signal_trigger",
        "signal_period",
        "signal_fast_period",
        "signal_slow_period",
        "signal_mult",
        "extra_triggers",
        "extra_periods",
        "regime_target",
        "confirm_window",
        "cooldown_bars",
    }
)


def _signal_cache_key(combo: dict) -> tuple:
    """Create a hashable key from signal-affecting combo params."""
    parts = []
    for k in sorted(_SIGNAL_AFFECTING_KEYS):
        v = combo.get(k)
        if isinstance(v, list):
            v = tuple(v)
        parts.append((k, v))
    return tuple(parts)


# Module-level signal cache: {(df_id, signal_key): signals_dict}
_signal_cache: dict[tuple, dict] = {}
_MAX_CACHE_SIZE = 200


def _get_cached_signals(
    df: pd.DataFrame,
    combo: dict,
) -> dict:
    """Get signals from cache or compute fresh. ~3-5x speedup when only exit params change."""
    global _signal_cache
    df_id = id(df)  # unique per DataFrame object
    sig_key = _signal_cache_key(combo)
    cache_key = (df_id, sig_key)

    if cache_key in _signal_cache:
        return _signal_cache[cache_key]

    # Build regime series
    regime_series = None
    target_regime = combo.get("regime_target", "any")
    if target_regime != "any":
        detector = RegimeDetector()
        history = detector.detect_history(df, step=4)
        if history:
            regime_series = pd.Series("any", index=df.index, dtype=object)
            for ts, snap in history:
                if ts in regime_series.index:
                    regime_series.loc[ts] = snap.regime
            regime_series = regime_series.replace("any", pd.NA).ffill().fillna("any")

    # Compute signals
    signals = compute_combo_signals(df, combo, regime_series=regime_series)
    signals_dict = {
        ts: sig
        for ts, sig in signals.items()
        if isinstance(sig, str) and sig in ("LONG", "SHORT")
    }

    # Evict oldest if cache too large
    if len(_signal_cache) >= _MAX_CACHE_SIZE:
        oldest_key = next(iter(_signal_cache))
        del _signal_cache[oldest_key]

    _signal_cache[cache_key] = signals_dict
    return signals_dict


# ============================================================================
# BACKTEST RUNNER
# ============================================================================


def _run_backtest(
    df: pd.DataFrame,
    combo: dict,
    leverage: int = FIXED_PARAMS["leverage"],
    risk_per_trade: float = FIXED_PARAMS["risk_per_trade"],
) -> Optional[dict]:
    """Run backtest on a combo using the shared pipeline execution model."""
    try:
        signals_dict = _get_cached_signals(df, combo)
        if len(signals_dict) < 5:
            return None
        result = run_combo_backtest(
            df,
            combo,
            stress=False,
            leverage=leverage,
            risk_per_trade=risk_per_trade,
        )
        if result is None:
            return None
        if int(result.get("total_trades", 0) or 0) < 1:
            return None
        return result

    except Exception as e:
        logger.debug(f"Backtest error: {e}")
        return None


def _build_forward_folds(
    df: pd.DataFrame, n_windows: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Build expanding-train / forward-test folds."""
    segments = max(3, int(n_windows) + 1)
    segment_size = len(df) // segments
    if segment_size < 200:
        return []

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(1, segments):
        train_end = i * segment_size
        test_end = min((i + 1) * segment_size, len(df))
        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()
        if len(train_df) < 500 or len(test_df) < 200:
            continue
        folds.append((train_df, test_df))
    return folds


# ============================================================================
# SCORING (same as GA)
# ============================================================================

# SCORING imported from analysis.scoring — single source of truth
# _score_result = scoring.score_result (imported above)


# ============================================================================
# OPTUNA OBJECTIVE
# ============================================================================


class OptunaObjective:
    """Optuna objective with forward-only fold evaluation."""

    def __init__(
        self,
        base_combo: dict,
        forward_folds: list[tuple[pd.DataFrame, pd.DataFrame]],
        leverage: int = 10,
        phase: str = "all",  # "signal", "exit", or "all"
    ):
        self.base_combo = deepcopy(base_combo)
        self.forward_folds = forward_folds
        self.leverage = leverage
        self.phase = phase
        self.best_score = -999.0
        self.best_combo: Optional[dict] = None
        self.best_meta: dict = {}
        self.trial_count = 0
        self.save_path: Optional[Path] = None
        self._lock = threading.Lock()

    def _evaluate_combo(self, combo: dict) -> tuple[float, dict]:
        fold_scores: list[float] = []
        fold_test_pnls: list[float] = []
        fold_test_sharpes: list[float] = []

        for train_df, test_df in self.forward_folds:
            train_result = _run_backtest(train_df, combo, leverage=self.leverage)
            test_result = _run_backtest(test_df, combo, leverage=self.leverage)
            test_score = _score_result(test_result, n_bars=len(test_df))
            test_pnl = float((test_result or {}).get("total_pnl_pct", 0.0) or 0.0)
            test_sharpe = float((test_result or {}).get("sharpe_ratio", 0.0) or 0.0)

            fold_test_pnls.append(test_pnl)
            fold_test_sharpes.append(test_sharpe)
            # Accept any fold where score is not hard-killed
            if test_score > -999.0:
                fold_scores.append(test_score)

        n_folds = len(self.forward_folds)
        avg_test_pnl = float(sum(fold_test_pnls) / n_folds) if n_folds else 0.0
        avg_test_sharpe = float(sum(fold_test_sharpes) / n_folds) if n_folds else 0.0
        valid_folds = len(fold_scores)
        bad_folds = n_folds - valid_folds

        meta = {
            "valid_folds": valid_folds,
            "bad_folds": bad_folds,
            "avg_test_pnl": round(avg_test_pnl, 4),
            "avg_test_sharpe": round(avg_test_sharpe, 4),
            "fold_scores": [round(float(x), 6) for x in fold_scores],
            "fold_test_pnls": [round(float(x), 4) for x in fold_test_pnls],
            "fold_test_sharpes": [round(float(x), 4) for x in fold_test_sharpes],
            "bad_fold_penalty": 0.0,
            "dispersion_penalty": 0.0,
        }

        # Need at least 1 valid fold and positive average PnL
        if valid_folds == 0 or avg_test_pnl <= 0:
            return -999.0, meta

        base_score = sum(fold_scores) / valid_folds
        bad_fold_penalty = (bad_folds / max(n_folds, 1)) * 0.15
        pnl_std = (
            float(pd.Series(fold_test_pnls).std() or 0.0)
            if len(fold_test_pnls) > 1
            else 0.0
        )
        dispersion_penalty = min(pnl_std / 50.0, 0.10)
        avg_score = max(base_score - bad_fold_penalty - dispersion_penalty, -998.0)
        meta["bad_fold_penalty"] = round(float(bad_fold_penalty), 6)
        meta["dispersion_penalty"] = round(float(dispersion_penalty), 6)
        return avg_score, meta

    def __call__(self, trial: optuna.Trial) -> float:
        self.trial_count += 1
        combo = deepcopy(self.base_combo)

        # Select search space based on phase
        if self.phase == "signal":
            param_space = SIGNAL_SEARCH_SPACE
        elif self.phase == "exit":
            param_space = EXIT_SEARCH_SPACE
        else:
            param_space = PARAM_SEARCH_SPACE

        for key, spec in param_space.items():
            if spec["type"] == "int":
                combo[key] = trial.suggest_int(key, spec["low"], spec["high"])
            else:
                combo[key] = trial.suggest_float(
                    key,
                    spec["low"],
                    spec["high"],
                    step=spec.get("step", None),
                )

        # Extra trigger periods only in signal phase or all
        extra_triggers = combo.get("extra_triggers", [])
        if extra_triggers and self.phase in ("signal", "all"):
            new_periods = []
            for i, trig in enumerate(extra_triggers):
                p = trial.suggest_int(
                    f"extra_period_{i}_{trig}",
                    EXTRA_PERIOD_RANGE["low"],
                    EXTRA_PERIOD_RANGE["high"],
                )
                new_periods.append(p)
            combo["extra_periods"] = new_periods

        # Filters only in exit phase or all
        if self.phase in ("exit", "all"):
            for key, spec in FILTER_SEARCH_SPACE.items():
                if spec["type"] == "cat":
                    combo[key] = trial.suggest_categorical(key, spec["choices"])
                elif spec["type"] == "int":
                    combo[key] = trial.suggest_int(key, spec["low"], spec["high"])
                else:
                    combo[key] = trial.suggest_float(
                        key,
                        spec["low"],
                        spec["high"],
                        step=spec.get("step", None),
                    )

        avg_score, meta = self._evaluate_combo(combo)

        with self._lock:
            if avg_score > self.best_score:
                self.best_score = avg_score
                self.best_combo = deepcopy(combo)
                self.best_meta = dict(meta)
                logger.info(
                    f"★ Trial {self.trial_count} NEW BEST | Score: {avg_score:.4f} | "
                    f"Avg test pnl: {meta.get('avg_test_pnl', 0):+.2f}% | "
                    f"Avg test sharpe: {meta.get('avg_test_sharpe', 0):.2f} | "
                    f"Valid folds: {meta.get('valid_folds', 0)}/{len(self.forward_folds)}"
                )
                if self.save_path is not None:
                    self._auto_save(combo, avg_score, meta)

        return avg_score

    def _auto_save(self, combo: dict, score: float, meta: dict) -> None:
        try:
            data = {
                "strategy_type": "indicator_combo",
                "combo": combo,
                "meta": {
                    "pipeline": "optuna_optimizer",
                    "auto_saved": True,
                    "best_score": round(score, 6),
                    "trial_count": self.trial_count,
                    "optimizer_objective_breakdown": meta,
                },
            }
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Auto-save failed: {e}")


# ============================================================================
# MAIN
# ============================================================================


def optimize(
    input_path: Optional[Path] = None,
    symbol: str = "SOL",
    n_trials: int = 200,
    n_windows: int = 4,
    leverage: int = 10,
    n_jobs: int = 1,
    output_path: Optional[Path] = None,
    df_override: Optional[pd.DataFrame] = None,
    return_report: bool = False,
    two_phase: bool = True,
) -> dict:
    """Run Optuna optimization on a strategy.

    Args:
        input_path: Path to strategy JSON (auto-detected if None).
        symbol: Trading symbol.
        n_trials: Number of Optuna trials.
        n_windows: K-fold windows for robustness.
        leverage: Trading leverage.
        output_path: Save path (auto-generated from combo label if None).

    Returns:
        Optimized combo dict.
    """
    # Load strategy
    if input_path is None:
        input_path = _auto_find_strategy()
    base_combo = _load_strategy(input_path)

    trigger = base_combo.get("signal_trigger", "?")
    extra = base_combo.get("extra_triggers", [])
    label = f"{trigger}+{'+'.join(str(t) for t in extra)}" if extra else trigger
    safe_label = label.replace("+", "_")
    logger.info(f"Optimizing: {base_combo.get('regime_target', 'any').upper()}:{label}")
    logger.info(f"Source: {input_path.name}")

    # Load data (or use caller-provided train/validation split)
    if df_override is not None:
        df = df_override.copy()
        df = df.sort_index()
        logger.info(f"Loaded {len(df):,} bars from df_override")
    else:
        data_path = ROOT / "data" / "historical" / f"{symbol}USDT_15m.csv"
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        df = pd.read_csv(data_path, parse_dates=["timestamp"])
        df.set_index("timestamp", inplace=True)
        df = df.sort_index()
        logger.info(f"Loaded {len(df):,} bars from {data_path.name}")

    forward_folds = _build_forward_folds(df, n_windows)
    if not forward_folds:
        raise ValueError("Not enough data to build forward optimization folds")
    logger.info(
        f"Forward folds: {len(forward_folds)} | "
        f"first_train={len(forward_folds[0][0]):,} bars | first_test={len(forward_folds[0][1]):,} bars"
    )

    baseline_objective = OptunaObjective(base_combo, forward_folds, leverage=leverage)
    baseline_avg, baseline_meta = baseline_objective._evaluate_combo(base_combo)
    logger.info(
        f"Baseline score: {baseline_avg:.4f} "
        f"(valid_folds={baseline_meta.get('valid_folds', 0)}/{len(forward_folds)})"
    )

    # Optuna study — in-memory with warm-start from input combo
    output_path_resolved = output_path or (
        ROOT / "analysis" / f"strategy_optimized_{safe_label}.json"
    )

    def _build_seed_params(combo: dict, search_space: dict, include_filters: bool = False, include_extra_periods: bool = False) -> dict:
        """Build seed params for warm-starting Optuna from a combo dict."""
        seed = {}
        for key, spec in search_space.items():
            if key in combo:
                val = combo[key]
                if spec["type"] == "int":
                    val = max(spec["low"], min(spec["high"], int(val)))
                else:
                    val = max(spec["low"], min(spec["high"], float(val)))
                    step = spec.get("step")
                    if step:
                        val = round(round(val / step) * step, 10)
                seed[key] = val
        if include_filters:
            for key, spec in FILTER_SEARCH_SPACE.items():
                if key in combo:
                    val = combo[key]
                    if spec["type"] == "cat":
                        if val in spec["choices"]:
                            seed[key] = val
                    elif spec["type"] == "int":
                        seed[key] = max(spec["low"], min(spec["high"], int(val)))
                    else:
                        val = max(spec["low"], min(spec["high"], float(val)))
                        step = spec.get("step")
                        if step:
                            val = round(round(val / step) * step, 10)
                        seed[key] = val
        if include_extra_periods:
            et = combo.get("extra_triggers", [])
            ep = combo.get("extra_periods", [])
            for i, trig in enumerate(et):
                pv = ep[i] if i < len(ep) else 8
                pv = max(EXTRA_PERIOD_RANGE["low"], min(EXTRA_PERIOD_RANGE["high"], int(pv)))
                seed[f"extra_period_{i}_{trig}"] = pv
        return seed

    def _run_study(combo: dict, phase: str, trials: int) -> tuple[dict, float]:
        """Run one Optuna study for a given phase."""
        obj = OptunaObjective(combo, forward_folds, leverage=leverage, phase=phase)
        obj.save_path = output_path_resolved
        phase_baseline, _ = obj._evaluate_combo(combo)
        obj.best_score = phase_baseline
        obj.best_combo = deepcopy(combo) if phase_baseline > -999.0 else None

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=42,
                n_startup_trials=min(30, trials // 4),
                multivariate=True,
                n_ei_candidates=48,
            ),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=15),
        )

        if phase == "signal":
            seed = _build_seed_params(combo, SIGNAL_SEARCH_SPACE, include_extra_periods=True)
        elif phase == "exit":
            seed = _build_seed_params(combo, EXIT_SEARCH_SPACE, include_filters=True)
        else:
            seed = _build_seed_params(combo, PARAM_SEARCH_SPACE, include_filters=True, include_extra_periods=True)

        if seed:
            study.enqueue_trial(seed)

        logger.info(f"  Phase '{phase}': {trials} trials, {len(seed)} seed params, baseline={phase_baseline:.4f}")
        study.optimize(obj, n_trials=trials, n_jobs=n_jobs, show_progress_bar=True)
        return obj.best_combo or combo, obj.best_score

    if two_phase:
        # Phase A: Optimize signal params (~6 dims, n_trials // 2)
        signal_trials = max(30, n_trials // 2)
        exit_trials = n_trials - signal_trials
        logger.info(f"Two-phase optimization: signal={signal_trials} trials, exit={exit_trials} trials")

        logger.info("── Phase A: Signal Parameters ──")
        phase_a_combo, phase_a_score = _run_study(base_combo, "signal", signal_trials)

        # Phase B: Optimize exit params (~10 dims) with fixed signal params
        logger.info("── Phase B: Exit Parameters ──")
        best_combo, final_score = _run_study(phase_a_combo, "exit", exit_trials)
    else:
        # Single-phase (backward compat)
        best_combo, final_score = _run_study(base_combo, "all", n_trials)

    improvement = (
        (final_score - baseline_avg) / max(abs(baseline_avg), 0.0001)
    ) * 100

    logger.info("=" * 60)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Baseline Score : {baseline_avg:.4f}")
    logger.info(f"  Optimized Score: {final_score:.4f}")
    logger.info(f"  Improvement    : {improvement:+.1f}%")
    logger.info(f"  Trials         : {n_trials}")

    # Log optimized params vs baseline
    logger.info("  Parameter changes:")
    for key in PARAM_SEARCH_SPACE:
        old = base_combo.get(key, "?")
        new = best_combo.get(key, "?")
        if old != new:
            logger.info(f"    {key}: {old} → {new}")

    # Save optimized strategy — each combo gets its own file
    result_data = {
        "strategy_type": "indicator_combo",
        "combo": best_combo,
        "meta": {
            "pipeline": "optuna_optimizer_v3",
            "label": label,
            "source": str(input_path.name),
            "baseline_score": round(baseline_avg, 6),
            "optimized_score": round(final_score, 6),
            "improvement_pct": round(improvement, 2),
            "n_trials": n_trials,
            "n_windows": n_windows,
            "two_phase": two_phase,
        },
    }

    # Save to specific path or auto-generate per-combo filename
    if output_path is None:
        output_path = ROOT / "analysis" / f"strategy_optimized_{safe_label}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    # Also update the "latest" file for convenience
    latest_path = ROOT / "analysis" / "strategy_optimized.json"
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    logger.info(f"  Saved to: {output_path}")
    if return_report:
        return result_data
    return best_combo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna Parameter Optimizer for GA-discovered strategies"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to strategy JSON (auto-detected if omitted)",
    )
    parser.add_argument("--symbol", type=str, default="SOL", help="Trading symbol")
    parser.add_argument(
        "--trials", type=int, default=200, help="Number of Optuna trials"
    )
    parser.add_argument("--windows", type=int, default=4, help="K-fold windows")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel workers (n_jobs)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for optimized strategy JSON",
    )
    args = parser.parse_args()

    input_path = Path(args.input) if args.input else None
    output_path = Path(args.output) if args.output else None
    optimize(
        input_path=input_path,
        symbol=args.symbol,
        n_trials=args.trials,
        n_windows=args.windows,
        leverage=args.leverage,
        n_jobs=args.workers,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
