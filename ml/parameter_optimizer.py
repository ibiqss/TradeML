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

from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from analysis.scoring import score_result as _score_result, FIXED_PARAMS  # noqa: E402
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

PARAM_SEARCH_SPACE = {
    "signal_period": {"type": "int", "low": 5, "high": 30},
    "signal_fast_period": {"type": "int", "low": 3, "high": 18},
    "signal_slow_period": {"type": "int", "low": 15, "high": 70},
    "signal_mult": {"type": "float", "low": 1.0, "high": 5.0, "step": 0.1},
    # SL/TP/Trailing — narrowed to avoid overfitting wide ranges
    "trailing_activation_atr": {"type": "float", "low": 1.0, "high": 2.5, "step": 0.1},
    "trailing_step_atr": {"type": "float", "low": 0.2, "high": 1.0, "step": 0.05},
    "hard_stop_loss_atr": {"type": "float", "low": 1.5, "high": 3.5, "step": 0.1},
    "tp_atr_mult": {"type": "float", "low": 2.0, "high": 6.0, "step": 0.1},
    "max_bars": {"type": "int", "low": 10, "high": 40},
    "cooldown_bars": {"type": "int", "low": 1, "high": 8},
    "confirm_window": {"type": "int", "low": 1, "high": 6},
    # Exit strategies
    "stale_timeout_bars": {"type": "int", "low": 0, "high": 20},
    "stale_min_profit": {"type": "float", "low": 0.001, "high": 0.01, "step": 0.001},
    "partial_close_pct": {
        "type": "float",
        "low": 3.0,
        "high": 12.0,
        "step": 0.5,
    },  # % margin, /100 in live
    "partial_size": {"type": "float", "low": 0.0, "high": 0.7, "step": 0.1},
    "retrace_trigger": {"type": "float", "low": 2.0, "high": 8.0, "step": 0.5},
    "retrace_exit_pct": {"type": "float", "low": 2.0, "high": 8.0, "step": 0.5},
}

# FIXED_PARAMS imported from analysis.scoring — single source of truth

# Extra trigger periods (optimized per-trigger)
EXTRA_PERIOD_RANGE = {"type": "int", "low": 5, "high": 30}

# Entry quality filter search space
FILTER_SEARCH_SPACE = {
    # Toggle filters on/off
    "filter_volume_confirm": {"type": "cat", "choices": [True, False]},
    "filter_volume_min_ratio": {"type": "float", "low": 0.4, "high": 1.2, "step": 0.1},
    "filter_wick_rejection": {"type": "cat", "choices": [True, False]},
    "filter_wick_min_pct": {"type": "float", "low": 0.05, "high": 0.35, "step": 0.05},
    "filter_body_quality": {"type": "cat", "choices": [True, False]},
    "filter_body_min_ratio": {"type": "float", "low": 0.05, "high": 0.30, "step": 0.05},
    "filter_atr_regime": {"type": "cat", "choices": [True, False]},
    "filter_atr_min_ratio": {"type": "float", "low": 0.3, "high": 0.8, "step": 0.1},
    "filter_atr_max_ratio": {"type": "float", "low": 1.5, "high": 3.5, "step": 0.5},
    "filter_rsi_guard": {"type": "cat", "choices": [True, False]},
    "filter_rsi_ob": {"type": "float", "low": 65.0, "high": 85.0, "step": 5.0},
    "filter_rsi_os": {"type": "float", "low": 15.0, "high": 35.0, "step": 5.0},
    # Exit enhancements
    "exit_vol_dryup": {"type": "cat", "choices": [True, False]},
    "exit_vol_dryup_ratio": {"type": "float", "low": 0.2, "high": 0.6, "step": 0.1},
    "exit_mom_fade": {"type": "cat", "choices": [True, False]},
    "exit_mom_fade_threshold": {
        "type": "float",
        "low": 0.001,
        "high": 0.005,
        "step": 0.001,
    },
    "exit_mom_fade_min_bars": {"type": "int", "low": 5, "high": 20},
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
    # Also check recent results
    results_dir = analysis_dir / "discovery_runs" / "results"
    if results_dir.exists():
        result_files = sorted(results_dir.glob("*.json"), reverse=True)
        candidates.extend(result_files[:3])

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
    """Run backtest on a combo — mirrors live bot params exactly."""
    try:
        # Use cached signals when only exit params changed
        signals_dict = _get_cached_signals(df, combo)

        if len(signals_dict) < 5:
            return None

        # Run backtest with combo's own exit params
        bt = OptimizedBacktest(
            initial_capital=10_000,
            risk_per_trade=FIXED_PARAMS["risk_per_trade"],
            leverage=FIXED_PARAMS["leverage"],
            sl_atr_mult=float(combo.get("hard_stop_loss_atr", 2.0)),
            tp_atr_mult=float(combo.get("tp_atr_mult", 4.0)),
            trail_start=float(combo.get("trailing_activation_atr", 2.0)),
            trail_mult_low=float(combo.get("trailing_step_atr", 0.5)),
            trail_mult_mid=float(combo.get("trailing_step_atr", 0.5)),
            trail_mult_high=float(combo.get("trailing_step_atr", 0.5)),
            fee_rate=FIXED_PARAMS["fee_rate"],
            slippage=0.0005,
            slippage_model="fixed",
            dual_hit_policy="conservative",
            spread_bps=1.5,
            funding_rate_per_8h=0.0001,
            fixed_size_mode=True,
            max_bars=int(combo.get("max_bars", 20)),
            stale_timeout_bars=int(combo.get("stale_timeout_bars", 0)),
            stale_min_profit=float(combo.get("stale_min_profit", 0.003)),
            partial_close_pct=float(combo.get("partial_close_pct", 999)),
            partial_size=float(combo.get("partial_size", 0)),
            retrace_trigger=float(combo.get("retrace_trigger", 999)),
            retrace_exit_pct=float(combo.get("retrace_exit_pct", 999)),
            loss_streak_trades=3,  # live parity: 3 losses → 2h pause
            loss_streak_pnl_pct=-22,
            # Entry quality filters
            filter_volume_confirm=bool(combo.get("filter_volume_confirm", False)),
            filter_volume_min_ratio=float(combo.get("filter_volume_min_ratio", 0.8)),
            filter_wick_rejection=bool(combo.get("filter_wick_rejection", False)),
            filter_wick_min_pct=float(combo.get("filter_wick_min_pct", 0.15)),
            filter_body_quality=bool(combo.get("filter_body_quality", False)),
            filter_body_min_ratio=float(combo.get("filter_body_min_ratio", 0.15)),
            filter_body_max_ratio=float(combo.get("filter_body_max_ratio", 0.85)),
            filter_atr_regime=bool(combo.get("filter_atr_regime", False)),
            filter_atr_min_ratio=float(combo.get("filter_atr_min_ratio", 0.5)),
            filter_atr_max_ratio=float(combo.get("filter_atr_max_ratio", 2.5)),
            filter_rsi_guard=bool(combo.get("filter_rsi_guard", False)),
            filter_rsi_ob=float(combo.get("filter_rsi_ob", 75.0)),
            filter_rsi_os=float(combo.get("filter_rsi_os", 25.0)),
            exit_vol_dryup=bool(combo.get("exit_vol_dryup", False)),
            exit_vol_dryup_ratio=float(combo.get("exit_vol_dryup_ratio", 0.4)),
            exit_vol_dryup_lookback=int(combo.get("exit_vol_dryup_lookback", 5)),
            exit_mom_fade=bool(combo.get("exit_mom_fade", False)),
            exit_mom_fade_threshold=float(combo.get("exit_mom_fade_threshold", 0.002)),
            exit_mom_fade_min_bars=int(combo.get("exit_mom_fade_min_bars", 10)),
        )
        bt._external_signals = signals_dict
        result = bt.run(df)

        if isinstance(result, dict) and "error" in result:
            return None
        if result.get("total_trades", 0) < 1:
            return None
        return result

    except Exception as e:
        logger.debug(f"Backtest error: {e}")
        return None


# ============================================================================
# SCORING (same as GA)
# ============================================================================

# SCORING imported from analysis.scoring — single source of truth
# _score_result = scoring.score_result (imported above)


# ============================================================================
# OPTUNA OBJECTIVE
# ============================================================================


class OptunaObjective:
    """Optuna objective that fixes signal combo and optimizes numeric params."""

    def __init__(
        self,
        base_combo: dict,
        df_windows: list[pd.DataFrame],
        leverage: int = 10,
    ):
        self.base_combo = deepcopy(base_combo)
        self.df_windows = df_windows
        self.leverage = leverage
        self.best_score = -999.0
        self.best_combo: Optional[dict] = None
        self.trial_count = 0
        self.save_path: Optional[Path] = None  # Set by optimize() for auto-save
        self._lock = threading.Lock()  # Thread-safety for parallel workers

    def __call__(self, trial: optuna.Trial) -> float:
        self.trial_count += 1

        # Build combo with trial-suggested params (signal combo stays fixed)
        combo = deepcopy(self.base_combo)

        for key, spec in PARAM_SEARCH_SPACE.items():
            if spec["type"] == "int":
                combo[key] = trial.suggest_int(key, spec["low"], spec["high"])
            else:
                combo[key] = trial.suggest_float(
                    key,
                    spec["low"],
                    spec["high"],
                    step=spec.get("step", None),
                )

        # Optimize extra trigger periods individually
        extra_triggers = combo.get("extra_triggers", [])
        if extra_triggers:
            new_periods = []
            for i, trig in enumerate(extra_triggers):
                p = trial.suggest_int(
                    f"extra_period_{i}_{trig}",
                    EXTRA_PERIOD_RANGE["low"],
                    EXTRA_PERIOD_RANGE["high"],
                )
                new_periods.append(p)
            combo["extra_periods"] = new_periods

        # Suggest filter parameters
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

        # K-fold scoring with invalid-window handling.
        # OOS validation is Phase 4's job — keep optimization and validation separate.
        scores = []
        valid_scores = []
        for window_df in self.df_windows:
            result = _run_backtest(window_df, combo, leverage=self.leverage)
            s = _score_result(result, n_bars=len(window_df))
            scores.append(s)
            if s > -999.0:
                valid_scores.append(s)

        # Require at least half windows valid to avoid pathological candidates.
        min_valid = max(2, len(self.df_windows) // 2)
        if len(valid_scores) < min_valid:
            avg_score = -999.0
        else:
            avg_score = sum(valid_scores) / len(valid_scores)

        # Track best (thread-safe)
        with self._lock:
            if avg_score > self.best_score:
                self.best_score = avg_score
                self.best_combo = deepcopy(combo)
                # Get full metrics from first window for logging
                result = _run_backtest(
                    self.df_windows[0], combo, leverage=self.leverage
                )
                if result:
                    logger.info(
                        f"★ Trial {self.trial_count} NEW BEST | Score: {avg_score:.4f} | "
                        f"PnL: +{result.get('total_pnl_pct', 0):.1f}% | "
                        f"Sharpe: {result.get('sharpe_ratio', 0):.2f} | "
                        f"WR: {result.get('win_rate', 0):.1f}% | "
                        f"DD: {result.get('max_drawdown', 0):.1f}%"
                    )
                # Auto-save on every new best
                if self.save_path is not None:
                    self._auto_save(combo, avg_score)

        return avg_score

    def _auto_save(self, combo: dict, score: float) -> None:
        """Auto-save best combo to disk (called within _lock)."""
        try:
            data = {
                "strategy_type": "indicator_combo",
                "combo": combo,
                "meta": {
                    "pipeline": "optuna_optimizer",
                    "auto_saved": True,
                    "best_score": round(score, 6),
                    "trial_count": self.trial_count,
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

    # Split into K-fold windows
    window_size = len(df) // n_windows
    df_windows = [
        df.iloc[i * window_size : (i + 1) * window_size].copy()
        for i in range(n_windows)
    ]
    logger.info(f"K-Fold: {n_windows} windows × {window_size:,} bars")

    # Baseline score (ignore invalid windows to avoid misleading huge negatives)
    baseline_scores = []
    for w in df_windows:
        r = _run_backtest(w, base_combo, leverage=leverage)
        s = _score_result(r, n_bars=len(w))
        if s > -999.0:
            baseline_scores.append(s)

    if baseline_scores:
        baseline_avg = sum(baseline_scores) / len(baseline_scores)
    else:
        baseline_avg = -999.0
    logger.info(
        f"Baseline score: {baseline_avg:.4f} "
        f"(valid_windows={len(baseline_scores)}/{len(df_windows)})"
    )

    # Optuna study — in-memory with warm-start from input combo
    output_path_resolved = output_path or (
        ROOT / "analysis" / f"strategy_optimized_{safe_label}.json"
    )
    objective = OptunaObjective(base_combo, df_windows, leverage=leverage)
    objective.save_path = output_path_resolved  # Enable auto-save
    objective.best_score = baseline_avg  # Only log/save improvements over baseline

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=42,
            n_startup_trials=50,  # was 1 — more random exploration before TPE guidance
            multivariate=True,  # models correlations between params (e.g. SL↔TP)
            n_ei_candidates=48,  # more candidates evaluated per step
        ),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=20),
    )

    # Warm-start: enqueue current combo params as first trial
    seed_params = {}

    # Seed PARAM_SEARCH_SPACE values (clamp to bounds)
    for key, spec in PARAM_SEARCH_SPACE.items():
        if key in base_combo:
            val = base_combo[key]
            if spec["type"] == "int":
                val = max(spec["low"], min(spec["high"], int(val)))
            else:
                val = max(spec["low"], min(spec["high"], float(val)))
                step = spec.get("step")
                if step:
                    val = round(round(val / step) * step, 10)
            seed_params[key] = val

    # Seed FILTER_SEARCH_SPACE values
    for key, spec in FILTER_SEARCH_SPACE.items():
        if key in base_combo:
            val = base_combo[key]
            if spec["type"] == "cat":
                if val in spec["choices"]:
                    seed_params[key] = val
            elif spec["type"] == "int":
                seed_params[key] = max(spec["low"], min(spec["high"], int(val)))
            else:
                val = max(spec["low"], min(spec["high"], float(val)))
                step = spec.get("step")
                if step:
                    val = round(round(val / step) * step, 10)
                seed_params[key] = val

    # Seed extra trigger periods — key MUST match objective format: extra_period_{i}_{trig}
    extra_triggers = base_combo.get("extra_triggers", [])
    extra_periods = base_combo.get("extra_periods", [])
    for i, trig in enumerate(extra_triggers):
        period_val = extra_periods[i] if i < len(extra_periods) else 8
        period_val = max(
            EXTRA_PERIOD_RANGE["low"], min(EXTRA_PERIOD_RANGE["high"], int(period_val))
        )
        seed_params[f"extra_period_{i}_{trig}"] = period_val

    if seed_params:
        study.enqueue_trial(seed_params)
        logger.info(
            f"Warm-start: seeded {len(seed_params)} params (baseline={baseline_avg:.4f})"
        )

    logger.info(
        f"Starting Optuna: {n_trials} trials, {n_jobs} workers, baseline={baseline_avg:.4f}"
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=True)

    # Results
    best_combo = objective.best_combo or base_combo
    improvement = (
        (objective.best_score - baseline_avg) / max(abs(baseline_avg), 0.0001)
    ) * 100

    logger.info("=" * 60)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Baseline Score : {baseline_avg:.4f}")
    logger.info(f"  Optimized Score: {objective.best_score:.4f}")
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
            "pipeline": "optuna_optimizer",
            "label": label,
            "source": str(input_path.name),
            "baseline_score": round(baseline_avg, 6),
            "optimized_score": round(objective.best_score, 6),
            "improvement_pct": round(improvement, 2),
            "n_trials": n_trials,
            "n_windows": n_windows,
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
