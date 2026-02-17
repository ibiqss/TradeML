# -*- coding: utf-8 -*-
import sys, io, os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
"""
Fast CMA-ES Optimizer — Precomputed Data + Fitness Cache
=========================================================
Simple & fast:
  1. Single CMA-ES instance (no islands, no migration complexity)
  2. Precomputed indicators saved as Parquet (~3x speed)
  3. Fitness cache: avoids redundant backtests
  4. Baseline protection: only saves results better than previous best
"""

import json
import os
import time
import random
import logging
from pathlib import Path
from typing import Optional
from multiprocessing import Pool, cpu_count
from functools import partial

import numpy as np
import pandas as pd
import cma

# Logging setup
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("analysis/optimizer.log", mode="a", encoding="utf-8"),
    ],
)

# Add analysis/ to path for importing optimized_backtest
sys.path.insert(0, str(Path(__file__).parent))

# Module-level ML signals (loaded once, shared across workers)
_ML_SIGNALS = None  # dict | None — loaded once, shared across workers
_STRATEGY_RULES = None  # dict | None — loaded from strategy_rules.json


def _init_worker(signals_dict, strategy_rules_dict):
    """Initialize worker process with shared ML signals or strategy rules."""
    global _ML_SIGNALS, _STRATEGY_RULES
    _ML_SIGNALS = signals_dict
    _STRATEGY_RULES = strategy_rules_dict


def load_ml_signals(path: str):
    """Load ML signals CSV into module-level dict."""
    global _ML_SIGNALS
    sig_df = pd.read_csv(path)
    sig_df["timestamp"] = pd.to_datetime(sig_df["timestamp"])
    _ML_SIGNALS = {}
    for _, row in sig_df.iterrows():
        side = "LONG" if row["signal"] == 1 else "SHORT"
        _ML_SIGNALS[row["timestamp"]] = side
    return len(_ML_SIGNALS)


# =============================================================================
# SEARCH SPACE — Original TradingLab Strategy (T3 + WAE + EMA)
# =============================================================================
SEARCH_SPACE = {
    # (min, max, type)
    # --- INDICATOR PARAMETERS (6) ---
    "ema_period":        (100, 300, "int"),      # Trend EMA (original: 200)
    "t3_period":         (5, 15, "int"),         # T3 smoothing (original: 8)
    "t3_vfactor":        (0.5, 0.9, "float"),    # T3 volume factor (original: 0.7)
    "wae_fast":          (10, 30, "int"),         # WAE fast EMA (original: 20)
    "wae_slow":          (30, 60, "int"),         # WAE slow EMA (original: 40)
    "wae_strength_mult": (0.5, 2.0, "float"),    # WAE explosion threshold
    # --- SL/TP (2) ---
    "sl_atr_mult":       (1.5, 4.5, "float"),    # Stop loss distance
    "tp_atr_mult":       (1.4, 3.5, "float"),    # Take profit distance
    # --- POSITION MANAGEMENT (5) ---
    "partial_close_pct": (3.0, 12.0, "float"),   # Leveraged trigger for partial
    "max_bars":          (12, 48, "int"),         # Max trade duration
    "stale_timeout_bars":(6, 24, "int"),          # Kill stale trades
    "early_bars":        (0, 8, "int"),           # Early exit window
    "early_pnl_threshold":(-10.0, -1.0, "float"),# Early exit PnL threshold
    "partial_size":      (0.3, 0.7, "float"),     # Partial close size ratio
    "breakeven_trigger": (1.5, 5.0, "float"),     # % profit to move SL to entry
    "stale_min_profit":  (0.005, 0.03, "float"),  # Min profit for stale exit
}

# Fixed params — execution model, not strategy
FIXED_PARAMS = {
    "risk_per_trade": 0.05,
    "wae_bb_period": 20,
    "wae_bb_mult": 2.0,
    "dual_hit_policy": "conservative",
    "slippage_model": "dynamic",
    "spread_bps": 1.5,
    "entry_latency_bars": 0,
    "funding_rate_per_8h": 0.0001,
    "min_notional": 5.0,
    "size_step": 0.001,
    "reject_on_min_notional": False,
    "tp_fill_mode": "touch",
    "tp_fill_buffer_bps": 0.0,
}

PARAM_KEYS = list(SEARCH_SPACE.keys())
N_PARAMS = len(PARAM_KEYS)


# =============================================================================
# PARAMETER SPACE NORMALIZER
# =============================================================================
class ParamNormalizer:
    """Map between dict params and [0,1] vectors for CMA-ES."""

    def __init__(self):
        self.bounds_lo = np.array(
            [SEARCH_SPACE[k][0] for k in PARAM_KEYS], dtype=np.float64
        )
        self.bounds_hi = np.array(
            [SEARCH_SPACE[k][1] for k in PARAM_KEYS], dtype=np.float64
        )
        self.types = [SEARCH_SPACE[k][2] for k in PARAM_KEYS]
        self.ranges = self.bounds_hi - self.bounds_lo
        self.ranges = np.where(self.ranges < 1e-9, 1.0, self.ranges)

    def to_vector(self, params: dict) -> np.ndarray:
        """Dict -> [0,1] normalized vector."""
        raw = np.array(
            [params.get(k, SEARCH_SPACE[k][0]) for k in PARAM_KEYS], dtype=np.float64
        )
        return np.clip((raw - self.bounds_lo) / self.ranges, 0, 1)

    def to_params(self, vec: np.ndarray) -> dict:
        """[0,1] normalized vector -> dict with proper types."""
        vec = np.clip(vec, 0, 1)
        raw = self.bounds_lo + vec * self.ranges
        result = {}
        for i, key in enumerate(PARAM_KEYS):
            if self.types[i] == "int":
                result[key] = int(round(raw[i]))
            else:
                result[key] = round(float(raw[i]), 4)
        return result


# =============================================================================
# FITNESS CACHE
# =============================================================================
class FitnessCache:
    """Cache fitness evaluations using parameter hashing."""

    def __init__(self, tolerance: float = 0.005):
        self._exact: dict[str, tuple] = {}
        self._hits = 0
        self._misses = 0
        self._tolerance = tolerance

    def _hash_params(self, params: dict) -> str:
        rounded = {
            k: round(v / self._tolerance) * self._tolerance
            for k, v in sorted(params.items())
        }
        return json.dumps(rounded, sort_keys=True)

    def get(self, params: dict) -> Optional[tuple]:
        key = self._hash_params(params)
        if key in self._exact:
            self._hits += 1
            return self._exact[key]
        self._misses += 1
        return None

    def put(self, params: dict, score: float, metrics: dict):
        key = self._hash_params(params)
        self._exact[key] = (score, metrics)

    @property
    def size(self) -> int:
        return len(self._exact)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0


# =============================================================================
# FITNESS EVALUATION (top-level for multiprocessing)
# =============================================================================
def _prepare_run_params(params: dict) -> dict:
    """Merge FIXED_PARAMS + optimized params."""
    run_params = FIXED_PARAMS.copy()
    run_params.update(params)
    run_params["fixed_size_mode"] = True
    return run_params


def _run_single_backtest(run_params: dict, df):
    """Run a single backtest and return normalized metrics dictionary."""
    from optimized_backtest import OptimizedBacktest

    total_days = (df.index.max() - df.index.min()).days

    # Separate indicator threshold params from backtest params
    backtest_params = {}
    threshold_overrides = {}
    for k, v in run_params.items():
        if k.endswith("_thresh") or k == "min_rules_match":
            threshold_overrides[k] = v
        else:
            backtest_params[k] = v

    bt = OptimizedBacktest(**backtest_params)
    if _STRATEGY_RULES is not None:
        bt._strategy_rules = _STRATEGY_RULES
        bt._rule_param_overrides = threshold_overrides if threshold_overrides else None
    elif _ML_SIGNALS is not None:
        bt._external_signals = _ML_SIGNALS
    res = bt.run(df)

    if "error" in res:
        return {
            "total_pnl_pct": 0.0,
            "win_rate": 0.0,
            "max_drawdown": 0.0,
            "total_trades": 0,
            "sharpe_ratio": 0.0,
            "profit_factor": 0.0,
            "trades_per_day": 0.0,
            "tp_hit_rate": 0.0,
            "early_exit_ratio": 1.0,
            "stale_exit_ratio": 0.0,
            "avg_holding_bars": 0.0,
        }

    trades_per_day = res["total_trades"] / max(total_days, 1)
    return {
        "total_pnl_pct": res["total_pnl_pct"],
        "win_rate": res["win_rate"],
        "max_drawdown": res["max_drawdown"],
        "total_trades": res["total_trades"],
        "sharpe_ratio": res.get("sharpe_ratio", 0),
        "profit_factor": res.get("profit_factor", 0),
        "trades_per_day": round(trades_per_day, 2),
        "tp_hit_rate": res.get("tp_hit_rate", 0.0),
        "early_exit_ratio": res.get("early_exit_ratio", 0.0),
        "stale_exit_ratio": res.get("stale_exit_ratio", 0.0),
        "avg_holding_bars": res.get("avg_holding_bars", 0.0),
    }


def _build_stress_params(run_params: dict) -> dict:
    """Build stress scenario params for robustness testing."""
    stress = dict(run_params)
    stress["slippage"] = min(float(stress.get("slippage", 0.0005)) * 2.0, 0.005)
    stress["fee_rate"] = float(stress.get("fee_rate", 0.001)) * 1.5
    if "maker_fee_rate" in stress:
        stress["maker_fee_rate"] = float(stress["maker_fee_rate"]) * 1.5
    if "taker_fee_rate" in stress:
        stress["taker_fee_rate"] = float(stress["taker_fee_rate"]) * 1.5
    stress["spread_bps"] = float(stress.get("spread_bps", 1.5)) * 1.5
    stress["entry_latency_bars"] = max(1, int(stress.get("entry_latency_bars", 0)))
    stress["tp_fill_mode"] = "through"
    stress["tp_fill_buffer_bps"] = max(
        2.0, float(stress.get("tp_fill_buffer_bps", 0.0)) * 2.0
    )
    return stress


def _consistency_factor(consistency: float) -> float:
    """Keep consistency penalty meaningful without flattening score to zero."""
    consistency = float(np.clip(consistency, 0.0, 1.0))
    return 0.75 + 0.25 * consistency


def _quality_factor(avg_pf, avg_tp_hit, avg_early_ratio) -> float:
    """Quality factor from trade outcome mix."""
    pf_factor = np.clip(float(avg_pf) / 1.1, 0.75, 1.12)
    tp_factor = np.clip(0.88 + (float(avg_tp_hit) * 0.5), 0.82, 1.15)
    early_factor = np.clip(1.0 - (float(avg_early_ratio) * 0.3), 0.82, 1.0)
    return float(np.clip(pf_factor * tp_factor * early_factor, 0.75, 1.18))


def _apply_factor(score: float, factor: float) -> float:
    """Apply multiplier with sign awareness.

    Positive score: factor<1 penalizes.
    Negative score: factor<1 also penalizes (more negative).
    """
    factor = float(np.clip(factor, 0.5, 2.0))
    if score >= 0:
        return score * factor
    return score / factor


def _idealize_params(run_params: dict) -> dict:
    """Idealized execution assumptions for raw-edge screening."""
    ideal = dict(run_params)
    ideal["slippage"] = 0.0
    ideal["fee_rate"] = 0.0
    ideal["maker_fee_rate"] = 0.0
    ideal["taker_fee_rate"] = 0.0
    ideal["spread_bps"] = 0.0
    ideal["funding_rate_per_8h"] = 0.0
    ideal["entry_latency_bars"] = 0
    ideal["tp_fill_mode"] = "touch"
    ideal["tp_fill_buffer_bps"] = 0.0
    return ideal


def _robustness_factor(base_pnl, base_dd, stress_pnl, stress_dd) -> float:
    """Robustness factor that also behaves well in loss-heavy regimes."""
    if base_pnl > 0:
        pnl_retention = stress_pnl / max(base_pnl, 1e-9)
    elif base_pnl < 0:
        # If both are losses, punish larger stress loss, reward smaller stress loss.
        pnl_retention = abs(base_pnl) / max(abs(stress_pnl), 1e-9)
    else:
        pnl_retention = 1.0 if abs(stress_pnl) < 1.0 else 1.0 / (1.0 + abs(stress_pnl))

    if base_dd > 0:
        dd_retention = base_dd / max(stress_dd, 1e-9)
    else:
        dd_retention = 1.0 if stress_dd <= 0 else 1.0 / (1.0 + stress_dd)

    robustness = np.clip(pnl_retention, 0.7, 1.15) * np.clip(dd_retention, 0.7, 1.15)
    return float(np.clip(robustness, 0.75, 1.1))


def _rr_factor(sl_atr, tp_atr) -> float:
    """Soft penalty for poor reward/risk ratio instead of hard clipping params."""
    sl = max(float(sl_atr), 1e-9)
    rr = float(tp_atr) / sl
    if rr >= 1.2:
        return 1.0
    if rr >= 1.0:
        return 0.92
    if rr >= 0.8:
        return 0.82
    return 0.72


def evaluate_fitness(
    params, df_path, train_split=0.7, rolling_wf=True, stage="realistic"
):
    """Run backtest with rolling walk-forward and return (score, metrics_dict, params).

    Rolling WF: 60-day train windows, 30-day test, slide by 30 days.
    Final score = average OOS score across all windows.
    Fallback to simple split if data too short for rolling.
    """
    try:
        from optimized_backtest import OptimizedBacktest

        if df_path.endswith(".parquet"):
            df = pd.read_parquet(df_path)
        else:
            df = pd.read_csv(df_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)

        run_params = _prepare_run_params(params)
        stage = str(stage).lower()
        if stage not in {"realistic", "ideal", "both"}:
            stage = "realistic"

        if stage == "ideal":
            primary_params = _idealize_params(run_params)
            use_stress = False
            track_ideal = False
        elif stage == "both":
            primary_params = run_params
            use_stress = True
            track_ideal = True
        else:
            primary_params = run_params
            use_stress = True
            track_ideal = False

        min_active_trades = 10
        total_days = (df.index.max() - df.index.min()).days

        # Rolling walk-forward: train 60 days, test 30 days, slide by 30
        TRAIN_DAYS = 60
        TEST_DAYS = 30
        BARS_PER_DAY = 96  # 15m candles

        train_bars = TRAIN_DAYS * BARS_PER_DAY
        test_bars = TEST_DAYS * BARS_PER_DAY
        window_size = train_bars + test_bars

        if rolling_wf and 0 < train_split < 1.0 and len(df) >= window_size + test_bars:
            # === ROLLING WALK-FORWARD ===
            oos_results = []
            stress_results = []
            ideal_results = []
            start = 0

            while start + window_size <= len(df):
                # Train on [start : start+train_bars], test on [start+train_bars : start+window_size]
                test_start = start + train_bars
                test_end = min(start + window_size, len(df))
                test_df = df.iloc[test_start:test_end]

                result = _run_single_backtest(primary_params, test_df)
                if result:
                    oos_results.append(result)

                    if use_stress:
                        stress_result = _run_single_backtest(
                            _build_stress_params(primary_params), test_df
                        )
                        if stress_result:
                            stress_results.append(stress_result)

                    if track_ideal:
                        ideal_result = _run_single_backtest(
                            _idealize_params(run_params), test_df
                        )
                        if ideal_result:
                            ideal_results.append(ideal_result)

                start += test_bars  # Slide by test period

            if not oos_results:
                return -9999, None, params

            # Aggregate OOS metrics
            total_trades = sum(r["total_trades"] for r in oos_results)
            if total_trades <= 0:
                return -9999, None, params

            avg_pnl = np.mean([r["total_pnl_pct"] for r in oos_results])
            max_dd = max(r["max_drawdown"] for r in oos_results)
            avg_wr = np.mean([r["win_rate"] for r in oos_results])
            avg_pf = np.mean([r["profit_factor"] for r in oos_results])
            avg_sharpe = np.mean([r["sharpe_ratio"] for r in oos_results])
            avg_tpd = np.mean([r["trades_per_day"] for r in oos_results])
            avg_tp_hit = np.mean([r.get("tp_hit_rate", 0.0) for r in oos_results])
            avg_early_ratio = np.mean(
                [r.get("early_exit_ratio", 0.0) for r in oos_results]
            )
            avg_hold_bars = np.mean(
                [r.get("avg_holding_bars", 0.0) for r in oos_results]
            )

            # Consistency bonus: how many windows were profitable?
            profitable_windows = sum(1 for r in oos_results if r["total_pnl_pct"] > 0)
            consistency = profitable_windows / len(oos_results)
            active_windows = sum(
                1 for r in oos_results if r["total_trades"] >= min_active_trades
            )
            coverage = active_windows / len(oos_results)
            avg_activity = np.mean(
                [
                    min(r["total_trades"] / max(min_active_trades, 1), 1.0)
                    for r in oos_results
                ]
            )

            # Score based on average OOS performance
            score = (avg_pnl / (max_dd + 1)) * np.log10(max(total_trades, 2))
            consistency_mul = _consistency_factor(consistency)
            score = _apply_factor(score, consistency_mul)

            if stress_results:
                stress_avg_pnl = np.mean([r["total_pnl_pct"] for r in stress_results])
                stress_max_dd = max(r["max_drawdown"] for r in stress_results)
                robustness_mul = _robustness_factor(
                    avg_pnl,
                    max_dd,
                    stress_avg_pnl,
                    stress_max_dd,
                )
                score = _apply_factor(score, robustness_mul)
            else:
                robustness_mul = 1.0

            quality_mul = _quality_factor(avg_pf, avg_tp_hit, avg_early_ratio)
            coverage_mul = 0.75 + (0.25 * coverage)
            activity_mul = 0.75 + (0.25 * avg_activity)
            tpd_mul = 1.0 if avg_tpd >= 1.5 else max(avg_tpd / 1.5, 0.75)
            rr_mul = _rr_factor(
                primary_params.get("sl_atr_mult", 2.0),
                primary_params.get("tp_atr_mult", 2.0),
            )

            score = _apply_factor(score, quality_mul)
            score = _apply_factor(score, coverage_mul)
            score = _apply_factor(score, activity_mul)
            score = _apply_factor(score, tpd_mul)
            score = _apply_factor(score, rr_mul)

            if track_ideal and ideal_results:
                ideal_avg_pnl = np.mean([r["total_pnl_pct"] for r in ideal_results])
                ideal_profitable = sum(
                    1 for r in ideal_results if r["total_pnl_pct"] > 0
                )
                ideal_consistency = ideal_profitable / len(ideal_results)
                if ideal_avg_pnl > 0:
                    ideal_edge_mul = min(1.12, 0.95 + 0.2 * ideal_consistency)
                else:
                    ideal_edge_mul = max(0.88, 0.9 + 0.1 * ideal_consistency)
                score = _apply_factor(score, ideal_edge_mul)
            else:
                ideal_avg_pnl = None
                ideal_consistency = None
                ideal_edge_mul = None

            metrics = {
                "total_pnl_pct": avg_pnl,
                "win_rate": round(avg_wr, 2),
                "max_drawdown": round(max_dd, 2),
                "total_trades": total_trades,
                "sharpe_ratio": round(avg_sharpe, 2),
                "profit_factor": round(avg_pf, 2),
                "trades_per_day": round(avg_tpd, 2),
                "wf_windows": len(oos_results),
                "wf_consistency": round(consistency, 2),
                "wf_consistency_mul": round(consistency_mul, 3),
                "wf_robustness_mul": round(robustness_mul, 3),
                "wf_coverage": round(coverage, 3),
                "wf_coverage_mul": round(coverage_mul, 3),
                "wf_activity_mul": round(activity_mul, 3),
                "wf_tpd_mul": round(tpd_mul, 3),
                "wf_rr_mul": round(rr_mul, 3),
                "wf_quality_mul": round(quality_mul, 3),
                "tp_hit_rate": round(avg_tp_hit, 3),
                "early_exit_ratio": round(avg_early_ratio, 3),
                "avg_holding_bars": round(float(avg_hold_bars), 2),
                "active_windows": int(active_windows),
                "fitness_score": round(float(score), 5),
            }
            if (
                ideal_avg_pnl is not None
                and ideal_consistency is not None
                and ideal_edge_mul is not None
            ):
                metrics["ideal_total_pnl_pct"] = round(float(ideal_avg_pnl), 2)
                metrics["ideal_consistency"] = round(float(ideal_consistency), 3)
                metrics["ideal_edge_mul"] = round(float(ideal_edge_mul), 3)
            if stress_results:
                metrics["stress_total_pnl_pct"] = round(
                    np.mean([r["total_pnl_pct"] for r in stress_results]), 2
                )
                metrics["stress_max_drawdown"] = round(
                    max(r["max_drawdown"] for r in stress_results), 2
                )

            return score, metrics, params

        else:
            # === SIMPLE SPLIT FALLBACK (short data) ===
            if 0 < train_split < 1.0:
                split_idx = int(len(df) * train_split)
                test_df = df.iloc[split_idx:]
                if len(test_df) < 100:
                    test_df = df
            else:
                test_df = df

            result = _run_single_backtest(primary_params, test_df)
            if not result or result["total_trades"] <= 0:
                return -9999, None, params

            stress_result = (
                _run_single_backtest(_build_stress_params(primary_params), test_df)
                if use_stress
                else None
            )

            ideal_result = (
                _run_single_backtest(_idealize_params(run_params), test_df)
                if track_ideal
                else None
            )

            pnl = result["total_pnl_pct"]
            dd = result["max_drawdown"]
            trades = result["total_trades"]

            score = (pnl / (dd + 1)) * np.log10(max(trades, 2))

            coverage = (
                1.0 if trades >= min_active_trades else (trades / min_active_trades)
            )
            coverage_mul = 0.75 + (0.25 * coverage)
            quality_mul = _quality_factor(
                result.get("profit_factor", 0.0),
                result.get("tp_hit_rate", 0.0),
                result.get("early_exit_ratio", 0.0),
            )
            rr_mul = _rr_factor(
                primary_params.get("sl_atr_mult", 2.0),
                primary_params.get("tp_atr_mult", 2.0),
            )
            tpd_mul = (
                1.0
                if result["trades_per_day"] >= 1.5
                else max(result["trades_per_day"] / 1.5, 0.75)
            )

            if stress_result:
                robustness_mul = _robustness_factor(
                    pnl,
                    dd,
                    stress_result["total_pnl_pct"],
                    stress_result["max_drawdown"],
                )
                score = _apply_factor(score, robustness_mul)
                result["stress_total_pnl_pct"] = round(
                    stress_result["total_pnl_pct"], 2
                )
                result["stress_max_drawdown"] = round(stress_result["max_drawdown"], 2)
                result["wf_robustness_mul"] = round(robustness_mul, 3)
            else:
                result["wf_robustness_mul"] = 1.0

            score = _apply_factor(score, coverage_mul)
            score = _apply_factor(score, quality_mul)
            score = _apply_factor(score, tpd_mul)
            score = _apply_factor(score, rr_mul)

            if ideal_result:
                ideal_pnl = ideal_result.get("total_pnl_pct", 0.0)
                ideal_edge_mul = 1.1 if ideal_pnl > 0 else 0.9
                score = _apply_factor(score, ideal_edge_mul)
                result["ideal_total_pnl_pct"] = round(float(ideal_pnl), 2)
                result["ideal_edge_mul"] = round(float(ideal_edge_mul), 3)

            result["wf_coverage"] = round(float(coverage), 3)
            result["wf_coverage_mul"] = round(float(coverage_mul), 3)
            result["wf_quality_mul"] = round(float(quality_mul), 3)
            result["wf_tpd_mul"] = round(float(tpd_mul), 3)
            result["wf_rr_mul"] = round(float(rr_mul), 3)
            result["fitness_score"] = round(float(score), 5)

            return score, result, params

    except Exception as e:
        logger.warning(f"Fitness eval error: {type(e).__name__}: {e}")
        return -9999, None, params


def evaluate_batch(
    param_list, df_path, train_split, n_workers, cache: FitnessCache, stage
):
    """Evaluate a batch of params, using cache where possible."""
    results = [None] * len(param_list)
    to_eval = []  # (original_idx, params)

    for i, params in enumerate(param_list):
        cached = cache.get(params)
        if cached:
            results[i] = (cached[0], cached[1], params)
        else:
            to_eval.append((i, params))

    if to_eval:
        eval_fn = partial(
            evaluate_fitness,
            df_path=df_path,
            train_split=train_split,
            stage=stage,
        )
        with Pool(n_workers, initializer=_init_worker, initargs=(_ML_SIGNALS, _STRATEGY_RULES)) as pool:
            batch_results = pool.map(eval_fn, [p for _, p in to_eval])

        for (orig_idx, params), result in zip(to_eval, batch_results):
            results[orig_idx] = result
            score, metrics, _ = result
            if score > -9999 and metrics:
                cache.put(params, score, metrics)

    return results


# =============================================================================
# FAST CMA-ES OPTIMIZER
# =============================================================================
class FastOptimizer:
    """Single CMA-ES with precomputed data + fitness cache."""

    def __init__(
        self,
        df_path: str,
        population_size: int = 60,
        n_workers: Optional[int] = None,
        refine: bool = False,
        train_split: float = 0.7,
        stage: str = "realistic",
        sigma: Optional[float] = None,
    ):
        self.df_path = df_path
        self.train_split = train_split
        self.n_workers = n_workers or max(cpu_count() - 2, 1)
        self.refine = refine
        self.pop_size = population_size
        self.stage = stage

        self.normalizer = ParamNormalizer()
        self.cache = FitnessCache()

        # === PRE-COMPUTE INDICATORS (once, save as Parquet) ===
        self._precomputed_path = self._precompute_data(df_path, train_split)

        # === CMA-ES SETUP ===
        initial_mean = self._get_initial_mean()
        sigma = sigma if sigma is not None else (0.15 if refine else 0.3)

        self.es = cma.CMAEvolutionStrategy(
            initial_mean.tolist(),
            sigma,
            {
                "popsize": population_size,
                "bounds": [0, 1],
                "maxiter": 0,  # We control iterations
                "verbose": -9,
                "seed": random.randint(1, 99999),
                "CMA_active": True,
                "tolfun": 1e-11,
                "tolx": 1e-12,
            },
        )

        mode_str = "REFINE" if refine else "NORMAL"
        logger.info(
            f"Fast Optimizer | {mode_str} | "
            f"Stage: {self.stage.upper()} | Pop: {population_size} | Workers: {self.n_workers} | Sigma: {sigma}"
        )

    def _precompute_data(self, csv_path: str, train_split: float) -> str:
        """Pre-compute all indicators once and save as Parquet."""
        from optimized_backtest import precompute_indicators

        logger.info("Pre-computing indicators (one-time)...")
        t0 = time.time()

        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)

        df_precomputed = precompute_indicators(df)

        parquet_path = csv_path.replace(".csv", "_precomputed.parquet")
        df_precomputed.to_parquet(parquet_path)

        elapsed = time.time() - t0
        logger.info(
            f"Pre-computed {len(df_precomputed)} rows -> {parquet_path} ({elapsed:.1f}s)"
        )
        return parquet_path

    def _get_initial_mean(self) -> np.ndarray:
        """Get starting point — from seed if refine, random if normal."""
        if self.refine:
            seed = self._load_seed()
            if seed is not None:
                return self.normalizer.to_vector(seed)
        return np.random.uniform(0.2, 0.8, len(PARAM_KEYS))

    def _load_seed(self) -> Optional[dict]:
        """Load params from optimization_results.json."""
        results_path = Path(__file__).parent / "optimization_results.json"
        if not results_path.exists():
            return None
        try:
            with open(results_path) as f:
                data = json.load(f)
            params = data.get("best_params", {})

            if params:
                logger.info(
                    f"Loaded seed: PnL={data.get('metrics', {}).get('total_pnl_pct', '?')}%"
                )
                return params
        except Exception:
            pass
        return None

    def _load_baseline(self) -> tuple[float, Optional[dict], Optional[dict]]:
        """Load AND evaluate previous best to establish baseline score."""
        results_path = Path(__file__).parent / "optimization_results.json"
        if not results_path.exists():
            return -99999.0, None, None

        try:
            with open(results_path) as f:
                data = json.load(f)
            params = data.get("best_params")
            if not params:
                return -99999.0, None, None

            logger.info("Evaluating baseline from optimization_results.json...")
            score, metrics, _ = evaluate_fitness(
                params,
                self._precomputed_path,
                self.train_split,
                stage=self.stage,
            )

            if score > -9999 and metrics:
                self.cache.put(params, score, metrics)
                logger.info(
                    f"Baseline: Score={score:.4f} | PnL={metrics['total_pnl_pct']:+.1f}%"
                )
                return score, metrics, params

        except Exception as e:
            logger.warning(f"Baseline load error: {e}")

        return -99999.0, None, None

    def evolve(self, generations: int = 30, target_bests: int = 0) -> tuple:
        """Run CMA-ES optimization."""
        # Load baseline
        best_score, best_metrics, best_params = self._load_baseline()
        baseline_score = best_score
        new_best_count = 0

        if baseline_score > -9999:
            logger.info(
                f"Baseline: Score={baseline_score:.4f} — new bests must beat this"
            )

        header = (
            f"FAST CMA-ES | Pop: {self.pop_size} | Target: {target_bests} new bests"
        )
        print(f"\n{'=' * 70}")
        print(header)
        print(f"{'=' * 70}")

        max_gens = generations

        for gen in range(max_gens):
            gen_start = time.time()

            # Ask CMA-ES for candidates
            solutions = self.es.ask()
            param_list = [self.normalizer.to_params(np.array(s)) for s in solutions]

            # Evaluate batch
            results = evaluate_batch(
                param_list,
                self._precomputed_path,
                self.train_split,
                self.n_workers,
                self.cache,
                self.stage,
            )

            # Tell CMA-ES (it minimizes, so negate scores)
            fitnesses = []
            for sol, result in zip(solutions, results):
                score = result[0] if result else -9999
                fitnesses.append(-score)
            self.es.tell(solutions, fitnesses)

            # Track best this gen
            gen_scores = [-f for f in fitnesses]
            gen_best_idx = np.argmax(gen_scores)
            gen_best_score = gen_scores[gen_best_idx]
            gen_best_metrics = (
                results[gen_best_idx][1] if results[gen_best_idx] else None
            )

            # Check for new global best
            gen_found_new = False
            if gen_best_score > best_score:
                best_score = gen_best_score
                best_params = results[gen_best_idx][2].copy()
                best_metrics = gen_best_metrics.copy() if gen_best_metrics else None

                if best_score > baseline_score and best_score > 0 and best_metrics:
                    new_best_count += 1
                    gen_found_new = True
                    self._save_results(best_params, best_metrics)

            gen_time = time.time() - gen_start
            marker = (
                f" ** NEW BEST ({new_best_count}/{target_bests}) **"
                if gen_found_new
                else ""
            )

            log_metrics = gen_best_metrics or best_metrics
            if log_metrics:
                log_msg = (
                    f"GEN {gen + 1:>3} | "
                    f"Best: {best_score:>9.4f} | "
                    f"GenBest: {gen_best_score:>9.4f} | "
                    f"PnL: {log_metrics['total_pnl_pct']:>+9.1f}% | "
                    f"WR: {log_metrics['win_rate']:>5.1f}% | "
                    f"DD: {log_metrics['max_drawdown']:>5.1f}% | "
                    f"Trades: {log_metrics['total_trades']:>4} | "
                    f"Cache: {self.cache.hit_rate:.0%} | "
                    f"{gen_time:.0f}s{marker}"
                )
            else:
                log_msg = f"GEN {gen + 1:>3} | No valid results | GenBest: {gen_best_score:>9.4f} | {gen_time:.0f}s"

            print(log_msg)
            logger.info(log_msg)

            # Check target
            if target_bests > 0 and new_best_count >= target_bests:
                print(f"\nHedef {target_bests} new best bulundu! Durduruluyor...")
                break

        return best_params, best_metrics

    def _validate_oos(self, params: dict) -> dict:
        """Run OOS validation on the last 30% of data."""
        if self.train_split <= 0:
            return {}
        try:
            df = pd.read_parquet(self._precomputed_path)
            split_idx = int(len(df) * self.train_split)
            oos_df = df.iloc[split_idx:]
            if len(oos_df) < 100:
                return {}

            run_params = _prepare_run_params(params)
            oos_metrics = _run_single_backtest(run_params, oos_df)
            if not oos_metrics:
                return {}

            stress_metrics = _run_single_backtest(
                _build_stress_params(run_params), oos_df
            )
            if stress_metrics:
                oos_metrics["stress_total_pnl_pct"] = round(
                    stress_metrics["total_pnl_pct"], 2
                )
                oos_metrics["stress_max_drawdown"] = round(
                    stress_metrics["max_drawdown"], 2
                )

            return oos_metrics
        except Exception:
            pass
        return {}

    def _save_results(self, params: dict, metrics: dict):
        """Save best results with OOS validation to optimization_results.json."""
        results_path = Path(__file__).parent / "optimization_results.json"
        try:
            # Run OOS validation
            oos_metrics = self._validate_oos(params)
            if oos_metrics:
                is_pnl = metrics.get("total_pnl_pct", 0)
                oos_pnl = oos_metrics.get("total_pnl_pct", 0)
                oos_ratio = oos_pnl / is_pnl if is_pnl > 0 else 0
                logger.info(
                    f"OOS VALIDATION: IS={is_pnl:+.0f}% | "
                    f"OOS={oos_pnl:+.0f}% | "
                    f"WR={oos_metrics.get('win_rate', 0):.1f}% | "
                    f"Ratio={oos_ratio:.2f}"
                )

            data = {
                "timestamp": pd.Timestamp.now().isoformat(),
                "best_params": params,
                "metrics": metrics,
                "oos_metrics": oos_metrics if oos_metrics else None,
            }
            with open(results_path, "w") as f:
                json.dump(data, f, indent=4)
            logger.info(f"Saved! PnL={metrics.get('total_pnl_pct', 0):.0f}%")
        except Exception as e:
            logger.warning(f"Save error: {e}")


def _load_strategy_rules_cli(path: str):
    """Load strategy rules JSON and override search space. Called from __main__."""
    global _STRATEGY_RULES, SEARCH_SPACE, PARAM_KEYS, N_PARAMS

    with open(path, "r", encoding="utf-8") as f:
        _STRATEGY_RULES = json.load(f)

    # Override search space with ML-discovered param_ranges
    new_space = {}
    for k, v in _STRATEGY_RULES.get("param_ranges", {}).items():
        new_space[k] = (v[0], v[1], v[2])

    SEARCH_SPACE = new_space
    PARAM_KEYS = list(SEARCH_SPACE.keys())
    N_PARAMS = len(PARAM_KEYS)
    print(f"ML strateji yuklendi: {len(_STRATEGY_RULES['long_rules'])} kural | "
          f"Search space: {len(SEARCH_SPACE)} param ({path})")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fast CMA-ES Optimizer")
    parser.add_argument("--pop", type=int, default=60, help="Population size")
    parser.add_argument("--gen", type=int, default=30, help="Max generations")
    parser.add_argument("--workers", type=int, default=None, help="CPU workers")
    parser.add_argument(
        "--refine", action="store_true", help="Start from optimization_results.json"
    )
    parser.add_argument(
        "--target-bests",
        "--target-best",
        dest="target_bests",
        type=int,
        default=0,
        help="Stop early after N new bests (still capped by --gen)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.7,
        help="Train/test split (default: 0.7 = 70%% train, 30%% OOS)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="CMA-ES sigma (default: 0.15 refine, 0.3 normal)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="realistic",
        choices=["realistic", "ideal", "both"],
        help="Scoring stage: realistic, ideal, or both",
    )
    parser.add_argument(
        "--signals",
        type=str,
        default=None,
        help="Path to ML signals CSV (timestamp,signal columns). When set, optimizer tunes trade management around ML signals.",
    )
    parser.add_argument(
        "--strategy-rules",
        type=str,
        default=None,
        help="Path to strategy_rules.json (ML-discovered rules). Overrides search space with indicator thresholds + trade management.",
    )
    args = parser.parse_args()

    # Load strategy rules if provided (takes priority over signals)
    if args.strategy_rules:
        if not os.path.exists(args.strategy_rules):
            print(f"HATA: Strateji dosyasi bulunamadi: {args.strategy_rules}")
            sys.exit(1)
        _load_strategy_rules_cli(args.strategy_rules)

    # Load ML signals if provided
    elif args.signals:
        if not os.path.exists(args.signals):
            print(f"HATA: Sinyal dosyasi bulunamadi: {args.signals}")
            sys.exit(1)
        n_signals = load_ml_signals(args.signals)
        print(f"ML sinyalleri yuklendi: {n_signals} sinyal ({args.signals})")

    mode_str = "REFINE" if args.refine else "NORMAL"
    split_str = f" | TRAIN {args.train_split:.0%}" if args.train_split > 0 else ""
    print(f"Veri yukleniyor... ({mode_str}{split_str})")

    # Data path resolution
    data_path = "data/historical/SOLUSDT_15m.csv"
    alt_paths = [
        "C:/Users/ibiş/Desktop/TradeBOTU/data/historical/SOLUSDT_15m.csv",
    ]

    if not os.path.exists(data_path):
        for p in alt_paths:
            if os.path.exists(p):
                data_path = p
                break

    if not os.path.exists(data_path):
        print(f"HATA: Veri dosyasi bulunamadi: {data_path}")
        sys.exit(1)

    df_check = pd.read_csv(data_path)
    print(f"Veri: {len(df_check)} satir | {data_path}")
    del df_check

    optimizer = FastOptimizer(
        df_path=data_path,
        population_size=args.pop,
        n_workers=args.workers,
        refine=args.refine,
        train_split=args.train_split,
        stage=args.stage,
        sigma=args.sigma,
    )

    best_params, best_metrics = optimizer.evolve(
        generations=args.gen,
        target_bests=args.target_bests,
    )

    if best_params:
        print(f"\n{'=' * 70}")
        print("EN IYI PARAMETRELER:")
        print(json.dumps(best_params, indent=2))
        print(f"\nSonuclar: analysis/optimization_results.json")
    else:
        print("HATA: Gecerli sonuc bulunamadi!")
        sys.exit(1)
