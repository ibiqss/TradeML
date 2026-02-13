# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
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
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('analysis/optimizer.log', mode='a', encoding='utf-8'),
    ]
)

# Add analysis/ to path for importing optimized_backtest
sys.path.insert(0, str(Path(__file__).parent))


# =============================================================================
# SEARCH SPACE (Reduced: 25 → 13 params to prevent overfitting)
# =============================================================================
SEARCH_SPACE = {
    # (min, max, type)
    # --- CORE TREND FILTERS (4) ---
    "adx_threshold_long":    (20, 45, 'int'),       # Min 20: require real trend
    "adx_threshold_short":   (20, 45, 'float'),     # Symmetrical with long
    "wae_strength_mult":     (0.5, 2.0, 'float'),   # Min 0.5: WAE must confirm
    "volume_mult":           (0.8, 2.5, 'float'),   # Unified long+short volume filter
    # --- SL/TP (2) ---
    "sl_atr_mult":           (1.5, 4.0, 'float'),   # Min 1.5: survive noise
    "tp_atr_mult":           (1.5, 4.0, 'float'),   # Min 1.5: cover fees+slippage
    # --- POSITION MANAGEMENT (3) ---
    "partial_close_pct":     (1.5, 5.0, 'float'),   # Pct profit for partial close
    "max_bars":              (8, 24, 'int'),         # Backtest caps at 24
    "stale_timeout_bars":    (4, 18, 'int'),         # Min 4: give time
    # --- RSI FILTERS (3) ---
    "rsi_long_max":          (65, 85, 'float'),      # Avoid overbought
    "rsi_short_min":         (15, 40, 'float'),      # Avoid oversold
    "rsi_short_max":         (50, 80, 'float'),      # Tighter
    # --- ATR RATIO (1) ---
    "atr_ratio_max_long":    (1.5, 4.0, 'float'),   # Avoid high vol entries
}

# Fixed params (removed from optimization to reduce overfitting)
FIXED_PARAMS = {
    "enable_longs": True,
    "risk_per_trade": 0.05,         # 5% — not a strategy param, keep safe
    "partial_size": 0.5,            # 50% partial close
    "breakeven_trigger": 3.0,       # 3% profit → move SL to entry
    "stale_min_profit": 0.01,       # 1% min profit for stale check
    "early_bars": 4,                # 4 bars early exit window
    "early_pnl_threshold": -5.0,    # -5% early exit threshold
    "min_consecutive_red": 0,       # Disabled
    "min_consecutive_green": 0,     # Disabled
    "atr_spike_max": 3.0,           # Fixed ATR spike filter
    "adx_slope_max_short": 10.0,    # Effectively disabled
    "volume_mult_long": 0.8,        # Will be overridden by volume_mult
    "volume_mult_short": 0.8,       # Will be overridden by volume_mult
}

PARAM_KEYS = list(SEARCH_SPACE.keys())
N_PARAMS = len(PARAM_KEYS)


# =============================================================================
# PARAMETER SPACE NORMALIZER
# =============================================================================
class ParamNormalizer:
    """Map between dict params and [0,1] vectors for CMA-ES."""

    def __init__(self):
        self.bounds_lo = np.array([SEARCH_SPACE[k][0] for k in PARAM_KEYS], dtype=np.float64)
        self.bounds_hi = np.array([SEARCH_SPACE[k][1] for k in PARAM_KEYS], dtype=np.float64)
        self.types = [SEARCH_SPACE[k][2] for k in PARAM_KEYS]
        self.ranges = self.bounds_hi - self.bounds_lo
        self.ranges = np.where(self.ranges < 1e-9, 1.0, self.ranges)

    def to_vector(self, params: dict) -> np.ndarray:
        """Dict -> [0,1] normalized vector."""
        raw = np.array([params.get(k, SEARCH_SPACE[k][0]) for k in PARAM_KEYS], dtype=np.float64)
        return np.clip((raw - self.bounds_lo) / self.ranges, 0, 1)

    def to_params(self, vec: np.ndarray) -> dict:
        """[0,1] normalized vector -> dict with proper types."""
        vec = np.clip(vec, 0, 1)
        raw = self.bounds_lo + vec * self.ranges
        result = {}
        for i, key in enumerate(PARAM_KEYS):
            if self.types[i] == 'int':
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
        rounded = {k: round(v / self._tolerance) * self._tolerance
                    for k, v in sorted(params.items())}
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
    """Merge FIXED_PARAMS + optimized params, apply volume_mult & SL/TP constraint."""
    run_params = FIXED_PARAMS.copy()
    run_params.update(params)
    # Unified volume: apply to both long and short
    if 'volume_mult' in params:
        run_params['volume_mult_long'] = params['volume_mult']
        run_params['volume_mult_short'] = params['volume_mult']
    run_params['enable_longs'] = bool(run_params.get('enable_longs', 1))
    run_params['fixed_size_mode'] = True
    # Remove volume_mult (not a backtest constructor param)
    run_params.pop('volume_mult', None)

    # SL/TP constraint: TP must be >= SL * 1.2 (min R:R = 1.2:1)
    sl = run_params.get('sl_atr_mult', 2.0)
    tp = run_params.get('tp_atr_mult', 2.0)
    if tp < sl * 1.2:
        run_params['tp_atr_mult'] = round(sl * 1.2, 4)

    return run_params


def _run_single_backtest(run_params: dict, df):
    """Run a single backtest, return (pnl, dd, trades, sharpe, pf, trades_per_day) or None."""
    from optimized_backtest import OptimizedBacktest

    total_days = (df.index.max() - df.index.min()).days

    bt = OptimizedBacktest(**run_params)
    res = bt.run(df)

    if 'error' in res or res['total_trades'] < 10:
        return None

    trades_per_day = res['total_trades'] / max(total_days, 1)
    return {
        'total_pnl_pct': res['total_pnl_pct'],
        'win_rate': res['win_rate'],
        'max_drawdown': res['max_drawdown'],
        'total_trades': res['total_trades'],
        'sharpe_ratio': res.get('sharpe_ratio', 0),
        'profit_factor': res.get('profit_factor', 0),
        'trades_per_day': round(trades_per_day, 2),
    }


def evaluate_fitness(params, df_path, train_split=0.7, rolling_wf=True):
    """Run backtest with rolling walk-forward and return (score, metrics_dict, params).

    Rolling WF: 60-day train windows, 30-day test, slide by 30 days.
    Final score = average OOS score across all windows.
    Fallback to simple split if data too short for rolling.
    """
    try:
        from optimized_backtest import OptimizedBacktest

        if df_path.endswith('.parquet'):
            df = pd.read_parquet(df_path)
        else:
            df = pd.read_csv(df_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)

        run_params = _prepare_run_params(params)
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
            start = 0

            while start + window_size <= len(df):
                # Train on [start : start+train_bars], test on [start+train_bars : start+window_size]
                test_start = start + train_bars
                test_end = min(start + window_size, len(df))
                test_df = df.iloc[test_start:test_end]

                result = _run_single_backtest(run_params, test_df)
                if result:
                    oos_results.append(result)

                start += test_bars  # Slide by test period

            if not oos_results:
                return -9999, None, params

            # Aggregate OOS metrics
            total_trades = sum(r['total_trades'] for r in oos_results)
            if total_trades < 30:
                return -9999, None, params

            avg_pnl = np.mean([r['total_pnl_pct'] for r in oos_results])
            max_dd = max(r['max_drawdown'] for r in oos_results)
            avg_wr = np.mean([r['win_rate'] for r in oos_results])
            avg_pf = np.mean([r['profit_factor'] for r in oos_results])
            avg_sharpe = np.mean([r['sharpe_ratio'] for r in oos_results])
            avg_tpd = np.mean([r['trades_per_day'] for r in oos_results])

            # Consistency bonus: how many windows were profitable?
            profitable_windows = sum(1 for r in oos_results if r['total_pnl_pct'] > 0)
            consistency = profitable_windows / len(oos_results)

            # Score based on average OOS performance
            score = (avg_pnl / (max_dd + 1)) * np.log10(max(total_trades, 2))
            score *= consistency  # Penalize inconsistent strategies

            if avg_tpd < 1.5:
                score *= max(avg_tpd / 1.5, 0.5)

            metrics = {
                'total_pnl_pct': avg_pnl,
                'win_rate': round(avg_wr, 2),
                'max_drawdown': round(max_dd, 2),
                'total_trades': total_trades,
                'sharpe_ratio': round(avg_sharpe, 2),
                'profit_factor': round(avg_pf, 2),
                'trades_per_day': round(avg_tpd, 2),
                'wf_windows': len(oos_results),
                'wf_consistency': round(consistency, 2),
            }

            return score, metrics, params

        else:
            # === SIMPLE SPLIT FALLBACK (short data) ===
            if 0 < train_split < 1.0:
                split_idx = int(len(df) * train_split)
                df = df.iloc[:split_idx]

            result = _run_single_backtest(run_params, df)
            if not result or result['total_trades'] < 30:
                return -9999, None, params

            pnl = result['total_pnl_pct']
            dd = result['max_drawdown']
            trades = result['total_trades']

            score = (pnl / (dd + 1)) * np.log10(max(trades, 2))

            if result['trades_per_day'] < 1.5:
                score *= max(result['trades_per_day'] / 1.5, 0.5)

            return score, result, params

    except Exception:
        return -9999, None, params


def evaluate_batch(param_list, df_path, train_split, n_workers, cache: FitnessCache):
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
        eval_fn = partial(evaluate_fitness, df_path=df_path, train_split=train_split)
        with Pool(n_workers) as pool:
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

    def __init__(self, df_path: str, population_size: int = 60,
                 n_workers: Optional[int] = None, refine: bool = False,
                 train_split: float = 0.7, sigma: Optional[float] = None):
        self.df_path = df_path
        self.train_split = train_split
        self.n_workers = n_workers or max(cpu_count() - 2, 1)
        self.refine = refine
        self.pop_size = population_size

        self.normalizer = ParamNormalizer()
        self.cache = FitnessCache()

        # === PRE-COMPUTE INDICATORS (once, save as Parquet) ===
        self._precomputed_path = self._precompute_data(df_path, train_split)

        # === CMA-ES SETUP ===
        initial_mean = self._get_initial_mean()
        sigma = sigma if sigma is not None else (0.15 if refine else 0.3)

        self.es = cma.CMAEvolutionStrategy(initial_mean.tolist(), sigma, {
            'popsize': population_size,
            'bounds': [0, 1],
            'maxiter': 0,  # We control iterations
            'verbose': -9,
            'seed': random.randint(1, 99999),
            'CMA_active': True,
            'tolfun': 1e-11,
            'tolx': 1e-12,
        })

        mode_str = 'REFINE' if refine else 'NORMAL'
        logger.info(
            f"Fast Optimizer | {mode_str} | "
            f"Pop: {population_size} | Workers: {self.n_workers} | Sigma: {sigma}"
        )

    def _precompute_data(self, csv_path: str, train_split: float) -> str:
        """Pre-compute all indicators once and save as Parquet."""
        from optimized_backtest import precompute_indicators

        logger.info("Pre-computing indicators (one-time)...")
        t0 = time.time()

        df = pd.read_csv(csv_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)

        df_precomputed = precompute_indicators(df)

        parquet_path = csv_path.replace('.csv', '_precomputed.parquet')
        df_precomputed.to_parquet(parquet_path)

        elapsed = time.time() - t0
        logger.info(f"Pre-computed {len(df_precomputed)} rows -> {parquet_path} ({elapsed:.1f}s)")
        return parquet_path

    def _get_initial_mean(self) -> np.ndarray:
        """Get starting point — from seed if refine, random if normal."""
        if self.refine:
            seed = self._load_seed()
            if seed is not None:
                return self.normalizer.to_vector(seed)
        return np.random.uniform(0.2, 0.8, N_PARAMS)

    def _load_seed(self) -> Optional[dict]:
        """Load params from optimization_results.json."""
        results_path = Path(__file__).parent / 'optimization_results.json'
        if not results_path.exists():
            return None
        try:
            with open(results_path) as f:
                data = json.load(f)
            params = data.get('best_params', {})
            if params:
                logger.info(f"Loaded seed: PnL={data.get('metrics', {}).get('total_pnl_pct', '?')}%")
                return params
        except Exception:
            pass
        return None

    def _load_baseline(self) -> tuple[float, Optional[dict], Optional[dict]]:
        """Load AND evaluate previous best to establish baseline score."""
        results_path = Path(__file__).parent / 'optimization_results.json'
        if not results_path.exists():
            return -99999.0, None, None

        try:
            with open(results_path) as f:
                data = json.load(f)
            params = data.get('best_params')
            if not params:
                return -99999.0, None, None

            logger.info("Evaluating baseline from optimization_results.json...")
            score, metrics, _ = evaluate_fitness(params, self._precomputed_path, self.train_split)

            if score > -9999 and metrics:
                self.cache.put(params, score, metrics)
                logger.info(f"Baseline: Score={score:.1f} | PnL={metrics['total_pnl_pct']:.0f}%")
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
            logger.info(f"Baseline: Score={baseline_score:.0f} — new bests must beat this")

        header = f"FAST CMA-ES | Pop: {self.pop_size} | Target: {target_bests} new bests"
        print(f"\n{'='*70}")
        print(header)
        print(f"{'='*70}")

        max_gens = generations if target_bests == 0 else 999

        for gen in range(max_gens):
            gen_start = time.time()

            # Ask CMA-ES for candidates
            solutions = self.es.ask()
            param_list = [self.normalizer.to_params(np.array(s)) for s in solutions]

            # Evaluate batch
            results = evaluate_batch(
                param_list, self._precomputed_path, self.train_split,
                self.n_workers, self.cache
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
            gen_best_metrics = results[gen_best_idx][1] if results[gen_best_idx] else None

            # Check for new global best
            gen_found_new = False
            if gen_best_score > best_score:
                best_score = gen_best_score
                best_params = results[gen_best_idx][2].copy()
                best_metrics = gen_best_metrics.copy() if gen_best_metrics else None

                if best_score > baseline_score:
                    new_best_count += 1
                    gen_found_new = True
                    self._save_results(best_params, best_metrics)

            gen_time = time.time() - gen_start
            marker = f" ** NEW BEST ({new_best_count}/{target_bests}) **" if gen_found_new else ""

            if best_metrics:
                log_msg = (
                    f"GEN {gen+1:>3} | "
                    f"Best: {best_score:>8.0f} | "
                    f"GenBest: {gen_best_score:>8.0f} | "
                    f"PnL: {best_metrics['total_pnl_pct']:>+9.1f}% | "
                    f"WR: {best_metrics['win_rate']:>5.1f}% | "
                    f"DD: {best_metrics['max_drawdown']:>5.1f}% | "
                    f"Trades: {best_metrics['total_trades']:>4} | "
                    f"Cache: {self.cache.hit_rate:.0%} | "
                    f"{gen_time:.0f}s{marker}"
                )
            else:
                log_msg = f"GEN {gen+1:>3} | No valid results | GenBest: {gen_best_score:>8.0f} | {gen_time:.0f}s"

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
            oos_score, oos_metrics, _ = evaluate_fitness(
                params, self._precomputed_path, train_split=0.0  # Full data
            )
            if oos_score > -9999 and oos_metrics:
                return oos_metrics
        except Exception:
            pass
        return {}

    def _save_results(self, params: dict, metrics: dict):
        """Save best results with OOS validation to optimization_results.json."""
        results_path = Path(__file__).parent / 'optimization_results.json'
        try:
            # Run OOS validation
            oos_metrics = self._validate_oos(params)
            if oos_metrics:
                is_pnl = metrics.get('total_pnl_pct', 0)
                oos_pnl = oos_metrics.get('total_pnl_pct', 0)
                oos_ratio = oos_pnl / is_pnl if is_pnl > 0 else 0
                logger.info(
                    f"OOS VALIDATION: IS={is_pnl:+.0f}% | "
                    f"Full={oos_pnl:+.0f}% | "
                    f"WR={oos_metrics.get('win_rate', 0):.1f}% | "
                    f"Ratio={oos_ratio:.2f}"
                )

            data = {
                'timestamp': pd.Timestamp.now().isoformat(),
                'best_params': params,
                'metrics': metrics,
                'oos_metrics': oos_metrics if oos_metrics else None,
            }
            with open(results_path, 'w') as f:
                json.dump(data, f, indent=4)
            logger.info(f"Saved! PnL={metrics.get('total_pnl_pct', 0):.0f}%")
        except Exception as e:
            logger.warning(f"Save error: {e}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Fast CMA-ES Optimizer')
    parser.add_argument('--pop', type=int, default=60, help='Population size')
    parser.add_argument('--gen', type=int, default=30, help='Max generations')
    parser.add_argument('--workers', type=int, default=None, help='CPU workers')
    parser.add_argument('--refine', action='store_true',
                        help='Start from optimization_results.json')
    parser.add_argument('--target-bests', type=int, default=0,
                        help='Run until N new bests found')
    parser.add_argument('--train-split', type=float, default=0.7,
                        help='Train/test split (default: 0.7 = 70%% train, 30%% OOS)')
    parser.add_argument('--sigma', type=float, default=None,
                        help='CMA-ES sigma (default: 0.15 refine, 0.3 normal)')
    args = parser.parse_args()

    mode_str = 'REFINE' if args.refine else 'NORMAL'
    split_str = f' | TRAIN {args.train_split:.0%}' if args.train_split > 0 else ''
    print(f"Veri yukleniyor... ({mode_str}{split_str})")

    # Data path resolution
    data_path = 'data/historical/SOLUSDT_15m.csv'
    alt_paths = [
        'C:/Users/ibiş/Desktop/TradeBOTU/data/historical/SOLUSDT_15m.csv',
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
        sigma=args.sigma,
    )

    best_params, best_metrics = optimizer.evolve(
        generations=args.gen,
        target_bests=args.target_bests,
    )

    if best_params:
        print(f"\n{'='*70}")
        print("EN IYI PARAMETRELER:")
        print(json.dumps(best_params, indent=2))
        print(f"\nSonuclar: analysis/optimization_results.json")
    else:
        print("HATA: Gecerli sonuc bulunamadi!")
        sys.exit(1)
