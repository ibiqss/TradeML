# -*- coding: utf-8 -*-
"""
Genetic Optimizer — 16-Core Parallel
=====================================
Fixes applied:
  1. 16-core multiprocessing (was sequential)
  2. Removed dead AI/Ollama module
  3. Proper mutation (int ±step, float Gaussian, binary flip)
  4. Elitism (top 2 preserved untouched)
  5. Tournament selection (k=3, preserves diversity)
  6. Overall best tracking (not just last gen)
  7. Added missing sys import
  8. Adaptive mutation rate (30% → 10%)
  9. Sharpe-weighted fitness
  10. GENETIC_V1 seed added
"""
import pandas as pd
import numpy as np
import random
import json
import sys
import os
import logging
import time
from datetime import datetime
from multiprocessing import Pool, cpu_count
from functools import partial

# Setup Logging (file only — print() handles console to avoid duplicates)
logging.basicConfig(
    filename='genetic_optimizer.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)


# =============================================================================
# SEARCH SPACE & SEEDS
# =============================================================================
SEARCH_SPACE = {
    # (min, max, type)  — type: 'float', 'int', 'binary'
    "adx_threshold_long":    (10, 40, 'int'),
    "adx_threshold_short":   (10, 40, 'float'),
    "sl_atr_mult":           (1.5, 5.0, 'float'),
    "tp_atr_mult":           (1.0, 6.0, 'float'),
    "wae_strength_mult":     (0.5, 1.5, 'float'),
    "volume_mult_long":      (0.0, 3.0, 'float'),
    "volume_mult_short":     (0.0, 3.0, 'float'),
    "partial_close_pct":     (1.0, 5.0, 'float'),
    "max_bars":              (10, 100, 'int'),
    "rsi_long_max":          (50, 100, 'float'),
    "rsi_short_min":         (0, 50, 'float'),
    "rsi_short_max":         (50, 100, 'float'),
    "enable_longs":          (0, 1, 'binary'),
    "min_consecutive_red":   (0, 5, 'int'),
    "min_consecutive_green": (0, 5, 'int'),
    "atr_spike_max":         (0.0, 3.0, 'float'),
    "atr_ratio_max_long":    (0.0, 3.0, 'float'),
    "adx_slope_max_short":   (0.0, 10.0, 'float'),
    "risk_per_trade":        (0.05, 0.2, 'float'),
    "stale_timeout_bars":    (0, 50, 'int'),
    "stale_min_profit":      (0.001, 0.05, 'float'),
    "partial_size":          (0.0, 1.0, 'float'),
    "breakeven_trigger":     (1.0, 5.0, 'float'),
    "early_bars":            (0, 10, 'int'),
    "early_pnl_threshold":   (-5.0, 0.0, 'float'),
}

# Seed presets — injected into initial population


def load_seed_from_results(results_path='analysis/optimization_results.json'):
    """Load best params from a previous optimization run."""
    alt_paths = [
        results_path,
        os.path.join(os.path.dirname(__file__), 'optimization_results.json'),
        'optimization_results.json',
    ]
    for p in alt_paths:
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            params = data.get('best_params', {})
            metrics = data.get('metrics', {})
            logging.info(f"Loaded seed from {p}: PnL={metrics.get('total_pnl_pct', 0):.1f}% | Sharpe={metrics.get('sharpe_ratio', 0):.2f}")
            return params, metrics
    return None, None


def perturb_params(base_params, sigma_pct=0.05):
    """Create a slightly mutated copy of base params (narrow neighborhood search)."""
    mutated = base_params.copy()
    for key, (lo, hi, ptype) in SEARCH_SPACE.items():
        if key not in mutated:
            continue
        if ptype == 'binary':
            if random.random() < 0.05:  # 5% flip chance in refine mode
                mutated[key] = 1 - mutated[key]
        elif ptype == 'int':
            step = random.choice([-1, 0, 0, 0, 1])  # Mostly stay, sometimes ±1
            mutated[key] = int(max(lo, min(hi, mutated[key] + step)))
        else:  # float
            sigma = (hi - lo) * sigma_pct
            noise = random.gauss(0, sigma)
            mutated[key] = round(max(lo, min(hi, mutated[key] + noise)), 4)
    return mutated


SEED_GENETIC_V1 = {
    "adx_threshold_long": 15, "adx_threshold_short": 37.679,
    "sl_atr_mult": 2.1671, "tp_atr_mult": 1.0,
    "rsi_long_max": 98.4919, "rsi_short_min": 0, "rsi_short_max": 59.4235,
    "volume_mult_long": 1.6983, "volume_mult_short": 0.504,
    "wae_strength_mult": 0.5, "enable_longs": 1,
    "partial_close_pct": 1.3064, "max_bars": 18,
    "min_consecutive_red": 0, "min_consecutive_green": 3,
    "atr_spike_max": 3.0, "atr_ratio_max_long": 2.7557, "adx_slope_max_short": 10.0,
    "risk_per_trade": 0.25, "stale_timeout_bars": 2, "stale_min_profit": 0.0033,
    "partial_size": 1.0, "breakeven_trigger": 2.8868,
    "early_bars": 2, "early_pnl_threshold": -4.872
}




# =============================================================================
# FITNESS FUNCTION (must be top-level for multiprocessing pickling)
# =============================================================================
def evaluate_fitness(params, df_path, train_split=0.0):
    """Run backtest and return (score, metrics_dict, params).
    Top-level function required by multiprocessing.Pool.
    If train_split > 0, only uses the first train_split% of data.
    """
    try:
        from optimized_backtest import OptimizedBacktest
        
        # Load data in worker
        df = pd.read_csv(df_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        # Apply train split — only optimize on first N% of data
        if 0 < train_split < 1.0:
            split_idx = int(len(df) * train_split)
            df = df.iloc[:split_idx]
        
        total_days = (df.index.max() - df.index.min()).days
        
        # Convert enable_longs from int to bool
        run_params = params.copy()
        run_params['enable_longs'] = bool(run_params.get('enable_longs', 1))
        run_params['fixed_size_mode'] = True
        
        bt = OptimizedBacktest(**run_params)
        res = bt.run(df)
        
        if 'error' in res or res['total_trades'] < 10:
            return -9999, None, params
        
        pnl = res['total_pnl_pct']
        dd = res['max_drawdown']
        trades = res['total_trades']
        sharpe = res.get('sharpe_ratio', 0)
        
        # Sharpe bonus: max 1.5x at Sharpe >= 7.5
        sharpe_bonus = min(max(sharpe, 0) / 5.0, 1.5)
        sharpe_bonus = max(sharpe_bonus, 0.3)
        
        # Trade consistency bonus: reward steady trade generation
        # Target: ~0.5+ trades/day. Bonus range: 0.7x to 1.3x
        trades_per_day = trades / max(total_days, 1)
        consistency_bonus = min(max(trades_per_day / 0.5, 0.7), 1.3)
        
        score = (pnl / (dd + 1)) * np.log10(max(trades, 2)) * sharpe_bonus * consistency_bonus
        
        metrics = {
            'total_pnl_pct': pnl,
            'win_rate': res['win_rate'],
            'max_drawdown': dd,
            'total_trades': trades,
            'sharpe_ratio': sharpe,
            'profit_factor': res.get('profit_factor', 0),
            'trades_per_day': round(trades_per_day, 2),
        }
        
        return score, metrics, params
        
    except Exception as e:
        return -9999, None, params


# =============================================================================
# GENETIC OPTIMIZER
# =============================================================================
class GeneticOptimizer:
    def __init__(self, df_path, population_size=40, n_workers=None, refine=False, train_split=0.0):
        self.df_path = df_path
        self.train_split = train_split
        self.population_size = population_size
        self.n_workers = n_workers or max(cpu_count() - 2, 1)  # Leave 2 cores free
        self.refine_mode = refine
        
        # Create initial population
        self.population = [self._random_individual() for _ in range(population_size)]
        
        if refine:
            # === REFINE MODE: Load best params and seed heavily ===
            best_params, best_metrics = load_seed_from_results()
            if best_params:
                seed_count = max(int(population_size * 0.30), 3)  # 30% of pop = seeded
                
                # Slot 0: exact copy of best
                self.population[0] = best_params.copy()
                
                # Slots 1..seed_count: small perturbations of best (5% σ)
                for i in range(1, seed_count):
                    self.population[i] = perturb_params(best_params, sigma_pct=0.05)
                
                # Rest stays random for diversity
                logging.info(f"🔬 REFINE MODE | Seeded {seed_count}/{population_size} from optimization_results.json")
                if best_metrics:
                    logging.info(f"   Base: PnL={best_metrics.get('total_pnl_pct', 0):.1f}% | Sharpe={best_metrics.get('sharpe_ratio', 0):.2f} | Trades={best_metrics.get('total_trades', 0)}")
            else:
                logging.warning("⚠️ REFINE MODE requested but no optimization_results.json found! Falling back to normal mode.")
                self.population[0] = SEED_GENETIC_V1.copy()
        else:
            # Normal mode: seed with known presets
            self.population[0] = SEED_GENETIC_V1.copy()
        
        mode_str = '🔬 REFINE' if refine else '🧬 NORMAL'
        logging.info(f"Optimizer başlatıldı | {mode_str} | Pop: {population_size} | Workers: {self.n_workers}")

    def _random_individual(self):
        """Create a random individual within SEARCH_SPACE bounds."""
        ind = {}
        for key, (lo, hi, ptype) in SEARCH_SPACE.items():
            if ptype == 'int':
                ind[key] = random.randint(int(lo), int(hi))
            elif ptype == 'binary':
                ind[key] = random.randint(0, 1)
            else:
                ind[key] = round(random.uniform(lo, hi), 4)
        return ind

    def _tournament_select(self, scored_pop, k=3):
        """Tournament selection: pick k random, return best."""
        tournament = random.sample(scored_pop, min(k, len(scored_pop)))
        return max(tournament, key=lambda x: x[0])[2].copy()  # (score, metrics, params)

    def _crossover(self, p1, p2):
        """Uniform crossover: each gene has 50% chance from either parent."""
        child = {}
        for key in SEARCH_SPACE:
            child[key] = p1[key] if random.random() > 0.5 else p2[key]
        return child

    def _mutate(self, ind, mutation_rate=0.2):
        """Smart mutation: respects parameter types and bounds.
        In refine mode, uses smaller sigma (5% vs 10%) for finer search.
        """
        mutated = ind.copy()
        sigma_pct = 0.05 if self.refine_mode else 0.10  # Narrower in refine mode
        
        for key, (lo, hi, ptype) in SEARCH_SPACE.items():
            if random.random() > mutation_rate:
                continue  # Skip this gene
            
            if ptype == 'binary':
                mutated[key] = 1 - mutated[key]  # Flip
            elif ptype == 'int':
                # Integer step: ±1 to ±2 in refine, ±1 to ±3 in normal
                max_step = 2 if self.refine_mode else 3
                step = random.randint(1, max_step) * random.choice([-1, 1])
                mutated[key] = int(max(lo, min(hi, mutated[key] + step)))
            else:  # float
                sigma = (hi - lo) * sigma_pct
                noise = random.gauss(0, sigma)
                mutated[key] = round(max(lo, min(hi, mutated[key] + noise)), 4)
        
        return mutated

    def evolve(self, generations=10, target_bests=0):
        """Run genetic evolution.
        
        Args:
            generations: Max generations (used when target_bests=0)
            target_bests: If >0, run until this many NEW BESTs are found (ignores generations)
        """
        best_overall_params = None
        best_overall_score = -99999
        best_overall_metrics = None
        new_best_count = 0
        
        if target_bests > 0:
            mode_msg = f"🎯 TARGET MODE | {target_bests} new best(s) hedefi × {self.population_size} birey"
            max_gen = 9999  # Effectively unlimited
        else:
            mode_msg = f"{generations} nesil × {self.population_size} birey"
            max_gen = generations
        
        print(f"\n{'='*70}")
        print(f"EVOLÜSYoN BAŞLADI | {mode_msg}")
        print(f"{'='*70}")
        logging.info(f"EVOLÜSYoN BAŞLADI | {mode_msg}")
        
        gen = 0
        while gen < max_gen:
            gen_start = time.time()
            
            # Adaptive mutation rate
            if self.refine_mode:
                decay_gen = min(gen, 50)
                mutation_rate = 0.20 - (0.15 * decay_gen / max(49, 1))
            else:
                decay_gen = min(gen, max_gen - 1) if max_gen < 9999 else min(gen, 50)
                mutation_rate = 0.30 - (0.20 * decay_gen / max(49, 1))
            
            # === PARALLEL FITNESS EVALUATION ===
            with Pool(processes=self.n_workers) as pool:
                eval_fn = partial(evaluate_fitness, df_path=self.df_path, train_split=self.train_split)
                results = pool.map(eval_fn, self.population)
            
            # Sort by score (descending)
            scored_pop = sorted(results, key=lambda x: x[0], reverse=True)
            
            gen_best_score, gen_best_metrics, gen_best_params = scored_pop[0]
            gen_time = time.time() - gen_start
            
            # Track overall best
            if gen_best_score > best_overall_score:
                best_overall_score = gen_best_score
                best_overall_params = gen_best_params.copy()
                best_overall_metrics = gen_best_metrics.copy() if gen_best_metrics else None
                new_best_count += 1
                marker = f" ★ NEW BEST ({new_best_count}/{target_bests})" if target_bests > 0 else " ★ NEW BEST"
                # Save immediately on each new best
                self._save_results(best_overall_params, best_overall_metrics)
                # Auto walk-forward test if train_split is active
                if 0 < self.train_split < 1.0:
                    self._run_test_validation(best_overall_params)
            else:
                marker = ""
            
            # Log generation results
            if target_bests > 0:
                gen_label = f"GEN {gen+1:>3}"
            else:
                gen_label = f"GEN {gen+1:>2}/{generations}"
            
            if gen_best_metrics:
                log_msg = (
                    f"{gen_label} | "
                    f"Score: {gen_best_score:>8.1f} | "
                    f"PnL: {gen_best_metrics['total_pnl_pct']:>+9.1f}% | "
                    f"WR: {gen_best_metrics['win_rate']:>5.1f}% | "
                    f"DD: {gen_best_metrics['max_drawdown']:>5.1f}% | "
                    f"Sharpe: {gen_best_metrics['sharpe_ratio']:>5.1f} | "
                    f"Trades: {gen_best_metrics['total_trades']:>3} | "
                    f"MutRate: {mutation_rate:.0%} | "
                    f"{gen_time:.1f}s{marker}"
                )
            else:
                log_msg = f"{gen_label} | No valid results | {gen_time:.1f}s"
            
            print(log_msg)
            logging.info(log_msg)
            
            # === CHECK TARGET BESTS REACHED ===
            if target_bests > 0 and new_best_count >= target_bests:
                print(f"\n🎯 Hedef {target_bests} new best ulaşıldı! Durduruluyor...")
                logging.info(f"Target {target_bests} new bests reached at gen {gen+1}")
                break
            
            # === BUILD NEXT GENERATION ===
            next_gen = []
            
            # Elitism — top 2 preserved untouched
            for _, _, params in scored_pop[:2]:
                if params is not None:
                    next_gen.append(params.copy())
            
            # Fill rest with offspring
            while len(next_gen) < self.population_size:
                parent1 = self._tournament_select(scored_pop, k=3)
                parent2 = self._tournament_select(scored_pop, k=3)
                
                child = self._crossover(parent1, parent2)
                child = self._mutate(child, mutation_rate)
                next_gen.append(child)
            
            self.population = next_gen
            gen += 1
        
        # Final summary
        print(f"\n{'='*70}")
        print(f"EVOLÜSYoN TAMAMLANDI | {gen+1} nesil | {new_best_count} new best")
        print(f"{'='*70}")
        if best_overall_metrics:
            print(f"  En İyi Skor: {best_overall_score:.1f}")
            print(f"  PnL: {best_overall_metrics['total_pnl_pct']:+.1f}%")
            print(f"  Win Rate: {best_overall_metrics['win_rate']:.1f}%")
            print(f"  Max DD: {best_overall_metrics['max_drawdown']:.1f}%")
            print(f"  Sharpe: {best_overall_metrics['sharpe_ratio']:.2f}")
            print(f"  Profit Factor: {best_overall_metrics['profit_factor']:.2f}")
            print(f"  Trades: {best_overall_metrics['total_trades']}")
        
        return best_overall_params, best_overall_metrics

    def _save_results(self, params, metrics):
        """Save best results to optimization_results.json immediately."""
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
        output_file = os.path.join(output_dir, 'optimization_results.json')
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'best_params': params,
            'metrics': metrics
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=4, ensure_ascii=False)
        logging.info(f"💾 Saved to {output_file}")

    def _run_test_validation(self, params):
        """Run backtest on the unseen TEST portion and print comparison."""
        try:
            from optimized_backtest import OptimizedBacktest
            
            df = pd.read_csv(self.df_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            
            split_idx = int(len(df) * self.train_split)
            df_train = df.iloc[:split_idx]
            df_test = df.iloc[split_idx:]
            
            run_params = params.copy()
            run_params['enable_longs'] = bool(run_params.get('enable_longs', 1))
            run_params['fixed_size_mode'] = True
            
            # Test period backtest
            bt_test = OptimizedBacktest(**run_params)
            res_test = bt_test.run(df_test)
            
            test_trades = res_test.get('total_trades', 0)
            test_pnl = res_test.get('total_pnl_pct', 0)
            test_wr = res_test.get('win_rate', 0)
            test_dd = res_test.get('max_drawdown', 0)
            test_sharpe = res_test.get('sharpe_ratio', 0)
            
            test_days = (df_test.index.max() - df_test.index.min()).days
            train_days = (df_train.index.max() - df_train.index.min()).days
            
            # Verdict
            if test_trades < 5:
                verdict = "❌ NO TRADES"
            elif test_pnl <= 0:
                verdict = "❌ OVERFIT"
            elif test_wr >= 50 and test_sharpe >= 1.0:
                verdict = "✅ ROBUST"
            else:
                verdict = "⚠️ WEAK"
            
            print(f"    └─ 🧪 TEST ({test_days}d): PnL={test_pnl:+.1f}% | WR={test_wr:.0f}% | DD={test_dd:.1f}% | "
                  f"Sharpe={test_sharpe:.1f} | Trades={test_trades} | {verdict}")
            logging.info(f"TEST VALIDATION: PnL={test_pnl:+.1f}% WR={test_wr:.0f}% Trades={test_trades} {verdict}")
            
        except Exception as e:
            print(f"    └─ ⚠️ Test validation error: {e}")
            logging.error(f"Test validation error: {e}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Genetic Optimizer')
    parser.add_argument('--pop', type=int, default=40, help='Population size')
    parser.add_argument('--gen', type=int, default=10, help='Generations (ignored if --target-bests is set)')
    parser.add_argument('--workers', type=int, default=None, help='CPU workers')
    parser.add_argument('--refine', action='store_true',
                        help='Refine mode: load optimization_results.json and search around it')
    parser.add_argument('--target-bests', type=int, default=0,
                        help='Run until N new bests are found (e.g. --target-bests 3)')
    parser.add_argument('--train-split', type=float, default=0.0,
                        help='Train/test split ratio (e.g. 0.7 = 70%% train, 30%% test). 0 = use all data.')
    args = parser.parse_args()
    
    mode_str = '🔬 REFINE MODE' if args.refine else '🧬 NORMAL MODE'
    split_str = f' | TRAIN-SPLIT {args.train_split:.0%}' if args.train_split > 0 else ''
    print(f"Veri yükleniyor... ({mode_str}{split_str})")
    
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
        print(f"HATA: Veri dosyası bulunamadı: {data_path}")
        sys.exit(1)
    
    # Quick data check
    df_check = pd.read_csv(data_path)
    print(f"Veri: {len(df_check)} satır | {data_path}")
    del df_check
    
    # Run optimizer
    optimizer = GeneticOptimizer(
        df_path=data_path,
        population_size=args.pop,
        n_workers=args.workers,
        refine=args.refine,
        train_split=args.train_split
    )
    best_params, best_metrics = optimizer.evolve(
        generations=args.gen,
        target_bests=args.target_bests
    )
    
    if best_params:
        print(f"\n{'='*70}")
        print("MÜKEMMEL DNA:")
        print(json.dumps(best_params, indent=2))
        print(f"\n💾 Sonuçlar her NEW BEST'te otomatik kaydedildi: analysis/optimization_results.json")
    else:
        print("HATA: Geçerli sonuç bulunamadı!")
        sys.exit(1)
