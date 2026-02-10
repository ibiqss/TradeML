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

# Setup Logging
logging.basicConfig(
    filename='genetic_optimizer.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)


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
    "risk_per_trade":        (0.05, 0.25, 'float'),
    "stale_timeout_bars":    (0, 50, 'int'),
    "stale_min_profit":      (0.001, 0.05, 'float'),
    "partial_size":          (0.0, 1.0, 'float'),
    "breakeven_trigger":     (1.0, 5.0, 'float'),
    "early_bars":            (0, 10, 'int'),
    "early_pnl_threshold":   (-5.0, 0.0, 'float'),
}

# Seed presets — injected into initial population
SEED_J2 = {
    "adx_threshold_long": 15, "adx_threshold_short": 15,
    "sl_atr_mult": 3.51, "tp_atr_mult": 2.73,
    "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
    "volume_mult_long": 1.0, "volume_mult_short": 0.50,
    "wae_strength_mult": 0.90, "enable_longs": 1,
    "partial_close_pct": 2.0, "max_bars": 20,
    "min_consecutive_red": 0, "min_consecutive_green": 0,
    "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
    "risk_per_trade": 0.2, "stale_timeout_bars": 18, "stale_min_profit": 0.01,
    "partial_size": 0.6, "breakeven_trigger": 2.0,
    "early_bars": 6, "early_pnl_threshold": -1.3
}

SEED_GENETIC_V1 = {
    "adx_threshold_long": 15, "adx_threshold_short": 16.81,
    "sl_atr_mult": 2.96, "tp_atr_mult": 1.88,
    "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
    "volume_mult_long": 1.0, "volume_mult_short": 0.5,
    "wae_strength_mult": 0.98, "enable_longs": 1,
    "partial_close_pct": 2.0, "max_bars": 20,
    "min_consecutive_red": 0, "min_consecutive_green": 0,
    "atr_spike_max": 0, "atr_ratio_max_long": 1.8, "adx_slope_max_short": 0,
    "risk_per_trade": 0.2, "stale_timeout_bars": 12, "stale_min_profit": 0.01,
    "partial_size": 0.6, "breakeven_trigger": 1.90,
    "early_bars": 7, "early_pnl_threshold": -1.68
}


# =============================================================================
# FITNESS FUNCTION (must be top-level for multiprocessing pickling)
# =============================================================================
def evaluate_fitness(params, df_path):
    """Run backtest and return (score, metrics_dict, params).
    Top-level function required by multiprocessing.Pool.
    """
    try:
        # Import inside worker to avoid pickling issues
        from optimized_backtest import OptimizedBacktest
        
        # Load data in worker
        df = pd.read_csv(df_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        # Convert enable_longs from int to bool
        run_params = params.copy()
        run_params['enable_longs'] = bool(run_params.get('enable_longs', 1))
        
        bt = OptimizedBacktest(**run_params)
        res = bt.run(df)
        
        if 'error' in res or res['total_trades'] < 10:
            return -9999, None, params
        
        # Fitness: PnL / (DD + 1) × log10(trades) × Sharpe bonus
        pnl = res['total_pnl_pct']
        dd = res['max_drawdown']
        trades = res['total_trades']
        sharpe = res.get('sharpe_ratio', 0)
        
        # Sharpe bonus: max 1.5x multiplier at Sharpe >= 7.5
        sharpe_bonus = min(max(sharpe, 0) / 5.0, 1.5)
        sharpe_bonus = max(sharpe_bonus, 0.3)  # Floor at 0.3 to not kill good PnL strategies
        
        score = (pnl / (dd + 1)) * np.log10(max(trades, 2)) * sharpe_bonus
        
        metrics = {
            'total_pnl_pct': pnl,
            'win_rate': res['win_rate'],
            'max_drawdown': dd,
            'total_trades': trades,
            'sharpe_ratio': sharpe,
            'profit_factor': res.get('profit_factor', 0),
        }
        
        return score, metrics, params
        
    except Exception as e:
        return -9999, None, params


# =============================================================================
# GENETIC OPTIMIZER
# =============================================================================
class GeneticOptimizer:
    def __init__(self, df_path, population_size=40, n_workers=None):
        self.df_path = df_path
        self.population_size = population_size
        self.n_workers = n_workers or max(cpu_count() - 2, 1)  # Leave 2 cores free
        
        # Create initial population
        self.population = [self._random_individual() for _ in range(population_size)]
        
        # Seed positions 0 and 1 with known good presets
        self.population[0] = SEED_GENETIC_V1.copy()
        self.population[1] = SEED_J2.copy()
        
        logging.info(f"Optimizer başlatıldı | Pop: {population_size} | Workers: {self.n_workers}")
        logging.info(f"Seeds: GENETIC_V1 (slot 0), J2 (slot 1)")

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
        """Smart mutation: respects parameter types and bounds."""
        mutated = ind.copy()
        
        for key, (lo, hi, ptype) in SEARCH_SPACE.items():
            if random.random() > mutation_rate:
                continue  # Skip this gene
            
            if ptype == 'binary':
                mutated[key] = 1 - mutated[key]  # Flip
            elif ptype == 'int':
                # Integer step: ±1 to ±3
                step = random.randint(1, 3) * random.choice([-1, 1])
                mutated[key] = int(max(lo, min(hi, mutated[key] + step)))
            else:  # float
                # Gaussian noise: σ = 10% of range
                sigma = (hi - lo) * 0.10
                noise = random.gauss(0, sigma)
                mutated[key] = round(max(lo, min(hi, mutated[key] + noise)), 4)
        
        return mutated

    def evolve(self, generations=10):
        """Run genetic evolution with elitism and parallel fitness evaluation."""
        best_overall_params = None
        best_overall_score = -99999
        best_overall_metrics = None
        
        logging.info(f"\n{'='*70}")
        logging.info(f"EVOLÜSYoN BAŞLADI | {generations} nesil × {self.population_size} birey")
        logging.info(f"{'='*70}")
        
        for gen in range(generations):
            gen_start = time.time()
            
            # Adaptive mutation rate: 30% → 10% over generations
            mutation_rate = 0.30 - (0.20 * gen / max(generations - 1, 1))
            
            # === PARALLEL FITNESS EVALUATION ===
            with Pool(processes=self.n_workers) as pool:
                eval_fn = partial(evaluate_fitness, df_path=self.df_path)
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
                marker = " ★ NEW BEST"
            else:
                marker = ""
            
            # Log generation results
            if gen_best_metrics:
                log_msg = (
                    f"GEN {gen+1:>2}/{generations} | "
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
                log_msg = f"GEN {gen+1:>2}/{generations} | No valid results | {gen_time:.1f}s"
            
            print(log_msg)
            logging.info(log_msg)
            
            # === BUILD NEXT GENERATION ===
            next_gen = []
            
            # FIX 4: Elitism — top 2 preserved untouched
            for _, _, params in scored_pop[:2]:
                if params is not None:
                    next_gen.append(params.copy())
            
            # Fill rest with offspring
            while len(next_gen) < self.population_size:
                # FIX 5: Tournament selection (k=3)
                parent1 = self._tournament_select(scored_pop, k=3)
                parent2 = self._tournament_select(scored_pop, k=3)
                
                child = self._crossover(parent1, parent2)
                child = self._mutate(child, mutation_rate)
                next_gen.append(child)
            
            self.population = next_gen
        
        # Final summary
        print(f"\n{'='*70}")
        print(f"EVOLÜSYoN TAMAMLANDI")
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


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Genetic Optimizer')
    parser.add_argument('--pop', type=int, default=40, help='Population size')
    parser.add_argument('--gen', type=int, default=10, help='Generations')
    parser.add_argument('--workers', type=int, default=None, help='CPU workers')
    args = parser.parse_args()
    
    print("Veri yükleniyor...")
    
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
        n_workers=args.workers
    )
    best_params, best_metrics = optimizer.evolve(generations=args.gen)
    
    if best_params:
        print(f"\n{'='*70}")
        print("MÜKEMMEL DNA:")
        print(json.dumps(best_params, indent=2))
        
        # Save results
        output_dir = 'analysis'
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, 'optimization_results.json')
        
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'best_params': best_params,
            'metrics': best_metrics
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=4, ensure_ascii=False)
        print(f"Sonuçlar kaydedildi: {output_file}")
    else:
        print("HATA: Geçerli sonuç bulunamadı!")
        sys.exit(1)
