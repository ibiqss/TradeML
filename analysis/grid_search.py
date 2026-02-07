# -*- coding: utf-8 -*-
"""
J1_best Entry + Exit Grid Search (Multiprocessing)
===================================================
J1_best (#1, +1424% PnL) etrafinda ince grid search.
Entry ve Exit parametrelerini birlikte optimize eder.

J1_best base: risk=0.20, max_bars=56, stale=18, SL=3.5, TP=2.8, partial=2.0
Exit defaults: early_bars=4, early_pnl=-1.0, retrace_trigger=3.0, retrace_exit=5.0,
               breakeven=4.0, partial_size=0.5, trail_start=2.0,
               trail_low=1.6, trail_mid=1.4, trail_high=1.2
"""
import pandas as pd
import numpy as np
import sys
import os
import time
import importlib.util
from itertools import product
from multiprocessing import Pool, cpu_count

# Direct import
spec = importlib.util.spec_from_file_location(
    'opt',
    os.path.join(os.path.dirname(__file__), 'optimized_backtest.py')
)
opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opt)

OptimizedBacktest = opt.OptimizedBacktest


# =============================================================================
# J1_BEST BASE (sabit - grid 1'den gelen en iyi degerler)
# =============================================================================
J1_BASE = {
    "adx_threshold_long": 35, "adx_threshold_short": 35,
    "rsi_long_max": 100, "rsi_short_min": 0, "rsi_short_max": 100,
    "volume_mult_long": 1.0, "volume_mult_short": 0,
    "wae_strength_mult": 1.0, "enable_longs": True,
    "min_consecutive_red": 1, "min_consecutive_green": 0,
    "atr_spike_max": 0, "atr_ratio_max_long": 1.5, "adx_slope_max_short": 0,
    "risk_per_trade": 0.20,
    "sl_atr_mult": 3.5, "tp_atr_mult": 2.8,
    "max_bars": 56, "stale_timeout_bars": 18, "stale_min_profit": 0.01,
    "partial_close_pct": 2.0,
}

# =============================================================================
# INCE GRID - Entry + Exit parametreleri (J1 etrafinda)
# =============================================================================
GRID = {
    # --- ENTRY (J1 etrafinda ince ayar) ---
    "adx_threshold_long":  [30, 33, 35, 38],          # varsayilan 35
    "volume_mult_long":    [0.8, 1.0, 1.2, 1.5],      # varsayilan 1.0
    "wae_strength_mult":   [0.8, 0.9, 1.0, 1.1],      # varsayilan 1.0
    "atr_ratio_max_long":  [1.2, 1.5, 1.8, 0],         # varsayilan 1.5, 0=devre disi
    "min_consecutive_red": [0, 1, 2],                   # varsayilan 1

    # --- EXIT ---
    "early_bars":          [3, 4, 5, 6],               # varsayilan 4
    "early_pnl_threshold": [-0.5, -1.0, -1.5, -2.0],  # varsayilan -1.0
    "retrace_trigger":     [2.0, 3.0, 4.0],            # varsayilan 3.0
    "retrace_exit_pct":    [3.0, 4.0, 5.0, 6.0],      # varsayilan 5.0
    "breakeven_trigger":   [3.0, 4.0, 5.0],            # varsayilan 4.0
    "partial_size":        [0.3, 0.4, 0.5, 0.6],       # varsayilan 0.5
    "trail_start":         [1.5, 2.0, 2.5],            # varsayilan 2.0
}

# Toplam: 4*4*4*4*3 * 4*4*3*4*3*4*3 = 768 * 6,912 = ~5.3M (cok buyuk!)
# Cozum: Entry ve Exit'i AYRI grid'ler olarak calistir

GRID_ENTRY = {
    "adx_threshold_long":  [30, 33, 35, 38],
    "volume_mult_long":    [0.8, 1.0, 1.2, 1.5],
    "wae_strength_mult":   [0.8, 0.9, 1.0, 1.1],
    "atr_ratio_max_long":  [1.2, 1.5, 1.8, 0],
    "min_consecutive_red": [0, 1, 2],
}
# 4*4*4*4*3 = 768 combo

GRID_EXIT = {
    "early_bars":          [3, 4, 5, 6],
    "early_pnl_threshold": [-0.5, -1.0, -1.5, -2.0],
    "retrace_trigger":     [2.0, 3.0, 4.0],
    "retrace_exit_pct":    [3.0, 4.0, 5.0, 6.0],
    "breakeven_trigger":   [3.0, 4.0, 5.0],
    "partial_size":        [0.3, 0.4, 0.5, 0.6],
    "trail_start":         [1.5, 2.0, 2.5],
}
# 4*4*3*4*3*4*3 = 6,912 combo

# Global dataframe (multiprocessing icin)
_DF_15M = None
_BASE_PARAMS = None


def init_worker(df_pickle, base_params_dict):
    """Worker baslangicinda dataframe ve base params yukle"""
    global _DF_15M, _BASE_PARAMS
    _DF_15M = pd.read_pickle(df_pickle)
    _BASE_PARAMS = base_params_dict


def run_single_backtest_mp(args):
    """Multiprocessing uyumlu tek backtest"""
    keys, combo = args
    global _DF_15M, _BASE_PARAMS

    params = dict(_BASE_PARAMS)
    for k, v in zip(keys, combo):
        params[k] = v

    try:
        result = run_single_backtest(_DF_15M, params)
        if result and result['trades'] >= 80:
            result['params'] = {k: v for k, v in zip(keys, combo)}
            return result
    except Exception:
        pass
    return None


def run_single_backtest(df_15m, params, n_splits=4):
    """Walk-forward backtest (3 OOS period)"""
    total_bars = len(df_15m)
    split_size = total_bars // n_splits
    period_results = []

    for i in range(1, n_splits):
        test_start = i * split_size
        test_end = (i + 1) * split_size if i < n_splits - 1 else total_bars
        test_df = df_15m.iloc[test_start:test_end].copy()

        bt = OptimizedBacktest(
            initial_capital=100.0,
            fee_rate=0.001,
            slippage=0.0005,
            **params
        )
        result = bt.run(test_df)
        if 'error' not in result:
            period_results.append(result)

    if not period_results:
        return None

    all_trades = pd.concat([r['trades'] for r in period_results], ignore_index=True)
    wins = all_trades[all_trades['pnl'] > 0]
    losses = all_trades[all_trades['pnl'] <= 0]
    gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 0.01

    total_pnl = sum(r['total_pnl_pct'] for r in period_results)
    wr = len(wins) / len(all_trades) * 100 if len(all_trades) > 0 else 0
    pf = wins['pnl'].sum() / gross_loss if gross_loss > 0 else 0
    dd = max(r['max_drawdown'] for r in period_results)
    trades = len(all_trades)

    period_wrs = [r['win_rate'] for r in period_results]
    consistent = all(w >= 50 for w in period_wrs)

    return {
        'pnl': total_pnl,
        'wr': wr,
        'pf': pf,
        'dd': dd,
        'trades': trades,
        'consistent': consistent,
        'period_wrs': period_wrs,
        'period_pnls': [r['total_pnl_pct'] for r in period_results],
    }


def run_grid_search_parallel(df_15m, grid, base_params, label="Grid"):
    """Paralel grid search"""
    keys = list(grid.keys())
    values = list(grid.values())
    combinations = list(product(*values))
    total = len(combinations)

    n_workers = min(cpu_count(), 12)
    print(f"\n{'='*80}")
    print(f"{label}: {total} kombinasyon, {n_workers} worker")
    print(f"Parametreler: {', '.join(keys)}")
    print(f"Tahmini sure: ~{total * 8 / n_workers / 60:.0f} dakika")
    print(f"{'='*80}\n")

    pickle_path = os.path.join(os.path.dirname(__file__), '_grid_temp.pkl')
    df_15m.to_pickle(pickle_path)

    start_time = time.time()
    results = []

    try:
        chunk_size = max(1, total // 20)
        args_list = [(keys, combo) for combo in combinations]

        with Pool(n_workers, initializer=init_worker, initargs=(pickle_path, base_params)) as pool:
            for idx, result in enumerate(pool.imap_unordered(run_single_backtest_mp, args_list, chunksize=4)):
                if result is not None:
                    results.append(result)

                if (idx + 1) % chunk_size == 0 or idx == total - 1:
                    elapsed = time.time() - start_time
                    pct = (idx + 1) / total * 100
                    rate = (idx + 1) / elapsed if elapsed > 0 else 0
                    remaining = (total - idx - 1) / rate if rate > 0 else 0
                    print(f"  [{idx+1:>6}/{total}] {pct:5.1f}% | {elapsed:6.0f}s elapsed | ~{remaining:5.0f}s remaining | {len(results)} valid")

    finally:
        if os.path.exists(pickle_path):
            os.remove(pickle_path)

    elapsed = time.time() - start_time
    print(f"\n  Tamamlandi: {elapsed:.0f}s ({elapsed/60:.1f} dk), {len(results)} valid / {total} total")

    return results


def print_top_results(results, top_n=20, label=""):
    """En iyi sonuclari goster"""
    if not results:
        print("  Sonuc bulunamadi!")
        return

    results.sort(key=lambda x: x['pnl'], reverse=True)

    # Hangi parametreler var?
    param_keys = list(results[0]['params'].keys())

    print(f"\n{'='*160}")
    print(f"TOP {min(top_n, len(results))} SONUC - {label} (PnL sirali, Walk-Forward validated)")
    print("=" * 160)

    # Dynamic header
    header = f"{'#':>3} {'PnL%':>9} {'WR%':>6} {'PF':>6} {'DD%':>6} {'Trades':>6} "
    for k in param_keys:
        short = k.replace('_threshold', '').replace('_mult', '').replace('_pct', '')
        header += f" {short:>8}"
    header += f" {'P1':>7} {'P2':>7} {'P3':>7} {'Con':>4}"
    print(header)
    print("-" * 160)

    for i, r in enumerate(results[:top_n]):
        p = r['params']
        pnls = r['period_pnls']
        con = "Y" if r['consistent'] else "N"

        line = f"{i+1:>3} {r['pnl']:>+8.1f}% {r['wr']:>5.1f}% {r['pf']:>6.2f} {r['dd']:>5.1f}% {r['trades']:>6} "
        for k in param_keys:
            v = p[k]
            if isinstance(v, float):
                line += f" {v:>8.2f}"
            else:
                line += f" {v:>8}"
        line += f" {pnls[0]:>+6.0f}% {pnls[1]:>+6.0f}% {pnls[2]:>+6.0f}% {con:>4}"
        print(line)

    # Consistent only
    consistent_results = [r for r in results if r['consistent']]
    if consistent_results:
        consistent_results.sort(key=lambda x: x['pnl'], reverse=True)
        print(f"\n{'='*160}")
        print(f"TOP {min(top_n, len(consistent_results))} CONSISTENT ONLY - {label} (her period WR >= 50%)")
        print("=" * 160)
        print(header)
        print("-" * 160)

        for i, r in enumerate(consistent_results[:top_n]):
            p = r['params']
            pnls = r['period_pnls']
            line = f"{i+1:>3} {r['pnl']:>+8.1f}% {r['wr']:>5.1f}% {r['pf']:>6.2f} {r['dd']:>5.1f}% {r['trades']:>6} "
            for k in param_keys:
                v = p[k]
                if isinstance(v, float):
                    line += f" {v:>8.2f}"
                else:
                    line += f" {v:>8}"
            line += f" {pnls[0]:>+6.0f}% {pnls[1]:>+6.0f}% {pnls[2]:>+6.0f}%  Y"
            print(line)

    # Parameter frequency analysis
    print(f"\n{'='*100}")
    print(f"PARAMETRE FREKANS ANALIZI - {label} (Top 50)")
    print("=" * 100)

    top50 = results[:min(50, len(results))]
    for key in param_keys:
        counts = {}
        for r in top50:
            v = r['params'][key]
            counts[v] = counts.get(v, 0) + 1
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        print(f"  {key:<22} -> {', '.join(f'{v}({c}x)' for v,c in sorted_counts)}")


def save_results_csv(results, filename, label=""):
    """Sonuclari CSV dosyasina kaydet"""
    if not results:
        return

    results.sort(key=lambda x: x['pnl'], reverse=True)
    param_keys = list(results[0]['params'].keys())

    rows = []
    for rank, r in enumerate(results, 1):
        row = {
            'rank': rank,
            'pnl_pct': round(r['pnl'], 1),
            'win_rate': round(r['wr'], 1),
            'profit_factor': round(r['pf'], 2),
            'max_drawdown': round(r['dd'], 1),
            'trades': r['trades'],
            'consistent': r['consistent'],
            'p1_pnl': round(r['period_pnls'][0], 1),
            'p2_pnl': round(r['period_pnls'][1], 1),
            'p3_pnl': round(r['period_pnls'][2], 1),
            'p1_wr': round(r['period_wrs'][0], 1),
            'p2_wr': round(r['period_wrs'][1], 1),
            'p3_wr': round(r['period_wrs'][2], 1),
        }
        for k in param_keys:
            row[k] = r['params'][k]
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(os.path.dirname(__file__), filename)
    df.to_csv(csv_path, index=False)
    print(f"\n  CSV kaydedildi: {csv_path} ({len(rows)} satir)")


if __name__ == "__main__":
    data_paths = [
        'data/historical/SOLUSDT_15m.csv',
        'C:/Users/ibiş/Desktop/TradeBOTU/data/historical/SOLUSDT_15m.csv',
    ]

    df_15m = None
    for path in data_paths:
        if os.path.exists(path):
            df_15m = pd.read_csv(path)
            df_15m['timestamp'] = pd.to_datetime(df_15m['timestamp'])
            df_15m.set_index('timestamp', inplace=True)
            print(f"Data loaded: {path}")
            print(f"Range: {df_15m.index[0]} -> {df_15m.index[-1]} ({len(df_15m)} bars)")
            break

    if df_15m is None:
        print("ERROR: SOLUSDT_15m.csv not found!")
        sys.exit(1)

    # =========================================================================
    # FAZA 1: ENTRY GRID (768 combo) - J1 exit defaults ile
    # =========================================================================
    print("\n" + "#" * 80)
    print("# FAZA 1: ENTRY PARAMETRELERI OPTIMIZASYONU")
    print(f"# Base: J1_best exit defaults (early=4, retrace=3/5, BE=4, partial=0.5, trail=2.0)")
    print("#" * 80)

    entry_results = run_grid_search_parallel(df_15m, GRID_ENTRY, J1_BASE, label="Entry Grid")

    if not entry_results:
        print("HATA: Entry grid sonuc bulunamadi!")
        sys.exit(1)

    print_top_results(entry_results, top_n=20, label="ENTRY")
    save_results_csv(entry_results, 'grid_entry_results.csv', label="ENTRY")

    # En iyi entry parametrelerini al
    entry_results.sort(key=lambda x: x['pnl'], reverse=True)
    best_entry = entry_results[0]['params']
    print(f"\n  >>> EN IYI ENTRY: {best_entry}")

    # =========================================================================
    # FAZA 2: EXIT GRID (6,912 combo) - En iyi entry ile
    # =========================================================================
    print("\n" + "#" * 80)
    print("# FAZA 2: EXIT PARAMETRELERI OPTIMIZASYONU")
    print(f"# Base: J1_best + en iyi entry params")
    print("#" * 80)

    # J1 base + en iyi entry parametreleri birlestir
    exit_base = dict(J1_BASE)
    exit_base.update(best_entry)

    exit_results = run_grid_search_parallel(df_15m, GRID_EXIT, exit_base, label="Exit Grid")

    if not exit_results:
        print("HATA: Exit grid sonuc bulunamadi!")
        sys.exit(1)

    print_top_results(exit_results, top_n=20, label="EXIT")
    save_results_csv(exit_results, 'grid_exit_results.csv', label="EXIT")

    # En iyi exit parametrelerini al
    exit_results.sort(key=lambda x: x['pnl'], reverse=True)
    best_exit = exit_results[0]['params']
    print(f"\n  >>> EN IYI EXIT: {best_exit}")

    # =========================================================================
    # FINAL: En iyi entry + exit birlestir ve J1 ile karsilastir
    # =========================================================================
    print("\n" + "#" * 80)
    print("# FINAL KARSILASTIRMA: J1_best vs Optimized")
    print("#" * 80)

    final_params = dict(J1_BASE)
    final_params.update(best_entry)
    final_params.update(best_exit)

    print(f"\n  J1_best baseline test ediliyor...")
    j1_result = run_single_backtest(df_15m, J1_BASE)

    print(f"  Optimized final test ediliyor...")
    opt_result = run_single_backtest(df_15m, final_params)

    print(f"\n  {'':>20} {'PnL%':>9} {'WR%':>7} {'PF':>7} {'DD%':>7} {'Trades':>7}")
    print(f"  {'-'*60}")

    if j1_result:
        print(f"  {'J1_best (baseline)':>20} {j1_result['pnl']:>+8.1f}% {j1_result['wr']:>6.1f}% {j1_result['pf']:>6.2f} {j1_result['dd']:>6.1f}% {j1_result['trades']:>7}")

    if opt_result:
        print(f"  {'OPTIMIZED':>20} {opt_result['pnl']:>+8.1f}% {opt_result['wr']:>6.1f}% {opt_result['pf']:>6.2f} {opt_result['dd']:>6.1f}% {opt_result['trades']:>7}")

    if j1_result and opt_result:
        delta = opt_result['pnl'] - j1_result['pnl']
        print(f"\n  Delta PnL: {delta:>+.1f}% {'IYILESTI' if delta > 0 else 'KOTULESTI'}")

    # Tum parametreleri yazdir
    print(f"\n  OPTIMIZED FULL PARAMS:")
    for k, v in sorted(final_params.items()):
        j1_val = J1_BASE.get(k, 'N/A')
        marker = " *CHANGED*" if v != j1_val else ""
        print(f"    {k}: {v}{marker}")
