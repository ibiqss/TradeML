"""
Walk-Forward Validation — Overfitting Testi
=============================================
Veriyi %70 train / %30 test olarak böler.
Aynı parametrelerle her iki dönemde backtest çalıştırır.
Train ve Test performansını karşılaştırarak overfitting'i tespit eder.

Kullanım:
    python analysis/walk_forward.py
    python analysis/walk_forward.py --split 0.6   # %60 train / %40 test
"""

import sys
import io
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(__file__))
from optimized_backtest import OptimizedBacktest


def load_params(path: str = "analysis/optimization_results.json") -> dict:
    """Load best params from optimization results."""
    alt_paths = [
        path,
        os.path.join(os.path.dirname(__file__), "optimization_results.json"),
    ]
    for p in alt_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("best_params", {})
    raise FileNotFoundError(f"optimization_results.json bulunamadı!")


def _stress_params(params: dict) -> dict:
    """Stress scenario: harsher execution assumptions."""
    run_params = params.copy()
    run_params["slippage"] = min(float(run_params.get("slippage", 0.0005)) * 2.0, 0.005)
    run_params["fee_rate"] = float(run_params.get("fee_rate", 0.001)) * 1.5
    run_params["spread_bps"] = float(run_params.get("spread_bps", 1.5)) * 1.5
    run_params["entry_latency_bars"] = max(
        1, int(run_params.get("entry_latency_bars", 0))
    )
    return run_params


def run_backtest(df: pd.DataFrame, params: dict, label: str) -> dict:
    """Run backtest on given data with given params, return metrics."""
    run_params = params.copy()
    if "volume_mult" in run_params:
        run_params["volume_mult_long"] = run_params["volume_mult"]
        run_params["volume_mult_short"] = run_params["volume_mult"]
        run_params.pop("volume_mult", None)
    run_params["enable_longs"] = bool(run_params.get("enable_longs", 1))
    run_params["fixed_size_mode"] = True

    bt = OptimizedBacktest(**run_params)
    res = bt.run(df)

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(
        f"  Dönem     : {df.index.min().strftime('%Y-%m-%d')} → {df.index.max().strftime('%Y-%m-%d')} ({len(df)} mum, {(df.index.max() - df.index.min()).days} gün)"
    )
    print(f"  Fiyat     : ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"  Trades    : {res['total_trades']}")
    print(f"  Win Rate  : {res['win_rate']:.1f}%")
    print(f"  PnL       : {res['total_pnl_pct']:+.1f}%")
    print(f"  Max DD    : {res['max_drawdown']:.1f}%")
    print(f"  Sharpe    : {res.get('sharpe_ratio', 0):.2f}")
    print(f"  Profit F. : {res.get('profit_factor', 0):.2f}")
    print(f"  Final $   : ${res.get('final_capital', 100):.2f}")

    return res


def walk_forward_validation(split_ratio: float = 0.70):
    """Run walk-forward validation with given train/test split."""

    # Load data
    data_path = "data/historical/SOLUSDT_15m.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(os.path.dirname(__file__), "..", data_path)

    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)

    print(f"Veri yüklendi: {len(df)} mum | {df.index.min()} → {df.index.max()}")

    # Load params
    params = load_params()
    print(f"Parametreler yüklendi: optimization_results.json")

    # Split data
    split_idx = int(len(df) * split_ratio)
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()

    train_days = (df_train.index.max() - df_train.index.min()).days
    test_days = (df_test.index.max() - df_test.index.min()).days

    print(f"\n📊 VERİ BÖLME:")
    print(
        f"  Train: {len(df_train)} mum ({train_days} gün) | {df_train.index.min().strftime('%Y-%m-%d')} → {df_train.index.max().strftime('%Y-%m-%d')}"
    )
    print(
        f"  Test : {len(df_test)} mum ({test_days} gün) | {df_test.index.min().strftime('%Y-%m-%d')} → {df_test.index.max().strftime('%Y-%m-%d')}"
    )

    # Run FULL period
    res_full = run_backtest(df, params, "📈 FULL PERIOD (tüm veri)")

    # Run TRAIN period
    res_train = run_backtest(
        df_train, params, f"🏋️ TRAIN ({int(split_ratio * 100)}% | {train_days} gün)"
    )

    # Run TEST period (unseen data)
    res_test = run_backtest(
        df_test,
        params,
        f"🧪 TEST ({int((1 - split_ratio) * 100)}% | {test_days} gün — HİÇ GÖRMEDİĞİ VERİ)",
    )

    # Run TEST stress scenario (execution friction stress test)
    res_test_stress = run_backtest(
        df_test,
        _stress_params(params),
        f"🧪 TEST STRESS ({int((1 - split_ratio) * 100)}% | harsher fill model)",
    )

    # === COMPARISON TABLE ===
    print(f"\n\n{'=' * 70}")
    print(f"  WALK-FORWARD KARŞILAŞTIRMA")
    print(f"{'=' * 70}")

    metrics = [
        "total_trades",
        "win_rate",
        "total_pnl_pct",
        "max_drawdown",
        "sharpe_ratio",
        "profit_factor",
    ]
    labels = ["Trades", "Win Rate %", "PnL %", "Max DD %", "Sharpe", "Profit Factor"]

    print(
        f"  {'Metrik':<16} {'Full':>12} {'Train':>12} {'Test':>12} {'Test/Train':>12}"
    )
    print(f"  {'-' * 16} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12}")

    degradation_warnings = []

    for metric, label in zip(metrics, labels):
        full_val = res_full.get(metric, 0)
        train_val = res_train.get(metric, 0)
        test_val = res_test.get(metric, 0)

        # Calculate ratio (test/train performance)
        if train_val != 0 and metric not in ["max_drawdown"]:
            ratio = test_val / train_val
            ratio_str = f"{ratio:.2f}x"
        elif metric == "max_drawdown" and train_val != 0:
            ratio = test_val / train_val
            ratio_str = f"{ratio:.2f}x"
        else:
            ratio = 0
            ratio_str = "N/A"

        print(
            f"  {label:<16} {full_val:>12.1f} {train_val:>12.1f} {test_val:>12.1f} {ratio_str:>12}"
        )

        # Track degradation
        if metric == "win_rate" and test_val < train_val * 0.8:
            degradation_warnings.append(
                f"⚠️  Win Rate {train_val:.1f}% → {test_val:.1f}% (>{20}% düşüş)"
            )
        if metric == "sharpe_ratio" and test_val < train_val * 0.5:
            degradation_warnings.append(
                f"⚠️  Sharpe {train_val:.2f} → {test_val:.2f} (>{50}% düşüş)"
            )
        if metric == "max_drawdown" and test_val > train_val * 2:
            degradation_warnings.append(
                f"⚠️  DD {train_val:.1f}% → {test_val:.1f}% (2x+ artış)"
            )

    # Annualized PnL comparison
    train_daily = res_train.get("total_pnl_pct", 0) / max(train_days, 1)
    test_daily = res_test.get("total_pnl_pct", 0) / max(test_days, 1)

    print(
        f"\n  {'Günlük PnL %':<16} {'':>12} {train_daily:>12.2f} {test_daily:>12.2f} ",
        end="",
    )
    if train_daily > 0:
        print(f"{test_daily / train_daily:>11.2f}x")
    else:
        print(f"{'N/A':>12}")

    # Trade frequency
    train_freq = res_train.get("total_trades", 0) / max(train_days, 1)
    test_freq = res_test.get("total_trades", 0) / max(test_days, 1)

    print(
        f"  {'Trade/Gün':<16} {'':>12} {train_freq:>12.2f} {test_freq:>12.2f} ", end=""
    )
    if train_freq > 0:
        print(f"{test_freq / train_freq:>11.2f}x")
    else:
        print(f"{'N/A':>12}")

    stress_pnl = res_test_stress.get("total_pnl_pct", 0)
    stress_dd = res_test_stress.get("max_drawdown", 0)
    print(f"\n  Stress PnL % : {stress_pnl:+.1f}%")
    print(f"  Stress DD %  : {stress_dd:.1f}%")

    # === VERDICT ===
    print(f"\n\n{'=' * 70}")
    print(f"  SONUÇ")
    print(f"{'=' * 70}")

    if degradation_warnings:
        print(f"\n  ⚠️  UYARILAR:")
        for w in degradation_warnings:
            print(f"    {w}")

    # Overall verdict
    test_wr = res_test.get("win_rate", 0)
    train_wr = res_train.get("win_rate", 0)
    test_sharpe = res_test.get("sharpe_ratio", 0)
    train_sharpe = res_train.get("sharpe_ratio", 0)
    test_pnl = res_test.get("total_pnl_pct", 0)
    test_trades = res_test.get("total_trades", 0)

    if test_trades < 10:
        verdict = "❌ BAŞARISIZ"
        detail = (
            "Test döneminde yeterli trade yok — strateji sadece train dönemine özgü"
        )
    elif test_pnl <= 0:
        verdict = "❌ OVERFİT"
        detail = "Test döneminde zarar — strateji geçmiş veriye aşırı uymuş"
    elif test_wr < train_wr * 0.7:
        verdict = "⚠️  ZAYIF"
        detail = f"Win rate ciddi düşüş gösteriyor ({train_wr:.0f}% → {test_wr:.0f}%)"
    elif test_sharpe < 1.0:
        verdict = "⚠️  RİSKLİ"
        detail = f"Test Sharpe düşük ({test_sharpe:.2f}) — risk/ödül dengesi zayıf"
    elif test_wr >= train_wr * 0.85 and test_sharpe >= train_sharpe * 0.5:
        verdict = "✅ SAĞLAM"
        detail = "Strateji görünmeyen veride de tutarlı performans gösteriyor!"
    else:
        verdict = "⚡ KABUL EDİLEBİLİR"
        detail = "Test performansı makul ama train'e göre düşüş var"

    print(f"\n  {verdict}: {detail}")
    print(f"\n{'=' * 70}")

    return {
        "full": res_full,
        "train": res_train,
        "test": res_test,
        "test_stress": res_test_stress,
        "verdict": verdict,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Walk-Forward Validation")
    parser.add_argument(
        "--split",
        type=float,
        default=0.70,
        help="Train/test split ratio (default: 0.70 = 70%% train)",
    )
    args = parser.parse_args()

    walk_forward_validation(split_ratio=args.split)
