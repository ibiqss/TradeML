# -*- coding: utf-8 -*-
"""
Indicator Discoverer — Genetic search for best indicator combinations.
======================================================================
Searches over indicator type + parameter combinations to find the
strategy with the best out-of-sample backtest performance.

Usage:
    python ml/indicator_discoverer.py --symbol SOL
    python ml/indicator_discoverer.py --symbol BTC --generations 30
"""
from __future__ import annotations

import sys
import io
import json
import logging
import random
import time
import argparse
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from ml.indicator_signals import compute_combo_signals
from multiprocessing import Pool, cpu_count

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# =============================================================================
# SEARCH SPACE
# =============================================================================

TREND_OPTIONS = ["ema", "macd", "sma_cross"]
MOMENTUM_OPTIONS = ["rsi", "stoch", "cci", "williams_r", "mfi"]
VOLATILITY_OPTIONS = ["wae", "adx", "bb_squeeze", "atr_ratio"]

PARAM_RANGES = {
    # Trend
    "trend_period":         (20, 300, "int"),
    # Momentum
    "momentum_period":      (7, 21, "int"),
    "momentum_threshold":   (25.0, 45.0, "float"),
    # Volatility
    "volatility_threshold": (15.0, 35.0, "float"),
    # Volume
    "use_volume":           (0, 1, "int"),   # 0=False, 1=True
    "volume_mult":          (1.2, 3.0, "float"),
    # SL/TP
    "sl_atr_mult":          (1.5, 4.5, "float"),
    "tp_atr_mult":          (1.4, 3.5, "float"),
    # Position management
    "max_bars":             (12, 48, "int"),
}

CATEGORICAL_PARAMS = {
    "trend": TREND_OPTIONS,
    "momentum": MOMENTUM_OPTIONS,
    "volatility": VOLATILITY_OPTIONS,
}


# =============================================================================
# COMBO DATACLASS
# =============================================================================

@dataclass
class IndicatorCombo:
    """One candidate indicator combination with parameters."""
    trend: str
    momentum: str
    volatility: str
    trend_period: int
    momentum_period: int
    momentum_threshold: float
    volatility_threshold: float
    use_volume: bool
    volume_mult: float
    sl_atr_mult: float
    tp_atr_mult: float
    max_bars: int

    def to_dict(self) -> dict:
        return {
            "trend": self.trend,
            "momentum": self.momentum,
            "volatility": self.volatility,
            "trend_period": self.trend_period,
            "momentum_period": self.momentum_period,
            "momentum_threshold": self.momentum_threshold,
            "volatility_threshold": self.volatility_threshold,
            "use_volume": self.use_volume,
            "volume_mult": self.volume_mult,
            "sl_atr_mult": self.sl_atr_mult,
            "tp_atr_mult": self.tp_atr_mult,
            "max_bars": self.max_bars,
        }

    @classmethod
    def random(cls, rng: random.Random) -> "IndicatorCombo":
        """Generate a random combo."""
        return cls(
            trend=rng.choice(TREND_OPTIONS),
            momentum=rng.choice(MOMENTUM_OPTIONS),
            volatility=rng.choice(VOLATILITY_OPTIONS),
            trend_period=rng.randint(20, 300),
            momentum_period=rng.randint(7, 21),
            momentum_threshold=round(rng.uniform(25.0, 45.0), 1),
            volatility_threshold=round(rng.uniform(15.0, 35.0), 1),
            use_volume=rng.random() > 0.5,
            volume_mult=round(rng.uniform(1.2, 3.0), 2),
            sl_atr_mult=round(rng.uniform(1.5, 4.5), 2),
            tp_atr_mult=round(rng.uniform(1.4, 3.5), 2),
            max_bars=rng.randint(12, 48),
        )

    def mutate(self, rng: random.Random, mutation_rate: float = 0.3) -> "IndicatorCombo":
        """Return a mutated copy of this combo."""
        d = self.to_dict()

        # Categorical mutations
        for key, options in CATEGORICAL_PARAMS.items():
            if rng.random() < mutation_rate:
                d[key] = rng.choice(options)

        # Numeric mutations
        for key, (lo, hi, typ) in PARAM_RANGES.items():
            if rng.random() < mutation_rate:
                if typ == "int":
                    d[key] = rng.randint(int(lo), int(hi))
                else:
                    d[key] = round(rng.uniform(lo, hi), 2)

        d["use_volume"] = bool(d["use_volume"])
        return IndicatorCombo(**d)


@dataclass
class EvalResult:
    """Backtest result for one combo."""
    combo: IndicatorCombo
    sharpe: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    total_pnl_pct: float = 0.0
    max_drawdown: float = 0.0
    profit_factor: float = 0.0
    composite_score: float = -999.0

    def label(self) -> str:
        c = self.combo
        return f"{c.trend}+{c.momentum}+{c.volatility}{'+vol' if c.use_volume else ''}"


# =============================================================================
# SCORING
# =============================================================================

def _composite_score(
    sharpe: float,
    win_rate: float,
    profit_factor: float,
    max_drawdown: float,
    total_trades: int,
    total_pnl_pct: float,
    min_trades: int = 30,
    max_trades: int = 500,
) -> float:
    """Compute composite score from backtest metrics."""
    if total_trades < min_trades:
        return -10.0 - (min_trades - total_trades) * 0.1

    # Penalize excessive trades (fee drain)
    if total_trades > max_trades:
        trade_penalty = -0.05 * (total_trades - max_trades) / max_trades
    else:
        trade_penalty = 0.0

    # PnL must be positive for a viable strategy
    if total_pnl_pct < 0:
        return -5.0 + total_pnl_pct / 100.0 + trade_penalty

    # Normalize components
    sharpe_score = np.clip(sharpe, -2, 5) / 5          # 0-1
    wr_score = np.clip(win_rate - 40, 0, 30) / 30      # 0-1 (above 40%)
    pf_score = np.clip(profit_factor - 1, 0, 3) / 3    # 0-1 (above 1.0)
    dd_score = np.clip(1 - max_drawdown / 100, 0, 1)   # 0-1 (lower DD better)
    pnl_score = np.clip(total_pnl_pct / 200, 0, 1)     # 0-1 (up to 200%)

    # Weighted sum
    score = (
        0.25 * sharpe_score
        + 0.15 * wr_score
        + 0.15 * pf_score
        + 0.15 * dd_score
        + 0.30 * pnl_score
    ) + trade_penalty
    return round(float(score), 6)


# =============================================================================
# BACKTEST RUNNER
# =============================================================================

def _run_backtest(
    df: pd.DataFrame,
    combo: IndicatorCombo,
    initial_capital: float = 100.0,
    risk_per_trade: float = 0.02,
    leverage: int = 10,
    fee_rate: float = 0.001,
    slippage: float = 0.0005,
) -> Optional[dict]:
    """Run backtest for one combo on given data."""
    from analysis.optimized_backtest import OptimizedBacktest

    try:
        signals = compute_combo_signals(df, combo.to_dict())
        # Convert to timestamp-keyed dict (only non-None entries)
        signals_dict = {
            ts: sig
            for ts, sig in signals.items()
            if sig is not None
        }

        if len(signals_dict) < 10:
            return None

        bt = OptimizedBacktest(
            initial_capital=initial_capital,
            risk_per_trade=risk_per_trade,
            leverage=leverage,
            sl_atr_mult=combo.sl_atr_mult,
            tp_atr_mult=combo.tp_atr_mult,
            max_bars=combo.max_bars,
            fee_rate=fee_rate,
            slippage=slippage,
            slippage_model="fixed",
            dual_hit_policy="conservative",
            spread_bps=1.5,
            funding_rate_per_8h=0.0001,
            fixed_size_mode=True,
        )
        bt._external_signals = signals_dict
        result = bt.run(df)

        if isinstance(result, dict) and "error" in result:
            return None
        if result.get("total_trades", 0) < 1:
            return None
        return result

    except Exception as e:
        return None


# --- Module-level globals for multiprocessing workers ---
_WORKER_DF: Optional[pd.DataFrame] = None
_WORKER_CFG: Optional[dict] = None


def _init_worker(df_bytes: bytes, cfg: dict) -> None:
    """Initialize worker with shared data."""
    global _WORKER_DF, _WORKER_CFG
    import pickle
    _WORKER_DF = pickle.loads(df_bytes)
    _WORKER_CFG = cfg


def _worker_evaluate(combo_dict: dict) -> dict:
    """Worker function: evaluate one combo. Returns result dict."""
    warnings.filterwarnings("ignore")
    combo = IndicatorCombo(**combo_dict)
    cfg = _WORKER_CFG or {}
    result = _run_backtest(
        _WORKER_DF, combo,
        initial_capital=cfg.get("initial_capital", 100.0),
        leverage=cfg.get("leverage", 10),
    )
    if result is None:
        return {"combo": combo_dict, "valid": False}

    return {
        "combo": combo_dict,
        "valid": True,
        "sharpe": float(result.get("sharpe_ratio", 0.0)),
        "win_rate": float(result.get("win_rate", 0.0)),
        "total_trades": result.get("total_trades", 0),
        "total_pnl_pct": float(result.get("total_pnl_pct", 0.0)),
        "max_drawdown": float(result.get("max_drawdown", 100.0)),
        "profit_factor": float(result.get("profit_factor", 0.0)),
    }



def _evaluate(
    df_oos: pd.DataFrame,
    combo: IndicatorCombo,
    initial_capital: float = 100.0,
    leverage: int = 10,
    min_trades: int = 50,
) -> EvalResult:
    """Evaluate a combo on OOS data."""
    result = _run_backtest(df_oos, combo, initial_capital=initial_capital, leverage=leverage)

    if result is None:
        return EvalResult(combo=combo)

    trades = result.get("total_trades", 0)
    sharpe = float(result.get("sharpe_ratio", 0.0))
    wr = float(result.get("win_rate", 0.0))
    pf = float(result.get("profit_factor", 0.0))
    dd = float(result.get("max_drawdown", 100.0))
    pnl = float(result.get("total_pnl_pct", 0.0))

    score = _composite_score(sharpe, wr, pf, dd, trades, min_trades)

    return EvalResult(
        combo=combo,
        sharpe=sharpe,
        win_rate=wr,
        total_trades=trades,
        total_pnl_pct=pnl,
        max_drawdown=dd,
        profit_factor=pf,
        composite_score=score,
    )


# =============================================================================
# GENETIC SEARCH
# =============================================================================

class IndicatorDiscoverer:
    """Genetic search over indicator combinations."""

    def __init__(
        self,
        *,
        population_size: int = 40,
        generations: int = 20,
        elite_keep: int = 5,
        mutation_rate: float = 0.3,
        oos_fraction: float = 0.3,
        min_trades: int = 50,
        leverage: int = 10,
        initial_capital: float = 1000.0,
        deploy_path: str = "analysis/strategy_rules.json",
        seed: int = 42,
        fixed_size_mode: bool = True,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.elite_keep = elite_keep
        self.mutation_rate = mutation_rate
        self.oos_fraction = oos_fraction
        self.min_trades = min_trades
        self.leverage = leverage
        self.initial_capital = initial_capital
        self.deploy_path = Path(ROOT) / deploy_path
        self.rng = random.Random(seed)

    def _split_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split into train (IS) and test (OOS) portions."""
        split_idx = int(len(df) * (1 - self.oos_fraction))
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    def _initial_population(self) -> list[IndicatorCombo]:
        """Generate initial random population."""
        return [IndicatorCombo.random(self.rng) for _ in range(self.population_size)]

    def _select_parents(self, ranked: list[EvalResult]) -> list[IndicatorCombo]:
        """Tournament selection — pick top half as parents."""
        return [r.combo for r in ranked[:max(self.elite_keep, len(ranked) // 2)]]

    def _crossover(self, parent_a: IndicatorCombo, parent_b: IndicatorCombo) -> IndicatorCombo:
        """Single-point crossover between two parents."""
        a = parent_a.to_dict()
        b = parent_b.to_dict()
        keys = list(a.keys())
        cut = self.rng.randint(1, len(keys) - 1)
        child_dict = {k: (a[k] if i < cut else b[k]) for i, k in enumerate(keys)}
        child_dict["use_volume"] = bool(child_dict["use_volume"])
        return IndicatorCombo(**child_dict)

    def _next_generation(
        self, parents: list[IndicatorCombo], elite: list[IndicatorCombo]
    ) -> list[IndicatorCombo]:
        """Build next generation from elite + crossover + mutation."""
        new_pop: list[IndicatorCombo] = list(elite)

        while len(new_pop) < self.population_size:
            if len(parents) >= 2 and self.rng.random() > 0.3:
                a, b = self.rng.sample(parents, 2)
                child = self._crossover(a, b)
            else:
                child = self.rng.choice(parents)

            if self.rng.random() < 0.8:
                child = child.mutate(self.rng, self.mutation_rate)
            new_pop.append(child)

        return new_pop

    def run(self, df: pd.DataFrame) -> Optional[EvalResult]:
        """Run full genetic search with multiprocessing. Returns best result."""
        import pickle

        t0 = time.perf_counter()
        _, df_oos = self._split_data(df)

        n_workers = min(14, max(1, cpu_count() - 1))
        logger.info(f"OOS data: {len(df_oos):,} bars ({df_oos.index[0]} → {df_oos.index[-1]})")
        logger.info(f"Population: {self.population_size} | Generations: {self.generations} | Workers: {n_workers}")

        # Serialize OOS data once for workers
        df_bytes = pickle.dumps(df_oos)
        worker_cfg = {"initial_capital": self.initial_capital, "leverage": self.leverage}

        # Fitness cache
        cache: dict[str, EvalResult] = {}

        def _cache_key(combo: IndicatorCombo) -> str:
            d = combo.to_dict()
            # Round floats to avoid near-duplicates
            for k, v in d.items():
                if isinstance(v, float):
                    d[k] = round(v, 2)
            return json.dumps(d, sort_keys=True)

        population = self._initial_population()
        best_ever: Optional[EvalResult] = None

        for gen in range(self.generations):
            gen_t0 = time.perf_counter()

            # Split into cached vs uncached
            to_eval: list[tuple[int, IndicatorCombo]] = []
            results: list[Optional[EvalResult]] = [None] * len(population)

            for i, combo in enumerate(population):
                key = _cache_key(combo)
                if key in cache:
                    results[i] = cache[key]
                else:
                    to_eval.append((i, combo))

            # Evaluate uncached combos in parallel
            if to_eval:
                combo_dicts = [combo.to_dict() for _, combo in to_eval]
                with Pool(
                    processes=n_workers,
                    initializer=_init_worker,
                    initargs=(df_bytes, worker_cfg),
                ) as pool:
                    raw_results = pool.map(_worker_evaluate, combo_dicts)

                for (idx, combo), raw in zip(to_eval, raw_results):
                    if raw.get("valid"):
                        score = _composite_score(
                            raw["sharpe"], raw["win_rate"], raw["profit_factor"],
                            raw["max_drawdown"], raw["total_trades"],
                            raw["total_pnl_pct"], self.min_trades,
                        )
                        ev = EvalResult(
                            combo=combo,
                            sharpe=raw["sharpe"],
                            win_rate=raw["win_rate"],
                            total_trades=raw["total_trades"],
                            total_pnl_pct=raw["total_pnl_pct"],
                            max_drawdown=raw["max_drawdown"],
                            profit_factor=raw["profit_factor"],
                            composite_score=score,
                        )
                    else:
                        ev = EvalResult(combo=combo)
                    results[idx] = ev
                    cache[_cache_key(combo)] = ev

            # Rank
            valid_results = [r for r in results if r is not None]
            valid_results.sort(key=lambda r: r.composite_score, reverse=True)
            best_gen = valid_results[0]

            if best_ever is None or best_gen.composite_score > best_ever.composite_score:
                best_ever = best_gen

            cached_count = len(population) - len(to_eval)
            gen_elapsed = time.perf_counter() - gen_t0
            logger.info(
                f"Gen {gen+1:02d}/{self.generations} | "
                f"Best: {best_gen.label()} | "
                f"Score: {best_gen.composite_score:.4f} | "
                f"PnL: {best_gen.total_pnl_pct:+.1f}% | "
                f"Sharpe: {best_gen.sharpe:.2f} | "
                f"WR: {best_gen.win_rate:.1f}% | "
                f"Trades: {best_gen.total_trades} | "
                f"Cache: {cached_count}/{len(population)} | "
                f"{gen_elapsed:.1f}s"
            )

            # Next generation
            elite = [r.combo for r in valid_results[:self.elite_keep]]
            parents = self._select_parents(valid_results)
            population = self._next_generation(parents, elite)

        elapsed = time.perf_counter() - t0
        logger.info(f"\nSearch complete in {elapsed:.1f}s | Cache size: {len(cache)}")

        if best_ever is not None and best_ever.composite_score > -5.0:
            self._deploy(best_ever, df_oos)
        else:
            logger.warning("No valid strategy found — not deploying")

        return best_ever

    def _deploy(self, result: EvalResult, df_oos: pd.DataFrame) -> None:
        """Save best combo to strategy_rules.json."""
        from datetime import datetime, timezone

        combo_dict = result.combo.to_dict()
        strategy_data = {
            "strategy_type": "indicator_combo",
            "combo": combo_dict,
            "diagnostics": {
                "sharpe": result.sharpe,
                "win_rate": result.win_rate,
                "total_trades": result.total_trades,
                "total_pnl_pct": result.total_pnl_pct,
                "max_drawdown": result.max_drawdown,
                "profit_factor": result.profit_factor,
                "composite_score": result.composite_score,
                "oos_bars": len(df_oos),
                "oos_start": str(df_oos.index[0]),
                "oos_end": str(df_oos.index[-1]),
            },
            "meta": {
                "auto_generated": True,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "pipeline": "indicator_discoverer",
            },
        }

        self.deploy_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.deploy_path.with_suffix(".json.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(strategy_data, f, indent=2, ensure_ascii=False)
            tmp.replace(self.deploy_path)
            logger.info(f"✅ Deployed to {self.deploy_path}")
            logger.info(f"   Strategy: {result.label()}")
            logger.info(f"   Score: {result.composite_score:.4f} | Sharpe: {result.sharpe:.2f} | WR: {result.win_rate:.1f}%")
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass


# =============================================================================
# DATA LOADER
# =============================================================================

def _load_data(symbol: str) -> pd.DataFrame:
    """Load OHLCV data for symbol."""
    data_dir = ROOT / "data"
    hist_dir = data_dir / "historical"
    candidates = [
        hist_dir / f"{symbol}USDT_15m.parquet",
        hist_dir / f"{symbol}USDT_15m.csv",
        hist_dir / f"{symbol}_15m.parquet",
        data_dir / f"{symbol}USDT_15m.parquet",
        data_dir / f"{symbol}_15m.parquet",
        data_dir / f"{symbol}USDT_15m.csv",
    ]
    for path in candidates:
        if path.exists():
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()
            logger.info(f"Loaded {len(df):,} bars from {path.name}")
            return df

    # Try fetching via existing data fetcher
    try:
        from data.fetcher import fetch_ohlcv
        df = fetch_ohlcv(f"{symbol}USDT", "15m")
        logger.info(f"Fetched {len(df):,} bars for {symbol}USDT")
        return df
    except Exception as e:
        raise FileNotFoundError(
            f"No data found for {symbol}. Tried: {[str(p) for p in candidates]}"
        ) from e


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Indicator Combination Discoverer")
    parser.add_argument("--symbol", default="SOL", help="Trading symbol (e.g. SOL, BTC)")
    parser.add_argument("--generations", type=int, default=20, help="Number of generations")
    parser.add_argument("--population", type=int, default=40, help="Population size")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument("--min-trades", type=int, default=50, help="Minimum trades required")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info(f"INDICATOR DISCOVERER — {args.symbol}USDT")
    logger.info("=" * 70)

    df = _load_data(args.symbol)

    discoverer = IndicatorDiscoverer(
        population_size=args.population,
        generations=args.generations,
        leverage=args.leverage,
        min_trades=args.min_trades,
        seed=args.seed,
    )

    best = discoverer.run(df)

    if best is not None:
        logger.info("\n" + "=" * 70)
        logger.info("BEST STRATEGY FOUND")
        logger.info("=" * 70)
        logger.info(f"  Combination : {best.label()}")
        logger.info(f"  Score       : {best.composite_score:.4f}")
        logger.info(f"  Sharpe      : {best.sharpe:.2f}")
        logger.info(f"  Win Rate    : {best.win_rate:.1f}%")
        logger.info(f"  Trades      : {best.total_trades}")
        logger.info(f"  PnL         : {best.total_pnl_pct:.1f}%")
        logger.info(f"  Max DD      : {best.max_drawdown:.1f}%")
        logger.info(f"  Profit Factor: {best.profit_factor:.2f}")
        logger.info("\n  Parameters:")
        for k, v in best.combo.to_dict().items():
            logger.info(f"    {k}: {v}")
    else:
        logger.warning("No valid strategy found")
        sys.exit(1)


if __name__ == "__main__":
    main()
