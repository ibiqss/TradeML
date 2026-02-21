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
import base64
import warnings
import re
import pickle
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore", category=FutureWarning)

if __name__ == "__main__" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="replace",
    )

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from ml.indicator_signals import compute_combo_signals
from ml.regime_detector import ALL_REGIMES, RegimeDetector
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

TREND_OPTIONS = ["ema", "macd", "sma_cross", "ema_cross", "hull_cross", "ema_ribbon", "supertrend", "msb"]
MOMENTUM_OPTIONS = ["rsi", "stoch", "cci", "williams_r", "mfi", "stochrsi", "vwap_dev", "cvd", "oi_delta", "funding"]
VOLATILITY_OPTIONS = ["wae", "adx", "bb_squeeze", "atr_ratio", "keltner", "chop", "order_block", "fvg", "liq_sweep"]
ENTRY_LOGIC_OPTIONS = ["all", "trend_pair_or", "two_of_three"]

PARAM_RANGES = {
    # Trend
    "trend_period": (8, 120, "int"),
    # Momentum
    "momentum_period": (5, 21, "int"),
    "momentum_threshold": (25.0, 45.0, "float"),
    # Volatility
    "volatility_threshold": (15.0, 35.0, "float"),
    "short_volatility_mult": (1.0, 1.8, "float"),
    # Volume
    "use_volume": (0, 1, "int"),  # 0=False, 1=True
    "volume_mult": (1.2, 3.0, "float"),
    # SL/TP
    "sl_atr_mult": (1.0, 4.5, "float"),
    "tp_atr_mult": (0.4, 2.0, "float"),
    # Position management
    "max_bars": (4, 36, "int"),
    "trend_lookback": (1, 6, "int"),
    "momentum_lookback": (1, 6, "int"),
    "volatility_lookback": (1, 6, "int"),
    "volume_lookback": (1, 6, "int"),
    "cooldown_bars": (0, 10, "int"),
}

CATEGORICAL_PARAMS = {
    "trend": TREND_OPTIONS,
    "momentum": MOMENTUM_OPTIONS,
    "volatility": VOLATILITY_OPTIONS,
    "entry_logic": ENTRY_LOGIC_OPTIONS,
}

# ML analysis group → GA categorical option mapping
_ML_GROUP_TO_GA = {
    # Trend options
    "ema": ("trend", "ema"),
    "macd": ("trend", "macd"),
    "hull": ("trend", "hull_cross"),
    "ema_ribbon": ("trend", "ema_ribbon"),
    "supertrend": ("trend", "supertrend"),
    "market_structure": ("trend", "msb"),
    # Momentum options
    "rsi": ("momentum", "rsi"),
    "stochastic": ("momentum", "stoch"),
    "cci": ("momentum", "cci"),
    "mfi": ("momentum", "mfi"),
    "stochrsi": ("momentum", "stochrsi"),
    "vwap": ("momentum", "vwap_dev"),
    "cvd": ("momentum", "cvd"),
    # Volatility options
    "wae": ("volatility", "wae"),
    "adx": ("volatility", "adx"),
    "bollinger": ("volatility", "bb_squeeze"),
    "atr": ("volatility", "atr_ratio"),
    "keltner": ("volatility", "keltner"),
    "chop": ("volatility", "chop"),
    "order_block": ("volatility", "order_block"),
    "fvg": ("volatility", "fvg"),
}


def _get_ga_option(group: str) -> tuple[str, str] | None:
    """Map ML analyzer group to GA (category, option) with prefix fallback.

    Returns None if no mapping can be found.
    """
    if group in _ML_GROUP_TO_GA:
        return _ML_GROUP_TO_GA[group]
    # Prefix fallback (>=4 chars): 'stochrsi' → tries 'stoch', etc.
    for key, val in _ML_GROUP_TO_GA.items():
        if len(key) >= 4 and group.startswith(key[:4]):
            return val
    return None


def _load_ml_analysis(analysis_path: Path) -> Optional[dict]:
    """Load ML indicator analysis results if available."""
    if not analysis_path.exists():
        return None
    try:
        with open(analysis_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def _ml_weighted_choices(
    analysis: dict,
    rng: random.Random,
) -> dict[str, str]:
    """Pick trend/momentum/volatility options weighted by ML importance.

    Returns dict like {"trend": "ema", "momentum": "rsi", "volatility": "wae"}
    """
    # Build per-category weighted lists
    category_weights: dict[str, list[tuple[str, float]]] = {
        "trend": [],
        "momentum": [],
        "volatility": [],
    }

    for ranking in analysis.get("indicator_rankings", []):
        group_name = ranking["name"]
        imp = ranking["importance_pct"]
        if group_name in _ML_GROUP_TO_GA:
            cat, option = _ML_GROUP_TO_GA[group_name]
            category_weights[cat].append((option, imp))

    choices = {}
    for cat, cat_options in CATEGORICAL_PARAMS.items():
        weighted = category_weights.get(cat, [])
        if weighted:
            options, weights = zip(*weighted)
            choices[cat] = rng.choices(list(options), weights=list(weights), k=1)[0]
        else:
            choices[cat] = rng.choice(cat_options)

    return choices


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
    short_volatility_mult: float = 1.0
    entry_logic: str = "all"
    trend_lookback: int = 1
    momentum_lookback: int = 1
    volatility_lookback: int = 1
    volume_lookback: int = 1
    cooldown_bars: int = 6

    def to_dict(self) -> dict:
        return {
            "trend": self.trend,
            "momentum": self.momentum,
            "volatility": self.volatility,
            "trend_period": self.trend_period,
            "momentum_period": self.momentum_period,
            "momentum_threshold": self.momentum_threshold,
            "volatility_threshold": self.volatility_threshold,
            "short_volatility_mult": self.short_volatility_mult,
            "use_volume": self.use_volume,
            "volume_mult": self.volume_mult,
            "sl_atr_mult": self.sl_atr_mult,
            "tp_atr_mult": self.tp_atr_mult,
            "max_bars": self.max_bars,
            "entry_logic": self.entry_logic,
            "trend_lookback": self.trend_lookback,
            "momentum_lookback": self.momentum_lookback,
            "volatility_lookback": self.volatility_lookback,
            "volume_lookback": self.volume_lookback,
            "cooldown_bars": self.cooldown_bars,
        }

    @classmethod
    def random(cls, rng: random.Random) -> "IndicatorCombo":
        """Generate a random combo."""
        return cls(
            trend=rng.choice(TREND_OPTIONS),
            momentum=rng.choice(MOMENTUM_OPTIONS),
            volatility=rng.choice(VOLATILITY_OPTIONS),
            trend_period=rng.randint(8, 120),
            momentum_period=rng.randint(5, 21),
            momentum_threshold=round(rng.uniform(25.0, 45.0), 1),
            volatility_threshold=round(rng.uniform(15.0, 35.0), 1),
            short_volatility_mult=round(rng.uniform(1.0, 1.8), 2),
            use_volume=rng.random() > 0.5,
            volume_mult=round(rng.uniform(1.2, 3.0), 2),
            sl_atr_mult=round(rng.uniform(1.0, 4.5), 2),
            tp_atr_mult=round(rng.uniform(0.4, 2.0), 2),
            max_bars=rng.randint(4, 36),
            entry_logic=rng.choice(ENTRY_LOGIC_OPTIONS),
            trend_lookback=rng.randint(1, 6),
            momentum_lookback=rng.randint(1, 6),
            volatility_lookback=rng.randint(1, 6),
            volume_lookback=rng.randint(1, 6),
            cooldown_bars=rng.randint(0, 10),
        )

    def mutate(
        self, rng: random.Random, mutation_rate: float = 0.3
    ) -> "IndicatorCombo":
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
    objective_mode: str = "balanced",
    pnl_cap_pct: float = 2000.0,
    target_trades: int = 0,
    target_trades_band: int = 0,
    trade_target_weight: float = 0.0,
) -> float:
    """Compute composite score from backtest metrics."""
    if total_trades < min_trades:
        return -10.0 - (min_trades - total_trades) * 0.1

    # Penalize excessive trades (fee drain)
    if total_trades > max_trades:
        penalty_k = 0.02 if objective_mode == "growth" else 0.05
        trade_penalty = -penalty_k * (total_trades - max_trades) / max_trades
    else:
        trade_penalty = 0.0

    # PnL must be positive for a viable strategy
    if total_pnl_pct < 0:
        return -5.0 + total_pnl_pct / 100.0 + trade_penalty

    # Normalize components
    sharpe_score = np.clip(sharpe, -2, 5) / 5  # 0-1
    wr_score = np.clip(win_rate - 40, 0, 30) / 30  # 0-1 (above 40%)
    pf_score = np.clip(profit_factor - 1, 0, 3) / 3  # 0-1 (above 1.0)
    dd_score = np.clip(1 - max_drawdown / 100, 0, 1)  # 0-1 (lower DD better)
    pnl_score = np.clip(total_pnl_pct / max(float(pnl_cap_pct), 1.0), 0, 1)

    trade_target_weight = min(max(float(trade_target_weight), 0.0), 0.35)
    trade_freq_score = 0.0
    if int(target_trades) > 0:
        band = (
            int(target_trades_band)
            if int(target_trades_band) > 0
            else max(20, int(target_trades * 0.4))
        )
        dist = abs(int(total_trades) - int(target_trades))
        trade_freq_score = np.clip(1.0 - (dist / max(float(band), 1.0)), 0.0, 1.0)

    if objective_mode == "growth":
        adjusted_pnl_weight = max(0.40, 0.55 - trade_target_weight)
        score = (
            0.15 * sharpe_score
            + 0.05 * wr_score
            + 0.10 * pf_score
            + 0.15 * dd_score
            + adjusted_pnl_weight * pnl_score
            + trade_target_weight * trade_freq_score
        ) + trade_penalty
    else:
        adjusted_pnl_weight = max(0.20, 0.30 - trade_target_weight)
        score = (
            0.25 * sharpe_score
            + 0.15 * wr_score
            + 0.15 * pf_score
            + 0.15 * dd_score
            + adjusted_pnl_weight * pnl_score
            + trade_target_weight * trade_freq_score
        ) + trade_penalty
    return round(float(score), 6)


def _ml_bonus(combo: "IndicatorCombo", analysis: Optional[dict]) -> float:
    """Give a small scoring bonus if combo uses ML-recommended indicators."""
    if analysis is None:
        return 0.0
    recommended = set(analysis.get("recommended_indicators", []))
    if not recommended:
        return 0.0

    bonus = 0.0
    d = combo.to_dict()
    for cat in ["trend", "momentum", "volatility"]:
        option = d.get(cat, "")
        # Reverse map: GA option → ML group
        for ml_group, (ga_cat, ga_option) in _ML_GROUP_TO_GA.items():
            if ga_cat == cat and ga_option == option and ml_group in recommended:
                bonus += 0.015  # Small bonus per recommended indicator
                break
    if d.get("use_volume") and "volume" in recommended:
        bonus += 0.01
    return bonus


# =============================================================================
# SURROGATE MODEL (ML Mentor)
# =============================================================================


def _combo_to_features(combo: IndicatorCombo) -> list[float]:
    """Encode combo as numeric feature vector for surrogate model."""
    d = combo.to_dict()

    # One-hot encode categoricals
    trend_enc = [1.0 if d["trend"] == opt else 0.0 for opt in TREND_OPTIONS]
    mom_enc = [1.0 if d["momentum"] == opt else 0.0 for opt in MOMENTUM_OPTIONS]
    vol_enc = [1.0 if d["volatility"] == opt else 0.0 for opt in VOLATILITY_OPTIONS]
    logic_enc = [
        1.0 if d.get("entry_logic", "all") == opt else 0.0
        for opt in ENTRY_LOGIC_OPTIONS
    ]

    # Normalize numerics to 0-1 range
    numerics = [
        (d["trend_period"] - 8) / 112,
        (d["momentum_period"] - 5) / 16,
        (d["momentum_threshold"] - 25.0) / 20.0,
        (d["volatility_threshold"] - 15.0) / 20.0,
        (float(d.get("short_volatility_mult", 1.0)) - 1.0) / 0.8,
        1.0 if d["use_volume"] else 0.0,
        (d["volume_mult"] - 1.2) / 1.8,
        (d["sl_atr_mult"] - 1.0) / 3.5,
        (d["tp_atr_mult"] - 0.4) / 1.6,
        (d["max_bars"] - 4) / 32,
        (float(d.get("trend_lookback", 1)) - 1.0) / 5.0,
        (float(d.get("momentum_lookback", 1)) - 1.0) / 5.0,
        (float(d.get("volatility_lookback", 1)) - 1.0) / 5.0,
        (float(d.get("volume_lookback", 1)) - 1.0) / 5.0,
        float(d.get("cooldown_bars", 6)) / 10.0,
    ]

    return trend_enc + mom_enc + vol_enc + logic_enc + numerics


SURROGATE_FEATURE_NAMES = (
    [f"trend_{opt}" for opt in TREND_OPTIONS]
    + [f"momentum_{opt}" for opt in MOMENTUM_OPTIONS]
    + [f"volatility_{opt}" for opt in VOLATILITY_OPTIONS]
    + [f"entry_logic_{opt}" for opt in ENTRY_LOGIC_OPTIONS]
    + [
        "trend_period_norm",
        "momentum_period_norm",
        "momentum_threshold_norm",
        "volatility_threshold_norm",
        "short_volatility_mult_norm",
        "use_volume",
        "volume_mult_norm",
        "sl_atr_mult_norm",
        "tp_atr_mult_norm",
        "max_bars_norm",
        "trend_lookback_norm",
        "momentum_lookback_norm",
        "volatility_lookback_norm",
        "volume_lookback_norm",
        "cooldown_bars_norm",
    ]
)


class SurrogateModel:
    """LightGBM regressor that predicts combo score without backtest.

    Trained on real backtest results, acts as a fast proxy (~1ms per prediction)
    to filter out bad combos before expensive backtest (~1s per combo).
    """

    MIN_SAMPLES = 40  # Minimum real evals before surrogate activates

    def __init__(self) -> None:
        self._model: Optional[lgb.LGBMRegressor] = None
        self._X: list[list[float]] = []
        self._y: list[float] = []
        self._is_ready = False

    @property
    def is_ready(self) -> bool:
        return self._is_ready and self._model is not None

    @property
    def sample_count(self) -> int:
        return len(self._y)

    def add_result(self, combo: IndicatorCombo, score: float) -> None:
        """Record a real backtest result for training."""
        self._X.append(_combo_to_features(combo))
        self._y.append(score)

    def train(self) -> None:
        """Retrain surrogate on all collected results."""
        if len(self._y) < self.MIN_SAMPLES:
            return

        x_df = pd.DataFrame(self._X, columns=SURROGATE_FEATURE_NAMES)
        y_arr = np.array(self._y)

        self._model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            num_leaves=15,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
            n_jobs=-1,
        )
        self._model.fit(x_df, y_arr)
        self._is_ready = True

    def predict(self, combos: list[IndicatorCombo]) -> np.ndarray:
        """Predict scores for a batch of combos. Fast (~1ms for 200)."""
        if not self.is_ready:
            return np.zeros(len(combos))
        x_df = pd.DataFrame(
            [_combo_to_features(c) for c in combos],
            columns=SURROGATE_FEATURE_NAMES,
        )
        return self._model.predict(x_df)

    def filter_top_k(
        self,
        candidates: list[IndicatorCombo],
        k: int,
    ) -> list[IndicatorCombo]:
        """Keep only top-K candidates by predicted score."""
        if not self.is_ready or len(candidates) <= k:
            return candidates
        scores = self.predict(candidates)
        top_indices = np.argsort(scores)[-k:]
        return [candidates[i] for i in top_indices]


def _local_search(
    best_combo: IndicatorCombo,
    rng: random.Random,
    n_variants: int = 20,
) -> list[IndicatorCombo]:
    """Generate parameter variants around a good combo for improvement.

    Tries:
    - Small numeric perturbations (±10-20%)
    - Each categorical alternative
    """
    variants: list[IndicatorCombo] = []
    base = best_combo.to_dict()

    categorical_alt_count = sum(
        max(0, len(opts) - 1) for opts in CATEGORICAL_PARAMS.values()
    )
    n_numeric_variants = max(0, n_variants - categorical_alt_count)

    # Numeric perturbations
    for _ in range(n_numeric_variants):
        d = dict(base)
        # Perturb 2-3 numeric params slightly
        n_perturb = rng.randint(2, 3)
        keys_to_perturb = rng.sample(
            list(PARAM_RANGES.keys()), min(n_perturb, len(PARAM_RANGES))
        )
        for key in keys_to_perturb:
            lo, hi, typ = PARAM_RANGES[key]
            current = d[key]
            if typ == "int":
                delta = max(1, int((hi - lo) * 0.15))
                d[key] = max(
                    int(lo), min(int(hi), int(current) + rng.randint(-delta, delta))
                )
            else:
                delta = (hi - lo) * 0.15
                d[key] = round(
                    max(lo, min(hi, current + rng.uniform(-delta, delta))), 2
                )
        d["use_volume"] = bool(d.get("use_volume", False))
        variants.append(IndicatorCombo(**d))

    # Categorical alternatives
    for opt in TREND_OPTIONS:
        if opt != base["trend"]:
            d = dict(base)
            d["trend"] = opt
            d["use_volume"] = bool(d["use_volume"])
            variants.append(IndicatorCombo(**d))
    for opt in MOMENTUM_OPTIONS:
        if opt != base["momentum"]:
            d = dict(base)
            d["momentum"] = opt
            d["use_volume"] = bool(d["use_volume"])
            variants.append(IndicatorCombo(**d))
    for opt in VOLATILITY_OPTIONS:
        if opt != base["volatility"]:
            d = dict(base)
            d["volatility"] = opt
            d["use_volume"] = bool(d["use_volume"])
            variants.append(IndicatorCombo(**d))
    for opt in ENTRY_LOGIC_OPTIONS:
        if opt != base.get("entry_logic", "all"):
            d = dict(base)
            d["entry_logic"] = opt
            d["use_volume"] = bool(d["use_volume"])
            variants.append(IndicatorCombo(**d))

    return variants


# =============================================================================
# BACKTEST RUNNER
# =============================================================================


def _run_backtest(
    df: pd.DataFrame,
    combo: IndicatorCombo,
    initial_capital: float = 100.0,
    risk_per_trade: float = 0.02,
    fixed_size_mode: bool = True,
    leverage: int = 10,
    fee_rate: float = 0.001,
    slippage: float = 0.0005,
) -> Optional[dict]:
    """Run backtest for one combo on given data."""
    from analysis.optimized_backtest import OptimizedBacktest

    try:
        signals = compute_combo_signals(df, combo.to_dict())
        # Convert to timestamp-keyed dict — only keep valid LONG/SHORT strings
        # (compute_combo_signals returns NaN for no-signal bars, NOT None)
        signals_dict = {
            ts: sig
            for ts, sig in signals.items()
            if isinstance(sig, str) and sig in ("LONG", "SHORT")
        }

        if len(signals_dict) < 10:
            return None

        bt = OptimizedBacktest(
            initial_capital=initial_capital,
            risk_per_trade=risk_per_trade,
            leverage=leverage,
            sl_atr_mult=combo.sl_atr_mult,
            tp_atr_mult=combo.tp_atr_mult,
            fee_rate=fee_rate,
            slippage=slippage,
            slippage_model="fixed",
            dual_hit_policy="conservative",
            spread_bps=1.5,
            funding_rate_per_8h=0.0001,
            fixed_size_mode=fixed_size_mode,
            # Phase-1 baseline (hard exits only) to avoid soft-exit overfitting.
            max_bars=21,
            early_bars=0,
            early_pnl_threshold=-999,
            stale_timeout_bars=0,
            stale_min_profit=0.003,
            partial_close_pct=999,
            partial_size=0,
            breakeven_trigger=999,
            trail_start=999,
            retrace_trigger=999,
            retrace_exit_pct=999,
            loss_streak_trades=5,
            loss_streak_pnl_pct=-22,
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
        _WORKER_DF,
        combo,
        initial_capital=cfg.get("initial_capital", 100.0),
        risk_per_trade=cfg.get("risk_per_trade", 0.02),
        fixed_size_mode=cfg.get("fixed_size_mode", True),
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
    risk_per_trade: float = 0.02,
    fixed_size_mode: bool = True,
    objective_mode: str = "balanced",
    pnl_cap_pct: float = 200.0,
    target_trades: int = 0,
    target_trades_band: int = 0,
    trade_target_weight: float = 0.0,
) -> EvalResult:
    """Evaluate a combo on OOS data."""
    result = _run_backtest(
        df_oos,
        combo,
        initial_capital=initial_capital,
        risk_per_trade=risk_per_trade,
        fixed_size_mode=fixed_size_mode,
        leverage=leverage,
    )

    if result is None:
        return EvalResult(combo=combo)

    trades = result.get("total_trades", 0)
    sharpe = float(result.get("sharpe_ratio", 0.0))
    wr = float(result.get("win_rate", 0.0))
    pf = float(result.get("profit_factor", 0.0))
    dd = float(result.get("max_drawdown", 100.0))
    pnl = float(result.get("total_pnl_pct", 0.0))

    score = _composite_score(
        sharpe,
        wr,
        pf,
        dd,
        trades,
        pnl,
        min_trades,
        objective_mode=objective_mode,
        pnl_cap_pct=pnl_cap_pct,
        target_trades=target_trades,
        target_trades_band=target_trades_band,
        trade_target_weight=trade_target_weight,
    )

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
        generations: int = 30,
        elite_keep: int = 5,
        mutation_rate: float = 0.3,
        oos_fraction: float = 0.3,
        min_trades: int = 50,
        leverage: int = 10,
        initial_capital: float = 1000.0,
        deploy_path: str = "analysis/strategy_rules.json",
        active_path: str = "analysis/strategy_active.json",
        candidate_path: str = "analysis/strategy_candidate.json",
        seed: int = 42,
        fixed_size_mode: bool = True,
        gate_min_sharpe: float = 1.2,
        gate_max_drawdown: float = 12.0,
        gate_min_profit_factor: float = 1.25,
        gate_min_trades: int = 80,
        gate_min_trades_ratio: float = 0.75,
        gate_min_trades_floor: int = 20,
        gate_min_pass_rate: float = 0.60,
        gate_holdout_fraction: float = 0.25,
        gate_windows: int = 4,
        gate_min_regimes: int = 2,
        gate_min_sensitivity_pass_rate: float = 0.30,
        gate_sensitivity_variants: int = 12,
        gate_require_benchmark_outperformance: bool = False,
        surrogate_explore_ratio: float = 0.20,
        surrogate_novelty_weight: float = 0.20,
        governance_dir: str = "analysis/discovery_runs",
        objective_mode: str = "balanced",
        pnl_cap_pct: float = 200.0,
        bt_risk_per_trade: float = 0.02,
        bt_fixed_size_mode: bool = True,
        target_trades: int = 0,
        target_trades_band: int = 0,
        trade_target_weight: float = 0.0,
        search_max_drawdown: float = 45.0,
        max_no_improve_gens: int = 10,
        min_generations: int = 12,
        local_search_every_gen: bool = True,
        resume_seed_path: str = "analysis/discovery_runs/progress/latest.json",
        resume_seed_variants: int = 12,
        checkpoint_path: str = "analysis/discovery_runs/checkpoints/latest.json",
        checkpoint_every: int = 1,
        resume_checkpoint_path: str = "",
        auto_resume_checkpoint: bool = False,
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
        self.active_path = Path(ROOT) / active_path
        self.candidate_path = Path(ROOT) / candidate_path
        self.rng = random.Random(seed)

        self.gate_min_sharpe = gate_min_sharpe
        self.gate_max_drawdown = gate_max_drawdown
        self.gate_min_profit_factor = gate_min_profit_factor
        self.gate_min_trades = gate_min_trades
        self.gate_min_trades_ratio = min(max(float(gate_min_trades_ratio), 0.1), 2.0)
        self.gate_min_trades_floor = max(1, int(gate_min_trades_floor))
        self.gate_min_pass_rate = gate_min_pass_rate
        self.gate_holdout_fraction = gate_holdout_fraction
        self.gate_windows = gate_windows
        self.gate_min_regimes = gate_min_regimes
        self.gate_min_sensitivity_pass_rate = min(
            max(float(gate_min_sensitivity_pass_rate), 0.0), 1.0
        )
        self.gate_sensitivity_variants = max(4, int(gate_sensitivity_variants))
        self.gate_require_benchmark_outperformance = bool(
            gate_require_benchmark_outperformance
        )

        self.surrogate_explore_ratio = min(
            max(float(surrogate_explore_ratio), 0.0), 0.5
        )
        self.surrogate_novelty_weight = max(float(surrogate_novelty_weight), 0.0)
        self.governance_dir = Path(ROOT) / governance_dir
        mode = str(objective_mode).strip().lower()
        self.objective_mode = mode if mode in {"balanced", "growth"} else "balanced"
        self.pnl_cap_pct = max(50.0, float(pnl_cap_pct))
        self.bt_risk_per_trade = min(max(float(bt_risk_per_trade), 0.001), 0.50)
        self.bt_fixed_size_mode = bool(bt_fixed_size_mode)
        self.target_trades = max(0, int(target_trades))
        self.target_trades_band = max(0, int(target_trades_band))
        self.trade_target_weight = min(max(float(trade_target_weight), 0.0), 0.35)
        self.search_max_drawdown = max(0.0, float(search_max_drawdown))
        self.max_no_improve_gens = max(1, int(max_no_improve_gens))
        self.min_generations = max(1, int(min_generations))
        self.local_search_every_gen = bool(local_search_every_gen)
        self.resume_seed_path = (
            (Path(ROOT) / resume_seed_path) if str(resume_seed_path).strip() else None
        )
        self.resume_seed_variants = max(0, int(resume_seed_variants))
        self.checkpoint_path = Path(ROOT) / checkpoint_path
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.resume_checkpoint_path = (
            (Path(ROOT) / resume_checkpoint_path)
            if str(resume_checkpoint_path).strip()
            else None
        )
        self.auto_resume_checkpoint = bool(auto_resume_checkpoint)

        from datetime import datetime, timezone

        started = datetime.now(timezone.utc)
        self.run_started_at = started.isoformat()
        self.run_id = started.strftime("%Y%m%dT%H%M%SZ")
        self.progress_path = self.governance_dir / "progress" / f"{self.run_id}.jsonl"
        self.progress_latest_path = self.governance_dir / "progress" / "latest.json"

    @staticmethod
    def _sanitize_label(value: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_+.-]", "_", value)
        return clean[:120]

    @staticmethod
    def _combo_from_dict(payload: Optional[dict]) -> Optional[IndicatorCombo]:
        if not isinstance(payload, dict):
            return None
        try:
            data = dict(payload)
            data["use_volume"] = bool(data.get("use_volume", False))
            data["short_volatility_mult"] = max(
                1.0,
                min(1.8, float(data.get("short_volatility_mult", 1.0))),
            )
            logic = str(data.get("entry_logic", "all")).strip().lower()
            data["entry_logic"] = logic if logic in ENTRY_LOGIC_OPTIONS else "all"
            for key, default, lo, hi in [
                ("trend_lookback", 1, 1, 6),
                ("momentum_lookback", 1, 1, 6),
                ("volatility_lookback", 1, 1, 6),
                ("volume_lookback", 1, 1, 6),
                ("cooldown_bars", 6, 0, 10),
            ]:
                try:
                    value = int(data.get(key, default))
                except Exception:
                    value = default
                data[key] = max(lo, min(hi, value))
            return IndicatorCombo(**data)
        except Exception:
            return None

    def _load_resume_seed_combos(self) -> list[IndicatorCombo]:
        """Load seed combos from previous run artifacts for warm-start."""
        path = self.resume_seed_path
        if path is None or not path.exists():
            return []

        try:
            if path.suffix.lower() == ".jsonl":
                lines = [
                    ln.strip()
                    for ln in path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()
                    if ln.strip()
                ]
                if not lines:
                    return []
                data = json.loads(lines[-1])
            else:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
        except Exception as e:
            logger.warning(f"Resume seed load failed ({path}): {e}")
            return []

        combos: list[IndicatorCombo] = []

        def _collect(maybe_combo: Optional[dict]) -> None:
            combo = self._combo_from_dict(maybe_combo)
            if combo is not None:
                combos.append(combo)

        if isinstance(data, dict):
            _collect(data.get("combo"))

            candidate = data.get("candidate")
            if isinstance(candidate, dict):
                _collect(candidate.get("combo"))

            # Direct progress event shape (jsonl lines)
            best_ever_root = data.get("best_ever")
            best_generation_root = data.get("best_generation")
            if isinstance(best_ever_root, dict):
                _collect(best_ever_root.get("combo"))
            if isinstance(best_generation_root, dict):
                _collect(best_generation_root.get("combo"))

            last_event = data.get("last_event")
            if isinstance(last_event, dict):
                best_ever = last_event.get("best_ever")
                best_generation = last_event.get("best_generation")
                if isinstance(best_ever, dict):
                    _collect(best_ever.get("combo"))
                if isinstance(best_generation, dict):
                    _collect(best_generation.get("combo"))

        # de-dup by full combo dict
        uniq: list[IndicatorCombo] = []
        seen: set[str] = set()
        for c in combos:
            key = json.dumps(c.to_dict(), sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)
        return uniq

    def _resume_seed_population(self) -> list[IndicatorCombo]:
        """Build a seeded initial population around previous best combos."""
        seeds = self._load_resume_seed_combos()
        if not seeds:
            return []

        seeded: list[IndicatorCombo] = []
        seen: set[str] = set()

        def _add(c: IndicatorCombo) -> None:
            key = json.dumps(c.to_dict(), sort_keys=True)
            if key in seen:
                return
            seen.add(key)
            seeded.append(c)

        for c in seeds[:3]:
            _add(c)

        max_seeded = max(1, int(self.population_size * 0.35))
        for c in seeds[:3]:
            variants = _local_search(c, self.rng, n_variants=self.resume_seed_variants)
            for v in variants:
                _add(v)
                if len(seeded) >= max_seeded:
                    break
            if len(seeded) >= max_seeded:
                break

        source = (
            self.resume_seed_path.name if self.resume_seed_path is not None else "n/a"
        )
        logger.info(
            f"Resume seed: loaded {len(seeds)} combos, injected {len(seeded)} entries ({source})"
        )
        return seeded

    def _effective_resume_checkpoint_path(self) -> Optional[Path]:
        if (
            self.resume_checkpoint_path is not None
            and self.resume_checkpoint_path.exists()
        ):
            return self.resume_checkpoint_path
        if self.auto_resume_checkpoint and self.checkpoint_path.exists():
            return self.checkpoint_path
        return None

    def _eval_from_payload(self, payload: Optional[dict]) -> Optional[EvalResult]:
        if not isinstance(payload, dict):
            return None
        combo = self._combo_from_dict(payload.get("combo"))
        if combo is None:
            return None
        return EvalResult(
            combo=combo,
            sharpe=float(payload.get("sharpe", 0.0)),
            win_rate=float(payload.get("win_rate", 0.0)),
            total_trades=int(payload.get("trades", payload.get("total_trades", 0))),
            total_pnl_pct=float(
                payload.get("pnl_pct", payload.get("total_pnl_pct", 0.0))
            ),
            max_drawdown=float(payload.get("max_drawdown", 100.0)),
            profit_factor=float(payload.get("profit_factor", 0.0)),
            composite_score=float(
                payload.get("score", payload.get("composite_score", -999.0))
            ),
        )

    def _load_checkpoint_state(self) -> Optional[dict]:
        path = self._effective_resume_checkpoint_path()
        if path is None:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Checkpoint load failed ({path}): {e}")
            return None

        generation_completed = int(data.get("generation_completed", 0))
        if generation_completed <= 0:
            return None

        pop_raw = data.get("population", [])
        population: list[IndicatorCombo] = []
        if isinstance(pop_raw, list):
            for item in pop_raw:
                combo = self._combo_from_dict(item)
                if combo is not None:
                    population.append(combo)
        if not population:
            return None

        best_ever = self._eval_from_payload(data.get("best_ever"))
        last_improve_gen = int(
            data.get("last_improve_gen", max(0, generation_completed - 1))
        )

        surrogate_raw = data.get("surrogate", {})
        surrogate_x = (
            surrogate_raw.get("X", []) if isinstance(surrogate_raw, dict) else []
        )
        surrogate_y = (
            surrogate_raw.get("y", []) if isinstance(surrogate_raw, dict) else []
        )
        if not isinstance(surrogate_x, list):
            surrogate_x = []
        if not isinstance(surrogate_y, list):
            surrogate_y = []
        if surrogate_x:
            expected_feature_len = len(SURROGATE_FEATURE_NAMES)
            same_len = all(
                isinstance(r, list) and len(r) == expected_feature_len
                for r in surrogate_x
            )
            if not same_len:
                logger.warning(
                    "Checkpoint surrogate feature length mismatch; dropping surrogate state"
                )
                surrogate_x = []
                surrogate_y = []

        rng_state = None
        state_b64 = data.get("rng_state_b64")
        if isinstance(state_b64, str) and state_b64:
            try:
                rng_state = pickle.loads(base64.b64decode(state_b64.encode("ascii")))
            except Exception:
                rng_state = None

        run_id = data.get("run_id")
        run_started_at = data.get("run_started_at")

        logger.info(
            f"Resuming from checkpoint {path} at generation {generation_completed}/{self.generations}"
        )
        return {
            "generation_completed": generation_completed,
            "population": population,
            "best_ever": best_ever,
            "last_improve_gen": last_improve_gen,
            "surrogate_x": surrogate_x,
            "surrogate_y": surrogate_y,
            "rng_state": rng_state,
            "run_id": str(run_id) if run_id else None,
            "run_started_at": str(run_started_at) if run_started_at else None,
            "path": str(path),
        }

    def _checkpoint_run_path(self) -> Path:
        return self.governance_dir / "checkpoints" / f"{self.run_id}.json"

    def _save_checkpoint(
        self,
        *,
        generation_completed: int,
        total_generations: int,
        population: list[IndicatorCombo],
        best_ever: Optional[EvalResult],
        surrogate: "SurrogateModel",
        last_improve_gen: int,
    ) -> None:
        from datetime import datetime, timezone

        try:
            rng_state_b64 = base64.b64encode(pickle.dumps(self.rng.getstate())).decode(
                "ascii"
            )
        except Exception:
            rng_state_b64 = ""

        payload = {
            "run_id": self.run_id,
            "run_started_at": self.run_started_at,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "generation_completed": int(generation_completed),
            "total_generations": int(total_generations),
            "last_improve_gen": int(last_improve_gen),
            "best_ever": self._result_payload(best_ever),
            "population": [c.to_dict() for c in population],
            "surrogate": {
                "sample_count": int(surrogate.sample_count),
                "X": surrogate._X,
                "y": surrogate._y,
            },
            "rng_state_b64": rng_state_b64,
        }

        self._write_json_atomic(self.checkpoint_path, payload)
        self._write_json_atomic(self._checkpoint_run_path(), payload)

    def _surrogate_select(
        self,
        surrogate: "SurrogateModel",
        candidates: list[IndicatorCombo],
        k: int,
    ) -> list[IndicatorCombo]:
        """Select with exploit/explore balance using novelty-aware acquisition."""
        if not surrogate.is_ready or len(candidates) <= k:
            return candidates

        pred = surrogate.predict(candidates)
        x_cand = np.array([_combo_to_features(c) for c in candidates], dtype=float)

        if surrogate.sample_count > 0 and surrogate._X:
            x_seen = np.array(surrogate._X, dtype=float)
            deltas = x_cand[:, None, :] - x_seen[None, :, :]
            min_dist = np.sqrt((deltas * deltas).sum(axis=2)).min(axis=1)
            max_dist = float(np.max(min_dist)) if len(min_dist) else 0.0
            novelty = (
                min_dist / max_dist if max_dist > 1e-9 else np.zeros(len(candidates))
            )
        else:
            novelty = np.ones(len(candidates))

        acquisition = pred + (self.surrogate_novelty_weight * novelty)
        exploit_k = max(1, int(round(k * (1.0 - self.surrogate_explore_ratio))))
        explore_k = max(0, k - exploit_k)

        ordered = np.argsort(acquisition)
        exploit_idx = [int(i) for i in ordered[-exploit_k:]]

        selected_set = set(exploit_idx)
        remaining = [i for i in range(len(candidates)) if i not in selected_set]
        explore_idx: list[int] = []
        if explore_k > 0 and remaining:
            pool = list(remaining)
            picks = min(explore_k, len(pool))
            for _ in range(picks):
                pool_weights = [max(1e-6, float(novelty[i])) for i in pool]
                chosen = int(self.rng.choices(pool, weights=pool_weights, k=1)[0])
                explore_idx.append(chosen)
                pool = [i for i in pool if i != chosen]

        selected = exploit_idx + explore_idx
        if len(selected) < k:
            fill = [
                int(i) for i in reversed(list(ordered)) if int(i) not in set(selected)
            ]
            selected.extend(fill[: k - len(selected)])

        return [candidates[i] for i in selected[:k]]

    def _split_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split into train (IS) and test (OOS) portions."""
        split_idx = int(len(df) * (1 - self.oos_fraction))
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    def _initial_population(self) -> list[IndicatorCombo]:
        """Generate initial population — 60% ML-guided, 40% random."""
        analysis_path = ROOT / "analysis" / "indicator_analysis.json"
        self._ml_analysis = _load_ml_analysis(analysis_path)

        population: list[IndicatorCombo] = self._resume_seed_population()
        remaining = max(0, self.population_size - len(population))
        n_guided = int(remaining * 0.6) if self._ml_analysis else 0
        n_random = remaining - n_guided

        # ML-guided individuals: use recommended indicators with higher probability
        for _ in range(n_guided):
            if self._ml_analysis is None:
                break
            choices = _ml_weighted_choices(self._ml_analysis, self.rng)
            combo = IndicatorCombo(
                trend=choices.get("trend", self.rng.choice(TREND_OPTIONS)),
                momentum=choices.get("momentum", self.rng.choice(MOMENTUM_OPTIONS)),
                volatility=choices.get(
                    "volatility", self.rng.choice(VOLATILITY_OPTIONS)
                ),
                trend_period=self.rng.randint(20, 300),
                momentum_period=self.rng.randint(7, 21),
                momentum_threshold=round(self.rng.uniform(25.0, 45.0), 1),
                volatility_threshold=round(self.rng.uniform(15.0, 35.0), 1),
                use_volume=self.rng.random()
                > 0.3,  # Higher chance since volume is recommended
                volume_mult=round(self.rng.uniform(1.2, 3.0), 2),
                sl_atr_mult=round(self.rng.uniform(1.5, 4.5), 2),
                tp_atr_mult=round(self.rng.uniform(1.4, 3.5), 2),
                max_bars=self.rng.randint(12, 48),
            )
            population.append(combo)

        # Random individuals for diversity
        for _ in range(n_random):
            population.append(IndicatorCombo.random(self.rng))

        while len(population) < self.population_size:
            population.append(IndicatorCombo.random(self.rng))

        if len(population) > self.population_size:
            population = population[: self.population_size]

        if self._ml_analysis:
            rec = self._ml_analysis.get("recommended_indicators", [])
            logger.info(
                f"ML-guided init: {n_guided} guided + {n_random} random | "
                f"seeded={max(0, self.population_size - remaining)} | Recommended: {rec}"
            )

        return population

    def _select_parents(self, ranked: list[EvalResult]) -> list[IndicatorCombo]:
        """Tournament selection — pick top half as parents."""
        return [r.combo for r in ranked[: max(self.elite_keep, len(ranked) // 2)]]

    def _crossover(
        self, parent_a: IndicatorCombo, parent_b: IndicatorCombo
    ) -> IndicatorCombo:
        """Single-point crossover between two parents."""
        a = parent_a.to_dict()
        b = parent_b.to_dict()
        keys = list(a.keys())
        cut = self.rng.randint(1, len(keys) - 1)
        child_dict = {k: (a[k] if i < cut else b[k]) for i, k in enumerate(keys)}
        child_dict["use_volume"] = bool(child_dict["use_volume"])
        return IndicatorCombo(**child_dict)

    def _next_generation(
        self,
        parents: list[IndicatorCombo],
        elite: list[IndicatorCombo],
        gen: int = 1,
        total_gens: int = 20,
    ) -> list[IndicatorCombo]:
        """Build next generation from elite + crossover + adaptive mutation.

        Mutation rate decays from 0.35 (explore) to 0.08 (exploit) as
        generations progress, following a power-law schedule.
        """
        # Adaptive mutation: explore early, exploit late
        adaptive_rate = max(0.08, self.mutation_rate * (1 - gen / total_gens) ** 0.7)
        new_pop: list[IndicatorCombo] = list(elite)

        while len(new_pop) < self.population_size:
            if len(parents) >= 2 and self.rng.random() > 0.3:
                a, b = self.rng.sample(parents, 2)
                child = self._crossover(a, b)
            else:
                child = self.rng.choice(parents)

            if self.rng.random() < 0.8:
                child = child.mutate(self.rng, adaptive_rate)
            new_pop.append(child)

        return new_pop

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict) -> None:
        """Safely write JSON via temporary file + atomic rename."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            tmp.replace(path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass

    @staticmethod
    def _result_payload(result: Optional[EvalResult]) -> Optional[dict]:
        if result is None:
            return None
        return {
            "label": result.label(),
            "score": float(result.composite_score),
            "pnl_pct": float(result.total_pnl_pct),
            "sharpe": float(result.sharpe),
            "win_rate": float(result.win_rate),
            "trades": int(result.total_trades),
            "max_drawdown": float(result.max_drawdown),
            "profit_factor": float(result.profit_factor),
            "combo": result.combo.to_dict(),
        }

    def _append_progress_event(
        self,
        *,
        phase: str,
        generation: int,
        total_generations: int,
        best_generation: Optional[EvalResult],
        best_ever: Optional[EvalResult],
        new_best: bool,
        meta: Optional[dict] = None,
    ) -> None:
        """Persist per-generation progress for cross-run comparisons."""
        from datetime import datetime, timezone

        event = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "generation": int(generation),
            "total_generations": int(total_generations),
            "new_best": bool(new_best),
            "best_generation": self._result_payload(best_generation),
            "best_ever": self._result_payload(best_ever),
            "meta": meta or {},
        }

        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

        latest_payload = {
            "run_id": self.run_id,
            "run_started_at": self.run_started_at,
            "progress_log": str(self.progress_path),
            "last_event": event,
        }
        self._write_json_atomic(self.progress_latest_path, latest_payload)

    def _passes_metric_gate(
        self,
        result: Optional[dict],
        min_trades_override: Optional[int] = None,
    ) -> tuple[bool, str]:
        """Check if one backtest result passes promotion thresholds."""
        if result is None:
            return False, "no_result"
        trades = int(result.get("total_trades", 0))
        sharpe = float(result.get("sharpe_ratio", 0.0))
        max_dd = float(result.get("max_drawdown", 100.0))
        pf = float(result.get("profit_factor", 0.0))

        required_trades = (
            int(min_trades_override)
            if min_trades_override is not None
            else int(self.gate_min_trades)
        )
        required_trades = max(1, required_trades)

        if trades < required_trades:
            return False, f"trades<{required_trades}"
        if sharpe < self.gate_min_sharpe:
            return False, f"sharpe<{self.gate_min_sharpe}"
        if max_dd > self.gate_max_drawdown:
            return False, f"dd>{self.gate_max_drawdown}"
        if pf < self.gate_min_profit_factor:
            return False, f"pf<{self.gate_min_profit_factor}"
        return True, "pass"

    def _scaled_min_trades(
        self,
        segment_bars: int,
        total_bars: int,
        baseline_total_trades: int,
    ) -> int:
        """Scale trade threshold for segment length to avoid over-filtering."""
        seg = max(1, int(segment_bars))
        tot = max(1, int(total_bars))
        baseline = max(int(self.gate_min_trades), int(baseline_total_trades))
        expected = baseline * (seg / tot)
        scaled = int(round(expected * self.gate_min_trades_ratio))
        return max(self.gate_min_trades_floor, scaled)

    @staticmethod
    def _buy_hold_pnl_pct(df: pd.DataFrame) -> float:
        if df is None or len(df) < 2:
            return 0.0
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(close) < 2 or float(close.iloc[0]) == 0.0:
            return 0.0
        return float((close.iloc[-1] / close.iloc[0] - 1.0) * 100.0)

    def _evaluate_sensitivity(
        self, combo: IndicatorCombo, df_ref: pd.DataFrame
    ) -> dict:
        """Parameter sensitivity check around best combo on walk-forward segment."""
        variants = _local_search(
            combo,
            self.rng,
            n_variants=self.gate_sensitivity_variants,
        )
        variants = [combo] + variants

        seen: set[str] = set()
        uniq: list[IndicatorCombo] = []
        for c in variants:
            key = json.dumps(c.to_dict(), sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)

        rows: list[dict] = []
        pass_count = 0
        for c in uniq[: self.gate_sensitivity_variants]:
            res = _run_backtest(
                df_ref,
                c,
                initial_capital=self.initial_capital,
                risk_per_trade=self.bt_risk_per_trade,
                fixed_size_mode=self.bt_fixed_size_mode,
                leverage=self.leverage,
            )
            ok, reason = self._passes_metric_gate(res)
            if ok:
                pass_count += 1
            rows.append(
                {
                    "label": f"{c.trend}+{c.momentum}+{c.volatility}",
                    "pass": ok,
                    "reason": reason,
                    "sharpe": float(res.get("sharpe_ratio", 0.0)) if res else None,
                    "max_drawdown": float(res.get("max_drawdown", 0.0))
                    if res
                    else None,
                    "profit_factor": float(res.get("profit_factor", 0.0))
                    if res
                    else None,
                    "trades": int(res.get("total_trades", 0)) if res else 0,
                    "pnl": float(res.get("total_pnl_pct", 0.0)) if res else 0.0,
                }
            )

        pass_rate = pass_count / len(rows) if rows else 0.0
        pnl_values = [float(r["pnl"]) for r in rows]
        med_pnl = float(np.median(pnl_values)) if pnl_values else 0.0
        min_pnl = float(min(pnl_values)) if pnl_values else 0.0

        return {
            "pass_rate": round(float(pass_rate), 4),
            "required_pass_rate": float(self.gate_min_sensitivity_pass_rate),
            "pass": bool(pass_rate >= self.gate_min_sensitivity_pass_rate),
            "median_pnl": med_pnl,
            "min_pnl": min_pnl,
            "variants_tested": int(len(rows)),
            "variants": rows,
        }

    def _evaluate_for_gate(
        self,
        combo: IndicatorCombo,
        df_oos: pd.DataFrame,
        baseline_total_trades: int = 0,
    ) -> dict:
        """Evaluate candidate combo on rolling OOS windows + untouched holdout."""
        detector = RegimeDetector()
        n_bars = len(df_oos)
        if n_bars < 400:
            return {
                "promote": False,
                "reason": "oos_too_small",
                "windows": [],
                "holdout": None,
                "window_pass_rate": 0.0,
            }

        holdout_size = int(max(200, n_bars * self.gate_holdout_fraction))
        if holdout_size >= n_bars:
            holdout_size = n_bars // 2
        wf_df = df_oos.iloc[: n_bars - holdout_size].copy()
        holdout_df = df_oos.iloc[n_bars - holdout_size :].copy()

        baseline_total_trades = max(
            int(baseline_total_trades), int(self.gate_min_trades)
        )

        windows: list[dict] = []
        pass_count = 0
        regime_total: dict[str, int] = {r: 0 for r in ALL_REGIMES}
        regime_pass: dict[str, int] = {r: 0 for r in ALL_REGIMES}

        split_count = max(1, int(self.gate_windows))
        chunk = max(100, len(wf_df) // split_count)
        for i in range(split_count):
            s = i * chunk
            e = len(wf_df) if i == split_count - 1 else min(len(wf_df), (i + 1) * chunk)
            if e - s < 100:
                continue
            window_df = wf_df.iloc[s:e]
            regime = detector.detect(window_df).regime
            window_benchmark_pnl = self._buy_hold_pnl_pct(window_df)
            required_window_trades = self._scaled_min_trades(
                segment_bars=len(window_df),
                total_bars=n_bars,
                baseline_total_trades=baseline_total_trades,
            )
            window_res = _run_backtest(
                window_df,
                combo,
                initial_capital=self.initial_capital,
                risk_per_trade=self.bt_risk_per_trade,
                fixed_size_mode=self.bt_fixed_size_mode,
                leverage=self.leverage,
            )
            ok, reason = self._passes_metric_gate(
                window_res,
                min_trades_override=required_window_trades,
            )
            regime_total[regime] = regime_total.get(regime, 0) + 1
            if ok:
                pass_count += 1
                regime_pass[regime] = regime_pass.get(regime, 0) + 1
            windows.append(
                {
                    "idx": i,
                    "bars": int(len(window_df)),
                    "required_trades": int(required_window_trades),
                    "regime": regime,
                    "pass": ok,
                    "reason": reason,
                    "sharpe": float(window_res.get("sharpe_ratio", 0.0))
                    if window_res
                    else None,
                    "max_drawdown": float(window_res.get("max_drawdown", 0.0))
                    if window_res
                    else None,
                    "profit_factor": float(window_res.get("profit_factor", 0.0))
                    if window_res
                    else None,
                    "trades": int(window_res.get("total_trades", 0))
                    if window_res
                    else 0,
                    "pnl": float(window_res.get("total_pnl_pct", 0.0))
                    if window_res
                    else 0.0,
                    "benchmark_pnl": float(window_benchmark_pnl),
                    "alpha_pnl": (
                        float(window_res.get("total_pnl_pct", 0.0))
                        - window_benchmark_pnl
                    )
                    if window_res
                    else None,
                }
            )

        pass_rate = (pass_count / len(windows)) if windows else 0.0

        holdout_res = _run_backtest(
            holdout_df,
            combo,
            initial_capital=self.initial_capital,
            risk_per_trade=self.bt_risk_per_trade,
            fixed_size_mode=self.bt_fixed_size_mode,
            leverage=self.leverage,
        )
        holdout_regime = detector.detect(holdout_df).regime
        holdout_required_trades = self._scaled_min_trades(
            segment_bars=len(holdout_df),
            total_bars=n_bars,
            baseline_total_trades=baseline_total_trades,
        )
        holdout_ok, holdout_reason = self._passes_metric_gate(
            holdout_res,
            min_trades_override=holdout_required_trades,
        )
        holdout_benchmark_pnl = self._buy_hold_pnl_pct(holdout_df)
        holdout_pnl = (
            float(holdout_res.get("total_pnl_pct", 0.0)) if holdout_res else 0.0
        )
        benchmark_ok = (not self.gate_require_benchmark_outperformance) or (
            holdout_pnl > holdout_benchmark_pnl
        )

        sensitivity = self._evaluate_sensitivity(combo, wf_df)
        sensitivity_ok = bool(sensitivity.get("pass", False))

        covered_regimes = [r for r, c in regime_total.items() if c > 0]
        enough_regimes = len(covered_regimes) >= int(self.gate_min_regimes)
        regime_pass_rates = {
            r: round((regime_pass.get(r, 0) / c), 4)
            for r, c in regime_total.items()
            if c > 0
        }

        promote = (
            enough_regimes
            and (pass_rate >= self.gate_min_pass_rate)
            and holdout_ok
            and sensitivity_ok
            and benchmark_ok
        )
        reason = (
            "pass"
            if promote
            else (
                f"window_pass_rate={pass_rate:.2f}, holdout={holdout_reason}, "
                f"regimes={len(covered_regimes)}/{self.gate_min_regimes}, "
                f"sensitivity={sensitivity.get('pass_rate', 0.0):.2f}, "
                f"benchmark_ok={benchmark_ok}"
            )
        )

        return {
            "promote": promote,
            "reason": reason,
            "window_pass_rate": round(pass_rate, 4),
            "required_pass_rate": self.gate_min_pass_rate,
            "required_regimes": self.gate_min_regimes,
            "required_trades_mode": "scaled",
            "required_trades_baseline": baseline_total_trades,
            "required_trades_ratio": self.gate_min_trades_ratio,
            "required_trades_floor": self.gate_min_trades_floor,
            "required_sensitivity_pass_rate": self.gate_min_sensitivity_pass_rate,
            "require_benchmark_outperformance": self.gate_require_benchmark_outperformance,
            "regime_summary": {
                "covered": covered_regimes,
                "pass_rates": regime_pass_rates,
            },
            "sensitivity": sensitivity,
            "windows": windows,
            "holdout": {
                "bars": int(len(holdout_df)),
                "required_trades": int(holdout_required_trades),
                "regime": holdout_regime,
                "pass": holdout_ok,
                "reason": holdout_reason,
                "benchmark_ok": benchmark_ok,
                "sharpe": float(holdout_res.get("sharpe_ratio", 0.0))
                if holdout_res
                else None,
                "max_drawdown": float(holdout_res.get("max_drawdown", 0.0))
                if holdout_res
                else None,
                "profit_factor": float(holdout_res.get("profit_factor", 0.0))
                if holdout_res
                else None,
                "trades": int(holdout_res.get("total_trades", 0)) if holdout_res else 0,
                "pnl": float(holdout_res.get("total_pnl_pct", 0.0))
                if holdout_res
                else 0.0,
                "benchmark_pnl": float(holdout_benchmark_pnl),
                "alpha_pnl": float(holdout_pnl - holdout_benchmark_pnl),
            },
        }

    def run(self, df: pd.DataFrame) -> Optional[EvalResult]:
        """Run surrogate-assisted genetic search. Returns best result.

        Flow:
        - Gen 1-2: Full backtest (collect training data for surrogate)
        - Gen 3+:  Overgenerate 5x → surrogate filters → top-K backtested
        - On new best: local search (20 variants → surrogate → top-5 backtest)
        """
        import pickle

        t0 = time.perf_counter()
        _, df_oos = self._split_data(df)

        n_workers = min(14, max(1, cpu_count() - 1))
        logger.info(
            f"OOS data: {len(df_oos):,} bars ({df_oos.index[0]} → {df_oos.index[-1]})"
        )
        logger.info(
            f"Population: {self.population_size} | Generations: {self.generations} | Workers: {n_workers}"
        )
        logger.info(
            f"Objective: {self.objective_mode} | pnl_cap={self.pnl_cap_pct:.0f}% | "
            f"risk_per_trade={self.bt_risk_per_trade:.3f} | "
            f"compound={'off' if self.bt_fixed_size_mode else 'on'}"
        )
        if self.search_max_drawdown > 0:
            logger.info(f"Search DD cap: {self.search_max_drawdown:.1f}%")
        if self.target_trades > 0:
            band = (
                self.target_trades_band
                if self.target_trades_band > 0
                else max(20, int(self.target_trades * 0.4))
            )
            logger.info(
                f"Trade target: {self.target_trades} ±{band} | weight={self.trade_target_weight:.2f}"
            )

        # Serialize OOS data once for workers
        df_bytes = pickle.dumps(df_oos)
        worker_cfg = {
            "initial_capital": self.initial_capital,
            "leverage": self.leverage,
            "risk_per_trade": self.bt_risk_per_trade,
            "fixed_size_mode": self.bt_fixed_size_mode,
        }

        # Fitness cache
        cache: dict[str, EvalResult] = {}

        def _cache_key(combo: IndicatorCombo) -> str:
            d = combo.to_dict()
            for k, v in d.items():
                if isinstance(v, float):
                    d[k] = round(v, 2)
            return json.dumps(d, sort_keys=True)

        def _batch_eval(combos: list[IndicatorCombo]) -> list[EvalResult]:
            """Evaluate combos via multiprocessing, using cache."""
            to_eval: list[tuple[int, IndicatorCombo]] = []
            results: list[Optional[EvalResult]] = [None] * len(combos)

            for i, combo in enumerate(combos):
                key = _cache_key(combo)
                if key in cache:
                    results[i] = cache[key]
                else:
                    to_eval.append((i, combo))

            if to_eval:
                combo_dicts = [c.to_dict() for _, c in to_eval]
                with Pool(
                    processes=n_workers,
                    initializer=_init_worker,
                    initargs=(df_bytes, worker_cfg),
                ) as pool:
                    raw_results = pool.map(_worker_evaluate, combo_dicts)

                for (idx, combo), raw in zip(to_eval, raw_results):
                    if raw.get("valid"):
                        if (
                            self.search_max_drawdown > 0
                            and float(raw.get("max_drawdown", 100.0))
                            > self.search_max_drawdown
                        ):
                            ev = EvalResult(
                                combo=combo,
                                sharpe=raw["sharpe"],
                                win_rate=raw["win_rate"],
                                total_trades=raw["total_trades"],
                                total_pnl_pct=raw["total_pnl_pct"],
                                max_drawdown=raw["max_drawdown"],
                                profit_factor=raw["profit_factor"],
                                composite_score=-9.0,
                            )
                            results[idx] = ev
                            cache[_cache_key(combo)] = ev
                            surrogate.add_result(combo, ev.composite_score)
                            continue

                        score = _composite_score(
                            raw["sharpe"],
                            raw["win_rate"],
                            raw["profit_factor"],
                            raw["max_drawdown"],
                            raw["total_trades"],
                            raw["total_pnl_pct"],
                            self.min_trades,
                            objective_mode=self.objective_mode,
                            pnl_cap_pct=self.pnl_cap_pct,
                            target_trades=self.target_trades,
                            target_trades_band=self.target_trades_band,
                            trade_target_weight=self.trade_target_weight,
                        )
                        score += _ml_bonus(combo, getattr(self, "_ml_analysis", None))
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

                    # Feed surrogate with real results
                    surrogate.add_result(combo, ev.composite_score)

            return [r for r in results if r is not None]

        # Initialize
        surrogate = SurrogateModel()
        resume_state = self._load_checkpoint_state()
        start_gen = 0
        if resume_state is not None:
            if resume_state.get("run_id"):
                self.run_id = str(resume_state["run_id"])
            if resume_state.get("run_started_at"):
                self.run_started_at = str(resume_state["run_started_at"])
            self.progress_path = (
                self.governance_dir / "progress" / f"{self.run_id}.jsonl"
            )
            self.progress_latest_path = self.governance_dir / "progress" / "latest.json"

            population = list(resume_state["population"])
            best_ever = resume_state.get("best_ever")
            best_score = (
                best_ever.composite_score
                if isinstance(best_ever, EvalResult)
                else -1e18
            )
            last_improve_gen = int(resume_state.get("last_improve_gen", 0))
            completed_gen = int(resume_state.get("generation_completed", 0))
            start_gen = completed_gen

            surrogate._X = list(resume_state.get("surrogate_x", []))
            surrogate._y = list(resume_state.get("surrogate_y", []))
            surrogate.train()

            rng_state = resume_state.get("rng_state")
            if rng_state is not None:
                try:
                    self.rng.setstate(rng_state)
                except Exception:
                    pass
        else:
            population = self._initial_population()
            best_ever = None
            best_score = -1e18
            last_improve_gen = 0
            completed_gen = 0

        total_backtests = 0
        total_pruned = 0

        logger.info(
            f"Surrogate mentor: activates after {SurrogateModel.MIN_SAMPLES} real evals\n"
        )
        if start_gen >= self.generations:
            logger.info(
                f"Checkpoint already at/after target generations ({start_gen}/{self.generations})"
            )
            return best_ever

        if resume_state is None:
            self._append_progress_event(
                phase="start",
                generation=0,
                total_generations=self.generations,
                best_generation=None,
                best_ever=None,
                new_best=False,
                meta={
                    "population_size": self.population_size,
                    "objective_mode": self.objective_mode,
                    "pnl_cap_pct": self.pnl_cap_pct,
                    "search_max_drawdown": self.search_max_drawdown,
                    "target_trades": self.target_trades,
                    "target_trades_band": self.target_trades_band,
                    "trade_target_weight": self.trade_target_weight,
                    "gate_min_sensitivity_pass_rate": self.gate_min_sensitivity_pass_rate,
                    "gate_sensitivity_variants": self.gate_sensitivity_variants,
                    "gate_require_benchmark_outperformance": self.gate_require_benchmark_outperformance,
                    "gate_min_trades": self.gate_min_trades,
                    "gate_min_trades_ratio": self.gate_min_trades_ratio,
                    "gate_min_trades_floor": self.gate_min_trades_floor,
                    "risk_per_trade": self.bt_risk_per_trade,
                    "compound": (not self.bt_fixed_size_mode),
                    "resume_seed_path": str(self.resume_seed_path)
                    if self.resume_seed_path is not None
                    else None,
                    "checkpoint_path": str(self.checkpoint_path),
                },
            )
        else:
            self._append_progress_event(
                phase="resume",
                generation=start_gen,
                total_generations=self.generations,
                best_generation=best_ever,
                best_ever=best_ever,
                new_best=False,
                meta={
                    "resume_from": resume_state.get("path"),
                    "checkpoint_path": str(self.checkpoint_path),
                    "surrogate_samples": surrogate.sample_count,
                },
            )

        for gen in range(start_gen, self.generations):
            completed_gen = gen + 1
            gen_t0 = time.perf_counter()
            surrogate_active = surrogate.is_ready

            if surrogate_active:
                # === SURROGATE-GUIDED MODE ===
                # Overgenerate 5x candidates, filter with surrogate
                overgen_mult = 5
                raw_candidates: list[IndicatorCombo] = []

                # Keep elite as-is
                if best_ever is not None:
                    elite_combos = [best_ever.combo]
                else:
                    elite_combos = []

                # Generate 5x candidates via GA operators
                parents = (
                    self._select_parents(
                        sorted(
                            _batch_eval(population[: self.elite_keep]),
                            key=lambda r: r.composite_score,
                            reverse=True,
                        )
                    )
                    if gen > 0
                    else [c for c in population]
                )

                target_count = self.population_size * overgen_mult
                while len(raw_candidates) < target_count:
                    if len(parents) >= 2 and self.rng.random() > 0.3:
                        a, b = self.rng.sample(parents, min(2, len(parents)))
                        child = self._crossover(a, b)
                    else:
                        child = IndicatorCombo.random(self.rng)
                    if self.rng.random() < 0.8:
                        child = child.mutate(self.rng, self.mutation_rate)
                    raw_candidates.append(child)

                # Surrogate ranks with exploit/explore selection.
                filtered = self._surrogate_select(
                    surrogate,
                    raw_candidates,
                    self.population_size,
                )
                pruned_count = len(raw_candidates) - len(filtered)
                total_pruned += pruned_count

                # Real backtest on filtered set
                all_results = _batch_eval(elite_combos + filtered)
                n_real = sum(1 for c in filtered if _cache_key(c) not in cache or True)
                total_backtests += len(
                    [c for c in filtered if _cache_key(c) not in cache]
                )

                mode_str = f"SURROGATE (gen {overgen_mult}x→{len(filtered)}, pruned {pruned_count})"
            else:
                # === DATA COLLECTION MODE ===
                all_results = _batch_eval(population)
                n_real = len(population)
                total_backtests += len(
                    [c for c in population if _cache_key(c) not in cache]
                )
                mode_str = f"COLLECTING (samples: {surrogate.sample_count}/{SurrogateModel.MIN_SAMPLES})"

            # Rank results
            all_results.sort(key=lambda r: r.composite_score, reverse=True)
            best_gen = all_results[0]

            new_best = False
            if (
                best_ever is None
                or best_gen.composite_score > best_ever.composite_score
            ):
                best_ever = best_gen
                new_best = True
            if best_ever is not None and best_ever.composite_score > best_score:
                best_score = best_ever.composite_score
                last_improve_gen = gen

            # Retrain surrogate with all real data so far
            surrogate.train()

            gen_elapsed = time.perf_counter() - gen_t0
            best_marker = " ★ NEW BEST" if new_best else ""
            logger.info(
                f"Gen {gen + 1:02d}/{self.generations} | {mode_str} | "
                f"Best: {best_gen.label()} | "
                f"Score: {best_gen.composite_score:.4f} | "
                f"PnL: {best_gen.total_pnl_pct:+.1f}% | "
                f"Sharpe: {best_gen.sharpe:.2f} | "
                f"WR: {best_gen.win_rate:.1f}% | "
                f"{gen_elapsed:.1f}s{best_marker}"
            )

            # === LOCAL SEARCH: when new best found and surrogate is active ===
            should_local_search = (
                surrogate_active
                and best_ever is not None
                and best_ever.composite_score > 0
                and (new_best or self.local_search_every_gen)
            )
            if should_local_search:
                local_t0 = time.perf_counter()
                n_variants = 20 if new_best else 10
                top_k = 5 if new_best else 3
                variants = _local_search(
                    best_ever.combo, self.rng, n_variants=n_variants
                )

                # Surrogate pre-filter: only backtest top-5
                top_variants = self._surrogate_select(surrogate, variants, k=top_k)
                local_results = _batch_eval(top_variants)
                local_results.sort(key=lambda r: r.composite_score, reverse=True)

                if (
                    local_results
                    and local_results[0].composite_score > best_ever.composite_score
                ):
                    improvement = (
                        local_results[0].composite_score - best_ever.composite_score
                    )
                    best_ever = local_results[0]
                    best_score = best_ever.composite_score
                    last_improve_gen = gen
                    logger.info(
                        f"  └─ LOCAL SEARCH: improved +{improvement:.4f} → "
                        f"{best_ever.combo.to_dict()} | {time.perf_counter() - local_t0:.1f}s"
                    )
                else:
                    logger.info(
                        f"  └─ LOCAL SEARCH: no improvement ({len(top_variants)} tested, {time.perf_counter() - local_t0:.1f}s)"
                    )

                surrogate.train()  # Retrain with local results

            self._append_progress_event(
                phase="generation",
                generation=gen + 1,
                total_generations=self.generations,
                best_generation=best_gen,
                best_ever=best_ever,
                new_best=new_best,
                meta={
                    "mode": mode_str,
                    "elapsed_sec": round(gen_elapsed, 3),
                    "surrogate_samples": surrogate.sample_count,
                },
            )

            # Prepare next generation
            parent_pool_size = max(
                self.elite_keep * 4, int(self.population_size * 0.35)
            )
            valid_for_parents = [
                r for r in all_results[:parent_pool_size] if r.composite_score > -900
            ]
            if valid_for_parents:
                elite = [r.combo for r in valid_for_parents[: self.elite_keep]]
                parents = self._select_parents(valid_for_parents)
                population = self._next_generation(parents, elite)
            else:
                population = self._initial_population()

            if (completed_gen % self.checkpoint_every) == 0:
                self._save_checkpoint(
                    generation_completed=completed_gen,
                    total_generations=self.generations,
                    population=population,
                    best_ever=best_ever,
                    surrogate=surrogate,
                    last_improve_gen=last_improve_gen,
                )

            if (gen + 1) >= self.min_generations and (
                gen - last_improve_gen
            ) >= self.max_no_improve_gens:
                logger.info(
                    "Early stop: no improvement for "
                    f"{self.max_no_improve_gens} generations "
                    f"(last best at gen {last_improve_gen + 1})"
                )
                self._append_progress_event(
                    phase="early_stop",
                    generation=gen + 1,
                    total_generations=self.generations,
                    best_generation=best_gen,
                    best_ever=best_ever,
                    new_best=False,
                    meta={
                        "patience": self.max_no_improve_gens,
                        "last_improve_generation": last_improve_gen + 1,
                    },
                )
                break

        self._save_checkpoint(
            generation_completed=completed_gen,
            total_generations=self.generations,
            population=population,
            best_ever=best_ever,
            surrogate=surrogate,
            last_improve_gen=last_improve_gen,
        )

        elapsed = time.perf_counter() - t0
        logger.info(f"\nSearch complete in {elapsed:.1f}s")
        logger.info(
            f"  Total backtests: {total_backtests} | Pruned by surrogate: {total_pruned}"
        )
        logger.info(
            f"  Cache size: {len(cache)} | Surrogate samples: {surrogate.sample_count}"
        )

        if best_ever is not None and best_ever.composite_score > -5.0:
            gate = self._evaluate_for_gate(
                best_ever.combo,
                df_oos,
                baseline_total_trades=best_ever.total_trades,
            )
            self._deploy(best_ever, df_oos, gate)
            self._append_progress_event(
                phase="complete",
                generation=completed_gen,
                total_generations=self.generations,
                best_generation=best_ever,
                best_ever=best_ever,
                new_best=False,
                meta={
                    "promoted": bool(gate.get("promote", False)),
                    "gate_reason": gate.get("reason"),
                },
            )
        else:
            logger.warning("No valid strategy found — not deploying")
            self._append_progress_event(
                phase="complete",
                generation=completed_gen,
                total_generations=self.generations,
                best_generation=best_ever,
                best_ever=best_ever,
                new_best=False,
                meta={"promoted": False, "gate_reason": "no_valid_strategy"},
            )

        return best_ever

    def _write_governance_artifact(
        self,
        result: EvalResult,
        gate: dict,
        df_oos: pd.DataFrame,
    ) -> tuple[Path, str]:
        """Write versioned run artifact for governance/audit trail."""
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc)
        run_id = self.run_id
        filename = f"{run_id}_{self._sanitize_label(result.label())}.json"
        # Store final results under results/ subdir (not governance root)
        results_dir = self.governance_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = results_dir / filename

        payload = {
            "run_id": run_id,
            "run_started_at": self.run_started_at,
            "generated_at": ts.isoformat(),
            "pipeline": "indicator_discoverer",
            "progress_log": str(self.progress_path),
            "selection": {
                "population_size": self.population_size,
                "generations": self.generations,
                "elite_keep": self.elite_keep,
                "mutation_rate": self.mutation_rate,
                "early_stop_patience": self.max_no_improve_gens,
                "min_generations": self.min_generations,
                "local_search_every_gen": self.local_search_every_gen,
                "objective_mode": self.objective_mode,
                "pnl_cap_pct": self.pnl_cap_pct,
                "search_max_drawdown": self.search_max_drawdown,
                "target_trades": self.target_trades,
                "target_trades_band": self.target_trades_band,
                "trade_target_weight": self.trade_target_weight,
                "bt_risk_per_trade": self.bt_risk_per_trade,
                "bt_fixed_size_mode": self.bt_fixed_size_mode,
                "resume_seed_path": str(self.resume_seed_path)
                if self.resume_seed_path is not None
                else None,
                "resume_seed_variants": self.resume_seed_variants,
                "checkpoint_path": str(self.checkpoint_path),
                "checkpoint_every": self.checkpoint_every,
                "resume_checkpoint_path": str(self.resume_checkpoint_path)
                if self.resume_checkpoint_path is not None
                else None,
                "auto_resume_checkpoint": self.auto_resume_checkpoint,
                "surrogate_explore_ratio": self.surrogate_explore_ratio,
                "surrogate_novelty_weight": self.surrogate_novelty_weight,
            },
            "gate_thresholds": {
                "min_sharpe": self.gate_min_sharpe,
                "max_drawdown": self.gate_max_drawdown,
                "min_profit_factor": self.gate_min_profit_factor,
                "min_trades": self.gate_min_trades,
                "min_trades_ratio": self.gate_min_trades_ratio,
                "min_trades_floor": self.gate_min_trades_floor,
                "min_pass_rate": self.gate_min_pass_rate,
                "min_regimes": self.gate_min_regimes,
                "min_sensitivity_pass_rate": self.gate_min_sensitivity_pass_rate,
                "sensitivity_variants": self.gate_sensitivity_variants,
                "require_benchmark_outperformance": self.gate_require_benchmark_outperformance,
                "holdout_fraction": self.gate_holdout_fraction,
                "windows": self.gate_windows,
            },
            "oos": {
                "bars": int(len(df_oos)),
                "start": str(df_oos.index[0]),
                "end": str(df_oos.index[-1]),
            },
            "candidate": {
                "label": result.label(),
                "combo": result.combo.to_dict(),
                "metrics": {
                    "sharpe": result.sharpe,
                    "win_rate": result.win_rate,
                    "total_trades": result.total_trades,
                    "total_pnl_pct": result.total_pnl_pct,
                    "max_drawdown": result.max_drawdown,
                    "profit_factor": result.profit_factor,
                    "composite_score": result.composite_score,
                },
            },
            "promotion_gate": gate,
        }
        self._write_json_atomic(artifact_path, payload)
        return artifact_path, run_id

    def _deploy(self, result: EvalResult, df_oos: pd.DataFrame, gate: dict) -> None:
        """Save candidate and conditionally promote to active strategy."""
        from datetime import datetime, timezone

        governance_artifact, run_id = self._write_governance_artifact(
            result, gate, df_oos
        )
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
                "governance_artifact": str(governance_artifact),
            },
            "promotion_gate": gate,
        }

        # Always write candidate artifact.
        self._write_json_atomic(self.candidate_path, strategy_data)
        logger.info(f"Candidate saved: {self.candidate_path}")
        logger.info(f"Governance artifact: {governance_artifact}")

        promoted = bool(gate.get("promote", False))
        if promoted:
            self._write_json_atomic(self.active_path, strategy_data)
            self._write_json_atomic(
                self.deploy_path, strategy_data
            )  # backward compatible
            logger.info(f"PROMOTED to active: {self.active_path}")
            logger.info(f"Legacy strategy updated: {self.deploy_path}")
            logger.info(f"   Strategy: {result.label()}")
            logger.info(
                f"   Score: {result.composite_score:.4f} | Sharpe: {result.sharpe:.2f} | WR: {result.win_rate:.1f}%"
            )
        else:
            logger.warning(
                f"Candidate rejected by promotion gate: {gate.get('reason', 'unknown')}"
            )

        # Record discovery outcome for auditability.
        try:
            from ml.discovery_store import DiscoveryRecord, DiscoveryStore

            store = DiscoveryStore()
            record = DiscoveryRecord(
                timestamp=datetime.now(timezone.utc).isoformat(),
                candidate_name=result.label(),
                target_config="indicator_combo_oos",
                regime=str((gate.get("holdout") or {}).get("regime", "mixed")),
                sharpe=result.sharpe,
                max_drawdown=result.max_drawdown,
                profit_factor=result.profit_factor,
                win_rate=result.win_rate,
                total_trades=result.total_trades,
                composite_score=result.composite_score,
                rules_count=1,
                deployed=promoted,
                run_id=run_id,
                gate_reason=str(gate.get("reason", "")),
                governance_artifact=str(governance_artifact),
            )
            store.append(record)
        except Exception as e:
            logger.warning(f"DiscoveryStore append failed: {e}")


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
    parser.add_argument(
        "--symbol", default="SOL", help="Trading symbol (e.g. SOL, BTC)"
    )
    parser.add_argument(
        "--generations", type=int, default=30, help="Number of generations"
    )
    parser.add_argument("--population", type=int, default=40, help="Population size")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument(
        "--min-trades", type=int, default=50, help="Minimum trades required"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--gate-min-sharpe", type=float, default=1.2)
    parser.add_argument("--gate-max-dd", type=float, default=12.0)
    parser.add_argument("--gate-min-pf", type=float, default=1.25)
    parser.add_argument("--gate-min-trades", type=int, default=80)
    parser.add_argument(
        "--gate-min-trades-ratio",
        type=float,
        default=0.75,
        help="Scale factor for segment trade thresholds in gate",
    )
    parser.add_argument(
        "--gate-min-trades-floor",
        type=int,
        default=20,
        help="Lower bound for segment trade thresholds in gate",
    )
    parser.add_argument("--gate-min-pass-rate", type=float, default=0.60)
    parser.add_argument("--gate-holdout-fraction", type=float, default=0.25)
    parser.add_argument("--gate-windows", type=int, default=4)
    parser.add_argument("--gate-min-regimes", type=int, default=2)
    parser.add_argument("--gate-min-sensitivity-pass-rate", type=float, default=0.30)
    parser.add_argument("--gate-sensitivity-variants", type=int, default=12)
    parser.add_argument(
        "--gate-require-benchmark-outperformance",
        action="store_true",
        help="Require holdout PnL to beat buy-and-hold benchmark",
    )
    parser.add_argument("--surrogate-explore-ratio", type=float, default=0.20)
    parser.add_argument("--surrogate-novelty-weight", type=float, default=0.20)
    parser.add_argument(
        "--objective-mode",
        choices=["balanced", "growth"],
        default="balanced",
        help="Search objective profile",
    )
    parser.add_argument(
        "--pnl-cap-pct",
        type=float,
        default=200.0,
        help="PnL cap used in score normalization",
    )
    parser.add_argument(
        "--bt-risk-per-trade",
        type=float,
        default=0.02,
        help="Backtest risk per trade for discovery",
    )
    parser.add_argument(
        "--bt-compound",
        action="store_true",
        help="Enable compounding mode during discovery backtests",
    )
    parser.add_argument(
        "--target-trades",
        type=int,
        default=0,
        help="Preferred total trade count (0 disables target)",
    )
    parser.add_argument(
        "--target-trades-band",
        type=int,
        default=0,
        help="Tolerance band around target trades (0 = auto)",
    )
    parser.add_argument(
        "--trade-target-weight",
        type=float,
        default=0.0,
        help="Weight for trade-count proximity in score (0-0.35)",
    )
    parser.add_argument(
        "--search-max-dd",
        type=float,
        default=45.0,
        help="Soft search cap for max drawdown (combos above get rejected)",
    )
    parser.add_argument(
        "--resume-seed-path",
        type=str,
        default="analysis/discovery_runs/progress/latest.json",
        help="Optional artifact path to seed initial population",
    )
    parser.add_argument(
        "--resume-seed-variants",
        type=int,
        default=12,
        help="Local variants generated per seed combo",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="analysis/discovery_runs/checkpoints/latest.json",
        help="Checkpoint file path for save/resume",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Save checkpoint every N generations",
    )
    parser.add_argument(
        "--resume-checkpoint-path",
        type=str,
        default="",
        help="Explicit checkpoint path to resume from",
    )
    parser.add_argument(
        "--auto-resume-checkpoint",
        action="store_true",
        help="Auto resume from checkpoint-path if file exists",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=10,
        help="Stop if no score improvement for N generations",
    )
    parser.add_argument(
        "--min-generations",
        type=int,
        default=12,
        help="Minimum generations before early-stop can trigger",
    )
    parser.add_argument(
        "--no-local-search-every-gen",
        action="store_true",
        help="Disable local-search attempts on non-improving generations",
    )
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
        gate_min_sharpe=args.gate_min_sharpe,
        gate_max_drawdown=args.gate_max_dd,
        gate_min_profit_factor=args.gate_min_pf,
        gate_min_trades=args.gate_min_trades,
        gate_min_trades_ratio=args.gate_min_trades_ratio,
        gate_min_trades_floor=args.gate_min_trades_floor,
        gate_min_pass_rate=args.gate_min_pass_rate,
        gate_holdout_fraction=args.gate_holdout_fraction,
        gate_windows=args.gate_windows,
        gate_min_regimes=args.gate_min_regimes,
        gate_min_sensitivity_pass_rate=args.gate_min_sensitivity_pass_rate,
        gate_sensitivity_variants=args.gate_sensitivity_variants,
        gate_require_benchmark_outperformance=args.gate_require_benchmark_outperformance,
        surrogate_explore_ratio=args.surrogate_explore_ratio,
        surrogate_novelty_weight=args.surrogate_novelty_weight,
        objective_mode=args.objective_mode,
        pnl_cap_pct=args.pnl_cap_pct,
        bt_risk_per_trade=args.bt_risk_per_trade,
        bt_fixed_size_mode=not args.bt_compound,
        target_trades=args.target_trades,
        target_trades_band=args.target_trades_band,
        trade_target_weight=args.trade_target_weight,
        search_max_drawdown=args.search_max_dd,
        max_no_improve_gens=args.early_stop_patience,
        min_generations=args.min_generations,
        local_search_every_gen=not args.no_local_search_every_gen,
        resume_seed_path=args.resume_seed_path,
        resume_seed_variants=args.resume_seed_variants,
        checkpoint_path=args.checkpoint_path,
        checkpoint_every=args.checkpoint_every,
        resume_checkpoint_path=args.resume_checkpoint_path,
        auto_resume_checkpoint=args.auto_resume_checkpoint,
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
