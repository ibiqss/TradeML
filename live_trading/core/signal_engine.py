# -*- coding: utf-8 -*-
"""Signal engine with pluggable strategy routing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure project root is on sys.path for strategy imports.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from live_trading.strategies import StrategyDecision, build_strategy  # noqa: E402

from .config import BotConfig, logger
from .models import Signal, TradeSetup


class SignalEngine:
    """Strategy-aware signal engine.

    - Primary strategy: configured by ``strategy_mode``
    - Optional shadow strategy: ML signal observation without execution
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.primary_strategy = build_strategy(config.strategy_mode, config)
        self.shadow_strategy = None
        if config.ml_shadow_mode and config.ml_shadow_strategy:
            shadow = build_strategy(config.ml_shadow_strategy, config)
            if shadow.name != self.primary_strategy.name:
                self.shadow_strategy = shadow

        self.shadow_stats = {
            "samples": 0,
            "agreements": 0,
            "primary_only": 0,
            "shadow_only": 0,
        }

        logger.info(
            f"Strategy engine initialized: primary={self.primary_strategy.name}"
        )
        if self.shadow_strategy:
            logger.info(f"Strategy shadow mode enabled: {self.shadow_strategy.name}")

    def get_status(self) -> dict:
        """Return strategy runtime status for metrics/dashboard."""
        return {
            "primary": self.primary_strategy.name,
            "shadow": self.shadow_strategy.name if self.shadow_strategy else None,
            "shadow_stats": dict(self.shadow_stats),
        }

    def _record_shadow(
        self,
        primary: Optional[StrategyDecision],
        shadow: Optional[StrategyDecision],
    ) -> None:
        if self.shadow_strategy is None:
            return

        self.shadow_stats["samples"] += 1
        if (
            primary is not None
            and shadow is not None
            and primary.signal == shadow.signal
        ):
            self.shadow_stats["agreements"] += 1
        elif primary is not None and shadow is None:
            self.shadow_stats["primary_only"] += 1
        elif primary is None and shadow is not None:
            self.shadow_stats["shadow_only"] += 1

        if self.shadow_stats["samples"] % 20 == 0:
            samples = max(self.shadow_stats["samples"], 1)
            agreement = (self.shadow_stats["agreements"] / samples) * 100
            logger.info(
                f"SHADOW STATS | Samples: {samples} | Agreement: {agreement:.1f}% | "
                f"Primary-only: {self.shadow_stats['primary_only']} | "
                f"Shadow-only: {self.shadow_stats['shadow_only']}"
            )

    def analyze(self, df: pd.DataFrame) -> Optional[TradeSetup]:
        """Analyze latest data and generate executable trade setup."""
        if df is None or len(df) < 100:
            return None

        primary_decision = self.primary_strategy.analyze(df)
        shadow_decision = None
        if self.shadow_strategy is not None:
            try:
                shadow_decision = self.shadow_strategy.analyze(df)
            except Exception as e:
                logger.debug(f"Shadow strategy failed: {e}")

        self._record_shadow(primary_decision, shadow_decision)

        if shadow_decision is not None:
            shadow_side = str(shadow_decision.signal).upper()
            logger.debug(
                f"SHADOW SIGNAL | {shadow_side} | conf={shadow_decision.confidence:.2f} "
                f"| reason={shadow_decision.reason}"
            )

        if primary_decision is None:
            return None

        live_price = float(df["close"].iloc[-1])
        if primary_decision.signal is None:
            return None
        if primary_decision.atr is None:
            return None

        atr = float(primary_decision.atr)
        if atr <= 0:
            return None

        decision_signal = str(primary_decision.signal).upper()
        if decision_signal == "LONG":
            signal = Signal.LONG
        elif decision_signal == "SHORT":
            signal = Signal.SHORT
        else:
            logger.debug(f"Invalid strategy signal skipped: {primary_decision.signal}")
            return None

        # Use combo-specific SL/TP if available, else fall back to config
        meta = primary_decision.metadata or {}
        sl_mult = float(meta.get("combo_sl_atr", self.config.sl_atr_mult))
        tp_mult = float(meta.get("combo_tp_atr", self.config.tp_atr_mult))

        if signal == Signal.LONG:
            sl = live_price - (atr * sl_mult)
            tp = live_price + (atr * tp_mult)
            side_text = "LONG"
        else:
            sl = live_price + (atr * sl_mult)
            tp = live_price - (atr * tp_mult)
            side_text = "SHORT"

        logger.info(
            f"SIGNAL | {side_text} | price={live_price:.2f} | conf={primary_decision.confidence:.2f} "
            f"| strategy={self.primary_strategy.name} | SL={sl_mult:.2f}ATR TP={tp_mult:.2f}ATR"
        )

        return TradeSetup(
            signal=signal,
            entry_price=live_price,
            stop_loss=sl,
            take_profit=tp,
            atr=atr,
            reason=primary_decision.reason or self.primary_strategy.name,
            confidence=primary_decision.confidence,
            metadata=primary_decision.metadata,
        )
