# -*- coding: utf-8 -*-
"""Signal engine with pluggable strategy routing."""

from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

# Ensure project root is on sys.path for strategy imports.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from live_trading.strategies import StrategyDecision, build_strategy  # noqa: E402
except ModuleNotFoundError as exc:  # pragma: no cover - reset-mode fallback
    if exc.name != "live_trading.strategies":
        raise

    @dataclass
    class StrategyDecision:  # type: ignore[no-redef]
        signal: Optional[str] = None
        atr: Optional[float] = None
        confidence: float = 0.0
        reason: str = ""
        metadata: Optional[dict[str, Any]] = None

    def build_strategy(mode: str, config):  # type: ignore[no-redef]
        raise RuntimeError(
            "No active live strategy package is installed. Strategy discovery was "
            "reset to analysis/strategy_factory/ and live promotion is disabled "
            "until a blueprint passes validation."
        )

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
            "signal_mismatches": 0,
            "confidence_gap_sum": 0.0,
        }
        self.last_primary_decision: Optional[dict] = None
        self.last_shadow_decision: Optional[dict] = None
        # Registry-backed shadow workers can evaluate several sleeves on one
        # closed candle.  Keep the legacy singular field for compatibility,
        # but persist the complete component map for the paper broker.
        self.last_shadow_decisions: dict[str, dict] = {}
        self.last_shadow_report: dict = {}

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
            "last_shadow_report": dict(self.last_shadow_report),
            "last_shadow_decisions": deepcopy(self.last_shadow_decisions),
        }

    @staticmethod
    def _serialize_decision(
        decision: Optional[StrategyDecision]
    ) -> Optional[dict]:
        if decision is None:
            return None
        return {
            "signal": decision.signal,
            "atr": decision.atr,
            "confidence": round(float(decision.confidence or 0.0), 6),
            "reason": decision.reason,
            "metadata": deepcopy(decision.metadata or {}),
        }

    def _record_shadow(
        self,
        primary: Optional[StrategyDecision],
        shadow: Optional[StrategyDecision],
    ) -> dict:
        if self.shadow_strategy is None:
            self.last_shadow_report = {}
            return {}

        self.shadow_stats["samples"] += 1
        primary_signal = (
            str(primary.signal).upper()
            if primary and primary.signal is not None
            else None
        )
        shadow_signal = (
            str(shadow.signal).upper() if shadow and shadow.signal is not None else None
        )
        confidence_gap = abs(
            float((primary.confidence if primary else 0.0) or 0.0)
            - float((shadow.confidence if shadow else 0.0) or 0.0)
        )
        self.shadow_stats["confidence_gap_sum"] += confidence_gap

        if (
            primary is not None
            and shadow is not None
            and primary.signal == shadow.signal
        ):
            self.shadow_stats["agreements"] += 1
            divergence_reason = "agreement"
        elif primary is not None and shadow is None:
            self.shadow_stats["primary_only"] += 1
            divergence_reason = "shadow_none"
        elif primary is None and shadow is not None:
            self.shadow_stats["shadow_only"] += 1
            divergence_reason = "primary_none"
        else:
            self.shadow_stats["signal_mismatches"] += 1
            divergence_reason = "signal_mismatch"

        report = {
            "primary_signal": primary_signal,
            "shadow_signal": shadow_signal,
            "confidence_gap": round(confidence_gap, 6),
            "diverged": divergence_reason != "agreement",
            "reason": divergence_reason,
        }
        self.last_shadow_report = report

        if self.shadow_stats["samples"] % 20 == 0:
            samples = max(self.shadow_stats["samples"], 1)
            agreement = (self.shadow_stats["agreements"] / samples) * 100
            avg_conf_gap = self.shadow_stats["confidence_gap_sum"] / samples
            logger.info(
                f"SHADOW STATS | Samples: {samples} | Agreement: {agreement:.1f}% | "
                f"Primary-only: {self.shadow_stats['primary_only']} | "
                f"Shadow-only: {self.shadow_stats['shadow_only']} | "
                f"Mismatches: {self.shadow_stats['signal_mismatches']} | "
                f"Avg conf gap: {avg_conf_gap:.3f}"
            )
        return report

    def analyze(self, df: pd.DataFrame) -> Optional[TradeSetup]:
        """Analyze latest data and generate executable trade setup."""
        if df is None or len(df) < 100:
            return None

        primary_decision = self.primary_strategy.analyze(df)
        shadow_decision = None
        shadow_decisions: dict[str, dict] = {}
        if self.shadow_strategy is not None:
            try:
                analyze_candidates = getattr(self.shadow_strategy, "analyze_candidates", None)
                if callable(analyze_candidates):
                    candidate_map = analyze_candidates(df) or {}
                    shadow_decisions = {}
                    serialized_candidates: list[tuple[StrategyDecision, dict]] = []
                    for component, decision in candidate_map.items():
                        serialized = self._serialize_decision(decision)
                        if serialized is not None:
                            shadow_decisions[str(component)] = serialized
                            serialized_candidates.append((decision, serialized))
                    # The singular compatibility view is the first valid
                    # signal, or the final deterministic block when all
                    # sleeves are neutral.
                    shadow_decision = next(
                        (decision for decision, _serialized in serialized_candidates if decision.signal in {"LONG", "SHORT"}),
                        serialized_candidates[-1][0] if serialized_candidates else None,
                    )
                else:
                    shadow_decision = self.shadow_strategy.analyze(df)
            except Exception as e:
                if getattr(self.shadow_strategy, "fail_closed_on_error", False):
                    self.last_shadow_decision = None
                    self.last_shadow_decisions = {}
                    self.last_shadow_report = {"status": "BLOCKED", "reason": str(e)}
                    raise RuntimeError("reference inference failed closed") from e
                logger.debug(f"Shadow strategy failed: {e}")

        self.last_primary_decision = self._serialize_decision(primary_decision)
        self.last_shadow_decision = self._serialize_decision(shadow_decision)
        self.last_shadow_decisions = shadow_decisions or (
            {str((shadow_decision.metadata or {}).get("component")): self.last_shadow_decision}
            if self.last_shadow_decision is not None
            and (shadow_decision.metadata or {}).get("component")
            else {}
        )
        self._record_shadow(primary_decision, shadow_decision)
        if self.last_shadow_decisions:
            self.last_shadow_report["candidates"] = deepcopy(self.last_shadow_decisions)

        if shadow_decision is not None:
            shadow_side = str(shadow_decision.signal).upper()
            logger.debug(
                f"SHADOW SIGNAL | {shadow_side} | conf={shadow_decision.confidence:.2f} "
                f"| reason={shadow_decision.reason}"
            )

        if primary_decision is None:
            return None

        # Shadow adapters may emit a valid research signal, but they must never
        # cross the primary execution boundary.  Keep this check here as a
        # defense-in-depth guard even though the strategy factory also blocks
        # shadow adapters as primary strategies.
        if not bool(getattr(self.config, "dry_run", True)) and not bool(
            (primary_decision.metadata or {}).get("execution_allowed", False)
        ):
            logger.warning(
                "Primary signal blocked: execution_allowed is not true | strategy=%s",
                self.primary_strategy.name,
            )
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

        # A frozen candidate carries an execution contract rather than ATR-derived
        # proxy exits. This branch is unreachable while the primary remains
        # no_trade, but keeps a future explicitly-enabled live adapter causal.
        meta = primary_decision.metadata or {}
        frozen_contract = bool(meta.get("frozen_execution_contract"))
        if frozen_contract:
            static_stop = meta.get("stop_price")
            catastrophic_stop_pct = meta.get("catastrophic_stop_pct")
            stop_atr_mult = meta.get("stop_atr_mult")
            if static_stop is not None:
                sl = float(static_stop)
            elif catastrophic_stop_pct is not None:
                distance = float(catastrophic_stop_pct)
                sl = live_price * (1.0 - distance if signal == Signal.LONG else 1.0 + distance)
            elif stop_atr_mult is not None:
                distance = float(stop_atr_mult) * atr
                sl = live_price - distance if signal == Signal.LONG else live_price + distance
            else:
                logger.warning("Frozen candidate has no valid stop; setup blocked")
                return None
            static_target = meta.get("target_price")
            has_target = static_target is not None and (
                (signal == Signal.LONG and float(static_target) > live_price)
                or (signal == Signal.SHORT and float(static_target) < live_price)
            )
            # Position requires a numeric TP even for fixed-time-only ETH. EntryEngine
            # uses frozen_has_take_profit to avoid placing this sentinel on exchange.
            tp = float(static_target) if has_target else live_price * (10.0 if signal == Signal.LONG else 0.1)
            meta = dict(meta)
            meta["combo_max_bars"] = int(meta.get("exit_bars", 1))
            meta["frozen_has_take_profit"] = bool(has_target)
            side_text = signal.value.upper()
            sl_mult = tp_mult = 0.0
        else:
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
            metadata=meta,
        )
