# -*- coding: utf-8 -*-
"""
Metrics exporter: writes bot metrics to JSON file for dashboard consumption.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from .config import logger
from .durable_storage import atomic_json_write


class MetricsExporter:
    """Export bot metrics to a JSON file for external dashboards."""

    DEFAULT_PATH = (
        Path(__file__).parent.parent.parent / "logs" / "runtime" / "metrics.json"
    )

    def __init__(self, path: Optional[Path] = None):
        self._path = path or self.DEFAULT_PATH

    def export(
        self,
        balance: float,
        position: Optional[dict],
        stats: dict,
        risk_state: dict,
        config_summary: dict,
        strategy_state: Optional[dict] = None,
        data_state: Optional[dict] = None,
        paper_state: Optional[dict] = None,
    ) -> None:
        """Write current metrics snapshot to JSON file.

        Args:
            balance: Current account balance
            position: Active position info dict or None
            stats: Bot stats (trades, wins, losses, pnl)
            risk_state: Risk engine state
            config_summary: Active config parameters
        """
        try:
            metrics = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "balance": balance,
                "has_position": position is not None,
                "position": position,
                "stats": stats,
                "risk": risk_state,
                "config": config_summary,
                "strategy": strategy_state or {},
                "data_pipeline": data_state or {},
                "paper": paper_state or {},
            }
            atomic_json_write(self._path, metrics)
        except Exception as e:
            logger.debug(f"Metrics export failed: {e}")

    def build_position_dict(self, pos) -> Optional[dict]:
        """Convert Position dataclass to serializable dict."""
        if pos is None:
            return None
        return {
            "side": pos.side,
            "entry_price": pos.entry_price,
            "size": pos.size,
            "stop_loss": pos.stop_loss,
            "take_profit": pos.take_profit,
            "entry_time": pos.entry_time.isoformat() if pos.entry_time else None,
            "bars_in_trade": pos.bars_in_trade,
            "highest_pnl": pos.highest_pnl,
            "breakeven_done": pos.breakeven_done,
        }

    def build_risk_dict(self, risk_engine) -> dict:
        """Extract risk engine state."""
        return {
            "daily_pnl": risk_engine.daily_pnl,
            "daily_trades": risk_engine.daily_trades,
            "consecutive_losses": risk_engine.consecutive_losses,
            "highest_balance": risk_engine.highest_balance,
            "paused": risk_engine.pause_until is not None,
            "pause_until": risk_engine.pause_until.isoformat()
            if risk_engine.pause_until
            else None,
            "open_positions": getattr(risk_engine, "_open_positions", 0),
            "open_exposure": getattr(risk_engine, "_open_exposure", {}),
        }

    def build_config_dict(self, config) -> dict:
        """Extract key config parameters."""
        return {
            "symbol": config.symbol,
            "timeframe": config.timeframe,
            "leverage": config.leverage,
            "risk_per_trade": config.risk_per_trade,
            "dry_run": config.dry_run,
            "exchange_environment": getattr(config, "exchange_environment", "paper"),
            "margin_mode": getattr(config, "margin_mode", "isolated"),
            "hedge_mode": getattr(config, "hedge_mode", False),
            "live_mainnet_approved": getattr(config, "live_mainnet_approved", False),
            "live_kill_switch_path": getattr(config, "live_kill_switch_path", "config/live_kill_switch"),
            "live_circuit_breaker_errors": getattr(config, "live_circuit_breaker_errors", 5),
            "sl_atr_mult": config.sl_atr_mult,
            "tp_atr_mult": config.tp_atr_mult,
            "strategy_mode": getattr(config, "strategy_mode", "ml_rules"),
            "ml_shadow_mode": getattr(config, "ml_shadow_mode", False),
            "auto_strategy_discovery": getattr(
                config, "auto_strategy_discovery", False
            ),
            "discovery_interval_minutes": getattr(
                config, "discovery_interval_minutes", 0
            ),
            "max_positions": getattr(config, "max_positions", 1),
            "max_total_exposure_pct": getattr(config, "max_total_exposure_pct", 1.0),
        }
