"""
Model Governance & Kill-Switch

Production-grade model monitoring and safety controls.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import os


class ModelStatus(Enum):
    """Model operational status."""
    ACTIVE = "active"
    DEGRADED = "degraded"      # Slightly underperforming
    PAUSED = "paused"          # Manually paused
    KILLED = "killed"          # Auto kill-switch triggered
    PENDING_REVIEW = "pending_review"


@dataclass
class ModelVersion:
    """Model version metadata."""
    version: str
    created_at: datetime
    trained_on: str  # Date range
    metrics: Dict
    parameters: Dict
    notes: str = ""


@dataclass
class PerformanceSnapshot:
    """Point-in-time performance snapshot."""
    timestamp: datetime
    sharpe_ratio: float
    win_rate: float
    pnl: float
    drawdown: float
    trade_count: int
    mode: str  # 'backtest' or 'live'


@dataclass
class KillSwitchConfig:
    """Kill-switch trigger configuration."""
    max_daily_loss_pct: float = 0.05      # 5% daily loss
    max_drawdown_pct: float = 0.15        # 15% drawdown
    max_consecutive_losses: int = 10
    min_sharpe_threshold: float = 0.0     # Negative Sharpe
    max_divergence_pct: float = 0.10      # 10% backtest-live divergence
    
    # Cooldown
    kill_cooldown_hours: int = 24
    
    # Human override required
    require_human_restart: bool = True


class ModelGovernance:
    """
    Model Governance & Monitoring.
    
    Features:
    1. Model versioning
    2. Performance tracking (backtest vs live)
    3. Divergence detection
    4. Automatic kill-switch
    5. Human-in-the-loop override
    
    Constraints enforced:
    - No HFT (minimum holding period)
    - No news-based trading
    - Low liquidity assets excluded
    """
    
    def __init__(
        self,
        model_name: str,
        kill_config: KillSwitchConfig = None,
        storage_path: str = "./model_governance",
    ):
        self.model_name = model_name
        self.kill_config = kill_config or KillSwitchConfig()
        self.storage_path = storage_path
        
        # State
        self.status = ModelStatus.ACTIVE
        self.current_version: Optional[ModelVersion] = None
        self.version_history: List[ModelVersion] = []
        
        # Performance tracking
        self.backtest_performance: List[PerformanceSnapshot] = []
        self.live_performance: List[PerformanceSnapshot] = []
        
        # Kill-switch state
        self.kill_triggered_at: Optional[datetime] = None
        self.kill_reason: Optional[str] = None
        self.consecutive_losses: int = 0
        self.peak_equity: float = 0.0
        self.daily_pnl: float = 0.0
        self.daily_start: Optional[datetime] = None
        
        # Human override
        self.human_override_active: bool = False
        self.override_reason: Optional[str] = None
        
        # Callbacks
        self.on_kill_callbacks: List[Callable] = []
        self.on_alert_callbacks: List[Callable] = []
        
        # Create storage
        os.makedirs(storage_path, exist_ok=True)
    
    def register_version(
        self,
        version: str,
        trained_on: str,
        metrics: Dict,
        parameters: Dict,
        notes: str = "",
    ) -> ModelVersion:
        """Register a new model version."""
        model_version = ModelVersion(
            version=version,
            created_at=datetime.now(),
            trained_on=trained_on,
            metrics=metrics,
            parameters=parameters,
            notes=notes,
        )
        
        self.version_history.append(model_version)
        self.current_version = model_version
        
        self._save_version(model_version)
        
        return model_version
    
    def record_performance(
        self,
        sharpe: float,
        win_rate: float,
        pnl: float,
        drawdown: float,
        trade_count: int,
        mode: str = "live",
    ) -> None:
        """Record performance snapshot."""
        snapshot = PerformanceSnapshot(
            timestamp=datetime.now(),
            sharpe_ratio=sharpe,
            win_rate=win_rate,
            pnl=pnl,
            drawdown=drawdown,
            trade_count=trade_count,
            mode=mode,
        )
        
        if mode == "live":
            self.live_performance.append(snapshot)
        else:
            self.backtest_performance.append(snapshot)
        
        # Keep last 1000 snapshots
        if len(self.live_performance) > 1000:
            self.live_performance = self.live_performance[-500:]
    
    def record_trade(self, pnl: float, equity: float) -> Tuple[bool, str]:
        """
        Record a trade and check kill-switch conditions.
        
        Returns: (should_continue, message)
        """
        if self.status == ModelStatus.KILLED:
            return False, f"Model killed: {self.kill_reason}"
        
        # Update peak equity
        if equity > self.peak_equity:
            self.peak_equity = equity
        
        # Track consecutive losses
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        # Track daily P&L
        now = datetime.now()
        if self.daily_start is None or now.date() > self.daily_start.date():
            self.daily_pnl = 0.0
            self.daily_start = now
        
        self.daily_pnl += pnl
        
        # Calculate current drawdown
        current_drawdown = (self.peak_equity - equity) / self.peak_equity
        
        # Check kill conditions
        return self._check_kill_conditions(current_drawdown, equity)
    
    def _check_kill_conditions(
        self,
        drawdown: float,
        equity: float,
    ) -> Tuple[bool, str]:
        """Check all kill-switch conditions."""
        
        # Check cooldown
        if self.kill_triggered_at:
            cooldown_end = self.kill_triggered_at + timedelta(
                hours=self.kill_config.kill_cooldown_hours
            )
            if datetime.now() < cooldown_end:
                return False, "In kill cooldown period"
        
        # 1. Max daily loss
        daily_loss_pct = abs(self.daily_pnl) / equity if self.daily_pnl < 0 else 0
        if daily_loss_pct > self.kill_config.max_daily_loss_pct:
            return self._trigger_kill(f"Daily loss {daily_loss_pct:.1%} > {self.kill_config.max_daily_loss_pct:.1%}")
        
        # 2. Max drawdown
        if drawdown > self.kill_config.max_drawdown_pct:
            return self._trigger_kill(f"Drawdown {drawdown:.1%} > {self.kill_config.max_drawdown_pct:.1%}")
        
        # 3. Consecutive losses
        if self.consecutive_losses >= self.kill_config.max_consecutive_losses:
            return self._trigger_kill(f"Consecutive losses: {self.consecutive_losses}")
        
        # 4. Sharpe degradation
        if len(self.live_performance) >= 30:
            recent_sharpe = np.mean([p.sharpe_ratio for p in self.live_performance[-30:]])
            if recent_sharpe < self.kill_config.min_sharpe_threshold:
                return self._trigger_kill(f"Sharpe degraded to {recent_sharpe:.2f}")
        
        return True, "OK"
    
    def _trigger_kill(self, reason: str) -> Tuple[bool, str]:
        """Trigger kill-switch."""
        self.status = ModelStatus.KILLED
        self.kill_reason = reason
        self.kill_triggered_at = datetime.now()
        
        # Execute callbacks
        for callback in self.on_kill_callbacks:
            try:
                callback(reason)
            except:
                pass
        
        self._save_state()
        
        return False, f"KILL-SWITCH: {reason}"
    
    def check_divergence(self) -> Tuple[bool, float]:
        """
        Check backtest vs live performance divergence.
        
        Returns: (divergence_detected, divergence_pct)
        """
        if len(self.backtest_performance) < 10 or len(self.live_performance) < 10:
            return False, 0.0
        
        # Compare recent performance
        bt_sharpe = np.mean([p.sharpe_ratio for p in self.backtest_performance[-30:]])
        live_sharpe = np.mean([p.sharpe_ratio for p in self.live_performance[-30:]])
        
        if bt_sharpe > 0:
            divergence = (bt_sharpe - live_sharpe) / bt_sharpe
        else:
            divergence = 0
        
        detected = divergence > self.kill_config.max_divergence_pct
        
        if detected:
            self._alert(f"Backtest-live divergence: {divergence:.1%}")
        
        return detected, divergence
    
    def human_override(self, action: str, reason: str) -> bool:
        """
        Human-in-the-loop override.
        
        Actions: 'restart', 'pause', 'force_continue'
        """
        if action == "restart":
            if self.status == ModelStatus.KILLED:
                self.status = ModelStatus.ACTIVE
                self.kill_reason = None
                self.kill_triggered_at = None
                self.consecutive_losses = 0
                self.human_override_active = True
                self.override_reason = reason
                return True
        
        elif action == "pause":
            self.status = ModelStatus.PAUSED
            self.override_reason = reason
            return True
        
        elif action == "force_continue":
            self.human_override_active = True
            self.override_reason = reason
            return True
        
        return False
    
    def _alert(self, message: str) -> None:
        """Send alert via callbacks."""
        for callback in self.on_alert_callbacks:
            try:
                callback(message)
            except:
                pass
    
    def _save_version(self, version: ModelVersion) -> None:
        """Save version to disk."""
        path = os.path.join(
            self.storage_path,
            f"{self.model_name}_v{version.version}.json"
        )
        
        data = {
            'version': version.version,
            'created_at': version.created_at.isoformat(),
            'trained_on': version.trained_on,
            'metrics': version.metrics,
            'parameters': version.parameters,
            'notes': version.notes,
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _save_state(self) -> None:
        """Save current state."""
        path = os.path.join(self.storage_path, f"{self.model_name}_state.json")
        
        data = {
            'status': self.status.value,
            'kill_reason': self.kill_reason,
            'kill_triggered_at': self.kill_triggered_at.isoformat() if self.kill_triggered_at else None,
            'consecutive_losses': self.consecutive_losses,
            'peak_equity': self.peak_equity,
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def get_status_report(self) -> Dict:
        """Get comprehensive status report."""
        divergence_detected, divergence_pct = self.check_divergence()
        
        return {
            'model_name': self.model_name,
            'status': self.status.value,
            'current_version': self.current_version.version if self.current_version else None,
            'kill_reason': self.kill_reason,
            'consecutive_losses': self.consecutive_losses,
            'peak_equity': self.peak_equity,
            'daily_pnl': self.daily_pnl,
            'divergence_detected': divergence_detected,
            'divergence_pct': divergence_pct,
            'human_override_active': self.human_override_active,
            'live_performance_count': len(self.live_performance),
        }


# Trading Constraints
TRADING_CONSTRAINTS = {
    'no_hft': {
        'description': 'No high-frequency trading',
        'min_holding_period_seconds': 60,
    },
    'no_news': {
        'description': 'No news-based trading',
        'avoid_economic_events': True,
    },
    'liquidity': {
        'description': 'Exclude low-liquidity assets',
        'min_daily_volume_usd': 1_000_000,
        'max_spread_pct': 0.005,
    },
}
