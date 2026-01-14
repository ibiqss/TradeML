"""
Performance Alerts Module

Monitors trading performance and generates warnings.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Callable
from enum import Enum


class AlertLevel(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertType(Enum):
    """Types of alerts."""
    DRAWDOWN = "drawdown"
    LOSS_STREAK = "loss_streak"
    WIN_STREAK = "win_streak"
    DAILY_LOSS = "daily_loss"
    DAILY_PROFIT = "daily_profit"
    POSITION_SIZE = "position_size"
    VOLATILITY = "volatility"


@dataclass
class Alert:
    """Performance alert."""
    alert_type: AlertType
    level: AlertLevel
    message: str
    value: float
    threshold: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    def __str__(self) -> str:
        emoji = {
            AlertLevel.INFO: "ℹ️",
            AlertLevel.WARNING: "⚠️",
            AlertLevel.CRITICAL: "🚨",
        }
        return f"{emoji[self.level]} [{self.level.value.upper()}] {self.message}"


@dataclass
class AlertConfig:
    """Alert thresholds configuration."""
    # Drawdown thresholds
    drawdown_warning_pct: float = 0.05  # 5%
    drawdown_critical_pct: float = 0.10  # 10%
    
    # Loss streak
    loss_streak_warning: int = 3
    loss_streak_critical: int = 5
    
    # Daily P&L
    daily_loss_warning_pct: float = 0.02  # 2%
    daily_loss_critical_pct: float = 0.05  # 5%
    daily_profit_notify_pct: float = 0.03  # 3%
    
    # Win streak (for info)
    win_streak_notify: int = 5


class PerformanceMonitor:
    """
    Monitors trading performance and generates alerts.
    
    Checks:
    - Drawdown levels
    - Loss/Win streaks
    - Daily P&L limits
    - Position concentration
    """
    
    def __init__(
        self,
        config: Optional[AlertConfig] = None,
        alert_callback: Optional[Callable[[Alert], None]] = None,
    ):
        """
        Initialize performance monitor.
        
        Args:
            config: Alert configuration
            alert_callback: Function to call when alert triggered
        """
        self.config = config or AlertConfig()
        self.alert_callback = alert_callback
        
        # State tracking
        self._peak_equity: float = 0.0
        self._current_equity: float = 0.0
        self._daily_start_equity: float = 0.0
        self._current_streak: int = 0  # Positive = wins, negative = losses
        self._trade_results: List[bool] = []  # True = win, False = loss
        self._alerts: List[Alert] = []
        self._last_daily_reset: datetime = datetime.utcnow()
        
        # Pause trading flags
        self._pause_trading: bool = False
        self._pause_reason: str = ""
    
    def initialize(self, initial_equity: float) -> None:
        """Initialize with starting equity."""
        self._peak_equity = initial_equity
        self._current_equity = initial_equity
        self._daily_start_equity = initial_equity
        self._last_daily_reset = datetime.utcnow()
    
    def update_equity(self, equity: float) -> List[Alert]:
        """
        Update current equity and check for alerts.
        
        Args:
            equity: Current portfolio equity
            
        Returns:
            List of triggered alerts
        """
        self._current_equity = equity
        alerts = []
        
        # Update peak
        if equity > self._peak_equity:
            self._peak_equity = equity
        
        # Check drawdown
        dd_alerts = self._check_drawdown()
        alerts.extend(dd_alerts)
        
        # Check daily P&L
        daily_alerts = self._check_daily_pnl()
        alerts.extend(daily_alerts)
        
        # Store and notify
        for alert in alerts:
            self._alerts.append(alert)
            if self.alert_callback:
                self.alert_callback(alert)
        
        return alerts
    
    def record_trade(self, pnl: float) -> List[Alert]:
        """
        Record trade result and check streaks.
        
        Args:
            pnl: Trade P&L
            
        Returns:
            List of triggered alerts
        """
        is_win = pnl > 0
        self._trade_results.append(is_win)
        alerts = []
        
        # Update streak
        if is_win:
            if self._current_streak >= 0:
                self._current_streak += 1
            else:
                self._current_streak = 1
        else:
            if self._current_streak <= 0:
                self._current_streak -= 1
            else:
                self._current_streak = -1
        
        # Check streak alerts
        streak_alerts = self._check_streaks()
        alerts.extend(streak_alerts)
        
        for alert in alerts:
            self._alerts.append(alert)
            if self.alert_callback:
                self.alert_callback(alert)
        
        return alerts
    
    def reset_daily(self) -> None:
        """Reset daily tracking (call at start of trading day)."""
        self._daily_start_equity = self._current_equity
        self._last_daily_reset = datetime.utcnow()
    
    def _check_drawdown(self) -> List[Alert]:
        """Check drawdown thresholds."""
        alerts = []
        
        if self._peak_equity <= 0:
            return alerts
        
        drawdown = (self._peak_equity - self._current_equity) / self._peak_equity
        
        if drawdown >= self.config.drawdown_critical_pct:
            self._pause_trading = True
            self._pause_reason = f"Critical drawdown: {drawdown:.1%}"
            
            alerts.append(Alert(
                alert_type=AlertType.DRAWDOWN,
                level=AlertLevel.CRITICAL,
                message=f"Critical drawdown reached: {drawdown:.1%}. Trading paused.",
                value=drawdown,
                threshold=self.config.drawdown_critical_pct,
            ))
        
        elif drawdown >= self.config.drawdown_warning_pct:
            alerts.append(Alert(
                alert_type=AlertType.DRAWDOWN,
                level=AlertLevel.WARNING,
                message=f"Drawdown warning: {drawdown:.1%}",
                value=drawdown,
                threshold=self.config.drawdown_warning_pct,
            ))
        
        return alerts
    
    def _check_daily_pnl(self) -> List[Alert]:
        """Check daily P&L thresholds."""
        alerts = []
        
        if self._daily_start_equity <= 0:
            return alerts
        
        daily_pnl = self._current_equity - self._daily_start_equity
        daily_pnl_pct = daily_pnl / self._daily_start_equity
        
        if daily_pnl_pct <= -self.config.daily_loss_critical_pct:
            self._pause_trading = True
            self._pause_reason = f"Daily loss limit: {daily_pnl_pct:.1%}"
            
            alerts.append(Alert(
                alert_type=AlertType.DAILY_LOSS,
                level=AlertLevel.CRITICAL,
                message=f"Daily loss limit reached: {daily_pnl_pct:.1%}. Trading paused for today.",
                value=daily_pnl_pct,
                threshold=self.config.daily_loss_critical_pct,
            ))
        
        elif daily_pnl_pct <= -self.config.daily_loss_warning_pct:
            alerts.append(Alert(
                alert_type=AlertType.DAILY_LOSS,
                level=AlertLevel.WARNING,
                message=f"Daily loss warning: {daily_pnl_pct:.1%}",
                value=daily_pnl_pct,
                threshold=self.config.daily_loss_warning_pct,
            ))
        
        elif daily_pnl_pct >= self.config.daily_profit_notify_pct:
            alerts.append(Alert(
                alert_type=AlertType.DAILY_PROFIT,
                level=AlertLevel.INFO,
                message=f"Great day! Daily profit: +{daily_pnl_pct:.1%}",
                value=daily_pnl_pct,
                threshold=self.config.daily_profit_notify_pct,
            ))
        
        return alerts
    
    def _check_streaks(self) -> List[Alert]:
        """Check win/loss streak thresholds."""
        alerts = []
        
        if self._current_streak <= -self.config.loss_streak_critical:
            self._pause_trading = True
            self._pause_reason = f"Loss streak: {abs(self._current_streak)} in a row"
            
            alerts.append(Alert(
                alert_type=AlertType.LOSS_STREAK,
                level=AlertLevel.CRITICAL,
                message=f"Critical loss streak: {abs(self._current_streak)} losses in a row. Trading paused.",
                value=abs(self._current_streak),
                threshold=self.config.loss_streak_critical,
            ))
        
        elif self._current_streak <= -self.config.loss_streak_warning:
            alerts.append(Alert(
                alert_type=AlertType.LOSS_STREAK,
                level=AlertLevel.WARNING,
                message=f"Loss streak warning: {abs(self._current_streak)} losses in a row",
                value=abs(self._current_streak),
                threshold=self.config.loss_streak_warning,
            ))
        
        elif self._current_streak >= self.config.win_streak_notify:
            alerts.append(Alert(
                alert_type=AlertType.WIN_STREAK,
                level=AlertLevel.INFO,
                message=f"Win streak! {self._current_streak} wins in a row 🔥",
                value=self._current_streak,
                threshold=self.config.win_streak_notify,
            ))
        
        return alerts
    
    @property
    def is_trading_paused(self) -> bool:
        """Check if trading is paused due to alerts."""
        return self._pause_trading
    
    @property
    def pause_reason(self) -> str:
        """Get reason for trading pause."""
        return self._pause_reason
    
    def resume_trading(self) -> None:
        """Resume trading (call after reviewing situation)."""
        self._pause_trading = False
        self._pause_reason = ""
    
    def get_recent_alerts(self, hours: int = 24) -> List[Alert]:
        """Get alerts from past N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [a for a in self._alerts if a.timestamp >= cutoff]
    
    def get_stats(self) -> dict:
        """Get current monitoring stats."""
        dd = 0
        if self._peak_equity > 0:
            dd = (self._peak_equity - self._current_equity) / self._peak_equity
        
        daily_pnl = 0
        if self._daily_start_equity > 0:
            daily_pnl = (self._current_equity - self._daily_start_equity) / self._daily_start_equity
        
        return {
            'current_equity': self._current_equity,
            'peak_equity': self._peak_equity,
            'drawdown': dd,
            'daily_pnl': daily_pnl,
            'current_streak': self._current_streak,
            'is_paused': self._pause_trading,
            'pause_reason': self._pause_reason,
            'total_alerts': len(self._alerts),
        }
