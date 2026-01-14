"""
Risk Manager Module

Validates all strategy signals and enforces risk management rules.
Every trade MUST be approved by the risk manager before execution.
"""

from typing import Optional, Dict
from dataclasses import dataclass
from datetime import datetime, timedelta
import yaml
from pathlib import Path

from core.events import (
    StrategySignalEvent,
    RiskApprovedEvent,
    RiskRejectedEvent,
)
from core.enums import Side, OrderType
from risk.position_sizing import PositionSizer
from risk.correlation import CorrelationFilter


@dataclass
class CooldownConfig:
    """Cooldown configuration."""
    time_cooldown_seconds: int = 300  # 5 minutes between signals
    loss_cooldown_count: int = 3  # Pause after 3 consecutive losses
    loss_cooldown_seconds: int = 3600  # 1 hour cooldown after loss streak
    symbol_cooldown_seconds: int = 600  # 10 min cooldown per symbol


@dataclass
class RiskConfig:
    """Risk management configuration."""
    max_position_size: float = 0.1
    max_positions: int = 5
    max_portfolio_risk: float = 0.02
    max_daily_drawdown: float = 0.05
    max_total_drawdown: float = 0.15
    default_stop_loss_pct: float = 0.02
    default_take_profit_pct: float = 0.04
    cooldown: CooldownConfig = None
    
    def __post_init__(self):
        if self.cooldown is None:
            self.cooldown = CooldownConfig()
    
    @classmethod
    def from_yaml(cls, path: str) -> "RiskConfig":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Parse cooldown config
        cd = data.get('cooldown', {})
        cooldown = CooldownConfig(
            time_cooldown_seconds=cd.get('time_cooldown_seconds', 300),
            loss_cooldown_count=cd.get('loss_cooldown_count', 3),
            loss_cooldown_seconds=cd.get('loss_cooldown_seconds', 3600),
            symbol_cooldown_seconds=cd.get('symbol_cooldown_seconds', 600),
        )
        
        return cls(
            max_position_size=data.get('position_limits', {}).get('max_position_size', 0.1),
            max_positions=data.get('position_limits', {}).get('max_positions', 5),
            max_portfolio_risk=data.get('position_limits', {}).get('max_portfolio_risk', 0.02),
            max_daily_drawdown=data.get('drawdown', {}).get('max_daily_drawdown', 0.05),
            max_total_drawdown=data.get('drawdown', {}).get('max_total_drawdown', 0.15),
            default_stop_loss_pct=data.get('stop_loss', {}).get('default_pct', 0.02),
            default_take_profit_pct=data.get('take_profit', {}).get('default_pct', 0.04),
            cooldown=cooldown,
        )


class RiskManager:
    """
    Risk Manager validates all trading signals.
    
    Responsibilities:
    - Position size limits
    - Portfolio exposure limits
    - Drawdown controls
    - Stop loss enforcement
    - Correlation/concentration checks
    - Signal cooldown (prevent spam)
    """
    
    def __init__(self, config: RiskConfig, portfolio=None):
        """
        Initialize risk manager.
        
        Args:
            config: Risk configuration
            portfolio: Portfolio instance for checking positions/equity
        """
        self.config = config
        self.portfolio = portfolio
        self.position_sizer = PositionSizer(config)
        self.correlation_filter = CorrelationFilter()
        
        # Daily tracking
        self._daily_pnl = 0.0
        self._daily_start_equity = 0.0
        self._rejected_signals: list[RiskRejectedEvent] = []
        
        # Cooldown tracking
        self._last_signal_time: datetime = datetime.min
        self._symbol_last_signal: Dict[str, datetime] = {}
        self._consecutive_losses: int = 0
        self._loss_cooldown_until: datetime = datetime.min
    
    def set_portfolio(self, portfolio) -> None:
        """Set portfolio reference."""
        self.portfolio = portfolio
        if portfolio:
            self._daily_start_equity = portfolio.equity
    
    def validate_signal(
        self,
        signal: StrategySignalEvent,
        current_price: float
    ) -> RiskApprovedEvent | RiskRejectedEvent:
        """
        Validate a strategy signal against risk rules.
        
        Args:
            signal: Strategy signal to validate
            current_price: Current market price
            
        Returns:
            RiskApprovedEvent if approved, RiskRejectedEvent if rejected
        """
        # Check cooldowns first
        rejection = self._check_cooldowns(signal.symbol)
        if rejection:
            return rejection
        
        # Check drawdown limits
        rejection = self._check_drawdown()
        if rejection:
            return rejection
        
        # Check position limits
        rejection = self._check_position_limits(signal.symbol)
        if rejection:
            return rejection
        
        # Check correlation filter
        rejection = self._check_correlation(signal.symbol, signal.side)
        if rejection:
            return rejection
        
        # Calculate position size
        quantity = self._calculate_quantity(signal, current_price)
        if quantity <= 0:
            return self._reject(signal, "Calculated quantity is zero or negative")
        
        # Check exposure limits
        rejection = self._check_exposure(signal.side, quantity, current_price)
        if rejection:
            return rejection
        
        # Calculate stop loss and take profit
        stop_loss = signal.stop_loss
        take_profit = signal.take_profit
        
        if stop_loss is None:
            if signal.side == Side.BUY:
                stop_loss = current_price * (1 - self.config.default_stop_loss_pct)
            else:
                stop_loss = current_price * (1 + self.config.default_stop_loss_pct)
        
        if take_profit is None:
            if signal.side == Side.BUY:
                take_profit = current_price * (1 + self.config.default_take_profit_pct)
            else:
                take_profit = current_price * (1 - self.config.default_take_profit_pct)
        
        # Update cooldown tracking
        self._update_signal_time(signal.symbol)
        
        # Approved!
        return RiskApprovedEvent(
            signal_event_id=signal.event_id,
            symbol=signal.symbol,
            side=signal.side,
            approved_quantity=quantity,
            order_type=OrderType.MARKET,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
    
    def _check_cooldowns(self, symbol: str) -> Optional[RiskRejectedEvent]:
        """Check if any cooldowns are active."""
        now = datetime.utcnow()
        cd = self.config.cooldown
        
        # Check loss streak cooldown
        if now < self._loss_cooldown_until:
            remaining = (self._loss_cooldown_until - now).seconds
            return RiskRejectedEvent(
                symbol=symbol,
                reason=f"Loss streak cooldown active. {remaining}s remaining."
            )
        
        # Check global time cooldown
        time_since_last = (now - self._last_signal_time).total_seconds()
        if time_since_last < cd.time_cooldown_seconds:
            remaining = cd.time_cooldown_seconds - time_since_last
            return RiskRejectedEvent(
                symbol=symbol,
                reason=f"Signal cooldown active. {remaining:.0f}s remaining."
            )
        
        # Check symbol-specific cooldown
        if symbol in self._symbol_last_signal:
            symbol_time_since = (now - self._symbol_last_signal[symbol]).total_seconds()
            if symbol_time_since < cd.symbol_cooldown_seconds:
                remaining = cd.symbol_cooldown_seconds - symbol_time_since
                return RiskRejectedEvent(
                    symbol=symbol,
                    reason=f"Symbol cooldown active for {symbol}. {remaining:.0f}s remaining."
                )
        
        return None
    
    def _update_signal_time(self, symbol: str) -> None:
        """Update cooldown tracking after approved signal."""
        now = datetime.utcnow()
        self._last_signal_time = now
        self._symbol_last_signal[symbol] = now
    
    def record_trade_result(self, is_win: bool) -> None:
        """
        Record trade result for cooldown tracking.
        
        Args:
            is_win: True if trade was profitable
        """
        if is_win:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            
            # Check if we need to trigger loss cooldown
            if self._consecutive_losses >= self.config.cooldown.loss_cooldown_count:
                self._loss_cooldown_until = datetime.utcnow() + timedelta(
                    seconds=self.config.cooldown.loss_cooldown_seconds
                )
                self._consecutive_losses = 0  # Reset after cooldown set
    
    def _check_correlation(self, symbol: str, side: Side) -> Optional[RiskRejectedEvent]:
        """Check correlation filter."""
        can_trade, reason = self.correlation_filter.can_trade(symbol, side)
        if not can_trade:
            return RiskRejectedEvent(symbol=symbol, reason=reason)
        return None
    
    def _check_drawdown(self) -> Optional[RiskRejectedEvent]:
        """Check if drawdown limits are breached."""
        if self.portfolio is None:
            return None
        
        # Check daily drawdown
        if self._daily_start_equity > 0:
            daily_dd = (self._daily_start_equity - self.portfolio.equity) / self._daily_start_equity
            if daily_dd >= self.config.max_daily_drawdown:
                return RiskRejectedEvent(
                    symbol="",
                    reason=f"Daily drawdown limit reached: {daily_dd:.2%}"
                )
        
        # Check total drawdown
        if self.portfolio.peak_equity > 0:
            total_dd = (self.portfolio.peak_equity - self.portfolio.equity) / self.portfolio.peak_equity
            if total_dd >= self.config.max_total_drawdown:
                return RiskRejectedEvent(
                    symbol="",
                    reason=f"Total drawdown limit reached: {total_dd:.2%}"
                )
        
        return None
    
    def _check_position_limits(self, symbol: str) -> Optional[RiskRejectedEvent]:
        """Check if position limits are breached."""
        if self.portfolio is None:
            return None
        
        # Check max positions
        if len(self.portfolio.positions) >= self.config.max_positions:
            # Allow if already in this symbol
            if symbol not in self.portfolio.positions:
                return RiskRejectedEvent(
                    symbol=symbol,
                    reason=f"Max positions limit reached: {self.config.max_positions}"
                )
        
        return None
    
    def _check_exposure(
        self,
        side: Side,
        quantity: float,
        price: float
    ) -> Optional[RiskRejectedEvent]:
        """Check if exposure limits would be breached."""
        if self.portfolio is None:
            return None
        
        # Calculate new exposure
        new_value = quantity * price
        max_value = self.portfolio.equity * self.config.max_position_size
        
        if new_value > max_value:
            return RiskRejectedEvent(
                symbol="",
                reason=f"Position size exceeds limit: {new_value:.2f} > {max_value:.2f}"
            )
        
        return None
    
    def _calculate_quantity(
        self,
        signal: StrategySignalEvent,
        current_price: float
    ) -> float:
        """Calculate position quantity using position sizer."""
        if self.portfolio is None:
            return 0.0
        
        return self.position_sizer.calculate_quantity(
            equity=self.portfolio.equity,
            price=current_price,
            stop_loss=signal.stop_loss,
            signal_strength=signal.signal_strength,
        )
    
    def _reject(
        self,
        signal: StrategySignalEvent,
        reason: str
    ) -> RiskRejectedEvent:
        """Create rejection event."""
        event = RiskRejectedEvent(
            signal_event_id=signal.event_id,
            symbol=signal.symbol,
            reason=reason,
        )
        self._rejected_signals.append(event)
        return event
    
    def on_position_opened(self, symbol: str, side: Side) -> None:
        """Notify correlation filter of new position."""
        self.correlation_filter.add_position(symbol, side)
    
    def on_position_closed(self, symbol: str) -> None:
        """Notify correlation filter of closed position."""
        self.correlation_filter.remove_position(symbol)
    
    def reset_daily(self) -> None:
        """Reset daily tracking. Call at start of each trading day."""
        if self.portfolio:
            self._daily_start_equity = self.portfolio.equity
        self._daily_pnl = 0.0
    
    def update_daily_pnl(self, pnl: float) -> None:
        """Update daily PnL tracking."""
        self._daily_pnl += pnl
    
    def reset(self) -> None:
        """Full reset."""
        self._consecutive_losses = 0
        self._loss_cooldown_until = datetime.min
        self._symbol_last_signal.clear()
        self.correlation_filter.reset()
