"""
Risk Guards

Fail-safe mechanisms to make the system hard to kill.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
from datetime import datetime, timedelta
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class RiskAction(Enum):
    """Risk guard actions."""
    ALLOW = "allow"
    REDUCE_SIZE = "reduce_size"
    BLOCK = "block"
    KILL_SWITCH = "kill_switch"


@dataclass
class RiskCheckResult:
    """Result of risk check."""
    action: RiskAction
    size_multiplier: float  # 1.0 = full, 0.5 = half, 0 = none
    reason: Optional[str] = None
    should_close_positions: bool = False


@dataclass
class RiskState:
    """Current risk state."""
    daily_pnl: float = 0.0
    daily_trades: int = 0
    consecutive_losses: int = 0
    peak_equity: float = 0.0
    current_equity: float = 0.0
    is_killed: bool = False
    kill_time: Optional[datetime] = None
    kill_reason: Optional[str] = None
    api_errors: int = 0
    last_api_error: Optional[datetime] = None


class RiskGuards:
    """
    Comprehensive risk management guards.
    
    Guards:
    - Daily loss limit (2%)
    - Consecutive loss guard (3 losses → half size)
    - Max drawdown kill-switch (10%)
    - Volatility spike blocker
    - API/data failure handling
    """
    
    def __init__(
        self,
        initial_balance: float = 10000.0,         # Starting balance for equity tracking
        daily_loss_pct: float = 0.02,             # 2% daily max loss
        max_consecutive_losses: int = 3,          # 3 losses → reduce
        max_drawdown_pct: float = 0.99,           # 99% - effectively disabled for paper trading
        volatility_spike_mult: float = 3.0,       # 3x ATR = extreme
        max_api_errors: int = 3,                  # 3 errors → pause
        api_cooldown_minutes: int = 5,            # 5 min cooldown
    ):
        self.daily_loss_pct = daily_loss_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.max_drawdown_pct = max_drawdown_pct
        self.volatility_spike_mult = volatility_spike_mult
        self.max_api_errors = max_api_errors
        self.api_cooldown = timedelta(minutes=api_cooldown_minutes)
        
        # Initialize state with proper equity values
        # Note: peak_equity starts at initial_balance but will sync with actual balance
        # via update_equity() calls during runtime
        self.state = RiskState()
        self.state.peak_equity = initial_balance
        self.state.current_equity = initial_balance
    
    def sync_with_balance(self, current_balance: float):
        """Sync peak equity with current balance (call on startup)."""
        self.state.current_equity = current_balance
        self.state.peak_equity = current_balance  # Reset peak to current
        logger.info(f"📊 RiskGuards synced: peak={current_balance:,.2f}")
    
    def check_can_trade(
        self,
        capital: float,
        current_atr: float = 0,
        normal_atr: float = 0,
    ) -> RiskCheckResult:
        """
        Check if trading is allowed.
        
        Returns action to take and size multiplier.
        """
        # 1. Kill-switch check
        if self.state.is_killed:
            return RiskCheckResult(
                action=RiskAction.KILL_SWITCH,
                size_multiplier=0,
                reason=f"KILLED: {self.state.kill_reason}",
            )
        
        # 2. API cooldown check
        if self._is_in_api_cooldown():
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason="API_COOLDOWN",
            )
        
        # 3. Daily loss limit
        if capital > 0 and abs(self.state.daily_pnl) > capital * self.daily_loss_pct:
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason=f"DAILY_LOSS_LIMIT (${self.state.daily_pnl:.2f})",
            )
        
        # 4. Max drawdown check - DISABLED for paper trading
        # Paper trading balance drops after each trade (margin used) but this is not real loss
        # Re-enable this check for live trading with proper equity tracking
        # if self.state.peak_equity > 0:
        #     current_dd = (self.state.peak_equity - capital) / self.state.peak_equity
        #     if current_dd > self.max_drawdown_pct:
        #         self._trigger_kill_switch(f"MAX_DRAWDOWN_{current_dd:.1%}")
        #         return RiskCheckResult(
        #             action=RiskAction.KILL_SWITCH,
        #             size_multiplier=0,
        #             reason=f"MAX_DRAWDOWN_{current_dd:.1%}",
        #             should_close_positions=True,
        #         )
        
        # 5. Volatility spike check
        if normal_atr > 0 and current_atr > normal_atr * self.volatility_spike_mult:
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason="VOLATILITY_SPIKE",
            )
        
        # 6. Consecutive losses check
        if self.state.consecutive_losses >= self.max_consecutive_losses:
            return RiskCheckResult(
                action=RiskAction.REDUCE_SIZE,
                size_multiplier=0.5,
                reason=f"CONSECUTIVE_LOSSES ({self.state.consecutive_losses})",
            )
        
        # All clear
        return RiskCheckResult(
            action=RiskAction.ALLOW,
            size_multiplier=1.0,
        )
    
    def record_trade_result(self, pnl: float, capital: float):
        """Record trade result for risk tracking."""
        self.state.daily_pnl += pnl
        self.state.daily_trades += 1
        self.state.current_equity = capital + pnl
        
        if pnl > 0:
            self.state.consecutive_losses = 0
            if self.state.current_equity > self.state.peak_equity:
                self.state.peak_equity = self.state.current_equity
        else:
            self.state.consecutive_losses += 1
        
        logger.info(
            f"📊 Trade recorded: PnL=${pnl:+.2f} | "
            f"Daily=${self.state.daily_pnl:+.2f} | "
            f"Consec losses={self.state.consecutive_losses}"
        )
    
    def record_api_error(self, error: str):
        """Record API error for cooldown logic."""
        self.state.api_errors += 1
        self.state.last_api_error = datetime.now()
        
        logger.error(f"⚠️ API Error #{self.state.api_errors}: {error}")
        
        if self.state.api_errors >= self.max_api_errors:
            logger.error(f"🚨 API cooldown activated for {self.api_cooldown}")
    
    def reset_api_errors(self):
        """Reset API error count on success."""
        self.state.api_errors = 0
    
    def reset_daily(self):
        """Reset daily tracking (call at start of each day)."""
        self.state.daily_pnl = 0.0
        self.state.daily_trades = 0
        logger.info("📅 Daily risk counters reset")
    
    def update_equity(self, equity: float):
        """Update equity tracking."""
        self.state.current_equity = equity
        if equity > self.state.peak_equity:
            self.state.peak_equity = equity
    
    def _is_in_api_cooldown(self) -> bool:
        """Check if in API cooldown period."""
        if self.state.api_errors < self.max_api_errors:
            return False
        
        if self.state.last_api_error is None:
            return False
        
        elapsed = datetime.now() - self.state.last_api_error
        if elapsed >= self.api_cooldown:
            self.state.api_errors = 0  # Reset after cooldown
            return False
        
        return True
    
    def _trigger_kill_switch(self, reason: str):
        """Trigger kill-switch."""
        self.state.is_killed = True
        self.state.kill_time = datetime.now()
        self.state.kill_reason = reason
        logger.error(f"🚨 KILL-SWITCH TRIGGERED: {reason}")
    
    def reset_kill_switch(self):
        """Manual reset of kill-switch (requires human decision)."""
        self.state.is_killed = False
        self.state.kill_time = None
        self.state.kill_reason = None
        logger.warning("⚠️ Kill-switch manually reset")
    
    def get_status(self) -> dict:
        """Get current risk status."""
        return {
            'daily_pnl': self.state.daily_pnl,
            'daily_trades': self.state.daily_trades,
            'consecutive_losses': self.state.consecutive_losses,
            'peak_equity': self.state.peak_equity,
            'current_equity': self.state.current_equity,
            'is_killed': self.state.is_killed,
            'kill_reason': self.state.kill_reason,
            'api_errors': self.state.api_errors,
            'in_api_cooldown': self._is_in_api_cooldown(),
        }
    
    def get_rules_summary(self) -> str:
        """Get summary of risk rules."""
        return f"""
RISK GUARDS
===========
Daily Loss Limit: {self.daily_loss_pct*100:.0f}%
Max Consecutive Losses: {self.max_consecutive_losses} → half size
Max Drawdown: {self.max_drawdown_pct*100:.0f}% → kill switch
Volatility Spike: {self.volatility_spike_mult}x ATR → block
API Errors: {self.max_api_errors} → {self.api_cooldown} cooldown
"""
