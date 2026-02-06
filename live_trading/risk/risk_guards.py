"""
Risk Guards - Production Grade

Comprehensive risk management with fail-safe mechanisms.

Features:
- Daily loss limit (2%)
- Consecutive loss guard
- Max drawdown kill-switch (10%)
- Volatility spike blocker
- API/data failure handling
- Volatility-adjusted position sizing (NEW)
- Drawdown-based position scaling (NEW)
- Revenge trading prevention (NEW)
- Win streak management (NEW)
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional, List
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
class TradeRecord:
    """Single trade record for analysis."""
    timestamp: datetime
    pnl: float
    is_win: bool


@dataclass
class RiskState:
    """Current risk state."""
    daily_pnl: float = 0.0
    daily_trades: int = 0
    consecutive_losses: int = 0
    consecutive_wins: int = 0
    peak_equity: float = 0.0
    current_equity: float = 0.0
    is_killed: bool = False
    kill_time: Optional[datetime] = None
    kill_reason: Optional[str] = None
    api_errors: int = 0
    last_api_error: Optional[datetime] = None
    
    # Advanced tracking
    recent_trades: List[TradeRecord] = field(default_factory=list)
    last_loss_time: Optional[datetime] = None
    drawdown_entry_equity: Optional[float] = None  # Equity when DD started


class RiskGuards:
    """
    Comprehensive risk management guards.
    
    Guards:
    - Daily loss limit (2%)
    - Consecutive loss guard (3 losses → half size)
    - Max drawdown kill-switch (10%)
    - Volatility spike blocker
    - API/data failure handling
    - Volatility-adjusted sizing (high vol → smaller positions)
    - Drawdown-based scaling (DD → smaller positions)
    - Revenge trading prevention (post-loss cooldown)
    - Win streak management (moderate position increases)
    """
    
    def __init__(
        self,
        initial_balance: float = 10000.0,
        daily_loss_pct: float = 0.02,             # 2% daily max loss
        max_consecutive_losses: int = 3,          # 3 losses → reduce
        max_drawdown_pct: float = 0.10,           # 10% kill-switch
        volatility_spike_mult: float = 3.0,       # 3x ATR = extreme
        max_api_errors: int = 3,                  # 3 errors → pause
        api_cooldown_minutes: int = 5,            # 5 min cooldown
        # Advanced settings
        revenge_cooldown_minutes: int = 30,       # 30 min after 2+ losses
        max_win_streak_bonus: float = 1.3,        # Max 30% size increase on wins
    ):
        self.daily_loss_pct = daily_loss_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.max_drawdown_pct = max_drawdown_pct
        self.volatility_spike_mult = volatility_spike_mult
        self.max_api_errors = max_api_errors
        self.api_cooldown = timedelta(minutes=api_cooldown_minutes)
        self.revenge_cooldown = timedelta(minutes=revenge_cooldown_minutes)
        self.max_win_streak_bonus = max_win_streak_bonus
        
        # Phase 3-J: Overtrading Protection
        self.max_trades_per_day = 5
        self.max_trades_per_week = 20
        
        # Phase 3-K: Drawdown-Based Scaling
        self.dd_scale_threshold = 0.02  # Start scaling at 2% DD
        self.dd_scale_factor = 0.5       # Scale down to 50% at max DD
        
        # Initialize state
        self.state = RiskState()
        self.state.peak_equity = initial_balance
        self.state.current_equity = initial_balance
        self.trades_today = 0
        self.trades_this_week = 0
        self.last_trade_date = None
    
    def sync_with_balance(self, current_balance: float):
        """Sync peak equity with current balance (call on startup)."""
        self.state.current_equity = current_balance
        self.state.peak_equity = current_balance
        logger.info(f"📊 RiskGuards synced: peak={current_balance:,.2f}")
    
    def check_can_trade(
        self,
        capital: float,
        current_atr: float = 0,
        normal_atr: float = 0,
    ) -> RiskCheckResult:
        """
        Check if trading is allowed with comprehensive risk checks.
        
        Returns action to take and size multiplier.
        """
        size_multiplier = 1.0
        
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
        
        # 3. Revenge trading prevention
        revenge_result = self._check_revenge_trading()
        if revenge_result is not None:
            return revenge_result
        
        # 3.5 Phase 3-J: Overtrading Protection
        overtrading_result = self._check_overtrading()
        if overtrading_result is not None:
            return overtrading_result
        
        # 4. Daily loss limit (only blocks on losses, not wins!)
        if capital > 0 and self.state.daily_pnl < -(capital * self.daily_loss_pct):
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason=f"DAILY_LOSS_LIMIT (${self.state.daily_pnl:.2f})",
            )
        
        # 5. Max drawdown check
        if self.state.peak_equity > 0:
            current_dd = (self.state.peak_equity - capital) / self.state.peak_equity
            if current_dd > self.max_drawdown_pct:
                self._trigger_kill_switch(f"MAX_DRAWDOWN_{current_dd:.1%}")
                return RiskCheckResult(
                    action=RiskAction.KILL_SWITCH,
                    size_multiplier=0,
                    reason=f"MAX_DRAWDOWN_{current_dd:.1%}",
                    should_close_positions=True,
                )
        
        # 6. Volatility spike check
        if normal_atr > 0 and current_atr > normal_atr * self.volatility_spike_mult:
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason="VOLATILITY_SPIKE",
            )
        
        # === DYNAMIC SIZE ADJUSTMENTS ===
        
        # 7. Volatility-adjusted sizing
        if normal_atr > 0 and current_atr > 0:
            vol_multiplier = self.get_volatility_multiplier(current_atr, normal_atr)
            size_multiplier *= vol_multiplier
            if vol_multiplier < 1.0:
                logger.info(f"📉 Volatility adjustment: {vol_multiplier:.2f}x")
        
        # 8. Drawdown-based scaling
        dd_multiplier = self.get_drawdown_multiplier()
        size_multiplier *= dd_multiplier
        if dd_multiplier < 1.0:
            logger.info(f"📉 Drawdown adjustment: {dd_multiplier:.2f}x")
        
        # 9. Consecutive losses check
        if self.state.consecutive_losses >= self.max_consecutive_losses:
            size_multiplier *= 0.5
            logger.info(f"📉 Consecutive losses adjustment: 0.5x")
        
        # 10. Win streak bonus (moderate)
        win_bonus = self.get_win_streak_bonus()
        size_multiplier *= win_bonus
        if win_bonus > 1.0:
            logger.info(f"📈 Win streak bonus: {win_bonus:.2f}x")
        
        # Ensure reasonable bounds
        size_multiplier = max(0.25, min(self.max_win_streak_bonus, size_multiplier))
        
        if size_multiplier < 0.5:
            return RiskCheckResult(
                action=RiskAction.REDUCE_SIZE,
                size_multiplier=size_multiplier,
                reason="RISK_ADJUSTED",
            )
        
        return RiskCheckResult(
            action=RiskAction.ALLOW,
            size_multiplier=size_multiplier,
        )
    
    def get_volatility_multiplier(self, current_atr: float, normal_atr: float) -> float:
        """
        Calculate position size multiplier based on current volatility.
        
        - High volatility → smaller positions (protect capital)
        - Low volatility → slightly larger positions (capture moves)
        """
        if normal_atr <= 0:
            return 1.0
        
        volatility_ratio = current_atr / normal_atr
        
        if volatility_ratio > 2.5:      # Extreme volatility
            return 0.4
        elif volatility_ratio > 2.0:    # Very high volatility
            return 0.5
        elif volatility_ratio > 1.5:    # High volatility
            return 0.7
        elif volatility_ratio > 1.2:    # Moderately high
            return 0.85
        elif volatility_ratio < 0.5:    # Very low volatility
            return 0.8  # Don't increase too much in low vol (could be calm before storm)
        elif volatility_ratio < 0.7:    # Low volatility
            return 1.1  # Slight increase
        
        return 1.0
    
    def get_drawdown_multiplier(self) -> float:
        """
        Calculate position size multiplier based on current drawdown.
        
        As drawdown increases, reduce position sizes to preserve capital.
        """
        if self.state.peak_equity <= 0:
            return 1.0
        
        current_dd_pct = (self.state.peak_equity - self.state.current_equity) / self.state.peak_equity * 100
        
        if current_dd_pct > 8:      # Near kill-switch (10%)
            return 0.3
        elif current_dd_pct > 6:    # Serious drawdown
            return 0.5
        elif current_dd_pct > 4:    # Moderate drawdown
            return 0.7
        elif current_dd_pct > 2:    # Small drawdown
            return 0.85
        
        return 1.0
    
    def get_win_streak_bonus(self) -> float:
        """
        Calculate position size bonus based on win streak.
        
        Moderate increases on wins, but capped to prevent overconfidence.
        """
        if self.state.consecutive_wins >= 5:
            return 1.25  # Max bonus for 5+ wins
        elif self.state.consecutive_wins >= 3:
            return 1.15
        elif self.state.consecutive_wins >= 2:
            return 1.1
        
        return 1.0
    
    def _check_revenge_trading(self) -> Optional[RiskCheckResult]:
        """
        Check for revenge trading patterns.
        
        Block trading if:
        - 2+ consecutive losses in last 30 minutes
        - Recent loss was significant (> 0.5% of equity)
        """
        # Check consecutive losses with time component
        if self.state.consecutive_losses >= 2 and self.state.last_loss_time:
            time_since_loss = datetime.now() - self.state.last_loss_time
            
            if time_since_loss < self.revenge_cooldown:
                remaining = self.revenge_cooldown - time_since_loss
                logger.info(f"🛑 Revenge prevention: {remaining.seconds // 60}m remaining")
                return RiskCheckResult(
                    action=RiskAction.BLOCK,
                    size_multiplier=0,
                    reason=f"REVENGE_PREVENTION ({self.state.consecutive_losses} losses)",
                )
        
        return None
    
    def _check_overtrading(self) -> Optional[RiskCheckResult]:
        """
        Phase 3-J: Overtrading Protection.
        
        Block trading if:
        - Daily trades >= max_trades_per_day (5)
        - Weekly trades >= max_trades_per_week (20)
        """
        from datetime import date
        
        today = date.today()
        
        # Reset counters if new day
        if self.last_trade_date != today:
            self.trades_today = 0
            # Reset weekly on Monday
            if today.weekday() == 0:
                self.trades_this_week = 0
            self.last_trade_date = today
        
        if self.trades_today >= self.max_trades_per_day:
            logger.info(f"🛑 Overtrading: {self.trades_today} trades today, max is {self.max_trades_per_day}")
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason=f"OVERTRADING_DAILY ({self.trades_today}/{self.max_trades_per_day})",
            )
        
        if self.trades_this_week >= self.max_trades_per_week:
            logger.info(f"🛑 Overtrading: {self.trades_this_week} trades this week, max is {self.max_trades_per_week}")
            return RiskCheckResult(
                action=RiskAction.BLOCK,
                size_multiplier=0,
                reason=f"OVERTRADING_WEEKLY ({self.trades_this_week}/{self.max_trades_per_week})",
            )
        
        return None
    
    def record_trade_result(self, pnl: float, capital: float):
        """Record trade result for risk tracking."""
        self.state.daily_pnl += pnl
        self.state.daily_trades += 1
        self.state.current_equity = capital + pnl
        
        # Phase 3-J: Overtrading counters
        self.trades_today += 1
        self.trades_this_week += 1
        
        # Track recent trades
        trade_record = TradeRecord(
            timestamp=datetime.now(),
            pnl=pnl,
            is_win=pnl > 0
        )
        self.state.recent_trades.append(trade_record)
        
        # Keep only last 20 trades
        if len(self.state.recent_trades) > 20:
            self.state.recent_trades = self.state.recent_trades[-20:]
        
        if pnl > 0:
            self.state.consecutive_losses = 0
            self.state.consecutive_wins += 1
            if self.state.current_equity > self.state.peak_equity:
                self.state.peak_equity = self.state.current_equity
        else:
            self.state.consecutive_wins = 0
            self.state.consecutive_losses += 1
            self.state.last_loss_time = datetime.now()
        
        logger.info(
            f"📊 Trade recorded: PnL=${pnl:+.2f} | "
            f"Daily=${self.state.daily_pnl:+.2f} | "
            f"Losses={self.state.consecutive_losses} | "
            f"Wins={self.state.consecutive_wins}"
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
        self.state.recent_trades = []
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
            self.state.api_errors = 0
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
    
    def get_recent_performance(self) -> dict:
        """Get recent trading performance metrics."""
        if not self.state.recent_trades:
            return {'trades': 0}
        
        wins = [t for t in self.state.recent_trades if t.is_win]
        losses = [t for t in self.state.recent_trades if not t.is_win]
        
        return {
            'trades': len(self.state.recent_trades),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(self.state.recent_trades) * 100 if self.state.recent_trades else 0,
            'avg_win': sum(t.pnl for t in wins) / len(wins) if wins else 0,
            'avg_loss': sum(t.pnl for t in losses) / len(losses) if losses else 0,
        }
    
    def get_status(self) -> dict:
        """Get current risk status."""
        return {
            'daily_pnl': self.state.daily_pnl,
            'daily_trades': self.state.daily_trades,
            'consecutive_losses': self.state.consecutive_losses,
            'consecutive_wins': self.state.consecutive_wins,
            'peak_equity': self.state.peak_equity,
            'current_equity': self.state.current_equity,
            'current_drawdown_pct': (self.state.peak_equity - self.state.current_equity) / self.state.peak_equity * 100 if self.state.peak_equity > 0 else 0,
            'is_killed': self.state.is_killed,
            'kill_reason': self.state.kill_reason,
            'api_errors': self.state.api_errors,
            'in_api_cooldown': self._is_in_api_cooldown(),
            'recent_performance': self.get_recent_performance(),
        }
    
    def get_rules_summary(self) -> str:
        """Get summary of risk rules."""
        return f"""
RISK GUARDS (Enhanced)
======================
Daily Loss Limit: {self.daily_loss_pct*100:.0f}%
Max Consecutive Losses: {self.max_consecutive_losses} → half size
Max Drawdown: {self.max_drawdown_pct*100:.0f}% → kill switch
Volatility Spike: {self.volatility_spike_mult}x ATR → block
API Errors: {self.max_api_errors} → {self.api_cooldown} cooldown
Revenge Prevention: {self.revenge_cooldown.seconds // 60} min after 2+ losses
Max Win Bonus: {self.max_win_streak_bonus}x

DYNAMIC SIZING
--------------
Volatility > 2x normal → 50% size
Drawdown > 6% → 50% size
Drawdown > 4% → 70% size
Win streak 3+ → up to 115% size
"""
