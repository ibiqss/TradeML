# -*- coding: utf-8 -*-
"""
Risk engine: position sizing, drawdown protection, daily limits.
"""
import json
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta

from .config import BotConfig, logger


class RiskEngine:
    """Position sizing and risk checks."""
    
    STATE_FILE = Path(__file__).parent.parent / "bot_state.json"
    
    def __init__(self, config: BotConfig):
        self.config = config
        self.exchange = None
        self.daily_pnl = 0.0
        self.daily_start_balance = 0.0
        self.wins = 0
        self.losses = 0
        self.consecutive_losses = 0
        self.pause_until = None
        self.highest_balance = 0.0
        self.total_trades = 0
        self.total_wins = 0
        # v5.0 Production Safety
        self.daily_trades = 0
        self.cooldown_until_bar: Optional[datetime] = None
        self.bars_since_loss = 999
        self._load_state()
    
    def _load_state(self):
        """Load state from JSON file."""
        try:
            if self.STATE_FILE.exists():
                with open(self.STATE_FILE, 'r') as f:
                    state = json.load(f)
                self.consecutive_losses = state.get('consecutive_losses', 0)
                self.highest_balance = state.get('highest_balance', 0.0)
                self.total_trades = state.get('total_trades', 0)
                self.total_wins = state.get('total_wins', 0)
                pause_str = state.get('pause_until')
                if pause_str:
                    self.pause_until = datetime.fromisoformat(pause_str)
                logger.info(f"State loaded: highest=${self.highest_balance:.2f}, trades={self.total_trades}")
        except Exception as e:
            logger.warning(f"Could not load state: {e}")
    
    def _save_state(self):
        """Save state to JSON file."""
        try:
            state = {
                'consecutive_losses': self.consecutive_losses,
                'highest_balance': self.highest_balance,
                'pause_until': self.pause_until.isoformat() if self.pause_until else None,
                'total_trades': self.total_trades,
                'total_wins': self.total_wins
            }
            with open(self.STATE_FILE, 'w') as f:
                json.dump(state, f)
        except Exception as e:
            logger.warning(f"Could not save state: {e}")
    
    def update_highest_balance(self, balance: float):
        """Update highest balance if new ATH."""
        if balance > self.highest_balance:
            self.highest_balance = balance
            self._save_state()
    
    def set_exchange(self, exchange):
        self.exchange = exchange
    
    def reset_daily(self, balance: float):
        """Reset daily tracking. ATH (highest_balance) is NEVER reset."""
        self.daily_pnl = 0.0
        self.daily_start_balance = balance
        self.daily_trades = 0
        # NOTE: highest_balance intentionally NOT reset here
        self.update_highest_balance(balance)
        self._save_state()
    
    def record_pnl(self, pnl: float) -> Optional[str]:
        """Record trade PnL. Returns pause message if triggered."""
        self.daily_pnl += pnl
        self.total_trades += 1
        self.daily_trades += 1
        
        if pnl > 0:
            self.wins += 1
            self.total_wins += 1
            self.losses = 0
            self.consecutive_losses = 0
            self.bars_since_loss = 999
        else:
            self.losses += 1
            self.wins = 0
            self.consecutive_losses += 1
            self.bars_since_loss = 0
            
            if self.consecutive_losses >= 3:
                self.pause_until = datetime.utcnow() + timedelta(hours=24)
                self._save_state()
                return f"3 consecutive losses! Bot paused until {self.pause_until.strftime('%Y-%m-%d %H:%M')} UTC"
        
        self._save_state()
        return None
    
    def get_daily_summary(self, balance: float) -> str:
        """Generate daily performance summary for Telegram."""
        total = self.total_trades
        wins = self.total_wins
        win_rate = (wins / total * 100) if total > 0 else 0
        
        ath_dd = ((self.highest_balance - balance) / self.highest_balance * 100) if self.highest_balance > 0 else 0
        
        return (
            f"<b>DAILY SUMMARY</b>\n"
            f"{'='*24}\n"
            f"Balance: ${balance:.2f}\n"
            f"ATH: ${self.highest_balance:.2f}\n"
            f"ATH DD: {ath_dd:.1f}%\n"
            f"{'='*24}\n"
            f"Total Trades: {total}\n"
            f"Wins: {wins}\n"
            f"Win Rate: {win_rate:.1f}%\n"
            f"Daily PnL: ${self.daily_pnl:+.2f}"
        )
    
    def can_trade(self, balance: float) -> tuple:
        """Check if trading is allowed. Returns (allowed, reason)."""
        # Auto-init start balance
        if self.daily_start_balance <= 1.0 and balance > 5:
            self.daily_start_balance = balance
        
        self.update_highest_balance(balance)
        
        # Check pause
        if self.pause_until and datetime.utcnow() < self.pause_until:
            remaining = self.pause_until - datetime.utcnow()
            return False, f"Paused for {remaining.seconds // 3600}h {(remaining.seconds % 3600) // 60}m (loss streak)"
        elif self.pause_until and datetime.utcnow() >= self.pause_until:
            self.pause_until = None
            self.consecutive_losses = 0
            self._save_state()
            logger.info("Loss streak pause expired, trading resumed")
        
        # ATH Drawdown protection (>20% STOP)
        if self.highest_balance > 0:
            ath_drawdown_pct = (self.highest_balance - balance) / self.highest_balance
            if ath_drawdown_pct >= 0.20:
                return False, f"ATH drawdown limit: {ath_drawdown_pct*100:.1f}%"
        
        # Daily Drawdown protection (>10% stop)
        if self.daily_start_balance > 0:
            drawdown_pct = -self.daily_pnl / self.daily_start_balance
            if drawdown_pct >= 0.10:
                return False, f"Daily drawdown limit: {drawdown_pct*100:.1f}%"
        
        # Daily loss limit
        max_loss = self.daily_start_balance * self.config.daily_loss_limit
        if self.daily_pnl <= -max_loss:
            return False, f"Daily loss limit hit: ${self.daily_pnl:.2f}"
        
        # Minimum balance
        if balance < 2:
            return False, f"Balance too low: ${balance:.2f}"
        
        # Daily trade limit
        if self.daily_trades >= self.config.max_daily_trades:
            return False, f"Daily trade limit reached: {self.daily_trades}/{self.config.max_daily_trades}"
        
        # Cooldown after loss
        if self.bars_since_loss < self.config.cooldown_bars:
            return False, f"Loss cooldown: {self.bars_since_loss}/{self.config.cooldown_bars} bars"
        
        return True, "OK"
    
    def increment_cooldown_bar(self):
        """Call on each new candle to advance cooldown counter."""
        if self.bars_since_loss < 999:
            self.bars_since_loss += 1
    
    def calculate_position_size(self, balance: float, entry: float, sl: float) -> tuple:
        """Calculate position size with proper exchange precision."""
        if not self.exchange:
            max_cap = balance * self.config.leverage * 0.95
            size = max_cap / entry
            return size, max_cap
        
        base_risk = self.config.risk_per_trade
        risk_amount = balance * base_risk
        
        sl_distance = abs(entry - sl)
        sl_distance_pct = sl_distance / entry
        
        if sl_distance_pct <= 0:
            return 0.0, 0.0
        
        raw_size = (risk_amount / sl_distance) / self.config.leverage  # Backtest parity: /leverage
        position_notional = raw_size * entry
        
        if position_notional < self.config.min_notional:
            raw_size = (self.config.min_notional + 0.5) / entry
        
        # Apply exchange precision
        try:
            symbol = self.config.symbol
            size_str = self.exchange.amount_to_precision(symbol, raw_size)
            final_size = float(size_str)
        except Exception as e:
            logger.error(f"Precision Error: {e}")
            final_size = float(int(raw_size / 0.001) * 0.001)
        
        final_notional = final_size * entry
        
        # Re-check min_notional AFTER precision rounding
        if final_notional < self.config.min_notional:
            bump_size = (self.config.min_notional + 0.5) / entry
            try:
                final_size = float(self.exchange.amount_to_precision(symbol, bump_size))
            except Exception:
                final_size = float(int(bump_size / 0.01) * 0.01) + 0.01
            final_notional = final_size * entry
            logger.info(f"Size re-bumped after precision: {final_size} (${final_notional:.2f})")
        
        # Check wallet capacity
        max_wallet_capacity = balance * self.config.leverage * 0.85
        if final_notional > max_wallet_capacity:
            final_notional = max_wallet_capacity
            final_size = final_notional / entry
            try:
                final_size = float(self.exchange.amount_to_precision(symbol, final_size))
            except Exception:
                pass
        
        return final_size, final_notional
