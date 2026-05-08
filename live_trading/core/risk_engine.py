# -*- coding: utf-8 -*-
"""
Risk engine: position sizing, drawdown protection, daily limits.
"""

from __future__ import annotations

import json
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta, timezone

from .config import BotConfig, logger
from .symbols import normalize_binance_symbol


class RiskEngine:
    """Position sizing and risk checks."""

    STATE_FILE = (
        Path(__file__).parent.parent.parent / "logs" / "runtime" / "bot_state.json"
    )

    def __init__(self, config: BotConfig, state_file: Optional[Path] = None):
        self.config = config
        self._state_file = Path(state_file) if state_file else self.STATE_FILE
        self.exchange = None
        self.daily_pnl = 0.0
        self.daily_start_balance = 0.0
        self.weekly_pnl = 0.0
        self.weekly_start_balance = 0.0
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
        self._open_exposure: dict[str, dict[str, float]] = {}
        self._open_positions = 0
        self._load_state()

    def _load_state(self):
        """Load state from JSON file."""
        try:
            if self._state_file.exists():
                with open(self._state_file, "r") as f:
                    state = json.load(f)
                self.consecutive_losses = state.get("consecutive_losses", 0)
                self.highest_balance = state.get("highest_balance", 0.0)
                self.total_trades = state.get("total_trades", 0)
                self.total_wins = state.get("total_wins", 0)
                self.weekly_pnl = state.get("weekly_pnl", 0.0)
                self.weekly_start_balance = state.get("weekly_start_balance", 0.0)
                self.daily_pnl = state.get("daily_pnl", 0.0)
                self.daily_trades = state.get("daily_trades", 0)
                self.daily_start_balance = state.get("daily_start_balance", 0.0)
                self._open_exposure = state.get("open_exposure", {}) or {}
                self._open_positions = int(state.get("open_positions", 0) or 0)
                pause_str = state.get("pause_until")
                if pause_str:
                    self.pause_until = datetime.fromisoformat(pause_str)
                logger.info(
                    f"State loaded: highest=${self.highest_balance:.2f}, trades={self.total_trades}, "
                    f"daily_pnl=${self.daily_pnl:+.2f}"
                )
        except Exception as e:
            logger.warning(f"Could not load state: {e}")

    def _save_state(self):
        """Save state to JSON file."""
        try:
            state = {
                "consecutive_losses": self.consecutive_losses,
                "highest_balance": self.highest_balance,
                "pause_until": self.pause_until.isoformat()
                if self.pause_until
                else None,
                "total_trades": self.total_trades,
                "total_wins": self.total_wins,
                "weekly_pnl": self.weekly_pnl,
                "weekly_start_balance": self.weekly_start_balance,
                "daily_pnl": self.daily_pnl,
                "daily_trades": self.daily_trades,
                "daily_start_balance": self.daily_start_balance,
                "open_exposure": self._open_exposure,
                "open_positions": self._open_positions,
            }
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._state_file, "w") as f:
                json.dump(state, f)
        except Exception as e:
            logger.warning(f"Could not save state: {e}")

    def _current_total_notional(self) -> float:
        return sum(
            v.get("long", 0.0) + v.get("short", 0.0)
            for v in self._open_exposure.values()
        )

    def _notional_cap(self, equity: float, pct: float) -> float:
        """Return exposure cap in notional terms.

        Exposure state tracks notional, so caps must also be expressed in notional.
        We treat config exposure percentages as a fraction of leveraged buying power.
        """
        leverage = max(float(getattr(self.config, "leverage", 1) or 1), 1.0)
        return max(float(equity) * leverage * float(pct), 0.0)

    def _check_correlation_group_limit(self, symbol: str) -> tuple[bool, str]:
        if not bool(getattr(self.config, "enable_correlation_throttle", False)):
            return True, "OK"
        groups = getattr(self.config, "correlation_groups", None) or []
        if not groups:
            return True, "OK"

        symbol_key = normalize_binance_symbol(symbol)
        max_per_group = int(
            getattr(self.config, "max_positions_per_correlation_group", 1) or 1
        )

        for group in groups:
            norm_group = {normalize_binance_symbol(str(s)) for s in group}
            if symbol_key not in norm_group:
                continue

            active_in_group = 0
            for s, legs in self._open_exposure.items():
                if s in norm_group and (
                    float(legs.get("long", 0.0)) > 0
                    or float(legs.get("short", 0.0)) > 0
                ):
                    active_in_group += 1

            if active_in_group >= max_per_group:
                return (
                    False,
                    f"Correlation group cap hit: {active_in_group}/{max_per_group} for {sorted(norm_group)}",
                )

        return True, "OK"

    def can_open_exposure(
        self, symbol: str, side: str, requested_notional: float, equity: float
    ) -> tuple[bool, str]:
        """Portfolio-level exposure check before opening position."""
        if requested_notional <= 0:
            return False, "Invalid notional"

        if self._open_positions >= self.config.max_positions:
            return (
                False,
                f"Max positions reached: {self._open_positions}/{self.config.max_positions}",
            )

        corr_ok, corr_msg = self._check_correlation_group_limit(symbol)
        if not corr_ok:
            return False, corr_msg

        total_after = self._current_total_notional() + requested_notional
        total_cap = self._notional_cap(equity, self.config.max_total_exposure_pct)
        if total_after > total_cap > 0:
            return (
                False,
                f"Total exposure notional cap: {total_after:.2f} > {total_cap:.2f}",
            )

        symbol_key = normalize_binance_symbol(symbol)
        per_symbol = self._open_exposure.get(symbol_key, {"long": 0.0, "short": 0.0})
        symbol_after = (
            per_symbol.get("long", 0.0)
            + per_symbol.get("short", 0.0)
            + requested_notional
        )
        symbol_cap = self._notional_cap(equity, self.config.max_symbol_exposure_pct)
        if symbol_after > symbol_cap > 0:
            return (
                False,
                f"Symbol exposure notional cap: {symbol_after:.2f} > {symbol_cap:.2f}",
            )

        side_key = "long" if side.lower() in {"buy", "long"} else "short"
        side_after = per_symbol.get(side_key, 0.0) + requested_notional
        if side_key == "long":
            side_cap = self._notional_cap(equity, self.config.max_long_exposure_pct)
        else:
            side_cap = self._notional_cap(equity, self.config.max_short_exposure_pct)
        if side_after > side_cap > 0:
            return (
                False,
                f"Side exposure notional cap: {side_after:.2f} > {side_cap:.2f}",
            )

        return True, "OK"

    def register_open_exposure(self, symbol: str, side: str, notional: float) -> None:
        """Track opened notional exposure."""
        if notional <= 0:
            return
        symbol_key = normalize_binance_symbol(symbol)
        side_key = "long" if side.lower() in {"buy", "long"} else "short"
        entry = self._open_exposure.setdefault(symbol_key, {"long": 0.0, "short": 0.0})
        entry[side_key] = float(entry.get(side_key, 0.0) + notional)
        self._open_positions += 1
        self._save_state()

    def register_close_exposure(
        self, symbol: str, side: str, notional: float, decrement_position: bool = True
    ) -> None:
        """Track closed notional exposure."""
        if notional <= 0:
            return
        symbol_key = normalize_binance_symbol(symbol)
        side_key = "long" if side.lower() in {"buy", "long"} else "short"
        entry = self._open_exposure.get(symbol_key)
        if not entry:
            if decrement_position:
                self._open_positions = max(0, self._open_positions - 1)
                self._save_state()
            return

        entry[side_key] = max(0.0, float(entry.get(side_key, 0.0) - notional))
        if entry.get("long", 0.0) <= 0.0 and entry.get("short", 0.0) <= 0.0:
            self._open_exposure.pop(symbol_key, None)

        if decrement_position:
            self._open_positions = max(0, self._open_positions - 1)
        self._save_state()

    def replace_exposure_snapshot(self, snapshot: dict[str, dict[str, float]]) -> None:
        """Replace exposure state with authoritative exchange snapshot."""
        normalized: dict[str, dict[str, float]] = {}
        open_positions = 0

        for symbol, legs in (snapshot or {}).items():
            long_notional = max(0.0, float((legs or {}).get("long", 0.0) or 0.0))
            short_notional = max(0.0, float((legs or {}).get("short", 0.0) or 0.0))
            if long_notional <= 0.0 and short_notional <= 0.0:
                continue

            normalized[symbol] = {"long": long_notional, "short": short_notional}
            if long_notional > 0.0:
                open_positions += 1
            if short_notional > 0.0:
                open_positions += 1

        self._open_exposure = normalized
        self._open_positions = open_positions
        self._save_state()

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
        # Init weekly start balance if not set
        if self.weekly_start_balance <= 0:
            self.weekly_start_balance = balance
        # NOTE: highest_balance intentionally NOT reset here
        self.update_highest_balance(balance)
        self._save_state()

    def reset_weekly(self, balance: float):
        """Reset weekly tracking. Call once per week (e.g., Monday 00:00 UTC)."""
        self.weekly_pnl = 0.0
        self.weekly_start_balance = balance
        self.update_highest_balance(balance)
        self._save_state()
        logger.info(f"Weekly reset: start_balance=${balance:.2f}")

    def record_pnl(self, pnl: float) -> Optional[str]:
        """Record trade PnL. Returns pause message if triggered."""
        self.daily_pnl += pnl
        self.weekly_pnl += pnl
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
                self.pause_until = datetime.now(timezone.utc) + timedelta(hours=2)
                self._save_state()
                return f"3 consecutive losses! Bot paused until {self.pause_until.strftime('%Y-%m-%d %H:%M')} UTC"

        self._save_state()
        return None

    def get_daily_summary(self, balance: float) -> str:
        """Generate daily performance summary for Telegram."""
        total = self.total_trades
        wins = self.total_wins
        win_rate = (wins / total * 100) if total > 0 else 0

        ath_dd = (
            ((self.highest_balance - balance) / self.highest_balance * 100)
            if self.highest_balance > 0
            else 0
        )

        return (
            f"<b>DAILY SUMMARY</b>\n"
            f"{'=' * 24}\n"
            f"Balance: ${balance:.2f}\n"
            f"ATH: ${self.highest_balance:.2f}\n"
            f"ATH DD: {ath_dd:.1f}%\n"
            f"{'=' * 24}\n"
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
        if self.pause_until and datetime.now(timezone.utc) < self.pause_until:
            remaining = self.pause_until - datetime.now(timezone.utc)
            return (
                False,
                f"Paused for {remaining.seconds // 3600}h {(remaining.seconds % 3600) // 60}m (loss streak)",
            )
        elif self.pause_until and datetime.now(timezone.utc) >= self.pause_until:
            self.pause_until = None
            self.consecutive_losses = 0
            self._save_state()
            logger.info("Loss streak pause expired, trading resumed")

        # ATH Drawdown protection (uses config total drawdown)
        if self.highest_balance > 0:
            ath_drawdown_pct = (self.highest_balance - balance) / self.highest_balance
            max_total_dd = self.config.max_total_drawdown
            if ath_drawdown_pct >= max_total_dd:
                return (
                    False,
                    f"ATH drawdown limit: {ath_drawdown_pct * 100:.1f}% >= {max_total_dd * 100:.0f}%",
                )

        # Daily Drawdown protection (from config)
        if self.daily_start_balance > 0:
            daily_dd_pct = -self.daily_pnl / self.daily_start_balance
            if daily_dd_pct >= self.config.daily_loss_limit:
                return (
                    False,
                    f"Daily drawdown limit: {daily_dd_pct * 100:.1f}% >= {self.config.daily_loss_limit * 100:.0f}%",
                )

        # Weekly Drawdown protection
        if self.weekly_start_balance > 0:
            weekly_dd_pct = -self.weekly_pnl / self.weekly_start_balance
            if weekly_dd_pct >= self.config.weekly_loss_limit:
                return (
                    False,
                    f"Weekly drawdown limit: {weekly_dd_pct * 100:.1f}% >= {self.config.weekly_loss_limit * 100:.0f}%",
                )

        # Minimum balance
        if balance < 2:
            return False, f"Balance too low: ${balance:.2f}"

        # Daily trade limit
        if self.daily_trades >= self.config.max_daily_trades:
            return (
                False,
                f"Daily trade limit reached: {self.daily_trades}/{self.config.max_daily_trades}",
            )

        # Portfolio position count limit
        if self._open_positions >= self.config.max_positions:
            return (
                False,
                f"Open position cap reached: {self._open_positions}/{self.config.max_positions}",
            )

        # Cooldown after loss
        if self.bars_since_loss < self.config.cooldown_bars:
            return (
                False,
                f"Loss cooldown: {self.bars_since_loss}/{self.config.cooldown_bars} bars",
            )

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

        raw_size = risk_amount / sl_distance  # Backtest parity: no /leverage
        position_notional = raw_size * entry

        if position_notional < self.config.min_notional:
            raw_size = (self.config.min_notional + 0.5) / entry

        symbol = self.config.symbol

        # Apply exchange precision
        try:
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
            logger.info(
                f"Size re-bumped after precision: {final_size} (${final_notional:.2f})"
            )

        # Check wallet capacity
        max_wallet_capacity = balance * self.config.leverage * 0.85
        if final_notional > max_wallet_capacity:
            final_notional = max_wallet_capacity
            final_size = final_notional / entry
            try:
                final_size = float(
                    self.exchange.amount_to_precision(symbol, final_size)
                )
            except Exception:
                pass

        return final_size, final_notional
