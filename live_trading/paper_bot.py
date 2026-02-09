#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paper Trading Bot (PPT) - Live Structure Clone
==============================================
Runs the same signal/exit logic as live_botv2 but simulates orders and PnL.
No real orders are sent. Uses live market data via ccxt.
"""
import asyncio
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import ccxt

# Import strategy components from live bot
from live_trading.live_botv2 import (
    BotConfig,
    SignalEngine,
    RiskEngine,
    OrderExecutor,
    DataFetcher,
    PositionManager,
    LiveTradingBot,
    TelegramNotifier,
)

import logging

# =============================================================================
# LOGGING
# =============================================================================
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Use separate state file for paper mode
RiskEngine.STATE_FILE = Path(__file__).parent / "paper_state.json"

paper_logger = logging.getLogger("PaperBot")
paper_logger.setLevel(logging.DEBUG)

file_handler = logging.FileHandler(
    LOG_DIR / f"paper_bot_{datetime.now().strftime('%Y%m%d')}.log",
    encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
paper_logger.addHandler(file_handler)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
paper_logger.addHandler(console_handler)

trade_logger = logging.getLogger("PaperTrades")
trade_handler = logging.FileHandler(
    LOG_DIR / f"paper_trades_{datetime.now().strftime('%Y%m%d')}.log",
    encoding="utf-8"
)
trade_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
trade_logger.addHandler(trade_handler)
trade_logger.setLevel(logging.INFO)


# =============================================================================
# PAPER EXCHANGE (WRAPS REAL CCXT FOR DATA ONLY)
# =============================================================================
class PaperExchange:
    """Simulates orders while delegating market data to real exchange."""
    def __init__(self, real_exchange: ccxt.Exchange):
        self.real = real_exchange
        self.open_orders = []
        self.position = None
        self.last_price = None

    # --- Market data passthrough ---
    def load_markets(self):
        return self.real.load_markets()

    def fetch_ohlcv(self, *args, **kwargs):
        data = self.real.fetch_ohlcv(*args, **kwargs)
        if data:
            self.last_price = data[-1][4]
        return data

    def amount_to_precision(self, symbol, amount):
        return self.real.amount_to_precision(symbol, amount)

    # --- Leverage no-op ---
    def set_leverage(self, *args, **kwargs):
        return True

    # --- Paper order simulation ---
    def create_market_order(self, symbol, side, amount):
        price = self.last_price or 0.0
        order_id = f"PAPER_MARKET_{int(datetime.utcnow().timestamp())}"

        # Update simulated position
        if self.position is None:
            if side == "buy":
                self.position = {"contracts": amount, "side": "long", "entryPrice": price}
            else:
                self.position = {"contracts": amount, "side": "short", "entryPrice": price}
        else:
            # Close if opposite
            if (self.position["side"] == "long" and side == "sell") or (
                self.position["side"] == "short" and side == "buy"
            ):
                self.position = None

        return {"id": order_id, "average": price}

    def create_order(self, symbol, type, side, amount, params=None):
        order_id = f"PAPER_{type}_{int(datetime.utcnow().timestamp())}"
        stop_price = None
        if params:
            stop_price = params.get("stopPrice")
        self.open_orders.append(
            {"id": order_id, "type": type, "side": side, "amount": amount, "stopPrice": stop_price}
        )
        return {"id": order_id}

    def fetch_open_orders(self, symbol=None):
        return list(self.open_orders)

    def cancel_order(self, order_id, symbol=None):
        self.open_orders = [o for o in self.open_orders if o["id"] != order_id]
        return True

    def cancel_all_orders(self, symbol=None):
        self.open_orders = []
        return True

    def fetch_positions(self, symbols=None):
        if self.position is None:
            return []
        return [self.position]


# =============================================================================
# PAPER BOT (LIVE STRUCTURE CLONE)
# =============================================================================
class PaperTradingBot(LiveTradingBot):
    def __init__(self, api_key: str = "", api_secret: str = "", paper_balance: float = 100.0):
        super().__init__(api_key, api_secret)
        self.paper_balance = paper_balance
        self._last_entry_id: Optional[str] = None
        self._last_exit_reason: Optional[str] = None
        self.trade_csv_path = LOG_DIR / f"paper_trades_{datetime.now().strftime('%Y%m%d')}.csv"
        self._init_trade_csv()
        self.telegram = None

    def _init_trade_csv(self):
        if not self.trade_csv_path.exists():
            with open(self.trade_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp",
                    "event",
                    "side",
                    "entry_time",
                    "exit_time",
                    "entry_price",
                    "exit_price",
                    "size",
                    "pnl",
                    "pnl_pct",
                    "reason",
                    "bars_in_trade",
                    "highest_pnl",
                    "balance",
                ])
                writer.writeheader()

    def _append_trade_csv(self, row: Dict[str, Any]):
        with open(self.trade_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "timestamp",
                "event",
                "side",
                "entry_time",
                "exit_time",
                "entry_price",
                "exit_price",
                "size",
                "pnl",
                "pnl_pct",
                "reason",
                "bars_in_trade",
                "highest_pnl",
                "balance",
            ])
            writer.writerow(row)

    async def start(self):
        paper_logger.info("🧪 Starting Paper Trading Bot...")

        # Real exchange for data only (no keys required)
        real = ccxt.binance({
            "enableRateLimit": True,
            "options": {
                "defaultType": "future",
                "adjustForTimeDifference": True,
                "recvWindow": 60000,
                "fetchCurrencies": False,
            }
        })
        self.exchange = PaperExchange(real)
        self.exchange.load_markets()

        # Components (same as live)
        self.data_fetcher = DataFetcher(self.exchange, self.config)
        self.signal_engine = SignalEngine(self.config)
        self.risk_engine = RiskEngine(self.config)
        self.risk_engine.set_exchange(self.exchange)
        self.order_executor = OrderExecutor(self.exchange, self.config)
        self.position_manager = PositionManager()

        # Paper balance
        self.balance = self.paper_balance
        self.risk_engine.reset_daily(self.balance)
        self._last_balance_snapshot = self.balance

        # Telegram (paper)
        token = os.getenv("PAPER_TELEGRAM_TOKEN")
        chat_id = os.getenv("PAPER_TELEGRAM_CHAT_ID")
        if token and chat_id:
            self.telegram = TelegramNotifier(token, chat_id)

        self.running = True
        self.stats["start_time"] = datetime.now()
        self._last_summary_date = datetime.utcnow().date()

        paper_logger.info(f"🧪 PAPER MODE | Balance: ${self.balance:.2f} | Symbol: {self.config.symbol}")
        await self._main_loop()

    async def _sync_balance(self):
        """No-op for paper."""
        return

    async def _sync_existing_position(self):
        """No-op for paper."""
        return

    async def _sync_position_with_exchange(self):
        """No-op for paper."""
        return

    def _notify(self, msg: str):
        """Log only."""
        clean_msg = msg.replace("<b>", "").replace("</b>", "").split("\n")[0]
        paper_logger.info(clean_msg)
        if self.telegram:
            self.telegram.send(msg)
        # Capture last exit reason from notifications
        reason = self._detect_exit_reason(msg)
        if reason:
            self._last_exit_reason = reason

    def _detect_exit_reason(self, msg: str) -> Optional[str]:
        text = msg.upper()
        if "STALE EXIT" in text:
            return "STALE"
        if "MAX_TIME EXIT" in text:
            return "MAX_TIME"
        if "RETRACE EXIT" in text:
            return "RETRACE"
        if "EARLY EXIT" in text:
            return "EARLY"
        if "VOLUME EXIT" in text:
            return "VOLUME_EXIT"
        if "ADX EXIT" in text:
            return "ADX_EXIT"
        if "TREND REVERSAL" in text:
            return "TREND_REVERSAL"
        if "PROFIT PROTECTION" in text or "PROFIT LOCKED" in text:
            return "PROFIT_PROTECT"
        if "POSITION CLOSED" in text:
            return "EXCHANGE_CLOSE"
        return None

    async def _execute_entry(self, setup, candle_time):
        """Execute trade entry and log to CSV."""
        await super()._execute_entry(setup, candle_time)
        pos = self.position_manager.position
        if pos:
            entry_id = f"{pos.entry_time.isoformat()}_{pos.side}_{pos.entry_price:.4f}_{pos.size:.4f}"
            if entry_id != self._last_entry_id:
                self._last_entry_id = entry_id
                trade_logger.info(
                    f"PAPER OPEN | {pos.side.upper()} | {pos.entry_price:.4f} | "
                    f"{pos.size:.4f} | SL:{pos.stop_loss:.4f} | TP:{pos.take_profit:.4f}"
                )
                self._append_trade_csv({
                    "timestamp": datetime.utcnow().isoformat(),
                    "event": "ENTRY",
                    "side": pos.side,
                    "entry_time": pos.entry_time.isoformat(),
                    "exit_time": "",
                    "entry_price": f"{pos.entry_price:.6f}",
                    "exit_price": "",
                    "size": f"{pos.size:.6f}",
                    "pnl": "",
                    "pnl_pct": "",
                    "reason": "ENTRY",
                    "bars_in_trade": pos.bars_in_trade,
                    "highest_pnl": f"{pos.highest_pnl:.4f}",
                    "balance": f"{self.balance:.2f}",
                })

    async def _check_position_status(self):
        """Wrap parent check and log EXIT to CSV if position closed."""
        had_position = self.position_manager.position
        await super()._check_position_status()
        if had_position and not self.position_manager.position:
            # Position closed this tick
            exit_price = self.data_fetcher.get_last_price()
            if had_position.side == "buy":
                pnl = (exit_price - had_position.entry_price) * had_position.size * self.config.leverage
                pnl_pct = (exit_price - had_position.entry_price) / had_position.entry_price * 100
            else:
                pnl = (had_position.entry_price - exit_price) * had_position.size * self.config.leverage
                pnl_pct = (had_position.entry_price - exit_price) / had_position.entry_price * 100

            reason = self._last_exit_reason or "EXIT"
            exit_time = datetime.utcnow().isoformat()
            trade_logger.info(
                f"PAPER CLOSE | {had_position.side.upper()} | {had_position.entry_price:.4f} -> "
                f"{exit_price:.4f} | PnL: {pnl:+.2f} ({pnl_pct:+.2f}%) | "
                f"Bars: {had_position.bars_in_trade} | Reason: {reason}"
            )
            self._append_trade_csv({
                "timestamp": datetime.utcnow().isoformat(),
                "event": "EXIT",
                "side": had_position.side,
                "entry_time": had_position.entry_time.isoformat(),
                "exit_time": exit_time,
                "entry_price": f"{had_position.entry_price:.6f}",
                "exit_price": f"{exit_price:.6f}",
                "size": f"{had_position.size:.6f}",
                "pnl": f"{pnl:.2f}",
                "pnl_pct": f"{pnl_pct:.2f}",
                "reason": reason,
                "bars_in_trade": had_position.bars_in_trade,
                "highest_pnl": f"{had_position.highest_pnl:.4f}",
                "balance": f"{self.balance:.2f}",
            })
            self._last_exit_reason = None

    async def _main_loop(self):
        """Main trading loop (paper)."""
        paper_logger.info("📊 Entering paper main loop...")

        while self.running:
            try:
                # Fetch data
                self.data_fetcher.fetch_candles()
                curr_time = self.data_fetcher.get_last_candle_time()

                # Daily summary reset check
                today = datetime.utcnow().date()
                if today != self._last_summary_date:
                    summary = self._paper_daily_summary()
                    self._notify(summary)
                    self._last_summary_date = today

                # Check position
                if self.position_manager.has_position():
                    await self._check_position_status()
                else:
                    setup = self.signal_engine.analyze(self.data_fetcher.candles)
                    if setup:
                        can_trade, msg = self.risk_engine.can_trade(self.balance)
                        if can_trade:
                            await self._execute_entry(setup, curr_time)
                        else:
                            paper_logger.warning(f"⚠️ Risk blocked: {msg}")

                # Heartbeat on new candle
                if curr_time != self.last_candle_time:
                    paper_logger.info(f"🕐 New Candle: {curr_time} | Balance: ${self.balance:.2f}")
                    self.last_candle_time = curr_time

                await asyncio.sleep(self.config.poll_interval)

            except Exception as e:
                paper_logger.error(f"❌ Loop error: {e}")
                await asyncio.sleep(10)

    def _paper_daily_summary(self) -> str:
        total_trades = self.stats.get("trades", 0)
        wins = self.stats.get("wins", 0)
        losses = self.stats.get("losses", 0)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0
        pnl = self.stats.get("total_pnl", 0.0)
        return (
            "🧪 PAPER DAILY SUMMARY\n"
            f"Trades: {total_trades} | Wins: {wins} | Losses: {losses} | WR: {win_rate:.1f}%\n"
            f"PnL: {pnl:+.2f} | Balance: ${self.balance:.2f}"
        )


# =============================================================================
# RUNNER
# =============================================================================
async def main():
    # Optional env overrides
    symbol = os.getenv("PAPER_SYMBOL")
    balance = float(os.getenv("PAPER_BALANCE", "100.0"))
    poll_interval = int(os.getenv("PAPER_POLL_INTERVAL", "30"))

    bot = PaperTradingBot(paper_balance=balance)
    if symbol:
        bot.config.symbol = symbol
    bot.config.poll_interval = poll_interval

    await bot.start()


if __name__ == "__main__":
    asyncio.run(main())
