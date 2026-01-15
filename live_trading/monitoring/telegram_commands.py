"""
Telegram Command Handler for Bot Control

Allows remote control of the trading bot via Telegram commands.
"""

import logging
import os
from telegram import Update
from telegram.ext import Updater, CommandHandler, CallbackContext
import threading

logger = logging.getLogger(__name__)


class TelegramCommandHandler:
    """Handle Telegram commands for bot control."""
    
    def __init__(self, bot_controller, telegram_token: str, authorized_chat_id: str):
        """
        Initialize command handler.
        
        Args:
            bot_controller: Reference to LiveBot instance
            telegram_token: Telegram bot token
            authorized_chat_id: Authorized chat ID for security
        """
        self.bot = bot_controller
        self.authorized_chat_id = str(authorized_chat_id)
        self.updater = Updater(token=telegram_token, use_context=True)
        self.dispatcher = self.updater.dispatcher
        
        # Register command handlers
        self.dispatcher.add_handler(CommandHandler("start", self.start_command))
        self.dispatcher.add_handler(CommandHandler("stop", self.stop_command))
        self.dispatcher.add_handler(CommandHandler("pause", self.pause_command))
        self.dispatcher.add_handler(CommandHandler("resume", self.resume_command))
        self.dispatcher.add_handler(CommandHandler("status", self.status_command))
        self.dispatcher.add_handler(CommandHandler("stats", self.stats_command))
        
        logger.info("✅ Telegram command handler initialized")
    
    def _is_authorized(self, update: Update) -> bool:
        """Check if user is authorized."""
        chat_id = str(update.effective_chat.id)
        return chat_id == self.authorized_chat_id
    
    def start_listening(self):
        """Start listening for commands in background thread."""
        def run():
            logger.info("🎧 Starting Telegram command listener...")
            self.updater.start_polling()
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
    
    def stop_listening(self):
        """Stop listening for commands."""
        self.updater.stop()
        logger.info("🛑 Telegram command listener stopped")
    
    def start_command(self, update: Update, context: CallbackContext):
        """Handle /start command - Resume trading."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.running and not self.bot.paused:
            update.message.reply_text("ℹ️ Bot is already running")
            return
        
        self.bot.resume_trading()
        
        message = (
            "🟢 *Bot Started*\n\n"
            "Status: RUNNING\n"
            "Mode: Paper Trading\n\n"
            "Bot is now monitoring markets and taking trades."
        )
        update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /start command executed")
    
    def stop_command(self, update: Update, context: CallbackContext):
        """Handle /stop command - Stop bot gracefully."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.running:
            update.message.reply_text("ℹ️ Bot is already stopped")
            return
        
        # Get open positions count
        open_count = len(self.bot.position_manager.positions)
        
        if open_count > 0:
            message = (
                f"⚠️ *Warning*\n\n"
                f"Bot has {open_count} open position(s).\n"
                f"Stopping will close monitoring but keep positions open.\n\n"
                f"Send /stop again to confirm."
            )
            update.message.reply_text(message, parse_mode='Markdown')
            # TODO: Add confirmation logic
            return
        
        self.bot.stop_trading()
        
        message = (
            "🛑 *Bot Stopped*\n\n"
            "Status: STOPPED\n\n"
            "Use /start to resume trading."
        )
        update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /stop command executed")
    
    def pause_command(self, update: Update, context: CallbackContext):
        """Handle /pause command - Pause new trades."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.paused:
            update.message.reply_text("ℹ️ Bot is already paused")
            return
        
        self.bot.pause_trading()
        
        message = (
            "⏸️ *Trading Paused*\n\n"
            "Bot will monitor existing positions but won't open new trades.\n\n"
            "Use /resume to continue trading."
        )
        update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /pause command executed")
    
    def resume_command(self, update: Update, context: CallbackContext):
        """Handle /resume command - Resume taking trades."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.paused:
            update.message.reply_text("ℹ️ Bot is not paused")
            return
        
        self.bot.resume_trading()
        
        message = (
            "▶️ *Trading Resumed*\n\n"
            "Bot is now taking new trades again."
        )
        update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /resume command executed")
    
    def status_command(self, update: Update, context: CallbackContext):
        """Handle /status command - Show bot status."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        # Get status
        if self.bot.running:
            if self.bot.paused:
                status = "🟡 PAUSED"
            else:
                status = "🟢 RUNNING"
        else:
            status = "🔴 STOPPED"
        
        # Get positions
        open_count = len(self.bot.position_manager.positions)
        
        # Get equity
        try:
            equity = self.bot.executor.calculate_total_equity()
        except:
            equity = 10000.0
        
        message = (
            f"🤖 *TradeBOTU Status*\n\n"
            f"Status: {status}\n"
            f"Mode: Paper Trading\n"
            f"Paused: {'Yes' if self.bot.paused else 'No'}\n\n"
            f"Open Positions: {open_count}\n"
            f"Total Equity: ${equity:,.2f}\n"
        )
        
        update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /status command executed")
    
    def stats_command(self, update: Update, context: CallbackContext):
        """Handle /stats command - Quick performance stats."""
        if not self._is_authorized(update):
            update.message.reply_text("❌ Unauthorized")
            return
        
        # Load recent trades from database
        try:
            import sqlite3
            conn = sqlite3.connect('data/trades.db')
            cursor = conn.cursor()
            
            # Get closed trades
            cursor.execute("""
                SELECT pnl FROM trades 
                WHERE status = 'closed' 
                ORDER BY exit_time DESC 
                LIMIT 20
            """)
            trades = cursor.fetchall()
            conn.close()
            
            if not trades:
                update.message.reply_text("ℹ️ No trades yet")
                return
            
            pnls = [t[0] for t in trades]
            total_pnl = sum(pnls)
            wins = sum(1 for p in pnls if p > 0)
            losses = sum(1 for p in pnls if p < 0)
            win_rate = (wins / len(pnls)) * 100 if pnls else 0
            
            best = max(pnls) if pnls else 0
            worst = min(pnls) if pnls else 0
            
            message = (
                f"📊 *Quick Stats* (Last 20 trades)\n\n"
                f"Total PnL: ${total_pnl:+,.2f}\n"
                f"Win Rate: {win_rate:.1f}%\n"
                f"Wins: {wins} | Losses: {losses}\n"
                f"Best Trade: ${best:+,.2f}\n"
                f"Worst Trade: ${worst:+,.2f}\n"
            )
            
            update.message.reply_text(message, parse_mode='Markdown')
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            update.message.reply_text("❌ Error loading stats")
        
        logger.info("📱 /stats command executed")
