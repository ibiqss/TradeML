"""
Telegram Command Handler for Bot Control (v22+ API - No JobQueue)

Allows remote control of the trading bot via Telegram commands.
Compatible with python-telegram-bot v20+ and Python 3.13
"""

import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
import asyncio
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
        self.token = telegram_token
        self.application = None
        self._running = False
        
        logger.info("✅ Telegram command handler initialized")
    
    def _is_authorized(self, update: Update) -> bool:
        """Check if user is authorized."""
        chat_id = str(update.effective_chat.id)
        return chat_id == self.authorized_chat_id
    
    def start_listening(self):
        """Start listening for commands in background thread."""
        def run():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self._async_run())
            except Exception as e:
                logger.error(f"Telegram command listener error: {e}")
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
    
    async def _async_run(self):
        """Async run method for the command listener."""
        # Create application without job queue to avoid APScheduler issues
        self.application = (
            Application.builder()
            .token(self.token)
            .build()
        )
        
        # Register command handlers
        self.application.add_handler(CommandHandler("start", self.start_command))
        self.application.add_handler(CommandHandler("stop", self.stop_command))
        self.application.add_handler(CommandHandler("pause", self.pause_command))
        self.application.add_handler(CommandHandler("resume", self.resume_command))
        self.application.add_handler(CommandHandler("status", self.status_command))
        self.application.add_handler(CommandHandler("stats", self.stats_command))
        self.application.add_handler(CommandHandler("help", self.help_command))
        
        logger.info("🎧 Starting Telegram command listener...")
        self._running = True
        
        # Initialize and start
        await self.application.initialize()
        await self.application.start()
        await self.application.updater.start_polling(drop_pending_updates=True)
        
        # Keep running until stopped
        while self._running:
            await asyncio.sleep(1)
        
        # Cleanup
        await self.application.updater.stop()
        await self.application.stop()
        await self.application.shutdown()
    
    def stop_listening(self):
        """Stop listening for commands."""
        self._running = False
        logger.info("🛑 Telegram command listener stopped")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        message = (
            "🤖 *TradeBOTU Commands*\n\n"
            "/status - Bot durumu\n"
            "/stats - Performans özeti\n"
            "/pause - Trade duraklatır\n"
            "/resume - Trade devam eder\n"
            "/stop - Botu durdurur\n"
            "/help - Bu mesaj"
        )
        await update.message.reply_text(message, parse_mode='Markdown')
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.running and not self.bot.paused:
            await update.message.reply_text("ℹ️ Bot zaten çalışıyor")
            return
        
        self.bot.resume_trading()
        await update.message.reply_text("🟢 *Bot Başlatıldı*", parse_mode='Markdown')
        logger.info("📱 /start executed")
    
    async def stop_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stop command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.running:
            await update.message.reply_text("ℹ️ Bot zaten durmuş")
            return
        
        open_count = len(self.bot.position_manager.positions)
        if open_count > 0:
            await update.message.reply_text(f"⚠️ {open_count} açık pozisyon var. Tekrar /stop gönderin.", parse_mode='Markdown')
            return
        
        self.bot.stop_trading()
        await update.message.reply_text("🛑 *Bot Durduruldu*", parse_mode='Markdown')
        logger.info("📱 /stop executed")
    
    async def pause_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /pause command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.paused:
            await update.message.reply_text("ℹ️ Bot zaten duraklatılmış")
            return
        
        self.bot.pause_trading()
        await update.message.reply_text("⏸️ *Trade Duraklatıldı*\n\nDevam: /resume", parse_mode='Markdown')
        logger.info("📱 /pause executed")
    
    async def resume_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /resume command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.paused:
            await update.message.reply_text("ℹ️ Bot duraklatılmamış")
            return
        
        self.bot.resume_trading()
        await update.message.reply_text("▶️ *Trade Devam Ediyor*", parse_mode='Markdown')
        logger.info("📱 /resume executed")
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.running:
            status = "🟡 PAUSED" if self.bot.paused else "🟢 RUNNING"
        else:
            status = "🔴 STOPPED"
        
        open_count = len(self.bot.position_manager.positions)
        
        try:
            equity = self.bot.executor.calculate_total_equity()
        except:
            equity = 10000.0
        
        message = (
            f"🤖 *TradeBOTU*\n\n"
            f"Status: {status}\n"
            f"Açık Pozisyon: {open_count}\n"
            f"Equity: ${equity:,.2f}"
        )
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /status executed")
    
    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stats command."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        try:
            import sqlite3
            conn = sqlite3.connect('data/trades.db')
            cursor = conn.cursor()
            cursor.execute("SELECT pnl FROM trades WHERE status='closed' ORDER BY exit_time DESC LIMIT 20")
            trades = cursor.fetchall()
            conn.close()
            
            if not trades:
                await update.message.reply_text("ℹ️ Henüz trade yok")
                return
            
            pnls = [t[0] for t in trades if t[0] is not None]
            if not pnls:
                await update.message.reply_text("ℹ️ Henüz kapalı trade yok")
                return
            
            total = sum(pnls)
            wins = sum(1 for p in pnls if p > 0)
            wr = (wins / len(pnls)) * 100
            
            message = f"📊 *Stats* ({len(pnls)} trade)\n\nPnL: ${total:+,.2f}\nWin Rate: {wr:.0f}%"
            await update.message.reply_text(message, parse_mode='Markdown')
            
        except Exception as e:
            await update.message.reply_text(f"❌ Hata: {e}")
        
        logger.info("📱 /stats executed")
