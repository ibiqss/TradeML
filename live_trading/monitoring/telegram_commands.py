"""
Telegram Command Handler for Bot Control (v22+ API)

Allows remote control of the trading bot via Telegram commands.
Compatible with python-telegram-bot v20+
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
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Create application
            self.application = Application.builder().token(self.token).build()
            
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
            
            # Run polling
            loop.run_until_complete(self.application.initialize())
            loop.run_until_complete(self.application.start())
            loop.run_until_complete(self.application.updater.start_polling())
            
            # Keep running
            while self._running:
                loop.run_until_complete(asyncio.sleep(1))
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
    
    def stop_listening(self):
        """Stop listening for commands."""
        self._running = False
        if self.application:
            asyncio.run(self.application.stop())
        logger.info("🛑 Telegram command listener stopped")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command - Show available commands."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        message = (
            "🤖 *TradeBOTU Commands*\n\n"
            "/status - Bot durumu ve istatistikler\n"
            "/stats - Hızlı performans özeti\n"
            "/pause - Yeni trade almayı duraklat\n"
            "/resume - Trade almaya devam et\n"
            "/stop - Botu durdur\n"
            "/help - Bu mesajı göster"
        )
        await update.message.reply_text(message, parse_mode='Markdown')
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command - Resume trading."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.running and not self.bot.paused:
            await update.message.reply_text("ℹ️ Bot zaten çalışıyor")
            return
        
        self.bot.resume_trading()
        
        message = (
            "🟢 *Bot Başlatıldı*\n\n"
            "Status: RUNNING\n"
            "Mode: Paper Trading\n\n"
            "Bot şimdi piyasayı izliyor ve trade alıyor."
        )
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /start command executed")
    
    async def stop_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stop command - Stop bot gracefully."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.running:
            await update.message.reply_text("ℹ️ Bot zaten durmuş")
            return
        
        # Get open positions count
        open_count = len(self.bot.position_manager.positions)
        
        if open_count > 0:
            message = (
                f"⚠️ *Uyarı*\n\n"
                f"Bot'ta {open_count} açık pozisyon var.\n"
                f"Durdurmak izlemeyi kapatır ama pozisyonlar açık kalır.\n\n"
                f"Onaylamak için tekrar /stop gönderin."
            )
            await update.message.reply_text(message, parse_mode='Markdown')
            return
        
        self.bot.stop_trading()
        
        message = (
            "🛑 *Bot Durduruldu*\n\n"
            "Status: STOPPED\n\n"
            "Başlatmak için /start kullanın."
        )
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /stop command executed")
    
    async def pause_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /pause command - Pause new trades."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if self.bot.paused:
            await update.message.reply_text("ℹ️ Bot zaten duraklatılmış")
            return
        
        self.bot.pause_trading()
        
        message = (
            "⏸️ *Trade Duraklatıldı*\n\n"
            "Bot mevcut pozisyonları izleyecek ama yeni trade almayacak.\n\n"
            "Devam etmek için /resume kullanın."
        )
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /pause command executed")
    
    async def resume_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /resume command - Resume taking trades."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
            return
        
        if not self.bot.paused:
            await update.message.reply_text("ℹ️ Bot duraklatılmamış")
            return
        
        self.bot.resume_trading()
        
        message = (
            "▶️ *Trade Devam Ediyor*\n\n"
            "Bot artık yeni trade alıyor."
        )
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /resume command executed")
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command - Show bot status."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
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
            f"Paused: {'Evet' if self.bot.paused else 'Hayır'}\n\n"
            f"Açık Pozisyon: {open_count}\n"
            f"Total Equity: ${equity:,.2f}\n"
        )
        
        await update.message.reply_text(message, parse_mode='Markdown')
        logger.info("📱 /status command executed")
    
    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stats command - Quick performance stats."""
        if not self._is_authorized(update):
            await update.message.reply_text("❌ Unauthorized")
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
                await update.message.reply_text("ℹ️ Henüz trade yok")
                return
            
            pnls = [t[0] for t in trades if t[0] is not None]
            
            if not pnls:
                await update.message.reply_text("ℹ️ Henüz kapalı trade yok")
                return
            
            total_pnl = sum(pnls)
            wins = sum(1 for p in pnls if p > 0)
            losses = sum(1 for p in pnls if p < 0)
            win_rate = (wins / len(pnls)) * 100 if pnls else 0
            
            best = max(pnls) if pnls else 0
            worst = min(pnls) if pnls else 0
            
            message = (
                f"📊 *Hızlı İstatistikler* (Son {len(pnls)} trade)\n\n"
                f"Total PnL: ${total_pnl:+,.2f}\n"
                f"Win Rate: {win_rate:.1f}%\n"
                f"Kazanç: {wins} | Kayıp: {losses}\n"
                f"En İyi: ${best:+,.2f}\n"
                f"En Kötü: ${worst:+,.2f}\n"
            )
            
            await update.message.reply_text(message, parse_mode='Markdown')
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            await update.message.reply_text(f"❌ İstatistikler yüklenemedi: {e}")
        
        logger.info("📱 /stats command executed")
