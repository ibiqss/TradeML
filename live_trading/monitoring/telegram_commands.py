"""
Telegram Command Handler - Simple HTTP Polling

Uses requests library directly (no async issues).
Compatible with Python 3.13.
"""

import requests
import threading
import time
import logging

logger = logging.getLogger(__name__)


class TelegramCommandHandler:
    """Handle Telegram commands using simple HTTP polling."""
    
    def __init__(self, bot_controller, telegram_token: str, authorized_chat_id: str):
        self.bot = bot_controller
        self.token = telegram_token
        self.chat_id = str(authorized_chat_id)
        self.base_url = f"https://api.telegram.org/bot{telegram_token}"
        self.last_update_id = 0
        self._running = False
        
        logger.info("✅ Telegram command handler initialized")
    
    def start_listening(self):
        """Start polling for commands in background."""
        self._running = True
        thread = threading.Thread(target=self._poll_loop, daemon=True)
        thread.start()
        logger.info("🎧 Telegram command polling started")
    
    def stop_listening(self):
        """Stop polling."""
        self._running = False
    
    def _poll_loop(self):
        """Main polling loop."""
        while self._running:
            try:
                updates = self._get_updates()
                for update in updates:
                    self._handle_update(update)
                time.sleep(1)  # Poll every 1 second
            except Exception as e:
                logger.error(f"Telegram poll error: {e}")
                time.sleep(5)
    
    def _get_updates(self):
        """Get new updates from Telegram."""
        try:
            url = f"{self.base_url}/getUpdates"
            params = {
                "offset": self.last_update_id + 1,
                "timeout": 10,
                "allowed_updates": ["message"]
            }
            resp = requests.get(url, params=params, timeout=15)
            data = resp.json()
            
            if data.get("ok"):
                updates = data.get("result", [])
                if updates:
                    self.last_update_id = updates[-1]["update_id"]
                return updates
        except Exception as e:
            logger.debug(f"Get updates error: {e}")
        return []
    
    def _handle_update(self, update):
        """Handle a single update."""
        try:
            message = update.get("message", {})
            chat_id = str(message.get("chat", {}).get("id", ""))
            text = message.get("text", "").strip()
            
            # Security check
            if chat_id != self.chat_id:
                logger.warning(f"Unauthorized: {chat_id}")
                return
            
            # Handle commands
            if text.startswith("/"):
                cmd = text.split()[0].lower()
                self._execute_command(cmd, chat_id)
                
        except Exception as e:
            logger.error(f"Handle update error: {e}")
    
    def _execute_command(self, cmd: str, chat_id: str):
        """Execute a command."""
        logger.info(f"📱 Command received: {cmd}")
        
        if cmd == "/status":
            self._cmd_status(chat_id)
        elif cmd == "/stats":
            self._cmd_stats(chat_id)
        elif cmd == "/pause":
            self._cmd_pause(chat_id)
        elif cmd == "/resume":
            self._cmd_resume(chat_id)
        elif cmd == "/stop":
            self._cmd_stop(chat_id)
        elif cmd == "/start":
            self._cmd_start(chat_id)
        elif cmd == "/help":
            self._cmd_help(chat_id)
        else:
            self._send("❓ Bilinmeyen komut. /help deneyin.", chat_id)
    
    def _send(self, text: str, chat_id: str):
        """Send a message."""
        try:
            url = f"{self.base_url}/sendMessage"
            data = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
            requests.post(url, data=data, timeout=10)
        except Exception as e:
            logger.error(f"Send error: {e}")
    
    def _cmd_help(self, chat_id: str):
        msg = (
            "🤖 *TradeBOTU Komutları*\n\n"
            "/status - Bot durumu\n"
            "/stats - İstatistikler\n"
            "/pause - Trade duraklat\n"
            "/resume - Trade devam\n"
            "/stop - Botu durdur\n"
            "/help - Bu mesaj"
        )
        self._send(msg, chat_id)
    
    def _cmd_status(self, chat_id: str):
        try:
            if self.bot.running:
                status = "🟡 PAUSED" if self.bot.paused else "🟢 RUNNING"
            else:
                status = "🔴 STOPPED"
            
            pos = len(self.bot.position_manager.positions)
            
            try:
                equity = self.bot.executor.calculate_total_equity()
            except:
                equity = 10000.0
            
            msg = (
                f"🤖 *TradeBOTU*\n\n"
                f"Status: {status}\n"
                f"Pozisyon: {pos}\n"
                f"Equity: ${equity:,.2f}"
            )
            self._send(msg, chat_id)
        except Exception as e:
            self._send(f"❌ Hata: {e}", chat_id)
    
    def _cmd_stats(self, chat_id: str):
        try:
            import sqlite3
            conn = sqlite3.connect('data/trades.db')
            cur = conn.cursor()
            cur.execute("SELECT pnl FROM trades WHERE status='closed' ORDER BY exit_time DESC LIMIT 20")
            rows = cur.fetchall()
            conn.close()
            
            if not rows:
                self._send("ℹ️ Henüz trade yok", chat_id)
                return
            
            pnls = [r[0] for r in rows if r[0]]
            if not pnls:
                self._send("ℹ️ Henüz kapalı trade yok", chat_id)
                return
            
            total = sum(pnls)
            wins = sum(1 for p in pnls if p > 0)
            wr = (wins / len(pnls)) * 100
            
            msg = f"📊 *Stats* ({len(pnls)} trade)\n\nPnL: ${total:+,.2f}\nWin Rate: {wr:.0f}%"
            self._send(msg, chat_id)
            
        except Exception as e:
            self._send(f"❌ Hata: {e}", chat_id)
    
    def _cmd_pause(self, chat_id: str):
        if self.bot.paused:
            self._send("ℹ️ Bot zaten duraklatılmış", chat_id)
        else:
            self.bot.pause_trading()
            self._send("⏸️ *Trade Duraklatıldı*\n\nDevam: /resume", chat_id)
    
    def _cmd_resume(self, chat_id: str):
        if not self.bot.paused:
            self._send("ℹ️ Bot duraklatılmamış", chat_id)
        else:
            self.bot.resume_trading()
            self._send("▶️ *Trade Devam Ediyor*", chat_id)
    
    def _cmd_stop(self, chat_id: str):
        pos = len(self.bot.position_manager.positions)
        if pos > 0:
            self._send(f"⚠️ {pos} açık pozisyon var. Tekrar /stop gönderin.", chat_id)
        else:
            self._send("🛑 *Bot Durduruluyor...*", chat_id)
            self.bot.stop_trading()
            # Actually terminate the process
            import os
            import time
            time.sleep(1)  # Give message time to send
            os._exit(0)
    
    def _cmd_start(self, chat_id: str):
        if self.bot.running and not self.bot.paused:
            self._send("ℹ️ Bot zaten çalışıyor", chat_id)
        else:
            self.bot.resume_trading()
            self._send("🟢 *Bot Başlatıldı*", chat_id)
