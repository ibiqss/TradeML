# -*- coding: utf-8 -*-
"""
Telegram Command Handler for LiveBot
Simple HTTP polling compatible with sync ccxt.
"""

import requests
import threading
import time
import logging

logger = logging.getLogger(__name__)


class LiveBotCommandHandler:
    """Handle Telegram commands for LiveBot."""
    
    def __init__(self, live_bot, telegram_token: str, chat_id: str):
        self.bot = live_bot
        self.token = telegram_token
        self.chat_id = str(chat_id)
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
                time.sleep(2)  # Poll every 2 seconds
            except Exception as e:
                logger.debug(f"Telegram poll error: {e}")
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
            pass
        return []
    
    def _handle_update(self, update):
        """Handle a single update."""
        try:
            message = update.get("message", {})
            chat_id = str(message.get("chat", {}).get("id", ""))
            text = message.get("text", "").strip()
            
            # Security check
            if chat_id != self.chat_id:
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
        
        commands = {
            "/status": self._cmd_status,
            "/close": self._cmd_close,
            "/pause": self._cmd_pause,
            "/resume": self._cmd_resume,
            "/stop": self._cmd_stop,
            "/help": self._cmd_help,
        }
        
        handler = commands.get(cmd, lambda c: self._send("❓ /help deneyin", c))
        handler(chat_id)
    
    def _send(self, text: str, chat_id: str = None):
        """Send a message."""
        try:
            url = f"{self.base_url}/sendMessage"
            data = {"chat_id": chat_id or self.chat_id, "text": text, "parse_mode": "Markdown"}
            requests.post(url, data=data, timeout=10)
        except Exception as e:
            logger.error(f"Send error: {e}")
    
    def _cmd_help(self, chat_id: str):
        msg = (
            "🤖 *TradeBOTU Komutları*\n\n"
            "/status - Bot durumu\n"
            "/close - Pozisyonu kapat\n"
            "/pause - Trade duraklat\n"
            "/resume - Trade devam\n"
            "/stop - Botu durdur\n"
            "/help - Bu mesaj"
        )
        self._send(msg, chat_id)
    
    def _cmd_status(self, chat_id: str):
        try:
            status = "🟢 RUNNING" if self.bot.running else "🔴 STOPPED"
            if hasattr(self.bot, 'paused') and self.bot.paused:
                status = "🟡 PAUSED"
            
            pos_info = "Yok"
            pnl = 0.0
            if self.bot.current_position:
                pos = self.bot.current_position
                pos_info = f"{pos['side'].upper()} @ ${pos['entry']:,.2f}"
                # Calculate PnL
                if self.bot.candles is not None and len(self.bot.candles) > 0:
                    current_price = self.bot.candles['close'].iloc[-1]
                    if pos['side'] == 'buy':
                        pnl = (current_price - pos['entry']) * pos['size']
                    else:
                        pnl = (pos['entry'] - current_price) * pos['size']
            
            msg = (
                f"🤖 *TradeBOTU*\n\n"
                f"Status: {status}\n"
                f"Pozisyon: {pos_info}\n"
                f"PnL: ${pnl:+,.2f}\n"
                f"Balance: ${self.bot.balance:,.2f}"
            )
            self._send(msg, chat_id)
        except Exception as e:
            self._send(f"❌ Hata: {e}", chat_id)
    
    def _cmd_close(self, chat_id: str):
        """Close current position."""
        try:
            if not self.bot.current_position:
                self._send("ℹ️ Açık pozisyon yok", chat_id)
                return
            
            pos = self.bot.current_position
            side = 'sell' if pos['side'] == 'buy' else 'buy'
            size = pos['size']
            
            # Close via exchange
            order = self.bot.exchange.create_market_order(self.bot.symbol, side, size)
            
            # Clear position
            self.bot.current_position = None
            
            self._send(f"✅ Pozisyon kapatıldı!\nOrder: {order['id']}", chat_id)
        except Exception as e:
            self._send(f"❌ Kapatma hatası: {e}", chat_id)
    
    def _cmd_pause(self, chat_id: str):
        if hasattr(self.bot, 'paused'):
            if self.bot.paused:
                self._send("ℹ️ Bot zaten duraklatılmış", chat_id)
            else:
                self.bot.paused = True
                self._send("⏸️ *Trade Duraklatıldı*\n\nDevam: /resume", chat_id)
        else:
            self.bot.paused = True
            self._send("⏸️ *Trade Duraklatıldı*", chat_id)
    
    def _cmd_resume(self, chat_id: str):
        if hasattr(self.bot, 'paused') and self.bot.paused:
            self.bot.paused = False
            self._send("▶️ *Trade Devam Ediyor*", chat_id)
        else:
            self._send("ℹ️ Bot duraklatılmamış", chat_id)
    
    def _cmd_stop(self, chat_id: str):
        if self.bot.current_position:
            self._send("⚠️ Açık pozisyon var! Önce /close ile kapat.", chat_id)
        else:
            self._send("🛑 *Bot Durduruluyor...*", chat_id)
            self.bot.running = False
            import os
            time.sleep(1)
            os._exit(0)
