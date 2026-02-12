# -*- coding: utf-8 -*-
"""
Telegram notification handler.
"""
from .config import logger


class TelegramNotifier:
    """Simple Telegram notifications."""
    
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)
    
    def send(self, message: str):
        """Send Telegram message."""
        if not self.enabled:
            return
        
        try:
            import requests
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            requests.post(
                url,
                data={'chat_id': self.chat_id, 'text': message, 'parse_mode': 'HTML'},
                timeout=5
            )
        except Exception as e:
            logger.debug(f"Telegram error: {e}")
