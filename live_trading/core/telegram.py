# -*- coding: utf-8 -*-
"""
Telegram notification handler with retry and async support.
"""
from __future__ import annotations

import threading
from typing import Optional

from .config import logger


class TelegramNotifier:
    """Telegram notifications with retry for critical messages."""
    
    MAX_RETRIES = 3
    TIMEOUT = 5
    
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)
        self._base_url = f"https://api.telegram.org/bot{token}/sendMessage"
    
    def _send_sync(self, message: str, retries: int = 1) -> bool:
        """Send message synchronously with retries. Returns True on success."""
        import requests
        import time
        
        for attempt in range(retries):
            try:
                resp = requests.post(
                    self._base_url,
                    data={
                        'chat_id': self.chat_id,
                        'text': message,
                        'parse_mode': 'HTML',
                    },
                    timeout=self.TIMEOUT,
                )
                if resp.status_code == 200:
                    return True
                
                logger.warning(
                    f"Telegram HTTP {resp.status_code} "
                    f"(attempt {attempt + 1}/{retries})"
                )
            except Exception as e:
                logger.warning(
                    f"Telegram send failed "
                    f"(attempt {attempt + 1}/{retries}): {e}"
                )
            
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
        
        return False
    
    def send(self, message: str, critical: bool = False):
        """Send Telegram message in background thread.
        
        Args:
            message: HTML-formatted message text
            critical: If True, retry up to MAX_RETRIES times (for exits, stops)
        """
        if not self.enabled:
            return
        
        retries = self.MAX_RETRIES if critical else 1
        
        thread = threading.Thread(
            target=self._send_sync,
            args=(message, retries),
            daemon=True,
        )
        thread.start()
    
    def send_critical(self, message: str) -> bool:
        """Send a critical message SYNCHRONOUSLY with max retries.
        
        Critical messages (SL missing, emergency close, errors) MUST be
        delivered reliably. This blocks until sent or all retries exhausted.
        
        Returns True if message was delivered, False otherwise.
        """
        if not self.enabled:
            return False
        
        success = self._send_sync(message, retries=self.MAX_RETRIES)
        if not success:
            logger.error(
                "CRITICAL: Telegram message delivery FAILED after "
                f"{self.MAX_RETRIES} retries! Message: {message[:100]}"
            )
        return success
