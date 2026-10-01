# -*- coding: utf-8 -*-
"""
Telegram notification handler with retry, async support, and command listener.

Commands:
    /stop   — Gracefully stop the bot (closes positions first)
    /start  — Resume trading (if paused by /stop)
    /status — Get current bot status (balance, position, strategy)
"""
from __future__ import annotations

import asyncio
import threading
import time as _time
from typing import Optional, Callable

from .config import logger


class TelegramNotifier:
    """Telegram notifications with retry + command polling."""

    MAX_RETRIES = 3
    TIMEOUT = 5
    POLL_INTERVAL = 5  # seconds between command polls

    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)
        self._base_url = f"https://api.telegram.org/bot{token}"
        self._send_url = f"{self._base_url}/sendMessage"
        self._updates_url = f"{self._base_url}/getUpdates"

        # Command callbacks (set by bot.py)
        self._on_stop: Optional[Callable] = None
        self._on_start: Optional[Callable] = None
        self._on_status: Optional[Callable] = None

        # Polling state
        self._poll_task: Optional[asyncio.Task] = None
        self._polling = False
        self._last_update_id = 0

    def _safe_error(self, error: object) -> str:
        """Redact bot credentials from transport/HTTP exception text."""

        text = str(error)
        for secret in (self.token, self._base_url):
            if secret:
                text = text.replace(secret, "<telegram-token-redacted>")
        return text

    # =========================================================================
    # SENDING
    # =========================================================================
    def _send_sync(self, message: str, retries: int = 1) -> bool:
        """Send message synchronously with retries. Returns True on success."""
        import requests

        for attempt in range(retries):
            try:
                resp = requests.post(
                    self._send_url,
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
                    f"(attempt {attempt + 1}/{retries}): {self._safe_error(e)}"
                )

            if attempt < retries - 1:
                _time.sleep(1.0 * (attempt + 1))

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

    # =========================================================================
    # COMMAND POLLING
    # =========================================================================
    def register_commands(
        self,
        on_stop: Optional[Callable] = None,
        on_start: Optional[Callable] = None,
        on_status: Optional[Callable] = None,
    ):
        """Register command callbacks. Called by bot.py during init."""
        self._on_stop = on_stop
        self._on_start = on_start
        self._on_status = on_status

    async def _flush_old_updates(self) -> None:
        """Flush all pending Telegram updates so old commands are ignored on restart.

        Without this, queued /stop commands from before the restart would
        immediately pause the bot.
        """
        import aiohttp

        try:
            async with aiohttp.ClientSession() as session:
                # Get recent updates without long-poll (timeout=0)
                params = {"offset": -1, "timeout": 0}
                async with session.get(
                    self._updates_url,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    if resp.status != 200:
                        return
                    data = await resp.json()

            results = data.get("result", [])
            if results:
                latest_id = max(u.get("update_id", 0) for u in results)
                self._last_update_id = latest_id
                logger.info(
                    f"Flushed {len(results)} old Telegram updates "
                    f"(last_id={latest_id})"
                )
            else:
                logger.debug("No pending Telegram updates to flush")
        except Exception as e:
            logger.warning(f"Telegram flush failed (non-fatal): {self._safe_error(e)}")

    async def start_polling(self):
        """Start background command polling task."""
        if not self.enabled:
            return
        if self._poll_task and not self._poll_task.done():
            return

        # Flush old updates so stale /stop commands don't pause the bot
        await self._flush_old_updates()

        self._polling = True
        self._poll_task = asyncio.create_task(
            self._poll_loop(), name="telegram-poll"
        )
        logger.info("Telegram command polling started")

    async def stop_polling(self):
        """Stop background command polling."""
        self._polling = False
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except (asyncio.CancelledError, Exception):
                pass
            self._poll_task = None

    async def _poll_loop(self):
        """Poll Telegram for incoming commands."""
        import aiohttp

        while self._polling:
            try:
                async with aiohttp.ClientSession() as session:
                    params = {
                        "offset": self._last_update_id + 1,
                        "timeout": 30,
                        "allowed_updates": '["message"]',
                    }
                    async with session.get(
                        self._updates_url,
                        params=params,
                        timeout=aiohttp.ClientTimeout(total=35),
                    ) as resp:
                        if resp.status != 200:
                            await asyncio.sleep(self.POLL_INTERVAL)
                            continue

                        data = await resp.json()

                if not data.get("ok"):
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue

                for update in data.get("result", []):
                    update_id = update.get("update_id", 0)
                    if update_id > self._last_update_id:
                        self._last_update_id = update_id

                    msg = update.get("message", {})
                    chat_id = str(msg.get("chat", {}).get("id", ""))

                    # Security: Only accept commands from OUR chat
                    if chat_id != str(self.chat_id):
                        continue

                    text = (msg.get("text") or "").strip().lower()
                    await self._handle_command(text)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Telegram poll error: {self._safe_error(e)}")
                await asyncio.sleep(self.POLL_INTERVAL)

    async def _handle_command(self, text: str):
        """Dispatch command to registered callback."""
        if text == "/stop":
            self.send("⏸️ <b>STOP komutu alındı</b>\nBot durduruluyor...")
            if self._on_stop:
                try:
                    result = self._on_stop()
                    if asyncio.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.error(f"Stop command callback failed: {e}")
                    self.send(f"❌ Stop hatası: {e}")

        elif text == "/start":
            self.send("▶️ <b>START komutu alındı</b>\nTrading devam ediyor...")
            if self._on_start:
                try:
                    result = self._on_start()
                    if asyncio.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.error(f"Start command callback failed: {e}")
                    self.send(f"❌ Start hatası: {e}")

        elif text == "/status":
            if self._on_status:
                try:
                    result = self._on_status()
                    if asyncio.iscoroutine(result):
                        result = await result
                    if isinstance(result, str):
                        self.send(result)
                except Exception as e:
                    logger.error(f"Status command callback failed: {e}")
                    self.send(f"❌ Status hatası: {e}")
            else:
                self.send("ℹ️ Bot çalışıyor")
