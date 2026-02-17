# -*- coding: utf-8 -*-
"""
Data fetcher: OHLCV candle data from exchange with retry logic.
"""

import asyncio
import json
import time
from typing import Optional
from datetime import datetime, timezone
from threading import Lock

import pandas as pd
import ccxt

try:
    import websockets
except Exception:  # pragma: no cover - optional runtime dependency
    websockets = None

from .config import BotConfig, logger


class DataFetcher:
    """Fetch and manage candle data with exponential backoff retry."""

    MAX_RETRIES = 3
    BASE_DELAY = 1.0  # seconds
    MAX_KEEP_CANDLES = 4000

    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
        self._candles_lock = Lock()
        self._ws_task: Optional[asyncio.Task] = None
        self._ws_running = False
        self._last_ws_event: Optional[datetime] = None

    def _to_dataframe(self, ohlcv: list) -> pd.DataFrame:
        df = pd.DataFrame(
            ohlcv,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        return df

    def _merge_candles(self, incoming: pd.DataFrame) -> pd.DataFrame:
        with self._candles_lock:
            if self.candles is None or self.candles.empty:
                merged = incoming.sort_index()
            else:
                merged = pd.concat([self.candles, incoming])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()

            if len(merged) > self.MAX_KEEP_CANDLES:
                merged = merged.iloc[-self.MAX_KEEP_CANDLES :]

            self.candles = merged
            return self.candles

    def fetch_candles(
        self, limit: int = 200, since: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch OHLCV data with exponential backoff retry.

        Raises after MAX_RETRIES failures so the main loop can handle it.
        """
        last_error = None

        for attempt in range(self.MAX_RETRIES):
            try:
                kwargs = {"limit": limit}
                if since is not None:
                    kwargs["since"] = since

                ohlcv = self.exchange.fetch_ohlcv(
                    self.config.symbol,
                    self.config.timeframe,
                    **kwargs,
                )

                df = self._to_dataframe(ohlcv)
                return self._merge_candles(df)

            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
                last_error = e
                delay = self.BASE_DELAY * (2**attempt)
                logger.warning(
                    f"Data fetch failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)

            except ccxt.ExchangeError as e:
                # Non-retryable exchange error
                logger.error(f"Exchange error (non-retryable): {e}")
                raise

        # All retries exhausted
        logger.error(f"Data fetch failed after {self.MAX_RETRIES} retries")
        raise last_error

    def fetch_candles_incremental(self, limit: int = 500) -> pd.DataFrame:
        """Fetch only missing/latest bars and merge into cache."""
        with self._candles_lock:
            candles = self.candles

        if candles is None or candles.empty:
            return self.fetch_candles(limit=limit)

        tf = str(self.config.timeframe).lower().strip()
        if tf.endswith("m"):
            minutes = int(tf[:-1] or 15)
            delta = pd.Timedelta(minutes=minutes)
        elif tf.endswith("h"):
            hours = int(tf[:-1] or 1)
            delta = pd.Timedelta(hours=hours)
        else:
            delta = pd.Timedelta(minutes=15)

        # Re-request one previous candle to safely refresh unfinished bar.
        since_ts = candles.index[-1] - delta
        since_ms = int(since_ts.timestamp() * 1000)
        return self.fetch_candles(limit=limit, since=since_ms)

    def has_recent_ws_data(self, max_age_seconds: int = 45) -> bool:
        """Return True when websocket produced data recently."""
        if self._last_ws_event is None:
            return False
        age = (datetime.now(timezone.utc) - self._last_ws_event).total_seconds()
        return age <= max_age_seconds

    def _build_stream_name(self) -> str:
        symbol = self.config.symbol.replace("/", "").lower()
        tf = self.config.timeframe.lower()
        return f"{symbol}@kline_{tf}"

    def _build_ws_url(self) -> str:
        base = str(self.config.ws_url).rstrip("/")
        stream = self._build_stream_name()
        if base.endswith("/ws"):
            return f"{base}/{stream}"
        if "/stream" in base and "streams=" not in base:
            return f"{base}?streams={stream}"
        return f"{base}/{stream}"

    async def start_websocket(self) -> None:
        """Start websocket stream in background (optional)."""
        if not self.config.use_websocket:
            return
        if websockets is None:
            logger.warning("WebSocket disabled: websockets package not available")
            return
        if self._ws_task and not self._ws_task.done():
            return

        self._ws_running = True
        self._ws_task = asyncio.create_task(self._ws_loop(), name="kline-ws")

    async def stop_websocket(self) -> None:
        """Stop websocket stream task."""
        self._ws_running = False
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            self._ws_task = None

    async def _ws_loop(self) -> None:
        """WebSocket loop with reconnect/backoff."""
        if websockets is None:
            return

        backoff = 2
        while self._ws_running:
            ws_url = self._build_ws_url()
            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                    max_queue=256,
                ) as ws:
                    logger.info(f"WebSocket connected: {ws_url}")
                    backoff = 2
                    async for raw in ws:
                        if not self._ws_running:
                            break
                        self._handle_ws_message(raw)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"WebSocket disconnected: {e}. Reconnect in {backoff}s")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    def _handle_ws_message(self, raw: str) -> None:
        """Parse websocket payload and update candle cache."""
        try:
            payload = json.loads(raw)
        except Exception:
            return

        data = payload.get("data", payload)
        kline = data.get("k") if isinstance(data, dict) else None
        if not isinstance(kline, dict):
            return

        try:
            ts = pd.to_datetime(int(kline["t"]), unit="ms")
            row = {
                "open": float(kline["o"]),
                "high": float(kline["h"]),
                "low": float(kline["l"]),
                "close": float(kline["c"]),
                "volume": float(kline["v"]),
            }
        except Exception:
            return

        with self._candles_lock:
            if self.candles is None or self.candles.empty:
                self.candles = pd.DataFrame([row], index=[ts])
            else:
                self.candles.loc[ts, ["open", "high", "low", "close", "volume"]] = [
                    row["open"],
                    row["high"],
                    row["low"],
                    row["close"],
                    row["volume"],
                ]
                self.candles = self.candles.sort_index()
                if (
                    self.candles is not None
                    and len(self.candles) > self.MAX_KEEP_CANDLES
                ):
                    self.candles = self.candles.iloc[-self.MAX_KEEP_CANDLES :]

        self._last_ws_event = datetime.now(timezone.utc)

    def get_last_price(self) -> float:
        """Get latest close price."""
        with self._candles_lock:
            candles = self.candles
            if candles is None or candles.empty:
                return 0.0
            return float(candles["close"].iloc[-1])

    def get_last_candle_time(self) -> Optional[datetime]:
        """Get timestamp of last candle."""
        with self._candles_lock:
            candles = self.candles
            if candles is None or candles.empty:
                return None
            return candles.index[-1]

    def get_status(self) -> dict:
        """Return data pipeline health snapshot."""
        with self._candles_lock:
            candle_count = 0 if self.candles is None else len(self.candles)

        return {
            "use_websocket": bool(self.config.use_websocket),
            "ws_running": bool(self._ws_running),
            "ws_recent": self.has_recent_ws_data(max_age_seconds=90),
            "last_ws_event": self._last_ws_event.isoformat()
            if self._last_ws_event
            else None,
            "candle_count": candle_count,
        }
