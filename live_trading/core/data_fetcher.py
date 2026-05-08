# -*- coding: utf-8 -*-
"""
Data fetcher: OHLCV candle data from exchange with retry logic.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Optional
from datetime import datetime, timezone
from threading import Lock

import numpy as np
import pandas as pd
import ccxt.pro as ccxt

try:
    import websockets
except Exception:  # pragma: no cover - optional runtime dependency
    websockets = None

from .config import BotConfig, logger
from .market_context import MarketContextEngine, MarketContextSnapshot
from .symbols import normalize_binance_symbol, normalize_stream_symbol


class DataFetcher:
    """Fetch and manage candle data with exponential backoff retry."""

    MAX_RETRIES = 3
    BASE_DELAY = 1.0  # seconds
    MAX_KEEP_CANDLES = 4000
    CANDLE_CLOSE_GRACE_SECONDS = 2
    SKEW_ALERT_BPS = 3.0

    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
        self._candles_lock = Lock()
        self._ws_task: Optional[asyncio.Task] = None
        self._ws_running = False
        self._last_ws_event: Optional[datetime] = None
        self._skew_events = 0
        self._skew_max_bps = 0.0
        self._last_skew_bps = 0.0
        self._last_skew_ts: Optional[pd.Timestamp] = None
        self._last_raw_klines_ok: Optional[bool] = None
        self._raw_klines_failures: int = 0
        self.market_context = MarketContextEngine(self.config.symbol)
        # Signal: WS candle just closed → main loop should process immediately
        self._candle_closed_event: Optional[asyncio.Event] = None

    def _timeframe_delta(self) -> pd.Timedelta:
        tf = str(self.config.timeframe).lower().strip()
        if tf.endswith("m"):
            minutes = int(tf[:-1] or 15)
            return pd.Timedelta(minutes=minutes)
        if tf.endswith("h"):
            hours = int(tf[:-1] or 1)
            return pd.Timedelta(hours=hours)
        return pd.Timedelta(minutes=15)

    @staticmethod
    def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        out = df.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out

    def _record_overlap_skew(
        self, existing: pd.DataFrame, incoming: pd.DataFrame
    ) -> None:
        """Track close-price skew for overlapping candles (REST vs WS updates)."""
        if existing is None or incoming is None or existing.empty or incoming.empty:
            return

        overlap = existing.index.intersection(incoming.index)
        if overlap.empty:
            return

        old_close = pd.to_numeric(existing.loc[overlap, "close"], errors="coerce")
        new_close = pd.to_numeric(incoming.loc[overlap, "close"], errors="coerce")
        denom = old_close.replace(0, np.nan)
        bps = ((new_close - old_close).abs() / denom) * 10000.0
        if bps.empty:
            return

        max_bps = float(np.nanmax(bps.values)) if np.any(~np.isnan(bps.values)) else 0.0
        if not np.isfinite(max_bps):
            return

        self._last_skew_bps = max_bps
        if len(overlap) > 0:
            self._last_skew_ts = pd.Timestamp(overlap[-1])
        self._skew_max_bps = max(self._skew_max_bps, max_bps)

        if max_bps >= self.SKEW_ALERT_BPS:
            self._skew_events += 1
            log_fn = (
                logger.warning
                if max_bps >= self.config.data_skew_max_bps
                else logger.debug
            )
            log_fn(
                f"Data skew detected on overlap candles: {max_bps:.2f} bps "
                f"(events={self._skew_events})"
            )

    def _to_dataframe(self, ohlcv: list) -> pd.DataFrame:
        """Convert raw klines list to DataFrame.

        Supports both:
        - 6-column OHLCV (legacy ccxt format)
        - 12-column Binance raw klines (includes taker_buy_volume at index 9)
        """
        if not ohlcv:
            return pd.DataFrame()

        n_cols = len(ohlcv[0]) if ohlcv else 6

        if n_cols >= 10:  # Binance raw klines format
            df = pd.DataFrame(ohlcv)
            df = df.iloc[:, [0, 1, 2, 3, 4, 5, 9]]  # ts, O, H, L, C, vol, taker_buy
            df.columns = [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "taker_buy_volume",
            ]
            for col in ["open", "high", "low", "close", "volume", "taker_buy_volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        else:  # Standard 6-column OHLCV
            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["taker_buy_volume"] = float(
                "nan"
            )  # NaN → CVD function detects & uses OHLCV fallback

        df["timestamp"] = pd.to_datetime(
            pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms"
        )
        df = df.set_index("timestamp")
        return df

    def _merge_candles(self, incoming: pd.DataFrame) -> pd.DataFrame:
        with self._candles_lock:
            if self.candles is None or self.candles.empty:
                merged = self._normalize_index(incoming)
            else:
                # Preserve existing taker_buy_volume for overlapping timestamps
                # when incoming rows are missing that field (common in WS updates).
                if "taker_buy_volume" in self.candles.columns:
                    if "taker_buy_volume" not in incoming.columns:
                        incoming = incoming.copy()
                        incoming["taker_buy_volume"] = float("nan")

                    overlap = self.candles.index.intersection(incoming.index)
                    if len(overlap) > 0:
                        prev_taker = pd.to_numeric(
                            self.candles.loc[overlap, "taker_buy_volume"],
                            errors="coerce",
                        )
                        curr_taker = pd.to_numeric(
                            incoming.loc[overlap, "taker_buy_volume"],
                            errors="coerce",
                        )
                        fill_mask = curr_taker.isna() & prev_taker.notna()
                        if fill_mask.any():
                            incoming = incoming.copy()
                            fill_idx = overlap[fill_mask]
                            incoming.loc[fill_idx, "taker_buy_volume"] = (
                                prev_taker.loc[fill_idx].astype(float).values
                            )

                self._record_overlap_skew(self.candles, incoming)
                merged = pd.concat([self.candles, incoming])
                merged = self._normalize_index(merged)

            if len(merged) > self.MAX_KEEP_CANDLES:
                merged = merged.iloc[-self.MAX_KEEP_CANDLES :]

            self.candles = merged
            return self.candles

    def get_analysis_candles(
        self,
        min_bars: int = 120,
        closed_only: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Return a stable OHLCV frame for signal/feature generation.

        - Sorts and de-duplicates index
        - Optionally drops in-progress last candle to reduce live/backtest skew
        """
        with self._candles_lock:
            if self.candles is None or self.candles.empty:
                return None
            df = self._normalize_index(self.candles.copy())

        if closed_only and len(df) >= 2:
            delta = self._timeframe_delta()
            last_ts = pd.Timestamp(df.index[-1]).to_pydatetime()
            cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - pd.Timedelta(
                seconds=self.CANDLE_CLOSE_GRACE_SECONDS
            )
            if last_ts + delta.to_pytimedelta() > cutoff:
                df = df.iloc[:-1]

        if len(df) < int(min_bars):
            return None
        return df

    def get_candle_df(
        self,
        min_bars: int = 1,
        closed_only: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Backward-compatible alias for stable closed-candle access."""
        return self.get_analysis_candles(min_bars=min_bars, closed_only=closed_only)

    async def fetch_candles(
        self, limit: int = 200, since: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch OHLCV + taker_buy_volume with exponential backoff retry.

        Uses Binance raw klines API to get real taker buy volume (needed for
        accurate CVD calculation). Falls back to standard fetch_ohlcv if needed.
        """
        last_error: Optional[BaseException] = None

        # Binance symbol normalization: SOL/USDT or SOL/USDT:USDT -> SOLUSDT
        binance_symbol = normalize_binance_symbol(self.config.symbol)

        for attempt in range(self.MAX_RETRIES):
            try:
                # Binance fapi klines max limit is 1500
                api_limit = min(limit, 1500)
                params: dict = {
                    "limit": api_limit,
                    "symbol": binance_symbol,
                    "interval": self.config.timeframe,
                }
                if since is not None:
                    params["startTime"] = since

                # Raw klines for taker_buy_volume (index 9)
                raw = await self.exchange.fapiPublicGetKlines(params)

                df = self._to_dataframe(raw)
                self._last_raw_klines_ok = True
                return self._merge_candles(df)

            except Exception as e:
                # Fallback to standard fetch_ohlcv (no taker_buy_volume!)
                self._last_raw_klines_ok = False
                self._raw_klines_failures += 1
                logger.warning(
                    f"Raw klines API failed ({e}), falling back to fetch_ohlcv. "
                    f"CVD will use OHLCV approximation — signals may differ from backtest."
                )
                try:
                    kwargs = {"limit": limit}
                    if since is not None:
                        kwargs["since"] = since
                    ohlcv = await self.exchange.fetch_ohlcv(
                        self.config.symbol, self.config.timeframe, **kwargs
                    )
                    df = self._to_dataframe(ohlcv)
                    return self._merge_candles(df)
                except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e2:
                    last_error = e2
                    delay = self.BASE_DELAY * (2**attempt)
                    logger.warning(
                        f"Data fetch failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e2}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
                except ccxt.ExchangeError as e2:
                    logger.error(f"Exchange error (non-retryable): {e2}")
                    raise

        logger.error(f"Data fetch failed after {self.MAX_RETRIES} retries")
        if last_error is not None:
            raise last_error
        raise RuntimeError("Data fetch failed with unknown error")

    async def fetch_candles_incremental(self, limit: int = 500) -> pd.DataFrame:
        """Fetch only missing/latest bars and merge into cache."""
        with self._candles_lock:
            candles = self.candles

        if candles is None or candles.empty:
            return await self.fetch_candles(limit=limit)

        delta = self._timeframe_delta()

        # Re-request one previous candle to safely refresh unfinished bar.
        since_ts = candles.index[-1] - delta
        since_ms = int(since_ts.timestamp() * 1000)
        return await self.fetch_candles(limit=limit, since=since_ms)

    def has_recent_ws_data(self, max_age_seconds: int = 45) -> bool:
        """Return True when websocket produced data recently."""
        if self._last_ws_event is None:
            return False
        age = (datetime.now(timezone.utc) - self._last_ws_event).total_seconds()
        return age <= max_age_seconds

    def _build_stream_name(self) -> str:
        symbol = normalize_stream_symbol(self.config.symbol)
        tf = self.config.timeframe.lower()
        return f"{symbol}@kline_{tf}"

    def _build_stream_names(self) -> list[str]:
        symbol = normalize_stream_symbol(self.config.symbol)
        streams = [self._build_stream_name()]
        if bool(getattr(self.config, "market_context_enabled", False)):
            depth_levels = (
                10 if int(self.config.market_context_depth_levels) >= 10 else 5
            )
            interval = (
                100
                if int(self.config.market_context_depth_interval_ms) <= 100
                else 250
            )
            streams.extend(
                [
                    f"{symbol}@aggTrade",
                    f"{symbol}@depth{depth_levels}@{interval}ms",
                ]
            )
        return streams

    def _build_ws_url(self) -> str:
        base = str(self.config.ws_url).rstrip("/")
        streams = self._build_stream_names()
        if len(streams) == 1:
            stream = streams[0]
            if base.endswith("/ws"):
                return f"{base}/{stream}"
            if "/stream" in base and "streams=" not in base:
                return f"{base}?streams={stream}"
            return f"{base}/{stream}"

        stream_param = "/".join(streams)
        if "/stream" in base:
            stream_base = base.split("?", 1)[0]
        elif base.endswith("/ws"):
            stream_base = base[: -len("/ws")] + "/stream"
        else:
            stream_base = base.rstrip("/") + "/stream"
        return f"{stream_base}?streams={stream_param}"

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
        """WebSocket loop with reconnect/backoff and staleness detection."""
        if websockets is None:
            return

        backoff = 2
        ws_max_lifetime = 23 * 3600  # Reconnect before Binance 24h limit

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
                    connect_time = time.time()

                    async for raw in ws:
                        if not self._ws_running:
                            break
                        self._handle_ws_message(raw)

                        # Force reconnect before Binance 24h limit
                        if time.time() - connect_time > ws_max_lifetime:
                            logger.info("WS approaching 24h limit, reconnecting...")
                            break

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
        if not isinstance(data, dict):
            return

        event_type = str(data.get("e", ""))
        stream_name = str(payload.get("stream", ""))

        if event_type == "aggTrade" or stream_name.endswith("@aggTrade"):
            self.market_context.handle_agg_trade(data)
            self._last_ws_event = datetime.now(timezone.utc)
            return

        if (
            event_type == "depthUpdate"
            or "@depth" in stream_name
            or "bids" in data
            or "asks" in data
        ):
            self.market_context.handle_depth(data)
            self._last_ws_event = datetime.now(timezone.utc)
            return

        kline = data.get("k")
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
            if "V" in kline:
                row["taker_buy_volume"] = float(kline["V"])
        except Exception:
            return

        new_row = pd.DataFrame([row], index=[ts])
        self._merge_candles(new_row)

        self._last_ws_event = datetime.now(timezone.utc)

        # If candle is closed, signal the main loop to process immediately
        is_closed = kline.get("x", False)
        if is_closed and self._candle_closed_event is not None:
            self._candle_closed_event.set()

    async def wait_for_candle_close(self, timeout: float) -> bool:
        """Wait for a WS candle close event or timeout.

        Returns True if candle close was signaled, False on timeout.
        The event is auto-cleared after returning.
        """
        if self._candle_closed_event is None:
            # Create event lazily (needs running event loop)
            self._candle_closed_event = asyncio.Event()

        try:
            await asyncio.wait_for(self._candle_closed_event.wait(), timeout=timeout)
            self._candle_closed_event.clear()
            return True
        except asyncio.TimeoutError:
            return False

    def get_last_price(self) -> float:
        """Get latest close price."""
        with self._candles_lock:
            candles = self.candles
            if candles is None or candles.empty:
                return 0.0
            return float(candles["close"].iloc[-1])

    def get_market_context(self) -> MarketContextSnapshot:
        """Return latest aggTrade/depth-derived market context."""
        return self.market_context.snapshot()

    def get_last_candle_time(self) -> Optional[datetime]:
        """Get timestamp of last candle."""
        with self._candles_lock:
            candles = self.candles
            if candles is None or candles.empty:
                return None
            return candles.index[-1]

    def is_skew_safe(
        self,
        max_bps: float = 5.0,
        max_age_seconds: int = 1800,
    ) -> tuple[bool, str]:
        """Return whether recent data skew stays within safe bounds."""
        if self._last_skew_ts is None:
            return True, "ok"

        last = pd.Timestamp(self._last_skew_ts).to_pydatetime()
        if last.tzinfo is not None:
            last = last.astimezone(timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        age_sec = max(0.0, (now - last).total_seconds())

        if age_sec <= float(max_age_seconds) and self._last_skew_bps >= float(max_bps):
            return (
                False,
                f"recent_skew={self._last_skew_bps:.2f}bps age={int(age_sec)}s",
            )
        return True, "ok"

    def get_status(self) -> dict:
        """Return data pipeline health snapshot."""
        with self._candles_lock:
            candles = (
                None
                if self.candles is None
                else self._normalize_index(self.candles.copy())
            )

        candle_count = 0 if candles is None else len(candles)
        analysis_count = candle_count
        if candles is not None and len(candles) >= 2:
            delta = self._timeframe_delta()
            last_ts = pd.Timestamp(candles.index[-1]).to_pydatetime()
            cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - pd.Timedelta(
                seconds=self.CANDLE_CLOSE_GRACE_SECONDS
            )
            if last_ts + delta.to_pytimedelta() > cutoff:
                analysis_count = len(candles) - 1

        return {
            "use_websocket": bool(self.config.use_websocket),
            "ws_running": bool(self._ws_running),
            "ws_recent": self.has_recent_ws_data(max_age_seconds=90),
            "last_ws_event": self._last_ws_event.isoformat()
            if self._last_ws_event
            else None,
            "candle_count": candle_count,
            "analysis_candle_count": analysis_count,
            "skew_events": int(self._skew_events),
            "last_skew_bps": float(self._last_skew_bps),
            "max_skew_bps": float(self._skew_max_bps),
            "last_skew_ts": self._last_skew_ts.isoformat()
            if self._last_skew_ts is not None
            else None,
            "raw_klines_ok": self._last_raw_klines_ok,
            "raw_klines_failures": int(self._raw_klines_failures),
            "market_context_enabled": bool(self.config.market_context_enabled),
            "market_context": self.get_market_context().as_dict(),
        }
