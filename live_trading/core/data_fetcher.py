# -*- coding: utf-8 -*-
"""
Data fetcher: OHLCV candle data from exchange with retry logic.
"""

from __future__ import annotations

import asyncio
import json
import hashlib
import math
import time
from pathlib import Path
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
from .market_context import (
    ClosedBarDepthAggregator,
    ClosedBarFlowAggregator,
    MarketContextEngine,
    MarketContextSnapshot,
)
from .symbols import normalize_binance_symbol, normalize_stream_symbol
from data.stream_archive import StreamArchiveWriter
from data.historical_loader import read_historical_table
from data.candle_clock import (
    HISTORICAL_AVAILABILITY_BASIS,
    validate_candle_clock,
)


class DataFetcher:
    """Fetch and manage candle data with exponential backoff retry."""

    MAX_RETRIES = 3
    BASE_DELAY = 1.0  # seconds
    MAX_KEEP_CANDLES = 4000
    CANDLE_CLOSE_GRACE_SECONDS = 2
    SKEW_ALERT_BPS = 3.0
    PRESERVABLE_OPTIONAL_CANDLE_COLUMNS = frozenset(
        {"taker_buy_volume", "quote_volume", "num_trades", "taker_buy_quote_volume"}
    )

    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
        self._candles_lock = Lock()
        self._closed_receipts = {}
        self._receipt_store = None
        if getattr(config, "declarative_shadow_bundle_path", ""):
            from data.candle_observation_store import CandleObservationStore
            directory = getattr(config, "research_closed_receipt_root", "")
            if not directory:
                raise ValueError("declarative runtime requires a durable closed receipt store")
            self._receipt_store = CandleObservationStore(directory, normalize_binance_symbol(config.symbol), config.timeframe)
            self._closed_receipts = self._receipt_store.latest()
        self._ws_task: Optional[asyncio.Task] = None
        self._ws_running = False
        self._last_ws_event: Optional[datetime] = None
        self._spot_ws_task: Optional[asyncio.Task] = None
        self._spot_ws_running = False
        self._last_spot_ws_event: Optional[datetime] = None
        self._skew_events = 0
        self._skew_max_bps = 0.0
        self._last_skew_bps = 0.0
        self._last_skew_ts: Optional[pd.Timestamp] = None
        self._last_raw_klines_ok: Optional[bool] = None
        self._raw_klines_failures: int = 0
        # OI is runtime context, not a mutable research artifact.  Keep a
        # bounded, separately persisted tail so a restart can warm the 5M
        # feature window before the first live refresh succeeds.
        self._open_interest = pd.DataFrame()
        self._last_open_interest_refresh: Optional[datetime] = None
        self._open_interest_failures: int = 0
        self._open_interest_last_error: Optional[str] = None
        self._open_interest_lock = Lock()
        self._load_runtime_open_interest()
        self.market_context = MarketContextEngine(self.config.symbol)
        # Research uses exact completed-hour spot/perp flow, not a stale daily
        # archive. These in-memory aggregators never expose an open bar.
        self.perp_flow = ClosedBarFlowAggregator(self.config.timeframe)
        self.spot_flow = ClosedBarFlowAggregator(self.config.timeframe)
        self.depth_flow = ClosedBarDepthAggregator(self.config.timeframe)
        self._stream_archive_failures = 0
        self._stream_archive_last_error: Optional[str] = None
        self._last_persisted_flow_bar: dict[str, pd.Timestamp] = {}
        self._last_persisted_depth_bar: Optional[pd.Timestamp] = None
        self.stream_archive = (
            StreamArchiveWriter(
                self.config.stream_archive_root,
                retention_days=int(getattr(self.config, "stream_archive_retention_days", 30)),
                retention_days_by_stream={
                    "forceOrder": int(
                        getattr(
                            self.config,
                            "stream_archive_force_order_retention_days",
                            400,
                        )
                    ),
                    "flow": int(
                        getattr(self.config, "stream_archive_flow_retention_days", 400)
                    ),
                    "candles": int(
                        getattr(self.config, "stream_archive_flow_retention_days", 400)
                    ),
                    "depth": int(
                        getattr(self.config, "stream_archive_flow_retention_days", 400)
                    ),
                },
            )
            if bool(getattr(self.config, "stream_archive_enabled", False))
            else None
        )
        self._load_archived_flow_bars()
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

    def _runtime_open_interest_path(self) -> Path:
        root = Path(
            getattr(
                self.config,
                "research_open_interest_runtime_root",
                "data/futures_context/runtime_tail",
            )
        )
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        root.mkdir(parents=True, exist_ok=True)
        symbol = normalize_binance_symbol(self.config.symbol)
        return root / f"{symbol}_open_interest_{str(self.config.timeframe).lower()}.parquet"

    def _load_runtime_open_interest(self) -> None:
        """Load only the runtime OI tail; never overwrite research archives."""
        try:
            path = self._runtime_open_interest_path()
            if not path.exists() and str(self.config.timeframe).lower() != "5m":
                # The server OI timer persists one high-resolution 5M tail;
                # an hourly worker may warm from that same public context
                # until its own profile-specific refresh succeeds.
                fallback = path.with_name(path.name.replace(f"_{str(self.config.timeframe).lower()}.parquet", "_5m.parquet"))
                if fallback.exists():
                    path = fallback
            if not path.exists():
                return
            frame = pd.read_parquet(path)
            if "timestamp" in frame.columns:
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
                frame = frame.dropna(subset=["timestamp"]).set_index("timestamp")
            frame.index = pd.to_datetime(frame.index, errors="coerce")
            frame = frame[~frame.index.isna()].sort_index()
            if "sum_open_interest" not in frame.columns and "sum_open_interest_value" not in frame.columns:
                return
            with self._open_interest_lock:
                self._open_interest = frame.tail(1000)
        except Exception as exc:  # stale/missing remains a safe block
            logger.warning("Runtime OI tail load skipped for %s: %s", self.config.symbol, exc)

    def _save_runtime_open_interest(self) -> None:
        """Atomically persist the bounded runtime OI tail."""
        path = self._runtime_open_interest_path()
        tmp = path.with_suffix(path.suffix + ".tmp")
        with self._open_interest_lock:
            frame = self._open_interest.tail(1000).copy()
        if frame.empty:
            return
        try:
            frame.reset_index().to_parquet(tmp, index=False)
            tmp.replace(path)
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            self._open_interest_last_error = f"persist:{exc}"
            logger.warning("Runtime OI tail persist failed for %s: %s", self.config.symbol, exc)

    async def refresh_open_interest(self, *, force: bool = False) -> pd.DataFrame:
        """Refresh recent Binance Futures OI for the current symbol.

        The public ``openInterestHist`` endpoint is intentionally used through
        ccxt's generated raw method so the same exchange session/proxy as the
        candle stream is used.  A failed refresh never fabricates readiness;
        the last tail remains available but its age is exposed in ``get_status``
        and the strategy will block once it exceeds the configured tolerance.
        """
        if not bool(getattr(self.config, "research_open_interest_refresh_enabled", True)):
            return self.get_research_open_interest_context()
        now = datetime.now(timezone.utc)
        interval = max(15, int(getattr(self.config, "research_open_interest_refresh_seconds", 60)))
        if (
            not force
            and self._last_open_interest_refresh is not None
            and (now - self._last_open_interest_refresh).total_seconds() < interval
        ):
            return self.get_research_open_interest_context()

        # ccxt names this route ``fapiDataGetOpenInterestHist`` on current
        # binanceusdm builds; older builds exposed the longer public alias.
        method = getattr(self.exchange, "fapiDataGetOpenInterestHist", None)
        if method is None:
            method = getattr(self.exchange, "fapiPublicGetFuturesDataOpenInterestHist", None)
        if method is None:
            self._open_interest_failures += 1
            self._open_interest_last_error = "exchange_missing_open_interest_hist_method"
            logger.warning("OI refresh unavailable for %s: exchange method is missing", self.config.symbol)
            return self.get_research_open_interest_context()

        params = {
            "symbol": normalize_binance_symbol(self.config.symbol),
            "period": str(
                getattr(self.config, "research_open_interest_period", "")
                or self.config.timeframe
            ).lower(),
            "limit": min(500, max(50, int(getattr(self.config, "research_open_interest_limit", 500)))),
        }
        try:
            payload = await method(params)
            if not isinstance(payload, list):
                raise RuntimeError(f"unexpected OI response type: {type(payload).__name__}")
            rows = []
            for item in payload:
                if not isinstance(item, dict) or "timestamp" not in item:
                    continue
                row = dict(item)
                row["timestamp"] = pd.to_datetime(row["timestamp"], unit="ms", utc=True).tz_localize(None)
                if "sumOpenInterest" in row:
                    row["sum_open_interest"] = pd.to_numeric(row.pop("sumOpenInterest"), errors="coerce")
                if "sumOpenInterestValue" in row:
                    row["sum_open_interest_value"] = pd.to_numeric(row.pop("sumOpenInterestValue"), errors="coerce")
                rows.append(row)
            incoming = pd.DataFrame(rows)
            if incoming.empty:
                raise RuntimeError("empty OI response")
            incoming = incoming.set_index("timestamp").sort_index()
            with self._open_interest_lock:
                merged = pd.concat([self._open_interest, incoming], axis=0, sort=False)
                self._open_interest = merged[~merged.index.duplicated(keep="last")].sort_index().tail(1000)
            self._last_open_interest_refresh = now
            self._open_interest_last_error = None
            await asyncio.to_thread(self._save_runtime_open_interest)
        except Exception as exc:
            self._open_interest_failures += 1
            self._open_interest_last_error = str(exc)
            logger.warning("OI refresh failed for %s: %s", self.config.symbol, exc)
        return self.get_research_open_interest_context()

    def get_research_open_interest_context(self) -> pd.DataFrame:
        with self._open_interest_lock:
            return self._open_interest.copy()

    @staticmethod
    def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        out = df.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out

    @staticmethod
    def _recompute_runtime_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Rebuild flow fields after merging REST and local candle schemas.

        Local canonical history carries derived columns while REST bootstrap
        rows generally carry only OHLCV/taker-buy fields.  A duplicate kept
        from REST can therefore leave a derived column present but null unless
        it is recomputed from the raw fields after the merge.
        """

        out = df.copy()
        required = {"volume", "taker_buy_volume"}
        if required.issubset(out.columns):
            volume = pd.to_numeric(out["volume"], errors="coerce")
            taker_buy = pd.to_numeric(out["taker_buy_volume"], errors="coerce")
            taker_sell = volume - taker_buy
            out["taker_sell_volume"] = taker_sell
            out["taker_buy_ratio"] = (
                taker_buy / volume.where(volume != 0)
            ).fillna(0.0)
            out["delta_volume"] = taker_buy - taker_sell
            out["delta_ratio"] = (
                out["delta_volume"] / volume.where(volume != 0)
            ).fillna(0.0)

        quote_required = {"quote_volume", "taker_buy_quote_volume"}
        if quote_required.issubset(out.columns):
            quote_volume = pd.to_numeric(out["quote_volume"], errors="coerce")
            taker_buy_quote = pd.to_numeric(
                out["taker_buy_quote_volume"], errors="coerce"
            )
            out["taker_sell_quote_volume"] = quote_volume - taker_buy_quote
        return out

    @staticmethod
    def _validate_incoming_candles(df: pd.DataFrame) -> pd.DataFrame:
        """Reject malformed exchange rows before they can replace cached data."""

        if df is None or df.empty:
            return df
        required = ["open", "high", "low", "close", "volume"]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"incoming candles missing required columns: {missing}")

        out = df.copy()
        timestamps = pd.to_datetime(out.index, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("incoming candles contain invalid timestamps")
        if not timestamps.is_monotonic_increasing:
            raise ValueError("incoming candle timestamps are not sorted")
        if not timestamps.is_unique:
            raise ValueError("incoming candle timestamps contain duplicates")
        out.index = timestamps
        for column in required:
            out[column] = pd.to_numeric(out[column], errors="coerce")

        optional_numeric = (
            "quote_volume",
            "num_trades",
            "taker_buy_volume",
            "taker_buy_quote_volume",
        )
        for column in optional_numeric:
            if column not in out.columns:
                continue
            values = pd.to_numeric(out[column], errors="coerce")
            if not np.isfinite(values.astype(float).to_numpy()).all():
                raise ValueError(f"incoming candles contain malformed {column}")
            out[column] = values
            if column in {"quote_volume", "num_trades", "taker_buy_volume", "taker_buy_quote_volume"} and (values < 0).any():
                raise ValueError(f"incoming candles contain invalid {column}")
            if column == "num_trades" and (values % 1 != 0).any():
                raise ValueError("incoming candles contain invalid num_trades")

        numeric = out[required].to_numpy(dtype=float)
        prices = out[["open", "high", "low", "close"]]
        invalid = (
            not np.isfinite(numeric).all()
            or (prices <= 0).any().any()
            or (out["volume"] < 0).any()
            or (
                out["high"]
                < prices[["open", "close", "low"]].max(axis=1)
            ).any()
            or (
                out["low"]
                > prices[["open", "close", "high"]].min(axis=1)
            ).any()
        )
        if invalid:
            raise ValueError("incoming candles contain invalid OHLCV values")
        if "taker_buy_volume" in out and (out["taker_buy_volume"] > out["volume"]).any():
            raise ValueError("incoming candles contain invalid taker_buy_volume")
        if (
            {"quote_volume", "taker_buy_quote_volume"}.issubset(out.columns)
            and (out["taker_buy_quote_volume"] > out["quote_volume"]).any()
        ):
            raise ValueError("incoming candles contain invalid taker_buy_quote_volume")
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

        Supports 6-column ccxt OHLCV and Binance raw klines. Raw fields are
        copied only when their canonical positions are present.
        """
        if not ohlcv:
            return pd.DataFrame()

        n_cols = len(ohlcv[0])
        raw = pd.DataFrame(ohlcv)
        if n_cols == 6:  # Standard ccxt OHLCV; no raw flow fields are available.
            df = raw.copy()
            df.columns = ["timestamp", "open", "high", "low", "close", "volume"]
        elif n_cols >= 8:  # Binance raw kline fields begin after close time.
            df = raw.iloc[:, :6].copy()
            df.columns = ["timestamp", "open", "high", "low", "close", "volume"]
            for position, column in (
                (7, "quote_volume"),
                (8, "num_trades"),
                (9, "taker_buy_volume"),
                (10, "taker_buy_quote_volume"),
            ):
                if n_cols > position:
                    df[column] = raw.iloc[:, position]
        else:
            raise ValueError(f"unsupported kline row width: {n_cols}")

        for col in df.columns.difference(["timestamp"]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["timestamp"] = pd.to_datetime(
            pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms"
        )
        df = df.set_index("timestamp")
        return df

    def _merge_candles(self, incoming: pd.DataFrame, *, closed_confirmed: bool | None = None) -> pd.DataFrame:
        incoming = self._validate_incoming_candles(incoming)
        with self._candles_lock:
            if not hasattr(self, "_closed_receipts"):
                # Legacy/restored objects have no receipt history. Start
                # recording only genuinely received rows, never cached ones.
                self._closed_receipts = {}
            received = pd.Timestamp(datetime.now(timezone.utc))
            duration = self._timeframe_delta()
            received_batch = []
            for stamp, row in incoming.iterrows():
                opened = pd.Timestamp(stamp)
                opened = opened.tz_localize("UTC") if opened.tzinfo is None else opened.tz_convert("UTC")
                if opened + duration > received or closed_confirmed is False:
                    continue  # Partial candles have no closed-data receipt.
                values = [float(row[key]) for key in ("open", "high", "low", "close", "volume")]
                digest = hashlib.sha256(json.dumps(values, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
                key = opened.isoformat()
                previous = self._closed_receipts.get(key)
                store = getattr(self, "_receipt_store", None)
                if store is not None:
                    received_batch.append((opened, values, received))
                elif previous is None or previous["source_hash"] != digest:
                    self._closed_receipts[key] = dict(bar_open=key, available_at=received.isoformat(), source_hash=digest,
                        revision=0 if previous is None else previous["revision"] + 1)
            if received_batch:
                for record in self._receipt_store.observe_many(received_batch, duration):
                    self._closed_receipts[record["bar_open"]] = record
            if self.candles is None or self.candles.empty:
                merged = self._normalize_index(incoming)
            else:
                self._record_overlap_skew(self.candles, incoming)
                incoming = incoming.copy()
                # Preserve only explicitly supported optional raw fields when
                # REST/WS omits them.  Required OHLCV fields are never filled
                # from cache: a malformed refresh must fail closed instead of
                # silently mixing stale and new candle values.
                overlap = self.candles.index.intersection(incoming.index)
                for column in self.PRESERVABLE_OPTIONAL_CANDLE_COLUMNS:
                    if column not in self.candles.columns:
                        continue
                    if column not in incoming.columns:
                        incoming[column] = np.nan
                    if len(overlap) == 0:
                        continue
                    previous = self.candles.loc[overlap, column]
                    current = incoming.loc[overlap, column]
                    fill_mask = current.isna() & previous.notna()
                    if fill_mask.any():
                        incoming.loc[overlap[fill_mask], column] = previous.loc[
                            overlap[fill_mask]
                        ].to_numpy()
                merged = pd.concat([self.candles, incoming])
                merged = self._normalize_index(merged)

            merged = self._recompute_runtime_derived_columns(merged)
            if len(merged) > self.MAX_KEEP_CANDLES:
                merged = merged.iloc[-self.MAX_KEEP_CANDLES :]

            self.candles = merged
            retained = {pd.Timestamp(stamp).tz_localize("UTC").isoformat() if pd.Timestamp(stamp).tzinfo is None
                        else pd.Timestamp(stamp).tz_convert("UTC").isoformat() for stamp in merged.index}
            self._closed_receipts = {key: value for key, value in self._closed_receipts.items() if key in retained}
            return self.candles

    def get_analysis_candles(
        self,
        min_bars: int = 120,
        closed_only: bool = True,
        *,
        decision_at: datetime | pd.Timestamp | str | None = None,
    ) -> Optional[pd.DataFrame]:
        """Return a stable OHLCV frame for signal/feature generation.

        Candle timestamps are validated as supplied.  Historical/generic data
        has assumed close-time availability; exchange receipt time is unknown.
        """
        with self._candles_lock:
            if self.candles is None or self.candles.empty:
                return None
            df = self.candles.copy()

        raw_decision_at = datetime.now(timezone.utc) if decision_at is None else decision_at
        try:
            decision = pd.Timestamp(raw_decision_at)
            if pd.isna(decision) or decision.tzinfo is None:
                raise ValueError("decision_at must be timezone-aware")
            decision = decision.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError) as exc:
            logger.error(
                "Analysis candles rejected: decision_at must be a valid timezone-aware timestamp (%s)",
                exc,
            )
            return None

        timeframe = str(self.config.timeframe)
        try:
            clock = validate_candle_clock(
                df,
                timeframe,
                timestamp_column=None,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            logger.error("Analysis candles rejected by candle clock: %s", exc)
            return None

        if (clock.bar_open_utc > decision).any():
            logger.error("Analysis candles rejected: a candle opens after decision_at")
            return None

        if closed_only:
            # Apply close grace to every row, not only the last cached row.
            # Otherwise receipt of the next in-progress candle could make the
            # just-closed candle appear ready earlier than the same history
            # without that next row.
            grace = pd.Timedelta(self.CANDLE_CLOSE_GRACE_SECONDS, unit="s")
            ready_cutoff = decision - grace
            ready_count = int((clock.bar_close_utc <= ready_cutoff).sum())
            df = df.iloc[:ready_count]

            duration = clock.bar_close_utc[0] - clock.bar_open_utc[0]
            completed_intervals = int((ready_cutoff - clock.bar_open_utc[0]) // duration)
            if completed_intervals <= 0:
                logger.error(
                    "Analysis candles are not ready: no candle has closed by decision_at %s",
                    decision.isoformat(),
                )
                return None

            expected_latest_open = (
                clock.bar_open_utc[0] + duration * (completed_intervals - 1)
            )
            if df.empty:
                latest_open = None
            else:
                try:
                    closed_clock = validate_candle_clock(
                        df,
                        timeframe,
                        timestamp_column=None,
                        decision_at=decision,
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    logger.error("Analysis candles rejected by candle clock: %s", exc)
                    return None
                latest_open = closed_clock.bar_open_utc[-1]

            # During the close-grace window the previous bar is no longer a
            # fresh decision input, even though the new bar is not ready yet.
            previous_bar_stale = (
                not df.empty
                and decision - closed_clock.bar_close_utc[-1] >= duration
            )
            if latest_open != expected_latest_open or previous_bar_stale:
                latest_label = (
                    "none" if latest_open is None else latest_open.isoformat()
                )
                logger.error(
                    "Analysis candles are stale: expected latest closed candle at %s, got %s",
                    expected_latest_open.isoformat(),
                    latest_label,
                )
                return None

        if len(df) < int(min_bars):
            return None
        required = ["open", "high", "low", "close", "volume"]
        if any(column not in df.columns for column in required):
            logger.error("Analysis candles are missing required OHLCV columns")
            return None
        core = df[required].apply(pd.to_numeric, errors="coerce")
        prices = core[["open", "high", "low", "close"]]
        valid = (
            np.isfinite(core.to_numpy()).all()
            and (prices > 0).all().all()
            and (core["volume"] >= 0).all()
            and (core["high"] >= prices[["open", "close", "low"]].max(axis=1)).all()
            and (core["low"] <= prices[["open", "close", "high"]].min(axis=1)).all()
        )
        if not bool(valid):
            logger.error("Analysis candles contain invalid or non-finite OHLCV values")
            return None

        # This fetcher has no per-candle local receipt timestamps.  Keep the
        # clock's historical assumption explicit and never infer receipt from
        # an exchange event/open timestamp.
        df.attrs["availability_basis"] = HISTORICAL_AVAILABILITY_BASIS
        df.attrs["observed_available_at"] = None
        # Versioned rule consumers may use actual local receipts. Do not
        # silently upgrade the legacy clock, fabricate history, or treat a
        # corrected candle as the original immutable observation.
        with self._candles_lock:
            receipts = getattr(self, "_closed_receipts", {})
            observations = tuple(receipts.get(
                pd.Timestamp(stamp).tz_localize("UTC").isoformat() if pd.Timestamp(stamp).tzinfo is None
                else pd.Timestamp(stamp).tz_convert("UTC").isoformat()) for stamp in df.index)
            observations = tuple(dict(row) if row is not None else None for row in observations)
        df.attrs["rule_receipt_records"] = observations
        return df

    def get_candle_df(
        self,
        min_bars: int = 1,
        closed_only: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Backward-compatible alias for stable closed-candle access."""
        return self.get_analysis_candles(min_bars=min_bars, closed_only=closed_only)

    def load_closed_candle_archive(self, *, since: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """Load durable closed candles written by the websocket archive.

        This is a recovery-only path for downtime longer than Binance's REST
        candle window.  It never replaces the live in-memory cache and returns
        only OHLCV rows whose timestamps are at or after ``since``.
        """

        if self.stream_archive is None:
            return pd.DataFrame()
        root = Path(self.config.stream_archive_root)
        # Keep the archive key identical to StreamArchiveWriter.  Binance's
        # wire symbol (SOLUSDT) is deliberately not used here because the
        # archive is also shared by spot/context streams that preserve the
        # human-readable symbol namespace.
        safe_symbol = str(self.config.symbol).replace("/", "_").replace(":", "_")
        archive_root = root / "candles" / safe_symbol / str(self.config.timeframe).lower()
        if not archive_root.exists():
            return pd.DataFrame()
        anchor = None
        if since is not None:
            anchor = pd.Timestamp(since)
            if anchor.tzinfo is None:
                anchor = anchor.tz_localize("UTC")
            else:
                anchor = anchor.tz_convert("UTC")
        rows: list[dict] = []
        for path in sorted(archive_root.glob("*.jsonl")):
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    record = json.loads(line)
                    payload = record.get("payload") or {}
                    stamp = pd.Timestamp(payload.get("candle_time"))
                    row = payload.get("row") or {}
                    if stamp.tzinfo is None:
                        stamp = stamp.tz_localize("UTC")
                    else:
                        stamp = stamp.tz_convert("UTC")
                    if anchor is not None and stamp < anchor:
                        continue
                    rows.append({"timestamp": stamp.tz_convert(None), **row})
                except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                    continue
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
        frame = frame.set_index("timestamp")
        for column in ("open", "high", "low", "close", "volume", "taker_buy_volume"):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame.dropna(subset=["open", "high", "low", "close", "volume"])

    def _flow_archive_root(self, market: str) -> Path:
        symbol = normalize_stream_symbol(self.config.symbol).upper()
        return (
            Path(self.config.stream_archive_root)
            / "flow"
            / str(market).lower()
            / symbol
            / str(self.config.timeframe).lower()
        )

    def _load_archived_flow_bars(self) -> None:
        """Warm restart-safe Spot/perp closed-flow context from compact bars."""

        if self.stream_archive is None:
            return
        for market, aggregator in (("perp", self.perp_flow), ("spot", self.spot_flow)):
            root = self._flow_archive_root(market)
            if not root.exists():
                continue
            rows: list[dict[str, object]] = []
            for path in sorted(root.glob("*.jsonl")):
                try:
                    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for line in lines:
                    try:
                        record = json.loads(line)
                        payload = record.get("payload") or {}
                        stamp = pd.Timestamp(payload.get("bar_timestamp"))
                        row = dict(payload.get("row") or {})
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                    row["timestamp"] = stamp
                    rows.append(row)
            if not rows:
                continue
            frame = pd.DataFrame(rows).drop_duplicates("timestamp", keep="last")
            frame = frame.set_index("timestamp").sort_index()
            aggregator.seed_completed_frame(frame)
            self._last_persisted_flow_bar[market] = pd.Timestamp(frame.index.max())

    def _archive_stream(
        self,
        stream_name: str,
        payload: dict[str, object],
        *,
        durable: bool = False,
    ) -> None:
        if self.stream_archive is None:
            return
        try:
            self.stream_archive.append(stream_name, payload, durable=durable)
        except Exception as exc:
            self._stream_archive_failures += 1
            self._stream_archive_last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Stream archive append failed for %s: %s", stream_name, exc)

    def _persist_completed_flow_bars(self, candle_time: pd.Timestamp) -> None:
        if self.stream_archive is None:
            return
        cutoff = pd.Timestamp(candle_time) + self._timeframe_delta()
        symbol = normalize_stream_symbol(self.config.symbol).upper()
        for market, aggregator in (("perp", self.perp_flow), ("spot", self.spot_flow)):
            frame = aggregator.completed_frame(as_of=cutoff)
            if frame.empty:
                continue
            last = self._last_persisted_flow_bar.get(market)
            pending = frame if last is None else frame.loc[frame.index > last]
            for timestamp, values in pending.iterrows():
                row = {
                    column: float(value)
                    for column, value in values.items()
                    if pd.notna(value) and np.isfinite(float(value))
                }
                try:
                    self.stream_archive.append_flow_bar(
                        market=market,
                        symbol=symbol,
                        timeframe=self.config.timeframe,
                        bar_timestamp=pd.Timestamp(timestamp).isoformat(),
                        row=row,
                    )
                except Exception as exc:
                    self._stream_archive_failures += 1
                    self._stream_archive_last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("Closed flow archive append failed for %s: %s", market, exc)
                    break
                self._last_persisted_flow_bar[market] = pd.Timestamp(timestamp)

    def _persist_completed_depth_bars(self, candle_time: pd.Timestamp) -> None:
        if self.stream_archive is None:
            return
        cutoff = pd.Timestamp(candle_time) + self._timeframe_delta()
        frame = self.depth_flow.completed_frame(as_of=cutoff)
        if frame.empty:
            return
        pending = (
            frame
            if self._last_persisted_depth_bar is None
            else frame.loc[frame.index > self._last_persisted_depth_bar]
        )
        symbol = normalize_stream_symbol(self.config.symbol).upper()
        for timestamp, values in pending.iterrows():
            row = {
                column: float(value)
                for column, value in values.items()
                if pd.notna(value) and np.isfinite(float(value))
            }
            try:
                self.stream_archive.append_depth_bar(
                    symbol=symbol,
                    timeframe=self.config.timeframe,
                    bar_timestamp=pd.Timestamp(timestamp).isoformat(),
                    row=row,
                )
            except Exception as exc:
                self._stream_archive_failures += 1
                self._stream_archive_last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Closed depth archive append failed: %s", exc)
                break
            self._last_persisted_depth_bar = pd.Timestamp(timestamp)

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
        initial_bootstrap = since is None and (self.candles is None or self.candles.empty)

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
                merged = self._merge_candles(df)
                if initial_bootstrap:
                    merged = self._merge_local_historical_tail(merged, binance_symbol)
                return merged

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
                    merged = self._merge_candles(df)
                    if initial_bootstrap:
                        merged = self._merge_local_historical_tail(merged, binance_symbol)
                    return merged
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

    def _merge_local_historical_tail(
        self, current: pd.DataFrame, binance_symbol: str
    ) -> pd.DataFrame:
        """Add the canonical local OHLCV tail to the first REST bootstrap.

        Binance limits one kline request to 1500 rows.  A restart checkpoint
        can therefore fall just outside the REST window (especially on 5M).
        The local historical parquet is the same canonical OHLCV source used
        by research; merge it only at initial bootstrap and keep REST rows as
        the newer authority on overlapping timestamps.
        """

        root = Path(getattr(self.config, "historical_data_root", "data/historical"))
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        path = root / f"{binance_symbol}_{str(self.config.timeframe).lower()}.parquet"
        if not path.exists():
            return current
        try:
            historical = read_historical_table(
                path,
                timeframe=self.config.timeframe,
                strict=True,
            )
            if "timestamp" in historical.columns:
                historical = historical.set_index("timestamp").sort_index()
            if historical.empty:
                return current
            historical = historical.tail(self.MAX_KEEP_CANDLES)
            # Merge historical first, then REST so the live refresh wins on
            # any overlap and the returned frame remains bounded/validated.
            with self._candles_lock:
                self.candles = None
            merged = self._merge_candles(historical)
            return self._merge_candles(current)
        except Exception as exc:
            logger.warning("Local historical bootstrap skipped for %s: %s", binance_symbol, exc)
            return current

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
        market_context_enabled = bool(getattr(self.config, "market_context_enabled", False))
        research_flow_enabled = (
            bool(getattr(self.config, "research_paper_enabled", False))
            and self._timeframe_delta() in {pd.Timedelta(hours=1), pd.Timedelta(minutes=5)}
        )
        # Binance USD-M currently serves the futures trade stream reliably as
        # ``@trade`` in this runtime.  The documented ``@aggTrade`` channel
        # can connect but deliver no events, which leaves the closed-bar perp
        # flow gate permanently empty.  A trade payload has the same causal
        # price/quantity/maker/timestamp fields consumed by the aggregator.
        # The frozen ranker uses quote thresholds per aggregate trade. Raw
        # trade events are not interchangeable: splitting one taker aggregate
        # changes the 10k/50k buckets and therefore the mechanism.
        exact_reference = str(getattr(self.config,"ml_shadow_strategy","")) == "three_reference_shadow"
        perp_flow_stream = f"{symbol}@aggTrade" if exact_reference else f"{symbol}@trade"
        if market_context_enabled:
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
                    perp_flow_stream,
                    f"{symbol}@forceOrder",
                    f"{symbol}@depth{depth_levels}@{interval}ms",
                ]
            )
        elif research_flow_enabled:
            streams.append(perp_flow_stream)
        return streams

    def _build_spot_flow_ws_url(self) -> str:
        """Return the Binance Spot aggTrade stream for research-only flow parity."""
        symbol = normalize_stream_symbol(self.config.symbol)
        return f"wss://stream.binance.com:9443/ws/{symbol}@aggTrade"

    def _build_ws_url(self) -> str:
        if str(getattr(self.config,"ml_shadow_strategy","")) == "three_reference_shadow":
            symbol=normalize_stream_symbol(self.config.symbol)
            # Market and public channels have distinct routing domains.
            # Bid/ask is consumed by the common collector's public socket.
            streams=[self._build_stream_name(),f"{symbol}@aggTrade",f"{symbol}@markPrice@1s"]
            return "wss://fstream.binance.com/market/stream?streams="+"/".join(streams)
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
        if (
            bool(getattr(self.config, "research_paper_enabled", False))
            and str(getattr(self.config,"ml_shadow_strategy","")) != "three_reference_shadow"
            and self._timeframe_delta() in {pd.Timedelta(hours=1), pd.Timedelta(minutes=5)}
            and (self._spot_ws_task is None or self._spot_ws_task.done())
        ):
            self._spot_ws_running = True
            self._spot_ws_task = asyncio.create_task(
                self._spot_ws_loop(),
                name="spot-aggtrade-ws",
            )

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
        self._spot_ws_running = False
        if self._spot_ws_task:
            self._spot_ws_task.cancel()
            try:
                await self._spot_ws_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            self._spot_ws_task = None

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

    async def _spot_ws_loop(self) -> None:
        """Maintain the Spot leg of the closed-bar spot/perp flow context."""
        if websockets is None:
            return
        backoff = 2
        ws_max_lifetime = 23 * 3600
        while self._spot_ws_running:
            ws_url = self._build_spot_flow_ws_url()
            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                    max_queue=256,
                ) as ws:
                    logger.info(f"Spot flow WebSocket connected: {ws_url}")
                    backoff = 2
                    connect_time = time.time()
                    async for raw in ws:
                        if not self._spot_ws_running:
                            break
                        self._handle_spot_ws_message(raw)
                        if time.time() - connect_time > ws_max_lifetime:
                            logger.info("Spot flow WS approaching 24h limit, reconnecting...")
                            break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(
                    f"Spot flow WebSocket disconnected: {exc}. Reconnect in {backoff}s"
                )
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

        if str(getattr(self.config,"ml_shadow_strategy","")) == "three_reference_shadow":
            if event_type=="trade":
                raise RuntimeError("reference flow requires aggTrade, not raw trade")
            if event_type=="aggTrade" and type(data.get("a")) is not int:
                raise RuntimeError("reference aggregate sequence ID missing")
            if event_type=="markPriceUpdate":
                # T is next funding time in this event, not quote event time.
                self._reference_mark=dict(price=float(data["p"]),event_time=int(data["E"]),
                                          received_at=datetime.now(timezone.utc).isoformat())
                return

        if event_type in {"aggTrade", "trade"} or stream_name.endswith(("@aggTrade", "@trade")):
            self.market_context.handle_agg_trade(data)
            self.perp_flow.handle_agg_trade(data)
            if bool(getattr(self.config, "stream_archive_raw_trade_enabled", False)):
                self._archive_stream("aggTrade", data)
            self._last_ws_event = datetime.now(timezone.utc)
            return

        if event_type == "forceOrder" or stream_name.endswith("@forceOrder"):
            # Sparse liquidation snapshots cannot be reconstructed later.
            # fsync each record and expose a deterministic event_id so the
            # 1H/5M workers can be deduplicated downstream.
            # A standalone all-market collector also writes this stream on the
            # server.  Idempotent append prevents worker/collector duplicates.
            if self.stream_archive is not None:
                try:
                    self.stream_archive.append_unique("forceOrder", data, durable=True)
                except Exception as exc:
                    self._stream_archive_failures += 1
                    self._stream_archive_last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("Force-order archive append failed: %s", exc)
            self._last_ws_event = datetime.now(timezone.utc)
            return

        if (
            event_type == "depthUpdate"
            or "@depth" in stream_name
            or "bids" in data
            or "asks" in data
        ):
            self.market_context.handle_depth(data)
            self.depth_flow.handle_depth(data)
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
            if "q" in kline:
                row["quote_volume"] = float(kline["q"])
            if "n" in kline:
                trade_count = float(kline["n"])
                if not math.isfinite(trade_count) or not trade_count.is_integer():
                    raise ValueError("invalid kline trade count")
                row["num_trades"] = int(trade_count)
            if "V" in kline:
                row["taker_buy_volume"] = float(kline["V"])
            if "Q" in kline:
                row["taker_buy_quote_volume"] = float(kline["Q"])
        except Exception:
            return

        new_row = pd.DataFrame([row], index=[ts])
        self._merge_candles(new_row, closed_confirmed=kline.get("x") is True)

        self._last_ws_event = datetime.now(timezone.utc)

        # If candle is closed, signal the main loop to process immediately
        is_closed = kline.get("x", False) is True
        if is_closed and self.stream_archive is not None:
            try:
                self.stream_archive.append_closed_candle(
                    symbol=self.config.symbol,
                    timeframe=self.config.timeframe,
                    candle_time=ts,
                    row={key: float(value) for key, value in row.items()},
                )
            except Exception as exc:
                # Archive failure is surfaced in runtime health by the data
                # status, but does not corrupt the in-memory closed candle.
                logger.warning("Closed-candle archive append failed: %s", exc)
                self._stream_archive_failures += 1
                self._stream_archive_last_error = f"{type(exc).__name__}: {exc}"
            self._persist_completed_flow_bars(ts)
            self._persist_completed_depth_bars(ts)
        if is_closed and self._candle_closed_event is not None:
            self._candle_closed_event.set()

    def _handle_spot_ws_message(self, raw: str) -> None:
        """Feed only valid Binance Spot aggTrades into the closed-bar store."""
        try:
            payload = json.loads(raw)
        except Exception:
            return
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            return
        if str(data.get("e", "")) != "aggTrade":
            return
        self.spot_flow.handle_agg_trade(data)
        self._last_spot_ws_event = datetime.now(timezone.utc)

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
            price = float(candles["close"].iloc[-1])
            if not math.isfinite(price) or price <= 0:
                raise RuntimeError("latest candle close is invalid")
            return price

    def get_market_context(self) -> MarketContextSnapshot:
        """Return latest aggTrade/depth-derived market context."""
        return self.market_context.snapshot()

    def get_research_flow_context(self) -> dict[str, pd.DataFrame]:
        """Return causal, completed-bar Spot and USD-M flow rows for enrichment."""
        frames = {
            "perp": self.perp_flow.completed_frame(),
            "spot": self.spot_flow.completed_frame(),
        }
        # Closed interval does not imply gap-free collection. Keep sequence
        # evidence visible without blessing incomplete warmup as reference-ready.
        for name,collector in (("perp",self.perp_flow),("spot",self.spot_flow)):
            frames[name].attrs["reference_source_status"]=collector.reference_source_status()
        return frames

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

        try:
            last = pd.Timestamp(self._last_skew_ts).to_pydatetime()
            max_bps = float(max_bps)
            max_age_seconds = float(max_age_seconds)
            last_skew_bps = float(self._last_skew_bps)
        except (TypeError, ValueError, OverflowError):
            return False, "invalid_skew_state"
        if (
            pd.isna(last)
            or not math.isfinite(max_bps)
            or not math.isfinite(max_age_seconds)
            or not math.isfinite(last_skew_bps)
            or max_bps <= 0
            or max_age_seconds < 0
        ):
            return False, "invalid_skew_state"
        if last.tzinfo is not None:
            last = last.astimezone(timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        age_sec = max(0.0, (now - last).total_seconds())

        if age_sec <= max_age_seconds and last_skew_bps >= max_bps:
            return (
                False,
                f"recent_skew={last_skew_bps:.2f}bps age={int(age_sec)}s",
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

        oi_latest = None
        oi_age_seconds = None
        oi_rows = 0
        with self._open_interest_lock:
            oi = self._open_interest
            oi_rows = int(len(oi))
            if not oi.empty:
                latest = pd.Timestamp(oi.index.max())
                if latest.tzinfo is not None:
                    latest = latest.tz_convert("UTC").tz_localize(None)
                now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
                oi_age_seconds = max(0.0, (now_naive - latest.to_pydatetime()).total_seconds())
                oi_latest = latest.isoformat()
        configured_oi_age = int(
            getattr(self.config, "research_open_interest_max_age_minutes", 20)
        )
        oi_max_age_minutes = (
            configured_oi_age
            if str(self.config.timeframe).lower().strip() == "5m"
            else max(60, configured_oi_age * 24)
        )
        oi_max_age = max(60, oi_max_age_minutes * 60)

        return {
            "research_paper_enabled": bool(
                getattr(self.config, "research_paper_enabled", False)
            ),
            "use_websocket": bool(self.config.use_websocket),
            "ws_running": bool(self._ws_running),
            "ws_recent": self.has_recent_ws_data(max_age_seconds=90),
            "last_ws_event": self._last_ws_event.isoformat()
            if self._last_ws_event
            else None,
            "spot_ws_running": bool(self._spot_ws_running),
            "spot_ws_recent": (
                self._last_spot_ws_event is not None
                and (datetime.now(timezone.utc) - self._last_spot_ws_event).total_seconds() <= 90
            ),
            "last_spot_ws_event": self._last_spot_ws_event.isoformat()
            if self._last_spot_ws_event
            else None,
            # Current candle close is the safest local mark available to the
            # paper ledger between closed-bar lifecycle events.
            "last_price": self.get_last_price(),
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
            "open_interest_rows": oi_rows,
            "open_interest_latest": oi_latest,
            "open_interest_age_seconds": oi_age_seconds,
            "open_interest_ready": (
                oi_age_seconds is not None and oi_age_seconds <= oi_max_age
            ),
            "open_interest_max_age_seconds": oi_max_age,
            "open_interest_refresh": {
                "last_attempt": self._last_open_interest_refresh.isoformat()
                if self._last_open_interest_refresh
                else None,
                "failures": int(self._open_interest_failures),
                "last_error": self._open_interest_last_error,
            },
            "market_context_enabled": bool(self.config.market_context_enabled),
            "market_context": self.get_market_context().as_dict(),
            "stream_archive": {
                "enabled": self.stream_archive is not None,
                "raw_trade_enabled": bool(
                    getattr(self.config, "stream_archive_raw_trade_enabled", False)
                ),
                "expected_streams": self._build_stream_names(),
                "failures": int(self._stream_archive_failures),
                "last_error": self._stream_archive_last_error,
                "writer": self.stream_archive.health() if self.stream_archive else None,
            },
            "research_flow": {
                "perp": self.perp_flow.status(),
                "spot": self.spot_flow.status(),
                "depth": self.depth_flow.status(),
            },
        }
