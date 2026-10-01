# -*- coding: utf-8 -*-
"""Durable Binance USD-M forced-liquidation collector.

This is deliberately independent from the shadow strategy workers.  The
workers may restart, pause, or be replaced by a new release; this process
keeps the public ``!forceOrder@arr`` stream flowing into the persistent
``stream_archive/forceOrder`` store.  Binance publishes an observed snapshot,
not a complete liquidation tape, so the archive never interprets silence as
zero and records the source quality in downstream context builders.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:  # optional in unit tests; present in the runtime venv
    import websockets
except Exception:  # pragma: no cover - exercised on the server
    websockets = None

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.stream_archive import StreamArchiveWriter  # noqa: E402


LOGGER = logging.getLogger("tradebot.liquidation_collector")
DEFAULT_URL = "wss://fstream.binance.com/market/ws/!forceOrder@arr"


def normalize_symbol(value: str) -> str:
    symbol = str(value).upper().replace("/", "").replace(":USDT", "").replace("-", "")
    # CLI/config values are often base assets (``SOL``), while Binance's
    # USD-M force-order payloads carry the contract symbol (``SOLUSDT``).
    return symbol if symbol.endswith("USDT") else f"{symbol}USDT"


def iter_force_order_events(message: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield force-order payloads from raw or combined Binance messages."""

    data: Any = message.get("data", message)
    if isinstance(data, list):
        values = data
    else:
        values = [data]
    for value in values:
        if not isinstance(value, dict):
            continue
        if value.get("e") == "forceOrder" and isinstance(value.get("o"), dict):
            yield value


def event_symbol(payload: dict[str, Any]) -> str | None:
    order = payload.get("o")
    raw = order.get("s") if isinstance(order, dict) else payload.get("s")
    if raw is None:
        return None
    return normalize_symbol(str(raw))


def write_heartbeat(path: Path, *, status: str, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "liquidation_collector_heartbeat_v1",
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


class LiquidationCollector:
    def __init__(
        self,
        *,
        archive_root: str | Path,
        symbols: Iterable[str],
        heartbeat_path: str | Path | None = None,
        websocket_url: str = DEFAULT_URL,
        retention_days: int = 400,
    ) -> None:
        self.archive_root = Path(archive_root)
        self.symbols = {normalize_symbol(symbol) for symbol in symbols if str(symbol).strip()}
        if not self.symbols:
            raise ValueError("at least one symbol is required")
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else self.archive_root / "liquidation_collector_heartbeat.json"
        self.websocket_url = str(websocket_url)
        self.writer = StreamArchiveWriter(
            self.archive_root,
            retention_days=max(1, int(retention_days)),
            retention_days_by_stream={"forceOrder": max(1, int(retention_days))},
        )
        # Bind the asyncio primitive to the loop that actually runs the
        # collector (important on Python versions that bind Events eagerly).
        self.stop_event: asyncio.Event | None = None
        self.total_seen = 0
        self.total_archived = 0
        self.total_filtered = 0
        self.last_event_at: str | None = None
        self.last_error: str | None = None
        self.connected_at: str | None = None
        self._last_heartbeat_monotonic = 0.0
        self._last_heartbeat_status: str | None = None

    def request_stop(self, *_args: Any) -> None:
        if self.stop_event is not None:
            self.stop_event.set()

    def handle_message(self, message: dict[str, Any]) -> int:
        archived = 0
        for payload in iter_force_order_events(message):
            self.total_seen += 1
            symbol = event_symbol(payload)
            if symbol not in self.symbols:
                self.total_filtered += 1
                continue
            self.writer.append_unique("forceOrder", payload, durable=True)
            archived += 1
            self.total_archived += 1
            self.last_event_at = datetime.now(timezone.utc).isoformat()
        return archived

    def _heartbeat(self, status: str, *, force: bool = False, **extra: Any) -> None:
        now = time.monotonic()
        if (
            not force
            and status == self._last_heartbeat_status
            and now - self._last_heartbeat_monotonic < 10.0
        ):
            return
        self._last_heartbeat_monotonic = now
        self._last_heartbeat_status = status
        write_heartbeat(
            self.heartbeat_path,
            status=status,
            symbols=sorted(self.symbols),
            websocket_url=self.websocket_url,
            total_seen=self.total_seen,
            total_archived=self.total_archived,
            total_filtered=self.total_filtered,
            last_event_at=self.last_event_at,
            connected_at=self.connected_at,
            archive=self.writer.health(),
            last_error=self.last_error,
            **extra,
        )

    async def run(self) -> None:
        if websockets is None:
            raise RuntimeError("websockets package is required for liquidation collection")
        self.stop_event = asyncio.Event()
        backoff = 2
        self._heartbeat("starting", force=True)
        while not self.stop_event.is_set():
            try:
                LOGGER.info("Connecting to Binance liquidation stream: %s", self.websocket_url)
                async with websockets.connect(
                    self.websocket_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                    max_queue=2048,
                ) as websocket:
                    self.connected_at = datetime.now(timezone.utc).isoformat()
                    backoff = 2
                    self._heartbeat("running", force=True)
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(websocket.recv(), timeout=30)
                        except asyncio.TimeoutError:
                            self._heartbeat("running")
                            continue
                        try:
                            message = json.loads(raw)
                        except (TypeError, ValueError):
                            LOGGER.warning("Ignoring malformed liquidation websocket payload")
                            continue
                        if isinstance(message, dict):
                            self.handle_message(message)
                            self._heartbeat("running")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # reconnect without losing the archive
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._heartbeat("reconnecting", force=True)
                LOGGER.warning("Liquidation stream disconnected: %s; retry in %ss", exc, backoff)
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, 60)
        self._heartbeat("stopped", force=True)


def _parse_symbols(value: str) -> list[str]:
    return [normalize_symbol(item) for item in str(value).split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", default="data/stream_archive")
    parser.add_argument("--heartbeat-path", default=None)
    parser.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    parser.add_argument("--websocket-url", default=DEFAULT_URL)
    parser.add_argument("--retention-days", type=int, default=400)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    collector = LiquidationCollector(
        archive_root=args.archive_root,
        symbols=_parse_symbols(args.symbols),
        heartbeat_path=args.heartbeat_path,
        websocket_url=args.websocket_url,
        retention_days=args.retention_days,
    )
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, collector.request_stop)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        loop.run_until_complete(collector.run())
    finally:
        loop.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
