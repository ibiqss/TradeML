# -*- coding: utf-8 -*-
"""
Lightweight async HTTP metrics server for dashboard consumption.

Runs alongside the bot on a configurable port and serves:
  GET /metrics  → JSON snapshot of bot state
  GET /health   → Simple health check
  GET /events   → SSE stream of real-time metrics updates
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

from .config import logger


class MetricsServer:
    """Async HTTP server that serves bot metrics as JSON + SSE.

    Uses raw asyncio.start_server (no external deps required).
    """

    DEFAULT_PORT = 8787
    SSE_HEARTBEAT_SECONDS = 2

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        metrics_path: Optional[Path] = None,
        host: str = "127.0.0.1",
    ):
        self._port = port
        self._host = host or "127.0.0.1"
        self._metrics_path = (
            metrics_path
            or Path(__file__).parent.parent.parent / "logs" / "runtime" / "metrics.json"
        )
        self._server = None
        self._start_time = datetime.now(timezone.utc)

        # SSE subscribers: list of asyncio.Queue for each connected client
        self._sse_subscribers: List[asyncio.Queue] = []

    async def start(self):
        """Start the metrics server in background."""
        try:
            self._server = await asyncio.start_server(
                self._handle_request, self._host, self._port
            )
            logger.info(f"Metrics server running on {self._host}:{self._port}")
            return True
        except OSError as e:
            logger.warning(f"Metrics server failed to start: {e}")
            self._server = None
            return False

    async def stop(self):
        """Stop the server gracefully."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("Metrics server stopped")

    async def push_metrics(self, data: dict) -> None:
        """Push metrics to all SSE subscribers.

        Call this from the bot's main loop to push real-time updates.
        Dead subscribers are cleaned up automatically.
        """
        payload = f"data: {json.dumps(data)}\n\n"
        dead: List[asyncio.Queue] = []

        for queue in self._sse_subscribers:
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(queue)

        # Cleanup dead subscribers
        for q in dead:
            try:
                self._sse_subscribers.remove(q)
            except ValueError:
                pass

    async def _handle_request(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ):
        """Handle incoming HTTP request — routes to endpoints."""
        try:
            data = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            request_line = data.decode("utf-8", errors="ignore").split("\r\n")[0]

            # Parse path from "GET /path HTTP/1.1"
            parts = request_line.split(" ")
            path = parts[1] if len(parts) >= 2 else "/"

            if path == "/metrics":
                body = self._read_metrics()
                await self._send_json_response(writer, body, "200 OK")
            elif path == "/health":
                uptime = (datetime.now(timezone.utc) - self._start_time).total_seconds()
                body = json.dumps({"status": "ok", "uptime_seconds": int(uptime)})
                await self._send_json_response(writer, body, "200 OK")
            elif path == "/events":
                await self._handle_sse(writer)
                return  # SSE keeps connection open, no close here
            else:
                body = json.dumps({
                    "error": "not found",
                    "endpoints": ["/metrics", "/health", "/events"],
                })
                await self._send_json_response(writer, body, "404 Not Found")
        except Exception as e:
            logger.debug(f"Metrics server request error: {e}")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_json_response(
        self, writer: asyncio.StreamWriter, body: str, status: str
    ) -> None:
        """Send a standard JSON HTTP response."""
        response = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: application/json\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Content-Length: {len(body.encode())}\r\n"
            f"\r\n"
            f"{body}"
        )
        writer.write(response.encode())
        await writer.drain()

    async def _handle_sse(self, writer: asyncio.StreamWriter) -> None:
        """Handle SSE (Server-Sent Events) connection with heartbeat.

        Sends real-time metrics as they arrive via push_metrics().
        Sends heartbeat comments every SSE_HEARTBEAT_SECONDS to keep alive.
        """
        # Send SSE headers
        headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "\r\n"
        )
        writer.write(headers.encode())
        await writer.drain()

        # Create subscriber queue
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._sse_subscribers.append(queue)
        logger.info("SSE client connected")

        try:
            while True:
                try:
                    # Wait for data or heartbeat timeout
                    payload = await asyncio.wait_for(
                        queue.get(), timeout=self.SSE_HEARTBEAT_SECONDS
                    )
                    writer.write(payload.encode())
                    await writer.drain()
                except asyncio.TimeoutError:
                    # Send heartbeat comment to keep connection alive
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
        except (ConnectionResetError, BrokenPipeError, Exception):
            logger.info("SSE client disconnected")
        finally:
            try:
                self._sse_subscribers.remove(queue)
            except ValueError:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def _read_metrics(self) -> str:
        """Read metrics from JSON file."""
        try:
            if self._metrics_path.exists():
                return self._metrics_path.read_text(encoding="utf-8")
            return json.dumps({"error": "no metrics available yet"})
        except Exception as e:
            return json.dumps({"error": str(e)})
