# -*- coding: utf-8 -*-
"""
Lightweight async HTTP metrics server for dashboard consumption.

Runs alongside the bot on a configurable port and serves:
  GET /metrics  → JSON snapshot of bot state
  GET /health   → Simple health check
"""

import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from .config import logger


class MetricsServer:
    """Async HTTP server that serves bot metrics as JSON.

    Uses raw asyncio.start_server (no external deps required).
    """

    DEFAULT_PORT = 8787

    def __init__(self, port: int = DEFAULT_PORT, metrics_path: Optional[Path] = None):
        self._port = port
        self._metrics_path = (
            metrics_path
            or Path(__file__).parent.parent.parent / "logs" / "runtime" / "metrics.json"
        )
        self._server = None
        self._start_time = datetime.now(timezone.utc)

    async def start(self):
        """Start the metrics server in background."""
        try:
            self._server = await asyncio.start_server(
                self._handle_request, "0.0.0.0", self._port
            )
            logger.info(f"Metrics server running on port {self._port}")
        except OSError as e:
            logger.warning(f"Metrics server failed to start: {e}")

    async def stop(self):
        """Stop the server gracefully."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("Metrics server stopped")

    async def _handle_request(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ):
        """Handle incoming HTTP request."""
        try:
            data = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            request_line = data.decode("utf-8", errors="ignore").split("\r\n")[0]

            # Parse path from "GET /path HTTP/1.1"
            parts = request_line.split(" ")
            path = parts[1] if len(parts) >= 2 else "/"

            if path == "/metrics":
                body = self._read_metrics()
                status = "200 OK"
            elif path == "/health":
                uptime = (datetime.now(timezone.utc) - self._start_time).total_seconds()
                body = json.dumps(
                    {
                        "status": "ok",
                        "uptime_seconds": int(uptime),
                    }
                )
                status = "200 OK"
            else:
                body = json.dumps(
                    {"error": "not found", "endpoints": ["/metrics", "/health"]}
                )
                status = "404 Not Found"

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
        except Exception as e:
            logger.debug(f"Metrics server request error: {e}")
        finally:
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
