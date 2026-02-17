# -*- coding: utf-8 -*-
"""Automatic ML strategy discovery and rule file updates."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import BotConfig, logger
from .data_fetcher import DataFetcher


class AutoStrategyBuilder:
    """Periodically rebuild strategy rules from latest market data."""

    def __init__(self, config: BotConfig, data_fetcher: DataFetcher):
        self.config = config
        self.data_fetcher = data_fetcher
        self._task: Optional[asyncio.Task] = None
        self._running = False

        self.last_run_at: Optional[datetime] = None
        self.last_success_at: Optional[datetime] = None
        self.last_error: Optional[str] = None
        self.last_rules_count: int = 0
        self.last_duration_sec: float = 0.0

    def _project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    def _rules_path(self) -> Path:
        configured = str(self.config.strategy_rules_path).strip()
        path = Path(configured)
        if path.is_absolute():
            return path
        return self._project_root() / path

    def _historical_csv_path(self) -> Path:
        symbol = self.config.symbol.replace("/", "")
        return self._project_root() / "data" / "historical" / f"{symbol}_15m.csv"

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        expected = ["open", "high", "low", "close", "volume"]
        if df is None or df.empty:
            return pd.DataFrame(columns=expected)

        out = df.copy()
        if "timestamp" in out.columns:
            out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
            out = out.set_index("timestamp")

        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[~out.index.isna()]

        for col in expected:
            if col not in out.columns:
                out[col] = 0.0
            out[col] = pd.to_numeric(out[col], errors="coerce")

        out = out[expected].dropna()
        return out

    def _build_training_frame(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []

        csv_path = self._historical_csv_path()
        if csv_path.exists():
            try:
                csv_df = pd.read_csv(csv_path)
                csv_df = self._normalize_ohlcv(csv_df)
                if not csv_df.empty:
                    frames.append(csv_df)
            except Exception as e:
                logger.warning(f"StrategyBuilder: failed to read CSV ({csv_path}): {e}")

        live_df = None
        try:
            live_df = self.data_fetcher.candles
            if live_df is not None:
                live_df = self._normalize_ohlcv(live_df)
        except Exception:
            live_df = None

        if live_df is not None and not live_df.empty:
            frames.append(live_df)

        if not frames:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        merged = pd.concat(frames)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        return merged

    def discover_once(self) -> bool:
        """Run one discovery cycle and atomically update strategy rules file."""
        self.last_run_at = datetime.now(timezone.utc)

        df = self._build_training_frame()
        min_bars = max(1000, int(self.config.discovery_min_bars))
        if len(df) < min_bars:
            self.last_error = f"insufficient_data:{len(df)}/{min_bars}"
            logger.info(
                f"StrategyBuilder skipped: insufficient data ({len(df)} bars, need {min_bars})"
            )
            return False

        try:
            from ml.strategy_discoverer import discover_strategy
        except Exception as e:
            self.last_error = f"import_error:{e}"
            logger.warning(f"StrategyBuilder import failed: {e}")
            return False

        t0 = time.perf_counter()
        try:
            result = discover_strategy(
                df,
                train_days=self.config.discovery_train_days,
                test_days=self.config.discovery_test_days,
                forward_bars=self.config.discovery_forward_bars,
                threshold_pct=self.config.discovery_threshold_pct,
                top_n_features=self.config.discovery_top_n_features,
                min_rules=self.config.discovery_min_rules,
            )
        except Exception as e:
            self.last_error = f"discover_error:{e}"
            logger.warning(f"StrategyBuilder discovery failed: {e}")
            return False

        if not isinstance(result, dict) or "error" in result:
            self.last_error = f"invalid_result:{result.get('error') if isinstance(result, dict) else 'unknown'}"
            logger.warning(f"StrategyBuilder invalid result: {self.last_error}")
            return False

        rules_path = self._rules_path()
        rules_path.parent.mkdir(parents=True, exist_ok=True)

        result["meta"] = {
            "auto_generated": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_bars": int(len(df)),
            "symbol": self.config.symbol,
            "mode": "auto_discovery",
        }

        tmp_path = rules_path.with_suffix(rules_path.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            tmp_path.replace(rules_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        self.last_success_at = datetime.now(timezone.utc)
        self.last_error = None
        self.last_duration_sec = round(float(time.perf_counter() - t0), 3)
        self.last_rules_count = len(result.get("long_rules", []))

        logger.info(
            f"StrategyBuilder updated {rules_path} | rules={self.last_rules_count} | "
            f"duration={self.last_duration_sec:.2f}s"
        )
        return True

    async def start(self) -> None:
        """Start periodic background discovery if enabled."""
        if not self.config.auto_strategy_discovery:
            return
        if self._task and not self._task.done():
            return

        self._running = True
        self._task = asyncio.create_task(self._loop(), name="auto-strategy-builder")
        logger.info("StrategyBuilder started")

    async def stop(self) -> None:
        """Stop background discovery task."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            self._task = None

    async def _loop(self) -> None:
        initial_delay = max(0, int(self.config.discovery_initial_delay_seconds))
        if initial_delay:
            await asyncio.sleep(initial_delay)

        while self._running:
            try:
                await asyncio.to_thread(self.discover_once)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.last_error = str(e)
                logger.warning(f"StrategyBuilder loop error: {e}")

            interval = max(300, int(self.config.discovery_interval_minutes) * 60)
            await asyncio.sleep(interval)

    def get_status(self) -> dict:
        """Return current builder status for metrics/observability."""
        return {
            "enabled": bool(self.config.auto_strategy_discovery),
            "running": bool(self._running),
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "last_success_at": self.last_success_at.isoformat()
            if self.last_success_at
            else None,
            "last_error": self.last_error,
            "last_rules_count": int(self.last_rules_count),
            "last_duration_sec": float(self.last_duration_sec),
        }
