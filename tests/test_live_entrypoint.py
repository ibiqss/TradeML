# -*- coding: utf-8 -*-

import subprocess
import sys
import asyncio
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from live_trading.core.bot import LiveTradingBot
from live_trading.core.config import BotConfig


def test_live_entrypoint_help_imports_without_circular_dependency():
    result = subprocess.run(
        [sys.executable, str(ROOT / "live_trading" / "live_botv2.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Enable LIVE trading" in result.stdout


def test_live_entrypoint_rejects_unknown_flags_before_startup():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "live_trading" / "live_botv2.py"),
            "--live",
            "--enviroment",
            "testnet",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_bot_stop_closes_partially_initialized_exchange(tmp_path):
    class FakeExchange:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    bot = LiveTradingBot("", "", config=BotConfig())
    exchange = FakeExchange()
    bot.exchange = exchange
    bot.runtime_dir = tmp_path

    asyncio.run(bot.stop())

    assert exchange.closed is True
    assert bot.exchange is None
