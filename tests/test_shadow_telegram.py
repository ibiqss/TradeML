"""Telegram monitoring contract for paper/shadow runtimes.

These tests intentionally cover only the notification boundary.  A normal
local dry-run must stay quiet, while an explicitly opted-in research-paper
runtime may notify without ever enabling live orders.
"""

from live_trading.core.config import BotConfig
from live_trading.core.bot import LiveTradingBot
from live_trading.live_botv2 import telegram_enabled_for_runtime
from live_trading.core.telegram import TelegramNotifier


def test_normal_dry_run_keeps_telegram_disabled():
    config = BotConfig(dry_run=True)
    assert not telegram_enabled_for_runtime(config, "token", "chat")


def test_shadow_dry_run_allows_telegram_observation():
    config = BotConfig(dry_run=True)
    config.research_paper_enabled = True
    assert telegram_enabled_for_runtime(config, "token", "chat")


def test_live_runtime_allows_telegram_when_configured():
    config = BotConfig(dry_run=False)
    assert telegram_enabled_for_runtime(config, "token", "chat")


def test_missing_telegram_credentials_disable_monitoring():
    config = BotConfig(dry_run=True)
    config.research_paper_enabled = True
    assert not telegram_enabled_for_runtime(config, None, "chat")
    assert not telegram_enabled_for_runtime(config, "token", None)


class _FakeTelegram:
    def __init__(self):
        self.messages = []
        self.critical_messages = []

    def send(self, message):
        self.messages.append(message)

    def send_critical(self, message):
        self.critical_messages.append(message)


def test_shadow_lifecycle_events_are_notified_with_pnl_breakdown():
    config = BotConfig(dry_run=True)
    config.research_paper_enabled = True
    bot = LiveTradingBot("", "", config=config)
    telegram = _FakeTelegram()
    bot.telegram = telegram

    bot._notify_research_paper_event(
        "research_paper_exit",
        {
            "symbol": "ETH/USDT",
            "side": "SHORT",
            "component": "sideways_short::test",
            "exit_reason": "TP",
            "pnl_pct": 1.25,
            "pnl_usdt": 1.25,
            "net_return_bps": 118.0,
            "gross_return_bps": 150.0,
            "fee_bps_round_trip": 10.0,
            "slippage_bps_round_trip": 10.0,
            "execution_stress_bps": 12.0,
            "bars_held": 8,
            "duration_minutes": 480.0,
            "mfe_pct": 1.8,
            "mae_pct": -0.3,
        },
    )

    assert len(telegram.messages) == 1
    assert "SHADOW PAPER EXIT" in telegram.messages[0]
    assert "118.0 bps net" in telegram.messages[0]
    assert "1.250%" in telegram.messages[0]


def test_telegram_transport_errors_redact_bot_token():
    notifier = TelegramNotifier("secret-token", "chat")
    text = notifier._safe_error(
        "HTTPSConnectionPool: https://api.telegram.org/botsecret-token/sendMessage"
    )
    assert "secret-token" not in text
    assert "telegram-token-redacted" in text
