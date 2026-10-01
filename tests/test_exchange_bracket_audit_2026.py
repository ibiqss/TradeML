import asyncio
import analysis.strategy_factory.exchange_bracket_audit_2026 as bracket_audit

from analysis.strategy_factory.exchange_bracket_audit_2026 import (
    build_audit_exchange,
    classify_bracket_exception,
    probe_futures_private_read,
    synchronize_audit_clock,
    fetch_audit,
    summarize_brackets,
)


def test_summarize_brackets_accepts_usable_binance_response():
    result = summarize_brackets(
        "BTC/USDT",
        [{"notionalFloor": 0, "notionalCap": 50_000, "maintMarginRatio": 0.004}],
    )

    assert result["symbol"] == "BTCUSDT"
    assert result["status"] == "PASS"
    assert result["usable_bracket_count"] == 1


def test_summarize_brackets_rejects_empty_or_unusable_response():
    assert summarize_brackets("ETH/USDT", []) ["status"] == "FAIL"
    assert summarize_brackets("ETH/USDT", [{"notionalCap": 10}])["status"] == "FAIL"


def test_bracket_exception_diagnostics_never_preserve_signed_request_text():
    diagnostic = classify_bracket_exception(
        RuntimeError("binance -2015 Invalid API-key, IP, or permissions for action")
    )

    assert diagnostic["diagnostic_category"] == "API_KEY_PERMISSION_OR_IP_WHITELIST"
    assert diagnostic["binance_error_code"] == "-2015"
    assert "Invalid API" not in str(diagnostic)


def test_bracket_exception_classifies_geo_restriction():
    diagnostic = classify_bracket_exception(RuntimeError("451 restricted location"))

    assert diagnostic["diagnostic_category"] == "BINANCE_GEO_OR_HOST_RESTRICTION"


def test_bracket_exception_classifies_binance_rate_limit_without_request_details():
    diagnostic = classify_bracket_exception(RuntimeError("binance -1003 Too many requests; IP banned until 123"))

    assert diagnostic["diagnostic_category"] == "FUTURES_RATE_LIMIT_OR_IP_BAN"
    assert diagnostic["binance_error_code"] == "-1003"


def test_bracket_audit_uses_the_live_binance_time_and_recvwindow_contract():
    captured = {}

    class FakeCcxt:
        @staticmethod
        def binance(config):
            captured.update(config)
            return "exchange"

    assert build_audit_exchange(FakeCcxt, "key", "secret") == "exchange"
    assert captured["enableRateLimit"] is True
    assert captured["timeout"] == 30_000
    assert captured["options"]["defaultType"] == "future"
    assert captured["options"]["defaultSubType"] == "linear"
    assert captured["options"]["adjustForTimeDifference"] is True
    assert captured["options"]["recvWindow"] == 60_000


def test_bracket_audit_loads_ccxt_time_difference_before_direct_private_request():
    calls = []

    class FakeExchange:
        async def load_time_difference(self):
            calls.append("time_difference")

    asyncio.run(synchronize_audit_clock(FakeExchange()))

    assert calls == ["time_difference"]


def test_bracket_audit_private_read_probe_discards_account_payload():
    class FakeExchange:
        async def fapiPrivateV2GetAccount(self, params):
            assert params == {}
            return {"assets": [{"walletBalance": "secret"}]}

    result = asyncio.run(probe_futures_private_read(FakeExchange()))

    assert result == {"status": "PASS", "reason": "usd_m_private_read_verified"}


def test_bracket_audit_reports_the_private_stage_that_failed(monkeypatch):
    class FakeExchange:
        async def load_time_difference(self):
            return None

        async def fapiPrivateV2GetAccount(self, _params):
            raise RuntimeError("private access rejected")

        async def close(self):
            return None

    class FakeCcxt:
        @staticmethod
        def binance(_config):
            return FakeExchange()

    monkeypatch.setenv("BINANCE_API_KEY", "key")
    monkeypatch.setenv("BINANCE_API_SECRET", "secret")
    monkeypatch.setattr(
        bracket_audit,
        "build_audit_exchange",
        lambda _ccxt, _key, _secret, **_kwargs: FakeCcxt.binance({}),
    )

    result = asyncio.run(fetch_audit())

    assert result["status"] == "BLOCKED_NETWORK_OR_API"
    assert result["audit_stage"] == "private_account_read"
