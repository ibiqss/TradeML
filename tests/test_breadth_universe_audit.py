import pandas as pd

from analysis.strategy_factory import breadth_universe_audit as audit
from data.historical_schema import OUTPUT_COLUMNS


def _frame(index):
    frame = pd.DataFrame({"timestamp": index})
    for col in OUTPUT_COLUMNS:
        if col != "timestamp":
            frame[col] = 1.0
    return frame[OUTPUT_COLUMNS]


def test_audit_builds_target_excluded_peer_sets(monkeypatch, tmp_path):
    index = pd.date_range("2024-01-01", periods=24 * 900, freq="h")

    def fake_resolve(symbol, data_dir, timeframe):
        path = tmp_path / f"{symbol}USDT_1h.parquet"
        path.write_bytes(symbol.encode("ascii"))
        return path

    monkeypatch.setattr(audit, "resolve_historical_path", fake_resolve)
    monkeypatch.setattr(
        audit,
        "load_historical_ohlcv",
        lambda symbol, data_dir, timeframe, index=False: _frame(
            pd.date_range("2024-01-01", periods=24 * 900, freq="h")
        ),
    )
    report = audit.build_report(tmp_path)
    assert report["audit_status"] == "PASS"
    assert "SOL" not in report["target_excluded_peers"]["SOL"]
    assert "BTC" not in report["target_excluded_peers"]["BTC"]
    assert "ETH" not in report["target_excluded_peers"]["ETH"]


def test_audit_removes_target_from_fixed_cohort(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "COHORT", ("BTC", "ETH"))
    monkeypatch.setattr(audit, "TARGETS", ("BTC",))
    monkeypatch.setattr(audit, "ALL_SYMBOLS", ("BTC", "ETH"))
    monkeypatch.setattr(
        audit,
        "resolve_historical_path",
        lambda symbol, data_dir, timeframe: tmp_path / f"{symbol}.parquet",
    )
    for symbol in ("BTC", "ETH"):
        (tmp_path / f"{symbol}.parquet").write_bytes(symbol.encode("ascii"))
    monkeypatch.setattr(
        audit,
        "load_historical_ohlcv",
        lambda symbol, data_dir, timeframe, index=False: _frame(
            pd.date_range("2024-01-01", periods=24 * 900, freq="h")
        ),
    )
    report = audit.build_report(tmp_path)
    assert report["audit_status"] == "PASS"
    assert report["target_excluded_peers"]["BTC"] == ["ETH"]
