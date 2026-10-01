from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.risk_leverage_portfolio_pareto_lab import _block_bootstrap_closed_equity, _replay, _time_split


def _trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate_id": "A",
                "hypothesis": "x",
                "symbol": "BTC",
                "side": "LONG",
                "priority": 1,
                "entry_time": pd.Timestamp("2026-01-01T00:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-01T02:00:00Z"),
                "initial_stop_distance_bps": 100.0,
                "net_return_bps": 200.0,
            },
            {
                "candidate_id": "B",
                "hypothesis": "y",
                "symbol": "ETH",
                "side": "SHORT",
                "priority": 2,
                "entry_time": pd.Timestamp("2026-01-01T03:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-01T05:00:00Z"),
                "initial_stop_distance_bps": 100.0,
                "net_return_bps": -100.0,
            },
        ]
    )


def test_replay_compounds_and_treats_leverage_as_capacity():
    summary, ledger = _replay(_trades(), risk_pct=0.01, leverage=10.0, wallet_utilization=0.85, cost_buffer_pct=0.004, global_open_risk_cap_pct=0.03, symbol_lock=True)
    assert summary["accepted_trades"] == 2
    assert summary["skipped_trades"] == 0
    assert summary["final_equity_usd"] > 100.0
    assert summary["max_equity_at_risk_dd_pct"] >= summary["max_closed_equity_dd_pct"]
    assert len(ledger) == 2


def test_legacy_symbol_lock_blocks_overlapping_cross_sleeve_exposure():
    trades = _trades()
    duplicate = trades.iloc[[0]].copy()
    duplicate["candidate_id"] = "C"
    duplicate["priority"] = 3
    combined = pd.concat([trades, duplicate], ignore_index=True)
    summary, _ = _replay(combined, risk_pct=0.01, leverage=10.0, wallet_utilization=0.85, cost_buffer_pct=0.004, global_open_risk_cap_pct=0.03, symbol_lock=True)
    assert summary["accepted_trades"] == 2
    assert summary["skipped_trades"] == 1


def test_sleeve_symbol_lock_allows_different_mechanisms_on_same_coin():
    trades = _trades()
    duplicate = trades.iloc[[0]].copy()
    duplicate["candidate_id"] = "C"
    duplicate["priority"] = 3
    combined = pd.concat([trades, duplicate], ignore_index=True)
    summary, _ = _replay(
        combined,
        risk_pct=0.01,
        leverage=10.0,
        wallet_utilization=0.85,
        cost_buffer_pct=0.004,
        global_open_risk_cap_pct=0.05,
        symbol_lock=True,
        position_lock_scope="sleeve_symbol",
    )
    assert summary["accepted_trades"] == 3
    assert summary["sleeve_symbol_lock_skips"] == 0


def test_sleeve_symbol_lock_blocks_duplicate_from_same_mechanism():
    trades = _trades()
    duplicate = trades.iloc[[0]].copy()
    combined = pd.concat([trades, duplicate], ignore_index=True)
    summary, _ = _replay(
        combined,
        risk_pct=0.01,
        leverage=10.0,
        wallet_utilization=0.85,
        cost_buffer_pct=0.004,
        global_open_risk_cap_pct=0.05,
        symbol_lock=True,
        position_lock_scope="sleeve_symbol",
    )
    assert summary["accepted_trades"] == 2
    assert summary["sleeve_symbol_lock_skips"] == 1


def test_block_bootstrap_is_deterministic_and_reports_distribution():
    _, ledger = _replay(_trades(), risk_pct=0.01, leverage=10.0, wallet_utilization=0.85, cost_buffer_pct=0.004, global_open_risk_cap_pct=0.03, symbol_lock=True)
    first = _block_bootstrap_closed_equity(ledger, iterations=100, seed=7)
    second = _block_bootstrap_closed_equity(ledger, iterations=100, seed=7)
    assert first == second
    assert first["terminal_equity_p05_usd"] > 0.0


def test_stop_beyond_liquidation_buffer_is_rejected():
    trades = _trades().iloc[[0]].copy()
    trades["initial_stop_distance_bps"] = 2000.0
    summary, _ = _replay(trades, risk_pct=0.01, leverage=10.0, wallet_utilization=0.85, cost_buffer_pct=0.004, global_open_risk_cap_pct=0.03, symbol_lock=True)
    assert summary["accepted_trades"] == 0
    assert summary["skipped_by_reason"] == {"STOP_BEYOND_LEVERAGE_LIQUIDATION_BUFFER": 1}


def test_time_split_is_invariant_to_exit_extension():
    trades = pd.concat([_trades()] * 4, ignore_index=True)
    trades["entry_time"] = pd.date_range("2026-01-01", periods=len(trades), freq="1D", tz="UTC")
    trades["exit_time"] = trades["entry_time"] + pd.Timedelta(hours=2)
    base_train, base_holdout = _time_split(trades)
    extended = trades.copy()
    extended.loc[0, "exit_time"] = pd.Timestamp("2027-01-01T00:00:00Z")
    ext_train, ext_holdout = _time_split(extended)
    assert base_train["entry_time"].tolist() == ext_train["entry_time"].tolist()
    assert base_holdout["entry_time"].tolist() == ext_holdout["entry_time"].tolist()
