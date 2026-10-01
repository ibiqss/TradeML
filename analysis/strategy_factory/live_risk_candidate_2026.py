# -*- coding: utf-8 -*-
"""Convert the frozen research sleeve into an honestly risk-sized paper candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.high_return_portfolio_gate_2026 import (  # noqa: E402
    calendar_summary,
    monte_carlo_drawdown,
)
from analysis.strategy_factory.high_return_sleeve_dedup_2026 import (  # noqa: E402
    summarize_overlay_ledger,
)
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


SOURCE_LEDGER = ROOT / "analysis" / "reports" / "high_return_portfolio_gate_2026_ledger.parquet"
SOURCE_CANDIDATE = "CANDIDATE_SINGLE_SLEEVE_01"
CANDIDATE_ID = "CANDIDATE_SINGLE_SLEEVE_01_LIVE_RISK_V1"
RISK_PER_TRADE = 0.005
WALLET_UTILIZATION = 0.85
LEVERAGE_CAP = {"BTC": 5.0, "ETH": 4.0}
ETH_CATASTROPHIC_STOP_PCT = 0.065
RISK_COST_BUFFER_PCT = 0.004  # 10 bps fee + 10 bps two-sided slippage + 20 bps stress.
BINANCE_MIN_NOTIONAL_USDT = 5.0
LIVE_EQUITY_SAFETY_MULTIPLIER = 1.20


def _normalize_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_localize(None)
        out = out.set_index("timestamp")
    else:
        out.index = pd.to_datetime(out.index, utc=True).tz_localize(None)
    return out.sort_index()


def _profit_factor(values: pd.Series) -> float | None:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    wins = float(clean[clean > 0].sum())
    losses = abs(float(clean[clean < 0].sum()))
    return wins / losses if losses > 0 else (None if wins == 0 else float("inf"))


def _max_drawdown(returns: pd.Series) -> float:
    clean = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float) / 100.0
    if not len(clean):
        return 0.0
    equity = np.cumprod(1.0 + clean)
    peak = np.maximum.accumulate(equity)
    return float(np.max((peak - equity) / peak) * 100.0)


def risk_size_trade(
    *,
    entry_price: float,
    exit_price: float,
    stop_price: float,
    leverage_cap: float,
    risk_per_trade: float = RISK_PER_TRADE,
    wallet_utilization: float = WALLET_UTILIZATION,
    net_return_decimal: float | None = None,
    risk_cost_buffer_pct: float = RISK_COST_BUFFER_PCT,
) -> dict[str, float]:
    stop_pct = max((float(entry_price) - float(stop_price)) / float(entry_price), 1e-9)
    risk_distance_pct = stop_pct + float(risk_cost_buffer_pct)
    notional_multiple = min(float(leverage_cap) * float(wallet_utilization), float(risk_per_trade) / risk_distance_pct)
    net_return = (
        float(net_return_decimal)
        if net_return_decimal is not None
        else float(exit_price) / float(entry_price) - 1.0
    )
    return {
        "stop_pct": float(stop_pct),
        "risk_distance_pct": float(risk_distance_pct),
        "risk_cost_buffer_pct": float(risk_cost_buffer_pct),
        "notional_multiple": float(notional_multiple),
        "risk_budget_pct": float(risk_per_trade * 100.0),
        "risk_sized_return_pct": float(net_return * notional_multiple * 100.0),
    }


def _eth_stop_exit(trade: pd.Series, eth: pd.DataFrame) -> tuple[pd.Timestamp, float, str, float, float | None]:
    entry_time = pd.Timestamp(trade["entry_time"])
    exit_time = pd.Timestamp(trade["exit_time"])
    entry_price = float(trade["entry_price"])
    raw_stop = entry_price * (1.0 - ETH_CATASTROPHIC_STOP_PCT)
    path = eth.loc[(eth.index >= entry_time) & (eth.index <= exit_time)]
    hits = path.index[pd.to_numeric(path["low"], errors="coerce") <= raw_stop]
    if len(hits):
        # The source ledger uses 5 bps entry/exit slippage and 30 bps total fee/stress.
        stop_exit = raw_stop * (1.0 - 0.0005)
        stressed_net = stop_exit / entry_price - 1.0 - 0.0030
        return pd.Timestamp(hits[0]), float(stop_exit), "CATASTROPHIC_SL", float(raw_stop), float(stressed_net)
    stressed_net = (float(trade["net_return_bps"]) - 20.0) / 10000.0
    return exit_time, float(trade["exit_price"]), str(trade["exit_reason"]), float(raw_stop), float(stressed_net)


def build_risk_sized_ledger(
    source: pd.DataFrame,
    *,
    btc: pd.DataFrame,
    eth: pd.DataFrame,
) -> pd.DataFrame:
    btc = _normalize_index(btc)
    eth = _normalize_index(eth)
    rows: list[dict[str, Any]] = []
    for _, trade in source.sort_values("entry_time").iterrows():
        symbol = str(trade["symbol"]).upper()
        signal_time = pd.Timestamp(trade["signal_time"])
        entry_price = float(trade["entry_price"])
        exit_time = pd.Timestamp(trade["exit_time"])
        exit_price = float(trade["exit_price"])
        exit_reason = str(trade["exit_reason"])
        stressed_net_return = (float(trade["net_return_bps"]) - 20.0) / 10000.0
        if symbol == "BTC":
            if signal_time not in btc.index or pd.isna(btc.at[signal_time, "low20_prev"]):
                raise ValueError(f"BTC structural stop unavailable at {signal_time}")
            raw_stop = float(btc.at[signal_time, "low20_prev"])
        elif symbol == "ETH":
            exit_time, exit_price, exit_reason, raw_stop, stressed_net_return = _eth_stop_exit(trade, eth)
        else:
            raise ValueError(f"Unsupported live-risk symbol: {symbol}")

        sizing = risk_size_trade(
            entry_price=entry_price,
            exit_price=exit_price,
            stop_price=raw_stop,
            leverage_cap=LEVERAGE_CAP[symbol],
            net_return_decimal=stressed_net_return,
        )
        row = trade.to_dict()
        row.update(sizing)
        row.update(
            {
                "candidate_id": CANDIDATE_ID,
                "source_candidate_id": SOURCE_CANDIDATE,
                "exit_time": exit_time,
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "stop_price": raw_stop,
                "leverage_cap": LEVERAGE_CAP[symbol],
                "portfolio_return_pct": sizing["risk_sized_return_pct"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True)


def summarize(ledger: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(ledger["risk_sized_return_pct"], errors="coerce")
    summary = summarize_overlay_ledger(ledger)
    summary.update(
        {
            "profit_factor": _profit_factor(values),
            "win_rate": float((values > 0).mean()) if len(values) else None,
            "max_drawdown_pct": _max_drawdown(values),
            "worst_trade_pct": float(values.min()) if len(values) else None,
            "average_notional_multiple": float(ledger["notional_multiple"].mean()),
            "max_notional_multiple": float(ledger["notional_multiple"].max()),
            "calendar": calendar_summary(ledger),
            "monte_carlo_order_risk": monte_carlo_drawdown(ledger),
            "exit_reasons": ledger["exit_reason"].value_counts().to_dict(),
            "symbols": ledger.groupby("symbol")["risk_sized_return_pct"].agg(["count", "sum", "mean"]).to_dict("index"),
            "minimum_equity_for_binance_min_notional_usdt": float(
                BINANCE_MIN_NOTIONAL_USDT * pd.to_numeric(ledger["risk_distance_pct"], errors="coerce").max() / RISK_PER_TRADE
            ),
        }
    )
    summary["recommended_minimum_live_equity_usdt"] = float(
        np.ceil(summary["minimum_equity_for_binance_min_notional_usdt"] * LIVE_EQUITY_SAFETY_MULTIPLIER / 10.0) * 10.0
    )
    return summary


def classify(summary: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    if int(summary.get("trades", 0)) < 30:
        failed.append("closed_trades_lt_30")
    if float(summary.get("compounded_return_pct", 0.0)) <= 0.0:
        failed.append("risk_sized_return_not_positive")
    if float(summary.get("profit_factor") or 0.0) < 1.20:
        failed.append("profit_factor_lt_1_20")
    if float(summary.get("max_drawdown_pct", 999.0)) > 10.0:
        failed.append("max_drawdown_gt_10")
    calendar = summary.get("calendar", {})
    for period in ("q1", "q2"):
        if float(calendar.get(period, {}).get("compounded_return_pct", 0.0)) <= 0.0:
            failed.append(f"{period}_not_positive")
    return ("LIVE_RISK_PAPER_READY_RESEARCH_ONLY" if not failed else "LIVE_RISK_RESEARCH_MORE", failed)


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    source = pd.read_parquet(SOURCE_LEDGER)
    source = source.loc[source["portfolio_candidate_id"] == SOURCE_CANDIDATE].copy()
    if source.empty:
        raise RuntimeError(f"No source trades found for {SOURCE_CANDIDATE}")
    btc = frame_for("BTC")
    eth = load_historical_ohlcv("ETH", ROOT / "data" / "historical", timeframe="1h")
    ledger = build_risk_sized_ledger(source, btc=btc, eth=eth)
    summary = summarize(ledger)
    decision, failed = classify(summary)
    report = {
        "schema_version": "1.0",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "candidate_id": CANDIDATE_ID,
        "source_candidate_id": SOURCE_CANDIDATE,
        "risk_contract": {
            "risk_per_trade": RISK_PER_TRADE,
            "wallet_utilization": WALLET_UTILIZATION,
            "leverage_caps": LEVERAGE_CAP,
            "btc_stop": "signal_time.low20_prev",
            "eth_catastrophic_stop_pct": ETH_CATASTROPHIC_STOP_PCT,
            "risk_cost_buffer_pct": RISK_COST_BUFFER_PCT,
            "binance_min_notional_usdt": BINANCE_MIN_NOTIONAL_USDT,
            "live_equity_safety_multiplier": LIVE_EQUITY_SAFETY_MULTIPLIER,
            "sizing": "min(leverage_cap * wallet_utilization, risk_per_trade / (stop_distance_pct + cost_buffer_pct))",
        },
        "summary": summary,
        "decision": decision,
        "failed_gates": failed,
        "warning": "This replaces the full-wallet leveraged research curve for paper/live readiness. It is not live approval.",
    }
    return _json_safe(report), ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/live_risk_candidate_2026_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/live_risk_candidate_2026_ledger.parquet")
    args = parser.parse_args()
    report, ledger = build_report()
    report_path = ROOT / args.save
    ledger_path = ROOT / args.save_ledger
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ledger.to_parquet(ledger_path, index=False)
    print(
        "LIVE_RISK_CANDIDATE_2026 "
        f"decision={report['decision']} trades={report['summary']['trades']} "
        f"return={report['summary']['compounded_return_pct']:.2f}% "
        f"pf={report['summary']['profit_factor']:.2f} "
        f"max_dd={report['summary']['max_drawdown_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
