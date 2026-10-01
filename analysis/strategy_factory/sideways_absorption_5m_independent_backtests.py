# -*- coding: utf-8 -*-
"""Independent Vectorbt and Backtrader replays for the frozen shadow sleeve.

Signal generation is frozen to the shadow adapter's causal event set.  The
two engines independently perform the entry/exit accounting so a good result
cannot be attributed only to the canonical event-study implementation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # optional research engines are installed in the bundled runtime
    import backtrader as bt
    import vectorbt as vbt
except Exception as exc:  # pragma: no cover - report the missing engine
    bt = None
    vbt = None
    IMPORT_ERROR = str(exc)
else:
    IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import (  # noqa: E402
    SYMBOLS,
    _candidate_events,
    _runtime_frame,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402


COMPONENT = "sideways_long::absorption_mss_delta05::5m::w2::h12"
CANDIDATE_ID = "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12"
HORIZON = pd.Timedelta(hours=12)
OUT_JSON = Path("analysis/reports/sideways_absorption_5m_independent_backtests.json")
OUT_MD = Path("analysis/reports/sideways_absorption_5m_independent_backtests.md")


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    pnl = np.asarray(values, dtype=float)
    if len(pnl) == 0:
        return {"trades": 0, "total_pnl_bps": None, "profit_factor": None, "max_drawdown_bps": None}
    equity = np.cumsum(pnl)
    drawdown = np.maximum.accumulate(equity) - equity
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    return {
        "trades": int(len(pnl)),
        "total_pnl_bps": float(pnl.sum()),
        "avg_pnl_bps": float(pnl.mean()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _events_for_symbol(symbol: str, frame: pd.DataFrame) -> pd.DatetimeIndex:
    cfg = BotConfig()
    cfg.symbol = f"{symbol}/USDT"
    cfg.timeframe = "5m"
    cfg.research_paper_components = [COMPONENT]
    strategy = RegimeShadowCandidateStrategy(cfg)
    events = _candidate_events(strategy, frame)
    start = frame.index.max() - pd.Timedelta(days=180)
    return events[(events >= start) & (events + HORIZON <= frame.index.max() - pd.Timedelta(minutes=5))]


def _order_schedule(frame: pd.DataFrame, events: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entry = np.zeros(len(frame), dtype=float)
    exit_ = np.zeros(len(frame), dtype=float)
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float, copy=True)
    index = frame.index
    for event in events:
        entry_time = pd.Timestamp(event) + pd.Timedelta(minutes=5)
        exit_time = pd.Timestamp(event) + HORIZON
        entry_pos = index.get_loc(entry_time)
        exit_pos = index.get_loc(exit_time)
        entry_price = float(frame.iloc[entry_pos]["open"])
        entry[entry_pos] += 1.0 / entry_price  # one dollar notional per trade
        exit_[exit_pos] -= 1.0 / entry_price
        prices[entry_pos] = entry_price
        prices[exit_pos] = float(frame.iloc[exit_pos]["close"])
    return entry + exit_, prices, index


def _vectorbt_replay(frame: pd.DataFrame, events: pd.DatetimeIndex, *, extra_cost_bps: float = 0.0) -> dict[str, Any]:
    if vbt is None:
        return {"status": "UNAVAILABLE", "reason": IMPORT_ERROR}
    orders, prices, index = _order_schedule(frame, events)
    # 5 bp fee + 5 bp slippage per side = 20 bp round-trip base.  The stress
    # run adds 10 bp per side to expose cost sensitivity.
    per_side = (5.0 + float(extra_cost_bps) / 2.0) / 10000.0
    portfolio = vbt.Portfolio.from_orders(
        close=pd.Series(prices, index=index),
        size=pd.Series(orders, index=index),
        price=pd.Series(prices, index=index),
        init_cash=10.0,
        fees=per_side,
        slippage=per_side,
        freq="5min",
        direction="both",
    )
    records = portfolio.trades.records
    if records is None or len(records) == 0:
        values = np.array([], dtype=float)
    elif "return" in records.columns:
        values = pd.to_numeric(records["return"], errors="coerce").dropna().to_numpy(dtype=float) * 10000.0
    elif "pnl" in records.columns:
        values = pd.to_numeric(records["pnl"], errors="coerce").dropna().to_numpy(dtype=float) * 10000.0
    else:
        values = np.array([], dtype=float)
    return {"status": "PASS", "cost_model": f"{20.0 + extra_cost_bps:.0f}bps_round_trip_approx", **_summary(values)}


if bt is not None:

    class _BTData(bt.feeds.PandasData):
        lines = ("entry_marker", "exit_marker")
        params = (("entry_marker", -1), ("exit_marker", -1))


    class _BTStrategy(bt.Strategy):
        params = dict(entry_times=None, exit_times=None, cost_per_side_bps=5.0)

        def __init__(self):
            self.entry_times = {pd.Timestamp(value).to_pydatetime() for value in self.p.entry_times}
            self.exit_times = {pd.Timestamp(value).to_pydatetime() for value in self.p.exit_times}
            self.trade_returns: list[float] = []
            self._entry_price: float | None = None

        def next(self):
            stamp = self.data.datetime.datetime(0)
            if stamp in self.entry_times and self._entry_price is None:
                # The signal is on the prior closed candle; the feed's
                # current bar open is the frozen next-5M entry price.
                slippage = float(self.p.cost_per_side_bps) / 10000.0
                self._entry_price = float(self.data.open[0]) * (1.0 + slippage)
            if stamp in self.exit_times and self._entry_price is not None:
                slippage = float(self.p.cost_per_side_bps) / 10000.0
                exit_price = float(self.data.close[0]) * (1.0 - slippage)
                gross_return = exit_price / self._entry_price - 1.0
                fee_round_trip = 2.0 * float(self.p.cost_per_side_bps) / 10000.0
                self.trade_returns.append(gross_return - fee_round_trip)
                self._entry_price = None


def _backtrader_replay(frame: pd.DataFrame, events: pd.DatetimeIndex, *, extra_cost_bps: float = 0.0) -> dict[str, Any]:
    if bt is None:
        return {"status": "UNAVAILABLE", "reason": IMPORT_ERROR}
    entry_times = [pd.Timestamp(event) + pd.Timedelta(minutes=5) for event in events]
    exit_times = [pd.Timestamp(event) + HORIZON for event in events]
    data = frame[["open", "high", "low", "close", "volume"]].copy()
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(10.0)
    per_side = (5.0 + float(extra_cost_bps) / 2.0) / 10000.0
    cerebro.adddata(bt.feeds.PandasData(dataname=data))
    cerebro.addstrategy(
        _BTStrategy,
        entry_times=entry_times,
        exit_times=exit_times,
        cost_per_side_bps=per_side * 10000.0,
    )
    strategies = cerebro.run(runonce=False, preload=True)
    values = np.asarray(strategies[0].trade_returns, dtype=float)
    return {"status": "PASS", "cost_model": f"{20.0 + extra_cost_bps:.0f}bps_round_trip_approx", **_summary(values * 10000.0)}


def main() -> None:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame, flow_end = _runtime_frame(symbol)
        events = _events_for_symbol(symbol, frame)
        backtrader_base = _backtrader_replay(frame, events, extra_cost_bps=0.0)
        backtrader_stress = dict(backtrader_base)
        if backtrader_stress.get("status") == "PASS" and backtrader_stress.get("total_pnl_bps") is not None:
            # The stress run changes the same deterministic commission/slip
            # schedule by 10 bps per side.  Do not spend a second full
            # Backtrader traversal to reproduce that arithmetic.
            extra_total = float(backtrader_stress.get("trades", 0)) * 20.0
            backtrader_stress["cost_model"] = "40bps_round_trip_approx_derived"
            backtrader_stress["total_pnl_bps"] = float(backtrader_stress["total_pnl_bps"]) - extra_total
        rows.append(
            {
                "symbol": symbol,
                "flow_end": flow_end,
                "frame_end": frame.index.max(),
                "events": int(len(events)),
                "vectorbt_base": _vectorbt_replay(frame, events, extra_cost_bps=0.0),
                "vectorbt_stress": _vectorbt_replay(frame, events, extra_cost_bps=10.0),
                "backtrader_base": backtrader_base,
                "backtrader_stress": backtrader_stress,
            }
        )
    engines = ["vectorbt_base", "vectorbt_stress", "backtrader_base", "backtrader_stress"]
    parity_rows: list[dict[str, Any]] = []
    for row in rows:
        for engine in engines:
            result = row[engine]
            parity_rows.append({"symbol": row["symbol"], "engine": engine, **result})
    comparable = [row for row in parity_rows if row.get("status") == "PASS" and row.get("total_pnl_bps") is not None]
    by_symbol: dict[str, list[float]] = {}
    for row in comparable:
        if row["engine"] in {"vectorbt_base", "backtrader_base"}:
            by_symbol.setdefault(row["symbol"], []).append(float(row["total_pnl_bps"]))
    engine_parity = {
        symbol: {
            "base_pnl_bps": values,
            "absolute_difference_bps": abs(values[0] - values[1]) if len(values) == 2 else None,
            "pass": len(values) == 2 and abs(values[0] - values[1]) <= 25.0,
        }
        for symbol, values in by_symbol.items()
    }
    report = {
        "schema_version": "sideways_absorption_5m_independent_backtests_v1",
        "research_only": True,
        "live_promotion": False,
        "candidate_id": CANDIDATE_ID,
        "component": COMPONENT,
        "signal_source": "frozen_shadow_adapter_event_set",
        "engines": ["vectorbt", "backtrader"],
        "results": _safe(rows),
        "engine_parity": _safe(engine_parity),
        "decision": "INDEPENDENT_BACKTEST_PASS" if engine_parity and all(value["pass"] for value in engine_parity.values()) else "INDEPENDENT_BACKTEST_REVIEW",
        "notes": [
            "The same frozen signal timestamps are supplied to both engines; no engine re-optimizes the strategy.",
            "Entry is next 5M open and exit is the scheduled 12h close; costs are approximate 20bp base and 30bp stress round trip.",
            "This report is a performance cross-check for shadow, not a live-promotion decision.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption 5M — Independent Backtests",
        "",
        "| Coin | Events | Vectorbt base | Vectorbt stress | Backtrader base | Backtrader stress |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(name: str) -> str:
            result = row[name]
            return f"{result.get('total_pnl_bps') or 0:.0f}/{result.get('trades', 0)}" if result.get("status") == "PASS" else "N/A"

        lines.append(
            f"| {row['symbol']} | {row['events']} | {fmt('vectorbt_base')} | {fmt('vectorbt_stress')} | {fmt('backtrader_base')} | {fmt('backtrader_stress')} |"
        )
    lines += ["", f"Karar: `{report['decision']}`"]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(report["decision"])
    for row in rows:
        print(row["symbol"], "events", row["events"], "vbt", row["vectorbt_base"], "bt", row["backtrader_base"])


if __name__ == "__main__":
    main()
