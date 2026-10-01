"""Independent arithmetic parity for the stop-aware LONG parent ledger.

The signal and horizon decisions are validated by the canonical reconstruction;
this runner gives the resulting *execution ledger* to VectorBT and Backtrader
without letting either engine choose a different signal.  The engines receive
the same entry/exit fills (including the conservative gap-stop fill) and must
reproduce gross price PnL.  The canonical fixed 20 bps round-trip cost is then
applied as an explicit common fee model, keeping engine arithmetic and the
research contract separate.

No strategy candidate, shadow bundle, or live configuration is generated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


VERSION = "long_69k_parent_independent_engine_parity_v1"
ROUND_TRIP_COST_BPS = 20.0
SOURCE_REPORT = ROOT / "analysis/reports/long_69k_parent_execution_readiness_20260831.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_69k_parent_independent_engine_parity_20260831.json"


@dataclass(frozen=True)
class Trade:
    trade_id: str
    symbol: str
    entry_price: float
    exit_price: float
    canonical_net_bps: float

    @property
    def gross_bps(self) -> float:
        return (self.exit_price / self.entry_price - 1.0) * 10_000.0


def _load_stop_aware_trades(path: Path = SOURCE_REPORT) -> list[Trade]:
    report = json.loads(path.read_text(encoding="utf-8"))
    ledger_ref = report.get("ledger", {}).get("path")
    if not ledger_ref:
        raise RuntimeError("readiness report has no ledger path")
    ledger_path = ROOT / str(ledger_ref)
    frame = pd.read_csv(ledger_path)
    rows = frame.loc[frame["scenario"].astype(str).eq("stop_aware_base")].copy()
    if rows.empty:
        raise RuntimeError("stop-aware base parent rows are missing")
    trades: list[Trade] = []
    for row in rows.to_dict(orient="records"):
        entry = float(row["entry_price"])
        exit_ = float(row["exit_price"])
        net = float(row["net_return_bps"])
        if not (entry > 0.0 and exit_ > 0.0 and math.isfinite(net)):
            raise RuntimeError(f"invalid fill for {row.get('trade_id')}")
        trades.append(Trade(str(row["trade_id"]), str(row["symbol"]), entry, exit_, net))
    if len({trade.trade_id for trade in trades}) != len(trades):
        raise RuntimeError("duplicate stop-aware parent trade IDs")
    return trades


def _canonical_check(trades: list[Trade]) -> dict[str, Any]:
    mismatches = []
    for trade in trades:
        expected = trade.gross_bps - ROUND_TRIP_COST_BPS
        if not math.isclose(expected, trade.canonical_net_bps, abs_tol=1e-7):
            mismatches.append({
                "trade_id": trade.trade_id,
                "expected_net_bps": expected,
                "canonical_net_bps": trade.canonical_net_bps,
                "delta_bps": expected - trade.canonical_net_bps,
            })
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trade_count": len(trades),
        "mismatch_count": len(mismatches),
        "examples": mismatches[:10],
    }


def _vectorbt_check(trades: list[Trade]) -> dict[str, Any]:
    try:
        # This runner checks accounting of already-fixed fills; it does not
        # benchmark VectorBT speed.  Disabling Numba's first-run JIT keeps the
        # check deterministic and practical in a small local environment.
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
        import numpy as np
        import vectorbt as vbt
    except ImportError as exc:  # pragma: no cover - depends on optional engine install
        return {"status": "NOT_INSTALLED", "reason": str(exc)}

    # Give VectorBT all immutable two-fill round trips in one matrix.  This is
    # materially faster than compiling/evaluating a portfolio for every trade,
    # while preserving one independent column per ledger trade.
    trade_ids = [trade.trade_id for trade in trades]
    prices = pd.DataFrame(
        [
            [trade.entry_price for trade in trades],
            [trade.exit_price for trade in trades],
        ],
        columns=trade_ids,
        dtype=float,
    )
    sizes = pd.DataFrame(
        [
            np.ones(len(trades), dtype=float),
            -np.ones(len(trades), dtype=float),
        ],
        columns=trade_ids,
        dtype=float,
    )
    portfolio = vbt.Portfolio.from_orders(
        close=prices,
        size=sizes,
        price=prices,
        size_type="amount",
        init_cash=np.asarray([trade.entry_price * 2.0 for trade in trades]),
        fees=0.0,
        fixed_fees=0.0,
        direction="longonly",
    )
    gross_pnls = portfolio.total_profit()
    mismatches = []
    for trade in trades:
        gross_pnl = float(gross_pnls.loc[trade.trade_id])
        engine_gross_bps = gross_pnl / trade.entry_price * 10_000.0
        expected = trade.gross_bps
        if not math.isclose(engine_gross_bps, expected, abs_tol=1e-7):
            mismatches.append({"trade_id": trade.trade_id, "expected_gross_bps": expected, "engine_gross_bps": engine_gross_bps, "delta_bps": engine_gross_bps - expected})
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trade_count": len(trades),
        "mismatch_count": len(mismatches),
        "examples": mismatches[:10],
        "fee_policy": "gross arithmetic checked in VectorBT; canonical 20 bps round-trip fee is reconciled separately",
    }


def _backtrader_check(trades: list[Trade]) -> dict[str, Any]:
    try:
        import backtrader as bt
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on optional engine install
        return {"status": "NOT_INSTALLED", "reason": str(exc)}

    class _LedgerRoundTrips(bt.Strategy):
        def __init__(self) -> None:
            self.gross_pnls: list[float] = []

        def next(self) -> None:
            # The first scheduling bar opens the first parent.  Subsequently a
            # just-closed round trip opens the next one at the following
            # immutable ledger entry price.  No positions overlap.
            if not self.position:
                self.buy(size=1.0)
            else:
                self.close()

        def notify_trade(self, trade: Any) -> None:
            if trade.isclosed:
                self.gross_pnls.append(float(trade.pnl))

    # One sequential Backtrader feed is equivalent to 250 isolated two-fill
    # round trips, but avoids 250 expensive Cerebro startups.  At every bar
    # after the first, the immutable prices alternate entry/exit; market orders
    # submitted on a bar execute at the next bar's explicit opening price.
    prices = [trades[0].entry_price]
    for trade in trades:
        prices.extend([trade.entry_price, trade.exit_price])
    index = pd.date_range("2026-01-01", periods=len(prices), freq="h")
    feed_frame = pd.DataFrame(
        {"open": prices, "high": prices, "low": prices, "close": prices, "volume": np.ones(len(prices))},
        index=index,
    )
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(max(trade.entry_price for trade in trades) * 2.0)
    cerebro.broker.setcommission(commission=0.0)
    cerebro.adddata(bt.feeds.PandasData(dataname=feed_frame))
    cerebro.addstrategy(_LedgerRoundTrips)
    result = cerebro.run(runonce=True, stdstats=False)[0]
    if len(result.gross_pnls) != len(trades):
        return {
            "status": "FAIL",
            "trade_count": len(trades),
            "mismatch_count": len(trades),
            "examples": [{"reason": "Backtrader did not close every immutable ledger round trip", "closed_count": len(result.gross_pnls)}],
            "fee_policy": "gross arithmetic checked in Backtrader; canonical 20 bps round-trip fee is reconciled separately",
        }

    mismatches = []
    for trade, gross_pnl in zip(trades, result.gross_pnls, strict=True):
        engine_gross_bps = gross_pnl / trade.entry_price * 10_000.0
        if not math.isclose(engine_gross_bps, trade.gross_bps, abs_tol=1e-7):
            mismatches.append({"trade_id": trade.trade_id, "expected_gross_bps": trade.gross_bps, "engine_gross_bps": engine_gross_bps, "delta_bps": engine_gross_bps - trade.gross_bps})
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trade_count": len(trades),
        "mismatch_count": len(mismatches),
        "examples": mismatches[:10],
        "fee_policy": "gross arithmetic checked in Backtrader; canonical 20 bps round-trip fee is reconciled separately",
    }


def run(*, source_report: Path = SOURCE_REPORT) -> dict[str, Any]:
    trades = _load_stop_aware_trades(source_report)
    canonical = _canonical_check(trades)
    vectorbt = _vectorbt_check(trades)
    backtrader = _backtrader_check(trades)
    statuses = [canonical["status"], vectorbt["status"], backtrader["status"]]
    return {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_INDEPENDENT_ENGINE_PARITY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": str(source_report.relative_to(ROOT)).replace("\\", "/"),
        "contract": {
            "scope": "stop-aware base parent execution ledger",
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
            "fill_contract": "same immutable entry/exit fills are given to both engines; stop gaps were already resolved conservatively by the canonical execution contract",
        },
        "canonical_fee_reconciliation": canonical,
        "vectorbt": vectorbt,
        "backtrader": backtrader,
        "status": "PASS" if all(status == "PASS" for status in statuses) else "RESEARCH_MORE",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE_REPORT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(source_report=Path(args.source).resolve())
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "canonical": report["canonical_fee_reconciliation"]["status"], "vectorbt": report["vectorbt"]["status"], "backtrader": report["backtrader"]["status"], "report": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
