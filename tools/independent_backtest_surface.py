"""Independent VectorBT/Backtrader replay for the five active strategy surfaces.

This is an accounting and execution-engine cross-check, not a second signal
discovery lab.  The selected signal/entry/exit fills are immutable artifacts
from the strategy surface catalog.  Both engines receive exactly those fills;
they are not allowed to re-select signals, tune parameters, or promote a
candidate.  The report therefore answers a narrow but important question:
does an independent engine reproduce the source ledger's price PnL and cost
accounting?

The five surfaces deliberately have different metric bases.  The three LONG
surfaces and the two 730-day SHORT research candidates use fixed-notional net
bps.  Older 180-day SHORT bundles remain archived evidence and are not part of
this active-surface audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ``python tools/independent_backtest_surface.py`` puts only ``tools`` on
# sys.path, while the test runner imports this file as a package module.  Make
# both invocation forms resolve the read-only environment preflight.
try:
    from tools.validation_environment import build_report as build_validation_environment
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.validation_environment import build_report as build_validation_environment

# VectorBT imports numba on import.  These settings keep the local audit
# deterministic and avoid an unnecessarily large first-run thread pool.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

try:  # optional engines; the report records an explicit status if unavailable
    import vectorbt as vbt
except Exception as exc:  # pragma: no cover - depends on local installation
    vbt = None
    VECTORBT_IMPORT_ERROR = str(exc)
else:
    VECTORBT_IMPORT_ERROR = None

try:
    import backtrader as bt
except Exception as exc:  # pragma: no cover - depends on local installation
    bt = None
    BACKTRADER_IMPORT_ERROR = str(exc)
else:
    BACKTRADER_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "analysis/reports/strategy_surface_20260903.json"
SAVE_DEFAULT = ROOT / "analysis/reports/independent_backtest_surface_20260904.json"
MD_DEFAULT = ROOT / "analysis/reports/independent_backtest_surface_20260904.md"
DEFAULT_COST_BPS = 20.0


@dataclass(frozen=True)
class Surface:
    strategy_id: str
    side: str
    timeframe: str
    metric_basis: str
    source_kind: str
    source_path: Path
    expected_metrics: dict[str, float]


@dataclass(frozen=True)
class Trade:
    trade_id: str
    symbol: str
    side: str
    signal_time: str | None
    entry_time: str | None
    exit_time: str | None
    entry_price: float
    exit_price: float
    source_gross_bps: float | None
    source_net_bps: float
    fee_bps: float
    slippage_bps: float
    risk_net_bps: float | None
    source_exit_reason: str | None

    @property
    def gross_bps(self) -> float:
        if self.side == "SHORT":
            # Short PnL is quoted against the entry notional: sell at entry,
            # buy back at exit.  Using entry/exit would incorrectly normalise
            # the return by the exit price and creates a false parity failure.
            return (self.entry_price - self.exit_price) / self.entry_price * 10_000.0
        return (self.exit_price / self.entry_price - 1.0) * 10_000.0

    @property
    def exact_cost_bps(self) -> float:
        return float(self.fee_bps + self.slippage_bps)

    @property
    def recomputed_net_bps(self) -> float:
        return self.gross_bps - self.exact_cost_bps


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(v) for v in value]
    return value


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_catalog(path: Path = CATALOG) -> list[Surface]:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    by_id = {str(item["strategy_id"]): item for item in catalog["strategies"]}

    def surface(strategy_id: str, source_kind: str, source_path: str, expected: dict[str, float]) -> Surface:
        item = by_id[strategy_id]
        return Surface(
            strategy_id=strategy_id,
            side=str(item["side"]),
            timeframe=str(item["timeframe"]),
            metric_basis=str(item["metric_basis"]),
            source_kind=source_kind,
            source_path=(ROOT / source_path).resolve(),
            expected_metrics=expected,
        )

    # The parent reconstruction ledger is the exact frozen 250-trade core;
    # it is the only canonical source for this surface.  Readiness/wallet
    # ledgers are separate risk overlays and must not silently replace it.
    return [
        surface(
            "LONG_FROZEN_CORE_69K",
            "canonical_raw_parent_csv",
            "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv",
            {"net_bps": 69_255.74988684748, "trades": 250},
        ),
        surface(
            "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER",
            "embedded_report_trades",
            "analysis/reports/sideways_long_barrier_classifier_u500_d300_q70_h48_c6_p36_730d_20260903.json",
            {"net_bps": 74_591.82582223532, "trades": 290},
        ),
        surface(
            "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER",
            "embedded_report_trades",
            "analysis/reports/transition_long_barrier_classifier_u500_d300_q70_h48_c0_p36_730d_20260903.json",
            {"net_bps": 66_246.50414623632, "trades": 252},
        ),
        surface(
            "SHORT_70K_SIDEWAYS_FEATURE_GUARD",
            "embedded_result_trades",
            "archive/strategy_surface_overflow_20260903/short_70k_sideways_peer_rpge40_atrge20_h72_latency254_mc10000_20260902.json",
            {"net_bps": 78_097.50149148518, "trades": 217},
        ),
        surface(
            "SHORT_70K_TARGETED_CAUSAL_RANKER",
            "embedded_result_trades",
            "archive/strategy_surface_overflow_20260903/short_70k_targeted_transition_h96_q70_symbol_latency_2_4_4_mc10000_1h_730d_20260902.json",
            {"net_bps": 82_278.667742422, "trades": 202},
        ),
    ]


def _value(row: dict[str, Any], name: str, default: float | None = None) -> float | None:
    value = row.get(name, default)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalise_trade(row: dict[str, Any], index: int, *, default_side: str) -> Trade:
    side = str(row.get("side") or default_side).upper()
    if side not in {"LONG", "SHORT"}:
        raise ValueError(f"unsupported side {side!r}")
    entry = _value(row, "entry_price")
    if entry is None:
        entry = _value(row, "parent_entry_price")
    exit_ = _value(row, "exit_price")
    if exit_ is None:
        exit_ = _value(row, "parent_exit_price")
    if entry is None or exit_ is None or entry <= 0.0 or exit_ <= 0.0:
        raise ValueError(f"invalid fill at row {index}: entry={entry}, exit={exit_}")
    source_net = _value(row, "net_return_bps")
    if source_net is None:
        source_net = _value(row, "parent_net_return_bps")
    if source_net is None:
        raise ValueError(f"missing source net bps at row {index}")
    fee = _value(row, "fees_bps", 10.0)
    slip = _value(row, "slippage_bps", 10.0)
    # The old parent readiness raw_reference has no cost columns, but its net
    # contract is still gross minus the canonical 20bp round-trip cost.
    if fee is None:
        fee = 10.0
    if slip is None:
        slip = 10.0
    risk = _value(row, "risk_return_bps")
    raw_trade_id = row.get("trade_id")
    # pandas represents the raw_reference CSV's empty trade_id column as NaN;
    # never turn that sentinel into the literal shared ID "nan".
    if raw_trade_id is None or (isinstance(raw_trade_id, float) and math.isnan(raw_trade_id)) or str(raw_trade_id).strip().lower() in {"", "nan", "none"}:
        trade_id = f"{str(row.get('symbol') or 'UNKNOWN')}_{index}"
    else:
        trade_id = str(raw_trade_id)
    return Trade(
        trade_id=trade_id,
        symbol=str(row.get("symbol") or "UNKNOWN"),
        side=side,
        signal_time=str(row.get("signal_time")) if row.get("signal_time") is not None else None,
        entry_time=str(row.get("entry_time") or row.get("parent_entry_time")) if row.get("entry_time") is not None or row.get("parent_entry_time") is not None else None,
        exit_time=str(row.get("exit_time") or row.get("parent_exit_time")) if row.get("exit_time") is not None or row.get("parent_exit_time") is not None else None,
        entry_price=entry,
        exit_price=exit_,
        source_gross_bps=_value(row, "gross_return_bps"),
        source_net_bps=source_net,
        fee_bps=fee,
        slippage_bps=slip,
        risk_net_bps=risk,
        source_exit_reason=str(row.get("exit_reason") or row.get("parent_exit_reason")) if row.get("exit_reason") is not None or row.get("parent_exit_reason") is not None else None,
    )


def _hydrate_canonical_parent_prices(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach exit fills from the historical close at the recorded exit index.

    The canonical parent ledger intentionally stores the realised return and
    bar indices, but not a duplicated exit-price column.  Deriving that price
    from ``net_return_bps`` would make the accounting check circular.  Instead
    this adapter reads the immutable OHLCV snapshot and resolves the recorded
    exit bar, preserving an independent price-PnL calculation.
    """

    frames: dict[str, pd.DataFrame] = {}
    hydrated: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        symbol = str(row.get("symbol") or "").upper()
        try:
            exit_index = int(row["exit_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"canonical parent row lacks a valid exit_index: {row.get('trade_id')!r}") from exc
        if symbol not in frames:
            path = ROOT / "data" / "historical" / f"{symbol}USDT_1h.parquet"
            if not path.is_file():
                raise FileNotFoundError(str(path))
            frame = pd.read_parquet(path)
            if "close" not in frame.columns or exit_index < 0 or exit_index >= len(frame):
                raise ValueError(f"invalid historical exit bar for {symbol}: {exit_index}")
            frames[symbol] = frame
        row["exit_price"] = float(frames[symbol].iloc[exit_index]["close"])
        row["fill_source"] = "historical_close_at_recorded_exit_index"
        hydrated.append(row)
    return hydrated


def _load_trades(surface: Surface) -> list[Trade]:
    if not surface.source_path.exists():
        raise FileNotFoundError(str(surface.source_path))
    if surface.source_kind == "embedded_report_trades":
        payload = json.loads(surface.source_path.read_text(encoding="utf-8"))
        rows = [row for row in payload.get("trades", []) if str(row.get("scenario", "base")) == "base"]
    elif surface.source_kind == "embedded_result_trades":
        payload = json.loads(surface.source_path.read_text(encoding="utf-8"))
        result = payload.get("result") or {}
        rows = [row for row in result.get("trades", []) if str(row.get("scenario", "base")) == "base"]
    elif surface.source_kind == "legacy_trade_parquet":
        frame = pd.read_parquet(surface.source_path)
        rows = frame.loc[frame["scenario"].astype(str).eq("base")].to_dict(orient="records")
    elif surface.source_kind == "readiness_raw_reference_csv":
        frame = pd.read_csv(surface.source_path)
        rows = frame.loc[frame["scenario"].astype(str).eq("raw_reference")].to_dict(orient="records")
    elif surface.source_kind == "canonical_raw_parent_csv":
        frame = pd.read_csv(surface.source_path)
        rows = _hydrate_canonical_parent_prices(frame.to_dict(orient="records"))
    else:  # pragma: no cover - catalog is controlled above
        raise ValueError(f"unknown source kind {surface.source_kind}")
    trades = [_normalise_trade(row, index, default_side=surface.side) for index, row in enumerate(rows)]
    if not trades:
        raise ValueError(f"no base trades found for {surface.strategy_id}")
    trades.sort(key=lambda trade: (trade.entry_time or "", trade.trade_id))
    ids = [trade.trade_id for trade in trades]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate trade IDs for {surface.strategy_id}")
    return trades


def _summary(values: list[float]) -> dict[str, Any]:
    pnl = np.asarray(values, dtype=float)
    if not len(pnl):
        return {"trades": 0, "net_bps": None, "pf": None, "max_dd_bps": None, "win_rate": None}
    equity = np.cumsum(pnl)
    drawdown = np.maximum.accumulate(equity) - equity
    wins = pnl[pnl > 0.0]
    losses = pnl[pnl < 0.0]
    return {
        "trades": int(len(pnl)),
        "net_bps": float(pnl.sum()),
        "avg_bps": float(pnl.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((pnl > 0.0).mean()),
        "max_dd_bps": float(drawdown.max()) if len(drawdown) else 0.0,
        "positive_trades": int((pnl > 0.0).sum()),
        "negative_trades": int((pnl < 0.0).sum()),
        "worst_trade_bps": float(pnl.min()),
    }


def _arithmetic_audit(trades: list[Trade]) -> dict[str, Any]:
    gross_mismatch: list[dict[str, Any]] = []
    net_mismatch: list[dict[str, Any]] = []
    for trade in trades:
        if trade.source_gross_bps is not None and not math.isclose(trade.gross_bps, trade.source_gross_bps, abs_tol=1e-6):
            gross_mismatch.append({"trade_id": trade.trade_id, "expected": trade.gross_bps, "source": trade.source_gross_bps, "delta": trade.gross_bps - trade.source_gross_bps})
        if not math.isclose(trade.recomputed_net_bps, trade.source_net_bps, abs_tol=1e-5):
            net_mismatch.append({"trade_id": trade.trade_id, "expected": trade.recomputed_net_bps, "source": trade.source_net_bps, "delta": trade.recomputed_net_bps - trade.source_net_bps})
    return {
        "status": "PASS" if not gross_mismatch and not net_mismatch else "FAIL",
        "trade_count": len(trades),
        "gross_mismatch_count": len(gross_mismatch),
        "net_mismatch_count": len(net_mismatch),
        "gross_examples": gross_mismatch[:5],
        "net_examples": net_mismatch[:5],
    }


def _vectorbt_gross(trades: list[Trade]) -> tuple[dict[str, Any], list[float]]:
    if vbt is None:
        return {"status": "NOT_INSTALLED", "reason": VECTORBT_IMPORT_ERROR}, []
    # One independent column per trade means a losing trade cannot contaminate
    # the cash path of another trade.  The engine only checks gross fill PnL;
    # exact source costs are reconciled in _arithmetic_audit.
    columns = [trade.trade_id for trade in trades]
    prices = pd.DataFrame(
        [[trade.entry_price for trade in trades], [trade.exit_price for trade in trades]],
        columns=columns,
        dtype=float,
    )
    sizes = pd.DataFrame(
        [[1.0 if trade.side == "LONG" else -1.0 for trade in trades], [ -1.0 if trade.side == "LONG" else 1.0 for trade in trades]],
        columns=columns,
        dtype=float,
    )
    try:
        portfolio = vbt.Portfolio.from_orders(
            close=prices,
            size=sizes,
            price=prices,
            size_type="amount",
            init_cash=np.asarray([trade.entry_price * 2.0 for trade in trades], dtype=float),
            fees=0.0,
            fixed_fees=0.0,
            slippage=0.0,
            direction="both",
        )
        profits = portfolio.total_profit()
        values = [float(profits.loc[trade.trade_id]) / trade.entry_price * 10_000.0 for trade in trades]
    except Exception as exc:  # pragma: no cover - engine version dependent
        return {"status": "ERROR", "reason": str(exc)}, []
    expected = [trade.gross_bps for trade in trades]
    mismatches = [abs(a - b) for a, b in zip(values, expected, strict=True) if not math.isclose(a, b, abs_tol=1e-6)]
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trades": len(values),
        "gross": _summary(values),
        "mismatch_count": len(mismatches),
        "max_abs_delta_bps": float(max(mismatches)) if mismatches else 0.0,
        "fee_policy": "zero-cost engine fill replay; exact source fee/slippage is reconciled separately",
    }, values


if bt is not None:

    class _SequentialFillStrategy(bt.Strategy):
        params = dict(sides=None, trade_count=0)

        def __init__(self) -> None:
            self.trade_index = 0
            self.gross_pnls: list[float] = []
            self._active_trade_index: int | None = None

        def next(self) -> None:
            bar = len(self) - 1
            phase = bar % 3
            if phase == 0 and self.trade_index < int(self.p.trade_count) and not self.position:
                side = str(self.p.sides[self.trade_index])
                self._active_trade_index = self.trade_index
                if side == "LONG":
                    self.buy(size=1.0)
                else:
                    self.sell(size=1.0)
                self.trade_index += 1
            elif phase == 1 and self.position:
                self.close()

        def notify_trade(self, trade: Any) -> None:
            if trade.isclosed:
                self.gross_pnls.append(float(trade.pnl))


def _backtrader_gross(trades: list[Trade]) -> tuple[dict[str, Any], list[float]]:
    if bt is None:
        return {"status": "NOT_INSTALLED", "reason": BACKTRADER_IMPORT_ERROR}, []
    # Three synthetic bars per trade: submit at bar 0, fill at bar 1 (same
    # entry price), close at bar 1, fill at bar 2 (exit price).  This preserves
    # exact immutable fills while letting Backtrader own the PnL arithmetic.
    prices: list[float] = []
    for trade in trades:
        prices.extend([trade.entry_price, trade.entry_price, trade.exit_price])
    index = pd.date_range("2020-01-01", periods=len(prices), freq="min")
    frame = pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices, "volume": np.ones(len(prices))}, index=index)
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(max(max(trade.entry_price for trade in trades) * 3.0, 1_000_000.0))
    cerebro.broker.setcommission(commission=0.0)
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.addstrategy(_SequentialFillStrategy, sides=[trade.side for trade in trades], trade_count=len(trades))
    try:
        strategy = cerebro.run(runonce=False, preload=True, stdstats=False)[0]
        pnl = list(strategy.gross_pnls)
    except Exception as exc:  # pragma: no cover - engine version dependent
        return {"status": "ERROR", "reason": str(exc)}, []
    # Backtrader returns one quote-unit PnL per closed round trip.  The trade
    # order is deterministic, so normalise each fill back to bps.
    values = [float(pnl_value) / trade.entry_price * 10_000.0 for pnl_value, trade in zip(pnl, trades, strict=False)]
    mismatches = [abs(a - b) for a, b in zip(values, [trade.gross_bps for trade in trades], strict=False) if not math.isclose(a, b, abs_tol=1e-6)]
    closed_count = len(values)
    return {
        "status": "PASS" if closed_count == len(trades) and not mismatches else "FAIL",
        "trades": closed_count,
        "gross": _summary(values),
        "mismatch_count": len(mismatches) + (len(trades) - closed_count),
        "max_abs_delta_bps": float(max(mismatches)) if mismatches else 0.0,
        "fee_policy": "zero-cost engine fill replay; exact source fee/slippage is reconciled separately",
    }, values


def _surface_report(surface: Surface) -> dict[str, Any]:
    trades = _load_trades(surface)
    arithmetic = _arithmetic_audit(trades)
    vectorbt_result, vectorbt_values = _vectorbt_gross(trades)
    backtrader_result, backtrader_values = _backtrader_gross(trades)
    canonical_values = [trade.source_net_bps for trade in trades]
    recomputed_values = [trade.recomputed_net_bps for trade in trades]
    risk_values = [trade.risk_net_bps for trade in trades if trade.risk_net_bps is not None]
    independent = {
        "source_net": _summary(canonical_values),
        "recomputed_net": _summary(recomputed_values),
        "risk_sized_net": _summary(risk_values) if len(risk_values) == len(trades) else {"status": "NOT_AVAILABLE", "covered_trades": len(risk_values), "trades": len(trades)},
    }
    expected_net = surface.expected_metrics.get("net_bps")
    expected_risk = surface.expected_metrics.get("risk_net_bps")
    result = {
        "strategy_id": surface.strategy_id,
        "side": surface.side,
        "timeframe": surface.timeframe,
        "metric_basis": surface.metric_basis,
        "source_kind": surface.source_kind,
        "source_artifact": _relative(surface.source_path),
        "source_artifact_sha256": _sha256(surface.source_path),
        "source_artifact_size_bytes": surface.source_path.stat().st_size,
        "source_artifact_mtime": surface.source_path.stat().st_mtime,
        "source_trade_count": len(trades),
        "arithmetic_audit": arithmetic,
        "vectorbt": vectorbt_result,
        "backtrader": backtrader_result,
        "independent_metrics": independent,
        "expected_catalog": surface.expected_metrics,
        "catalog_comparison": {
            "fixed_notional_net_delta_bps": float(independent["recomputed_net"]["net_bps"] - expected_net) if expected_net is not None else None,
            "risk_sized_net_delta_bps": float(independent["risk_sized_net"]["net_bps"] - expected_risk) if expected_risk is not None and isinstance(independent["risk_sized_net"].get("net_bps"), (int, float)) else None,
            "trade_count_match": len(trades) == int(surface.expected_metrics.get("trades", len(trades))),
        },
        "stress": {
            "status": "NOT_AVAILABLE",
            "reason": "independent audit is fed immutable base fills; stress fills are not embedded in the selected source artifact",
        },
        # These fields are deliberately explicit.  A source report may have
        # perfect arithmetic/engine parity while still being unable to prove
        # that signals were regenerated from raw inputs.  The strict
        # independent_source_gate consumes this namespace; it never infers
        # independence from the engine statuses below.
        "independent_source_validation": {
            "status": "NOT_RUN",
            "signal_replay": {
                "status": "NOT_RUN",
                "mode": "immutable_fill_replay",
                "used_trade_ledger": True,
                "signal_source": None,
                "reason": "source artifact supplies materialised entry/exit fills; no raw signal reconstruction was run",
            },
            "data_lineage": {
                "status": "NOT_RUN",
                "independent_data_lineage": False,
                "reason": "raw input and feature snapshot hashes are not part of this fill-only audit",
            },
            "execution_replay": {
                "status": "NOT_RUN",
                "mode": "immutable_fill_replay",
                "used_trade_ledger": True,
                "execution_profile_hash": None,
            },
            "risk_sized_replay": {
                "status": "NOT_AVAILABLE",
                "reason": "risk-sized values are absent or incomplete in the selected source artifact",
            },
            "stress_replay": {
                "status": "NOT_AVAILABLE",
                "scenario_id": None,
                "used_trade_ledger": True,
                "cost_model_hash": None,
            },
            "pristine_lockbox": {
                "status": "NOT_RUN",
                "locked": False,
                "used_for_selection": None,
                "snapshot_hash": None,
            },
        },
        "notes": [
            "VectorBT and Backtrader receive the same immutable entry/exit fills; no signal or parameter re-selection occurs.",
            "Gross PnL is checked by each engine. Exact fee/slippage and net bps are recomputed independently from the source cost fields or the 20bp core contract.",
            "If a source artifact contains a risk-sized sidecar, it is reported separately and never mixed with fixed-notional bps.",
        ],
    }
    # Keep compact engine values in the report while retaining the arithmetic
    # source values needed to audit a mismatch.
    result["_engine_value_counts"] = {"vectorbt": len(vectorbt_values), "backtrader": len(backtrader_values)}
    return _safe(result)


def run(*, catalog_path: Path = CATALOG) -> dict[str, Any]:
    surfaces = _load_catalog(catalog_path)
    validation_environment = build_validation_environment()
    reports: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for surface in surfaces:
        try:
            reports.append(_surface_report(surface))
        except Exception as exc:
            errors.append({"strategy_id": surface.strategy_id, "error": f"{type(exc).__name__}: {exc}"})
    engine_passes = []
    for report in reports:
        engine_passes.extend([report["vectorbt"].get("status") == "PASS", report["backtrader"].get("status") == "PASS"])
    all_arithmetic = all(report["arithmetic_audit"].get("status") == "PASS" for report in reports)
    all_catalog = all(abs(float(report["catalog_comparison"].get("fixed_notional_net_delta_bps") or 0.0)) <= 1e-6 and report["catalog_comparison"].get("trade_count_match") for report in reports)
    return {
        "schema_version": "independent_backtest_surface_v2",
        "report": "FIVE_STRATEGY_SURFACE_INDEPENDENT_BACKTEST",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "catalog": _relative(catalog_path),
        "surface_count": len(reports),
        "surfaces": reports,
        "errors": errors,
        "validation_scope": "immutable_fill_accounting_replay",
        "validation_environment": validation_environment,
        "external_engine_gate": validation_environment["external_engine_gate"],
        "independent_source_gate": {
            "status": "NOT_RUN",
            "required_report": "analysis/reports/independent_source_gate_20260904.json",
            "required_before_external_validation_claim": True,
        },
        "decision": "FILL_ACCOUNTING_REPLAY_PASS" if len(reports) == 5 and not errors and all(engine_passes) and all_arithmetic and all_catalog else "FILL_ACCOUNTING_REPLAY_REVIEW",
        "interpretation": "VectorBT/Backtrader parity confirms immutable fill/accounting reproduction only. It is not an independent signal test, stress replay, risk-sized replay, or live-promotion gate.",
    }


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.1f}"
    return "—"


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Five Strategy Surface — Fill/Accounting Replay",
        "",
        "Aynı immutable fill ledger’ı VectorBT ve Backtrader’a ayrı ayrı verdik. Bu audit sinyal seçmez, ham veriden sinyal üretmez, parametre optimize etmez ve canlıya terfi etmez.",
        "Aktif SHORT kapsamı düzeltildi: eski 180 günlük legacy bundle’ları yerine 730 günlük `SHORT_70K_SIDEWAYS_FEATURE_GUARD` ve `SHORT_70K_TARGETED_CAUSAL_RANKER` raporlarının immutable `result.trades` ledger’ları kullanıldı.",
        "",
        "| Strategy | Side/TF | Trades | Recomputed net bps | PF | Max DD bps | VectorBT | Backtrader | Risk-sidecar net bps |",
        "|---|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for item in report.get("surfaces", []):
        net = item["independent_metrics"]["recomputed_net"]
        risk = item["independent_metrics"].get("risk_sized_net", {})
        risk_net = risk.get("net_bps") if isinstance(risk, dict) else None
        lines.append(
            f"| `{item['strategy_id']}` | {item['side']} / {item['timeframe']} | {net.get('trades', 0)} | {_fmt(net.get('net_bps'))} | {_fmt(net.get('pf'))} | {_fmt(net.get('max_dd_bps'))} | {item['vectorbt'].get('status')} | {item['backtrader'].get('status')} | {_fmt(risk_net)} |"
        )
    env = report.get("validation_environment", {})
    lines.extend(
        [
            "",
            f"Karar: `{report.get('decision')}`",
            f"External engine gate: `{report.get('external_engine_gate', 'UNKNOWN')}`",
            f"Eksik/bozuk bağımlılıklar: `{', '.join(env.get('missing_or_broken', [])) or 'yok'}`",
            "",
            "## Sınır",
            "",
            "Stress fills seçilmiş immutable kaynak artefaktlarında bulunmadığı için stress bağımsız motor koşusu yapılmadı; bu durum açıkça NOT_AVAILABLE olarak raporda tutuldu.",
            "VectorBT/Backtrader kurulumu veya importu başarısızsa bu rapor yalnızca fill/accounting replay olarak kalır; bağımsız sinyal doğrulaması veya canlıya uygunluk iddiası üretmez.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(CATALOG))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--markdown", default=str(MD_DEFAULT))
    args = parser.parse_args()
    report = run(catalog_path=Path(args.catalog).resolve())
    output = Path(args.save).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Hashing is intentionally not part of the decision; it is a lineage aid.
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    output.write_text(payload, encoding="utf-8")
    write_markdown(report, Path(args.markdown).resolve())
    print(json.dumps({"decision": report["decision"], "surface_count": report["surface_count"], "errors": report["errors"], "report": str(output), "markdown": str(Path(args.markdown).resolve())}, ensure_ascii=False))
    return 0 if report["decision"] == "FILL_ACCOUNTING_REPLAY_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
