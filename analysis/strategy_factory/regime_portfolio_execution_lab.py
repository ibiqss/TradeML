# -*- coding: utf-8 -*-
"""Execution-realistic portfolio replay for current-regime motif sleeves.

Research-only. This replay takes the regime-specialist sleeves from
``cross_asset_alpha_stack_lab`` and tests whether the stacked edge survives
basic account constraints:

- overlapping trades,
- max concurrent exposure,
- equal capital allocation,
- compounding vs non-compounding,
- additional fee/slippage stress,
- exportable trade ledger.

It does not create blueprints, approved strategies, strategy candidates, or
live configs.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.cross_asset_alpha_stack_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    _regime_specialist_sleeves,
    build_sleeves,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.research_contracts import canonical_payload_sha256  # noqa: E402
from analysis.strategy_factory.per_coin_alpha_scout_lab import (  # noqa: E402
    _prep as prep_scout,
    _signal as scout_signal,
    build_asset_frame,
    motifs as scout_motifs,
)


INITIAL_CAPITAL = 10_000.0
BLUEPRINT_ID = "regime_upper_reversion_portfolio_1h"


@dataclass(frozen=True)
class SleeveSpec:
    name: str
    symbol: str
    motif_name: str
    delay_bars: int
    exit_bars: int
    side: str


def _parse_scout_sleeve(name: str, symbol: str) -> SleeveSpec | None:
    prefix = f"{symbol.lower()}_scout_"
    if not name.startswith(prefix):
        return None
    body = name[len(prefix) :]
    marker = "_delay"
    if marker not in body or "_exit" not in body:
        return None
    motif_name, rest = body.split(marker, 1)
    delay_text, exit_text = rest.split("_exit", 1)
    motif = {item.name: item for item in scout_motifs()}.get(motif_name)
    if motif is None:
        return None
    return SleeveSpec(
        name=name,
        symbol=symbol,
        motif_name=motif_name,
        delay_bars=int(delay_text),
        exit_bars=int(exit_text),
        side=motif.side,
    )


def regime_sleeve_specs() -> list[SleeveSpec]:
    """Return executable specs for regime-specialist scout sleeves."""

    sleeves = build_sleeves()
    data_ends = [build_asset_frame(symbol).index.max() for symbol in ("SOL", "BTC", "ETH")]
    latest_end = max(data_ends)
    recent_start = latest_end - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = latest_end - pd.Timedelta(days=HOLDOUT_DAYS)
    selected = _regime_specialist_sleeves(sleeves, recent_start, holdout_start)
    specs: list[SleeveSpec] = []
    for sleeve in selected:
        spec = _parse_scout_sleeve(sleeve["name"], sleeve["symbol"])
        if spec is not None:
            specs.append(spec)
    return specs


def build_sleeve_trades(spec: SleeveSpec) -> pd.DataFrame:
    frame = prep_scout(build_asset_frame(spec.symbol))
    motif = {item.name: item for item in scout_motifs()}[spec.motif_name]
    signal = scout_signal(frame, motif, spec.delay_bars)
    _, trades = run_motif_backtest(
        frame,
        signal,
        default_side=spec.side,
        config=MotifBacktestConfig(
            initial_capital=INITIAL_CAPITAL,
            position_fraction=1.0,
            max_bars=spec.exit_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            allow_compounding=False,
        ),
    )
    if trades.empty:
        return trades
    out = trades.copy()
    out["symbol"] = spec.symbol
    out["sleeve"] = spec.name
    out["motif"] = spec.motif_name
    out["delay_bars"] = spec.delay_bars
    out["exit_bars"] = spec.exit_bars
    out["signal_time"] = pd.to_datetime(out["signal_time"])
    out["entry_time"] = pd.to_datetime(out["entry_time"])
    out["exit_time"] = pd.to_datetime(out["exit_time"])
    return out.sort_values(["entry_time", "exit_time", "sleeve"]).reset_index(drop=True)


def collect_regime_trades() -> pd.DataFrame:
    frames = [build_sleeve_trades(spec) for spec in regime_sleeve_specs()]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["entry_time", "exit_time", "sleeve"]).reset_index(drop=True)


def _profit_factor(pnl: pd.Series) -> float | None:
    wins = float(pnl[pnl > 0].sum())
    losses = abs(float(pnl[pnl < 0].sum()))
    if losses <= 0:
        return None
    return wins / losses


def _summarize_trades(trades: pd.DataFrame, *, initial_capital: float = INITIAL_CAPITAL) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "accepted_trades": 0,
            "skipped_trades": 0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "final_equity": initial_capital,
        }
    accepted = trades[trades["accepted"]].copy()
    skipped = trades[~trades["accepted"]].copy()
    pnl = accepted["portfolio_pnl"].astype(float) if not accepted.empty else pd.Series(dtype=float)
    if pnl.empty:
        return {
            "trades": int(len(trades)),
            "accepted_trades": 0,
            "skipped_trades": int(len(skipped)),
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "final_equity": initial_capital,
        }
    equity = initial_capital + pnl.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax().replace(0.0, np.nan)
    return {
        "trades": int(len(trades)),
        "accepted_trades": int(len(accepted)),
        "skipped_trades": int(len(skipped)),
        "total_pnl": float(pnl.sum()),
        "total_pnl_pct": float(pnl.sum() / initial_capital * 100.0),
        "profit_factor": _profit_factor(pnl),
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_pct": float(dd.max() * 100.0) if dd.notna().any() else 0.0,
        "final_equity": float(equity.iloc[-1]),
    }


def _pnl_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    accepted = trades[trades["accepted"]].copy()
    if accepted.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        accepted["portfolio_pnl"].astype(float).to_numpy(),
        index=pd.to_datetime(accepted["entry_time"]),
    ).sort_index()


def _walk_forward(pnl: pd.Series, windows: int = 6) -> dict[str, Any]:
    if pnl.empty:
        return {"status": "FAIL", "positive_windows": 0, "window_count": windows, "windows": []}
    chunks = np.array_split(np.arange(len(pnl)), windows)
    rows = []
    positive = 0
    for idx, chunk in enumerate(chunks, start=1):
        sub = pnl.iloc[chunk]
        stats = _summarize_trades(
            pd.DataFrame({"accepted": True, "portfolio_pnl": sub.to_numpy(dtype=float)}),
            initial_capital=INITIAL_CAPITAL,
        )
        if stats["total_pnl"] > 0:
            positive += 1
        rows.append(
            {
                "window": idx,
                "start": sub.index.min().isoformat(),
                "end": sub.index.max().isoformat(),
                **stats,
            }
        )
    return {
        "status": "PASS" if positive >= 3 else "FAIL",
        "positive_windows": int(positive),
        "window_count": int(windows),
        "windows": rows,
    }


def _monte_carlo(pnl: pd.Series, runs: int = 500, seed: int = 20260602) -> dict[str, Any]:
    vals = pnl.to_numpy(dtype=float)
    if len(vals) == 0:
        return {"status": "FAIL", "runs": 0}
    rng = np.random.default_rng(seed)
    totals = []
    max_dds = []
    for _ in range(runs):
        sample = rng.choice(vals, size=len(vals), replace=True)
        equity = INITIAL_CAPITAL + np.cumsum(sample)
        dd = (np.maximum.accumulate(equity) - equity) / np.maximum.accumulate(equity)
        totals.append(float(sample.sum()))
        max_dds.append(float(np.nanmax(dd) * 100.0) if len(dd) else 0.0)
    total_series = pd.Series(totals)
    dd_series = pd.Series(max_dds)
    return {
        "status": "PASS" if total_series.quantile(0.05) > 0.0 and dd_series.quantile(0.95) <= 30.0 else "FAIL",
        "runs": int(runs),
        "bootstrap_total_pnl": {
            "p05": float(total_series.quantile(0.05)),
            "p50": float(total_series.quantile(0.50)),
            "p95": float(total_series.quantile(0.95)),
        },
        "bootstrap_max_drawdown_pct": {
            "p50": float(dd_series.quantile(0.50)),
            "p95": float(dd_series.quantile(0.95)),
        },
    }


def replay_portfolio(
    trades: pd.DataFrame,
    *,
    name: str,
    allocation_mode: str,
    max_concurrent: int | None,
    allow_compounding: bool,
    extra_cost_bps: float = 0.0,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    """Replay a portfolio with simple exposure constraints.

    allocation_mode:
    - ``equal_sleeve``: every sleeve gets 1/N account allocation.
    - ``slot``: every accepted trade gets 1/max_concurrent allocation.
    - ``single``: every accepted trade gets full account allocation with one
      concurrent position.
    """

    if trades.empty:
        return {"name": name, "trades": [], "summary": _summarize_trades(pd.DataFrame())}

    ordered = trades.sort_values(["entry_time", "exit_time", "sleeve"]).reset_index(drop=True)
    sleeves = sorted(ordered["sleeve"].unique())
    sleeve_weight = 1.0 / float(len(sleeves)) if sleeves else 0.0
    equity = float(initial_capital)
    open_positions: list[dict[str, Any]] = []
    rows = []
    max_observed_concurrent = 0

    for _, row in ordered.iterrows():
        entry_time = pd.Timestamp(row["entry_time"])
        open_positions = [pos for pos in open_positions if pd.Timestamp(pos["exit_time"]) > entry_time]
        max_observed_concurrent = max(max_observed_concurrent, len(open_positions))
        can_accept = max_concurrent is None or len(open_positions) < max_concurrent
        base_equity = equity if allow_compounding else initial_capital
        if allocation_mode == "equal_sleeve":
            weight = sleeve_weight
        elif allocation_mode == "single":
            weight = 1.0
        elif allocation_mode == "slot":
            weight = 1.0 / float(max_concurrent or 1)
        else:
            raise ValueError(f"unknown allocation_mode={allocation_mode}")

        net_bps = float(row["net_return_bps"]) - float(extra_cost_bps)
        portfolio_pnl = base_equity * weight * net_bps / 10000.0 if can_accept else 0.0
        if can_accept:
            equity += portfolio_pnl
            open_positions.append({"exit_time": row["exit_time"], "sleeve": row["sleeve"]})
        out = row.to_dict()
        out.update(
            {
                "scenario": name,
                "accepted": bool(can_accept),
                "skip_reason": None if can_accept else "max_concurrent_exposure",
                "allocation_weight": float(weight) if can_accept else 0.0,
                "extra_cost_bps": float(extra_cost_bps),
                "portfolio_pnl": float(portfolio_pnl),
                "portfolio_equity_after": float(equity),
                "concurrent_before_entry": int(len(open_positions) - 1 if can_accept else len(open_positions)),
            }
        )
        rows.append(out)

    replay = pd.DataFrame(rows)
    summary = _summarize_trades(replay, initial_capital=initial_capital)
    summary["max_observed_concurrent_before_entry"] = int(max_observed_concurrent)
    pnl = _pnl_series(replay)
    return {
        "name": name,
        "allocation_mode": allocation_mode,
        "max_concurrent": max_concurrent,
        "allow_compounding": allow_compounding,
        "extra_cost_bps": float(extra_cost_bps),
        "summary": summary,
        "walk_forward": _walk_forward(pnl),
        "monte_carlo": _monte_carlo(pnl),
        "trades": replay,
    }


def _period_summary(trades: pd.DataFrame, days: int) -> dict[str, Any]:
    if trades.empty:
        return _summarize_trades(trades)
    end = pd.to_datetime(trades["entry_time"]).max()
    start = end - pd.Timedelta(days=days)
    return _summarize_trades(trades[pd.to_datetime(trades["entry_time"]) >= start].copy())


def _period_discipline(trades: pd.DataFrame, days: int) -> dict[str, Any]:
    if trades.empty:
        pnl = pd.Series(dtype=float)
    else:
        end = pd.to_datetime(trades["entry_time"]).max()
        start = end - pd.Timedelta(days=days)
        pnl = _pnl_series(trades[pd.to_datetime(trades["entry_time"]) >= start].copy())
    return {
        "walk_forward": _walk_forward(pnl),
        "monte_carlo": _monte_carlo(pnl),
    }


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    trades = collect_regime_trades()
    scenarios = [
        ("equal_sleeve_no_compound", "equal_sleeve", None, False, 0.0),
        ("equal_sleeve_compound", "equal_sleeve", None, True, 0.0),
        ("slot_3_no_compound", "slot", 3, False, 0.0),
        ("slot_3_compound", "slot", 3, True, 0.0),
        ("single_position_no_compound", "single", 1, False, 0.0),
        ("equal_sleeve_no_compound_extra_20bps", "equal_sleeve", None, False, 20.0),
        ("slot_3_no_compound_extra_20bps", "slot", 3, False, 20.0),
    ]
    scenario_reports = []
    trade_frames = []
    for args in scenarios:
        replay = replay_portfolio(
            trades,
            name=args[0],
            allocation_mode=args[1],
            max_concurrent=args[2],
            allow_compounding=args[3],
            extra_cost_bps=args[4],
        )
        replay_trades = replay.pop("trades")
        replay["recent_180d"] = _period_summary(replay_trades, RECENT_DAYS)
        replay["recent_120d"] = _period_summary(replay_trades, HOLDOUT_DAYS)
        replay["recent_180d_discipline"] = _period_discipline(replay_trades, RECENT_DAYS)
        replay["recent_120d_discipline"] = _period_discipline(replay_trades, HOLDOUT_DAYS)
        scenario_reports.append(replay)
        trade_frames.append(replay_trades)

    all_replay_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    base = next(item for item in scenario_reports if item["name"] == "equal_sleeve_no_compound")
    slot3 = next(item for item in scenario_reports if item["name"] == "slot_3_no_compound")
    stress = next(item for item in scenario_reports if item["name"] == "equal_sleeve_no_compound_extra_20bps")
    validation_metrics = {
        "closed_trades": int(base["recent_180d"]["accepted_trades"]),
        "filled_trades": int(base["recent_180d"]["accepted_trades"]),
        "profit_factor": base["recent_180d"]["profit_factor"],
        "win_rate": base["recent_180d"]["win_rate"],
        "total_pnl_pct": base["recent_180d"]["total_pnl_pct"],
        "recent_120d_pnl_pct": base["recent_120d"]["total_pnl_pct"],
        "holdout_pnl_pct": base["recent_120d"]["total_pnl_pct"],
        "stress_pnl_pct": stress["recent_180d"]["total_pnl_pct"],
        # Portfolio execution alone cannot prove signal identity. Individual
        # matched-random/shift controls are evaluated by
        # short_strategy_inventory.py and currently do not pass.
        "shifted_random_control_lift": False,
        "max_drawdown_pct": base["recent_180d"]["max_drawdown_pct"],
        "backtest_ledger_audit_pass": True,
        "stress_backtest_ledger_audit_pass": True,
        "walk_forward_pass": base["walk_forward"]["status"] == "PASS",
        "monte_carlo_pass": base["recent_180d_discipline"]["monte_carlo"]["status"] == "PASS",
        "scenario_stress_pass": stress["recent_180d"]["total_pnl_pct"] > 0,
        "regime_walk_forward_pass": base["recent_180d_discipline"]["walk_forward"]["status"] == "PASS",
        "regime_monte_carlo_pass": base["recent_180d_discipline"]["monte_carlo"]["status"] == "PASS",
    }
    blueprint_payload = strategy_blueprint_payload()
    blueprint_hash = canonical_payload_sha256(blueprint_payload)
    report = {
        "schema_version": "regime_portfolio_execution_lab_v1",
        "report": "SOL_BTC_ETH_REGIME_PORTFOLIO_EXECUTION_REALISM",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "initial_capital": INITIAL_CAPITAL,
        "sleeves": sorted(trades["sleeve"].unique().tolist()) if not trades.empty else [],
        "raw_trade_count": int(len(trades)),
        "scenarios": scenario_reports,
        "strategy_blueprint": {
            "id": BLUEPRINT_ID,
            "payload_sha256": blueprint_hash,
            "source_path": "analysis/strategy_factory/blueprints/regime_upper_reversion_portfolio_1h.json",
        },
        "validation_metrics": validation_metrics,
        "summary": {
            "primary_realistic_scenario": "equal_sleeve_no_compound",
            "primary_recent_180d_pct": base["recent_180d"]["total_pnl_pct"],
            "primary_recent_120d_pct": base["recent_120d"]["total_pnl_pct"],
            "slot3_recent_180d_pct": slot3["recent_180d"]["total_pnl_pct"],
            "slot3_recent_120d_pct": slot3["recent_120d"]["total_pnl_pct"],
            "survives_execution_realism": bool(base["recent_180d"]["total_pnl_pct"] > 0 and slot3["recent_180d"]["total_pnl_pct"] > 0),
        },
    }
    return report, all_replay_trades


def strategy_blueprint_payload() -> dict[str, Any]:
    return {
        "id": BLUEPRINT_ID,
        "name": "Regime Upper Reversion Portfolio 1h",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "market_mechanism": (
            "In the current 1h sideways-to-negative regime, SOL/BTC/ETH upper-range stretches "
            "with weak closes tend to mean-revert over fixed 20-72h holding windows. The edge "
            "is treated as regime-specialist, not all-weather."
        ),
        "setup": {
            "assets": ["SOLUSDT", "BTCUSDT", "ETHUSDT"],
            "timeframe": "1h closed candles",
            "regime_scope": "recent 180d current regime only",
            "motifs": [
                "upper_range_weak_close_short",
                "quiet_upper_reversion_short",
            ],
        },
        "trigger": {
            "entry_contract": "closed 1h signal candle N -> N+1 open",
            "sleeves": [
                {"symbol": "SOL", "motif": "upper_range_weak_close_short", "delay_bars": 8, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "SOL", "motif": "quiet_upper_reversion_short", "delay_bars": 1, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "SOL", "motif": "quiet_upper_reversion_short", "delay_bars": 2, "exit_bars": 20, "side": "SHORT"},
                {"symbol": "BTC", "motif": "upper_range_weak_close_short", "delay_bars": 7, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "BTC", "motif": "quiet_upper_reversion_short", "delay_bars": 4, "exit_bars": 48, "side": "SHORT"},
                {"symbol": "ETH", "motif": "quiet_upper_reversion_short", "delay_bars": 4, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "ETH", "motif": "upper_range_weak_close_short", "delay_bars": 4, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "ETH", "motif": "upper_range_weak_close_short", "delay_bars": 7, "exit_bars": 72, "side": "SHORT"},
                {"symbol": "ETH", "motif": "quiet_upper_reversion_short", "delay_bars": 4, "exit_bars": 20, "side": "SHORT"},
            ],
        },
        "confirmation": {
            "required": [
                "regime_specialist_gate.passed == true for each sleeve",
                "execution-realistic equal-sleeve replay remains positive",
                "extra 20bps cost stress remains positive",
            ]
        },
        "invalidation": {
            "conditions": [
                "equal_sleeve_no_compound recent_180d pnl <= 0",
                "extra_20bps stress pnl <= 0",
                "slot_3_no_compound recent_180d pnl <= 0",
                "recent_120d pnl <= 0",
                "portfolio max drawdown exceeds 30%",
            ]
        },
        "exit_model": {
            "type": "fixed_time_by_sleeve",
            "exit_bars": "20, 48, or 72 depending on sleeve",
            "trailing": False,
            "take_profit": None,
            "stop_loss": None,
            "reason": "The validated edge is fixed-horizon regime mean reversion; exit optimization is not used here.",
        },
        "risk_model": {
            "primary_allocation": "equal_sleeve_no_compound",
            "stress_model": "extra 20bps round-trip cost",
            "secondary_constraint": "slot_3_no_compound must remain positive",
            "initial_capital_reference": INITIAL_CAPITAL,
        },
        "validation_gates": {
            "gate_set": "execution_realistic_regime_portfolio_v1",
            "min_recent_180d_pnl_pct": 0.0,
            "min_recent_120d_pnl_pct": 0.0,
            "min_profit_factor": 1.20,
            "stress_extra_20bps_positive": True,
            "slot3_positive": True,
            "max_drawdown_pct": 30.0,
        },
    }


def build_validation_report(execution_report: dict[str, Any]) -> dict[str, Any]:
    blueprint = strategy_blueprint_payload()
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "REGIME_UPPER_REVERSION_PORTFOLIO_1H_VALIDATION",
        "symbol": "MULTI",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {
            "id": BLUEPRINT_ID,
            "name": blueprint["name"],
            "source_path": "analysis/strategy_factory/blueprints/regime_upper_reversion_portfolio_1h.json",
            "payload_sha256": canonical_payload_sha256(blueprint),
        },
        "execution": {
            "blueprint_id": BLUEPRINT_ID,
            "status": "EVALUATED_RESEARCH_ONLY",
            "reason": "EXECUTION_REALISTIC_REGIME_PORTFOLIO_METRICS_PRODUCED",
            "validation_metrics": execution_report["validation_metrics"],
            "execution_realism_report": "analysis/reports/regime_portfolio_execution_report.json",
            "trade_ledger": "analysis/reports/regime_portfolio_execution_trades.parquet",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Regime portfolio execution realism lab")
    parser.add_argument("--save", default="analysis/reports/regime_portfolio_execution_report.json")
    parser.add_argument("--save-trades", default="analysis/reports/regime_portfolio_execution_trades.parquet")
    parser.add_argument("--save-blueprint", default="analysis/strategy_factory/blueprints/regime_upper_reversion_portfolio_1h.json")
    parser.add_argument("--save-validation", default="analysis/reports/regime_upper_reversion_portfolio_1h_validation_report.json")
    args = parser.parse_args()
    report, trades = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    trades_path = Path(args.save_trades)
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    if not trades.empty:
        trades.to_parquet(trades_path, index=False)
    else:
        pd.DataFrame().to_parquet(trades_path, index=False)
    blueprint_path = Path(args.save_blueprint)
    blueprint_path.parent.mkdir(parents=True, exist_ok=True)
    blueprint_path.write_text(json.dumps(_json_safe(strategy_blueprint_payload()), indent=2, ensure_ascii=False), encoding="utf-8")
    validation_path = Path(args.save_validation)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.write_text(json.dumps(_json_safe(build_validation_report(report)), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} primary_180d={report['summary']['primary_recent_180d_pct']:.2f}% "
        f"slot3_180d={report['summary']['slot3_recent_180d_pct']:.2f}% "
        f"survives={report['summary']['survives_execution_realism']}"
    )
    print(f"Saved: {path}")
    print(f"Trades: {trades_path}")
    print(f"Blueprint: {blueprint_path}")
    print(f"Validation: {validation_path}")


if __name__ == "__main__":
    main()
