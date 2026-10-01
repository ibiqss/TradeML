# -*- coding: utf-8 -*-
"""Multi-symbol, multi-family research runner for Enhanced Trader.

This runner produces immutable research reports only.  It does not write live
configs, approved strategies, active registry entries or exchange orders.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_allocator import AllocatorConfig, allocate_decisions, validate_leverage_plan
from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.alpha_families import DEFAULT_ALPHA_FAMILIES, evaluate_all_families
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    cost_summary,
    cost_series,
    event_index,
    pnl_for_events,
    random_controls,
    recent_stats,
    shifted_controls,
    summarize_pnl,
    year_stats,
)
from analysis.strategy_factory.blueprint import evaluate_validation_gates
from analysis.strategy_factory.shadow_bundle import build_shadow_bundle
from analysis.strategy_factory.sleeve_inventory import build_sleeve_inventory


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _path_metrics(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> dict[str, Any]:
    if len(events) == 0:
        return {"events": 0, "mfe_bps": None, "mae_bps": None, "mfe_p50_bps": None, "mae_p50_bps": None}
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    open_price = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    positions = frame.index.get_indexer(events)
    mfe: list[float] = []
    mae: list[float] = []
    for position in positions:
        if position < 0 or position + horizon >= len(frame):
            continue
        entry = open_price[position + 1]
        if not np.isfinite(entry) or entry == 0.0:
            continue
        path_high = np.nanmax(high[position + 1 : position + horizon + 1])
        path_low = np.nanmin(low[position + 1 : position + horizon + 1])
        if side == "LONG":
            mfe.append((path_high / entry - 1.0) * 10000.0)
            mae.append((path_low / entry - 1.0) * 10000.0)
        else:
            mfe.append((1.0 - path_low / entry) * 10000.0)
            mae.append((1.0 - path_high / entry) * 10000.0)
    return {
        "events": len(mfe),
        "mfe_bps": float(np.mean(mfe)) if mfe else None,
        "mae_bps": float(np.mean(mae)) if mae else None,
        "mfe_p50_bps": float(np.median(mfe)) if mfe else None,
        "mae_p50_bps": float(np.median(mae)) if mae else None,
    }


def _holdout_stats(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    if len(frame.index) == 0:
        return summarize_pnl(np.array([], dtype=float))
    split = int(len(frame.index) * 0.70)
    holdout_start = frame.index[min(max(split, 0), len(frame.index) - 1)]
    holdout = events[events >= holdout_start]
    return summarize_pnl(pnl_for_events(frame, holdout, config))


def _walk_forward(frame: pd.DataFrame, signal: pd.Series, config: EventStudyConfig, folds: int = 3) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    boundaries = np.linspace(0, len(frame), folds + 1, dtype=int)
    for fold in range(folds):
        start, end = boundaries[fold], boundaries[fold + 1]
        part_index = frame.index[start:end]
        events = event_index(frame, signal.reindex(frame.index).where(frame.index.isin(part_index), False), config.horizon)
        results.append({"fold": fold + 1, "start": part_index[0] if len(part_index) else None, "end": part_index[-1] if len(part_index) else None, **summarize_pnl(pnl_for_events(frame, events, config))})
    positive_folds = sum(1 for item in results if (item.get("total_pnl_bps") or 0.0) > 0.0)
    return {"folds": results, "positive_fold_count": positive_folds, "fold_count": folds}


def _monte_carlo(pnl: np.ndarray, runs: int = 500, seed: int = 20260822) -> dict[str, Any]:
    if len(pnl) == 0 or int(runs) <= 0:
        return {"runs": 0}
    rng = np.random.default_rng(seed)
    drawdowns = []
    terminal = []
    for _ in range(runs):
        path = rng.permutation(pnl)
        equity = np.cumsum(path)
        drawdowns.append(float((np.maximum.accumulate(equity) - equity).max()))
        terminal.append(float(equity[-1]))
    return {
        "runs": runs,
        "terminal_pnl_p05_bps": float(np.quantile(terminal, 0.05)),
        "terminal_pnl_p50_bps": float(np.quantile(terminal, 0.50)),
        "max_drawdown_p95_bps": float(np.quantile(drawdowns, 0.95)),
        "terminal_positive_rate": float(np.mean(np.asarray(terminal) > 0.0)),
    }


def _scenario_stress(pnl: np.ndarray, costs: pd.Series | None = None) -> dict[str, Any]:
    if len(pnl) == 0:
        return {"trades": 0, "net_pnl_bps": None, "worst_trade_removed_pnl_bps": None}
    values = np.asarray(pnl, dtype=float)
    cost_penalty = float(costs.mean()) if costs is not None and len(costs) else 0.0
    stressed = values - cost_penalty
    without_best = np.delete(stressed, int(np.argmax(stressed))) if len(stressed) > 1 else np.array([], dtype=float)
    return {
        "trades": int(len(stressed)),
        "net_pnl_bps": float(stressed.sum()),
        "median_trade_bps": float(np.median(stressed)),
        "worst_trade_removed_pnl_bps": float(without_best.sum()) if len(without_best) else None,
        "stress_cost_penalty_bps": cost_penalty,
    }


def _validation_gate_result(
    stats: dict[str, Any],
    recent_120d: dict[str, Any],
    holdout: dict[str, Any],
    stress: dict[str, Any],
    shifted: dict[str, Any],
    random: dict[str, Any],
    walk_forward: dict[str, Any],
    monte_carlo: dict[str, Any],
) -> dict[str, Any]:
    actual_total = float(stats.get("total_pnl_bps") or -np.inf)
    random_p50 = (random.get("total_pnl_bps") or {}).get("p50") if isinstance(random, dict) else None
    shifted_totals = [
        float(item.get("total_pnl_bps"))
        for item in shifted.values()
        if isinstance(item, dict) and item.get("total_pnl_bps") is not None
    ]
    metrics = {
        "closed_trades": stats.get("trades", 0),
        "profit_factor": stats.get("profit_factor"),
        "recent_120d_pnl_pct": float(recent_120d.get("total_pnl_bps") or -np.inf) / 100.0,
        "holdout_pnl_pct": float(holdout.get("total_pnl_bps") or -np.inf) / 100.0,
        "stress_pnl_pct": float(stress.get("net_pnl_bps") or -np.inf) / 100.0,
        "max_drawdown_pct": float(stats.get("max_drawdown_bps") or np.inf) / 100.0,
        "shifted_random_control_lift": bool(
            random_p50 is not None
            and actual_total > float(random_p50)
            and (not shifted_totals or actual_total > max(shifted_totals))
        ),
        # These audits are intentionally false until the dedicated ledger and
        # stress audit artifacts are attached to the research run.
        "backtest_ledger_audit_pass": False,
        "stress_backtest_ledger_audit_pass": False,
        "walk_forward_pass": int(walk_forward.get("positive_fold_count", 0)) >= 2,
        "monte_carlo_pass": float(monte_carlo.get("terminal_positive_rate", 0.0)) >= 0.50,
        "scenario_stress_pass": float(stress.get("net_pnl_bps") or -np.inf) > 0.0,
    }
    return {
        "metrics": _json_safe(metrics),
        "decision": evaluate_validation_gates(metrics, gate_set="standard_1h_v1"),
    }


def _large_move_recall(frame: pd.DataFrame, entered: pd.Series, horizon: int) -> dict[str, Any]:
    future_move = (pd.to_numeric(frame["close"], errors="coerce").shift(-horizon) / frame["close"] - 1.0).abs()
    threshold = future_move.quantile(0.90)
    large = future_move.ge(threshold) & future_move.notna()
    signal = entered.reindex(frame.index).fillna(False).astype(bool)
    return {
        "future_move_top_decile_threshold_pct": float(threshold * 100.0) if pd.notna(threshold) else None,
        "large_move_events": int(large.sum()),
        "large_move_recall_same_bar": float((large & signal).sum() / large.sum()) if large.sum() else None,
        "signal_count": int(signal.sum()),
    }


def _family_side_report(
    frame: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    family: str,
    symbol: str,
    timeframe: str,
    side: str,
    horizon: int,
    random_runs: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    signal = decisions["action"].eq("ENTER") & decisions["side"].eq(side)
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=random_runs)
    events = event_index(frame, signal, horizon)
    pnl = pnl_for_events(frame, events, config)
    stats = summarize_pnl(pnl)
    costs = pd.to_numeric(cost_series(frame, config).reindex(events), errors="coerce").dropna()
    event_records = [
        {"timestamp": timestamp, "family": family, "symbol": symbol, "timeframe": timeframe, "side": side, "pnl_bps": float(value)}
        for timestamp, value in zip(events[: len(pnl)], pnl)
    ]
    recent = recent_stats(frame, events, config)
    report = {
        "family": family,
        "symbol": symbol,
        "timeframe": timeframe,
        "side": side,
        "horizon_bars": horizon,
        "metrics": stats,
        "mfe_mae": _path_metrics(frame, events, side, horizon),
        "recent_120d": recent.get("120d", {}),
        "recent_windows": recent,
        "year_stats": year_stats(frame, events, config),
        "holdout_last_30pct": _holdout_stats(frame, events, config),
        "fee_slippage": cost_summary(frame, events, config),
        "shifted_controls": shifted_controls(frame, signal, config),
        "random_controls": random_controls(frame, signal, config),
        "walk_forward": _walk_forward(frame, signal, config),
        "monte_carlo": _monte_carlo(pnl),
        "scenario_stress": _scenario_stress(pnl, costs),
        "large_move_recall": _large_move_recall(frame, signal, horizon),
    }
    report["validation_gates"] = _validation_gate_result(
        report["metrics"],
        report["recent_120d"],
        report["holdout_last_30pct"],
        report["scenario_stress"],
        report["shifted_controls"],
        report["random_controls"],
        report["walk_forward"],
        report["monte_carlo"],
    )
    return _json_safe(report), event_records


def _aggregate_symbol_contribution(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {}
    data = pd.DataFrame(events)
    out: dict[str, Any] = {}
    for symbol, group in data.groupby("symbol"):
        stats = summarize_pnl(group["pnl_bps"].to_numpy(dtype=float))
        out[str(symbol)] = stats
    return out


def _family_correlation(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {}
    data = pd.DataFrame(events)
    pivot = data.pivot_table(index="timestamp", columns="family", values="pnl_bps", aggfunc="sum")
    if pivot.shape[1] < 2:
        return {}
    return pivot.corr().round(4).to_dict()


def _allocator_snapshot(
    frames: dict[str, pd.DataFrame],
    family_decisions: dict[tuple[str, str], pd.DataFrame],
) -> dict[str, Any]:
    if not frames:
        return {"accepted": [], "rejected": [], "reason": "NO_DATA"}
    latest = max(frame.index.max() for frame in frames.values())
    rows: list[pd.DataFrame] = []
    for (symbol, family), decision in family_decisions.items():
        if latest in decision.index:
            rows.append(decision.loc[[latest]].copy())
    if not rows:
        return {"accepted": [], "rejected": [], "reason": "NO_LATEST_DECISIONS"}
    combined = pd.concat(rows, axis=0, ignore_index=True)
    return_frame = pd.DataFrame(
        {symbol: pd.to_numeric(frame["close"], errors="coerce").pct_change(24) for symbol, frame in frames.items()}
    )
    correlation = return_frame.corr(min_periods=24)
    result = allocate_decisions(combined, config=AllocatorConfig(), correlation=correlation)
    return {
        "timestamp": latest,
        "accepted": result.accepted.to_dict(orient="records"),
        "rejected": result.rejected.to_dict(orient="records"),
        "total_risk_fraction": result.total_risk_fraction,
        "total_risk_charge_fraction": result.total_risk_charge_fraction,
    }


def _portfolio_replay(
    frames: dict[str, pd.DataFrame],
    family_decisions: dict[tuple[str, str], pd.DataFrame],
    *,
    horizon: int,
) -> dict[str, Any]:
    """Replay accepted decisions with open-position and portfolio-risk state."""

    rows: list[pd.DataFrame] = []
    for (symbol, family), decision in family_decisions.items():
        part = decision.reset_index()
        if "timestamp" not in part.columns:
            part = part.rename(columns={part.columns[0]: "timestamp"})
        part["symbol"] = symbol
        part["family"] = family
        part = part[part["action"].astype(str).eq("ENTER")]
        if not part.empty:
            rows.append(part)
    if not rows:
        return {"status": "NO_ACCEPTABLE_DECISIONS", "metrics": summarize_pnl(np.array([], dtype=float))}
    decisions = pd.concat(rows, ignore_index=True)
    decisions["timestamp"] = pd.to_datetime(decisions["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    decisions = decisions.dropna(subset=["timestamp"]).sort_values(["timestamp", "confidence"], ascending=[True, False])
    returns = pd.DataFrame({symbol: pd.to_numeric(frame["close"], errors="coerce").pct_change(24) for symbol, frame in frames.items()})
    correlation = returns.corr(min_periods=24)
    cfg = AllocatorConfig()
    price_cache: dict[tuple[str, str], tuple[pd.Series, pd.Series, pd.Series]] = {}
    for symbol, frame in frames.items():
        entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
        exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon)
        for side in ("LONG", "SHORT"):
            config = EventStudyConfig(horizon=horizon, side=side, random_runs=0)
            price_cache[(symbol, side)] = (entry, exit_price, cost_series(frame, config))
    open_positions: dict[str, tuple[pd.Timestamp, float, float, str]] = {}
    allocated: list[dict[str, Any]] = []
    max_open_risk = 0.0
    for timestamp, group in decisions.groupby("timestamp", sort=True):
        expired = [symbol for symbol, (exit_time, _, _, _) in open_positions.items() if timestamp >= exit_time]
        for symbol in expired:
            open_positions.pop(symbol, None)
        open_risk = sum(item[1] for item in open_positions.values())
        open_charge = sum(item[2] for item in open_positions.values())
        accepted_symbols: set[str] = set()
        accepted_same_side: list[tuple[str, str]] = []
        group_charge = 0.0
        for _, accepted in group.iterrows():
            symbol = str(accepted["symbol"]).upper()
            side = str(accepted["side"]).upper()
            if symbol in open_positions or symbol in accepted_symbols:
                continue
            confidence = float(accepted.get("confidence", 0.0))
            stop_pct = float(accepted.get("stop_distance_pct", np.nan))
            if confidence < cfg.min_confidence:
                continue
            leverage_ok, _, _ = validate_leverage_plan(
                stop_pct,
                leverage=cfg.exchange_leverage,
                maintenance_margin_rate=cfg.maintenance_margin_rate,
                buffer_multiple=cfg.liquidation_buffer_multiple,
            )
            if not leverage_ok:
                continue
            correlations = []
            for prior_symbol, prior_side in accepted_same_side:
                if prior_side != side or prior_symbol == symbol:
                    continue
                try:
                    correlations.append(abs(float(correlation.loc[symbol, prior_symbol])))
                except (KeyError, TypeError, ValueError):
                    pass
            max_corr = max(correlations or [0.0])
            risk_charge = cfg.per_trade_risk_fraction * (1.0 + cfg.correlation_risk_penalty * max_corr)
            if open_charge + group_charge + risk_charge > cfg.max_portfolio_risk_fraction + 1e-12:
                continue
            frame = frames.get(symbol)
            if frame is None or timestamp not in frame.index:
                continue
            position = frame.index.get_loc(timestamp)
            if not isinstance(position, (int, np.integer)) or position + horizon >= len(frame):
                continue
            entry_series, exit_series, costs = price_cache[(symbol, side)]
            entry_price = float(entry_series.loc[timestamp]) if pd.notna(entry_series.loc[timestamp]) else np.nan
            exit_price = float(exit_series.loc[timestamp]) if pd.notna(exit_series.loc[timestamp]) else np.nan
            cost = float(costs.loc[timestamp]) if pd.notna(costs.loc[timestamp]) else np.nan
            if not all(np.isfinite(value) for value in (entry_price, exit_price, cost)) or entry_price == 0.0:
                continue
            exit_time = frame.index[position + horizon]
            notional_fraction = cfg.per_trade_risk_fraction / max(stop_pct, 1e-12)
            direction = 1.0 if side == "LONG" else -1.0
            price_pnl_bps = ((exit_price - entry_price) / entry_price) * 10000.0 * direction - cost
            account_pnl_bps = price_pnl_bps * notional_fraction
            record = {
                "timestamp": timestamp,
                "exit_timestamp": exit_time,
                "symbol": symbol,
                "family": str(accepted["family"]),
                "side": side,
                "pnl_bps": float(price_pnl_bps),
                "account_pnl_bps": account_pnl_bps,
                "risk_fraction": cfg.per_trade_risk_fraction,
                "risk_charge_fraction": risk_charge,
            }
            allocated.append(record)
            open_positions[symbol] = (exit_time, cfg.per_trade_risk_fraction, risk_charge, side)
            accepted_symbols.add(symbol)
            accepted_same_side.append((symbol, side))
            group_charge += risk_charge
        max_open_risk = max(max_open_risk, sum(item[1] for item in open_positions.values()))
    if not allocated:
        return {"status": "NO_ALLOCATED_EVENTS", "metrics": summarize_pnl(np.array([], dtype=float)), "max_open_risk_fraction": 0.0}
    data = pd.DataFrame(allocated)
    account_pnl = data["account_pnl_bps"].to_numpy(dtype=float)
    positive = data.loc[data["account_pnl_bps"] > 0.0, "account_pnl_bps"]
    positive_total = float(positive.sum()) if len(positive) else 0.0
    return {
        "status": "REPLAYED",
        "metrics": summarize_pnl(account_pnl),
        "raw_price_metrics": summarize_pnl(data["pnl_bps"].to_numpy(dtype=float)),
        "allocated_events": int(len(data)),
        "max_open_risk_fraction": float(max_open_risk),
        "portfolio_gates": {
            "symbol_count": int(data["symbol"].nunique()),
            "single_event_positive_pnl_share": float(positive.max() / positive_total) if positive_total else None,
            "symbol_breadth_observed": int(data["symbol"].nunique()) >= 2,
            "event_concentration_control_observed": (float(positive.max() / positive_total) < 0.50) if positive_total else False,
        },
        "symbol_contribution": {
            str(symbol): summarize_pnl(group["account_pnl_bps"].to_numpy(dtype=float))
            for symbol, group in data.groupby("symbol")
        },
        "family_correlation": data.pivot_table(index="timestamp", columns="family", values="account_pnl_bps", aggfunc="sum").corr().round(4).to_dict(),
    }


def run_research(
    *,
    symbols: Iterable[str] = ("BTC", "ETH", "SOL"),
    timeframes: Iterable[str] = ("1h", "5m"),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    random_runs: int = 100,
) -> dict[str, Any]:
    """Run all families on pooled/per-symbol datasets without promotion."""

    all_reports: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    allocator_snapshots: dict[str, Any] = {}
    portfolio_replays: dict[str, Any] = {}
    for timeframe in timeframes:
        frames = build_cross_asset_frames(
            symbols,
            timeframe=timeframe,
            data_dir=data_dir,
            micro_dir=micro_dir,
            futures_dir=futures_dir,
        )
        coverage.extend(
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "rows": int(len(frame)),
                "start": frame.index.min(),
                "end": frame.index.max(),
            }
            for symbol, frame in frames.items()
        )
        if not frames:
            continue
        family_decisions: dict[tuple[str, str], pd.DataFrame] = {}
        for symbol, frame in frames.items():
            decisions = evaluate_all_families(
                frame,
                symbol=symbol,
                timeframe=timeframe,
                peer_frames=frames,
                families=DEFAULT_ALPHA_FAMILIES,
            )
            for family, decision in decisions.items():
                family_decisions[(symbol, family)] = decision
                for side in ("LONG", "SHORT"):
                    report, events = _family_side_report(
                        frame,
                        decision,
                        family=family,
                        symbol=symbol,
                        timeframe=timeframe,
                        side=side,
                        horizon=16 if timeframe == "1h" else 96,
                        random_runs=random_runs,
                    )
                    all_reports.append(report)
                    all_events.extend(events)
        allocator_snapshots[timeframe] = _allocator_snapshot(frames, family_decisions)
        portfolio_replays[timeframe] = _portfolio_replay(
            frames,
            family_decisions,
            horizon=16 if timeframe == "1h" else 96,
        )

    pooled = summarize_pnl(pd.DataFrame(all_events)["pnl_bps"].to_numpy(dtype=float)) if all_events else summarize_pnl(np.array([], dtype=float))
    return _json_safe(
        {
            "schema_version": "enhanced_trader_alpha_portfolio_v1",
            "report": "enhanced_trader_multi_alpha_research",
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "active_registry_mutated": False,
            "pipeline_freeze_respected": True,
            "symbols": [str(item).upper() for item in symbols],
            "timeframes": list(timeframes),
            "families": [family.family_id for family in DEFAULT_ALPHA_FAMILIES],
            "legacy_sleeve_inventory": build_sleeve_inventory(),
            "coverage": coverage,
            "family_symbol_side_reports": all_reports,
            "pooled_event_summary": pooled,
            "symbol_contribution": _aggregate_symbol_contribution(all_events),
            "family_correlation": _family_correlation(all_events),
            "allocator_snapshots": allocator_snapshots,
            "allocator_portfolio_replay": portfolio_replays,
            "research_shadow_bundle_spec": build_shadow_bundle(symbols=symbols, timeframes=timeframes),
            "validation_status": "RESEARCH_ONLY_REQUIRES_STANDARD_AND_PORTFOLIO_GATES",
            "shadow_readiness": {
                "immutable_bundle_required": True,
                "minimum_shadow_days": 21,
                "minimum_independent_decisions": 30,
                "backtest_shadow_parity_required": True,
            },
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--timeframes", nargs="+", default=["1h", "5m"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/enhanced_trader_alpha_portfolio_v1.json")
    args = parser.parse_args()
    report = run_research(
        symbols=args.symbols,
        timeframes=args.timeframes,
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        random_runs=args.random_runs,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "reports": len(report["family_symbol_side_reports"]), "coverage": report["coverage"]}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
