# -*- coding: utf-8 -*-
"""Batch scanner for 2026 high-return long rotation candidates.

This is research-only. It does not create live config, approved strategies, or
strategy candidates. The scanner deliberately treats every tested combination
as a portfolio specification, not as additive PnL from unrelated backtests.
"""

from __future__ import annotations

import argparse
import itertools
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_2026 import select_single_slot_rotation  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_risk_hardening import (  # noqa: E402
    RiskOverlay,
    apply_overlay,
    summarize_overlay,
)
from analysis.strategy_factory.pure_long_multisource_stack import (  # noqa: E402
    COMPONENTS,
    Component,
    run_stack,
)
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import _fill_prices  # noqa: E402


REGIME_START = pd.Timestamp("2026-01-01")
TARGET_RETURN_PCT = 200.0
STRESS_BPS = 20.0
CONTROL_SHIFTS = (-6, -4, -2, -1, 1, 2, 4, 6)
RANDOM_RUNS = 30
MC_DD_LIMIT_PCT = 70.0
DD_LIMIT_PCT = 55.0


@dataclass(frozen=True)
class SymbolStack:
    symbol: str
    components: tuple[Component, ...]

    @property
    def id(self) -> str:
        keys = "+".join(component.key for component in self.components)
        return f"{self.symbol}::{keys}"


@dataclass(frozen=True)
class PortfolioSpec:
    stacks: tuple[SymbolStack, ...]

    @property
    def id(self) -> str:
        return "portfolio::" + "||".join(stack.id for stack in self.stacks)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(stack.symbol for stack in self.stacks)


def all_symbol_stacks() -> list[SymbolStack]:
    stacks: list[SymbolStack] = []
    for symbol, components in COMPONENTS.items():
        for size in range(1, len(components) + 1):
            for subset in itertools.combinations(components, size):
                stacks.append(SymbolStack(symbol=symbol, components=subset))
    return stacks


def _stack_quick_score(trades: pd.DataFrame) -> float:
    if trades.empty:
        return -1e9
    recent = trades[pd.to_datetime(trades["entry_time"]) >= REGIME_START].copy()
    if recent.empty:
        return -1e9
    returns = pd.to_numeric(recent["net_return_bps"], errors="coerce").fillna(0.0) / 10000.0
    equity_return = float((np.prod(1.0 + returns) - 1.0) * 100.0)
    return equity_return + 0.25 * float(len(recent))


def build_stack_cache(
    frames: dict[str, pd.DataFrame],
    *,
    max_stacks_per_symbol: int | None = None,
    shift: int = 0,
) -> dict[str, dict[str, pd.DataFrame]]:
    by_symbol: dict[str, list[tuple[SymbolStack, pd.DataFrame, float]]] = {symbol: [] for symbol in COMPONENTS}
    for stack in all_symbol_stacks():
        trades = run_stack(frames[stack.symbol], stack.components, shift=shift)
        if not trades.empty:
            trades = trades[pd.to_datetime(trades["entry_time"]) >= REGIME_START].copy()
            trades["symbol"] = stack.symbol
            trades["stack_id"] = stack.id
        by_symbol[stack.symbol].append((stack, trades, _stack_quick_score(trades)))

    cache: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol, rows in by_symbol.items():
        rows.sort(key=lambda item: item[2], reverse=True)
        if max_stacks_per_symbol is not None:
            rows = rows[:max_stacks_per_symbol]
        cache[symbol] = {stack.id: trades for stack, trades, _ in rows}
    return cache


def build_portfolio_specs(stack_cache: dict[str, dict[str, pd.DataFrame]]) -> list[PortfolioSpec]:
    choices: list[list[SymbolStack | None]] = []
    stack_by_id = {stack.id: stack for stack in all_symbol_stacks()}
    for symbol in sorted(stack_cache):
        symbol_choices: list[SymbolStack | None] = [None]
        symbol_choices.extend(stack_by_id[stack_id] for stack_id in stack_cache[symbol])
        choices.append(symbol_choices)

    specs: list[PortfolioSpec] = []
    for combo in itertools.product(*choices):
        stacks = tuple(stack for stack in combo if stack is not None)
        if stacks:
            specs.append(PortfolioSpec(stacks=stacks))
    return specs


def spec_from_id(candidate_id: str) -> PortfolioSpec:
    stack_by_id = {stack.id: stack for stack in all_symbol_stacks()}
    if not candidate_id.startswith("portfolio::"):
        raise ValueError(f"candidate_id must start with portfolio::, got {candidate_id}")
    stack_ids = candidate_id.removeprefix("portfolio::").split("||")
    try:
        stacks = tuple(stack_by_id[stack_id] for stack_id in stack_ids)
    except KeyError as exc:
        raise ValueError(f"unknown stack id in candidate_id: {exc}") from exc
    return PortfolioSpec(stacks=stacks)


def candidate_trades_from_cache(spec: PortfolioSpec, stack_cache: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for stack in spec.stacks:
        trades = stack_cache.get(stack.symbol, {}).get(stack.id, pd.DataFrame())
        if not trades.empty:
            rows.append(trades)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values(
        ["entry_time", "symbol", "component"], kind="mergesort"
    ).reset_index(drop=True)


def build_selected_stack_cache(
    frames: dict[str, pd.DataFrame],
    stacks: list[SymbolStack] | tuple[SymbolStack, ...],
    *,
    shift: int = 0,
) -> dict[str, dict[str, pd.DataFrame]]:
    cache: dict[str, dict[str, pd.DataFrame]] = {symbol: {} for symbol in COMPONENTS}
    for stack in stacks:
        trades = run_stack(frames[stack.symbol], stack.components, shift=shift)
        if not trades.empty:
            trades = trades[pd.to_datetime(trades["entry_time"]) >= REGIME_START].copy()
            trades["symbol"] = stack.symbol
            trades["stack_id"] = stack.id
        cache[stack.symbol][stack.id] = trades
    return cache


def rotation_ledger(spec: PortfolioSpec, stack_cache: dict[str, dict[str, pd.DataFrame]]) -> tuple[pd.DataFrame, dict[str, int]]:
    candidates = candidate_trades_from_cache(spec, stack_cache)
    return select_single_slot_rotation(candidates)


def overlay_universe() -> tuple[RiskOverlay, ...]:
    return (
        RiskOverlay(
            name="static_BTC5_SOL4_ETH5",
            leverage={"BTC": 5, "SOL": 4, "ETH": 5},
            rationale="High-return static research overlay, capped at 5x per symbol.",
        ),
        RiskOverlay(
            name="cooldown_BTC5_SOL4_ETH5_loss5_n5_scale25",
            leverage={"BTC": 5, "SOL": 4, "ETH": 5},
            cooldown_scope="global",
            trigger_loss_pct=-5.0,
            cooldown_trades=5,
            cooldown_scale=0.25,
            rationale="Same leverage budget with causal post-loss deleveraging.",
        ),
        RiskOverlay(
            name="conservative_BTC4_SOL3_ETH4_loss5_n5_scale25",
            leverage={"BTC": 4, "SOL": 3, "ETH": 4},
            cooldown_scope="global",
            trigger_loss_pct=-5.0,
            cooldown_trades=5,
            cooldown_scale=0.25,
            rationale="Lower leverage control overlay for risk sanity.",
        ),
    )


def _summarize_returns_fast(returns: pd.Series) -> dict[str, Any]:
    returns = pd.to_numeric(returns, errors="coerce").dropna()
    if returns.empty:
        return {
            "trades": 0,
            "compounded_return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "worst_trade_pct": None,
            "best_trade_pct": None,
        }
    equity = (1.0 + returns).cumprod()
    drawdown = (equity.cummax() - equity) / equity.cummax()
    positive = returns[returns > 0].sum()
    negative = -returns[returns < 0].sum()
    return {
        "trades": int(len(returns)),
        "compounded_return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "win_rate": float((returns > 0).mean()),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "worst_trade_pct": float(returns.min() * 100.0),
        "best_trade_pct": float(returns.max() * 100.0),
    }


def _calendar_fast(overlay_ledger: pd.DataFrame) -> dict[str, Any]:
    entry = pd.to_datetime(overlay_ledger["entry_time"])
    periods = {
        "q1": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")),
        "q2": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")),
        "q3_to_date": (pd.Timestamp("2026-07-01"), pd.Timestamp.max),
    }
    return {
        name: _summarize_returns_fast(
            overlay_ledger.loc[(entry >= start) & (entry < end), "portfolio_return_pct"] / 100.0
        )
        for name, (start, end) in periods.items()
    }


def _summarize_overlay_fast(overlay_ledger: pd.DataFrame) -> dict[str, Any]:
    summary = _summarize_returns_fast(overlay_ledger["portfolio_return_pct"] / 100.0)
    summary.update(
        {
            "deleveraged_trades": int(overlay_ledger["deleveraged"].sum()),
            "average_effective_leverage": float(overlay_ledger["effective_leverage"].mean()),
            "calendar": _calendar_fast(overlay_ledger),
        }
    )
    return summary


def quick_evaluate(spec: PortfolioSpec, overlay: RiskOverlay, stack_cache: dict[str, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    ledger, overlap = rotation_ledger(spec, stack_cache)
    if ledger.empty:
        return {
            "candidate_id": spec.id,
            "overlay": overlay.name,
            "symbols": list(spec.symbols),
            "trades": 0,
            "compounded_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "overlap": overlap,
        }
    overlay_ledger = apply_overlay(ledger, overlay, stress_bps=STRESS_BPS)
    summary = _summarize_overlay_fast(overlay_ledger)
    return {
        "candidate_id": spec.id,
        "overlay": overlay.name,
        "symbols": list(spec.symbols),
        "components": {stack.symbol: [component.key for component in stack.components] for stack in spec.stacks},
        "trades": summary["trades"],
        "compounded_return_pct": summary["compounded_return_pct"],
        "max_drawdown_pct": summary["max_drawdown_pct"],
        "profit_factor": summary["profit_factor"],
        "win_rate": summary["win_rate"],
        "worst_trade_pct": summary["worst_trade_pct"],
        "best_trade_pct": summary["best_trade_pct"],
        "deleveraged_trades": summary["deleveraged_trades"],
        "average_effective_leverage": summary["average_effective_leverage"],
        "calendar": summary["calendar"],
        "overlap": overlap,
    }


def _candidate_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["candidate_id"]), str(row["overlay"])


def shifted_controls(
    spec: PortfolioSpec,
    overlay: RiskOverlay,
    frames: dict[str, pd.DataFrame],
    real_return_pct: float,
    shifted_caches: dict[int, dict[str, dict[str, pd.DataFrame]]] | None = None,
) -> dict[str, Any]:
    shifted_rows = {}
    better_or_equal = []
    for shift in CONTROL_SHIFTS:
        selected = shifted_caches[shift] if shifted_caches and shift in shifted_caches else build_selected_stack_cache(
            frames, spec.stacks, shift=shift
        )
        row = quick_evaluate(spec, overlay, selected)
        shifted_rows[str(shift)] = {
            "trades": row["trades"],
            "compounded_return_pct": row["compounded_return_pct"],
            "max_drawdown_pct": row["max_drawdown_pct"],
            "profit_factor": row["profit_factor"],
        }
        if row["compounded_return_pct"] >= real_return_pct:
            better_or_equal.append(str(shift))
    return {
        "status": "PASS" if not better_or_equal else "FAIL",
        "better_or_equal_shifted": better_or_equal,
        "shifted": shifted_rows,
    }


def random_controls(
    spec: PortfolioSpec,
    overlay: RiskOverlay,
    frames: dict[str, pd.DataFrame],
    real_ledger: pd.DataFrame,
    *,
    runs: int = RANDOM_RUNS,
    seed: int = 20260707,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    returns = []
    component_counts = (
        real_ledger.groupby(["symbol", "component"]).size().to_dict() if not real_ledger.empty else {}
    )
    for _ in range(runs):
        rows = []
        for stack in spec.stacks:
            frame = frames[stack.symbol]
            for component in stack.components:
                count = int(component_counts.get((stack.symbol, component.key), 0))
                max_signal_idx = len(frame) - component.exit_bars - 2
                eligible = np.flatnonzero(np.asarray(frame.index >= REGIME_START))
                eligible = eligible[eligible <= max_signal_idx]
                if count <= 0 or len(eligible) < count:
                    continue
                sampled = np.sort(rng.choice(eligible, size=count, replace=False))
                for signal_idx in sampled:
                    fill = _fill_prices(frame, int(signal_idx), component.exit_bars, exit_model=component.exit_model)
                    if fill is None:
                        continue
                    fill["component"] = component.key
                    fill["symbol"] = stack.symbol
                    fill["stack_id"] = stack.id
                    rows.append(fill)
        candidates = pd.DataFrame(rows) if rows else pd.DataFrame()
        ledger, _ = select_single_slot_rotation(candidates)
        if ledger.empty:
            returns.append(0.0)
            continue
        overlay_ledger = apply_overlay(ledger, overlay, stress_bps=STRESS_BPS)
        returns.append(float(summarize_overlay(overlay_ledger)["compounded_return_pct"]))

    series = pd.Series(returns, dtype=float)
    p90 = float(series.quantile(0.90)) if len(series) else None
    real_return = float(
        summarize_overlay(apply_overlay(real_ledger, overlay, stress_bps=STRESS_BPS))["compounded_return_pct"]
    ) if not real_ledger.empty else 0.0
    return {
        "status": "PASS" if p90 is not None and real_return > p90 else "FAIL",
        "runs": int(runs),
        "seed": int(seed),
        "real_return_pct": real_return,
        "return_pct": {
            "p50": float(series.quantile(0.50)) if len(series) else None,
            "p90": p90,
            "p95": float(series.quantile(0.95)) if len(series) else None,
            "max": float(series.max()) if len(series) else None,
        },
    }


def candidate_failed_gates(row: dict[str, Any], controls: dict[str, Any] | None = None) -> list[str]:
    calendar = row.get("calendar", {})
    q1 = calendar.get("q1", {}).get("compounded_return_pct", 0.0)
    q2 = calendar.get("q2", {}).get("compounded_return_pct", 0.0)
    mc_p95 = row.get("monte_carlo_order_risk", {}).get("max_drawdown_pct", {}).get("p95")
    failed = []
    if row["compounded_return_pct"] < TARGET_RETURN_PCT:
        failed.append("return_below_200")
    if row["trades"] < 30:
        failed.append("trades_lt_30")
    if controls is None:
        failed.append("full_controls_not_run")
        return failed
    if q1 <= 0.0:
        failed.append("q1_not_positive")
    if q2 <= 0.0:
        failed.append("q2_not_positive")
    if row["max_drawdown_pct"] > DD_LIMIT_PCT:
        failed.append("drawdown_gt_limit")
    if mc_p95 is not None and mc_p95 > MC_DD_LIMIT_PCT:
        failed.append("mc_p95_drawdown_gt_limit")
    if controls:
        if controls.get("shifted", {}).get("status") != "PASS":
            failed.append("shifted_controls")
        if controls.get("random", {}).get("status") != "PASS":
            failed.append("random_controls")
    return failed


def classify_candidate(row: dict[str, Any], controls: dict[str, Any] | None = None) -> str:
    failed = candidate_failed_gates(row, controls)
    if "return_below_200" in failed:
        return "BELOW_200"
    if "trades_lt_30" in failed:
        return "TARGET_200_TOO_FEW_TRADES"
    if "full_controls_not_run" in failed:
        return "TARGET_200_PENDING_FULL_CONTROLS"
    return "TARGET_200_BATCH_PASS_RESEARCH_ONLY" if not failed else "TARGET_200_RESEARCH_MORE_GATES_FAIL"


def enrich_candidate(
    row: dict[str, Any],
    spec: PortfolioSpec,
    overlay: RiskOverlay,
    frames: dict[str, pd.DataFrame],
    stack_cache: dict[str, dict[str, pd.DataFrame]],
    random_runs: int = RANDOM_RUNS,
    shifted_caches: dict[int, dict[str, dict[str, pd.DataFrame]]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    ledger, overlap = rotation_ledger(spec, stack_cache)
    overlay_ledger = apply_overlay(ledger, overlay, stress_bps=STRESS_BPS) if not ledger.empty else pd.DataFrame()
    summary = summarize_overlay(overlay_ledger) if not overlay_ledger.empty else {}
    row = dict(row)
    if summary:
        row.update(
            {
                "monte_carlo_order_risk": summary["monte_carlo_order_risk"],
                "calendar": summary["calendar"],
                "overlap": overlap,
            }
        )
    controls = {
        "shifted": shifted_controls(spec, overlay, frames, row["compounded_return_pct"], shifted_caches=shifted_caches),
        "random": random_controls(spec, overlay, frames, ledger, runs=random_runs),
    }
    row["controls"] = controls
    row["failed_gates"] = candidate_failed_gates(row, controls)
    row["decision"] = classify_candidate(row, controls)
    return row, overlay_ledger


def build_report(
    *,
    max_stacks_per_symbol: int | None = None,
    target_only_full_controls: bool = True,
    top_n_full_controls: int = 10,
    random_runs: int = RANDOM_RUNS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frames = {symbol: frame_for(symbol) for symbol in COMPONENTS}
    stack_cache = build_stack_cache(frames, max_stacks_per_symbol=max_stacks_per_symbol)
    specs = build_portfolio_specs(stack_cache)
    spec_by_id = {spec.id: spec for spec in specs}
    overlays = overlay_universe()
    overlay_by_name = {overlay.name: overlay for overlay in overlays}

    quick_rows = []
    for spec in specs:
        for overlay in overlays:
            quick_rows.append(quick_evaluate(spec, overlay, stack_cache))
    quick_rows.sort(
        key=lambda row: (
            row["compounded_return_pct"],
            -(row["max_drawdown_pct"] or 0.0),
            row["trades"],
        ),
        reverse=True,
    )

    target_rows = [row for row in quick_rows if row["compounded_return_pct"] >= TARGET_RETURN_PCT]
    full_pool = target_rows if target_only_full_controls else quick_rows[:top_n_full_controls]
    if len(full_pool) > top_n_full_controls:
        full_pool = full_pool[:top_n_full_controls]

    enriched = []
    best_ledger = pd.DataFrame()
    best_return = -1e9
    for row in full_pool:
        spec = spec_by_id[row["candidate_id"]]
        overlay = overlay_by_name[row["overlay"]]
        enriched_row, ledger = enrich_candidate(row, spec, overlay, frames, stack_cache, random_runs=random_runs)
        enriched.append(enriched_row)
        if enriched_row["compounded_return_pct"] > best_return:
            best_return = enriched_row["compounded_return_pct"]
            best_ledger = ledger

    enriched_by_key = {_candidate_key(row): row for row in enriched}
    report_rows = []
    for row in quick_rows:
        report_rows.append(enriched_by_key.get(_candidate_key(row), {**row, "decision": classify_candidate(row)}))

    pass_rows = [row for row in report_rows if row.get("decision") == "TARGET_200_BATCH_PASS_RESEARCH_ONLY"]
    target_fail_rows = [row for row in report_rows if str(row.get("decision", "")).startswith("TARGET_200")]
    report = {
        "schema_version": "high_return_batch_scanner_2026_v1",
        "report": "HIGH_RETURN_BATCH_SCANNER_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_regime": "2026-01-01_to_latest",
        "target_return_pct": TARGET_RETURN_PCT,
        "stress_bps_per_trade": STRESS_BPS,
        "universe": {
            "symbols": sorted(COMPONENTS),
            "component_count": {symbol: len(components) for symbol, components in COMPONENTS.items()},
            "stack_count": {symbol: len(stacks) for symbol, stacks in stack_cache.items()},
            "portfolio_specs": len(specs),
            "overlays": [overlay.name for overlay in overlays],
            "evaluated_rows": len(quick_rows),
            "fully_controlled_rows": len(enriched),
        },
        "controls_contract": {
            "shifted_controls": list(CONTROL_SHIFTS),
            "random_runs": random_runs,
            "random_model": "same per-symbol/component event count, random eligible 2026 timestamps, then same one-slot rotation",
        },
        "risk_contract": {
            "max_drawdown_limit_pct_for_pass": DD_LIMIT_PCT,
            "mc_p95_drawdown_limit_pct_for_pass": MC_DD_LIMIT_PCT,
            "compounding": True,
            "portfolio_slots": 1,
        },
        "summary": {
            "target_200_rows": len(target_rows),
            "target_200_pass_rows": len(pass_rows),
            "target_200_research_more_rows": len(target_fail_rows) - len(pass_rows),
            "best_return_pct": float(report_rows[0]["compounded_return_pct"]) if report_rows else 0.0,
            "best_decision": report_rows[0].get("decision") if report_rows else None,
        },
        "top_candidates": report_rows[:25],
        "pass_candidates": pass_rows,
        "interpretation": (
            "This scanner searches existing 1h long components as portfolio specifications. "
            "A row is not live-ready; passing means it survived the batch research gates in the 2026 regime only."
        ),
        "limitations": [
            "The component universe is existing research output, not a pristine out-of-sample alpha library.",
            "2026-specialized selection can still overfit the current regime.",
            "Random controls preserve event count but not every latent market-state dependency.",
            "Exact exchange liquidation, order-book slippage, and live fill uncertainty are not modeled here.",
        ],
    }
    return report, best_ledger


def build_finalist_batch_from_report(
    source_report: Path,
    *,
    max_finalists: int = 20,
    random_runs: int = RANDOM_RUNS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    source = json.loads(source_report.read_text(encoding="utf-8"))
    rows = [
        row
        for row in source.get("top_candidates", [])
        if float(row.get("compounded_return_pct", 0.0)) >= TARGET_RETURN_PCT
        and int(row.get("trades", 0)) >= 30
    ][:max_finalists]
    frames = {symbol: frame_for(symbol) for symbol in COMPONENTS}
    overlay_map = {overlay.name: overlay for overlay in overlay_universe()}
    specs = [spec_from_id(str(row["candidate_id"])) for row in rows]
    unique_stacks = {stack.id: stack for spec in specs for stack in spec.stacks}
    base_cache = build_selected_stack_cache(frames, tuple(unique_stacks.values()))
    shifted_caches = {
        shift: build_selected_stack_cache(frames, tuple(unique_stacks.values()), shift=shift)
        for shift in CONTROL_SHIFTS
    }

    enriched_rows = []
    ledgers = []
    for row, spec in zip(rows, specs, strict=True):
        overlay = overlay_map[str(row["overlay"])]
        enriched, ledger = enrich_candidate(
            row,
            spec,
            overlay,
            frames,
            base_cache,
            random_runs=random_runs,
            shifted_caches=shifted_caches,
        )
        enriched_rows.append(enriched)
        if not ledger.empty:
            tagged = ledger.copy()
            tagged["candidate_id"] = enriched["candidate_id"]
            tagged["candidate_decision"] = enriched["decision"]
            ledgers.append(tagged)

    pass_rows = [row for row in enriched_rows if row["decision"] == "TARGET_200_BATCH_PASS_RESEARCH_ONLY"]
    report = {
        "schema_version": "high_return_batch_scanner_2026_finalist_batch_v1",
        "report": "HIGH_RETURN_BATCH_SCANNER_2026_FINALIST_BATCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_report": str(source_report.relative_to(ROOT) if source_report.is_relative_to(ROOT) else source_report),
        "target_regime": "2026-01-01_to_latest",
        "random_runs": random_runs,
        "summary": {
            "finalists_tested": len(enriched_rows),
            "pass": len(pass_rows),
            "research_more": len(enriched_rows) - len(pass_rows),
            "best_return_pct": float(enriched_rows[0]["compounded_return_pct"]) if enriched_rows else 0.0,
            "best_decision": enriched_rows[0]["decision"] if enriched_rows else None,
        },
        "finalists": enriched_rows,
        "pass_candidates": pass_rows,
        "interpretation": (
            "This report applies the expensive shifted/random/MC controls to the +200% rows found by the quick scanner. "
            "It is research-only and does not approve live trading."
        ),
    }
    ledger_out = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    return report, ledger_out


def build_finalist_report(
    candidate_id: str,
    overlay_name: str,
    *,
    random_runs: int = RANDOM_RUNS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    spec = spec_from_id(candidate_id)
    overlay_map = {overlay.name: overlay for overlay in overlay_universe()}
    if overlay_name not in overlay_map:
        raise ValueError(f"unknown overlay={overlay_name}; available={sorted(overlay_map)}")
    overlay = overlay_map[overlay_name]
    frames = {symbol: frame_for(symbol) for symbol in COMPONENTS}
    selected_cache = {symbol: {} for symbol in COMPONENTS}
    for stack in spec.stacks:
        trades = run_stack(frames[stack.symbol], stack.components)
        if not trades.empty:
            trades = trades[pd.to_datetime(trades["entry_time"]) >= REGIME_START].copy()
            trades["symbol"] = stack.symbol
            trades["stack_id"] = stack.id
        selected_cache[stack.symbol][stack.id] = trades
    quick = quick_evaluate(spec, overlay, selected_cache)
    enriched, ledger = enrich_candidate(
        quick,
        spec,
        overlay,
        frames,
        selected_cache,
        random_runs=random_runs,
    )
    report = {
        "schema_version": "high_return_batch_scanner_2026_finalist_v1",
        "report": "HIGH_RETURN_BATCH_SCANNER_2026_FINALIST",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_regime": "2026-01-01_to_latest",
        "candidate": enriched,
        "interpretation": (
            "This is a single finalist candidate with full shifted/random/MC controls. "
            "It is still research-only and not a live strategy."
        ),
    }
    return report, ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_return_batch_scanner_2026_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/high_return_batch_scanner_2026_ledger.parquet")
    parser.add_argument("--max-stacks-per-symbol", type=int, default=None)
    parser.add_argument("--top-n-full-controls", type=int, default=10)
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--candidate-id", default=None)
    parser.add_argument("--overlay", default="static_BTC5_SOL4_ETH5")
    parser.add_argument("--from-report", default=None)
    parser.add_argument("--max-finalists", type=int, default=20)
    args = parser.parse_args()

    if args.from_report:
        report, ledger = build_finalist_batch_from_report(
            ROOT / args.from_report,
            max_finalists=args.max_finalists,
            random_runs=args.random_runs,
        )
    elif args.candidate_id:
        report, ledger = build_finalist_report(args.candidate_id, args.overlay, random_runs=args.random_runs)
    else:
        report, ledger = build_report(
            max_stacks_per_symbol=args.max_stacks_per_symbol,
            top_n_full_controls=args.top_n_full_controls,
            random_runs=args.random_runs,
        )
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_path = ROOT / args.save_ledger
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(ledger_path, index=False)
    if "summary" in report:
        summary = report["summary"]
        if "target_200_rows" in summary:
            print(
                f"{report['report']} target_rows={summary['target_200_rows']} "
                f"pass={summary['target_200_pass_rows']} best={summary['best_return_pct']:.2f}% "
                f"decision={summary['best_decision']}"
            )
        else:
            print(
                f"{report['report']} finalists={summary.get('finalists_tested', 0)} "
                f"pass={summary.get('pass', 0)} best={summary.get('best_return_pct', 0.0):.2f}% "
                f"decision={summary.get('best_decision')}"
            )
    else:
        candidate = report["candidate"]
        print(
            f"{report['report']} return={candidate['compounded_return_pct']:.2f}% "
            f"trades={candidate['trades']} decision={candidate['decision']}"
        )
    print(f"Saved: {save}")
    print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    main()
