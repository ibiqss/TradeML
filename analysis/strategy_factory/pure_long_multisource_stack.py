# -*- coding: utf-8 -*-
"""Single-position multisource long stack for SOL/BTC/ETH 1h.

Combines frozen premium/funding context seeds with newly discovered spot/perp
flow-divergence seeds. One position maximum per coin, no leverage, no
compounding.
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
from analysis.strategy_factory.pure_long_context_target_search import signal_for as context_signal_for  # noqa: E402
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for, signal_for as spot_signal_for  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    TARGET_RETURN_PCT,
    _fill_prices,
    _monte_carlo,
    _stress_trades,
    _summarize_trades,
    _walk_forward,
)


@dataclass(frozen=True)
class Component:
    source: str
    motif: str
    delay_bars: int
    exit_bars: int
    exit_model: str

    @property
    def key(self) -> str:
        return f"{self.source}::{self.motif}::d{self.delay_bars}::x{self.exit_bars}::{self.exit_model}"


COMPONENTS: dict[str, tuple[Component, ...]] = {
    "SOL": (
        Component("context", "premium_discount_reclaim_long", 3, 48, "mid20_or_fixed"),
        Component("spot_perp", "spot_large_spread_extreme_long", 8, 48, "fixed"),
    ),
    "BTC": (
        Component("context", "funding_pressure_premium_turn_long", 6, 48, "ema21_or_fixed"),
        Component("spot_perp", "spot_flat_perp_panic_long", 4, 48, "mid20_stop_low20_or_fixed"),
        Component("context", "premium_discount_reclaim_long", 8, 48, "mid20_or_fixed"),
        Component("context", "funding_negative_absorption_long", 0, 32, "fixed"),
    ),
    "ETH": (
        Component("context", "premium_discount_ema21_reclaim_long", 2, 8, "fixed"),
        Component("context", "premium_discount_reclaim_long", 6, 32, "fixed"),
        Component("spot_perp", "spot_buy_perp_sell_divergence_long", 8, 24, "fixed"),
    ),
}


def component_signal(frame: pd.DataFrame, component: Component, shift: int = 0) -> pd.Series:
    if component.source == "context":
        signal = context_signal_for(frame, component.motif, component.delay_bars)
    elif component.source == "spot_perp":
        signal = spot_signal_for(frame, component.motif, component.delay_bars)
    else:
        raise ValueError(f"unknown component source={component.source}")
    return signal.shift(shift).fillna(False).astype(bool)


def run_stack(
    frame: pd.DataFrame,
    components: tuple[Component, ...],
    *,
    shift: int = 0,
    overrides: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    prepared = []
    for component in components:
        signal = overrides[component.key] if overrides and component.key in overrides else component_signal(frame, component, shift)
        prepared.append((component, signal.reindex(frame.index).fillna(False).astype(bool).to_numpy()))
    rows = []
    i = 0
    max_exit = max(component.exit_bars for component in components)
    while i < len(frame) - max_exit - 1:
        chosen = next(((component, signal) for component, signal in prepared if signal[i]), None)
        if chosen is None:
            i += 1
            continue
        component = chosen[0]
        fill = _fill_prices(frame, i, component.exit_bars, exit_model=component.exit_model)
        if fill is None:
            break
        fill["component"] = component.key
        rows.append(fill)
        i = int(frame.index.get_loc(fill["exit_time"])) + 1
    return pd.DataFrame(rows)


def period(frame: pd.DataFrame, trades: pd.DataFrame, days: int) -> pd.DataFrame:
    if trades.empty:
        return trades
    start = frame.index.max() - pd.Timedelta(days=days)
    return trades[pd.to_datetime(trades["entry_time"]) >= start].copy()


def compounded_return_pct(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    returns = pd.to_numeric(trades["net_return_bps"], errors="coerce").dropna().to_numpy(dtype=float) / 10000.0
    return float((np.prod(1.0 + returns) - 1.0) * 100.0)


def buy_hold_return_pct(frame: pd.DataFrame, days: int) -> float:
    recent = frame[frame.index >= frame.index.max() - pd.Timedelta(days=days)]
    if len(recent) < 2:
        return 0.0
    return float((float(recent["close"].iloc[-1]) / float(recent["close"].iloc[0]) - 1.0) * 100.0)


def controls(
    frame: pd.DataFrame,
    components: tuple[Component, ...],
    real_recent: pd.DataFrame,
    runs: int = 50,
) -> dict[str, Any]:
    real_return = _summarize_trades(real_recent)["return_pct"]
    shifted = {}
    better = []
    for shift in (-4, -2, -1, 1, 2, 4):
        trades = period(frame, run_stack(frame, components, shift=shift), RECENT_DAYS)
        stats = _summarize_trades(trades)
        shifted[str(shift)] = stats
        if stats["return_pct"] >= real_return:
            better.append(str(shift))

    eligible = frame.index[frame.index >= frame.index.max() - pd.Timedelta(days=RECENT_DAYS)]
    counts = real_recent["component"].value_counts().to_dict()
    rng = np.random.default_rng(20260630)
    random_returns = []
    for _ in range(runs):
        overrides = {}
        for component in components:
            count = int(counts.get(component.key, 0))
            signal = pd.Series(False, index=frame.index)
            if count > 0 and len(eligible) > count:
                sampled = rng.choice(eligible.to_numpy(), size=count, replace=False)
                signal.loc[pd.to_datetime(sampled)] = True
            overrides[component.key] = signal
        trades = period(frame, run_stack(frame, components, overrides=overrides), RECENT_DAYS)
        random_returns.append(_summarize_trades(trades)["return_pct"])
    random_s = pd.Series(random_returns)
    p90 = float(random_s.quantile(0.90)) if len(random_s) else None
    return {
        "status": "PASS" if not better and p90 is not None and real_return > p90 else "FAIL",
        "better_or_equal_shifted": better,
        "random_return_pct": {
            "p50": float(random_s.quantile(0.50)) if len(random_s) else None,
            "p90": p90,
            "p95": float(random_s.quantile(0.95)) if len(random_s) else None,
        },
        "shifted": shifted,
    }


def classify(result: dict[str, Any]) -> str:
    recent = result["recent_180d"]
    holdout = result["recent_120d"]
    stress = result["stress_180d_extra_20bps"]
    if recent["trades"] < 50:
        return "KILL_SAMPLE_LT_50"
    if recent["return_pct"] >= TARGET_RETURN_PCT:
        if (
            (recent["profit_factor"] or 0.0) >= 1.20
            and holdout["return_pct"] > 0
            and stress["return_pct"] > 0
            and result["walk_forward"]["status"] == "PASS"
            and result["monte_carlo"]["status"] == "PASS"
            and result["controls"]["status"] == "PASS"
        ):
            return "TARGET_200_VALIDATION_READY_RESEARCH_ONLY"
        return "TARGET_200_RESEARCH_MORE_GATES_FAIL"
    if recent["return_pct"] > 0 and (recent["profit_factor"] or 0.0) >= 1.20:
        return "WATCHLIST_BELOW_200"
    return "KILL_NO_LONG_EDGE"


def evaluate_subset(symbol: str, components: tuple[Component, ...], *, heavy: bool) -> dict[str, Any]:
    frame = frame_for(symbol)
    trades = run_stack(frame, components)
    recent = period(frame, trades, RECENT_DAYS)
    holdout = period(frame, trades, HOLDOUT_DAYS)
    stress = period(frame, _stress_trades(trades), RECENT_DAYS)
    result = {
        "symbol": symbol,
        "components": [component.key for component in components],
        "component_counts_recent": recent["component"].value_counts().to_dict() if not recent.empty else {},
        "full": _summarize_trades(trades),
        "recent_180d": _summarize_trades(recent),
        "recent_180d_compounded_return_pct": compounded_return_pct(recent),
        "buy_hold_180d_return_pct": buy_hold_return_pct(frame, RECENT_DAYS),
        "recent_120d": _summarize_trades(holdout),
        "stress_180d_extra_20bps": _summarize_trades(stress),
        "walk_forward": _walk_forward(recent) if heavy else {"status": "NOT_RUN"},
        "monte_carlo": _monte_carlo(recent) if heavy else {"status": "NOT_RUN"},
        "controls": controls(frame, components, recent) if heavy else {"status": "NOT_RUN"},
    }
    result["decision"] = classify(result)
    result["alpha_vs_buy_hold_180d_pct"] = (
        result["recent_180d"]["return_pct"] - result["buy_hold_180d_return_pct"]
    )
    return result


def evaluate_symbol(symbol: str) -> dict[str, Any]:
    components = COMPONENTS[symbol]
    rows = []
    for size in range(1, len(components) + 1):
        for subset in itertools.combinations(components, size):
            rows.append(evaluate_subset(symbol, subset, heavy=False))
    rows.sort(
        key=lambda row: (
            row["recent_180d"]["return_pct"],
            row["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    heavy = evaluate_subset(
        symbol,
        tuple(next(component for component in components if component.key == key) for key in rows[0]["components"]),
        heavy=True,
    )
    rows[0] = heavy
    rows.sort(
        key=lambda row: (
            row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY",
            row["decision"] == "TARGET_200_RESEARCH_MORE_GATES_FAIL",
            row["recent_180d"]["return_pct"],
        ),
        reverse=True,
    )
    return {
        "symbol": symbol,
        "best": rows[0],
        "evaluated": rows,
        "target_200_status": "HIT" if any(row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY" for row in rows) else "NOT_HIT",
    }


def build_report(symbols: tuple[str, ...]) -> dict[str, Any]:
    rows = [evaluate_symbol(symbol) for symbol in symbols]
    return {
        "schema_version": "pure_long_multisource_stack_v1",
        "report": "PURE_LONG_MULTISOURCE_SINGLE_POSITION_STACK_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_return_pct": TARGET_RETURN_PCT,
        "symbols": rows,
        "summary": {
            row["symbol"]: {
                "target_200_status": row["target_200_status"],
                "decision": row["best"]["decision"],
                "return_pct": row["best"]["recent_180d"]["return_pct"],
                "trades": row["best"]["recent_180d"]["trades"],
                "profit_factor": row["best"]["recent_180d"]["profit_factor"],
                "stress_pct": row["best"]["stress_180d_extra_20bps"]["return_pct"],
                "compounded_return_pct": row["best"]["recent_180d_compounded_return_pct"],
                "buy_hold_return_pct": row["best"]["buy_hold_180d_return_pct"],
                "alpha_vs_buy_hold_pct": row["best"]["alpha_vs_buy_hold_180d_pct"],
                "components": row["best"]["components"],
                "controls": row["best"]["controls"]["status"],
            }
            for row in rows
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="SOL,BTC,ETH")
    parser.add_argument("--save", default="analysis/reports/pure_long_multisource_stack_report.json")
    args = parser.parse_args()
    symbols = tuple(item.strip().upper() for item in args.symbols.split(",") if item.strip())
    report = build_report(symbols)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for symbol, row in report["summary"].items():
        print(
            f"{symbol}: {row['target_200_status']} {row['decision']} "
            f"ret180={row['return_pct']:.2f}% trades={row['trades']} "
            f"pf={row['profit_factor']} stress={row['stress_pct']:.2f}% controls={row['controls']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
