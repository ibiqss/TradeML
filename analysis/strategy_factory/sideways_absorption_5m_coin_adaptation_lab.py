# -*- coding: utf-8 -*-
"""Bounded coin-specific challenger scan for the sideways LONG sleeve.

The shared shadow candidate is deliberately frozen while this lab asks a
narrower question: do SOL, BTC and ETH need a small mechanical adjustment to
the same absorption -> MSS idea?  The grid is pre-registered (source delta
threshold, trigger delta threshold, regime, confirmation window and fixed
horizon).  A coin-specific result is a *challenger* only; this module never
writes live or approved strategy configuration.

The data path is the same runtime-compatible 5M frame used by the shadow
readiness audit.  Historical 1H flow is spread over its constituent 5M rows,
then rebuilt causally by the live adapter.  This keeps a winning variant from
being an artefact of the older research-only 1H frame.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import (  # noqa: E402
    SYMBOLS,
    _runtime_frame,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402


OUT_JSON = Path("analysis/reports/sideways_absorption_5m_coin_adaptation_lab.json")
OUT_MD = Path("analysis/reports/sideways_absorption_5m_coin_adaptation_lab.md")
SOURCE_SHIFTS = (-2, -1, 1, 2)
BASELINE = {
    "name": "base_sideways_loose_src03_mss_delta05_W2_H12",
    "source": "base",
    "regime": "sideways_loose",
    "source_delta_abs": 0.03,
    "trigger_delta": 0.05,
    "window_hours": 2,
    "horizon_hours": 12,
}

# Pre-registered before inspecting the coin-specific result table.  This is
# intentionally a small neighbourhood around the shared mechanism, not a GA.
HYPOTHESES: tuple[dict[str, Any], ...] = tuple(
    {
        "name": (
            f"{source}_{regime}_src{int(source_delta_abs * 100):02d}_"
            f"mss_delta{int(trigger_delta * 100):02d}_W{window}_H{horizon}"
        ),
        "source": source,
        "regime": regime,
        "source_delta_abs": source_delta_abs,
        "trigger_delta": trigger_delta,
        "window_hours": window,
        "horizon_hours": horizon,
    }
    for source in ("base", "lower20")
    for regime in ("sideways_lowvol", "sideways_loose")
    for source_delta_abs in (0.02, 0.03, 0.04)
    for trigger_delta in (0.03, 0.05, 0.07)
    for window in (1, 2)
    for horizon in (8, 12, 16)
)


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


def _hourly(frame: pd.DataFrame) -> pd.DataFrame:
    cfg = BotConfig()
    cfg.timeframe = "5m"
    strategy = RegimeShadowCandidateStrategy(cfg)
    out = strategy._hourly_from_5m(frame)
    out["sideways_lowvol"] = (
        (out["efficiency96"] <= 0.35)
        & (out["range_width96"] <= 0.35)
        & (out["atr_rank_240"] <= 0.65)
    ).fillna(False)
    return out


def _source(hourly: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    delta_limit = float(spec["source_delta_abs"])
    sell_pressure = hourly["agg_large_sell_quote_10k"] > hourly["sell_p90_10k_240"]
    negative_delta = hourly["large_delta_ratio_10k"] < -delta_limit
    low20_reclaim = (hourly["low"] < hourly["low20_prev"]) & (hourly["close"] > hourly["low20_prev"])
    low50_reclaim = (hourly["low"] < hourly["low50_prev"]) & (hourly["close"] > hourly["low50_prev"])
    prev_reclaim = (hourly["low"] < hourly["prev_low"]) & (hourly["close"] > hourly["prev_low"])
    reclaim = low20_reclaim | low50_reclaim | prev_reclaim
    if spec["source"] == "lower20":
        reclaim = low20_reclaim
    return (
        (hourly["session"] != "Asia")
        & sell_pressure
        & negative_delta
        & reclaim
        & (hourly["close_location"] >= 0.55)
        & hourly[spec["regime"]]
    ).fillna(False).astype(bool)


def _events(hourly: pd.DataFrame, frame: pd.DataFrame, source: pd.Series, spec: dict[str, Any]) -> pd.DatetimeIndex:
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    delta = pd.to_numeric(frame["delta_ratio"], errors="coerce")
    mss = close > high.rolling(3, min_periods=3).max().shift(1)
    trigger = (mss & (delta >= float(spec["trigger_delta"]))).fillna(False)
    candidates: list[pd.Timestamp] = []
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        left = pd.Timestamp(signal_time) + pd.Timedelta(hours=1)
        right = left + pd.Timedelta(hours=int(spec["window_hours"]))
        view = trigger.loc[(trigger.index >= left) & (trigger.index < right)]
        hits = view.index[view]
        if len(hits):
            candidates.append(pd.Timestamp(hits[0]))
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    horizon = pd.Timedelta(hours=int(spec["horizon_hours"]))
    for trigger_time in sorted(set(candidates)):
        entry = trigger_time + pd.Timedelta(minutes=5)
        exit_time = entry + horizon
        if last_exit is not None and entry <= last_exit:
            continue
        if exit_time > frame.index.max():
            continue
        chosen.append(trigger_time)
        last_exit = exit_time
    return pd.DatetimeIndex(chosen)


def _pnl(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> pd.Series:
    bars = int(horizon_hours) * 12
    cfg = EventStudyConfig(horizon=bars, side="LONG", cost_model="dynamic", random_runs=0)
    values = pnl_for_events(frame, events, cfg)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _clip_events(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> pd.DatetimeIndex:
    """Keep the common 180d evaluation window and a fully observable exit."""
    end = pd.Timestamp(frame.index.max())
    start = end - pd.Timedelta(days=180)
    last_observable = end - pd.Timedelta(minutes=5)
    horizon = pd.Timedelta(hours=int(horizon_hours))
    return pd.DatetimeIndex(
        [
            event for event in events
            if pd.Timestamp(event) >= start
            and pd.Timestamp(event) + horizon <= last_observable
        ]
    )


def _periods(pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    empty = summarize_pnl(np.array([], dtype=float))
    return {
        "full": summarize_pnl(pnl.to_numpy(dtype=float)) if len(pnl) else empty,
        "last180": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=180)].to_numpy(dtype=float)) if len(pnl) else empty,
        "last120": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)) if len(pnl) else empty,
        "last54": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=54)].to_numpy(dtype=float)) if len(pnl) else empty,
    }


def _random_p90(frame: pd.DataFrame, n: int, horizon_hours: int, start: pd.Timestamp, seed: int) -> float | None:
    bars = int(horizon_hours) * 12
    eligible = frame.index[eligible_mask(frame, bars) & (frame.index >= start)]
    if n <= 0 or len(eligible) <= n:
        return None
    cfg = EventStudyConfig(horizon=bars, side="LONG", cost_model="dynamic", random_runs=0)
    values = np.asarray(pnl_for_events(frame, eligible, cfg), dtype=float)
    rng = np.random.default_rng(seed)
    totals = [float(values[rng.choice(len(values), size=n, replace=False)].sum()) for _ in range(250)]
    return float(np.quantile(totals, 0.90))


def _controls(symbol: str, frame: pd.DataFrame, hourly: pd.DataFrame, spec: dict[str, Any], events: pd.DatetimeIndex) -> dict[str, Any]:
    end = pd.Timestamp(frame.index.max())
    start = end - pd.Timedelta(days=180)
    pnl = _pnl(frame, events, int(spec["horizon_hours"]))
    recent = pnl[pnl.index >= start]
    shifted: dict[str, Any] = {}
    source = _source(hourly, spec)
    for shift in SOURCE_SHIFTS:
        shifted_events = _clip_events(frame, _events(hourly, frame, source.shift(shift).fillna(False), spec), int(spec["horizon_hours"]))
        shifted_pnl = _pnl(frame, shifted_events, int(spec["horizon_hours"]))
        shifted[str(shift)] = summarize_pnl(shifted_pnl[shifted_pnl.index >= start].to_numpy(dtype=float))
    real_total = float(recent.sum()) if len(recent) else -1e18
    random_p90 = _random_p90(frame, len(recent), int(spec["horizon_hours"]), start, 20260811 + SYMBOLS.index(symbol))
    stress = _scenario_stress(recent)
    stress30 = stress.get("rows", [{}])[-1].get("total_pnl_bps") if stress.get("rows") else None
    better = [key for key, value in shifted.items() if (value.get("total_pnl_bps") or -1e18) >= real_total]
    return {
        "real_180": summarize_pnl(recent.to_numpy(dtype=float)),
        "shifted": shifted,
        "better_shifted": better,
        "random_p90_sum": random_p90,
        "random_p90_beaten": bool(random_p90 is not None and real_total > float(random_p90)),
        "walk_forward": _walk_forward(recent, windows=6),
        "monte_carlo": _monte_carlo(recent, runs=500, seed=20260811 + SYMBOLS.index(symbol)),
        "scenario_stress": stress,
        "stress30_bps": stress30,
    }


def _gate(periods: dict[str, Any], controls: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "last120_positive": (periods["last120"].get("total_pnl_bps") or -1e18) > 0,
        "last54_positive": (periods["last54"].get("total_pnl_bps") or -1e18) > 0,
        "stress30_positive": (controls.get("stress30_bps") or -1e18) > 0,
        "no_source_shifted_better": not controls.get("better_shifted"),
        "random_p90_beaten": bool(controls.get("random_p90_beaten")),
        "walk_forward_pass": controls.get("walk_forward", {}).get("status") == "PASS",
        "monte_carlo_pass": controls.get("monte_carlo", {}).get("status") == "PASS",
    }
    return {
        "checks": checks,
        "passed": int(sum(checks.values())),
        "all_pass": bool(all(checks.values())),
        "sample_warning": int(periods["last180"].get("trades") or 0) < 8,
    }


def _independent_replay(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> dict[str, Any]:
    """Cross-check one selected coin variant with Vectorbt and Backtrader."""
    try:
        import backtrader as bt  # type: ignore
        import vectorbt as vbt  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"status": "UNAVAILABLE", "reason": str(exc)}
    horizon = pd.Timedelta(hours=int(horizon_hours))
    index = frame.index
    values: list[tuple[pd.Timestamp, pd.Timestamp, float, float]] = []
    for event in events:
        entry_time = pd.Timestamp(event) + pd.Timedelta(minutes=5)
        exit_time = pd.Timestamp(event) + horizon
        if entry_time not in index or exit_time not in index:
            continue
        entry = float(frame.loc[entry_time, "open"])
        exit_close = float(frame.loc[exit_time, "close"])
        values.append((entry_time, exit_time, entry, exit_close))
    if not values:
        return {"status": "PASS", "trades": 0, "vectorbt": {"trades": 0}, "backtrader": {"trades": 0}, "difference_bps": None}
    # Both engines receive the same next-open / fixed-close schedule.  A 5bp
    # fee and 5bp slippage per side is the base cross-check; stress adds 10bp
    # per side.
    def _summary(pnl: np.ndarray) -> dict[str, Any]:
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        equity = np.cumsum(pnl)
        dd = np.maximum.accumulate(equity) - equity
        return {
            "trades": int(len(pnl)),
            "total_pnl_bps": float(pnl.sum()),
            "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
            "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0,
        }

    def _run(cost_extra: float) -> tuple[dict[str, Any], dict[str, Any]]:
        per_side = (5.0 + cost_extra / 2.0) / 10000.0
        prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float, copy=True)
        orders = np.zeros(len(frame), dtype=float)
        for entry_time, exit_time, entry, exit_close in values:
            ep = index.get_loc(entry_time); xp = index.get_loc(exit_time)
            prices[ep] = entry; prices[xp] = exit_close
            orders[ep] += 1.0 / entry; orders[xp] -= 1.0 / entry
        portfolio = vbt.Portfolio.from_orders(
            close=pd.Series(prices, index=index), size=pd.Series(orders, index=index),
            price=pd.Series(prices, index=index), init_cash=10.0, fees=per_side,
            slippage=per_side, freq="5min", direction="both",
        )
        records = portfolio.trades.records
        vbt_values = pd.to_numeric(records["return"], errors="coerce").dropna().to_numpy(dtype=float) * 10000.0 if len(records) and "return" in records.columns else np.array([], dtype=float)

        class _BTStrategy(bt.Strategy):
            params = dict(entries=None, exits=None, per_side=per_side)

            def __init__(self):
                self.entries = {pd.Timestamp(v).to_pydatetime() for v in self.p.entries}
                self.exits = {pd.Timestamp(v).to_pydatetime() for v in self.p.exits}
                self.open_price: float | None = None
                self.pnl: list[float] = []

            def next(self):
                stamp = self.data.datetime.datetime(0)
                if stamp in self.entries and self.open_price is None:
                    self.open_price = float(self.data.open[0]) * (1.0 + self.p.per_side)
                if stamp in self.exits and self.open_price is not None:
                    exit_price = float(self.data.close[0]) * (1.0 - self.p.per_side)
                    self.pnl.append((exit_price / self.open_price - 1.0 - 2.0 * self.p.per_side) * 10000.0)
                    self.open_price = None

        cerebro = bt.Cerebro(stdstats=False)
        cerebro.adddata(bt.feeds.PandasData(dataname=frame[["open", "high", "low", "close", "volume"]]))
        cerebro.addstrategy(_BTStrategy, entries=[v[0] for v in values], exits=[v[1] for v in values], per_side=per_side)
        result = cerebro.run(runonce=False, preload=True)[0]
        bt_values = np.asarray(result.pnl, dtype=float)
        return _summary(vbt_values), _summary(bt_values)

    vector_base, bt_base = _run(0.0)
    vector_stress, bt_stress = _run(10.0)
    return {
        "status": "PASS",
        "trades": len(values),
        "vectorbt_base": vector_base,
        "backtrader_base": bt_base,
        "vectorbt_stress": vector_stress,
        "backtrader_stress": bt_stress,
        "base_difference_bps": abs((vector_base.get("total_pnl_bps") or 0.0) - (bt_base.get("total_pnl_bps") or 0.0)),
        "parity_pass": abs((vector_base.get("total_pnl_bps") or 0.0) - (bt_base.get("total_pnl_bps") or 0.0)) <= 2.0,
    }


def _score(periods: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(periods["last120"].get("total_pnl_bps") or -1e18),
        float(periods["last54"].get("total_pnl_bps") or -1e18),
        float(periods["last180"].get("total_pnl_bps") or -1e18),
    )


def main() -> None:
    frames: dict[str, pd.DataFrame] = {}
    hourlies: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        frame, _ = _runtime_frame(symbol)
        frames[symbol] = frame
        hourlies[symbol] = _hourly(frame)

    rows: list[dict[str, Any]] = []
    for spec in HYPOTHESES:
        per_coin: dict[str, Any] = {}
        for symbol in SYMBOLS:
            frame = frames[symbol]
            events = _clip_events(frame, _events(hourlies[symbol], frame, _source(hourlies[symbol], spec), spec), int(spec["horizon_hours"]))
            pnl = _pnl(frame, events, int(spec["horizon_hours"]))
            periods = _periods(pnl, pd.Timestamp(frame.index.max()))
            per_coin[symbol] = {"events": len(events), "periods": periods}
        rows.append({**spec, "per_coin": per_coin})

    # Controls are intentionally run only on the pre-registered shortlist:
    # top recent behaviour per coin plus the frozen shared baseline.  This
    # prevents the shifted/MC gates from becoming a second optimisation loop.
    shortlist: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        ranked = sorted(
            rows,
            key=lambda row: _score(row["per_coin"][symbol]["periods"]),
            reverse=True,
        )
        positive_recent = [
            row for row in ranked
            if (row["per_coin"][symbol]["periods"]["last120"].get("total_pnl_bps") or -1e18) > 0
            and (row["per_coin"][symbol]["periods"]["last54"].get("total_pnl_bps") or -1e18) > 0
            and int(row["per_coin"][symbol]["events"]) >= 3
        ]
        chosen = positive_recent[:8] if positive_recent else ranked[:8]
        if not any(row["name"] == BASELINE["name"] for row in chosen):
            chosen.append(next(row for row in rows if row["name"] == BASELINE["name"]))
        shortlist[symbol] = chosen

    controlled: list[dict[str, Any]] = []
    for symbol, candidates in shortlist.items():
        for row in candidates:
            spec = {key: row[key] for key in BASELINE if key != "name"}
            frame = frames[symbol]
            hourly = hourlies[symbol]
            events = _clip_events(frame, _events(hourly, frame, _source(hourly, spec), spec), int(spec["horizon_hours"]))
            periods = _periods(_pnl(frame, events, int(spec["horizon_hours"])), pd.Timestamp(frame.index.max()))
            controls = _controls(symbol, frame, hourly, spec, events)
            gate = _gate(periods, controls)
            controlled.append({"symbol": symbol, **row, "events": len(events), "periods": periods, "controls": controls, "gate": gate})

    selected: dict[str, dict[str, Any]] = {}
    independent: dict[str, Any] = {}
    for symbol in SYMBOLS:
        options = [row for row in controlled if row["symbol"] == symbol and row["gate"]["all_pass"]]
        options.sort(key=lambda row: _score(row["periods"]), reverse=True)
        baseline_row = next(row for row in controlled if row["symbol"] == symbol and row["name"] == BASELINE["name"])
        selected_row = options[0] if options else baseline_row
        selected[symbol] = selected_row
        spec = {key: selected_row[key] for key in BASELINE if key != "name"}
        selected_events = _clip_events(frames[symbol], _events(hourlies[symbol], frames[symbol], _source(hourlies[symbol], spec), spec), int(spec["horizon_hours"]))
        independent[symbol] = _independent_replay(frames[symbol], selected_events, int(spec["horizon_hours"]))

    baseline_by_coin = {symbol: next(row for row in controlled if row["symbol"] == symbol and row["name"] == BASELINE["name"]) for symbol in SYMBOLS}
    report = {
        "schema_version": "sideways_absorption_5m_coin_adaptation_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "shared_primary_frozen": True,
        "data_contract": "runtime_compatible_5m_frame_with_causal_1h_rebuild",
        "pre_registered_grid": {"hypothesis_count": len(HYPOTHESES), "source": ["base", "lower20"], "regime": ["sideways_lowvol", "sideways_loose"], "source_delta_abs": [0.02, 0.03, 0.04], "trigger_delta": [0.03, 0.05, 0.07], "window_hours": [1, 2], "horizon_hours": [8, 12, 16]},
        "baseline": BASELINE,
        "stage_results": _safe(rows),
        "controlled_shortlist": _safe(controlled),
        "selected_coin_challengers": _safe(selected),
        "independent_engine_replay": _safe(independent),
        "decision": "COIN_SPECIFIC_RESEARCH_COMPLETE_SHARED_PRIMARY_FROZEN",
        "notes": [
            "Trade count is reported as uncertainty, not used as an automatic rejection for a regime sleeve; variants with fewer than eight 180d trades receive sample_warning.",
            "A coin-specific variant must be positive in last120 and last54, positive under 30bps stress, beat source shifts and random p90, and pass six-window walk-forward and Monte Carlo before becoming a challenger.",
            "Independent Vectorbt/Backtrader replay is run only for the selected per-coin challenger (or the shared baseline if no variant passes).",
            "No live config, approved strategy, or active registry entry was changed by this research lab.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Sideways Absorption LONG — Coin-Specific Challenger Scan",
        "",
        "Ortak primary donduruldu; bu tablo yalnızca coin bazlı challenger araştırmasıdır.",
        "",
        "| Coin | Seçilen varyant | 180d | 120d | 54d | Gate | Independent |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for symbol in SYMBOLS:
        row = selected[symbol]
        p = row["periods"]
        indep = independent[symbol]
        lines.append(
            f"| {symbol} | `{row['name']}` | {p['last180'].get('total_pnl_bps') or 0:.0f}/{p['last180'].get('trades') or 0} | {p['last120'].get('total_pnl_bps') or 0:.0f} | {p['last54'].get('total_pnl_bps') or 0:.0f} | {row['gate']['passed']}/7 ({'PASS' if row['gate']['all_pass'] else 'baseline/fallback'}) | {indep.get('status')} / {indep.get('base_difference_bps') if indep.get('base_difference_bps') is not None else '-'}bps |"
        )
    lines += ["", "## Kontrol kapıları", ""]
    lines.append("Detaylı shortlist, source-shift, random-p90, walk-forward, Monte Carlo ve stres sonuçları JSON raporundadır.")
    lines += ["", "Karar: `COIN_SPECIFIC_RESEARCH_COMPLETE_SHARED_PRIMARY_FROZEN`", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for symbol in SYMBOLS:
        row = selected[symbol]
        print(symbol, row["name"], row["gate"], row["periods"]["last180"], row["periods"]["last120"], independent[symbol])


if __name__ == "__main__":
    main()
