# -*- coding: utf-8 -*-
"""Shadow-readiness replay for the repaired sideways LONG MTF adapter.

The replay feeds the actual shadow strategy a 5M frame, reconstructs the 1H
setup only from completed 5M bars, and checks that the first qualifying MSS
bar is the only signal.  Historical 1H microstructure is spread over its 12
constituent 5M rows only to reproduce the runtime aggregator's hourly sum;
the production process receives those values directly from the closed-bar
aggTrade stream.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.cross_asset_sniper_validation import _load  # noqa: E402
from analysis.strategy_factory.sideways_absorption_5m_execution_lab import (  # noqa: E402
    SYMBOLS,
    _five,
    _hourly,
    _source,
    _trigger_events,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_paper import ResearchPaperBroker  # noqa: E402
from live_trading.core.risk_engine import RiskEngine  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402


COMPONENT = "sideways_long::absorption_mss_delta05::5m::w2::h12"
CANDIDATE_ID = "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12"
OUT_JSON = Path("analysis/reports/sideways_absorption_5m_shadow_readiness.json")
OUT_MD = Path("analysis/reports/sideways_absorption_5m_shadow_readiness.md")
FLOW_COLUMNS = (
    "agg_trade_quote_volume",
    "agg_large_buy_quote_10k",
    "agg_large_sell_quote_10k",
    "agg_large_delta_quote_10k",
    "agg_large_buy_quote_50k",
    "agg_large_sell_quote_50k",
    "agg_large_delta_quote_50k",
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


def _runtime_frame(symbol: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    five = _five(symbol).copy()
    five.index = pd.to_datetime(five.index)
    micro = _load(ROOT / "data" / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet")
    # Keep only the period for which the historical flow archive is complete;
    # live runtime rows after this point are supplied by the websocket.
    available_end = pd.Timestamp(micro.index.max()) + pd.Timedelta(minutes=55)
    five = five.loc[five.index <= available_end].tail(200 * 24 * 12).copy()
    hour_key = five.index.floor("1h")
    for column in FLOW_COLUMNS:
        if column in micro.columns:
            values = pd.to_numeric(micro[column], errors="coerce") / 12.0
            five[column] = hour_key.map(values)
    # The live context enrichment supplies ATR before the adapter runs.
    prev_close = five["close"].shift(1)
    tr = pd.concat(
        [five["high"] - five["low"], (five["high"] - prev_close).abs(), (five["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    five["atr"] = tr.rolling(14, min_periods=14).mean()
    return five, available_end


def _candidate_events(strategy: RegimeShadowCandidateStrategy, frame: pd.DataFrame) -> pd.DatetimeIndex:
    hourly = strategy._hourly_from_5m(frame)
    source = (
        (hourly["session"] != "Asia")
        & (hourly["agg_large_sell_quote_10k"] > hourly["sell_p90_10k_240"])
        & (hourly["large_delta_ratio_10k"] < -0.03)
        & (
            ((hourly["low"] < hourly["low20_prev"]) & (hourly["close"] > hourly["low20_prev"]))
            | ((hourly["low"] < hourly["low50_prev"]) & (hourly["close"] > hourly["low50_prev"]))
            | ((hourly["low"] < hourly["prev_low"]) & (hourly["close"] > hourly["prev_low"]))
        )
        & (hourly["close_location"] >= 0.55)
        & hourly["sideways_loose"]
    ).fillna(False)
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    delta = pd.to_numeric(frame["delta_ratio"], errors="coerce")
    trigger = (close > high.rolling(3, min_periods=3).max().shift(1)) & (delta >= 0.05)
    candidates: list[pd.Timestamp] = []
    for signal_time in hourly.index[source]:
        view = trigger.loc[
            (trigger.index >= signal_time + pd.Timedelta(hours=1))
            & (trigger.index < signal_time + pd.Timedelta(hours=3))
        ]
        hits = view.index[view.fillna(False)]
        if len(hits):
            candidates.append(pd.Timestamp(hits[0]))
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    for event in sorted(set(candidates)):
        entry = event + pd.Timedelta(minutes=5)
        exit_time = entry + pd.Timedelta(hours=12)
        if last_exit is not None and entry <= last_exit:
            continue
        if exit_time > frame.index.max():
            continue
        chosen.append(event)
        last_exit = exit_time
    return pd.DatetimeIndex(chosen)


def _research_events(symbol: str, frame: pd.DataFrame) -> pd.DatetimeIndex:
    # Compare against the declared research implementation, not against the
    # adapter's own event generator.
    hourly = _hourly(symbol)
    five = _five(symbol)
    spec = {
        "source": "base",
        "regime": "sideways_loose",
        "trigger": "mss_delta05",
        "window_hours": 2,
        "horizon_hours": 12,
    }
    return _trigger_events(hourly, five, _source(hourly, spec), spec)


def _sample_replay(strategy: RegimeShadowCandidateStrategy, frame: pd.DataFrame, events: pd.DatetimeIndex) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    for event in list(events[:2]) + list(events[-2:]):
        if event not in frame.index:
            continue
        current = strategy._sideways_long_5m(frame.loc[:event])
        prior = strategy._sideways_long_5m(frame.loc[: event - pd.Timedelta(minutes=5)])
        samples.append(
            {
                "event": pd.Timestamp(event).isoformat(),
                "signal_at_trigger": current.signal,
                "component_at_trigger": (current.metadata or {}).get("component"),
                "signal_one_bar_early": prior.signal,
            }
        )
    return {
        "samples": samples,
        "pass": bool(samples) and all(
            row["signal_at_trigger"] == "LONG"
            and row["component_at_trigger"] == COMPONENT
            and row["signal_one_bar_early"] is None
            for row in samples
        ),
    }


def _paper_lifecycle(symbol: str, frame: pd.DataFrame, events: pd.DatetimeIndex) -> dict[str, Any]:
    """Run the selected events through the actual paper broker state machine."""

    cfg = BotConfig()
    cfg.symbol = f"{symbol}/USDT"
    cfg.timeframe = "5m"
    cfg.research_paper_enabled = True
    cfg.research_paper_components = [COMPONENT]
    cfg.research_symbol_leverage = {f"{symbol}USDT": 1}
    cfg.research_overlay_enabled = False
    runtime_dir = ROOT / ".test_artifacts" / "sideways_absorption_5m_shadow_readiness" / symbol
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    risk = RiskEngine(cfg, state_file=runtime_dir / "risk_state.json")
    broker = ResearchPaperBroker(runtime_dir, risk)
    # The production broker persists every live bar.  This historical audit
    # keeps the same in-memory state transitions but disables per-bar disk I/O;
    # the final state is still represented in the report.
    broker._save = lambda: None  # type: ignore[method-assign]
    metadata = {
        "component": COMPONENT,
        "candidate_id": CANDIDATE_ID,
        "exit_bars": 144,
        "exit_model": "fixed",
        "fee_bps_round_trip": 10.0,
        "slippage_bps_per_side": 5.0,
        "execution_stress_bps": 20.0,
        "shadow_only": True,
        "execution_allowed": False,
        "shadow_zero_leverage": True,
    }
    event_set = set(pd.Timestamp(value) for value in events)
    # Only bars participating in a signal -> next-open fill -> 144-bar exit
    # lifecycle are needed.  This preserves ordering while avoiding an
    # unnecessary six-year/three-coin scan in the audit harness.
    timeline_set: set[pd.Timestamp] = set()
    for event in sorted(event_set):
        left = pd.Timestamp(event)
        right = left + pd.Timedelta(minutes=5 * 145)
        timeline_set.update(pd.Timestamp(value) for value in frame.index[(frame.index >= left) & (frame.index <= right)])
    timeline = sorted(timeline_set)
    for timestamp in timeline:
        row = frame.loc[timestamp]
        decision = None
        if pd.Timestamp(timestamp) in event_set:
            decision = {"signal": "LONG", "metadata": metadata}
        broker.process(f"{symbol}/USDT", timestamp, row.to_frame().T, decision)
    actual = broker.state.get("trades", [])
    entries = [pd.Timestamp(item["entry_time"]) for item in actual]
    expected_entries = [pd.Timestamp(event) + pd.Timedelta(minutes=5) for event in events]
    exit_schedule_ok = all(
        pd.Timestamp(item["exit_time"]) == entry + pd.Timedelta(minutes=5 * 144)
        and str(item.get("exit_reason")) == "MAX_TIME"
        for item, entry in zip(actual, expected_entries)
    ) if len(actual) == len(expected_entries) else False
    return {
        "expected_trades": len(expected_entries),
        "actual_trades": len(actual),
        "entry_times_match": entries == expected_entries,
        "exit_schedule_match": bool(exit_schedule_ok),
        "pass": bool(len(actual) == len(expected_entries) and entries == expected_entries and exit_schedule_ok),
    }


def main() -> None:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame, flow_end = _runtime_frame(symbol)
        cfg = BotConfig()
        cfg.symbol = f"{symbol}/USDT"
        cfg.timeframe = "5m"
        cfg.research_paper_components = [COMPONENT]
        strategy = RegimeShadowCandidateStrategy(cfg)
        window_start = frame.index.max() - pd.Timedelta(days=180)
        adapter_events = _candidate_events(strategy, frame)
        adapter_events = adapter_events[adapter_events >= window_start]
        research_events = _research_events(symbol, frame)
        research_events = research_events[
            (research_events <= frame.index.max()) & (research_events >= window_start)
        ]
        overlap = sorted(set(adapter_events).intersection(set(research_events)))
        samples = _sample_replay(strategy, frame, adapter_events)
        lifecycle = _paper_lifecycle(symbol, frame, adapter_events)
        rows.append(
            {
                "symbol": symbol,
                "flow_archive_end": flow_end,
                "frame_end": frame.index.max(),
                "frame_rows": len(frame),
                "adapter_events_180": len(adapter_events),
                "research_events_available": len(research_events),
                "event_overlap": len(overlap),
                "event_overlap_rate": float(len(overlap) / len(research_events)) if len(research_events) else 1.0,
                "sample_replay": samples,
                "paper_lifecycle": lifecycle,
                "pass": bool(
                    len(adapter_events) == len(research_events) == len(overlap)
                    and samples["pass"]
                    and lifecycle["pass"]
                ),
            }
        )
    report = {
        "schema_version": "sideways_absorption_5m_shadow_readiness_v1",
        "research_only": True,
        "live_promotion": False,
        "candidate_id": CANDIDATE_ID,
        "component": COMPONENT,
        "adapter": "live_trading.strategies.RegimeShadowCandidateStrategy._sideways_long_5m",
        "results": _safe(rows),
        "decision": "SHADOW_READY" if all(row["pass"] for row in rows) else "SHADOW_BLOCKED",
        "notes": [
            "The primary/live strategy remains no_trade; this adapter only emits shadow_only decisions.",
            "Historical 1H flow is divided across 12 5M rows to reproduce the runtime hourly aggregation sum.",
            "The source-hour shift, random, WF, MC and cost gates are in the execution lab report; this audit checks runtime signal/lifecycle parity.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption 5M — Shadow Readiness",
        "",
        "| Coin | Adapter event | Research event | Overlap | Replay |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['symbol']} | {row['adapter_events_180']} | {row['research_events_available']} | {row['event_overlap']} | {'PASS' if row['pass'] else 'BLOCK'} |"
        )
    lines += ["", f"Karar: `{report['decision']}`"]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(report["decision"])
    for row in rows:
        print(row["symbol"], row["adapter_events_180"], row["research_events_available"], row["event_overlap"], row["pass"])


if __name__ == "__main__":
    main()
