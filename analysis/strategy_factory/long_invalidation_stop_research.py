# -*- coding: utf-8 -*-
"""Research causal, mechanism-based invalidation exits for LONG.

Generic ATR stops cut the frozen LONG edge because many winners move late.
This lab therefore tests only closed-bar invalidation evidence after entry:
structural break plus flow failure, entry loss plus flow/peer failure, and a
no-response condition.  The baseline signal keys remain identical and the
next-open exit rule is explicit.  No candidate or shadow bundle is written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
LATENCY = 2
FEE_BPS = 5.0
SLIP_BPS = 5.0


@dataclass(frozen=True)
class Rule:
    name: str
    description: str


RULES = (
    Rule("fixed_48_control", "frozen baseline; no post-entry invalidation"),
    Rule("structure_break_flow", "after entry, closed close < signal low AND flow_delta < 0"),
    Rule("entry_failure_flow_peer", "after 4 bars, close < entry AND flow_delta < 0 AND peer return < 0"),
    Rule("entry_failure_flow_large", "after 4 bars, close < entry AND flow_delta < 0 AND large delta < 0"),
    Rule("no_response_flow", "after 6 bars, MFE < 0.25 ATR AND close < entry AND flow_delta < 0"),
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_invalidation_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=FEE_BPS,
        slippage_bps_per_side=SLIP_BPS,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _safe(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _replay_invalidations(
    frame: pd.DataFrame,
    signal_indices: list[int],
    rule: Rule,
    *,
    stress_bps: float = 0.0,
) -> list[dict[str, Any]]:
    values = frame.copy()
    values.index = pd.to_datetime(values.index)
    opens = pd.to_numeric(values["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(values["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(values["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(values["close"], errors="coerce").to_numpy(dtype=float)
    flow = pd.to_numeric(values["flow_delta"], errors="coerce").to_numpy(dtype=float)
    peer = pd.to_numeric(values["peer_basket_return_24"], errors="coerce").to_numpy(dtype=float)
    large = pd.to_numeric(values["large_delta_ratio_50k"], errors="coerce").to_numpy(dtype=float)
    atr = pd.to_numeric(values.get("atr_14", values.get("atr14")), errors="coerce").to_numpy(dtype=float)
    out: list[dict[str, Any]] = []
    for signal_index in signal_indices:
        signal_index = int(signal_index)
        entry_index = signal_index + 1 + LATENCY
        deadline = entry_index + HORIZON - 1
        if entry_index >= len(values) or deadline >= len(values):
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        signal_low = float(lows[signal_index])
        signal_atr = float(atr[signal_index]) if signal_index < len(atr) else math.nan
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        for current in range(entry_index, deadline + 1):
            elapsed = current - entry_index + 1
            current_close = float(closes[current])
            current_flow = float(flow[current]) if math.isfinite(flow[current]) else math.nan
            current_peer = float(peer[current]) if math.isfinite(peer[current]) else math.nan
            current_large = float(large[current]) if math.isfinite(large[current]) else math.nan
            favorable = (max(highs[entry_index : current + 1]) - entry) / entry * 10000.0
            invalid = False
            if rule.name == "structure_break_flow":
                invalid = current_close < signal_low and math.isfinite(current_flow) and current_flow < 0.0
            elif rule.name == "entry_failure_flow_peer":
                invalid = elapsed >= 4 and current_close < entry and math.isfinite(current_flow) and current_flow < 0.0 and math.isfinite(current_peer) and current_peer < 0.0
            elif rule.name == "entry_failure_flow_large":
                invalid = elapsed >= 4 and current_close < entry and math.isfinite(current_flow) and current_flow < 0.0 and math.isfinite(current_large) and current_large < 0.0
            elif rule.name == "no_response_flow":
                invalid = elapsed >= 6 and math.isfinite(signal_atr) and signal_atr > 0.0 and favorable < (0.25 * signal_atr / entry * 10000.0) and current_close < entry and math.isfinite(current_flow) and current_flow < 0.0
            if invalid:
                # A closed-bar invalidation is executable at the next candle
                # open; using that open prevents close-time look-ahead.
                if current < deadline:
                    exit_index = current + 1
                    exit_price = float(opens[exit_index])
                else:
                    exit_index = current
                    exit_price = current_close
                exit_reason = "INVALIDATION"
                break
        gross_bps = (exit_price - entry) / entry * 10000.0
        net_bps = gross_bps - (2.0 * (FEE_BPS + SLIP_BPS)) - float(stress_bps)
        out.append(
            {
                "symbol": str(values.attrs.get("symbol", "UNKNOWN")),
                "side": "LONG",
                "signal_time": values.index[signal_index].isoformat(),
                "entry_time": values.index[entry_index].isoformat(),
                "exit_time": values.index[exit_index].isoformat(),
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": exit_index,
                "bars_held": int(exit_index - entry_index + 1),
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_return_bps": gross_bps,
                "net_return_bps": net_bps,
                "leverage": 10.0,
                "margin_return_bps": net_bps * 10.0,
                "fees_bps": 2.0 * FEE_BPS,
                "slippage_bps": 2.0 * SLIP_BPS,
                "stress_bps": float(stress_bps),
                "exit_reason": exit_reason,
                "scenario": "stress" if stress_bps else "base",
                "engine": "long_invalidation_replay_v1",
                "exit_spec": rule.name,
            }
        )
    return out


def _baseline_rows(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(
            replay_events(
                frame,
                eligible[symbol],
                side="LONG",
                profile=_profile(),
                exit_spec=ExitSpec("fixed_48", HORIZON),
                latency_bars=LATENCY,
                timeframe="1h",
            )
        )
    rows.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    return rows


def _pair_delta(base: list[dict[str, Any]], variant: list[dict[str, Any]]) -> dict[str, Any]:
    key = lambda row: (str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"]))
    base_by_key = {key(row): row for row in base}
    variant_by_key = {key(row): row for row in variant}
    common = [item for item in base_by_key if item in variant_by_key]
    deltas = [(float(variant_by_key[item]["net_return_bps"]) - float(base_by_key[item]["net_return_bps"]), float(base_by_key[item]["net_return_bps"])) for item in common]
    return {
        "common_trade_count": len(common),
        "delta_net_bps": float(sum(item[0] for item in deltas)),
        "baseline_loss_delta_bps": float(sum(delta for delta, base_value in deltas if base_value <= 0)),
        "baseline_winner_delta_bps": float(sum(delta for delta, base_value in deltas if base_value > 0)),
        "baseline_losses_improved": sum(delta > 0 and base_value <= 0 for delta, base_value in deltas),
        "baseline_winners_cut": sum(delta < 0 and base_value > 0 for delta, base_value in deltas),
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    baseline = _baseline_rows(frames, eligible)
    end = max(pd.Timestamp(row["signal_time"]) for row in baseline) if baseline else pd.Timestamp.utcnow()
    results: list[dict[str, Any]] = []
    for rule in RULES:
        rows: list[dict[str, Any]] = []
        stress_rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(_baseline_rows({symbol: frame}, {symbol: eligible[symbol]}) if rule.name == "fixed_48_control" else _replay_invalidations(frame, eligible[symbol], rule))
            stress_rows.extend(_replay_invalidations(frame, eligible[symbol], rule, stress_bps=30.0) if rule.name != "fixed_48_control" else _baseline_rows({symbol: frame}, {symbol: eligible[symbol]}))
        rows.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
        stress_rows.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
        results.append(
            {
                "rule": rule.name,
                "description": rule.description,
                "full": _summary(rows),
                "recent_120d": _summary(_period(rows, end, 120)),
                "holdout_54d": _summary(_period(rows, end, 54)),
                "stress_30bps": _summary(stress_rows),
                "exit_reason_counts": pd.Series([str(row.get("exit_reason", "UNKNOWN")) for row in rows]).value_counts().to_dict(),
                "paired_vs_baseline": _pair_delta(baseline, rows),
            }
        )
    return {
        "schema_version": "long_invalidation_stop_research_v1",
        "report": "LONG_INVALIDATION_STOP_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": HORIZON, "entry_latency_bars": LATENCY},
        "execution_contract": {"profile_id": _profile().profile_id, "leverage": 10.0, "closed_bar_invalidation_next_open": True, "base_and_stress_separate": True},
        "signal_universe": {"symbols": list(SYMBOLS), "baseline_trade_count": len(baseline), "same_baseline_indices_for_all_rules": True},
        "rules": [{"name": rule.name, "description": rule.description} for rule in RULES],
        "results": results,
        "interpretation": "A rule is useful only if it improves paired net on both active and full windows without cutting a disproportionate share of baseline winners. This report is a diagnostic; no stop is recommended for live/shadow use yet.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_invalidation_stop_research_730d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | baseline_n={report['signal_universe']['baseline_trade_count']}")
    for item in report["results"]:
        full = item["full"]
        pair = item["paired_vs_baseline"]
        print(f"{item['rule']} | n={full['trade_count']} net={full['net_return_bps']:.1f} pf={full['pf'] or 0:.3f} dd={full['max_dd_bps']:.1f} invalid={item['exit_reason_counts'].get('INVALIDATION', 0)} paired_delta={pair['delta_net_bps']:.1f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
