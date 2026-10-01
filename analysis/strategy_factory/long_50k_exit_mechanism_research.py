# -*- coding: utf-8 -*-
"""Causal exit-mechanism research for the frozen 50k LONG family.

The current profile is mostly ``MAX_TIME``.  This research-only module tests
two real execution primitives on the same accepted trade set:

* a bracket take-profit known at entry (intrabar high, stop-before-target); and
* a closed-bar stale-continuation exit (running high, minimum age, stale bars,
  giveback, next-bar-open fill).

This is intentionally a fixed-signal diagnostic screen.  It never creates a
candidate or shadow bundle.  Any exit that survives this screen must be
replayed canonically with early exits freeing the next signal; otherwise an
apparent improvement can be a sample-set artefact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_lifecycle_addon_research import _build_trade_rows, _summary  # noqa: E402


VERSION = "long_50k_exit_mechanism_research_v1"
STOP_BPS = 1000.0
DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_exit_mechanism_research_730d_20260829.json"


def _ts(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _ret(price: float, entry: float) -> float:
    return (float(price) / float(entry) - 1.0) * 10000.0


def _leg(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    *,
    mode: str,
    target_bps: float | None = None,
    min_age: int = 0,
    stale_bars: int = 0,
    mfe_threshold_bps: float = 0.0,
    giveback_fraction: float = 0.0,
    stress_bps: float = 0.0,
) -> dict[str, Any]:
    entry_index = int(trade["entry_index"])
    deadline = min(int(trade.get("scheduled_exit_index", trade["exit_index"])), len(frame) - 1)
    entry = float(trade["entry_price"])
    stop_price = entry * (1.0 - STOP_BPS / 10000.0)
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(float)
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(float)
    exit_index = deadline
    exit_price = float(closes[deadline])
    reason = "MAX_TIME"
    trigger_index: int | None = None
    running_mfe = -np.inf
    last_high_index: int | None = None
    for index in range(entry_index, deadline + 1):
        # Stop-before-target is the declared conservative intrabar priority.
        if np.isfinite(lows[index]) and lows[index] <= stop_price:
            exit_index = index
            exit_price = float(opens[index] if opens[index] <= stop_price else stop_price)
            reason = "HARD_STOP"
            break
        # A normal target cannot fill on the entry candle: the contract is
        # signal N -> entry N+1 open, with same-candle entry/exit disallowed.
        if mode == "target" and target_bps is not None and index > entry_index:
            target_price = entry * (1.0 + float(target_bps) / 10000.0)
            if np.isfinite(highs[index]) and highs[index] >= target_price:
                exit_index = index
                exit_price = float(opens[index] if opens[index] >= target_price else target_price)
                reason = "TAKE_PROFIT"
                break
        if mode != "stale_trailing" or index <= entry_index:
            continue
        high_return = _ret(highs[index], entry) if np.isfinite(highs[index]) else np.nan
        close_return = _ret(closes[index], entry) if np.isfinite(closes[index]) else np.nan
        if np.isfinite(high_return) and high_return > running_mfe:
            running_mfe = high_return
            last_high_index = index
        if last_high_index is None or index - entry_index < int(min_age) or not np.isfinite(close_return):
            continue
        bars_since_high = index - last_high_index
        giveback = running_mfe - close_return
        if running_mfe >= float(mfe_threshold_bps) and bars_since_high >= int(stale_bars) and giveback >= max(0.0, running_mfe) * float(giveback_fraction):
            # Signal is known only after this candle closes; execute next open.
            if index + 1 <= deadline:
                trigger_index = index
                exit_index = index + 1
                exit_price = float(opens[exit_index])
                reason = "STALE_CONTINUATION"
                break
    gross = _ret(exit_price, entry)
    fees = float(trade.get("fees_bps", 0.0))
    slip = float(trade.get("slippage_bps", 0.0))
    net = gross - fees - slip - float(stress_bps)
    return {
        "five_m": False,
        "exit_index": int(exit_index),
        "exit_time": str(frame.index[exit_index]),
        "exit_price": float(exit_price),
        "exit_reason": reason,
        "trigger_index": trigger_index,
        "trigger_time": str(frame.index[trigger_index]) if trigger_index is not None else None,
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
        "bars_held": int(exit_index - entry_index + 1),
    }


def _summary_rows(rows: list[dict[str, Any]], key: str = "net_return_bps") -> dict[str, Any]:
    return _summary([float(row[key]) for row in rows if row.get(key) is not None])


def _evaluate(
    trades: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    name: str,
    mode: str,
    target_bps: float | None = None,
    min_age: int = 0,
    stale_bars: int = 0,
    mfe_threshold_bps: float = 0.0,
    giveback_fraction: float = 0.0,
) -> dict[str, Any]:
    base_rows = [_leg(trade, frames[str(trade["symbol"])], mode=mode, target_bps=target_bps, min_age=min_age, stale_bars=stale_bars, mfe_threshold_bps=mfe_threshold_bps, giveback_fraction=giveback_fraction) for trade in trades]
    stress_rows = [_leg(trade, frames[str(trade["symbol"])], mode=mode, target_bps=target_bps, min_age=min_age, stale_bars=stale_bars, mfe_threshold_bps=mfe_threshold_bps, giveback_fraction=giveback_fraction, stress_bps=30.0) for trade in trades]
    ordered = sorted(base_rows, key=lambda row: _ts(row["signal_time"]) if "signal_time" in row else pd.Timestamp.min.tz_localize("UTC"))
    # Attach identity after replay; rows from _leg intentionally contain only
    # execution fields to keep the primitive independently testable.
    for source, replay, stress in zip(trades, base_rows, stress_rows):
        replay.update({"symbol": source["symbol"], "signal_time": source["signal_time"], "label": source["label"], "base_net_return_bps": source["net_return_bps"], "base_exit_reason": source["exit_reason"], "stress_net_return_bps": stress["net_return_bps"]})
    base_rows.sort(key=lambda row: _ts(row["signal_time"]))
    latest = max((_ts(row["signal_time"]) for row in trades), default=pd.Timestamp.now(tz="UTC"))
    earliest = min((_ts(row["signal_time"]) for row in trades), default=latest)
    recent = [row for row in base_rows if _ts(row["signal_time"]) >= latest - pd.Timedelta(days=120)]
    holdout = [row for row in base_rows if _ts(row["signal_time"]) >= earliest + (latest - earliest) * 0.70]
    recent_chunks = np.array_split(np.arange(len(recent)), 6) if recent else []
    wf = [float(sum(float(recent[int(index)]["net_return_bps"]) for index in chunk)) for chunk in recent_chunks if len(chunk)]
    original = np.asarray([float(row["net_return_bps"]) for row in trades])
    changed = np.asarray([float(row["net_return_bps"]) for row in base_rows])
    hit = [row for row in base_rows if row["exit_reason"] == "TAKE_PROFIT"]
    capped_winners = [row for row in base_rows if row["base_net_return_bps"] > 0 and row["net_return_bps"] < row["base_net_return_bps"] - 1e-9]
    return {
        "name": name,
        "mode": mode,
        "parameters": {"target_bps": target_bps, "min_age_bars": min_age, "stale_bars": stale_bars, "mfe_threshold_bps": mfe_threshold_bps, "giveback_fraction": giveback_fraction},
        "full": _summary_rows(base_rows),
        "recent_120d": _summary_rows(recent),
        "holdout_30pct": _summary_rows(holdout),
        "stress": _summary_rows([{**row, "net_return_bps": row["stress_net_return_bps"]} for row in base_rows]),
        "walk_forward_recent_120d": {"window_nets": wf, "positive_windows": int(sum(value > 0 for value in wf)), "windows": len(wf), "status": "PASS" if sum(value > 0 for value in wf) >= 5 else "FAIL"},
        "exit_counts": pd.Series([str(row["exit_reason"]) for row in base_rows]).value_counts().to_dict() if base_rows else {},
        "take_profit_hit_count": int(len(hit)),
        "take_profit_hit_rate_pct": 100.0 * len(hit) / len(base_rows) if base_rows else None,
        "take_profit_hit_winner_count": int(sum(row["base_net_return_bps"] > 0 for row in hit)),
        "winner_capped_count": int(len(capped_winners)),
        "winner_capped_bps": float(sum(row["net_return_bps"] - row["base_net_return_bps"] for row in capped_winners)),
        "delta_vs_frozen_base_bps": float(changed.sum() - original.sum()),
        "fixed_signal_set_warning": "early exits do not reopen signals; canonical replay required",
        "rows": base_rows,
    }


def run(*, save_path: Path = DEFAULT_SAVE) -> dict[str, Any]:
    trades, _, diagnostics = _build_trade_rows()
    symbols = sorted({str(row["symbol"]) for row in trades})
    frames = {symbol: __import__("analysis.strategy_factory.long_50k_trade_autopsy", fromlist=["_load_frames"])._load_frames((symbol,), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)[symbol] for symbol in symbols}
    specs: list[tuple[str, str, float | None, int, int, float, float]] = [("baseline", "baseline", None, 0, 0, 0.0, 0.0)]
    for target in (300.0, 500.0, 800.0, 1000.0, 1500.0):
        specs.append((f"target_{int(target)}bps", "target", target, 0, 0, 0.0, 0.0))
    for age in (12, 24):
        for stale in (6, 12):
            for mfe in (300.0, 500.0):
                for giveback in (0.50, 0.70):
                    specs.append((f"stale_age{age}_stale{stale}_mfe{int(mfe)}_gb{int(giveback*100)}", "stale_trailing", None, age, stale, mfe, giveback))
    results = [_evaluate(trades, frames, name=name, mode=mode, target_bps=target, min_age=age, stale_bars=stale, mfe_threshold_bps=mfe, giveback_fraction=giveback) for name, mode, target, age, stale, mfe, giveback in specs]
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_EXIT_MECHANISM_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"accepted_trade_count": len(trades), "symbols": symbols, "hard_stop_bps": STOP_BPS, "overlay": "global loss2 in48h pause72h", "skipped_by_overlay": int(diagnostics.get("skipped_trades", 0))},
        "contract": {"alpha_timeframe": "1h", "target_fill": "intrabar high; stop-before-target", "dynamic_exit_trigger": "closed bar", "dynamic_exit_fill": "next bar open", "mfe_is_not_realised": True, "canonical_replay_required": True},
        "frozen_base": _summary([float(row["net_return_bps"]) for row in trades]),
        "results": [{key: value for key, value in result.items() if key != "rows"} for result in results],
        "interpretation": "MAX_TIME is currently the fallback, not a complete exit strategy. Target exits can cap late winners; stale continuation exits must be judged by loser recovery versus winner sacrifice and then canonical replay.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    args = parser.parse_args()
    report = run(save_path=Path(args.save))
    ranked = sorted(report["results"], key=lambda item: (item["recent_120d"]["net_return_bps"], item["full"]["net_return_bps"]), reverse=True)
    print(json.dumps({"frozen_base": report["frozen_base"], "top": ranked[:8]}, ensure_ascii=False, indent=2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
