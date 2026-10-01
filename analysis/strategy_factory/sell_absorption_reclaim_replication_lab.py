# -*- coding: utf-8 -*-
"""Exact 1h/730d replication of the prior sell-absorption reclaim lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.event_study_core import event_index, non_overlapping_event_index, summarize_pnl  # noqa: E402
from analysis.strategy_factory.acceptance_breakout_edge_life_lab import (  # noqa: E402
    _barrier,
    _barrier_summary,
    _controls,
    _generic_continuation_signal,
    _json_safe,
    _load_common_frames,
    _path_summary,
    _path_values,
)
from analysis.strategy_factory.regime_mechanism_search import _hypotheses  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "sell_absorption_reclaim_sideways_lowvol_replication_1h_730d_v1.json"
SYMBOLS = ("BTC", "ETH", "SOL")
FAMILY = "sell_absorption_reclaim_long"
REGIME = "SIDEWAYS_LOWVOL"
SIDE = "LONG"
SCOPE_DAYS = 730
INDEPENDENCE_BARS = 48
EDGE_HORIZONS = (1, 2, 4, 8, 12, 16, 24, 32, 48)
PRIMARY_BARRIER = (1.0, 1.0, 16)


def _hash(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hypothesis():
    matches = [item for item in _hypotheses() if item.family == FAMILY and item.regime == REGIME]
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen hypothesis, found {len(matches)}")
    return matches[0]


def _signal(frame: pd.DataFrame, hypothesis: Any, start: pd.Timestamp) -> pd.Series:
    regime = frame.attrs["_contract_regime_table"]
    signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
    signal &= frame.index >= start
    signal &= regime["regime_id"].eq(REGIME)
    return signal.fillna(False).astype(bool)


def _pooled_edge(frames: dict[str, pd.DataFrame], events: dict[str, pd.Index]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        gross_parts: list[np.ndarray] = []
        mfe_parts: list[np.ndarray] = []
        mae_parts: list[np.ndarray] = []
        for symbol, frame in frames.items():
            gross, mfe, mae = _path_values(frame, events[symbol], horizon)
            gross_parts.append(gross)
            mfe_parts.append(mfe)
            mae_parts.append(mae)
        gross = np.concatenate(gross_parts) if gross_parts else np.asarray([])
        mfe = np.concatenate(mfe_parts) if mfe_parts else np.asarray([])
        mae = np.concatenate(mae_parts) if mae_parts else np.asarray([])
        output[str(horizon)] = {
            "trades": int(len(gross)),
            "gross_mfe_bps": float(mfe.mean()) if len(mfe) else None,
            "gross_mae_bps": float(mae.mean()) if len(mae) else None,
            "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
            **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([])) for cost in (0.0, 20.0, 30.0)},
        }
    return output


def run() -> tuple[dict[str, Any], pd.DataFrame]:
    frames, start, end = _load_common_frames()
    hypothesis = _hypothesis()
    holdout_start = start + (end - start) * 0.70
    recent_start = end - pd.Timedelta(days=120)
    raw_events: dict[str, pd.Index] = {}
    independent_events: dict[str, pd.Index] = {}
    per_symbol: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        signal = _signal(frame, hypothesis, start)
        raw = event_index(frame, signal, max(EDGE_HORIZONS))
        independent = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
        raw_events[symbol] = raw
        independent_events[symbol] = independent
        holdout = independent[independent >= holdout_start]
        recent = independent[independent >= recent_start]
        generic = _generic_continuation_signal(frame)
        overlap_candidates = set(raw).intersection(set(event_index(frame, generic, max(EDGE_HORIZONS))))
        controls_signal = pd.Series(False, index=frame.index, dtype=bool)
        controls_signal.loc[independent] = True
        per_symbol[symbol] = {
            "raw_events": int(len(raw)),
            "independent_events": int(len(independent)),
            "holdout_events": int(len(holdout)),
            "recent_120d_events": int(len(recent)),
            "edge_life": {str(h): _path_summary(frame, independent, h) for h in EDGE_HORIZONS},
            "holdout_h16": _path_summary(frame, holdout, 16),
            "recent_h16": _path_summary(frame, recent, 16),
            "triple_barrier_primary": _barrier_summary(frame, independent, *PRIMARY_BARRIER),
            "controls": _controls(frame, controls_signal),
            "generic_continuation_overlap_events": int(len(overlap_candidates)),
            "oi_source": frame.attrs.get("oi_source", "unknown"),
        }
        for timestamp in raw:
            position = frame.index.get_loc(timestamp)
            entry_pos = int(position) + 1
            if entry_pos >= len(frame):
                continue
            ledger_rows.append({
                "symbol": symbol,
                "family": FAMILY,
                "regime": REGIME,
                "side": SIDE,
                "decision_timestamp": timestamp,
                "entry_timestamp": frame.index[entry_pos],
                "entry_price": float(frame["open"].iloc[entry_pos]),
                "independent_48h_event": timestamp in set(independent),
                "definition_version": "sell_absorption_reclaim_sideways_lowvol_replication_1h_730d_v1",
            })

    pooled = _pooled_edge(frames, independent_events)
    pooled_barrier_rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        for timestamp in independent_events[symbol]:
            pooled_barrier_rows.append(_barrier(frame, timestamp, *PRIMARY_BARRIER))
    gross = np.asarray([row["gross_pnl_bps"] for row in pooled_barrier_rows if row["gross_pnl_bps"] is not None], dtype=float)
    pooled_primary = {
        "trades": int(len(gross)),
        "outcomes": pd.Series([row["outcome"] for row in pooled_barrier_rows]).value_counts().to_dict(),
        **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([])) for cost in (0.0, 20.0, 30.0)},
    }
    leave_one_out: dict[str, Any] = {}
    for excluded in SYMBOLS:
        parts: list[np.ndarray] = []
        for symbol, frame in frames.items():
            if symbol == excluded:
                continue
            parts.append(_path_values(frame, independent_events[symbol], 16)[0])
        values = np.concatenate(parts) if parts else np.asarray([])
        leave_one_out[excluded] = {"trades": int(len(values)), "cost_20bps": summarize_pnl(values - 20.0) if len(values) else summarize_pnl(np.asarray([])), "cost_30bps": summarize_pnl(values - 30.0) if len(values) else summarize_pnl(np.asarray([]))}

    raw_total = sum(len(item) for item in raw_events.values())
    independent_total = sum(len(item) for item in independent_events.values())
    overlap_total = sum(item["generic_continuation_overlap_events"] for item in per_symbol.values())
    shift_fail = [symbol for symbol, item in per_symbol.items() if item["controls"].get("shifted_competitors")]
    random_fail = [symbol for symbol, item in per_symbol.items() if not item["controls"].get("real_beats_random_p90")]
    if shift_fail:
        status = "REPLICATION_KILL_SHIFTED_TIMING"
    elif random_fail or (pooled_primary["cost_30bps"].get("total_pnl_bps") or 0.0) <= 0.0:
        status = "REPLICATION_RESEARCH_MORE_COST_OR_RANDOM"
    else:
        status = "REPLICATION_DIAGNOSTIC_PASS_NO_PROMOTION"
    report = {
        "schema_version": "sell_absorption_reclaim_replication_lab_v1",
        "report": "SELL_ABSORPTION_RECLAIM_SIDEWAYS_LOWVOL_REPLICATION",
        "research_only": True,
        "replication_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": {"path": str(PROTOCOL_PATH.relative_to(ROOT)), "sha256": _hash(PROTOCOL_PATH), "family": FAMILY, "regime": REGIME, "hypothesis_id": hypothesis.hypothesis_id, "params": hypothesis.params},
        "scope": {"symbols": list(SYMBOLS), "timeframe": "1h", "scope_days": SCOPE_DAYS, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "entry": "next 1h open", "independence_bars": INDEPENDENCE_BARS},
        "coverage": {"raw_events": raw_total, "independent_events": independent_total, "by_symbol": {symbol: {"raw": len(raw_events[symbol]), "independent": len(independent_events[symbol])} for symbol in SYMBOLS}},
        "per_symbol": per_symbol,
        "edge_life": pooled,
        "triple_barrier_primary": pooled_primary,
        "leave_one_symbol_out": leave_one_out,
        "generic_continuation_overlap_events": overlap_total,
        "gate_summary": {"shifted_failure_symbols": shift_fail, "random_failure_symbols": random_fail, "primary_30bps_positive": (pooled_primary["cost_30bps"].get("total_pnl_bps") or 0.0) > 0.0, "no_promotion": True},
        "diagnostic_status": status,
        "lineage_decision": "This result updates the existing absorption lineage only; it cannot create a new alpha family.",
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }
    return report, pd.DataFrame(ledger_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/sell_absorption_reclaim_sideways_lowvol_replication_1h_730d_v1.json")
    parser.add_argument("--ledger", default="analysis/reports/sell_absorption_reclaim_sideways_lowvol_replication_1h_730d_v1_event_ledger.parquet")
    args = parser.parse_args()
    report, ledger = run()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger.to_parquet(ROOT / args.ledger, index=False)
    print(f"{report['report']} | raw={report['coverage']['raw_events']} independent={report['coverage']['independent_events']} status={report['diagnostic_status']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
