# -*- coding: utf-8 -*-
"""Research-only edge-life and barrier diagnostics for perp-pressure unwind.

This lab evaluates one already reviewed 1h mechanism on the latest common
730-day BTC/ETH/SOL window. It does not create a blueprint, candidate, shadow
bundle, active registry entry, or order. Fixed horizons and barrier surfaces
are descriptive; no favorable cell is selected after seeing results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.event_study_core import summarize_pnl
from analysis.strategy_factory.mechanism_diagnostics import (
    build_perp_pressure_failed_acceptance_unwind_events,
    futures_context_coverage,
    load_feature_frame,
    microstructure_context_coverage,
)
from analysis.strategy_factory.research_window import resolve_research_window


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "perp_pressure_failed_acceptance_unwind_1h_730d_v1.json"
MECHANISM_PATH = ROOT / "analysis" / "strategy_factory" / "mechanisms" / "perp_pressure_failed_acceptance_unwind.json"
SYMBOLS = ("BTC", "ETH", "SOL")
TIMEFRAME = "1h"
EDGE_HORIZONS = (1, 2, 4, 8, 12, 16, 24, 32, 48)
BARRIER_ATR = (0.5, 1.0, 1.5, 2.0)
COST_BANDS_BPS = (0.0, 20.0, 30.0)
SHIFT_BARS = (-4, -2, -1, 1, 2, 4)
RANDOM_RUNS = 300
RANDOM_SEED = 20260825
INDEPENDENCE_BARS = max(EDGE_HORIZONS)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _hash(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(frame: pd.DataFrame, timestamp: pd.Timestamp, column: str) -> float | None:
    if column not in frame.columns:
        return None
    value = pd.to_numeric(pd.Series([frame.at[timestamp, column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _position(frame: pd.DataFrame, timestamp: pd.Timestamp) -> int:
    value = frame.index.get_loc(timestamp)
    return int(value.start if isinstance(value, slice) else value)


def _side(value: Any) -> str:
    return "LONG" if str(value).upper() == "LONG" else "SHORT"


def _directional_path(
    frame: pd.DataFrame,
    decision_timestamp: pd.Timestamp,
    side: str,
    horizon: int,
) -> dict[str, Any] | None:
    decision_pos = _position(frame, decision_timestamp)
    entry_pos = decision_pos + 1
    end_pos = entry_pos + horizon
    if end_pos > len(frame):
        return None
    entry = float(frame["open"].iloc[entry_pos])
    if not np.isfinite(entry) or entry <= 0:
        return None
    window = frame.iloc[entry_pos:end_pos]
    close = float(window["close"].iloc[-1])
    highs = pd.to_numeric(window["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(window["low"], errors="coerce").to_numpy(dtype=float)
    direction = 1.0 if side == "LONG" else -1.0
    gross = direction * (close / entry - 1.0) * 10000.0
    favourable = (highs / entry - 1.0) * 10000.0 if side == "LONG" else (entry / lows - 1.0) * 10000.0
    adverse = (entry / lows - 1.0) * 10000.0 if side == "LONG" else (highs / entry - 1.0) * 10000.0
    favourable = np.maximum(favourable, 0.0)
    adverse = np.maximum(adverse, 0.0)
    mfe = float(np.max(favourable))
    mae = float(np.max(adverse))
    return {
        "decision_timestamp": decision_timestamp,
        "entry_timestamp": frame.index[entry_pos],
        "entry_price": entry,
        "side": side,
        "horizon_bars": int(horizon),
        "gross_forward_bps": float(gross),
        "mfe_bps": mfe,
        "mae_bps": mae,
        "time_to_mfe_bars": int(np.argmax(favourable) + 1),
        "time_to_mae_bars": int(np.argmax(adverse) + 1),
    }


def _edge_life(frame: pd.DataFrame, events: pd.Series) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        rows: list[dict[str, Any]] = []
        for timestamp, event_side in events.dropna().items():
            item = _directional_path(frame, timestamp, _side(event_side), horizon)
            if item is not None:
                rows.append(item)
        gross = np.asarray([row["gross_forward_bps"] for row in rows], dtype=float)
        mfe = np.asarray([row["mfe_bps"] for row in rows], dtype=float)
        mae = np.asarray([row["mae_bps"] for row in rows], dtype=float)
        item: dict[str, Any] = {
            "trades": int(len(rows)),
            "gross_mean_bps": float(gross.mean()) if len(gross) else None,
            "mfe_mean_bps": float(mfe.mean()) if len(mfe) else None,
            "mae_mean_bps": float(mae.mean()) if len(mae) else None,
            "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
            "time_to_mfe_median_bars": float(np.median([row["time_to_mfe_bars"] for row in rows])) if rows else None,
            "time_to_mae_median_bars": float(np.median([row["time_to_mae_bars"] for row in rows])) if rows else None,
        }
        for cost in COST_BANDS_BPS:
            item[f"cost_{int(cost)}bps"] = summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.array([]))
        output[str(horizon)] = item
    return output


def _barrier_outcome(
    frame: pd.DataFrame,
    decision_timestamp: pd.Timestamp,
    side: str,
    target_atr: float,
    stop_atr: float,
    time_bar: int,
) -> dict[str, Any]:
    decision_pos = _position(frame, decision_timestamp)
    entry_pos = decision_pos + 1
    if entry_pos + time_bar > len(frame):
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    entry = float(frame["open"].iloc[entry_pos])
    atr_value = _number(frame, decision_timestamp, "atr_14")
    if atr_value is None or atr_value <= 0 or not np.isfinite(entry) or entry <= 0:
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    direction = 1.0 if side == "LONG" else -1.0
    target = entry + direction * target_atr * atr_value
    stop = entry - direction * stop_atr * atr_value
    for offset in range(time_bar):
        bar = frame.iloc[entry_pos + offset]
        target_hit = float(bar["high"]) >= target if side == "LONG" else float(bar["low"]) <= target
        stop_hit = float(bar["low"]) <= stop if side == "LONG" else float(bar["high"]) >= stop
        if stop_hit and target_hit:
            return {"outcome": "STOP", "bars_held": offset + 1, "gross_pnl_bps": -stop_atr * atr_value / entry * 10000.0}
        if stop_hit:
            return {"outcome": "STOP", "bars_held": offset + 1, "gross_pnl_bps": -stop_atr * atr_value / entry * 10000.0}
        if target_hit:
            return {"outcome": "TARGET", "bars_held": offset + 1, "gross_pnl_bps": target_atr * atr_value / entry * 10000.0}
    close = float(frame["close"].iloc[entry_pos + time_bar - 1])
    return {
        "outcome": "TIME",
        "bars_held": int(time_bar),
        "gross_pnl_bps": direction * (close / entry - 1.0) * 10000.0,
    }


def _barrier_surface(frame: pd.DataFrame, events: pd.Series) -> dict[str, Any]:
    surface: dict[str, Any] = {}
    for target_atr in BARRIER_ATR:
        for stop_atr in BARRIER_ATR:
            for time_bar in EDGE_HORIZONS:
                outcomes = [
                    _barrier_outcome(frame, timestamp, _side(event_side), target_atr, stop_atr, time_bar)
                    for timestamp, event_side in events.dropna().items()
                ]
                gross = np.asarray([row["gross_pnl_bps"] for row in outcomes if row["gross_pnl_bps"] is not None], dtype=float)
                counts = {name: sum(row["outcome"] == name for row in outcomes) for name in ("TARGET", "STOP", "TIME", "UNRESOLVED")}
                surface[f"u{target_atr:g}_l{stop_atr:g}_t{time_bar}"] = {
                    "target_atr": target_atr,
                    "stop_atr": stop_atr,
                    "time_barrier_bars": time_bar,
                    "counts": counts,
                    "resolved_trades": int(len(gross)),
                    "median_bars_held": float(np.median([row["bars_held"] for row in outcomes if row["bars_held"] is not None])) if outcomes else None,
                    "costs": {
                        str(int(cost)): summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.array([]))
                        for cost in COST_BANDS_BPS
                    },
                }
    return surface


def _independent_events(frame: pd.DataFrame, signal: pd.Series) -> pd.Series:
    candidates = signal.dropna()
    kept: dict[pd.Timestamp, Any] = {}
    last_exit = -1
    for timestamp, event_side in candidates.items():
        position = _position(frame, timestamp)
        if position + 1 + INDEPENDENCE_BARS > len(frame):
            continue
        if position <= last_exit:
            continue
        kept[timestamp] = event_side
        last_exit = position + INDEPENDENCE_BARS
    if not kept:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=object)
    return pd.Series(
        list(kept.values()),
        index=pd.DatetimeIndex(list(kept.keys())),
        dtype=object,
    ).sort_index()


def _event_ledger(symbol: str, frame: pd.DataFrame, raw: pd.Series, independent: pd.Series) -> list[dict[str, Any]]:
    independent_index = set(independent.index)
    rows: list[dict[str, Any]] = []
    for timestamp, event_side in raw.dropna().items():
        position = _position(frame, timestamp)
        entry_pos = position + 1
        if entry_pos >= len(frame):
            continue
        row: dict[str, Any] = {
            "symbol": symbol,
            "event_timestamp": timestamp,
            "entry_timestamp": frame.index[entry_pos],
            "side": _side(event_side),
            "entry_price": _number(frame, frame.index[entry_pos], "open"),
            "independent_event": timestamp in independent_index,
            "event_definition": "perp_pressure_failed_acceptance_unwind",
        }
        for column in (
            "premium_basis_bps", "premium_basis_z_96", "mark_index_basis_bps",
            "mark_index_basis_z_96", "delta_ratio", "participation_score",
            "close_location_pct", "upper_wick_to_range", "lower_wick_to_range",
            "atr_14", "atr_regime_bucket", "trend_regime_bucket",
        ):
            value = frame.at[timestamp, column] if column in frame.columns else None
            row[column] = _json_safe(value) if not isinstance(value, str) else value
        row["prior_high_20"] = _number(frame, timestamp, "prior_high_20")
        row["prior_low_20"] = _number(frame, timestamp, "prior_low_20")
        if "premium_basis_bps" in frame.columns:
            basis = pd.to_numeric(frame["premium_basis_bps"], errors="coerce")
            row["premium_delta_2"] = _json_safe(basis.diff(2).at[timestamp])
        else:
            row["premium_delta_2"] = None
        rows.append(row)
    return rows


def _shifted_events(frame: pd.DataFrame, events: pd.Series, shift: int) -> pd.Series:
    shifted: dict[pd.Timestamp, Any] = {}
    for timestamp, event_side in events.items():
        position = _position(frame, timestamp) + shift
        if 0 <= position < len(frame):
            shifted[frame.index[position]] = event_side
    if not shifted:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=object)
    return _independent_events(
        frame,
        pd.Series(
            list(shifted.values()),
            index=pd.DatetimeIndex(list(shifted.keys())),
            dtype=object,
        ).sort_index(),
    )


def _control_summary(frame: pd.DataFrame, events: pd.Series) -> dict[str, Any]:
    shifted = {str(shift): _edge_life(frame, _shifted_events(frame, events, shift)) for shift in SHIFT_BARS}
    rng = np.random.default_rng(RANDOM_SEED)
    eligible = frame.index[:-INDEPENDENCE_BARS] if len(frame) > INDEPENDENCE_BARS else frame.index[:0]
    side_counts = events.value_counts().to_dict()
    random_means: dict[str, list[float]] = {str(horizon): [] for horizon in EDGE_HORIZONS}
    for _ in range(RANDOM_RUNS):
        if len(eligible) < len(events):
            break
        positions = rng.choice(np.arange(len(eligible)), size=len(events), replace=False)
        sampled = pd.Index(sorted(eligible[positions]))
        sampled_sides: list[Any] = []
        for side, count in sorted(side_counts.items(), key=lambda item: str(item[0])):
            sampled_sides.extend([side] * int(count))
        random_events = pd.Series(sampled_sides, index=sampled, dtype=object)
        curve = _edge_life(frame, random_events)
        for horizon in EDGE_HORIZONS:
            stats = curve[str(horizon)].get("cost_20bps", {})
            value = stats.get("avg_pnl_bps")
            if value is not None:
                random_means[str(horizon)].append(float(value))
    random_summary = {
        horizon: {
            "runs": len(values),
            "mean_net_bps_p50": float(np.percentile(values, 50)) if values else None,
            "mean_net_bps_p90": float(np.percentile(values, 90)) if values else None,
        }
        for horizon, values in random_means.items()
    }
    return {"shifted": shifted, "random": random_summary}


def _subset_events(events: pd.Series, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.Series:
    out = events
    if start is not None:
        out = out.loc[out.index >= start]
    if end is not None:
        out = out.loc[out.index <= end]
    return out


def _provenance(data_dir: Path, futures_dir: Path, micro_dir: Path) -> dict[str, Any]:
    data_dir = data_dir if data_dir.is_absolute() else ROOT / data_dir
    futures_dir = futures_dir if futures_dir.is_absolute() else ROOT / futures_dir
    micro_dir = micro_dir if micro_dir.is_absolute() else ROOT / micro_dir
    data_files: dict[str, str | None] = {}
    for symbol in SYMBOLS:
        for path in (
            data_dir / f"{symbol}USDT_1h.parquet",
            micro_dir / f"{symbol}USDT_aggtrades_1h.parquet",
            futures_dir / f"{symbol}USDT_premium_index_1h.parquet",
        ):
            data_files[str(path.relative_to(ROOT))] = _hash(path)
    return {
        "code_sha256": {
            str(path.relative_to(ROOT)): _hash(path)
            for path in (Path(__file__), PROTOCOL_PATH, MECHANISM_PATH)
        },
        "data_sha256": data_files,
    }


def build_report(
    *,
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
    micro_dir: str | Path = "data/microstructure",
) -> tuple[dict[str, Any], pd.DataFrame]:
    frames_full = {
        symbol: load_feature_frame(symbol, data_dir, futures_context_dir=futures_dir, microstructure_dir=micro_dir)
        for symbol in SYMBOLS
    }
    frames, window = resolve_research_window(frames_full, lookback_days=730)
    if len(frames) != len(SYMBOLS):
        raise RuntimeError(f"common universe incomplete: {sorted(frames)}")
    holdout_start = pd.Timestamp(window["start"]) + (pd.Timestamp(window["end"]) - pd.Timestamp(window["start"])) * 0.70
    recent_start = pd.Timestamp(window["end"]) - pd.Timedelta(days=120)

    assets: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    event_series: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        raw = build_perp_pressure_failed_acceptance_unwind_events(frame)
        independent = _independent_events(frame, raw)
        event_series[symbol] = independent
        ledger = _event_ledger(symbol, frame, raw, independent)
        ledger_rows.extend(ledger)
        assets[symbol] = {
            "symbol": symbol,
            "rows": int(len(frame)),
            "start": frame.index.min(),
            "end": frame.index.max(),
            "raw_event_count": int(raw.notna().sum()),
            "independent_event_count": int(independent.notna().sum()),
            "side_counts": {str(key): int(value) for key, value in independent.value_counts().to_dict().items()},
            "readiness": {
                "futures_context": futures_context_coverage(frame),
                "microstructure_context": microstructure_context_coverage(frame),
            },
            "event_ledger": ledger,
            "edge_life": _edge_life(frame, independent),
            "triple_barrier": _barrier_surface(frame, independent),
            "controls": _control_summary(frame, independent),
            "holdout": _edge_life(frame, _subset_events(independent, start=holdout_start)),
            "recent_120d": _edge_life(frame, _subset_events(independent, start=recent_start)),
        }

    pooled_edge: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            for timestamp, event_side in event_series[symbol].items():
                item = _directional_path(frame, timestamp, _side(event_side), horizon)
                if item is not None:
                    rows.append(item)
        gross = np.asarray([row["gross_forward_bps"] for row in rows], dtype=float)
        mfe = np.asarray([row["mfe_bps"] for row in rows], dtype=float)
        mae = np.asarray([row["mae_bps"] for row in rows], dtype=float)
        pooled_edge[str(horizon)] = {
            "trades": int(len(rows)),
            "gross_mean_bps": float(gross.mean()) if len(gross) else None,
            "mfe_mean_bps": float(mfe.mean()) if len(mfe) else None,
            "mae_mean_bps": float(mae.mean()) if len(mae) else None,
            "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
            "time_to_mfe_median_bars": float(np.median([row["time_to_mfe_bars"] for row in rows])) if rows else None,
            "time_to_mae_median_bars": float(np.median([row["time_to_mae_bars"] for row in rows])) if rows else None,
            **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.array([])) for cost in COST_BANDS_BPS},
        }

    total_independent = sum(item["independent_event_count"] for item in assets.values())
    readiness = {
        symbol: assets[symbol]["readiness"]["microstructure_context"].get("ready_ratio")
        for symbol in SYMBOLS
    }
    pooled_status = "RESEARCH_MORE_DATA_WAIT"
    if total_independent >= 80 and all((value or 0.0) >= 0.95 for value in readiness.values()):
        pooled_status = "DIAGNOSTIC_COMPLETE_REQUIRES_COUNCIL"
    report = {
        "schema_version": "perp_pressure_edge_life_lab_v1",
        "report": "PERP_PRESSURE_FAILED_ACCEPTANCE_UNWIND_1H_EDGE_LIFE",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")),
        "mechanism_sha256": _hash(MECHANISM_PATH),
        "universe": {"symbols": list(SYMBOLS), "timeframe": TIMEFRAME, "window": window, "holdout_start": holdout_start, "recent_start": recent_start},
        "provenance": _provenance(Path(data_dir), Path(futures_dir), Path(micro_dir)),
        "assets": assets,
        "pooled": {
            "raw_events": int(sum(int(item["raw_event_count"]) for item in assets.values())),
            "independent_events": int(total_independent),
            "side_counts": {
                str(key): int(value)
                for key, value in pd.concat(list(event_series.values())).value_counts().to_dict().items()
            },
            "edge_life": pooled_edge,
            "leave_one_symbol_out": {
                f"without_{excluded}": int(total_independent - assets[excluded]["independent_event_count"])
                for excluded in SYMBOLS
            },
        },
        "decision": pooled_status,
        "next_action": "Do not create a blueprint. Repair or extend causal 1h context coverage, then rerun the same frozen event definition; changing thresholds requires a new mechanism review.",
        "kill_or_wait_reason": {
            "minimum_independent_events": bool(total_independent >= 80),
            "microstructure_ready_ratio_by_symbol": readiness,
            "current_data_is_sufficient_for_quality_gate": bool(total_independent >= 80 and all((value or 0.0) >= 0.95 for value in readiness.values())),
        },
    }
    return _json_safe(report), pd.DataFrame(ledger_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/perp_pressure_failed_acceptance_unwind_1h_730d_v1.json")
    parser.add_argument("--ledger-save", default="analysis/reports/perp_pressure_failed_acceptance_unwind_1h_730d_v1_event_ledger.parquet")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--micro-dir", default="data/microstructure")
    args = parser.parse_args()
    report, ledger = build_report(data_dir=args.data_dir, futures_dir=args.futures_dir, micro_dir=args.micro_dir)
    report_path = ROOT / args.save
    ledger_path = ROOT / args.ledger_save
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.to_parquet(ledger_path, index=False)
    print(json.dumps({
        "report": str(report_path),
        "ledger": str(ledger_path),
        "decision": report["decision"],
        "independent_events": report["pooled"]["independent_events"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
