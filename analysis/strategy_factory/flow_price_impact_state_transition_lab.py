# -*- coding: utf-8 -*-
"""Research-only 1h flow-to-price-impact transition lab.

The baseline is pre-registered in
``protocols/flow_price_impact_state_transition_1h_730d_v1.json``.  It tests
one causal state transition across BTC/ETH/SOL and does not add OI, funding,
basis, regime filters, 5m inputs, or parameter search.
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

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "flow_price_impact_state_transition_1h_730d_v1.json"
SYMBOLS = ("BTC", "ETH", "SOL")
TIMEFRAME = "1h"
ROLLING_BARS = 2160  # 90 closed days on 1h data
MIN_ROLLING_BARS = 720
FLOW_Z_THRESHOLD = 2.5
REJECTED_IMPACT_Z = 0.0
ACCEPTED_IMPACT_Z = 1.0
MAX_LIFE_BARS = 8
TARGET_ATR = 1.25
STOP_ATR = 1.0
COST_BANDS_BPS = (20.0, 40.0)
SHIFT_BARS = (-2, -1, 1, 2)
RANDOM_RUNS = 300
RANDOM_SEED = 20260825


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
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


def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy().sort_index()
    flow_ratio = pd.to_numeric(out.get("agg_delta_ratio"), errors="coerce")
    flow_quote = flow_ratio * pd.to_numeric(out.get("agg_trade_quote_volume"), errors="coerce")
    volume = pd.to_numeric(out.get("agg_trade_quote_volume"), errors="coerce")
    causal_volume_median = volume.shift(1).rolling(ROLLING_BARS, min_periods=MIN_ROLLING_BARS).median()
    out["signed_flow_quote"] = flow_quote
    out["flow_intensity"] = _safe_div(flow_quote, causal_volume_median)

    prior_intensity = out["flow_intensity"].shift(1)
    intensity_median = prior_intensity.rolling(ROLLING_BARS, min_periods=MIN_ROLLING_BARS).median()
    intensity_mad = (prior_intensity - intensity_median).abs().rolling(
        ROLLING_BARS, min_periods=MIN_ROLLING_BARS
    ).median()
    out["flow_intensity_z"] = _safe_div(
        out["flow_intensity"] - intensity_median,
        intensity_mad * 1.4826,
    )

    high = pd.to_numeric(out["high"], errors="coerce")
    low = pd.to_numeric(out["low"], errors="coerce")
    close = pd.to_numeric(out["close"], errors="coerce")
    open_price = pd.to_numeric(out["open"], errors="coerce")
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    out["atr20"] = true_range.rolling(20, min_periods=20).mean()
    out["impact_raw"] = _safe_div(
        np.sign(flow_quote) * (close - open_price), out["atr20"]
    )
    prior_impact = out["impact_raw"].shift(1)
    impact_median = prior_impact.rolling(ROLLING_BARS, min_periods=MIN_ROLLING_BARS).median()
    impact_mad = (prior_impact - impact_median).abs().rolling(
        ROLLING_BARS, min_periods=MIN_ROLLING_BARS
    ).median()
    out["impact_state_z"] = _safe_div(
        out["impact_raw"] - impact_median,
        impact_mad * 1.4826,
    )
    out["flow_direction"] = np.sign(flow_quote)
    out["flow_shock"] = out["flow_intensity_z"].abs().ge(FLOW_Z_THRESHOLD)
    out["rejected_state"] = out["flow_shock"] & out["impact_state_z"].le(REJECTED_IMPACT_Z)
    out["accepted_state"] = out["flow_shock"] & out["impact_state_z"].ge(ACCEPTED_IMPACT_Z)
    out["data_ready"] = out[["signed_flow_quote", "flow_intensity_z", "atr20", "impact_state_z"]].notna().all(axis=1)
    out["event"] = (
        out["accepted_state"]
        & out["rejected_state"].shift(1).fillna(False)
        & out["flow_direction"].ne(0.0)
        & out["flow_direction"].eq(out["flow_direction"].shift(1))
    )
    return out.replace([np.inf, -np.inf], np.nan)


def _eligible_event_positions(frame: pd.DataFrame, mask: pd.Series, horizon: int) -> pd.Index:
    signal = mask.reindex(frame.index).fillna(False).astype(bool)
    if len(signal):
        signal.iloc[-(horizon + 1):] = False
    return frame.index[signal]


def _first_event_wins(frame: pd.DataFrame, raw: pd.Index, horizon: int) -> pd.Index:
    positions = frame.index.get_indexer(raw)
    kept: list[int] = []
    last_exit = -1
    for position in positions:
        if position <= last_exit:
            continue
        kept.append(int(position))
        last_exit = int(position) + horizon
    return frame.index[kept]


def _side_at(frame: pd.DataFrame, timestamp: pd.Timestamp) -> str:
    return "LONG" if float(frame.at[timestamp, "flow_direction"]) > 0 else "SHORT"


def _signed_return(entry: float, exit_price: float, side: str) -> float:
    direction = 1.0 if side == "LONG" else -1.0
    return (exit_price - entry) / entry * 10000.0 * direction


def _records(frame: pd.DataFrame, events: pd.Index) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for accepted_timestamp in events:
        position = int(frame.index.get_loc(accepted_timestamp))
        rejected_position = position - 1
        entry_position = position + 1
        if rejected_position < 0 or entry_position >= len(frame):
            continue
        rejected_timestamp = frame.index[rejected_position]
        entry_timestamp = frame.index[entry_position]
        side = _side_at(frame, accepted_timestamp)
        rows.append(
            {
                "accepted_timestamp": accepted_timestamp,
                "rejected_timestamp": rejected_timestamp,
                "entry_timestamp": entry_timestamp,
                "side": side,
                "entry_price": float(frame.at[entry_timestamp, "open"]),
                "flow_intensity_rejected": float(frame.at[rejected_timestamp, "flow_intensity"]),
                "flow_intensity_accepted": float(frame.at[accepted_timestamp, "flow_intensity"]),
                "flow_z_rejected": float(frame.at[rejected_timestamp, "flow_intensity_z"]),
                "flow_z_accepted": float(frame.at[accepted_timestamp, "flow_intensity_z"]),
                "impact_state_rejected": float(frame.at[rejected_timestamp, "impact_state_z"]),
                "impact_state_accepted": float(frame.at[accepted_timestamp, "impact_state_z"]),
                "atr20_at_entry": float(frame.at[accepted_timestamp, "atr20"]),
                "data_readiness": bool(frame.at[accepted_timestamp, "data_ready"]),
            }
        )
    return rows


def _pnl_records(frame: pd.DataFrame, records: Iterable[dict[str, Any]], horizon: int, cost: float) -> np.ndarray:
    values: list[float] = []
    for record in records:
        timestamp = pd.Timestamp(record["accepted_timestamp"])
        position = int(frame.index.get_loc(timestamp))
        entry_position = position + 1
        exit_position = entry_position + horizon - 1
        if exit_position >= len(frame):
            continue
        entry = float(frame["open"].iloc[entry_position])
        exit_price = float(frame["close"].iloc[exit_position])
        values.append(_signed_return(entry, exit_price, str(record["side"])) - cost)
    return np.asarray(values, dtype=float)


def _path_diagnostics(frame: pd.DataFrame, records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for horizon in (1, 2, 4, 6, 8):
        gross: list[float] = []
        mfe: list[float] = []
        mae: list[float] = []
        for record in records:
            position = int(frame.index.get_loc(pd.Timestamp(record["accepted_timestamp"])))
            entry_position = position + 1
            end = entry_position + horizon
            if end > len(frame):
                continue
            entry = float(frame["open"].iloc[entry_position])
            window = frame.iloc[entry_position:end]
            side = str(record["side"])
            gross.append(_signed_return(entry, float(window["close"].iloc[-1]), side))
            if side == "LONG":
                mfe.append(max(0.0, (float(window["high"].max()) - entry) / entry * 10000.0))
                mae.append(max(0.0, (entry - float(window["low"].min())) / entry * 10000.0))
            else:
                mfe.append(max(0.0, (entry - float(window["low"].min())) / entry * 10000.0))
                mae.append(max(0.0, (float(window["high"].max()) - entry) / entry * 10000.0))
        gross_array = np.asarray(gross, dtype=float)
        mfe_array = np.asarray(mfe, dtype=float)
        mae_array = np.asarray(mae, dtype=float)
        result[str(horizon)] = {
            "trades": int(len(gross_array)),
            "mfe_bps": float(mfe_array.mean()) if len(mfe_array) else None,
            "mae_bps": float(mae_array.mean()) if len(mae_array) else None,
            "mfe_mae_ratio": float(mfe_array.mean() / mae_array.mean()) if len(mae_array) and mae_array.mean() > 0 else None,
            "costs": {
                str(int(cost)): _summarize(gross_array - cost)
                for cost in COST_BANDS_BPS
            },
        }
    return result


def _barrier(frame: pd.DataFrame, record: dict[str, Any]) -> dict[str, Any]:
    position = int(frame.index.get_loc(pd.Timestamp(record["accepted_timestamp"])))
    entry_position = position + 1
    if entry_position + MAX_LIFE_BARS > len(frame):
        return {"outcome": "UNRESOLVED", "gross_pnl_bps": None, "bars_held": None}
    entry = float(frame["open"].iloc[entry_position])
    atr = float(record["atr20_at_entry"])
    side = str(record["side"])
    direction = 1.0 if side == "LONG" else -1.0
    target = entry + direction * TARGET_ATR * atr
    stop = entry - direction * STOP_ATR * atr
    for offset in range(MAX_LIFE_BARS):
        bar = frame.iloc[entry_position + offset]
        target_hit = float(bar["high"]) >= target if side == "LONG" else float(bar["low"]) <= target
        stop_hit = float(bar["low"]) <= stop if side == "LONG" else float(bar["high"]) >= stop
        if target_hit and stop_hit:
            return {"outcome": "AMBIGUOUS", "gross_pnl_bps": None, "bars_held": offset + 1}
        if target_hit:
            return {"outcome": "TARGET", "gross_pnl_bps": TARGET_ATR * atr / entry * 10000.0, "bars_held": offset + 1}
        if stop_hit:
            return {"outcome": "STOP", "gross_pnl_bps": -STOP_ATR * atr / entry * 10000.0, "bars_held": offset + 1}
    close = float(frame["close"].iloc[entry_position + MAX_LIFE_BARS - 1])
    return {"outcome": "TIME", "gross_pnl_bps": _signed_return(entry, close, side), "bars_held": MAX_LIFE_BARS}


def _summarize(values: np.ndarray) -> dict[str, Any]:
    if len(values) == 0:
        return {"trades": 0, "total_pnl_bps": None, "avg_pnl_bps": None, "profit_factor": None, "win_rate": None, "max_drawdown_bps": None}
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "total_pnl_bps": float(values.sum()),
        "avg_pnl_bps": float(values.mean()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((values > 0).mean()),
        "max_drawdown_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _barrier_diagnostics(frame: pd.DataFrame, records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [_barrier(frame, record) for record in records]
    resolved = [item for item in outcomes if item["gross_pnl_bps"] is not None]
    gross = np.asarray([item["gross_pnl_bps"] for item in resolved], dtype=float)
    counts = {name: sum(item["outcome"] == name for item in outcomes) for name in ("TARGET", "STOP", "TIME", "AMBIGUOUS", "UNRESOLVED")}
    return {
        "target_atr": TARGET_ATR,
        "stop_atr": STOP_ATR,
        "time_barrier_bars": MAX_LIFE_BARS,
        "counts": counts,
        "resolved_trades": int(len(gross)),
        "costs": {str(int(cost)): _summarize(gross - cost) for cost in COST_BANDS_BPS},
    }


def _records_with_sides(frame: pd.DataFrame, events: pd.Index, sides: pd.Series | None = None) -> list[dict[str, Any]]:
    records = _records(frame, events)
    if sides is None:
        return records
    for record in records:
        record["side"] = "LONG" if float(sides.at[pd.Timestamp(record["accepted_timestamp"])]) > 0 else "SHORT"
    return records


def _shifted_controls(frame: pd.DataFrame, independent_signal: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    config_records = _records(frame, frame.index[independent_signal])
    for shift in SHIFT_BARS:
        shifted = independent_signal.shift(shift).fillna(False).astype(bool)
        events = _first_event_wins(frame, _eligible_event_positions(frame, shifted, MAX_LIFE_BARS), MAX_LIFE_BARS)
        records = _records_with_sides(frame, events)
        out[str(shift)] = {str(int(cost)): _summarize(_pnl_records(frame, records, MAX_LIFE_BARS, cost)) for cost in COST_BANDS_BPS}
    return out


def _random_controls(frame: pd.DataFrame, independent_events: pd.Index) -> dict[str, Any]:
    rng = np.random.default_rng(RANDOM_SEED)
    eligible = _eligible_event_positions(frame, pd.Series(True, index=frame.index), MAX_LIFE_BARS)
    n = len(independent_events)
    totals = {str(int(cost)): [] for cost in COST_BANDS_BPS}
    avgs = {str(int(cost)): [] for cost in COST_BANDS_BPS}
    if n == 0 or len(eligible) < n:
        return {"runs": 0}
    for _ in range(RANDOM_RUNS):
        sampled = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False)).sort_values()
        records = _records_with_sides(frame, sampled)
        for cost in COST_BANDS_BPS:
            values = _pnl_records(frame, records, MAX_LIFE_BARS, cost)
            if len(values):
                totals[str(int(cost))].append(float(values.sum()))
                avgs[str(int(cost))].append(float(values.mean()))
    return {
        "runs": RANDOM_RUNS,
        "same_trade_count": n,
        "total_pnl_bps": {key: {"p10": float(np.quantile(values, .10)), "p50": float(np.quantile(values, .50)), "p90": float(np.quantile(values, .90))} if values else {} for key, values in totals.items()},
        "avg_pnl_bps": {key: {"p10": float(np.quantile(values, .10)), "p50": float(np.quantile(values, .50)), "p90": float(np.quantile(values, .90))} if values else {} for key, values in avgs.items()},
    }


def _asset_result(symbol: str, frame: pd.DataFrame, holdout_start: pd.Timestamp) -> dict[str, Any]:
    raw = _eligible_event_positions(frame, frame["event"], MAX_LIFE_BARS)
    independent = _first_event_wins(frame, raw, MAX_LIFE_BARS)
    records = _records(frame, independent)
    signal = pd.Series(False, index=frame.index, dtype=bool)
    signal.loc[independent] = True
    fixed = {str(int(cost)): _summarize(_pnl_records(frame, records, MAX_LIFE_BARS, cost)) for cost in COST_BANDS_BPS}
    holdout_records = [record for record in records if pd.Timestamp(record["accepted_timestamp"]) >= holdout_start]
    recent_start = frame.index.max() - pd.Timedelta(days=120)
    recent_records = [record for record in records if pd.Timestamp(record["accepted_timestamp"]) >= recent_start]
    side_counts = {
        "LONG": sum(record["side"] == "LONG" for record in records),
        "SHORT": sum(record["side"] == "SHORT" for record in records),
    }
    barrier = _barrier_diagnostics(frame, records)
    return {
        "symbol": symbol,
        "rows": int(len(frame)),
        "start": frame.index.min(),
        "end": frame.index.max(),
        "readiness": {
            "flow_ready_ratio": float(frame["data_ready"].mean()),
            "ohlcv_rows": int(frame[["open", "high", "low", "close"]].notna().all(axis=1).sum()),
        },
        "raw_event_count": int(len(raw)),
        "independent_event_count": int(len(independent)),
        "side_counts": side_counts,
        "event_ledger": records,
        "edge_life": _path_diagnostics(frame, records),
        "primary_fixed_8h": fixed,
        "primary_holdout_8h": {str(int(cost)): _summarize(_pnl_records(frame, holdout_records, MAX_LIFE_BARS, cost)) for cost in COST_BANDS_BPS},
        "recent_120d_8h": {str(int(cost)): _summarize(_pnl_records(frame, recent_records, MAX_LIFE_BARS, cost)) for cost in COST_BANDS_BPS},
        "triple_barrier": barrier,
        "shifted_controls": _shifted_controls(frame, signal),
        "random_controls": _random_controls(frame, independent),
        "monthly_events": {str(key): int(value) for key, value in pd.Series(1, index=independent).groupby(independent.to_period("M")).sum().items()},
    }


def _pooled_stats(frames: dict[str, pd.DataFrame], records: dict[str, list[dict[str, Any]]], cost: float) -> dict[str, Any]:
    values: list[float] = []
    for symbol, frame in frames.items():
        values.extend(_pnl_records(frame, records.get(symbol, []), MAX_LIFE_BARS, cost).tolist())
    return _summarize(np.asarray(values, dtype=float))


def build_report(
    *,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> dict[str, Any]:
    raw = build_cross_asset_frames(SYMBOLS, timeframe=TIMEFRAME, data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    full = {symbol: _prepare_frame(frame) for symbol, frame in raw.items()}
    frames, window = resolve_research_window(full, lookback_days=PRIMARY_LOOKBACK_DAYS)
    holdout_start = pd.Timestamp(window["start"]) + (pd.Timestamp(window["end"]) - pd.Timestamp(window["start"])) * 0.70
    assets = {symbol: _asset_result(symbol, frames[symbol], holdout_start) for symbol in SYMBOLS}
    records = {symbol: assets[symbol]["event_ledger"] for symbol in SYMBOLS}
    pooled_fixed = {str(int(cost)): _pooled_stats(frames, records, cost) for cost in COST_BANDS_BPS}
    leave_one_out = {
        f"without_{excluded}": {str(int(cost)): _pooled_stats(
            {symbol: frame for symbol, frame in frames.items() if symbol != excluded},
            {symbol: rows for symbol, rows in records.items() if symbol != excluded},
            cost,
        ) for cost in COST_BANDS_BPS}
        for excluded in SYMBOLS
    }
    pooled_holdout_records = {
        symbol: [row for row in rows if pd.Timestamp(row["accepted_timestamp"]) >= holdout_start]
        for symbol, rows in records.items()
    }
    pooled_recent_records = {
        symbol: [row for row in rows if pd.Timestamp(row["accepted_timestamp"]) >= frames[symbol].index.max() - pd.Timedelta(days=120)]
        for symbol, rows in records.items()
    }
    pooled_holdout = {str(int(cost)): _pooled_stats(frames, pooled_holdout_records, cost) for cost in COST_BANDS_BPS}
    pooled_recent = {str(int(cost)): _pooled_stats(frames, pooled_recent_records, cost) for cost in COST_BANDS_BPS}
    primary = pooled_fixed["20"]
    holdout = pooled_holdout["20"]
    control_p90s = {
        symbol: assets[symbol]["random_controls"].get("avg_pnl_bps", {}).get("20", {}).get("p90")
        for symbol in SYMBOLS
    }
    pooled = {
        "raw_events": int(sum(assets[symbol]["raw_event_count"] for symbol in SYMBOLS)),
        "independent_events": int(sum(assets[symbol]["independent_event_count"] for symbol in SYMBOLS)),
        "side_counts": {
            side: int(sum(assets[symbol]["side_counts"][side] for symbol in SYMBOLS))
            for side in ("LONG", "SHORT")
        },
        "primary_fixed_8h": pooled_fixed,
        "holdout_last_30pct": pooled_holdout,
        "recent_120d": pooled_recent,
        "leave_one_out": leave_one_out,
        "holdout_start": holdout_start,
        "control_p90_avg_bps": control_p90s,
    }
    pooled["gate_check"] = {
        "minimum_independent_events": pooled["independent_events"] >= 80,
        "cost_pf_ge_1_20": primary["profit_factor"] is not None and primary["profit_factor"] >= 1.20,
        "holdout_positive": holdout["total_pnl_bps"] is not None and holdout["total_pnl_bps"] > 0,
        "at_least_two_symbols_pf_ge_1_20": sum(
            assets[symbol]["primary_fixed_8h"]["20"]["profit_factor"] is not None
            and assets[symbol]["primary_fixed_8h"]["20"]["profit_factor"] >= 1.20
            for symbol in SYMBOLS
        ) >= 2,
        "no_single_symbol_dominance": all(
            all(
                result[str(int(20.0))]["profit_factor"] is not None
                and result[str(int(20.0))]["profit_factor"] >= 1.20
                for result in leave_one_out.values()
            ) for _ in [0]
        ),
        "control_p90_beaten_per_symbol": all(
            assets[symbol]["primary_fixed_8h"]["20"]["avg_pnl_bps"] is not None
            and control_p90s[symbol] is not None
            and assets[symbol]["primary_fixed_8h"]["20"]["avg_pnl_bps"] > control_p90s[symbol]
            for symbol in SYMBOLS
        ),
    }
    pooled["gate_check"]["status"] = "RESEARCH_MORE" if all(pooled["gate_check"].values()) else "KILL"
    return {
        "schema_version": "flow_price_impact_state_transition_lab_v1",
        "report": "FLOW_PRICE_IMPACT_STATE_TRANSITION_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")),
        "universe": {"symbols": list(SYMBOLS), "timeframe": TIMEFRAME, "window": window, "holdout_start": holdout_start},
        "provenance": {
            "code_sha256": {str(path.relative_to(ROOT)): _hash(path) for path in (PROTOCOL_PATH, ROOT / "analysis" / "strategy_factory" / "alpha_features.py", Path(__file__))},
            "data_sha256": {str((ROOT / "data" / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet").relative_to(ROOT)): _hash(ROOT / "data" / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet") for symbol in SYMBOLS},
        },
        "assets": assets,
        "pooled": pooled,
        "summary": {
            "independent_events": pooled["independent_events"],
            "side_counts": pooled["side_counts"],
            "primary_pf_20bps": primary["profit_factor"],
            "primary_total_pnl_bps_20bps": primary["total_pnl_bps"],
            "holdout_total_pnl_bps_20bps": holdout["total_pnl_bps"],
            "gate_status": pooled["gate_check"]["status"],
            "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/flow_price_impact_state_transition_1h_730d_v1.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | independent={report['pooled']['independent_events']} "
        f"PF20={report['summary']['primary_pf_20bps']} holdout={report['summary']['holdout_total_pnl_bps_20bps']} "
        f"status={report['summary']['gate_status']}"
    )
    for symbol, result in report["assets"].items():
        print(
            f"{symbol}: raw={result['raw_event_count']} independent={result['independent_event_count']} "
            f"long={result['side_counts']['LONG']} short={result['side_counts']['SHORT']} "
            f"PF20={result['primary_fixed_8h']['20']['profit_factor']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
