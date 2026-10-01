# -*- coding: utf-8 -*-
"""Research-only LONG state-pair mechanism screen.

This is an independent, long-only mechanism search.  It is intentionally
separate from the frozen 69k LONG core: no core signal is modified and no
trade is promoted.  Each pair uses per-symbol tertile thresholds fitted on
the first 60 percent of the 730-day window, then trades the selected cell with
one fixed next-open/48-hour contract.  The final 20 percent is an unseen
lockbox; shifted, random, walk-forward and bootstrap diagnostics are emitted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.alpha_features import build_cross_asset_frames  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_state_pair_mechanism_screen_730d_20260830.json"
SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
LATENCY = 0
FEE_AND_SLIP_BPS = 20.0
STRESS_EXTRA_BPS = 20.0
MIN_TRAIN_EVENTS = 20
RANDOM_RUNS = 150
SEED = 20260830

FEATURES = {
    "range_position": ("range_position_20", "structure"),
    "price_vs_ema200": ("price_vs_ema_200_pct", "structure"),
    "ema200_slope": ("ema_200_slope_12_pct", "structure"),
    "volatility_change": ("volatility_change", "volatility"),
    "atr_percentile": ("atr_pct_rank_200", "volatility"),
    "impulse_signed_atr": ("impulse_signed_atr", "candle"),
    "close_location_signed": ("close_location_signed", "candle"),
    "body_to_range": ("body_to_range", "candle"),
    "relative_volume": ("rvol_20", "participation"),
    "volume_percentile": ("volume_percentile_96", "participation"),
    "delta_flow": ("agg_delta_ratio", "flow"),
    "oi_change": ("oi_change_sum_open_interest", "positioning"),
    "relative_strength": ("relative_strength_24", "cross_asset"),
    "relative_strength_z": ("relative_strength_z_96", "cross_asset"),
    "cross_sectional_rank": ("cross_sectional_rank_24", "cross_asset"),
}

# Cells are pre-registered from the previous causal state map.  They are not
# selected by looking at this screen's lockbox.
CELLS = (
    ("range_position", 2, "impulse_signed_atr", 3),
    ("range_position", 2, "close_location_signed", 3),
    ("range_position", 2, "cross_sectional_rank", 2),
    ("range_position", 2, "delta_flow", 3),
    ("range_position", 2, "body_to_range", 3),
    ("volatility_change", 2, "volume_percentile", 3),
    ("ema200_slope", 2, "volume_percentile", 3),
    ("price_vs_ema200", 2, "volume_percentile", 3),
    ("atr_percentile", 2, "volume_percentile", 3),
    ("close_location_signed", 1, "price_vs_ema200", 2),
)


@dataclass(frozen=True)
class Trade:
    symbol: str
    signal_time: str
    signal_index: int
    entry_index: int
    exit_index: int
    net_return_bps: float

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _quantile_edges(values: np.ndarray) -> np.ndarray:
    values = values[np.isfinite(values)]
    return np.unique(np.nanquantile(values, [1.0 / 3.0, 2.0 / 3.0])) if len(values) else np.asarray([])


def _bucket(value: float, edges: np.ndarray) -> int | None:
    if not math.isfinite(float(value)) or len(edges) != 2:
        return None
    return int(np.digitize([float(value)], edges, right=True)[0]) + 1


def _mask_for_cell(frame: pd.DataFrame, bounds: dict[str, np.ndarray], cell: tuple[str, int, str, int]) -> np.ndarray:
    left, left_bucket, right, right_bucket = cell
    left_col = FEATURES[left][0]
    right_col = FEATURES[right][0]
    a = pd.to_numeric(frame[left_col], errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(frame[right_col], errors="coerce").to_numpy(dtype=float)
    ba = np.asarray([_bucket(x, bounds[left]) for x in a], dtype=object)
    bb = np.asarray([_bucket(x, bounds[right]) for x in b], dtype=object)
    return ((ba == left_bucket) & (bb == right_bucket)).astype(bool)


def _trades_for_mask(frame: pd.DataFrame, mask: np.ndarray, *, symbol: str, start: pd.Timestamp, end: pd.Timestamp, horizon: int = HORIZON, latency: int = LATENCY) -> list[Trade]:
    times = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    eligible = np.flatnonzero(mask & (times >= start) & (times <= end))
    output: list[Trade] = []
    last_exit = -1
    for signal_index in eligible:
        signal_index = int(signal_index)
        entry_index = signal_index + 1 + int(latency)
        exit_index = entry_index + int(horizon) - 1
        if signal_index <= last_exit or exit_index >= len(frame):
            continue
        entry = opens[entry_index]
        exit_price = closes[exit_index]
        if not (math.isfinite(entry) and entry > 0.0 and math.isfinite(exit_price)):
            continue
        gross = (exit_price / entry - 1.0) * 10000.0
        output.append(Trade(symbol, times[signal_index].isoformat(), signal_index, entry_index, exit_index, float(gross - FEE_AND_SLIP_BPS)))
        last_exit = exit_index
    return output


def _summary(trades: list[Trade], *, extra_cost: float = 0.0) -> dict[str, Any]:
    values = np.asarray([trade.net_return_bps - extra_cost for trade in trades], dtype=float)
    if not len(values):
        return {"trade_count": 0, "net_return_bps": 0.0, "profit_factor": None, "max_drawdown_bps": 0.0}
    pos = values[values > 0.0]
    neg = values[values < 0.0]
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(values.sum()),
        "gross_winner_bps": float(pos.sum()),
        "gross_loser_bps": float(neg.sum()),
        "profit_factor": float(pos.sum() / abs(neg.sum())) if len(neg) else None,
        "max_drawdown_bps": float(np.max(peaks - np.r_[0.0, equity])),
        "worst_loss_bps": float(values.min()),
        "mean_return_bps": float(values.mean()),
    }


def _split_summary(trades: list[Trade], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    span = end - start
    d1 = start + span * 0.60
    d2 = start + span * 0.80
    recent = end - pd.Timedelta(days=120)
    by_time = lambda lo, hi: [trade for trade in trades if (lo is None or _ts(trade.signal_time) >= lo) and (hi is None or _ts(trade.signal_time) < hi)]
    return {
        "full": _summary(trades),
        "train": _summary(by_time(start, d1)),
        "tune": _summary(by_time(d1, d2)),
        "lockbox": _summary(by_time(d2, None)),
        "recent_120d": _summary(by_time(recent, None)),
    }


def _walk_forward(trades: list[Trade], windows: int = 6) -> dict[str, Any]:
    chunks = np.array_split(np.asarray(sorted(trades, key=lambda x: x.signal_time), dtype=object), windows)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {"windows": len(nets), "window_nets_bps": nets, "positive_windows": int(sum(value > 0.0 for value in nets)), "status": "PASS" if len(nets) == windows and sum(value > 0.0 for value in nets) >= 5 else "FAIL"}


def _bootstrap(trades: list[Trade], runs: int = RANDOM_RUNS) -> dict[str, Any]:
    values = np.asarray([trade.net_return_bps for trade in trades], dtype=float)
    if len(values) < 30:
        return {"status": "INSUFFICIENT", "runs": int(runs), "p05_final_bps": None}
    rng = np.random.default_rng(SEED)
    finals = np.empty(runs, dtype=float)
    for i in range(runs):
        finals[i] = float(rng.choice(values, size=len(values), replace=True).sum())
    return {"status": "PASS" if float(np.quantile(finals, 0.05)) > 0.0 else "FAIL", "runs": int(runs), "p05_final_bps": float(np.quantile(finals, 0.05)), "p50_final_bps": float(np.quantile(finals, 0.50)), "p95_final_bps": float(np.quantile(finals, 0.95))}


def _shift_controls(frames: dict[str, pd.DataFrame], cell: tuple[str, int, str, int], bounds: dict[str, dict[str, np.ndarray]], start: pd.Timestamp, end: pd.Timestamp, real: list[Trade]) -> dict[str, Any]:
    values: dict[str, dict[str, Any]] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        all_trades: list[Trade] = []
        for symbol, frame in frames.items():
            mask = _mask_for_cell(frame, bounds[symbol], cell)
            shifted = np.roll(mask, int(shift))
            if shift > 0:
                shifted[:shift] = False
            else:
                shifted[shift:] = False
            all_trades.extend(_trades_for_mask(frame, shifted, symbol=symbol, start=start, end=end))
        values[str(shift)] = _summary(sorted(all_trades, key=lambda x: x.signal_time))
    return {"real": _summary(real), "shifted": values, "status": "PASS" if all(float(_summary(real)["net_return_bps"]) > float(row["net_return_bps"]) for row in values.values()) else "FAIL"}


def _random_control(real: list[Trade], frames: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    counts = {symbol: sum(trade.symbol == symbol for trade in real) for symbol in SYMBOLS}
    rng = np.random.default_rng(SEED + 11)
    samples: list[float] = []
    # Work directly on next-open/48-bar returns.  The random control is a
    # timing diagnostic; repeatedly invoking the event-by-event non-overlap
    # loop over the full archive made this screen needlessly slow.
    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for symbol, frame in frames.items():
        times = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
        closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        valid = np.flatnonzero((times >= start) & (times <= end) & (np.arange(len(frame)) + HORIZON < len(frame)))
        prepared[symbol] = (valid, opens, closes)
    for _ in range(RANDOM_RUNS):
        total = 0.0
        for symbol, count in counts.items():
            valid, opens, closes = prepared[symbol]
            if count <= 0 or len(valid) < count:
                continue
            chosen = rng.choice(valid, size=count, replace=False)
            entry = opens[chosen + 1]
            exit_price = closes[chosen + HORIZON]
            good = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
            total += float(np.sum((exit_price[good] / entry[good] - 1.0) * 10000.0 - FEE_AND_SLIP_BPS))
        samples.append(total)
    real_total = float(_summary(real)["net_return_bps"])
    p90 = float(np.quantile(samples, 0.90)) if samples else None
    return {"runs": RANDOM_RUNS, "real_net_bps": real_total, "random_p50_bps": float(np.quantile(samples, 0.50)) if samples else None, "random_p90_bps": p90, "random_p95_bps": float(np.quantile(samples, 0.95)) if samples else None, "status": "PASS" if p90 is not None and real_total > p90 else "FAIL"}


def run(*, save_path: Path = SAVE_DEFAULT, lookback_days: int = 730) -> dict[str, Any]:
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    end = min(pd.Timestamp(frame.index.max()).tz_localize("UTC") if pd.Timestamp(frame.index.max()).tzinfo is None else pd.Timestamp(frame.index.max()).tz_convert("UTC") for frame in frames.values())
    start = end - pd.Timedelta(days=int(lookback_days))
    # The screen is explicitly scoped to the requested lookback, rather than
    # repeatedly walking the entire historical archive.
    trimmed: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        times = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
        trimmed[symbol] = frame.loc[(times >= start) & (times <= end)].copy()
    frames = trimmed
    span = end - start
    tune_start = start + span * 0.60
    bounds: dict[str, dict[str, np.ndarray]] = {symbol: {} for symbol in SYMBOLS}
    for symbol, frame in frames.items():
        times = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
        train = frame.loc[(times >= start) & (times < tune_start)]
        for feature, (column, _) in FEATURES.items():
            bounds[symbol][feature] = _quantile_edges(pd.to_numeric(train[column], errors="coerce").to_numpy(dtype=float))
    results: list[dict[str, Any]] = []
    for cell in CELLS:
        trades: list[Trade] = []
        per_symbol: dict[str, Any] = {}
        for symbol, frame in frames.items():
            mask = _mask_for_cell(frame, bounds[symbol], cell)
            rows = _trades_for_mask(frame, mask, symbol=symbol, start=start, end=end)
            trades.extend(rows)
            per_symbol[symbol] = _summary(rows)
        trades.sort(key=lambda x: x.signal_time)
        train_count = sum(_ts(trade.signal_time) < tune_start for trade in trades)
        if train_count < MIN_TRAIN_EVENTS:
            continue
        summary = _split_summary(trades, start, end)
        stress = _summary(trades, extra_cost=STRESS_EXTRA_BPS)
        controls = _shift_controls(frames, cell, bounds, start, end, trades)
        random = _random_control(trades, frames, start, end)
        results.append({
            "name": f"{cell[0]}_q{cell[1]}_{cell[2]}_q{cell[3]}",
            "cell": {"left": cell[0], "left_bucket": cell[1], "right": cell[2], "right_bucket": cell[3]},
            "side": "LONG",
            "trades": [trade.as_dict() for trade in trades],
            "summary": summary,
            "stress": stress,
            "per_symbol": per_symbol,
            "controls": controls,
            "random_control": random,
            "walk_forward": _walk_forward(trades),
            "monte_carlo": _bootstrap(trades),
        })
    results.sort(key=lambda row: (row["summary"]["train"]["net_return_bps"] + row["summary"]["tune"]["net_return_bps"], row["summary"]["lockbox"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_state_pair_mechanism_screen_v1",
        "report": "LONG_STATE_PAIR_MECHANISM_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "scope": {"timeframe": "1h", "lookback_days": int(lookback_days), "start": start.isoformat(), "end": end.isoformat(), "train": 0.60, "tune": 0.20, "lockbox": 0.20},
        "execution_contract": {"signal": "closed 1h candle", "entry": "next 1h open", "latency_bars": LATENCY, "horizon_bars": HORIZON, "fee_and_slippage_bps": FEE_AND_SLIP_BPS, "stress_extra_bps": STRESS_EXTRA_BPS, "non_overlap_per_symbol": True, "raw_alpha_is_unlevered": True},
        "feature_policy": "pre-registered portable state cells; per-symbol tertiles fit on train only",
        "features": list(FEATURES),
        "cells_tested": len(results),
        "results": results,
        "decision": {"status": "RESEARCH_MORE", "rule": "No independent LONG cell is promotable without full validation, stability and core-overlap audit.", "core_69k_untouched": True, "only_long": True, "no_candidate_or_live_write": True},
        "thresholds": {symbol: {feature: edges.tolist() for feature, edges in values.items()} for symbol, values in bounds.items()},
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookback-days", type=int, default=730)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(save_path=Path(args.save), lookback_days=max(180, int(args.lookback_days)))
    print("LONG-only state pair screen", "cells", report["cells_tested"])
    for row in report["results"]:
        s = row["summary"]
        print(row["name"], "n", s["full"]["trade_count"], "full", round(s["full"]["net_return_bps"], 2), "train+tune", round(s["train"]["net_return_bps"] + s["tune"]["net_return_bps"], 2), "lock", round(s["lockbox"]["net_return_bps"], 2), "stress", round(row["stress"]["net_return_bps"], 2), "wf", row["walk_forward"]["status"], "mc", row["monte_carlo"]["status"])
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
