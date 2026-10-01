# -*- coding: utf-8 -*-
"""Contract-native SHORT mechanism screen on the wider OHLCV/OI universe.

The primary three-coin labs have full large-flow context, but the repository
also contains a wider set of 1h OHLCV and historical 5m OI archives.  This
research-only screen tests a small pre-registered set of price/positioning
mechanisms across that universe using the same closed-candle -> next-open
execution contract.  It intentionally does not require aggTrade or funding:
the absence of those inputs is explicit in the profile, not silently filled.
Results are evidence only and cannot create a strategy candidate or shadow
bundle.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "AVAX", "BNB", "DOGE", "DOT", "LINK", "LTC", "XRP")
SCOPE_DAYS = 730
HORIZONS = (12, 24, 48)
REGIMES = ("ALL_CONTEXT", "HIGH_VOL_TREND", "SIDEWAYS_LOWVOL", "TRANSITION")


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _load(symbol: str) -> pd.DataFrame:
    key = f"{symbol.upper()}USDT"
    hist = pd.read_parquet(Path("data/historical") / f"{key}_1h.parquet")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], unit="ms", utc=True)
    hist = hist.set_index("timestamp").sort_index()

    metrics = pd.read_parquet(
        Path("data/futures_context") / f"{key}_metrics_5m.parquet",
        columns=[
            "create_time",
            "sum_open_interest",
            "count_long_short_ratio",
            "sum_taker_long_short_vol_ratio",
        ],
    )
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], unit="ms", utc=True)
    metrics = metrics.set_index("create_time").sort_index().resample("1h").last()
    frame = hist.join(metrics, how="left")
    frame["open_interest"] = pd.to_numeric(frame["sum_open_interest"], errors="coerce")
    frame["oi_pct_6"] = frame["open_interest"].pct_change(6)
    frame["oi_pct_24"] = frame["open_interest"].pct_change(24)
    frame["crowd_ratio"] = pd.to_numeric(frame["count_long_short_ratio"], errors="coerce")
    frame["taker_ratio"] = pd.to_numeric(frame["sum_taker_long_short_vol_ratio"], errors="coerce")

    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr14"] = true_range.rolling(14, min_periods=14).mean()
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    frame["close_location"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0.0, 1.0).fillna(0.5)
    frame["range20_mean"] = frame["range"].rolling(20, min_periods=5).mean()
    frame["rvol20"] = _safe_div(frame["volume"], frame["volume"].rolling(20, min_periods=5).mean()).fillna(0.0)
    frame["ema12"] = frame["close"].ewm(span=12, adjust=False, min_periods=12).mean()
    frame["ema24"] = frame["close"].ewm(span=24, adjust=False, min_periods=24).mean()
    frame["ema96"] = frame["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    frame["ema24_slope"] = frame["ema24"].pct_change(6)
    frame["ret3"] = frame["close"].pct_change(3)
    frame["ret6"] = frame["close"].pct_change(6)
    frame["ret12"] = frame["close"].pct_change(12)
    frame["prior_low3"] = frame["low"].rolling(3, min_periods=3).min().shift(1)
    frame["prior_low6"] = frame["low"].rolling(6, min_periods=6).min().shift(1)
    frame["prior_low12"] = frame["low"].rolling(12, min_periods=12).min().shift(1)
    frame["prior_low24"] = frame["low"].rolling(24, min_periods=24).min().shift(1)
    frame["prior_high6"] = frame["high"].rolling(6, min_periods=6).max().shift(1)
    frame["prior_high12"] = frame["high"].rolling(12, min_periods=12).max().shift(1)
    frame["prior_high24"] = frame["high"].rolling(24, min_periods=24).max().shift(1)
    frame["atr_ratio"] = _safe_div(frame["range"], frame["range20_mean"].shift(1))
    frame["flow_negative"] = (frame["delta_ratio"] <= -0.02) | (frame["taker_ratio"] <= 0.98)
    frame["oi_not_rising"] = frame["oi_pct_6"].fillna(0.0) <= 0.02
    frame["downtrend"] = (frame["ema24"] < frame["ema96"]) & (frame["ema24_slope"] < 0.0)
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = "1h"
    frame.attrs["oi_source"] = "historical_metrics_5m_resampled"
    frame.attrs["_contract_regime_table"] = classify_regimes(frame, timeframe="1h")
    return frame


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    return end - pd.Timedelta(days=int(scope_days)), end


def _families() -> tuple[Hypothesis, ...]:
    def downside_break_acceptance(f: pd.DataFrame) -> pd.Series:
        return (f["close"] < f["prior_low24"]) & (f["close_location"] <= 0.45) & (f["ret3"] <= -0.001) & f["flow_negative"]

    def lowvol_downside_persistence(f: pd.DataFrame) -> pd.Series:
        compression = f["atr_ratio"] <= 1.05
        return compression & (f["ret6"] <= -0.004) & (f["close"] < f["prior_low6"]) & (f["close"] < f["ema24"]) & f["oi_not_rising"]

    def highvol_range_expansion(f: pd.DataFrame) -> pd.Series:
        return (f["atr_ratio"] >= 1.35) & (f["close"] < f["prior_low12"]) & (f["close_location"] <= 0.35) & (f["ret3"] <= -0.002)

    def lower_high_break(f: pd.DataFrame) -> pd.Series:
        lower_highs = (f["high"].shift(1) < f["high"].shift(2)) & (f["high"].shift(2) < f["high"].shift(3))
        return lower_highs & (f["close"] < f["prior_low6"]) & (f["ret3"] <= -0.001) & f["flow_negative"]

    def ema_retest_failure(f: pd.DataFrame) -> pd.Series:
        retest = (f["high"].shift(1) >= f["ema24"].shift(1)) & (f["close"].shift(1) <= f["ema24"].shift(1) * 1.01)
        reject = (f["close"] < f["low"].shift(1)) & (f["close"] < f["ema24"])
        return f["downtrend"] & retest & reject & f["flow_negative"] & f["oi_not_rising"]

    def bearish_engulf_after_rally(f: pd.DataFrame) -> pd.Series:
        rally = (f["ret3"].shift(1) >= 0.003) & (f["close"].shift(1) > f["ema24"].shift(1))
        engulf = (f["open"] >= f["close"].shift(1)) & (f["close"] < f["low"].shift(1))
        return rally & engulf & (f["close_location"] <= 0.35) & f["flow_negative"]

    def oi_build_breakdown(f: pd.DataFrame) -> pd.Series:
        return (f["oi_pct_6"] >= 0.005) & (f["ret6"] <= -0.004) & (f["close"] < f["prior_low6"]) & (f["close_location"] <= 0.45)

    def crowded_long_rollover(f: pd.DataFrame) -> pd.Series:
        return (f["crowd_ratio"] >= 1.05) & (f["taker_ratio"] <= 0.98) & (f["oi_pct_6"] <= 0.0) & (f["close"] < f["prior_low12"]) & (f["close_location"] <= 0.45)

    return (
        Hypothesis("downside_break_acceptance", "Close accepts below a 24h floor with negative short-term flow.", downside_break_acceptance),
        Hypothesis("lowvol_downside_persistence", "Compressed range resolves lower while price remains below EMA24.", lowvol_downside_persistence),
        Hypothesis("highvol_range_expansion", "High-volatility range expansion accepts below the local floor.", highvol_range_expansion),
        Hypothesis("lower_high_sequence_break", "Three lower highs resolve through the six-hour floor.", lower_high_break),
        Hypothesis("ema_retest_failure", "Downtrend EMA24 retest fails and closes through the prior low.", ema_retest_failure),
        Hypothesis("bearish_engulf_after_rally", "Counter-trend rally is engulfed by a weak-close bearish candle.", bearish_engulf_after_rally),
        Hypothesis("oi_build_breakdown", "Open interest builds into a downside floor break.", oi_build_breakdown),
        Hypothesis("crowded_long_rollover", "Crowded-long positioning rolls over at a downside acceptance.", crowded_long_rollover),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_wide_universe_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "oi"),
    )


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    """Drop repeated per-trade payloads from the wide discovery artifact.

    The contract evaluator still computes every trade and control.  The wide
    screen is a discovery index, however, so persisting 96 copies of every
    per-symbol ledger made the run needlessly memory-heavy.  Source ledgers
    remain available in the primary three-coin reports; this artifact keeps
    only the summaries, controls and lineage needed to select follow-up runs.
    """

    value = dict(result)
    value.pop("trades", None)
    per_symbol = value.get("per_symbol")
    if isinstance(per_symbol, dict):
        value["per_symbol"] = {
            symbol: {key: item for key, item in block.items() if key != "trades"}
            for symbol, block in per_symbol.items()
            if isinstance(block, dict)
        }
    return value


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, regimes: tuple[str, ...] = REGIMES) -> dict[str, Any]:
    frames = {symbol: _load(symbol) for symbol in SYMBOLS}
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source"), "features": "wide_ohlcv_oi_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    families = _families()
    for family in families:
        signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        for regime in regimes:
            for horizon in HORIZONS:
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_wide_universe_{family.name}_{regime.lower()}_h{horizon}",
                    candidate_id="SHORT_70K_WIDE_UNIVERSE_RESEARCH",
                    candidate_version="short_70k_wide_universe_v1",
                    sleeve="regime_short_research",
                    side="SHORT",
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=max(1, int(round(scope_days * 0.30))),
                    random_runs=max(10, int(random_runs)),
                )
                result = _compact_result(evaluate_experiment(frames, signals, spec))
                result["mechanism_research"] = {
                    "family": family.name,
                    "description": family.description,
                    "regime": regime,
                    "horizon_bars": horizon,
                    "selection": "pre_registered_wide_universe_contract_screen",
                    "scope_start": scope_start.isoformat(),
                    "scope_end": scope_end.isoformat(),
                    "target_net_return_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                    "context_limit": "OHLCV + historical OI only; no aggTrade/funding requirement",
                }
                results.append(result)
    ranked = sorted(results, key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)
    return {
        "schema_version": "short_70k_wide_universe_contract_search_v1",
        "report": "SHORT_70K_WIDE_UNIVERSE_CONTRACT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "regimes": list(regimes)},
        "families": [{"name": h.name, "description": h.description} for h in families],
        "results": results,
        "top_results": ranked[:24],
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--regimes", nargs="+", default=list(REGIMES))
    parser.add_argument("--save", default="analysis/reports/short_70k_wide_universe_contract_search_1h_730d_20260831.json")
    args = parser.parse_args()
    selected_regimes = tuple(str(item).upper() for item in args.regimes)
    invalid = [item for item in selected_regimes if item not in REGIMES]
    if invalid:
        parser.error(f"unsupported regime(s): {', '.join(invalid)}")
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), regimes=selected_regimes)
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in report["top_results"][:24]:
        full = result.get("pooled", {}).get("full", {})
        hold = result.get("pooled", {}).get("holdout", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("regime"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
