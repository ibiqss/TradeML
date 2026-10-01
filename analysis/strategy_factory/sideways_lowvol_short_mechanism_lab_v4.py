# -*- coding: utf-8 -*-
"""Research-only alternative SHORT mechanisms for SIDEWAYS_LOWVOL.

This lab is intentionally separate from ``relative_strength_fade_short``.
It tests two pre-declared causal stories:

* a failed upper auction that is rejected again after a short, explicit
  retest delay; and
* crowded futures positioning (funding/premium/basis) that rolls over at an
  upper failed auction.

The module only writes a research report.  It cannot create a candidate,
shadow bundle, active strategy or live configuration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    Hypothesis,
    _coarse_one,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import ExitSpec, save_report


REGIME = "SIDEWAYS_LOWVOL"
REPORT_VERSION = "sideways_lowvol_short_mechanism_lab_v4"
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _zscore(value: pd.Series, window: int) -> pd.Series:
    mean = value.rolling(window, min_periods=max(24, window // 2)).mean().shift(1)
    std = value.rolling(window, min_periods=max(24, window // 2)).std().shift(1)
    return (value - mean) / std.replace(0.0, np.nan)


def _attach_positioning(frame: pd.DataFrame, symbol: str) -> None:
    """Attach only closed-bar futures context, without changing the OHLCV frame."""

    root = Path("data/futures_context")
    index = frame.index

    def load(name: str, column: str, *, forward_fill: bool = True) -> pd.Series:
        path = root / f"{symbol.upper()}USDT_{name}.parquet"
        if not path.exists():
            return pd.Series(index=index, dtype=float)
        value = pd.read_parquet(path)
        value["timestamp"] = pd.to_datetime(value["timestamp"], utc=True)
        value = value.set_index("timestamp").sort_index()
        if column not in value.columns:
            return pd.Series(index=index, dtype=float)
        return value[column].reindex(index, method="ffill" if forward_fill else None)

    premium = load("premium_index_1h", "premium_index_close")
    funding = load("funding", "funding_rate")
    mark = load("mark_price_1h", "close")
    index_price = load("index_price_1h", "close")
    basis_bps = (mark / index_price.replace(0.0, np.nan) - 1.0) * 10000.0

    frame["positioning_premium_z96"] = _zscore(premium, 96)
    frame["positioning_premium_delta4_bps"] = premium.diff(4) * 10000.0
    frame["positioning_funding_z48"] = _zscore(funding * 10000.0, 48)
    frame["positioning_basis_z96"] = _zscore(basis_bps, 96)
    frame["positioning_basis_delta4_bps"] = basis_bps.diff(4)


def _failed_auction_retest(
    *, lookback: int, delay: int, z_floor: float
) -> Hypothesis:
    params = {
        "auction_lookback_bars": float(lookback),
        "retest_delay_bars": float(delay),
        "z_floor": float(z_floor),
        "setup_close_location_max": 0.45,
        "confirmation_close_location_max": 0.50,
    }

    def signal(frame: pd.DataFrame, *, lb=lookback, d=delay, z=z_floor) -> pd.Series:
        upper = frame["high"].rolling(lb, min_periods=lb).max().shift(1)
        setup = (
            (frame["high"] > upper)
            & (frame["close"] < upper)
            & (frame["close_location"] <= 0.45)
            & (frame["z48"] >= z)
            & (frame["flow_delta"] >= 0.0)
        )
        level = upper.where(setup).shift(d)
        return (
            setup.shift(d).fillna(False)
            & level.notna()
            & (frame["close"] < level)
            & (frame["close"] <= frame["close"].shift(1))
            & (frame["close_location"] <= 0.50)
            & (frame["flow_delta"] >= 0.0)
        )

    return Hypothesis(
        f"failed_upper_retest_l{lookback}_d{delay}_z{int(z_floor * 100):02d}",
        "SHORT",
        REGIME,
        "An upper failed auction is rejected again after a causal retest while buy-flow fails to achieve acceptance.",
        params,
        signal,
    )


def _positioning_hypothesis(*, family: str, threshold: float) -> Hypothesis:
    params = {"positioning_z_threshold": float(threshold), "flow_min": 0.0}

    def signal(frame: pd.DataFrame, *, f=family, t=threshold) -> pd.Series:
        failed = (
            (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["close_location"] <= 0.45)
        )
        if f == "funding_crowding_upper_failure_short":
            return failed & (frame["positioning_funding_z48"] >= t) & (frame["flow_delta"] >= 0.0)
        if f == "premium_overheat_upper_failure_short":
            return failed & (frame["positioning_premium_z96"] >= t) & (frame["positioning_premium_delta4_bps"] <= 0.0) & (frame["funding_rate"] >= 0.0)
        return failed & (frame["positioning_basis_z96"] >= t) & (frame["positioning_basis_delta4_bps"] < 0.0)

    descriptions = {
        "funding_crowding_upper_failure_short": "Positive funding crowding is rejected at the upper balance boundary.",
        "premium_overheat_upper_failure_short": "Perpetual premium is historically overheated and rolls over at an upper auction failure.",
        "basis_rollover_upper_failure_short": "Mark/index basis is stretched and rolls over at an upper auction failure.",
    }
    return Hypothesis(family, "SHORT", REGIME, descriptions[family], params, signal)


def _hypotheses() -> list[Hypothesis]:
    hypotheses = [
        _failed_auction_retest(lookback=lookback, delay=2, z_floor=z_floor)
        for lookback in (20, 24, 48)
        for z_floor in (0.25, 0.75)
    ]
    hypotheses.extend(
        _positioning_hypothesis(family=family, threshold=threshold)
        for family, thresholds in (
            ("funding_crowding_upper_failure_short", (0.5, 1.0)),
            ("premium_overheat_upper_failure_short", (0.75, 1.25)),
            ("basis_rollover_upper_failure_short", (0.75, 1.25)),
        )
        for threshold in thresholds
    )
    return hypotheses


EXIT_GRID = (
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("protected_2atr_1r_24", 24, stop_atr_mult=2.0, target_rr=1.0),
)


def run_lab(*, symbols: tuple[str, ...] = DEFAULT_SYMBOLS, scope_days: int = 730) -> dict:
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=False)
    for symbol, frame in frames.items():
        _attach_positioning(frame, symbol)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    results: list[dict] = []
    for hypothesis in _hypotheses():
        for exit_spec in EXIT_GRID:
            row = _coarse_one(
                hypothesis,
                exit_spec,
                frames,
                scope_start,
                holdout_days=max(1, int(round(scope_days * 0.30))),
            )
            row.pop("trades", None)
            results.append(row)

    strict = [
        row for row in results
        if int(row.get("full", {}).get("trade_count", 0) or 0) >= 80
        and float(row.get("full", {}).get("net_return_bps", -1e18) or -1e18) >= 5000.0
        and float(row.get("full", {}).get("pf", 0.0) or 0.0) >= 1.20
        and float(row.get("recent_120d", {}).get("net_return_bps", -1e18) or -1e18) > 0.0
        and float(row.get("holdout", {}).get("net_return_bps", -1e18) or -1e18) > 0.0
        and float(row.get("stress_30bps", {}).get("net_return_bps", -1e18) or -1e18) > 0.0
    ]
    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_SHORT_MECHANISM_LAB_V4",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": REGIME,
        },
        "mechanisms": [
            {"family": item.family, "mechanism": item.mechanism, "params": item.params}
            for item in _hypotheses()
        ],
        "search_policy": {
            "selection": "diagnostic_only",
            "exit_grid": [item.to_dict() for item in EXIT_GRID],
            "strict_threshold": "full net >= 5000 bps, PF >= 1.20, recent/holdout/stress positive, count >= 80",
            "strict_qualifying_count": len(strict),
            "no_promotion": True,
            "no_shadow": True,
        },
        "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols},
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_mechanism_lab_v4_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(symbols=tuple(str(item).upper() for item in args.symbols), scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])} strict={report['search_policy']['strict_qualifying_count']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
