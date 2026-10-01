# -*- coding: utf-8 -*-
"""Research-only causal repair of the SIDEWAYS_LOWVOL upper-flow SHORT.

The historical upper-flow candidate had a useful full-sample result, but its
positive +1/+2 timing controls were stronger than the declared entry.  This
lab tests that observation as a new, explicit mechanism: a failed upper
auction is setup on a closed bar and the SHORT is exposed only after a
deterministic one-, two-, or three-bar *additional* delay while positive flow
fails to create price acceptance.  It is diagnostic only and cannot create a
candidate, bundle, or live pointer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    Hypothesis,
    _coarse_one,
    _exit_grid,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import save_report


REPORT_VERSION = "sideways_lowvol_upper_flow_delayed_lab_v1"
REGIME = "SIDEWAYS_LOWVOL"
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _hypotheses() -> list[Hypothesis]:
    out: list[Hypothesis] = []
    # The mechanism is pre-registered before seeing the results.  Thresholds
    # represent materially different confirmation strength, not a broad
    # optimizer grid.
    for delay in (1, 2, 3):
        for flow_floor in (0.00, 0.02):
            params = {
                "additional_delay_bars": float(delay),
                "flow_floor": float(flow_floor),
                "setup_close_location_max": 0.40,
                "confirmation_close_location_max": 0.50,
            }

            def signal_fn(frame: pd.DataFrame, *, d=delay, ff=flow_floor) -> pd.Series:
                table = frame.attrs["_contract_regime_table"]
                setup = (
                    table["regime_id"].eq(REGIME)
                    & (frame["high"] > frame["high48_prev"])
                    & (frame["close"] < frame["high48_prev"])
                    & (frame["close_location"] <= 0.40)
                    & (frame["z48"] >= 0.50)
                    & (frame["flow_delta"] >= 0.0)
                )
                # Carry the actual failed-auction level forward.  This keeps
                # the delayed confirmation causal instead of comparing to a
                # newly recomputed range after the setup candle.
                setup_level = frame["high48_prev"].where(setup).shift(d)
                return (
                    setup.shift(d).fillna(False)
                    & setup_level.notna()
                    & (frame["close"] < setup_level)
                    & (frame["close_location"] <= 0.50)
                    & (frame["flow_delta"] >= ff)
                    & (frame["close"] <= frame["close"].shift(1))
                )

            out.append(Hypothesis(
                f"upper_flow_delayed_rejection_d{delay}_f{int(flow_floor * 100):02d}",
                "SHORT",
                REGIME,
                "Failed upper auction with persistent positive flow, then a causal delayed rejection after the declared latency.",
                params,
                signal_fn,
            ))
    return out


def run_lab(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    scope_days: int = 730,
    data_dir: str = "data/historical",
    micro_dir: str = "data/microstructure",
    context_dir: str = "data/futures_context",
) -> dict:
    frames = _load_frames(symbols, data_dir, micro_dir, context_dir, allow_derived_oi=False)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    hypotheses = _hypotheses()
    results: list[dict] = []
    for hypothesis in hypotheses:
        for exit_spec in _exit_grid():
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
        "report": "SIDEWAYS_LOWVOL_UPPER_FLOW_DELAYED_LAB",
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
            for item in hypotheses
        ],
        "search_policy": {
            "selection": "diagnostic_only",
            "exit_grid": [item.to_dict() for item in _exit_grid()],
            "strict_threshold": "full net >= 5000 bps, PF >= 1.20, recent/holdout/stress positive, count >= 80",
            "strict_qualifying_count": len(strict),
            "no_promotion": True,
            "no_shadow": True,
        },
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_upper_flow_delayed_lab_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])} strict={report['search_policy']['strict_qualifying_count']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
