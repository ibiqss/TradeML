# -*- coding: utf-8 -*-
"""Frozen 1h edge-life diagnostic for accepted sell-flow breakdowns.

The event is copied exactly from the discovery catalog and is evaluated only
as a SIDEWAYS_SHOCK regime slice.  This is a falsification/diagnostic run; it
does not create candidates, shadow bundles, registry entries or orders.
"""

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

from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.perp_pressure_edge_life_lab import (  # noqa: E402
    BARRIER_ATR,
    COST_BANDS_BPS,
    EDGE_HORIZONS,
    INDEPENDENCE_BARS,
    RANDOM_RUNS,
    _barrier_outcome,
    _barrier_surface,
    _directional_path,
    _edge_life,
    _independent_events,
    _json_safe,
    _position,
)
from analysis.strategy_factory.regime_mechanism_search import _hypotheses, _load_frames  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "sell_acceptance_breakdown_sideways_shock_1h_730d_v1.json"
SYMBOLS = ("BTC", "ETH", "SOL")
FAMILY = "sell_acceptance_breakdown_short"
REGIME = "SIDEWAYS_SHOCK"
SCOPE_DAYS = 730
SIDE = "SHORT"


def _hash(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_common() -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames = _load_frames(
        SYMBOLS,
        ROOT / "data" / "historical",
        ROOT / "data" / "microstructure",
        ROOT / "data" / "futures_context",
        allow_derived_oi=False,
    )
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        regime = frame.attrs["_contract_regime_table"].copy()
        regime.loc[regime.index < start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = regime
    return frames, start, end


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


def _short_series(frame: pd.DataFrame, signal: pd.Series) -> pd.Series:
    events = event_index(frame, signal, max(EDGE_HORIZONS))
    return pd.Series(SIDE, index=events, dtype=object)


def _generic_short(frame: pd.DataFrame) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce")
    open_price = pd.to_numeric(frame["open"], errors="coerce")
    range_size = pd.to_numeric(frame["range"], errors="coerce").replace(0.0, np.nan)
    body = (close - open_price).abs() / range_size
    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    slope = ema50.pct_change(12)
    distance = (pd.to_numeric(frame["low20_prev"], errors="coerce") - close) / pd.to_numeric(frame["atr14"], errors="coerce").replace(0.0, np.nan)
    return (
        (close < frame["low20_prev"])
        & (frame["close_location"] <= 0.40)
        & (body >= 0.50)
        & (frame["rvol20"] >= 1.10)
        & (slope <= 0.0)
        & distance.between(0.0, 1.50)
    ).fillna(False).astype(bool)


def _overlap(frame: pd.DataFrame, frozen: pd.Series) -> dict[str, Any]:
    generic = _generic_short(frame)
    frozen_events = set(_short_series(frame, frozen).index)
    generic_events = set(event_index(frame, generic, max(EDGE_HORIZONS)))
    common = frozen_events.intersection(generic_events)
    share = len(common) / len(frozen_events) if frozen_events else None
    return {
        "frozen_events": len(frozen_events),
        "generic_events": len(generic_events),
        "overlap_events": len(common),
        "frozen_share_in_generic": share,
        "interpretation": "SAME_GENERIC_SHORT_CONTINUATION_LINEAGE" if share is not None and share >= 0.90 else "INCREMENTAL_OR_PARTIAL_LINEAGE",
    }


def _pool_edge(frames: dict[str, pd.DataFrame], events: dict[str, pd.Series]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            for timestamp, side in events[symbol].items():
                item = _directional_path(frame, timestamp, side, horizon)
                if item is not None:
                    rows.append(item)
        gross = np.asarray([row["gross_forward_bps"] for row in rows], dtype=float)
        mfe = np.asarray([row["mfe_bps"] for row in rows], dtype=float)
        mae = np.asarray([row["mae_bps"] for row in rows], dtype=float)
        output[str(horizon)] = {
            "trades": len(rows),
            "gross_mean_bps": float(gross.mean()) if len(gross) else None,
            "mfe_mean_bps": float(mfe.mean()) if len(mfe) else None,
            "mae_mean_bps": float(mae.mean()) if len(mae) else None,
            "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
            **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([])) for cost in COST_BANDS_BPS},
        }
    return output


def _pool_barrier(frames: dict[str, pd.DataFrame], events: dict[str, pd.Series], target: float = 1.0, stop: float = 1.0, time_bar: int = 16) -> dict[str, Any]:
    outcomes: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        outcomes.extend(_barrier_outcome(frame, timestamp, SIDE, target, stop, time_bar) for timestamp in events[symbol].index)
    gross = np.asarray([row["gross_pnl_bps"] for row in outcomes if row["gross_pnl_bps"] is not None], dtype=float)
    return {
        "target_atr": target,
        "stop_atr": stop,
        "time_bars": time_bar,
        "trades": len(gross),
        "outcomes": pd.Series([row["outcome"] for row in outcomes]).value_counts().to_dict(),
        **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([])) for cost in COST_BANDS_BPS},
    }


def _fast_controls(frame: pd.DataFrame, independent: pd.Series) -> dict[str, Any]:
    signal = pd.Series(False, index=frame.index, dtype=bool)
    signal.loc[independent.index] = True
    config = EventStudyConfig(
        horizon=8,
        side=SIDE,
        cost_model="fixed20",
        fixed_cost_bps=20.0,
        random_runs=RANDOM_RUNS,
        random_seed=20260825,
        shift_bars=(-4, -2, -1, 1, 2, 4),
    )
    events = event_index(frame, signal, config.horizon)
    real = summarize_pnl(pnl_for_events(frame, events, config))
    shifted = shifted_controls(frame, signal, config)
    random = random_controls(frame, signal, config)
    real_total = real.get("total_pnl_bps")
    shifted_competitors = [
        shift for shift, summary in shifted.items()
        if real_total is not None and summary.get("total_pnl_bps") is not None and summary["total_pnl_bps"] >= real_total
    ]
    random_p90 = (random.get("total_pnl_bps") or {}).get("p90")
    return {
        "real": real,
        "shifted": shifted,
        "shifted_competitors": shifted_competitors,
        "random": random,
        "random_total_p90_bps": random_p90,
        "real_beats_random_p90": bool(real_total is not None and random_p90 is not None and real_total > random_p90),
    }


def _ledger(symbol: str, frame: pd.DataFrame, raw: pd.Series, independent: pd.Series) -> list[dict[str, Any]]:
    independent_set = set(independent.index)
    rows: list[dict[str, Any]] = []
    for timestamp in raw.index:
        position = _position(frame, timestamp)
        entry_pos = position + 1
        if entry_pos >= len(frame):
            continue
        rows.append({
            "symbol": symbol,
            "family": FAMILY,
            "regime": REGIME,
            "side": SIDE,
            "decision_timestamp": timestamp,
            "entry_timestamp": frame.index[entry_pos],
            "entry_price": float(frame["open"].iloc[entry_pos]),
            "independent_48h_event": timestamp in independent_set,
            "close": float(frame["close"].iloc[position]),
            "low20_prev": float(frame["low20_prev"].iloc[position]),
            "large_sell_quote_50k": float(frame["agg_large_sell_quote_50k"].iloc[position]),
            "large_sell_p95_240": float(frame["large_sell_p95_240"].iloc[position]),
            "range_expansion": float((frame["range"] / frame["range20_mean"]).iloc[position]),
            "taker_buy_ratio": float(frame["taker_buy_ratio"].iloc[position]),
            "close_location": float(frame["close_location"].iloc[position]),
            "atr14": float(frame["atr14"].iloc[position]),
            "definition_version": "sell_acceptance_breakdown_sideways_shock_1h_730d_v1",
        })
    return rows


def run() -> tuple[dict[str, Any], pd.DataFrame]:
    frames, start, end = _load_common()
    hypothesis = _hypothesis()
    raw_events: dict[str, pd.Series] = {}
    independent_events: dict[str, pd.Series] = {}
    assets: dict[str, Any] = {}
    ledger: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        signal = _signal(frame, hypothesis, start)
        raw = _short_series(frame, signal)
        independent = _independent_events(frame, raw)
        raw_events[symbol] = raw
        independent_events[symbol] = independent
        ledger.extend(_ledger(symbol, frame, raw, independent))
        assets[symbol] = {
            "raw_events": int(len(raw)),
            "independent_events": int(len(independent)),
            "edge_life": _edge_life(frame, independent),
            "triple_barrier_primary": _barrier_surface(frame, independent).get("u1_l1_t16"),
            "controls": _fast_controls(frame, independent),
            "overlap_with_generic_short": _overlap(frame, signal, ),
            "oi_source": frame.attrs.get("oi_source", "unknown"),
        }
    pooled = _pool_edge(frames, independent_events)
    primary = _pool_barrier(frames, independent_events)
    overlap_counts = [asset["overlap_with_generic_short"] for asset in assets.values()]
    frozen_events = sum(item["frozen_events"] for item in overlap_counts)
    overlap_events = sum(item["overlap_events"] for item in overlap_counts)
    overlap = {
        "frozen_events": frozen_events,
        "overlap_events": overlap_events,
        "frozen_share_in_generic": overlap_events / frozen_events if frozen_events else None,
        "interpretation": "SAME_GENERIC_SHORT_CONTINUATION_LINEAGE" if frozen_events and overlap_events / frozen_events >= 0.90 else "INCREMENTAL_OR_PARTIAL_LINEAGE",
    }
    shift_fail = []
    random_fail = []
    for symbol, asset in assets.items():
        real = asset["controls"]["real"].get("total_pnl_bps")
        shifted = asset["controls"].get("shifted", {})
        if any((item.get("total_pnl_bps") or -np.inf) >= (real if real is not None else -np.inf) for item in shifted.values()):
            shift_fail.append(symbol)
        random_p90 = asset["controls"].get("random_total_p90_bps")
        if real is None or random_p90 is None or real <= random_p90:
            random_fail.append(symbol)
    if shift_fail:
        status = "KILL_SHIFTED_TIMING_CONTROL"
    elif overlap["interpretation"] == "SAME_GENERIC_SHORT_CONTINUATION_LINEAGE":
        status = "RESEARCH_MORE_SAME_GENERIC_LINEAGE"
    elif random_fail or (primary["cost_30bps"].get("total_pnl_bps") or 0.0) <= 0.0:
        status = "RESEARCH_MORE_COST_OR_RANDOM_CONTROL"
    else:
        status = "DIAGNOSTIC_PASS_NO_PROMOTION"
    report = {
        "schema_version": "sell_acceptance_breakdown_edge_life_lab_v1",
        "report": "SELL_ACCEPTANCE_BREAKDOWN_SIDEWAYS_SHOCK_EDGE_LIFE",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": {"path": str(PROTOCOL_PATH.relative_to(ROOT)), "sha256": _hash(PROTOCOL_PATH), "family": FAMILY, "regime": REGIME, "hypothesis_id": hypothesis.hypothesis_id, "params": hypothesis.params},
        "scope": {"symbols": list(SYMBOLS), "timeframe": "1h", "scope_days": SCOPE_DAYS, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "entry": "next 1h open", "independence_bars": INDEPENDENCE_BARS},
        "lineage": {symbol: {"oi_source": frame.attrs.get("oi_source", "unknown")} for symbol, frame in frames.items()},
        "coverage": {"raw_events": sum(len(item) for item in raw_events.values()), "independent_events": sum(len(item) for item in independent_events.values()), "by_symbol": {symbol: {"raw": len(raw_events[symbol]), "independent": len(independent_events[symbol])} for symbol in SYMBOLS}},
        "per_symbol": assets,
        "edge_life": pooled,
        "triple_barrier_primary": primary,
        "overlap_with_generic_short": overlap,
        "gate_summary": {"shifted_failure_symbols": shift_fail, "random_failure_symbols": random_fail, "primary_30bps_positive": (primary["cost_30bps"].get("total_pnl_bps") or 0.0) > 0.0, "no_promotion": True},
        "diagnostic_status": status,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
        "post_result_policy": "No threshold, regime, delay or exit mutation is allowed from this report; a changed mechanism requires a new protocol.",
    }
    return report, pd.DataFrame(ledger)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/sell_acceptance_breakdown_sideways_shock_1h_730d_v1.json")
    parser.add_argument("--ledger", default="analysis/reports/sell_acceptance_breakdown_sideways_shock_1h_730d_v1_event_ledger.parquet")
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
