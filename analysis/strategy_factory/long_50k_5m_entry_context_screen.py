# -*- coding: utf-8 -*-
"""Research-only 5m confirmation screen for the frozen LONG core.

The 69k LONG alpha, its signal mask, N+5 entry, 48-bar maturity and loss
window overlay remain fixed.  This module only asks whether information that
arrives during the five 1h signal-to-entry hours can improve *entry quality*.
It is intentionally LONG-only and never writes a strategy, candidate, bundle
or live configuration.

All features are computed from candles/context at or before the existing
entry candle.  A policy is therefore an entry filter, not a new signal
generator.  The report keeps the core and filtered ledgers separate and
shows skipped winners/losers so a small PF increase cannot hide lost alpha.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.alpha_features import load_alpha_frame  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    apply_window,
)
from analysis.strategy_factory.long_50k_entry_context_screen import OVERLAY  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_5m_entry_context_screen_730d_20260830.json"
SYMBOLS = ("BTC", "ETH", "SOL")


def _key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["symbol"]), int(row["signal_index"])


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _column(frame: pd.DataFrame, *names: str) -> np.ndarray:
    for name in names:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    return np.full(len(frame), np.nan, dtype=float)


def _event_features(
    row: dict[str, Any],
    frame: pd.DataFrame,
    btc_frame: pd.DataFrame | None,
) -> dict[str, Any] | None:
    """Return only closed 5m information before the existing N+5 open."""

    signal_time = _ts(row["signal_time"])
    entry_time = _ts(row["entry_time"])
    # ``load_alpha_frame`` normalizes indices to UTC-naive timestamps while
    # event rows retain explicit UTC.  Compare like with like, but keep the
    # explicit UTC values in the emitted feature record.
    signal_cmp = signal_time.tz_localize(None)
    entry_cmp = entry_time.tz_localize(None)
    # The 5m index is candle-open time.  ``< entry_time`` excludes every bar
    # that would still be open when the original 1h entry order is submitted.
    path = frame.loc[(frame.index >= signal_cmp) & (frame.index < entry_cmp)]
    if len(path) < 24:
        return None
    high = _column(path, "high")
    low = _column(path, "low")
    close = _column(path, "close")
    volume = _column(path, "volume")
    flow = _column(path, "agg_delta_ratio", "delta_ratio")
    oi = _column(path, "sum_open_interest", "open_interest", "open_interest_value")
    valid = np.isfinite(close) & (close > 0.0)
    if int(valid.sum()) < 24:
        return None
    high = np.where(np.isfinite(high), high, close)
    low = np.where(np.isfinite(low), low, close)
    volume = np.where(np.isfinite(volume) & (volume > 0.0), volume, 1.0)
    typical = (high + low + close) / 3.0
    vwap = float(np.sum(typical * volume) / np.sum(volume))
    last_close = float(close[-1])
    first_close = float(close[0])
    if not math.isfinite(vwap) or vwap <= 0.0 or first_close <= 0.0:
        return None

    below = close <= vwap
    # A path-level anchored VWAP is causal: the final value uses the last
    # closed 5m bar before the unchanged 1h entry.
    reclaim = bool(last_close > vwap and below[:-1].any())
    bridge_flow = flow[np.isfinite(flow)]
    flow_mean = float(bridge_flow.mean()) if len(bridge_flow) else np.nan
    flow_positive = float((bridge_flow > 0.0).mean()) if len(bridge_flow) else np.nan
    oi_valid = oi[np.isfinite(oi) & (oi > 0.0)]
    oi_change = float((oi_valid[-1] / oi_valid[0] - 1.0) * 10000.0) if len(oi_valid) >= 2 else np.nan
    bridge_return = (last_close / first_close - 1.0) * 10000.0
    mid = max(1, len(close) // 2)
    first_range = float(np.nanmean(high[:mid] - low[:mid]))
    second_range = float(np.nanmean(high[mid:] - low[mid:]))
    range_ratio = second_range / first_range if first_range > 0.0 else np.nan

    relative_return = np.nan
    if btc_frame is not None:
        btc_path = btc_frame.loc[(btc_frame.index >= signal_cmp) & (btc_frame.index < entry_cmp)]
        btc_close = _column(btc_path, "close")
        btc_close = btc_close[np.isfinite(btc_close) & (btc_close > 0.0)]
        if len(btc_close) >= 2:
            relative_return = bridge_return - float((btc_close[-1] / btc_close[0] - 1.0) * 10000.0)

    return {
        "symbol": str(row["symbol"]),
        "signal_index": int(row["signal_index"]),
        "signal_time": signal_time.isoformat(),
        "bars_5m": int(len(path)),
        "vwap_distance_bps": _finite((last_close / vwap - 1.0) * 10000.0),
        "vwap_reclaim": reclaim,
        "pullback_bps": _finite((float(np.nanmin(low[1:])) / first_close - 1.0) * 10000.0) if len(low) > 1 else None,
        "flow_mean": _finite(flow_mean),
        "flow_positive_fraction": _finite(flow_positive),
        "oi_change_bps": _finite(oi_change),
        "bridge_return_bps": _finite(bridge_return),
        "relative_return_bps": _finite(relative_return),
        "range_expansion_ratio": _finite(range_ratio),
    }


def _feature_map(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[tuple[str, int], dict[str, Any]]:
    output: dict[tuple[str, int], dict[str, Any]] = {}
    btc_frame = frames.get("BTC")
    for row in rows:
        symbol = str(row["symbol"])
        feature = _event_features(row, frames[symbol], btc_frame)
        if feature is not None:
            output[_key(row)] = feature
    return output


def _periods(rows: list[dict[str, Any]]) -> dict[str, pd.Timestamp]:
    ordered = sorted(rows, key=lambda r: _ts(r["signal_time"]))
    times = [_ts(r["signal_time"]) for r in ordered]
    return {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lock_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
    return [r for r in rows if (start is None or _ts(r["signal_time"]) >= start) and (end is None or _ts(r["signal_time"]) < end)]


def _windows(rows: list[dict[str, Any]], bounds: dict[str, pd.Timestamp]) -> dict[str, Any]:
    return {
        "full": _summary(rows),
        "train": _summary(_slice(rows, None, bounds["tune_start"])),
        "tune": _summary(_slice(rows, bounds["tune_start"], bounds["lock_start"])),
        "lockbox": _summary(_slice(rows, bounds["lock_start"], None)),
        "recent_120d": _summary(_slice(rows, bounds["recent_start"], None)),
    }


def _comparison(core: list[dict[str, Any]], candidate: list[dict[str, Any]], raw: list[dict[str, Any]]) -> dict[str, Any]:
    core_by_key = {_key(r): r for r in core}
    candidate_by_key = {_key(r): r for r in candidate}
    removed = set(core_by_key) - set(candidate_by_key)
    skipped = [float(core_by_key[k].get("net_return_bps", 0.0)) for k in removed]
    skipped_winners = [v for v in skipped if v > 0.0]
    skipped_losers = [v for v in skipped if v < 0.0]
    return {
        "core_accepted": len(core_by_key),
        "candidate_accepted": len(candidate_by_key),
        "raw_filter_universe": len({_key(r) for r in raw}),
        "removed_count": len(removed),
        "skipped_winner_count": len(skipped_winners),
        "skipped_winner_cost_bps": float(sum(skipped_winners)),
        "skipped_loser_count": len(skipped_losers),
        "skipped_loser_benefit_bps": float(-sum(skipped_losers)),
        "full_net_delta_bps": float(_summary(candidate)["net_return_bps"] - _summary(core)["net_return_bps"]),
    }


def _condition(name: str, f: dict[str, Any]) -> bool:
    def finite(key: str) -> bool:
        return f.get(key) is not None and math.isfinite(float(f[key]))

    if name == "vwap_reclaim":
        return bool(f.get("vwap_reclaim"))
    if name == "vwap_above":
        return finite("vwap_distance_bps") and float(f["vwap_distance_bps"]) >= 0.0
    if name == "flow_support":
        return finite("flow_mean") and finite("flow_positive_fraction") and float(f["flow_mean"]) >= 0.0 and float(f["flow_positive_fraction"]) >= 0.50
    if name == "oi_price_acceptance":
        return finite("oi_change_bps") and finite("bridge_return_bps") and float(f["oi_change_bps"]) >= 0.0 and float(f["bridge_return_bps"]) >= 0.0
    if name == "oi_release_acceptance":
        return finite("oi_change_bps") and finite("bridge_return_bps") and float(f["oi_change_bps"]) <= 0.0 and float(f["bridge_return_bps"]) >= 0.0
    if name == "relative_strength":
        return finite("relative_return_bps") and float(f["relative_return_bps"]) >= 0.0
    if name == "participation_expansion":
        return finite("range_expansion_ratio") and float(f["range_expansion_ratio"]) >= 1.0
    if name == "vwap_flow":
        return _condition("vwap_reclaim", f) and _condition("flow_support", f)
    if name == "vwap_relative":
        return _condition("vwap_reclaim", f) and _condition("relative_strength", f)
    if name == "flow_relative":
        return _condition("flow_support", f) and _condition("relative_strength", f)
    if name == "vwap_flow_relative":
        return _condition("vwap_reclaim", f) and _condition("flow_support", f) and _condition("relative_strength", f)
    raise ValueError(f"unknown LONG policy {name!r}")


POLICIES = (
    ("vwap_reclaim", "5m event-anchored VWAP reclaim before the fixed 1h entry"),
    ("vwap_above", "last closed 5m price above event VWAP"),
    ("flow_support", "non-negative bridge flow and at least half of 5m bars positive"),
    ("oi_price_acceptance", "price and OI both increase during the bridge"),
    ("oi_release_acceptance", "price rises while OI contracts during the bridge"),
    ("relative_strength", "coin bridge return is at least BTC bridge return"),
    ("participation_expansion", "second-half 5m range is at least first-half range"),
    ("vwap_flow", "VWAP reclaim plus flow support"),
    ("vwap_relative", "VWAP reclaim plus BTC-relative strength"),
    ("flow_relative", "flow support plus BTC-relative strength"),
    ("vwap_flow_relative", "VWAP reclaim, flow support and BTC-relative strength"),
)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    raw_base.sort(key=lambda r: _ts(r["signal_time"]))
    raw_stress.sort(key=lambda r: _ts(r["signal_time"]))
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, core_stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda r: _ts(r["signal_time"]))
    core_stress.sort(key=lambda r: _ts(r["signal_time"]))
    frames = {
        symbol: load_alpha_frame(symbol, timeframe="5m", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
        for symbol in SYMBOLS
    }
    features = _feature_map(raw_base, frames)
    bounds = _periods(core)
    results: list[dict[str, Any]] = []
    for name, description in POLICIES:
        allowed = {_key(row) for row in raw_base if _condition(name, features.get(_key(row), {}))}
        filtered = [row for row in raw_base if _key(row) in allowed]
        filtered_stress = [row for row in raw_stress if _key(row) in allowed]
        candidate, diag = apply_window(filtered, OVERLAY)
        candidate_stress, stress_diag = apply_window(filtered_stress, OVERLAY)
        candidate.sort(key=lambda r: _ts(r["signal_time"]))
        candidate_stress.sort(key=lambda r: _ts(r["signal_time"]))
        results.append({
            "name": name,
            "description": description,
            "filter_universe_count": len(filtered),
            "feature_coverage_pct": float(100.0 * len(allowed) / len(raw_base)) if raw_base else 0.0,
            "summary": _windows(candidate, bounds),
            "stress": _summary(candidate_stress),
            "comparison_vs_frozen_core": _comparison(core, candidate, raw_base),
            "scheduler": {
                "accepted": len(candidate),
                "skipped_by_loss_overlay": int(diag["skipped_trades"]),
                "stress_accepted": len(candidate_stress),
                "stress_skipped_by_loss_overlay": int(stress_diag["skipped_trades"]),
            },
        })
    report = {
        "schema_version": "long_50k_5m_entry_context_screen_v1",
        "report": "LONG_50K_5M_ENTRY_CONTEXT_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
            "timeframe": "5m confirmation on fixed 1h LONG core",
        },
        "contract": {
            "core_frozen": True,
            "signal": "existing closed 1h signal",
            "entry": "unchanged N+5 1h open",
            "confirmation_window": "signal_time <= closed 5m candle < entry_time",
            "exit": "unchanged fixed 48-bar maturity",
            "overlay": OVERLAY.__dict__,
            "future_labels_used_for_filter": False,
            "stress_separate": True,
            "short_research": "not_run",
        },
        "reference_core": {
            "summary": _windows(core, bounds),
            "stress": _summary(core_stress),
            "accepted": len(core),
            "raw_input": len(raw_base),
            "skipped_by_loss_overlay": int(core_diag["skipped_trades"]),
            "stress_skipped_by_loss_overlay": int(core_stress_diag["skipped_trades"]),
        },
        "feature_coverage": {
            "raw_events": len(raw_base),
            "events_with_5m_features": len(features),
            "coverage_pct": float(100.0 * len(features) / len(raw_base)) if raw_base else 0.0,
            "features": [
                "vwap_distance_bps", "vwap_reclaim", "pullback_bps", "flow_mean",
                "flow_positive_fraction", "oi_change_bps", "bridge_return_bps",
                "relative_return_bps", "range_expansion_ratio",
            ],
        },
        "policies": results,
        "decision": {
            "status": "RESEARCH_MORE",
            "rule": "A LONG confirmation can proceed only after lockbox, stress, shifted/random controls and skipped-winner concentration are audited; this screen does not promote anything.",
            "core_69k_untouched": True,
            "short_scope": "EXCLUDED",
        },
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    print("LONG core", report["reference_core"]["summary"]["full"])
    for result in report["policies"]:
        full = result["summary"]["full"]
        lock = result["summary"]["lockbox"]
        print(result["name"], "n", full["trade_count"], "full", round(full["net_return_bps"], 2), "PF", round(full["profit_factor"], 3) if full["profit_factor"] is not None else None, "lock", round(lock["net_return_bps"], 2), "stress", round(result["stress"]["net_return_bps"], 2), "delta", round(result["comparison_vs_frozen_core"]["full_net_delta_bps"], 2), "skipW", result["comparison_vs_frozen_core"]["skipped_winner_count"])
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
