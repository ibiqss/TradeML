# -*- coding: utf-8 -*-
"""Deep research scan for sideways lower-band LONG mechanisms.

The 80-trade gate is deliberately not used as an automatic rejection for
this regime sleeve.  The scan first compares pre-stated lower-band variants,
then applies controls only to the strongest raw traces.  It never promotes a
blueprint or live config.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZONS = (8, 12, 16, 24)
RECENT_DAYS = 270
CURRENT_START = pd.Timestamp("2026-02-01")
CONTROL_SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
ASSET_DELAYS = {"SOL": 4, "BTC": 1, "ETH": 2}
OUT_JSON = Path("analysis/reports/sideways_long_lower_band_deep_scan.json")
OUT_MD = Path("analysis/reports/sideways_long_lower_band_deep_scan.md")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    path = out["close"].diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency96"] = (out["close"] - out["close"].shift(96)).abs() / path.replace(0.0, np.nan)
    prior_high = out["high"].shift(1).rolling(96, min_periods=96).max()
    prior_low = out["low"].shift(1).rolling(96, min_periods=96).min()
    out["range_width96"] = (prior_high - prior_low) / out["close"]
    out["sideways_loose"] = (out["efficiency96"] <= 0.35) & (out["range_width96"] <= 0.35) & (out["atr_rank_240"] <= 0.85)
    out["sideways_strict"] = (out["efficiency96"] <= 0.25) & (out["range_width96"] <= 0.25) & (out["atr_rank_240"] <= 0.75)
    out["sell_pressure"] = (out["session"] != "Asia") & (out["agg_large_sell_quote_10k"] > out["sell_p90_10k_240"]) & (out["large_delta_ratio_10k"] < -0.03)
    out["sell_pressure_any_session"] = (out["agg_large_sell_quote_10k"] > out["sell_p90_10k_240"]) & (out["large_delta_ratio_10k"] < -0.03)
    out["reclaim20"] = (out["low"] < out["low20_prev"]) & (out["close"] > out["low20_prev"]) & (out["close_location"] >= 0.55)
    out["reclaim50"] = (out["low"] < out["low50_prev"]) & (out["close"] > out["low50_prev"]) & (out["close_location"] >= 0.55)
    out["reclaim_prev"] = (out["low"] < out["prev_low"]) & (out["close"] > out["prev_low"]) & (out["close_location"] >= 0.55)
    out["reclaim_any"] = out["reclaim20"] | out["reclaim50"] | out["reclaim_prev"]
    out["flow_positive"] = out["delta_ratio"] >= 0.0
    out["strong_close"] = out["close_location"] >= 0.65
    return out.replace([np.inf, -np.inf], np.nan)


def _greedy_events(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    events = event_index(frame, signal.fillna(False).astype(bool), horizon)
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    for ts in events:
        ts = pd.Timestamp(ts)
        if last_exit is not None and ts <= last_exit:
            continue
        chosen.append(ts)
        last_exit = ts + pd.Timedelta(hours=horizon)
    return pd.DatetimeIndex(chosen)


def _pnl(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> tuple[pd.Index, pd.Series]:
    cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=250, random_seed=20260811)
    events = _greedy_events(frame, signal, horizon)
    values = pnl_for_events(frame, events, cfg)
    return events[: len(values)], pd.Series(values, index=events[: len(values)], dtype=float)


def _period_stats(pnl: pd.Series, frame_end: pd.Timestamp) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"full": empty, "last270": empty, "current_since_feb": empty, "last120": empty, "holdout_last30pct": empty}
    ordered = pnl.sort_index()
    cutoff = ordered.index.min() + (ordered.index.max() - ordered.index.min()) * 0.70
    return {
        "full": summarize_pnl(ordered.to_numpy(dtype=float)),
        "last270": summarize_pnl(ordered[ordered.index >= frame_end - pd.Timedelta(days=RECENT_DAYS)].to_numpy(dtype=float)),
        "current_since_feb": summarize_pnl(ordered[ordered.index >= CURRENT_START].to_numpy(dtype=float)),
        "last120": summarize_pnl(ordered[ordered.index >= frame_end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "holdout_last30pct": summarize_pnl(ordered[ordered.index >= cutoff].to_numpy(dtype=float)),
    }


def _monthly(pnl: pd.Series) -> list[dict[str, Any]]:
    if pnl.empty:
        return []
    rows = []
    for period, group in (pnl.sort_index().groupby(pnl.index.to_period("M"))):
        rows.append({"period": str(period), **summarize_pnl(group.to_numpy(dtype=float))})
    return rows


def _signal(frame: pd.DataFrame, symbol: str, variant: str, delay: int, regime: str) -> pd.Series:
    mask = frame[regime]
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    if variant == "frozen":
        raw = base
    elif variant == "no_session":
        raw = (frame["sell_pressure_any_session"] & frame["reclaim_any"]).fillna(False)
    elif variant == "lower20":
        raw = (frame["sell_pressure"] & frame["reclaim20"]).fillna(False)
    elif variant == "lower50":
        raw = (frame["sell_pressure"] & frame["reclaim50"]).fillna(False)
    elif variant == "prev_low":
        raw = (frame["sell_pressure"] & frame["reclaim_prev"]).fillna(False)
    elif variant == "strong_close":
        raw = (base & frame["strong_close"]).fillna(False)
    elif variant == "flow_positive_after":
        raw = (_absorption_base_long(frame).shift(1).fillna(False) & frame["flow_positive"]).fillna(False)
    elif variant == "reclaim_hold_after":
        raw = (_absorption_base_long(frame).shift(2).fillna(False) & (frame["close"] > frame[["low20_prev", "low50_prev", "prev_low"]].max(axis=1)) & (frame["close_location"] >= 0.45)).fillna(False)
    else:
        raise ValueError(variant)
    return (raw.shift(delay).fillna(False).astype(bool) & mask.fillna(False)).astype(bool)


def _raw_scan(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    variants = ("frozen", "no_session", "lower20", "lower50", "prev_low", "strong_close", "flow_positive_after", "reclaim_hold_after")
    regimes = ("sideways_loose", "sideways_strict")
    delays = (0, 1, 2, 4)
    for variant in variants:
        for regime in regimes:
            delay_values = (0,) if variant == "frozen" else delays
            for delay in delay_values:
                for horizon in HORIZONS:
                    chunks = []
                    counts: dict[str, int] = {}
                    per_coin: dict[str, Any] = {}
                    for symbol, frame in frames.items():
                        sig = _signal(frame, symbol, variant, delay if variant != "frozen" else ASSET_DELAYS[symbol], regime)
                        events, pnl = _pnl(frame, sig, horizon)
                        chunks.append(pnl)
                        counts[symbol] = int(len(events))
                        per_coin[symbol] = {"events": int(len(events)), **_period_stats(pnl, frame.index.max())}
                    pooled = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
                    periods = _period_stats(pooled, max(frame.index.max() for frame in frames.values()))
                    rows.append({
                        "variant": variant,
                        "regime": regime,
                        "delay_bars": delay if variant != "frozen" else "asset_specific",
                        "horizon_bars": horizon,
                        "counts": counts,
                        "per_coin": per_coin,
                        **periods,
                        "monthly": _monthly(pooled),
                    })
    return rows


def _controls(frames: dict[str, pd.DataFrame], row: dict[str, Any]) -> dict[str, Any]:
    variant, regime, delay, horizon = row["variant"], row["regime"], row["delay_bars"], int(row["horizon_bars"])
    pooled_parts = []
    shifted_parts: dict[str, list[pd.Series]] = {str(s): [] for s in CONTROL_SHIFTS}
    random_quantiles: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        actual_delay = ASSET_DELAYS[symbol] if delay == "asset_specific" else int(delay)
        signal = _signal(frame, symbol, variant, actual_delay, regime)
        events, pnl = _pnl(frame, signal, horizon)
        recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
        recent_events = events[events >= recent_start]
        pooled_parts.append(pnl[pnl.index >= recent_start])
        cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=250, random_seed=20260811)
        for shift in CONTROL_SHIFTS:
            _, shifted_pnl = _pnl(frame, signal.shift(shift).fillna(False), horizon)
            shifted_parts[str(shift)].append(shifted_pnl[shifted_pnl.index >= recent_start])
        real_n = int(len(recent_events))
        eligible = frame.index[eligible_mask(frame, horizon) & (frame.index >= recent_start)]
        if real_n and len(eligible) > real_n:
            eligible_values = np.asarray(pnl_for_events(frame, eligible, cfg), dtype=float)
            rng = np.random.default_rng(20260811 + len(random_quantiles))
            totals = []
            for _ in range(250):
                positions = rng.choice(len(eligible_values), size=real_n, replace=False)
                totals.append(float(eligible_values[positions].sum()))
            random_quantiles.append({"runs": 250, "same_trade_count": real_n, "total_pnl_bps": {"p90": float(np.quantile(totals, 0.90)), "p50": float(np.quantile(totals, 0.50)), "p05": float(np.quantile(totals, 0.05))}})
        else:
            random_quantiles.append({"runs": 0, "same_trade_count": real_n, "total_pnl_bps": {"p90": None, "p50": None, "p05": None}})
    pooled = pd.concat(pooled_parts).sort_index() if pooled_parts else pd.Series(dtype=float)
    shifted = {}
    for shift, parts in shifted_parts.items():
        series = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
        shifted[shift] = summarize_pnl(series.to_numpy(dtype=float))
    # Random controls are retained per coin; pooled p90 is summed conservatively.
    random_p90 = sum((item.get("total_pnl_bps", {}).get("p90") or 0.0) for item in random_quantiles)
    real = summarize_pnl(pooled.to_numpy(dtype=float))
    better = [shift for shift, value in shifted.items() if value.get("total_pnl_bps") is not None and real.get("total_pnl_bps") is not None and value["total_pnl_bps"] >= real["total_pnl_bps"]]
    return {
        "real": real,
        "shifted": shifted,
        "better_shifted": better,
        "random_per_coin": random_quantiles,
        "random_p90_sum": random_p90,
        "random_p90_beaten": real.get("total_pnl_bps") is not None and real["total_pnl_bps"] > random_p90,
        "walk_forward": _walk_forward(pooled, windows=6),
        "monte_carlo": _monte_carlo(pooled, runs=500, seed=20260811),
        "scenario_stress": _scenario_stress(pooled),
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Yatay Alt-Band LONG — Derin Araştırma",
        "",
        "İşlem sayısı bu sleeve için otomatik eleme değildir. 80 altı sonuçlar belirsizlik, per-coin ayrışması ve rejim kümelenmesiyle raporlanır.",
        "",
        "## En güçlü ham izler",
        "",
        "| Varyant | Rejim | Delay | H | İşlem | Son270 | Güncel Şubat+ | Son120 | Holdout | PF(full) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["top_raw"][:15]:
        lines.append(f"| `{row['variant']}` | {row['regime']} | {row['delay_bars']} | {row['horizon_bars']} | {row['last270']['trades']} | {row['last270']['total_pnl_bps']:.0f} | {row['current_since_feb']['total_pnl_bps']:.0f} | {row['last120']['total_pnl_bps']:.0f} | {row['holdout_last30pct']['total_pnl_bps']:.0f} | {row['full']['profit_factor']:.2f} |")
    lines += ["", "## Control uygulanan adaylar", "", "| Aday | Net | PF | Maliyet/stres | Best shifted | Random p90 | WF | MC |", "|---|---:|---:|---|---|---:|---|---|"]
    for row in report["controlled"]:
        c = row["controls"]
        st = c["real"]
        best = sorted(((v.get("total_pnl_bps") or -1e18, k) for k, v in c["shifted"].items()), reverse=True)[0]
        lines.append(f"| `{row['variant']}`/{row['regime']}/D{row['delay_bars']}/H{row['horizon_bars']} | {st['total_pnl_bps']:.0f} | {st['profit_factor'] or 0:.2f} | +20/30 bps in stress report | {best[1]}: {best[0]:.0f} | {c['random_p90_sum']:.0f} | {c['walk_forward']['status']} | {c['monte_carlo']['status']} |")
    lines += ["", "## Per-coin notlar", ""]
    for row in report["controlled"][:8]:
        lines.append(f"### `{row['variant']}` / {row['regime']} / delay {row['delay_bars']} / H{row['horizon_bars']}")
        for symbol, item in row["per_coin"].items():
            p = item["last270"]
            lines.append(f"- {symbol}: {p['trades']} işlem, son270 net {p['total_pnl_bps']:.0f} bps, PF {p['profit_factor'] or 0:.2f}")
        lines.append("")
    lines += [
        "## İlk karar",
        "",
        "Bu tarama alt-band LONG için ana mekanizmanın hâlâ sell-absorption + reclaim olduğunu doğrularsa yalnızca onun execution ve rejim tanımını derinleştirecek. Düşük işlem sayısı nedeniyle iyi görünen ama shifted/random/WF/MC kapıları zayıf varyantlar canlı aday sayılmayacak.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    frames = {symbol: _regime_features(build_asset_frame(symbol)) for symbol in SYMBOLS}
    raw = _raw_scan(frames)
    raw.sort(key=lambda row: (row["last270"]["total_pnl_bps"] or -1e18, row["current_since_feb"]["total_pnl_bps"] or -1e18), reverse=True)
    # Controls are intentionally limited to the strongest raw traces to avoid
    # turning this audit into an unregistered optimizer.
    controlled = []
    seen = set()
    for row in raw:
        key = (row["variant"], row["regime"], str(row["delay_bars"]), row["horizon_bars"])
        if key in seen:
            continue
        if len(controlled) >= 12:
            break
        if (row["last270"]["total_pnl_bps"] or -1e18) <= 0 or (row["current_since_feb"]["total_pnl_bps"] or -1e18) <= 0:
            continue
        enriched = dict(row)
        enriched["controls"] = _controls(frames, row)
        controlled.append(enriched)
        seen.add(key)
    report = {
        "schema_version": "sideways_long_lower_band_deep_scan_v1",
        "research_only": True,
        "live_promotion": False,
        "trade_count_gate": "not_automatic_rejection_for_this_regime_sleeve",
        "symbols": list(SYMBOLS),
        "data_window": {symbol: {"start": str(frame.index.min()), "end": str(frame.index.max())} for symbol, frame in frames.items()},
        "raw_candidates": raw,
        "top_raw": raw[:30],
        "controlled": controlled,
        "decision": "RESEARCH_MORE",
        "notes": [
            "The frozen asset delays are historical research settings, not live parameters.",
            "Current_since_feb is a regime slice, not a new optimization target.",
            "No candidate is promoted to blueprint or live config.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_markdown(report), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for row in controlled[:12]:
        print(row["variant"], row["regime"], row["delay_bars"], "H" + str(row["horizon_bars"]), row["last270"]["trades"], round(row["last270"]["total_pnl_bps"] or 0.0, 1), row["controls"]["better_shifted"], row["controls"]["walk_forward"]["status"], row["controls"]["monte_carlo"]["status"])


if __name__ == "__main__":
    main()
