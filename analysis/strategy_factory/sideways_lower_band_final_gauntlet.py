# -*- coding: utf-8 -*-
"""Final bounded gauntlet for the sideways lower-band LONG sleeve.

The matrix is deliberately finite and declared in code before evaluating the
results.  It covers the two surviving traces, close-quality neighbors,
low-volatility regime definitions, session gating, execution delays, and exit
horizons.  The 2026-05-01 onward window is a hard *current-regime diagnostic*;
it is not hidden inside a full-sample score.

This script is research-only and never writes a blueprint or live config.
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

from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402
from analysis.strategy_factory.sideways_long_lower_band_deep_lab import _regime_features  # noqa: E402
from analysis.strategy_factory.sideways_lower_band_recent_repair_lab import (  # noqa: E402
    _controls,
    _pnl,
    _stats,
)


SYMBOLS = ("SOL", "BTC", "ETH")
REGIMES = ("sideways_loose", "sideways_strict", "sideways_lowvol")
SESSION_MODES = ("non_asia", "europe_only")
HORIZONS = (8, 12, 16, 24)
DELAYS = (0, 1, 2, 4)
THRESHOLDS = (0.60, 0.65, 0.70)
RECENT_START = pd.Timestamp("2026-05-01")
OUT_JSON = Path("analysis/reports/sideways_lower_band_final_gauntlet_report.json")
OUT_MD = Path("analysis/reports/sideways_lower_band_final_gauntlet_report.md")


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _add_regimes(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["sideways_lowvol"] = (
        (out["efficiency96"] <= 0.35)
        & (out["range_width96"] <= 0.35)
        & (out["atr_rank_240"] <= 0.65)
    )
    return out


def _signal(frame: pd.DataFrame, kind: str, threshold: float, delay: int, regime: str, session_mode: str) -> pd.Series:
    regime_gate = frame[regime].fillna(False).astype(bool)
    session_gate = frame["session"].eq("Europe") if session_mode == "europe_only" else frame["session"].ne("Asia")
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    lower20 = (
        (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
        & (frame["large_delta_ratio_10k"] < -0.03)
        & (frame["low"] < frame["low20_prev"])
        & (frame["close"] > frame["low20_prev"])
        & (frame["close_location"] >= 0.55)
    ).fillna(False).astype(bool)
    if kind == "lower20":
        raw = lower20
        label = "lower20"
    elif kind == "strong_close":
        raw = (base & (frame["close_location"] >= threshold)).fillna(False).astype(bool)
        label = f"strong_close_{threshold:.2f}"
    elif kind == "lower20_strong":
        raw = (lower20 & (frame["close_location"] >= threshold)).fillna(False).astype(bool)
        label = f"lower20_strong_{threshold:.2f}"
    else:
        raise ValueError(kind)
    # Keep the setup/session decision on the setup candle; only regime validity
    # is checked again at the actual entry candle.
    signal = raw & session_gate.fillna(False).astype(bool)
    signal = signal.shift(delay).fillna(False).astype(bool) & regime_gate
    signal.name = label
    return signal.astype(bool)


def _specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for regime in REGIMES:
        for session_mode in SESSION_MODES:
            for horizon in HORIZONS:
                for delay in DELAYS:
                    specs.append({"kind": "lower20", "threshold": 0.55, "delay": delay, "regime": regime, "session_mode": session_mode, "horizon": horizon, "label": f"lower20/{session_mode}/D{delay}/H{horizon}"})
                    for threshold in THRESHOLDS:
                        specs.append({"kind": "strong_close", "threshold": threshold, "delay": delay, "regime": regime, "session_mode": session_mode, "horizon": horizon, "label": f"strong_close_{threshold:.2f}/{session_mode}/D{delay}/H{horizon}"})
                        specs.append({"kind": "lower20_strong", "threshold": threshold, "delay": delay, "regime": regime, "session_mode": session_mode, "horizon": horizon, "label": f"lower20_strong_{threshold:.2f}/{session_mode}/D{delay}/H{horizon}"})
    return specs


def _pooled_row(frames: dict[str, pd.DataFrame], spec: dict[str, Any]) -> dict[str, Any]:
    pooled_parts: list[pd.Series] = []
    per_coin: dict[str, Any] = {}
    for symbol, frame in frames.items():
        signal = _signal(frame, spec["kind"], spec["threshold"], spec["delay"], spec["regime"], spec["session_mode"])
        events, pnl = _pnl(frame, signal, spec["horizon"])
        pooled_parts.append(pnl)
        per_coin[symbol] = {"events": int(len(events)), **_stats(pnl, frame.index.max())}
    pooled = pd.concat(pooled_parts).sort_index() if pooled_parts else pd.Series(dtype=float)
    stats = _stats(pooled, max(frame.index.max() for frame in frames.values()))
    row = {**spec, **stats, "per_coin": per_coin, "controls": None}
    return row


def _gate_result(row: dict[str, Any]) -> dict[str, Any]:
    controls = row.get("controls") or {}
    stress_rows = controls.get("scenario_stress", {}).get("rows", [])
    stress30 = stress_rows[-1].get("total_pnl_bps") if stress_rows else None
    mc = controls.get("monte_carlo", {})
    mc_p05 = (mc.get("bootstrap_final_total_bps") or {}).get("p05")
    per_coin_current = {symbol: (item["may_to_aug11"].get("total_pnl_bps") or 0.0) for symbol, item in row["per_coin"].items()}
    checks = {
        "full_pf_ge_1_20": (row["full"].get("profit_factor") or 0.0) >= 1.20,
        "last270_positive": (row["last270"].get("total_pnl_bps") or -1e18) > 0,
        "current_four_months_positive": (row["may_to_aug11"].get("total_pnl_bps") or -1e18) > 0,
        "all_three_coins_current_positive": all(value > 0 for value in per_coin_current.values()),
        "no_shifted_better": not controls.get("better_shifted"),
        "random_p90_beaten": bool(controls.get("random_p90_beaten")),
        "wf_status_pass": controls.get("walk_forward", {}).get("status") == "PASS",
        "mc_p05_positive": (mc_p05 is not None and mc_p05 > 0),
        "stress_30bps_positive": (stress30 is not None and stress30 > 0),
    }
    return {
        "checks": checks,
        "passed_count": int(sum(checks.values())),
        "all_pass": bool(all(checks.values())),
        "current_per_coin_bps": per_coin_current,
        "mc_p05_bps": mc_p05,
        "stress30_bps": stress30,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Yatay Alt-Band LONG — Final Gauntlet",
        "",
        "Bu son tarama sınırlı ve önceden tanımlı matris kullanır. Güncel pencere 2026-05-01–veri sonudur; işlem sayısı otomatik ret değildir, fakat bütün diğer kapılar birlikte uygulanır.",
        "",
        f"**Karar:** `{report['decision']}`",
        "",
        "## En iyi güncel izler",
        "",
        "| Varyant | May-Aug | Son120 | Son270 | Coinler güncel | Shift | WF | MC | Geçen kapı |",
        "|---|---:|---:|---:|---|---|---|---|---:|",
    ]
    for row in report["ranked"][:25]:
        g = row["gate"]
        c = row["controls"]
        lines.append(
            f"| `{row['regime']}/{row['label']}` | {row['may_to_aug11']['total_pnl_bps']:.0f} | {row['last120']['total_pnl_bps']:.0f} | {row['last270']['total_pnl_bps']:.0f} | {','.join(f'{s}:{v:.0f}' for s,v in g['current_per_coin_bps'].items())} | {'clean' if not c['better_shifted'] else ','.join(c['better_shifted'])} | {c['walk_forward']['status']} | {c['monte_carlo']['status']} | {g['passed_count']}/9 |"
        )
    lines += ["", "## Final gate", ""]
    for row in report["final_pass"]:
        lines.append(f"- `{row['label']}` geçti; May-Aug {row['may_to_aug11']['total_pnl_bps']:.0f} bps, passed {row['gate']['passed_count']}/9.")
    if not report["final_pass"]:
        lines.append("Hiçbir varyant dokuz kapının tamamını geçmedi; alt-band LONG canlı/shadow adayı üretmedi.")
    lines += ["", "## Kapanış notu", "", "Aday sayısını artırmak için bu matrisin dışına sonradan eşik eklenmemelidir. Yeni bir mekanizma ancak ayrı bir blueprint ve yeni veriyle açılabilir.", ""]
    return "\n".join(lines)


def main() -> None:
    frames = {symbol: _add_regimes(_regime_features(build_asset_frame(symbol))) for symbol in SYMBOLS}
    raw = [_pooled_row(frames, spec) for spec in _specs()]
    raw.sort(key=lambda row: ((row["may_to_aug11"].get("total_pnl_bps") or -1e18), (row["last120"].get("total_pnl_bps") or -1e18), (row["last270"].get("total_pnl_bps") or -1e18)), reverse=True)
    controlled: list[dict[str, Any]] = []
    seen = set()
    for row in raw:
        key = (row["kind"], row["threshold"], row["delay"], row["regime"], row["session_mode"], row["horizon"])
        if key in seen or len(controlled) >= 36:
            continue
        # Keep only current-positive traces in the expensive control layer.
        if (row["may_to_aug11"].get("total_pnl_bps") or -1e18) <= 0 or (row["last270"].get("total_pnl_bps") or -1e18) <= 0:
            continue
        signals = {symbol: _signal(frame, row["kind"], row["threshold"], row["delay"], row["regime"], row["session_mode"]) for symbol, frame in frames.items()}
        enriched = dict(row)
        enriched["controls"] = _controls(frames, signals, row["horizon"])
        enriched["gate"] = _gate_result(enriched)
        controlled.append(enriched)
        seen.add(key)
    controlled.sort(key=lambda row: (row["gate"]["passed_count"], row["may_to_aug11"].get("total_pnl_bps") or -1e18, row["last270"].get("total_pnl_bps") or -1e18), reverse=True)
    final_pass = [row for row in controlled if row["gate"]["all_pass"]]
    report = {
        "schema_version": "sideways_lower_band_final_gauntlet_v1",
        "research_only": True,
        "live_promotion": False,
        "matrix_size": len(raw),
        "controlled_size": len(controlled),
        "data_window": {symbol: {"start": str(frame.index.min()), "end": str(frame.index.max())} for symbol, frame in frames.items()},
        "ranked": controlled,
        "final_pass": final_pass,
        "decision": "FINAL_RESEARCH_CANDIDATE" if final_pass else "NO_NET_CANDIDATE",
        "notes": [
            "The current four-month window is an explicit gate, not a ranking decoration.",
            "Trade count was not used as an automatic rejection for this rare-event sleeve.",
            "No blueprint, live config, approved strategy or candidate config was written.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(_markdown(report), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print("decision", report["decision"], "matrix", len(raw), "controlled", len(controlled), "final", len(final_pass))
    for row in controlled[:25]:
        c = row["controls"]
        print(row["label"], "MayAug", round(row["may_to_aug11"]["total_pnl_bps"] or 0.0, 1), "passed", row["gate"]["passed_count"], "/9", "shift", c["better_shifted"], "WF", c["walk_forward"]["status"], "MC", c["monte_carlo"]["status"])


if __name__ == "__main__":
    main()
