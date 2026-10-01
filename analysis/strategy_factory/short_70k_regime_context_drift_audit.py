# -*- coding: utf-8 -*-
"""Causal context audit for the active SHORT regime ranker.

This is deliberately an audit, not a parameter search.  It explains why a
historically profitable ranker can decay inside the same named regime by
comparing the context known at the signal candle across train, holdout and the
recent window.  Quantile cut points are learned from train only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, classify_regimes, replay_events, save_report, summarize_rows  # noqa: E402


REGIMES = ("SIDEWAYS_LOWVOL", "TRANSITION")
FEATURES = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
    "close_ema24_gap", "ema24_ema96_gap", "range_ratio",
)


def _age_and_previous(regime: pd.Series, target: str) -> tuple[pd.Series, pd.Series]:
    age = pd.Series(0, index=regime.index, dtype="int64")
    run = 0
    for i, value in enumerate(regime.astype(str).to_numpy()):
        run = run + 1 if value == target else 0
        age.iloc[i] = run
    return age, regime.astype(str).shift(1).fillna("UNKNOWN")


def _collect(*, regime_name: str, scope_days: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    records: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    for symbol, frame in frames.items():
        regime = tables[symbol]["regime_id"].reindex(frame.index).fillna("UNKNOWN").astype(str)
        mask = regime.eq(regime_name)
        age, previous = _age_and_previous(regime, regime_name)
        signals, ranker_meta = _base_ranker(frame, mask, horizon=48, start=start, split=split, end=end)
        # Match the canonical ranker ledger: one signal at a time per symbol,
        # with the next event only after the fixed horizon has completed.
        positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signals.reindex(frame.index).fillna(False).astype(bool), 48) if int(frame.index.get_loc(ts)) + 48 < len(frame)]
        rows = replay_events(frame, positions, side="SHORT", profile=_profile(48), exit_spec=ExitSpec("fixed_48", 48), latency_bars=0, scenario="base", timeframe="1h")
        meta[symbol] = {"ranker": ranker_meta, "candidate_count": len(positions)}
        for row in rows:
            idx = int(row.get("signal_index", -1))
            if idx < 0 or idx >= len(frame):
                continue
            values = frame.iloc[idx]
            signal_time = pd.Timestamp(row["signal_time"])
            item: dict[str, Any] = {
                "symbol": symbol,
                "signal_time": signal_time.isoformat(),
                "net_return_bps": float(row.get("net_return_bps", 0.0)),
                "gross_return_bps": float(row.get("gross_return_bps", 0.0)),
                "mfe_bps": float(row.get("mfe_bps", 0.0)),
                "mae_bps": float(row.get("mae_bps", 0.0)),
                "time_to_mfe_bars": row.get("time_to_mfe_bars"),
                "time_to_mae_bars": row.get("time_to_mae_bars"),
                "regime_age_bars": int(age.iloc[idx]),
                "previous_regime": str(previous.iloc[idx]),
                "period": "train" if signal_time < split else ("recent_120d" if signal_time >= end - pd.Timedelta(days=120) else ("holdout" if signal_time >= end - pd.Timedelta(days=219) else "validation")),
            }
            for feature in FEATURES:
                value = pd.to_numeric(values.get(feature), errors="coerce")
                item[feature] = float(value) if pd.notna(value) and np.isfinite(value) else None
            records.append(item)
    return pd.DataFrame(records), {"scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": regime_name, "symbols": list(SYMBOLS), "ranker": meta}


def _period_summary(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return summarize_rows([])
    return summarize_rows(df.to_dict("records"))


def _feature_tables(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = df[df["period"] == "train"]
    recent = df[df["period"] == "recent_120d"]
    drift: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    for feature in FEATURES:
        tr = pd.to_numeric(train[feature], errors="coerce").dropna()
        rc = pd.to_numeric(recent[feature], errors="coerce").dropna()
        if len(tr) < 10 or len(rc) < 3:
            continue
        q = np.nanpercentile(tr.to_numpy(), [20, 40, 60, 80])
        scale = float(tr.std(ddof=0)) or 1.0
        drift.append({"feature": feature, "train_median": float(tr.median()), "recent_median": float(rc.median()), "train_mean": float(tr.mean()), "recent_mean": float(rc.mean()), "recent_minus_train_std": float((rc.mean() - tr.mean()) / scale), "train_n": int(len(tr)), "recent_n": int(len(rc))})
        work = df.copy()
        work["value"] = pd.to_numeric(work[feature], errors="coerce")
        work = work.dropna(subset=["value"])
        for bucket, mask in {
            "q1": work.value.le(q[0]), "q2": work.value.gt(q[0]) & work.value.le(q[1]),
            "q3": work.value.gt(q[1]) & work.value.le(q[2]), "q4": work.value.gt(q[2]) & work.value.le(q[3]),
            "q5": work.value.gt(q[3]),
        }.items():
            part = work[mask & work["period"].eq("recent_120d")]
            if len(part) >= 2:
                subgroups.append({"feature": feature, "bucket": bucket, "recent_trade_count": int(len(part)), "recent_net_bps": float(part.net_return_bps.sum()), "recent_avg_bps": float(part.net_return_bps.mean()), "loss_rate": float((part.net_return_bps < 0).mean()), "train_cutpoints": [float(x) for x in q]})
    drift.sort(key=lambda x: abs(x["recent_minus_train_std"]), reverse=True)
    subgroups.sort(key=lambda x: x["recent_net_bps"])
    return drift, subgroups


def run(*, regime: str, scope_days: int = 730) -> dict[str, Any]:
    df, meta = _collect(regime_name=regime, scope_days=scope_days)
    if df.empty:
        return {"schema_version": "short_70k_regime_context_drift_audit_v1", "report": "SHORT_70K_REGIME_CONTEXT_DRIFT_AUDIT", "status": "NO_DATA", "scope": meta}
    drift, subgroups = _feature_tables(df)
    periods = {name: _period_summary(df[df.period.eq(name)]) for name in ("train", "recent_120d", "holdout")}
    age = []
    for value, group in df.groupby(["period", "regime_age_bars"], dropna=False):
        period, run_age = value
        age.append({"period": period, "regime_age_bars": int(run_age), **_period_summary(group)})
    previous = []
    for value, group in df.groupby(["period", "previous_regime"], dropna=False):
        period, prev = value
        previous.append({"period": period, "previous_regime": str(prev), **_period_summary(group)})
    return {
        "schema_version": "short_70k_regime_context_drift_audit_v1",
        "report": "SHORT_70K_REGIME_CONTEXT_DRIFT_AUDIT",
        "research_only": True,
        "status": "DIAGNOSTIC",
        "scope": meta,
        "periods": periods,
        "regime_age": age,
        "previous_regime": previous,
        "feature_drift_train_to_recent": drift,
        "recent_subgroups_by_train_quantile": subgroups,
        "trades": df.to_dict("records"),
        "report_hash": canonical_hash({"scope": meta, "periods": periods, "drift": drift, "subgroups": subgroups}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, default="SIDEWAYS_LOWVOL")
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    save = args.save or f"analysis/reports/short_70k_{args.regime.lower()}_context_drift_audit_1h_{args.scope_days}d_20260901.json"
    report = run(regime=args.regime, scope_days=max(180, int(args.scope_days)))
    path = save_report(report, save)
    print(f"Saved: {path} | status={report['status']} | trades={len(report.get('trades', []))}")
    for name, summary in report.get("periods", {}).items():
        print(name, summary.get("trade_count"), round(float(summary.get("net_return_bps") or 0.0), 1), round(float(summary.get("pf") or 0.0), 3))
    print("top drift:", [(x["feature"], round(x["recent_minus_train_std"], 2)) for x in report.get("feature_drift_train_to_recent", [])[:8]])
    print("worst recent subgroups:", [(x["feature"], x["bucket"], x["recent_trade_count"], round(x["recent_net_bps"], 1)) for x in report.get("recent_subgroups_by_train_quantile", [])[:8]])


if __name__ == "__main__":
    main()
