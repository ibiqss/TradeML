# -*- coding: utf-8 -*-
"""Fixed-rule SOLUSDT 1h hypothesis edge study.

This is a sequential event-study harness for explicitly specified hypotheses.
It does not optimize thresholds and it does not create strategy candidates.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HORIZONS = (1, 4, 8, 16)
NULL_RUNS = 200
MIN_EVENTS = 50
FEE_BPS_ROUND_TRIP = 10.0
SLIPPAGE_BPS_ROUND_TRIP = 10.0
TOTAL_COST_BPS = FEE_BPS_ROUND_TRIP + SLIPPAGE_BPS_ROUND_TRIP


@dataclass(frozen=True)
class HypothesisSpec:
    name: str
    side: str
    trapped_actor: str
    pressure_source: str
    observable_signal: str
    release_trigger: str
    trade: str


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load_table(path: str | Path) -> pd.DataFrame:
    item = Path(path)
    if not item.exists():
        return pd.DataFrame()
    return pd.read_parquet(item) if item.suffix.lower() == ".parquet" else pd.read_csv(item, parse_dates=["timestamp"])


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _atr14(frame: pd.DataFrame) -> pd.Series:
    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def _join_asof(left: pd.DataFrame, right: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if right.empty:
        for col in columns:
            left[col] = np.nan
        return left
    lhs = left.reset_index(names="timestamp").sort_values("timestamp")
    rhs = right.reset_index(names="timestamp").sort_values("timestamp")[["timestamp", *columns]]
    joined = pd.merge_asof(lhs, rhs, on="timestamp", direction="backward")
    return joined.set_index("timestamp").reindex(left.index)


def build_research_frame(
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
    micro_dir: str | Path = "data/microstructure",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    futures_dir = Path(futures_dir)
    micro_dir = Path(micro_dir)
    df = _ensure_index(_load_table(data_dir / "SOLUSDT_1h.parquet"))
    df["ema21"] = _ema(df["close"], 21)
    df["ema55"] = _ema(df["close"], 55)
    df["ema200"] = _ema(df["close"], 200)
    df["atr14"] = _atr14(df)
    df["atr_pct"] = df["atr14"] / df["close"]
    df["atr_regime"] = np.where(df["atr_pct"] >= df["atr_pct"].rolling(240, min_periods=120).median(), "high", "low")

    four_h_close = df["close"].resample("4h", label="left", closed="left").last().dropna()
    four_h = pd.DataFrame(
        {
            "ema21_4h": _ema(four_h_close, 21),
            "ema55_4h": _ema(four_h_close, 55),
            "ema200_4h": _ema(four_h_close, 200),
        }
    ).shift(1)
    df = _join_asof(df, four_h, ["ema21_4h", "ema55_4h", "ema200_4h"])

    funding = _ensure_index(_load_table(futures_dir / "SOLUSDT_funding.parquet"))
    if not funding.empty:
        df = _join_asof(df, funding[["funding_rate"]], ["funding_rate"])
    else:
        df["funding_rate"] = np.nan

    premium = _ensure_index(_load_table(futures_dir / "SOLUSDT_premium_index_1h.parquet"))
    if not premium.empty:
        df = _join_asof(df, premium[["premium_index_close"]], ["premium_index_close"])
    else:
        df["premium_index_close"] = np.nan

    mark = _ensure_index(_load_table(futures_dir / "SOLUSDT_mark_price_1h.parquet")).rename(columns={"close": "mark_close"})
    index = _ensure_index(_load_table(futures_dir / "SOLUSDT_index_price_1h.parquet")).rename(columns={"close": "index_close"})
    if not mark.empty:
        df = _join_asof(df, mark[["mark_close"]], ["mark_close"])
    else:
        df["mark_close"] = np.nan
    if not index.empty:
        df = _join_asof(df, index[["index_close"]], ["index_close"])
    else:
        df["index_close"] = np.nan
    df["premium_basis_bps"] = ((df["mark_close"] - df["index_close"]) / df["index_close"].replace(0, np.nan)) * 10000.0
    df["premium_basis_bps"] = df["premium_basis_bps"].fillna(df["premium_index_close"] * 10000.0)

    micro = _ensure_index(_load_table(micro_dir / "SOLUSDT_aggtrades_1h.parquet"))
    micro_cols = [
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
        "agg_delta_ratio",
        "agg_max_trade_quote",
    ]
    if not micro.empty:
        df = df.join(micro[micro_cols], how="left")
    else:
        for col in micro_cols:
            df[col] = np.nan
    return df


def hypothesis_specs() -> list[HypothesisSpec]:
    return [
        HypothesisSpec("TREND_PULLBACK_LONG", "LONG", "momentum shorts / under-positioned longs", "bullish 4h structure plus buyer dominance", "ema21_4h, ema55_4h, ema200_4h, taker_buy_ratio", "close within 1% of EMA21 and taker_buy_ratio > 0.55", "LONG next bar because pullback is accepted by buyers"),
        HypothesisSpec("TREND_PULLBACK_SHORT", "SHORT", "momentum longs / under-positioned shorts", "bearish 4h structure plus seller dominance", "ema21_4h, ema55_4h, ema200_4h, taker_buy_ratio", "close within 1% of EMA21 and taker_buy_ratio < 0.45", "SHORT next bar because pullback is accepted by sellers"),
        HypothesisSpec("FUNDING_SQUEEZE_LONG", "LONG", "negative-funding shorts", "shorts pay funding while price remains above EMA55", "funding_rate, ema55", "3 consecutive negative funding observations and close > EMA55", "LONG next bar expecting squeeze continuation"),
        HypothesisSpec("FUNDING_SQUEEZE_SHORT", "SHORT", "positive-funding longs", "longs pay funding while price remains below EMA55", "funding_rate, ema55", "3 consecutive positive funding observations and close < EMA55", "SHORT next bar expecting long pressure continuation"),
        HypothesisSpec("EXHAUSTION_REVERSAL_LONG", "LONG", "late aggressive sellers", "3-bar sell pressure exhausts then flips positive", "delta_ratio", "3-bar delta_ratio sum < -0.6, current delta_ratio > 0, green close", "LONG next bar after seller exhaustion"),
        HypothesisSpec("EXHAUSTION_REVERSAL_SHORT", "SHORT", "late aggressive buyers", "3-bar buy pressure exhausts then flips negative", "delta_ratio", "3-bar delta_ratio sum > 0.6, current delta_ratio < 0, red close", "SHORT next bar after buyer exhaustion"),
        HypothesisSpec("PREMIUM_DIVERGENCE_LONG", "LONG", "perp sellers over-discounting SOL", "premium basis is extreme negative without matching sell pressure", "premium_basis_bps, delta_ratio", "premium_basis_bps < rolling96 mean - 2*std and delta_ratio > -0.1", "LONG next bar expecting perp discount normalization"),
        HypothesisSpec("PREMIUM_DIVERGENCE_SHORT", "SHORT", "perp buyers over-paying SOL", "premium basis is extreme positive without matching buy pressure", "premium_basis_bps, delta_ratio", "premium_basis_bps > rolling96 mean + 2*std and delta_ratio < 0.1", "SHORT next bar expecting perp premium normalization"),
        HypothesisSpec("LARGE_FLOW_REVERSAL_LONG", "LONG", "large forced sellers absorbed by large buyers", "large sell spike flips to positive large delta", "agg_large_sell_quote_50k, agg_large_delta_quote_50k", "large sell quote > rolling p95 and large delta > 0", "LONG next bar after large-flow absorption"),
        HypothesisSpec("LARGE_FLOW_REVERSAL_SHORT", "SHORT", "large forced buyers absorbed by large sellers", "large buy spike flips to negative large delta", "agg_large_buy_quote_50k, agg_large_delta_quote_50k", "large buy quote > rolling p95 and large delta < 0", "SHORT next bar after large-flow absorption"),
    ]


def build_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    pullback_near = (df["close"] - df["ema21"]).abs() / df["ema21"] <= 0.01
    bull4h = (df["ema21_4h"] > df["ema55_4h"]) & (df["ema55_4h"] > df["ema200_4h"])
    bear4h = (df["ema21_4h"] < df["ema55_4h"]) & (df["ema55_4h"] < df["ema200_4h"])
    funding_neg3 = (df["funding_rate"] < 0).rolling(3, min_periods=3).sum().eq(3)
    funding_pos3 = (df["funding_rate"] > 0).rolling(3, min_periods=3).sum().eq(3)
    delta3 = df["delta_ratio"].rolling(3, min_periods=3).sum()
    prem_mean = df["premium_basis_bps"].rolling(96, min_periods=96).mean()
    prem_std = df["premium_basis_bps"].rolling(96, min_periods=96).std()
    large_sell_p95 = df["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95)
    large_buy_p95 = df["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95)
    return {
        "TREND_PULLBACK_LONG": bull4h & pullback_near & (df["taker_buy_ratio"] > 0.55),
        "TREND_PULLBACK_SHORT": bear4h & pullback_near & (df["taker_buy_ratio"] < 0.45),
        "FUNDING_SQUEEZE_LONG": funding_neg3 & (df["close"] > df["ema55"]),
        "FUNDING_SQUEEZE_SHORT": funding_pos3 & (df["close"] < df["ema55"]),
        "EXHAUSTION_REVERSAL_LONG": (delta3 < -0.6) & (df["delta_ratio"] > 0) & (df["close"] > df["open"]),
        "EXHAUSTION_REVERSAL_SHORT": (delta3 > 0.6) & (df["delta_ratio"] < 0) & (df["close"] < df["open"]),
        "PREMIUM_DIVERGENCE_LONG": (df["premium_basis_bps"] < prem_mean - 2 * prem_std) & (df["delta_ratio"] > -0.1),
        "PREMIUM_DIVERGENCE_SHORT": (df["premium_basis_bps"] > prem_mean + 2 * prem_std) & (df["delta_ratio"] < 0.1),
        "LARGE_FLOW_REVERSAL_LONG": (df["agg_large_sell_quote_50k"] > large_sell_p95) & (df["agg_large_delta_quote_50k"] > 0),
        "LARGE_FLOW_REVERSAL_SHORT": (df["agg_large_buy_quote_50k"] > large_buy_p95) & (df["agg_large_delta_quote_50k"] < 0),
    }


def event_indices(df: pd.DataFrame, signal: pd.Series) -> pd.Index:
    eligible = signal.fillna(False).astype(bool)
    # Need next open and full 16-bar horizon.
    eligible.iloc[-17:] = False
    return df.index[eligible]


def forward_returns(df: pd.DataFrame, events: pd.Index, side: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    entry = df["open"].shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    for horizon in HORIZONS:
        raw = ((df["close"].shift(-horizon) - entry) / entry) * 10000.0
        directional = raw * direction
        vals = directional.reindex(events).dropna()
        out[str(horizon)] = {
            "mean_bps": float(vals.mean()) if len(vals) else None,
            "median_bps": float(vals.median()) if len(vals) else None,
            "hit_rate": float((vals > 0).mean()) if len(vals) else None,
        }
    return out


def null_distribution(df: pd.DataFrame, signal: pd.Series, side: str, horizon: int = 16, runs: int = NULL_RUNS, seed: int = 42) -> dict[str, Any]:
    eligible = signal.fillna(False).astype(bool).copy()
    eligible.iloc[-17:] = False
    n = int(eligible.sum())
    rng = np.random.default_rng(seed)
    entry = df["open"].shift(-1)
    raw = ((df["close"].shift(-horizon) - entry) / entry) * 10000.0
    values = []
    arr = eligible.to_numpy()
    for _ in range(runs):
        shift = int(rng.integers(1, max(len(arr) - 17, 2)))
        shifted = pd.Series(np.roll(arr, shift), index=df.index)
        shifted.iloc[-17:] = False
        sample = raw[shifted].dropna()
        if len(sample) > n:
            sample = sample.iloc[:n]
        values.append(float(sample.mean()) if len(sample) else np.nan)
    vals = pd.Series(values).dropna()
    real = float(raw[eligible].dropna().mean()) if n else np.nan
    if side == "LONG":
        passed = bool(real > vals.quantile(0.90)) if len(vals) else False
    else:
        passed = bool(real < vals.quantile(0.10)) if len(vals) else False
    return {
        "real_mean_bps": real,
        "p10": float(vals.quantile(0.10)) if len(vals) else None,
        "p50": float(vals.quantile(0.50)) if len(vals) else None,
        "p90": float(vals.quantile(0.90)) if len(vals) else None,
        "passed": passed,
    }


def mfe_mae(df: pd.DataFrame, events: pd.Index, side: str, horizon: int = 8) -> dict[str, Any]:
    entry = df["open"].shift(-1)
    mfes = []
    maes = []
    locs = df.index.get_indexer(events)
    for loc in locs:
        if loc < 0 or loc + horizon >= len(df) or loc + 1 >= len(df):
            continue
        ep = float(entry.iloc[loc])
        window = df.iloc[loc + 1 : loc + horizon + 1]
        if side == "LONG":
            mfe = (float(window["high"].max()) - ep) / ep * 10000.0
            mae = (ep - float(window["low"].min())) / ep * 10000.0
        else:
            mfe = (ep - float(window["low"].min())) / ep * 10000.0
            mae = (float(window["high"].max()) - ep) / ep * 10000.0
        mfes.append(max(0.0, mfe))
        maes.append(max(0.0, mae))
    avg_mfe = float(np.mean(mfes)) if mfes else None
    avg_mae = float(np.mean(maes)) if maes else None
    ratio = (avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None
    return {"avg_mfe_bps": avg_mfe, "avg_mae_bps": avg_mae, "ratio": ratio}


def subgroup_summary(df: pd.DataFrame, events: pd.Index, side: str, horizon: int = 16) -> dict[str, Any]:
    entry = df["open"].shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    ret = ((df["close"].shift(-horizon) - entry) / entry) * 10000.0 * direction
    rows = pd.DataFrame({"ret": ret.reindex(events)}, index=events).dropna()
    rows["year"] = rows.index.year
    hour = rows.index.hour
    rows["session"] = np.select([hour < 8, hour < 16], ["Asia", "Europe"], default="US")
    rows["atr_regime"] = df["atr_regime"].reindex(rows.index).fillna("unknown")
    def agg(group: pd.DataFrame) -> dict[str, Any]:
        return {"n": int(len(group)), "mean_bps": float(group["ret"].mean()), "hit_rate": float((group["ret"] > 0).mean())}
    return {
        "year": {str(k): agg(v) for k, v in rows.groupby("year")},
        "session": {str(k): agg(v) for k, v in rows.groupby("session")},
        "atr_regime": {str(k): agg(v) for k, v in rows.groupby("atr_regime")},
    }


def simple_backtest(df: pd.DataFrame, events: pd.Index, side: str) -> dict[str, Any] | None:
    if len(events) < MIN_EVENTS:
        return None
    entry = df["open"].shift(-1)
    trades = []
    locs = df.index.get_indexer(events)
    direction = 1 if side == "LONG" else -1
    for loc in locs:
        if loc < 0 or loc + 17 >= len(df):
            continue
        ep = float(entry.iloc[loc])
        atr = float(df["atr14"].iloc[loc])
        if not np.isfinite(ep) or not np.isfinite(atr) or atr <= 0:
            continue
        sl = ep - direction * 1.5 * atr
        tp = ep + direction * 3.0 * atr
        exit_price = float(df["close"].iloc[loc + 16])
        reason = "MAX_TIME"
        for i in range(loc + 1, loc + 17):
            high = float(df["high"].iloc[i])
            low = float(df["low"].iloc[i])
            if side == "LONG":
                sl_hit = low <= sl
                tp_hit = high >= tp
            else:
                sl_hit = high >= sl
                tp_hit = low <= tp
            if sl_hit and tp_hit:
                exit_price = sl
                reason = "SL_DUAL"
                break
            if sl_hit:
                exit_price = sl
                reason = "SL"
                break
            if tp_hit:
                exit_price = tp
                reason = "TP"
                break
        pnl_bps = ((exit_price - ep) / ep) * 10000.0 * direction - TOTAL_COST_BPS
        trades.append(pnl_bps)
    vals = pd.Series(trades)
    if vals.empty:
        return None
    wins = vals[vals > 0].sum()
    losses = -vals[vals < 0].sum()
    equity = vals.cumsum()
    dd = (equity.cummax() - equity).max()
    return {
        "trades": int(len(vals)),
        "total_pnl_bps": float(vals.sum()),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((vals > 0).mean()),
        "max_drawdown_bps": float(dd),
    }


def evaluate_spec(df: pd.DataFrame, spec: HypothesisSpec, signal: pd.Series) -> dict[str, Any]:
    events = event_indices(df, signal)
    fwd = forward_returns(df, events, spec.side)
    null = null_distribution(df, signal, spec.side)
    mfe = mfe_mae(df, events, spec.side)
    subgroups = subgroup_summary(df, events, spec.side) if len(events) >= MIN_EVENTS and null["passed"] else {}
    year_hits = [v["hit_rate"] for v in subgroups.get("year", {}).values() if v["n"] >= 10]
    positive_years = sum(1 for x in year_hits if x > 0.5)
    serious_negative_year = any(v["n"] >= 10 and v["mean_bps"] < -10.0 for v in subgroups.get("year", {}).values())
    notes = []
    if len(events) < MIN_EVENTS:
        notes.append("event_count_below_50")
    if not null["passed"]:
        notes.append("null_control_failed")
    if mfe["ratio"] is None or mfe["ratio"] < 1.2:
        notes.append("mfe_mae_below_1_2")
    if serious_negative_year:
        notes.append("serious_negative_year")
    if subgroups and positive_years < 2:
        notes.append("less_than_two_positive_year_hit_rates")
    decision = "DEVAM" if not notes and len(events) >= MIN_EVENTS and positive_years >= 2 else "KILL"
    return {
        "hypothesis": spec.name,
        "side": spec.side,
        "definition": spec.__dict__,
        "event_count": int(len(events)),
        "forward_returns": fwd,
        "null": null,
        "mfe_mae": mfe,
        "subgroups": subgroups,
        "decision": decision,
        "reason": "all continuation gates passed" if decision == "DEVAM" else ", ".join(notes[:3]),
        "backtest": simple_backtest(df, events, spec.side) if decision == "DEVAM" else None,
    }


def build_report() -> dict[str, Any]:
    df = build_research_frame()
    signals = build_signals(df)
    results = []
    for spec in hypothesis_specs():
        results.append(evaluate_spec(df, spec, signals[spec.name]))
    return {
        "schema_version": "fixed_hypothesis_edge_study_v1",
        "report": "SOL_1H_FIXED_HYPOTHESIS_EDGE_STUDY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data_range": {
            "start": df.index.min().isoformat(),
            "end": df.index.max().isoformat(),
            "rows": int(len(df)),
            "microstructure_non_null_rows": int(df["agg_delta_ratio"].notna().sum()),
        },
        "rules": {
            "forward_horizons": list(HORIZONS),
            "null_runs": NULL_RUNS,
            "min_events": MIN_EVENTS,
            "mfe_mae_min": 1.2,
            "backtest": "only if DEVAM; SL=1.5*ATR14, TP=3*ATR14, max_bars=16, fee+slippage=20bps round trip",
        },
        "results": results,
        "summary": {
            "devam": [r["hypothesis"] for r in results if r["decision"] == "DEVAM"],
            "kill": [r["hypothesis"] for r in results if r["decision"] == "KILL"],
        },
    }


def print_report(report: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        return "NA" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{float(value):.2f}"

    for result in report["results"]:
        null = result["null"]
        mfe = result["mfe_mae"]
        print(f"HİPOTEZ: {result['hypothesis']}")
        print(f"SONUÇ: {result['decision']}")
        print(f"NEDEN: {result['reason']}")
        print(
            "NULL: "
            f"real={fmt(null['real_mean_bps'])}bps "
            f"p10={fmt(null['p10'])} p50={fmt(null['p50'])} p90={fmt(null['p90'])} "
            f"-> {'GEÇTİ' if null['passed'] else 'GEÇEMEDİ'}"
        )
        print(f"EVENT: {result['event_count']}")
        ratio = mfe["ratio"]
        print(f"MFE/MAE: {ratio:.2f}" if ratio is not None else "MFE/MAE: NA")
        note = "no subgroup test; killed before subgroup gate"
        if result["subgroups"]:
            note = f"years={result['subgroups'].get('year', {})}"
        if result["backtest"]:
            note += f" | backtest={result['backtest']}"
        print(f"NOTLAR: {note}")
        print("")
    print("ÖZET TABLO")
    for result in report["results"]:
        print(f"- {result['hypothesis']}: {result['decision']} | events={result['event_count']} | reason={result['reason']}")
    if report["summary"]["devam"]:
        print(f"En umut vereni: {report['summary']['devam'][0]}")
    else:
        print("En umut vereni: YOK - listedeki hipotezlerin hiçbiri null/MFE/sample kapılarını geçmedi.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/fixed_hypothesis_edge_study_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(report)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
