# -*- coding: utf-8 -*-
"""Five-minute causal path/context autopsy of the frozen 69k LONG parent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
REPORT = REPORTS / "long_69k_raw_parent_5m_tail_autopsy_20260901.json"
CSV = REPORTS / "long_69k_raw_parent_5m_checkpoints_20260901.csv"
CHECKPOINT_HOURS = (6, 12, 18, 24, 30, 36, 42, 47, 60, 72, 84, 95)
PRICE_COLUMNS = ("open", "high", "low", "close", "volume", "delta_volume", "taker_buy_ratio")
METRIC_COLUMNS = ("sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
                  "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio")


def _index(values: pd.Series) -> pd.DatetimeIndex:
    if np.issubdtype(values.dtype, np.number):
        return pd.DatetimeIndex(pd.to_datetime(values, unit="ms", errors="coerce", utc=True)).tz_convert("UTC").tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(values, errors="coerce", utc=True)).tz_convert("UTC").tz_localize(None)


def _load(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    price = pd.read_parquet(ROOT / "data/historical" / f"{symbol}USDT_5m.parquet", columns=["timestamp", *PRICE_COLUMNS])
    price.index = _index(price.pop("timestamp")); price = price.sort_index().loc[start:end]
    metrics = pd.read_parquet(ROOT / "data/futures_context" / f"{symbol}USDT_metrics_5m.parquet", columns=["create_time", *METRIC_COLUMNS])
    metrics.index = _index(metrics.pop("create_time")); metrics = metrics.sort_index().loc[start:end]
    metrics = metrics[~metrics.index.duplicated(keep="last")]
    return price.join(metrics, how="left").sort_index()


def _safe_return(current: float, previous: float) -> float | None:
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0: return None
    return float((current / previous - 1.0) * 10000.0)


def _window(frame: pd.DataFrame, end: pd.Timestamp, hours: int) -> pd.DataFrame:
    return frame.loc[(frame.index >= end - pd.Timedelta(hours=hours)) & (frame.index < end)]


def _snapshot(trade: dict[str, Any], frame: pd.DataFrame, hours: int) -> dict[str, Any] | None:
    entry_time = pd.Timestamp(trade["entry_time"]).tz_convert("UTC").tz_localize(None)
    decision = entry_time + pd.Timedelta(hours=hours)
    history = frame.loc[(frame.index >= entry_time) & (frame.index < decision)]
    if len(history) != hours * 12: return None
    entry_price = float(trade["entry_price"]); close = float(history["close"].iloc[-1])
    next_open = float(frame.loc[decision, "open"]) if decision in frame.index else np.nan
    high_return = (history["high"].astype(float) / entry_price - 1.0) * 10000.0
    low_return = (history["low"].astype(float) / entry_price - 1.0) * 10000.0
    running_high = history["high"].astype(float).cummax()
    last_high_time = running_high.loc[running_high.eq(running_high.iloc[-1])].index[0]
    row: dict[str, Any] = {
        "trade_id": trade["trade_id"], "symbol": trade["symbol"], "signal_time": trade["signal_time"],
        "entry_time": trade["entry_time"], "checkpoint_hour": hours, "decision_time": decision.isoformat(),
        "source_net_bps": float(trade["source_net_bps"]), "outcome": trade["outcome"], "path_family": trade["path_family"],
        "source_holding_bars": int(trade["holding_bars"]), "close_return_bps": _safe_return(close, entry_price),
        "next_open_net_bps": (_safe_return(next_open, entry_price) - 20.0) if _safe_return(next_open, entry_price) is not None else None,
        "running_mfe_bps": float(high_return.max()), "running_mae_bps": float(low_return.min()),
        "bars_5m_since_high": int((decision - (last_high_time + pd.Timedelta(minutes=5))).total_seconds() // 300),
    }
    for window_hours in (1, 3, 6):
        window = _window(frame, decision, window_hours)
        first_open = float(window["open"].iloc[0]); last_close = float(window["close"].iloc[-1])
        volume = pd.to_numeric(window["volume"], errors="coerce"); delta = pd.to_numeric(window["delta_volume"], errors="coerce")
        log_return = np.log(pd.to_numeric(window["close"], errors="coerce")).diff().dropna()
        row[f"return_{window_hours}h_bps"] = _safe_return(last_close, first_open)
        row[f"delta_ratio_{window_hours}h"] = float(delta.sum() / volume.sum()) if volume.sum() else None
        row[f"taker_buy_ratio_{window_hours}h"] = float(np.average(pd.to_numeric(window["taker_buy_ratio"], errors="coerce").fillna(0.5), weights=volume.clip(lower=0).fillna(0))) if volume.clip(lower=0).sum() else None
        row[f"realized_vol_{window_hours}h"] = float(log_return.std(ddof=0) * np.sqrt(max(1, len(log_return)))) if len(log_return) else None
        row[f"range_{window_hours}h_bps"] = float((window["high"].max() / window["low"].min() - 1.0) * 10000.0) if window["low"].min() else None
        for metric in METRIC_COLUMNS:
            series = pd.to_numeric(window[metric], errors="coerce").dropna()
            row[f"{metric}_{window_hours}h_last"] = float(series.iloc[-1]) if len(series) else None
            row[f"{metric}_{window_hours}h_change"] = float(series.iloc[-1] / series.iloc[0] - 1.0) if len(series) > 1 and series.iloc[0] else None
    recent_volume = pd.to_numeric(_window(frame, decision, 1)["volume"], errors="coerce").sum()
    prior = frame.loc[(frame.index >= decision - pd.Timedelta(hours=4)) & (frame.index < decision - pd.Timedelta(hours=1))]
    prior_hourly = pd.to_numeric(prior["volume"], errors="coerce").sum() / 3.0 if len(prior) else np.nan
    row["volume_accel_1h_vs_prior3h"] = float(recent_volume / prior_hourly) if np.isfinite(prior_hourly) and prior_hourly > 0 else None
    return row


def _separation(checkpoints: pd.DataFrame) -> dict[str, Any]:
    features = [c for c in checkpoints.columns if c not in {"trade_id","symbol","signal_time","entry_time","decision_time","outcome","path_family","source_holding_bars","source_net_bps","checkpoint_hour"}]
    result: dict[str, Any] = {}
    for hour, group in checkpoints.groupby("checkpoint_hour", sort=True):
        hour_result=[]
        for feature in features:
            win=pd.to_numeric(group.loc[group.outcome=="WIN",feature],errors="coerce").dropna()
            loss=pd.to_numeric(group.loc[group.outcome=="LOSS",feature],errors="coerce").dropna(); pooled=pd.concat([win,loss])
            if len(win)<5 or len(loss)<5: continue
            scale=float(pooled.std(ddof=0)); gap=float(win.median()-loss.median())
            hour_result.append({"feature":feature,"winner_n":len(win),"loser_n":len(loss),"winner_median":float(win.median()),
                                "loser_median":float(loss.median()),"standardized_median_gap":gap/scale if scale>0 else None})
        hour_result.sort(key=lambda x:abs(x["standardized_median_gap"] or 0),reverse=True)
        result[str(hour)]={"sample":int(len(group)),"top_features":hour_result[:20],"all_features":hour_result}
    return result


def run() -> dict[str, Any]:
    trades=pd.read_csv(TRADES).sort_values(["signal_time","symbol"],kind="stable").reset_index(drop=True)
    if len(trades)!=250 or not np.isclose(trades.source_net_bps.sum(),69255.74988684537,atol=1e-6): raise RuntimeError("Frozen parent mismatch")
    start=pd.Timestamp(trades.entry_time.min()).tz_convert("UTC").tz_localize(None)-pd.Timedelta(hours=1)
    end=pd.Timestamp(trades.exit_time.max()).tz_convert("UTC").tz_localize(None)+pd.Timedelta(hours=1)
    frames={s:_load(s,start,end) for s in ("BTC","ETH","SOL")}
    rows=[]; missing=[]
    for trade in trades.to_dict(orient="records"):
        for hour in CHECKPOINT_HOURS:
            if hour >= int(trade["holding_bars"]): continue
            snap=_snapshot(trade,frames[str(trade["symbol"])],hour)
            if snap is None: missing.append({"trade_id":trade["trade_id"],"hour":hour})
            else: rows.append(snap)
    out=pd.DataFrame(rows).sort_values(["signal_time","symbol","checkpoint_hour"],kind="stable")
    out.to_csv(CSV,index=False)
    payload={"schema_version":"long_69k_raw_parent_5m_tail_autopsy_v1","research_only":True,
             "scope":"frozen 250 parent trades; causal closed 5m checkpoints only","rows":int(len(out)),
             "missing_checkpoint_count":len(missing),"missing_checkpoints":missing[:100],
             "checkpoint_separation":_separation(out),
             "decision":"DIAGNOSTIC_ONLY_BUILD_PREREGISTERED_RULES_NEXT"}
    REPORT.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    return payload


if __name__=="__main__":
    p=run(); print(json.dumps({"rows":p["rows"],"missing":p["missing_checkpoint_count"],
                              "top":{k:v["top_features"][:5] for k,v in p["checkpoint_separation"].items()},
                              "report":str(REPORT),"csv":str(CSV)},indent=2,ensure_ascii=False))
