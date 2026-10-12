"""EXPLORATION: the retired SHORT causal rankers' main idea on today's data (not a registered run).

Retired 2026-10-02: SHORT_CAUSAL_RANKER_SIDEWAYS_H96 / TRANSITION_H96 shorted the weakest slice of a
learned return ranker inside a regime gate. Re-expressed here with fixed, causal parts:
  ranker: the walk-forward ridge of tools/ridge_walkforward_screen.py (same features, monthly refit,
          labels complete before each refit), target = the H-hour forward return;
  gate:   research.features.price_regime codes at the decision close — 2 = NEUTRAL_TRANSITION_NORMAL
          ("sideways, normal vol"), 3 = NEUTRAL_TRANSITION_HIGH ("transition, high vol");
  rule:   at each 4-hour close inside the gate, SHORT when the prediction is in the bottom
          (1 - quantile) of that symbol's trailing 30-day predictions; hold H hours; declustered.
  comparator: SHORT at every gated 4-hour close (declustered) — what the ranker adds over the gate.
Variants fixed before running: (code 2, q 0.80, H 72), (code 3, q 0.70, H 96), and the swapped pairs.
OOS 2023-01 .. 2026-10; 20 bps round trip; funding ignored (short-side funding is usually received).

Usage: python tools/regime_short_ranker_screen.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tools.ridge_walkforward_screen as ridge  # noqa: E402
from research.features.price_regime import numeric_regimes  # noqa: E402

VARIANTS = ((2, 0.80, 72), (3, 0.70, 96), (2, 0.70, 96), (3, 0.80, 72))


def regimes(symbol, index):
    k = pd.read_parquet(ridge.SNAP / f"historical/{symbol}USDT_1h.parquet")
    k.index = pd.to_datetime(k["timestamp"], utc=True)
    k = k.sort_index()
    source = pd.DataFrame(dict(observed_at=k.index, value=k["close"].astype(float).to_numpy()))
    codes = numeric_regimes(source)["regime_code"].to_numpy()
    return pd.Series(codes, index=k.index).reindex(index)


def predictions(horizon):
    ridge.HORIZON = horizon
    data = pd.concat([ridge.features(s) for s in ridge.SYMBOLS]).sort_index()
    names = [c for c in data.columns if c not in {"target", "label_complete_at", "symbol"}]
    data = data.dropna(subset=names)
    months = pd.date_range(ridge.OOS_START, ridge.END, freq="MS", tz="UTC")
    parts = []
    for start, stop in zip(months, list(months[1:]) + [pd.Timestamp(ridge.END, tz="UTC")]):
        train = data[(data["label_complete_at"] < start) & data["target"].notna()]
        beta = ridge.fit(train[names].to_numpy(), train["target"].to_numpy(), ridge.RIDGE)
        test = data[(data.index >= start) & (data.index < stop)]
        parts.append(test.assign(prediction=beta[0] + test[names].to_numpy() @ beta[1:]))
    return pd.concat(parts)


def trades(frame, mask, horizon):
    """Declustered short trades at masked rows (mask aligned to frame rows); per-trade net bps (short gross - 20)."""
    out = []
    mask = np.asarray(mask, dtype=bool)
    symbols, times, targets = frame["symbol"].to_numpy(), frame.index, frame["target"].to_numpy()
    for symbol in ridge.SYMBOLS:
        rows = np.flatnonzero((symbols == symbol) & mask)
        rows = rows[np.argsort(times[rows].asi8, kind="stable")]
        last = None
        for i in rows:
            t = times[i]
            if last is not None and t < last + pd.Timedelta(hours=horizon + 1):
                continue
            if np.isnan(targets[i]):
                continue
            out.append(dict(symbol=symbol, time=t, net=-targets[i] - ridge.COST_BPS))
            last = t
    return pd.DataFrame(out)


def summary(rows):
    if rows.empty:
        return dict(trades=0)
    x = rows["net"].to_numpy()
    sd = x.std(ddof=1)
    years = {str(y): round(float(g["net"].mean()), 1) for y, g in rows.groupby(rows["time"].dt.year)}
    return dict(trades=int(len(x)), mean_net_bps=float(x.mean()), t=float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else None,
                win_share=float((x > 0).mean()), mean_net_by_year=years)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    results = []
    cache = {}
    for code, quantile, horizon in VARIANTS:
        if horizon not in cache:
            frame = predictions(horizon)
            frame["regime"] = np.nan
            for s in ridge.SYMBOLS:
                rows = frame["symbol"] == s
                frame.loc[rows, "regime"] = regimes(s, frame.index[rows]).to_numpy()
            cache[horizon] = frame
        frame = cache[horizon].copy()
        decision = pd.Series((frame.index.hour + 1) % 4 == 0, index=frame.index)
        gated = decision & (frame["regime"] == code)
        trailing = frame.groupby("symbol")["prediction"].transform(lambda p: p.rolling(720, min_periods=360).quantile(1 - quantile).shift(1))
        weak = frame["prediction"] <= trailing
        ranked = trades(frame, (gated & weak).to_numpy(), horizon)
        plain = trades(frame, gated.to_numpy(), horizon)
        results.append(dict(regime_code=code, quantile=quantile, horizon_hours=horizon,
                            ranker_short=summary(ranked), gate_only_short=summary(plain)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "regime_short_ranker_screen.json").write_text(json.dumps(dict(schema_version="regime_short_ranker_screen_v1",
        status="EXPLORATION_ONLY_NOT_EVIDENCE", oos=[ridge.OOS_START, ridge.END], results=results), indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
