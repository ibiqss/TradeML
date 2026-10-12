"""Regime x archetype matrix and a walk-forward regime selector (daily; exploration, not evidence).

Specification fixed before running (2026-10-12):
regime at a UTC day close t, per coin, from data known at t:
  trend  : TSMOM score = mean sign(L-day return), L in 7/14/28/56 -> UP (>= 0.5), DOWN (<= -0.5), FLAT
  vol    : 14d realized vol vs its trailing 180d median -> HIGH (> 1.25x) else NORMAL
  liquidity (secondary): 30d growth of total stablecoin supply, trailing 365d tercile; value of day D is
          used from the close of D+1 (one-day publication lag) -> EXPANDING / NEUTRAL / CONTRACTING
archetypes (position decided at close t, held over day t+1, per coin target 15% annual vol, max 2x,
10 bps per side on |turnover| per leg, settled funding paid by perp longs / received by perp shorts):
  TREND        sign of the TSMOM score (long/short)
  TREND_LONG   max(score, 0)
  MEAN_REV     -clip(z3 / 2, -1, 1), z3 = 3-day return / (daily vol * sqrt 3)
  BREAKOUT     enter +1 above the prior 20d high / -1 below the prior 20d low, exit on the opposite 10d extreme
  CARRY        delta-neutral: long spot + short perp while the trailing 7d funding is positive; earns funding
               plus the spot-minus-perp return (basis change); unlevered notional = vol-free 1x, 2 legs of cost
  CASH         0
walk-forward selector: from 2023-01, at each month start, for every regime cell pick the archetype with the
best expanding-window daily Sharpe in that cell (cells with < 60 past days use TREND_LONG); trade it the
next month (post-hoc variant added after the first run, labelled REGIME_SELECTOR_MEAN: the same
selection by mean daily return, because the Sharpe criterion picks the near-riskless low-return CARRY). Benchmarks: each archetype alone, an equal-weight mix, and equal-weight buy-and-hold.

Usage: python tools/regime_matrix_study.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261011"
NEW = ROOT / "data/snapshots/newdata_20261012"
SYMBOLS = ("BTC", "ETH", "SOL")
DATA_START, EVAL_START, SELECT_START, END = "2022-01-01", "2022-03-01", "2023-01-01", "2026-10-11"
TARGET_VOL, MAX_LEV, COST = 0.15, 2.0, 10.0 / 1e4
ARCHETYPES = ("TREND", "TREND_LONG", "MEAN_REV", "BREAKOUT", "CARRY", "CASH")


def daily_close(path):
    d = pd.read_parquet(path, columns=["timestamp", "close"])
    d.index = pd.to_datetime(d["timestamp"], utc=True)
    c = d.sort_index()["close"].astype(float)
    c = c[(c.index >= pd.Timestamp(DATA_START, tz="UTC") - pd.Timedelta(days=200)) & (c.index < pd.Timestamp(END, tz="UTC"))]
    return c.resample("1D").last()


def load():
    perp, spot, funding = {}, {}, {}
    for s in SYMBOLS:
        perp[s] = daily_close(SNAP / f"historical/{s}USDT_1h.parquet")
        spot[s] = daily_close(SNAP / f"spot_historical/{s}USDT_1h.parquet")
        f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet")
        f.index = pd.to_datetime(f["timestamp"], utc=True)
        funding[s] = f.sort_index()["funding_rate"].astype(float).groupby(lambda t: t.floor("D")).sum()
    index = perp["BTC"].index
    for s in SYMBOLS:
        index = index.intersection(perp[s].index).intersection(spot[s].index)
    index = index[index >= pd.Timestamp(DATA_START, tz="UTC")]
    return ({s: perp[s].reindex(index) for s in SYMBOLS}, {s: spot[s].reindex(index) for s in SYMBOLS},
            {s: funding[s].reindex(index).fillna(0.0) for s in SYMBOLS}, index)


def regimes(close, index, liquidity):
    r = close.pct_change()
    score = sum(np.sign(close / close.shift(L) - 1) for L in (7, 14, 28, 56)) / 4
    trend = pd.Series(np.where(score >= .5, "UP", np.where(score <= -.5, "DOWN", "FLAT")), index=index).where(score.notna())
    vol14 = r.rolling(14).std()
    high = vol14 > 1.25 * vol14.rolling(180, min_periods=90).median()
    vol = pd.Series(np.where(high, "HIGHVOL", "NORMALVOL"), index=index).where(vol14.notna())
    return pd.DataFrame(dict(trend=trend, vol=vol, liquidity=liquidity.reindex(index), score=score))


def liquidity_regime(index):
    s = pd.read_parquet(NEW / "stablecoins/ALL_supply_daily.parquet")
    s = s.set_index(pd.to_datetime(s["timestamp"], utc=True))["circulating_usd"].sort_index()
    g = s.pct_change(30)
    rank = g.rolling(365, min_periods=180).rank(pct=True)
    label = pd.Series(np.where(rank >= 2 / 3, "EXPANDING", np.where(rank <= 1 / 3, "CONTRACTING", "NEUTRAL")), index=rank.index).where(rank.notna())
    label.index = label.index.normalize() + pd.Timedelta(days=1)  # usable from the close of D+1
    return label.reindex(index)


def archetype_returns(perp, spot, funding, score):
    """Daily net return of each archetype (decided at close t, earned over t+1)."""
    r = perp.pct_change()
    rs = spot.pct_change()
    vol = r.ewm(span=30, min_periods=30).std() * math.sqrt(365)
    scale = (TARGET_VOL / vol).clip(upper=MAX_LEV)
    z3 = (perp / perp.shift(3) - 1) / (r.rolling(30).std() * math.sqrt(3))
    hi20, lo20 = perp.rolling(20).max().shift(1), perp.rolling(20).min().shift(1)
    hi10, lo10 = perp.rolling(10).max().shift(1), perp.rolling(10).min().shift(1)
    state, breakout = 0.0, []
    for c, h20, l20, h10, l10 in zip(perp, hi20, lo20, hi10, lo10):
        if state == 0:
            state = 1.0 if c > h20 else -1.0 if c < l20 else 0.0
        elif state == 1 and c < l10:
            state = -1.0 if c < l20 else 0.0
        elif state == -1 and c > h10:
            state = 1.0 if c > h20 else 0.0
        breakout.append(state)
    breakout = pd.Series(breakout, index=perp.index).where(hi20.notna(), 0.0)
    raw = dict(TREND=np.sign(score), TREND_LONG=score.clip(lower=0), MEAN_REV=-(z3 / 2).clip(-1, 1), BREAKOUT=breakout)
    out = {}
    for name, signal in raw.items():
        w = (signal * scale).fillna(0.0)
        held = w.shift(1)
        out[name] = held * r - held.diff().abs() * COST - held * funding
    carry_on = (funding.rolling(7).sum() > 0).astype(float)
    held = carry_on.shift(1)
    # long spot + short perp, 1x notional each: spot return - perp return + funding received; two legs of turnover
    out["CARRY"] = held * (rs - r + funding) - held.diff().abs() * 2 * COST
    out["CASH"] = pd.Series(0.0, index=perp.index)
    return pd.DataFrame(out).fillna(0.0)


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0


def stats(x):
    x = x.dropna()
    eq = (1 + x).cumprod()
    return dict(annual_pct=round(float(x.mean() * 365 * 100), 2), sharpe=round(sharpe(x), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in x.groupby(x.index.year)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    perp, spot, funding, index = load()
    liq = liquidity_regime(index)
    panel = []
    for s in SYMBOLS:
        reg = regimes(perp[s], index, liq)
        ret = archetype_returns(perp[s], spot[s], funding[s], reg["score"])
        frame = ret.shift(-1).add_prefix("next_")  # return earned over the day after the decision close
        frame = pd.concat([reg, frame], axis=1)
        frame["symbol"] = s
        frame["bh_next"] = perp[s].pct_change().shift(-1)
        panel.append(frame)
    panel = pd.concat(panel)
    panel = panel[(panel.index >= pd.Timestamp(EVAL_START, tz="UTC"))].dropna(subset=["trend", "vol"])
    panel["cell"] = panel["trend"] + "/" + panel["vol"]
    # 1) regime x archetype matrix (per coin-day; daily Sharpe within the cell)
    matrix = {}
    for cell, g in panel.groupby("cell"):
        matrix[cell] = dict(days=int(len(g)), **{a: dict(sharpe=round(sharpe(g[f"next_{a}"]), 2),
                                                         mean_bps=round(float(g[f"next_{a}"].mean() * 1e4), 2)) for a in ARCHETYPES},
                            buy_hold=dict(sharpe=round(sharpe(g["bh_next"]), 2), mean_bps=round(float(g["bh_next"].mean() * 1e4), 2)))
    liq_matrix = {}
    for cell, g in panel.dropna(subset=["liquidity"]).groupby("liquidity"):
        liq_matrix[cell] = dict(days=int(len(g)), **{a: round(sharpe(g[f"next_{a}"]), 2) for a in ARCHETYPES},
                                buy_hold=round(sharpe(g["bh_next"]), 2))
    # 2) walk-forward selector (monthly re-selection per cell from strictly earlier days)
    months = pd.date_range(SELECT_START, END, freq="MS", tz="UTC")
    def select(criterion):
      chosen_log, selected = [], []
      for start, stop in zip(months, list(months[1:]) + [pd.Timestamp(END, tz="UTC")]):
        past = panel[panel.index < start - pd.Timedelta(days=1)]  # the last day's next return must be complete
        picks = {}
        for cell in panel["cell"].unique():
            g = past[past["cell"] == cell]
            picks[cell] = "TREND_LONG" if len(g) < 60 else max(ARCHETYPES, key=lambda a: criterion(g[f"next_{a}"]))
        chosen_log.append(dict(month=start.strftime("%Y-%m"), picks=picks))
        cur = panel[(panel.index >= start) & (panel.index < stop)]
        selected.append(pd.Series([row[f"next_{picks[row['cell']]}"] for _, row in cur.iterrows()], index=cur.index))
      return pd.concat(selected), chosen_log
    sel, chosen_log = select(sharpe)
    sel_mean, chosen_mean = select(lambda x: float(x.mean()))
    portfolio = lambda series: series.groupby(level=0).mean()  # equal weight across coins per day
    period = panel[panel.index >= pd.Timestamp(SELECT_START, tz="UTC")]
    results = {"REGIME_SELECTOR": stats(portfolio(sel)), "REGIME_SELECTOR_MEAN (post-hoc)": stats(portfolio(sel_mean))}
    for a in ARCHETYPES:
        results[a] = stats(portfolio(period[f"next_{a}"]))
    results["EQUAL_MIX_TREND_MR_BREAKOUT_CARRY"] = stats(portfolio(period[[f"next_{a}" for a in ("TREND", "MEAN_REV", "BREAKOUT", "CARRY")]].mean(axis=1)))
    results["BUY_HOLD_1x"] = stats(portfolio(period["bh_next"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "regime_matrix_study.json").write_text(json.dumps(dict(schema_version="regime_matrix_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        windows=dict(evaluation=[EVAL_START, END], selector=[SELECT_START, END]), matrix=matrix, liquidity_matrix=liq_matrix,
        results=results, selector_picks=chosen_log, selector_mean_picks=chosen_mean), indent=1), encoding="utf-8")
    lines = ["# Rejim × arketip matrisi (günlük Sharpe, coin-gün bazında, 2022-03 → 2026-10)", "",
             "| rejim | gün | " + " | ".join(ARCHETYPES) + " | al-tut |", "|---|---:|" + "---:|" * (len(ARCHETYPES) + 1)]
    for cell, m in sorted(matrix.items()):
        lines.append(f"| {cell} | {m['days']} | " + " | ".join(f"{m[a]['sharpe']:.2f}" for a in ARCHETYPES) + f" | {m['buy_hold']['sharpe']:.2f} |")
    lines += ["", "## Likidite rejimi (stablecoin arzı)", "", "| rejim | gün | " + " | ".join(ARCHETYPES) + " | al-tut |", "|---|---:|" + "---:|" * (len(ARCHETYPES) + 1)]
    for cell, m in sorted(liq_matrix.items()):
        lines.append(f"| {cell} | {m['days']} | " + " | ".join(f"{m[a]:.2f}" for a in ARCHETYPES) + f" | {m['buy_hold']:.2f} |")
    lines += ["", f"## Walk-forward seçici ve karşılaştırmalar ({SELECT_START} → {END}, 3 coin eşit ağırlık)", "",
              "| strateji | yıllık % | Sharpe | maks DD % | yıllar % |", "|---|---:|---:|---:|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['annual_pct']} | {r['sharpe']} | {r['max_dd_pct']} | {r['by_year']} |")
    lines += ["", "Son seçim, Sharpe: " + json.dumps(chosen_log[-1]["picks"], ensure_ascii=False),
              "Son seçim, ortalama: " + json.dumps(chosen_mean[-1]["picks"], ensure_ascii=False)]
    (out / "regime_matrix_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
