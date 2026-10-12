"""Portfolio sleeves: P1 liquidity-gated trend-long, P2 carry threshold with hysteresis, P3 two-sleeve mix.

Hypotheses and pass rules fixed in analysis/strategy_factory/ideas/portfolio_sleeves_20261012/HYPOTHESES.md
(commit 2603f605) before this tool was run. Definitions follow tools/regime_matrix_study.py (exploration only).

Usage: python tools/portfolio_sleeves_study.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_matrix_study as rm  # noqa: E402

WINDOWS = {"W0": ("2022-03-01", "2023-01-01"), "W1": ("2023-01-01", "2025-01-01"), "W2": ("2025-01-01", "2026-10-11")}
FULL = ("2022-03-01", "2026-10-11")
CARRY_OPEN = 0.05 * 7 / 365  # 7-day funding sum equal to 5% a year
DRAWS, SEED, BLOCK = 1000, 20261012, 30


def trend_long(perp, funding, gate):
    """Daily net return of vol-targeted long-only TSMOM; gate (bool, True = allowed) is known at close t."""
    r = perp.pct_change()
    score = sum(np.sign(perp / perp.shift(L) - 1) for L in (7, 14, 28, 56)) / 4
    scale = (rm.TARGET_VOL / (r.ewm(span=30, min_periods=30).std() * math.sqrt(365))).clip(upper=rm.MAX_LEV)
    w = (score.clip(lower=0) * scale).fillna(0.0) * gate.astype(float)
    held = w.shift(1)
    return (held * r - held.diff().abs() * rm.COST - held * funding).fillna(0.0)


def carry(perp, spot, funding, hysteresis):
    seven = funding.rolling(7).sum()
    if hysteresis:
        state, on = 0.0, []
        for v in seven:
            state = 1.0 if v >= CARRY_OPEN else 0.0 if (v < 0 or not np.isfinite(v)) else state
            on.append(state)
        on = pd.Series(on, index=seven.index)
    else:
        on = (seven > 0).astype(float)
    held = on.shift(1)
    return (held * (spot.pct_change() - perp.pct_change() + funding) - held.diff().abs() * 2 * rm.COST).fillna(0.0)


def cut(x, window):
    return x[(x.index >= pd.Timestamp(window[0], tz="UTC")) & (x.index < pd.Timestamp(window[1], tz="UTC"))]


def summary(x):
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 2), annual_pct=round(float(x.mean() * 365 * 100), 2),
                sharpe=round(rm.sharpe(x), 3), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2))


def full_report(x):
    return dict(full=summary(cut(x, FULL)), **{k: summary(cut(x, w)) for k, w in WINDOWS.items()},
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in cut(x, FULL).groupby(cut(x, FULL).index.year)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    perp, spot, funding, index = rm.load()
    liq = rm.liquidity_regime(index)
    open_gate = pd.Series(True, index=index)
    gate = (liq != "CONTRACTING")
    lag7 = (liq.shift(7) != "CONTRACTING")
    book = lambda fn: pd.concat([fn(s) for s in rm.SYMBOLS], axis=1).mean(axis=1)
    base = book(lambda s: trend_long(perp[s], funding[s], open_gate))
    gated = book(lambda s: trend_long(perp[s], funding[s], gate))
    lagged = book(lambda s: trend_long(perp[s], funding[s], lag7))
    # random null: same off share, gate switched off in whole 30-day blocks of the full window
    span = index[(index >= pd.Timestamp(FULL[0], tz="UTC")) & (index < pd.Timestamp(FULL[1], tz="UTC"))]
    off_share = float((~gate.reindex(span)).mean())
    blocks = np.arange(len(span)) // BLOCK
    n_blocks, k = blocks.max() + 1, int(round(off_share * (blocks.max() + 1)))
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(DRAWS):
        off = np.isin(blocks, rng.choice(n_blocks, size=k, replace=False))
        g = pd.Series(True, index=index)
        g.loc[span] = ~off
        null.append(rm.sharpe(cut(book(lambda s: trend_long(perp[s], funding[s], g)), FULL)))
    null_p90 = float(np.quantile(null, 0.9))
    rb, rg, rl = full_report(base), full_report(gated), full_report(lagged)
    p1_checks = dict(
        sharpe_all_windows=all(rg[w]["sharpe"] > rb[w]["sharpe"] for w in WINDOWS),
        max_dd_not_worse=abs(rg["full"]["max_dd_pct"]) <= abs(rb["full"]["max_dd_pct"]),
        lag7_beats_ungated=rl["full"]["sharpe"] > rb["full"]["sharpe"],
        beats_random_p90=rg["full"]["sharpe"] > null_p90)
    p1 = all(p1_checks.values())
    c_base = book(lambda s: carry(perp[s], spot[s], funding[s], False))
    c_hyst = book(lambda s: carry(perp[s], spot[s], funding[s], True))
    cb, ch = full_report(c_base), full_report(c_hyst)
    p2_checks = dict(full_total_higher=ch["full"]["total_pct"] > cb["full"]["total_pct"],
                     w2_total_higher=ch["W2"]["total_pct"] > cb["W2"]["total_pct"])
    p2 = all(p2_checks.values())
    t_sleeve, c_sleeve = (gated if p1 else base), (c_hyst if p2 else c_base)
    mix = 0.5 * t_sleeve + 0.5 * c_sleeve
    bh = pd.concat([perp[s].pct_change() for s in rm.SYMBOLS], axis=1).mean(axis=1).fillna(0.0)
    corr = float(cut(t_sleeve, FULL).corr(cut(c_sleeve, FULL)))
    result = dict(schema_version="portfolio_sleeves_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", hypotheses_commit="2603f605",
                  P1=dict(passed=p1, checks=p1_checks, off_share=round(off_share, 3), random_null=dict(draws=DRAWS, seed=SEED,
                          p90=round(null_p90, 3), median=round(float(np.median(null)), 3), share_ge=round(float(np.mean(np.array(null) >= rg["full"]["sharpe"])), 3)),
                          ungated=rb, gated=rg, gated_lag7=rl),
                  P2=dict(passed=p2, checks=p2_checks, base=cb, hysteresis=ch),
                  P3=dict(trend_sleeve="gated" if p1 else "ungated", carry_sleeve="hysteresis" if p2 else "base", sleeve_corr=round(corr, 3),
                          mix=full_report(mix), trend_alone=full_report(t_sleeve), buy_hold=full_report(bh)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "portfolio_sleeves.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
