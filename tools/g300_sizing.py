"""G / H at 300 USD: gross cap, leverage and lot rounding (plan analysis/reports/g300_sizing_20261124/PLAN_g300_sizing.md).
Sizing measurement of existing legs; per-coin weights follow tools/crowd_live.py, the book is tools/f1_fund_oi.book.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

OUT = ROOT / "analysis/reports/g300_sizing_20261124"
PLAN = "analysis/reports/g300_sizing_20261124/PLAN_g300_sizing.md"
COINS = ("BTC", "ETH", "SOL")
SCALE, EQUITY, BUFFER = 1.5, 300.0, 0.97
FILTERS = dict(BTC=(0.001, 50.0), ETH=(0.001, 20.0), SOL=(0.01, 5.0))  # (lot step, min notional), Binance USD-M 2026-11-24


def cap(w, limit):
    """{coin: live weight Series} -> same scaled so that sum |w| <= limit each day; returns (weights, factor)."""
    gross = sum(w[s].abs() for s in w)
    k = (limit / gross).clip(upper=1.0).where(gross > 0, 1.0)
    return {s: w[s] * k for s in w}, k


def lots(w, price, one_x):
    """Executor rounding at fixed EQUITY: 1x floors toward zero after the 0.97 buffer, >1x rounds half-up; min notional and 2x rules."""
    out = {}
    for s, ws in w.items():
        step, mn = FILTERS[s]
        notional = ws * EQUITY * (BUFFER if one_x else 1.0)
        units = notional / price[s] / step
        q = (np.trunc(units) if one_x else np.sign(units) * np.floor(units.abs() + 0.5)) * step
        usd = (q * price[s]).fillna(0.0)
        bad = (usd.abs() < mn) | (usd.abs() > 2 * notional.abs())
        out[s] = (usd.where(~bad, 0.0) / EQUITY).fillna(0.0)
    return out


def run(out=OUT, ledger=True):
    import f1_fees as ff
    import f1_fund_oi as fo
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0).reindex(days).fillna(1.0)
    fee = ff.fee_mult(days)
    price = {s: L.fr[s]["close"].reindex(days) for s in COINS}
    m = pd.Series((days >= rc.SEL0) & (days < rc.END), index=days)
    masks = dict(half1=m & (days < rc.HALF), half2=m & (days >= rc.HALF) & (days < rc.SEL1), test=m & (days >= rc.SEL1))

    def book(w):  # live weight w -> book target (book allocates 1/3 per coin)
        v, _ = fo.book({s: w.get(s, pd.Series(0.0, index=days)) * 3 for s in COINS})
        return v.reindex(days).fillna(0.0)

    def stats(x):
        x = x[m]
        eq = (1 + x).cumprod()
        return dict(sharpe=rc.sharpe(x), total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100),
                    worst_day_pct=float(x.min() * 100), periods={k: rc.sharpe(x[v[m]]) for k, v in masks.items()},
                    underwater_days=int(((eq / eq.cummax()) < 1).astype(int).groupby(((eq / eq.cummax()) >= 1).cumsum()).sum().max()))

    base_check = book({s: W[s] / 3 for s in COINS})
    res = dict(plan=PLAN, base_matches_research_core=bool(np.allclose(base_check, rc.crowd(0.75).reindex(days).fillna(0.0), atol=1e-12)),
               legs={})
    series = {}
    for leg, mult in (("G", dvt), ("H", dvt * fee)):
        w = {s: W[s] * mult * SCALE / 3 for s in COINS}
        gross = sum(w[s].abs() for s in COINS)
        w1, k1 = cap(w, 1.0)
        w2, k2 = cap(w, 2 * BUFFER)
        var = dict(IDEAL=w, CAP1=w1, CAP2=w2, L300_CAP1=lots(w1, price, True), L300_CAP2=lots(w2, price, False),
                   SOL_L300=lots(cap({"SOL": w["SOL"]}, 1.0)[0], price, True))
        r = {}
        for name, ww in var.items():
            series[f"{leg}_{name}"] = x = book(ww)
            r[name] = stats(x)
        ideal = series[f"{leg}_IDEAL"]
        capped = (k1 < 1) & m
        r["cap"] = dict(gross_mean=float(gross[m].mean()), gross_max=float(gross[m].max()), share_capped_1x=float(capped[m].mean()),
                        share_capped_2x=float(((k2 < 1) & m)[m].mean()), mean_factor_when_capped_1x=float(k1[capped].mean()),
                        ideal_bps_capped_days=float(ideal[capped].mean() * 1e4), ideal_bps_other_active_days=float(ideal[m & ~capped & (gross > 0)].mean() * 1e4),
                        ideal_share_of_net_from_capped_days=float(ideal[capped].sum() / ideal[m].sum()))
        r["paired"] = dict(CAP1_vs_IDEAL=overlay_paired_gain(ideal[m], series[f"{leg}_CAP1"][m]),
                           L300_CAP2_vs_L300_CAP1=overlay_paired_gain(series[f"{leg}_L300_CAP1"][m], series[f"{leg}_L300_CAP2"][m]))
        a, b = r["L300_CAP1"], r["L300_CAP2"]
        r["choice_2x"] = bool(r["paired"]["L300_CAP2_vs_L300_CAP1"]["sharpe"]["p_gain_le_0"] <= 0.10 and b["dd_pct"] >= a["dd_pct"] - 5
                              and b["worst_day_pct"] >= -15)
        res["legs"][leg] = r
    for leg in ("G", "H"):
        res["legs"][leg]["chosen"] = "L300_CAP2" if res["legs"][leg]["choice_2x"] else "L300_CAP1"
    ch = res["legs"]["G"]["chosen"]
    g, h = series[f"G_{ch}"], series[f"H_{ch}"]
    hp = overlay_paired_gain(g[m], h[m])
    hper = {k: rc.sharpe(h[v]) - rc.sharpe(g[v]) for k, v in masks.items()}
    res["H_vs_G"] = dict(variant=ch, paired=hp, period_gains=hper, H_replaces_G=bool(hp["sharpe"]["p_gain_le_0"] <= 0.10 and min(hper.values()) >= 0))
    for leg in ("G", "H"):
        res["legs"][leg]["cap1_sharpe_cost_gt_030"] = bool(res["legs"][leg]["IDEAL"]["sharpe"] - res["legs"][leg]["L300_CAP1"]["sharpe"] > 0.30)
    if ledger:
        commit, dirty = _git()
        for leg in ("G", "H"):
            r = res["legs"][leg]
            append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=f"{leg}_300", family="g300_sizing_v1", source="sizing",
                                       plan=PLAN, code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=1,
                                       posthoc=False, trades=None, sharpe=round(r[r["chosen"]]["sharpe"], 2), p=None, q=None, dsr=None,
                                       status="MEASURED", flags=["SIZING_OF_G", "DATA_SEEN"]))
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/g300_sizing.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(series)[m.to_numpy()].to_csv(out / "raw/g300_sizing_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print(json.dumps(r, indent=1, default=lambda o: round(o, 4) if isinstance(o, float) else str(o)))
