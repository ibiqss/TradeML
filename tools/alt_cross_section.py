"""Cross-sectional relative crowding, market-neutral, 16 coins (BTC/ETH/SOL + 13 alts).

Plan: analysis/strategy_factory/ideas/alt_program_20261015/PLAN_cross_section.md, written before results.
Usage: python tools/alt_cross_section.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import alt_program as ap  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
from research.validation.staged_gates import newey_west_se  # noqa: E402

SEL, TEST, L3W = ap.SEL, ap.TEST, ap.L3W
HALF = pd.Timestamp("2024-07-01", tz="UTC")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    b = ap.build()
    days, frames, base = b["days"], b["frames"], b["base"]
    coins = list(frames)
    Z = pd.DataFrame({s: frames[s]["z24"].reindex(days) for s in coins})
    C = pd.DataFrame({s: frames[s]["close"].reindex(days) for s in coins})
    R = C.pct_change(fill_method=None)
    beta = pd.DataFrame({s: R[s].rolling(60, min_periods=30).cov(R["BTC"]) / R["BTC"].rolling(60, min_periods=30).var() for s in coins})
    valid = Z.notna() & C.notna()
    rank = Z.where(valid).rank(axis=1, ascending=True)
    n = valid.sum(axis=1)

    def weights(k, beta_neutral):
        longs = rank.le(k)
        shorts = rank.ge((n - k + 1).values[:, None])
        w = longs.astype(float) - shorts.astype(float)
        w = w.where(n >= 2 * k, 0.0)
        if not beta_neutral:
            return w / (2 * k)
        bl = (beta.where(longs)).sum(axis=1)
        bs = (beta.where(shorts)).sum(axis=1)
        lw = longs.astype(float).mul(1 / bl.replace(0, np.nan), axis=0)
        sw = shorts.astype(float).mul(1 / bs.replace(0, np.nan), axis=0)
        w = (lw - sw).fillna(0.0)
        return w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    p3 = pd.concat([ce.coin_book(frames[s], pd.Series(base(frames[s]), index=b["grid"]).reindex(days), pd.Series(1 / 3, index=days), "taker", None)[0]
                    for s in ap.REF], axis=1).fillna(0).sum(axis=1)
    base_vol = p3[(p3.index >= SEL[0]) & (p3.index < SEL[1])].std()
    one = pd.Series(1.0, index=days)
    res = dict(schema_version="alt_cross_section_v1", status="SEEN_HISTORY", rules={})
    for name, k, bn in (("XS_K3", 3, False), ("XS_K5", 5, False), ("XS_K3_BETA", 3, True)):
        w = weights(k, bn)
        nets, grosses = [], []
        for s in coins:
            nn, g, _ = ce.coin_book(frames[s], w[s], one, "taker", None)
            nets.append(nn)
            grosses.append(g)
        net = pd.concat(nets, axis=1).fillna(0).sum(axis=1)
        gross = pd.concat(grosses, axis=1).fillna(0).sum(axis=1)
        sel = net[(net.index >= SEL[0]) & (net.index < SEL[1])]
        scale = float(base_vol / sel.std())
        d = pd.DataFrame(dict(net=net * scale, gross=gross * scale))
        m = {p: cm.metrics(d, *wd) for p, wd in (("selection", SEL), ("test", TEST), ("last3m", L3W), ("half1", (SEL[0], HALF)), ("half2", (HALF, TEST[1])))}
        y = sel
        x = p3.reindex(y.index).fillna(0)
        bb = float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))
        e = y - bb * x
        se = newey_west_se(e.to_numpy(), lags=5)
        vs = dict(corr=round(float(y.corr(x)), 3), alpha_pct_per_year=round(float(e.mean() * 365 * scale * 100), 1), alpha_t=round(float(e.mean() / se), 2))
        net_beta = float((w * beta).sum(axis=1)[(days >= SEL[0]) & (days < SEL[1])].mean())
        ok = bool(m["selection"]["sharpe"] >= 0.8 and m["half1"]["total_pct"] > 0 and m["half2"]["total_pct"] > 0 and vs["alpha_t"] >= 1.65)
        res["rules"][name] = dict(scale=round(scale, 3), risk_matched=m, vs_P3_selection=vs, mean_net_beta_selection=round(net_beta, 3), passes=ok)
        print(f"{name:10s} scale {scale:4.2f} beta {net_beta:+.2f} | SEL cagr {m['selection']['cagr_pct']} sh {m['selection']['sharpe']} dd {m['selection']['max_dd_pct']} | "
              f"H1 {m['half1']['total_pct']}% H2 {m['half2']['total_pct']}% | TEST {m['test']['total_pct']}% sh {m['test']['sharpe']} dd {m['test']['max_dd_pct']} | "
              f"L3 {m['last3m']['total_pct']} | vsP3 {vs} | PASS {ok}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "alt_cross_section.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
