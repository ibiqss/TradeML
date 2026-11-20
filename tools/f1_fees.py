"""BTC on-chain fee multiplier on F1 / G (plan analysis/reports/f1_context_audit_20261120/PLAN_f1_fees.md). Same rule as OC_FEES in
tools/crowd_newdata2.py: fee day D usable at D+1, z over 90 observations (min 60), 365-day percentile (min 120), 0.5 / 1 / 1.5 at 1/3 / 2/3.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

OUT = ROOT / "analysis/reports/f1_context_audit_20261120"
PLAN = "analysis/reports/f1_context_audit_20261120/PLAN_f1_fees.md"
FEES = ROOT / "data/snapshots/newdata2_20261016/onchain/btc_transaction_fees_usd_daily.parquet"
COINS = ("BTC", "ETH", "SOL")
DAY = pd.Timedelta(days=1)


def dz(x, win=90, minp=60):
    return (x - x.rolling(win, min_periods=minp).mean()) / x.rolling(win, min_periods=minp).std()


def asof(series, days):
    s = series.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(days)).ffill().reindex(days)


def pct(x):
    return x.rolling(365, min_periods=120).rank(pct=True)


def mult(p):
    return pd.Series(np.where(p <= 1 / 3, 0.5, np.where(p >= 2 / 3, 1.5, 1.0)), index=p.index).where(p.notna(), 1.0)


def fee_mult(days, path=FEES):
    o = pd.read_parquet(path)
    v = pd.Series(o["transaction_fees_usd"].astype(float).to_numpy(), index=pd.to_datetime(o["timestamp"], utc=True).dt.floor("D") + DAY)
    return mult(pct(asof(dz(v), days)))


def shift_mult(m, k):
    """Circular shift of the multiplier series by k rows (index kept)."""
    return pd.Series(np.roll(m.to_numpy(), k), index=m.index)


def run(out=OUT, ledger=True, n_shift=300, seed=7):
    import f1_fund_oi as fo
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    fm = fee_mult(days)
    vz = L.fr["BTC"]["volume_z"].rolling(24, min_periods=12).mean().reindex(days)  # BTC volume z known at decision
    vm = mult(pct(vz))
    base, per = fo.book(W)
    m = (base.index >= rc.SEL0) & (base.index < rc.END)
    md = pd.Series((days >= rc.SEL0) & (days < rc.END), index=days)
    masks = dict(half1=m & (base.index < rc.HALF), half2=m & (base.index >= rc.HALF) & (base.index < rc.SEL1), test=m & (base.index >= rc.SEL1))
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    def scaled(mm):
        V = {s: W[s] * mm for s in COINS}
        v, _ = fo.book(V)
        return V, v

    def gain(v):
        return rc.sharpe(v[m]) - rc.sharpe(base[m])

    VF, fee = scaled(fm)
    _, vol = scaled(vm)
    res = dict(plan=PLAN, F1=raw(base[m]), F1_periods={k: rc.sharpe(base[v]) for k, v in masks.items()})
    for n, v in (("FEE", fee), ("VOL_TWIN", vol)):
        res[n] = dict(raw(v[m]), paired=overlay_paired_gain(base[m], v[m]), gains={k: rc.sharpe(v[mk]) - rc.sharpe(base[mk]) for k, mk in masks.items()})
    rng = np.random.default_rng(seed)
    ks = rng.integers(60, len(days) - 60, n_shift)
    g0 = gain(fee)
    gs = [gain(scaled(shift_mult(fm, int(k)))[1]) for k in ks]
    res["FEE"]["p_shift"] = float(np.mean(np.array(gs) >= g0))
    res["FEE"]["shift_gain_mean"] = float(np.mean(gs))
    # descriptives
    res["mult_share"] = {str(k): float((fm[md] == k).mean()) for k in (0.5, 1.0, 1.5)}
    res["corr_fee_vol_mult"] = float(fm[md].corr(vm[md]))
    act = {s: (W[s] != 0) & md for s in COINS}
    res["f1_bps_by_mult"] = {s: {str(k): float(per[s].reindex(days)[act[s] & (fm == k)].mean() * 1e4) for k in (0.5, 1.0, 1.5)} for s in COINS}
    yrs = sorted(set(base.index[m].year))
    res["yearly_sharpe"] = {str(y): dict(F1=rc.sharpe(base[m & (base.index.year == y)]), FEE=rc.sharpe(fee[m & (fee.index.year == y)])) for y in yrs}
    diff = (fee - base)[m]
    top = diff.sort_values().index[-5:]
    keep = m & ~base.index.isin(top)
    res["gain_without_best5"] = float(rc.sharpe(fee[keep]) - rc.sharpe(base[keep]))
    G, DXG = base * dvt, fee * dvt
    res["G"] = dict(G=raw(G[m]), DXG=raw(DXG[m]), G_periods={k: rc.sharpe(G[v]) for k, v in masks.items()},
                    DXG_periods={k: rc.sharpe(DXG[v]) for k, v in masks.items()})
    dv = dvt.reindex(days).fillna(1.0)
    gross = sum(VF[s].abs() for s in COINS) * dv / 3  # the book scales every coin by 1/3
    gross_g = sum(W[s].abs() for s in COINS) * dv / 3
    res["gross"] = dict(DXG_mean=float(gross[md].mean()), DXG_max=float(gross[md].max()), DXG_share_gt1=float((gross[md] > 1).mean()),
                        G_mean=float(gross_g[md].mean()), G_max=float(gross_g[md].max()), G_share_gt1=float((gross_g[md] > 1).mean()))
    r = res["FEE"]
    r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and min(r["gains"].values()) >= 0
                                     and r["paired"]["sharpe"]["gain"] > res["VOL_TWIN"]["paired"]["sharpe"]["gain"] and r["p_shift"] <= 0.10) else "RED"
    if ledger:
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name="F1_FEES", family="f1_fees_v1", source="onchain",
                                   plan=PLAN, code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=1,
                                   posthoc=False, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"], q=None, dsr=None,
                                   status=r["status"], flags=["OVERLAY_OF_F1", "DATA_SEEN_ON_M"]))
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_fees.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, FEE=fee, VOL=vol, G=G, DXG=DXG, fee_mult=fm.reindex(base.index)))[m].to_csv(out / "raw/f1_fees_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print(json.dumps({k: v for k, v in r.items() if k != "plan"}, indent=1, default=lambda o: round(o, 3)))
