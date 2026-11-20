"""ETF flow as an F1 layer (plan analysis/reports/f1_context_audit_20261120/PLAN_f1_etf.md).

When spot-ETF net flow (last 5 reported days, z) is on the crowd's side, F1 trades that coin-day at half size. SOL has no ETF (multiplier 1).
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
PLAN = "analysis/reports/f1_context_audit_20261120/PLAN_f1_etf.md"
COINS = ("BTC", "ETH", "SOL")
ETF = {"BTC": "bitcoin", "ETH": "ethereum"}
W0, BSPLIT, W1 = pd.Timestamp("2024-01-12", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
HALF = 0.5


def etf_z(e, n=5, win=60, mn=30):
    """e: daily flows indexed by known time -> z of the n-day sum against the previous `win` sums."""
    s = e.rolling(n).sum()
    past = s.shift(1).rolling(win, min_periods=mn)
    return (s - past.mean()) / past.std()


def at_decision(z, days, max_age=pd.Timedelta(days=4)):
    """Last value known at each decision time (no carry beyond max_age)."""
    return z.dropna().reindex(days, method="ffill", tolerance=max_age)


def resid_causal(y, x, win=120, mn=60):
    """y - (a + b x) with a, b fitted on the previous `win` rows where both exist (row itself excluded)."""
    out = pd.Series(np.nan, index=y.index)
    ok = y.notna() & x.notna()
    Y, X = y.to_numpy(float), x.to_numpy(float)
    idx = np.flatnonzero(ok.to_numpy())
    for k, i in enumerate(idx):
        prev = idx[max(0, k - win):k]
        if len(prev) < mn:
            continue
        b, a = np.polyfit(X[prev], Y[prev], 1)
        out.iloc[i] = Y[i] - (a + b * X[i])
    return out


def multiplier(w, score):
    """0.5 where sign(score) equals the crowd's side (-sign(w)), else 1."""
    crowd = -np.sign(w)
    on_crowd = (w != 0) & score.notna() & (np.sign(score) == crowd) & (crowd != 0)
    return pd.Series(np.where(on_crowd, HALF, 1.0), index=w.index), on_crowd


def run(out=OUT, ledger=True):
    import agent_flow_cache as af
    import f1_fund_oi as fo
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    r7 = {s: (lambda c: c / c.shift(7) - 1)(L.fr[s]["close"].reindex(days)) for s in COINS}
    zE = {s: at_decision(etf_z(af.etf_daily(ETF[s])), days) for s in ETF}
    zR = {s: resid_causal(zE[s], r7[s]) for s in ETF}
    scores = dict(P={s: zE.get(s) for s in COINS}, S1={s: zR.get(s) for s in COINS}, PRICE={s: r7[s] if s in ETF else None for s in COINS})
    base, per = fo.book(W)
    m = (base.index >= W0) & (base.index < W1)
    mA, mB = m & (base.index < BSPLIT), m & (base.index >= BSPLIT)
    res = dict(plan=PLAN, window=[str(W0.date()), str((W1 - pd.Timedelta(days=1)).date())], split=str(BSPLIT.date()))

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    res["F1"] = raw(base[m])
    md = (days >= W0) & (days < W1)
    gross_base = np.mean([W[s][md].abs().mean() for s in COINS])
    series, ps = {}, {}
    for name, sc in scores.items():
        V, states = {}, {}
        for s in COINS:
            if sc[s] is None:
                V[s] = W[s]
                continue
            mult, on = multiplier(W[s], sc[s])
            V[s] = W[s] * mult
            act = (W[s] != 0) & sc[s].notna() & pd.Series(md, index=days)
            r = per[s].reindex(days).fillna(0.0)
            states[s] = dict(f1_days=int(act.sum()), on_crowd_share=float(on[act].mean()) if act.any() else None,
                             mean_bps_on_crowd=float(r[act & on].mean() * 1e4) if (act & on).any() else None,
                             mean_bps_other=float(r[act & ~on].mean() * 1e4) if (act & ~on).any() else None)
        v, _ = fo.book(V)
        series[name] = v
        g = overlay_paired_gain(base[m], v[m])
        gross_v = np.mean([V[s][md].abs().mean() for s in COINS])
        k = gross_base / gross_v
        res[name] = dict(raw(v[m]), states=states, paired=g, gain_A=rc.sharpe(v[mA]) - rc.sharpe(base[mA]), gain_B=rc.sharpe(v[mB]) - rc.sharpe(base[mB]),
                         gross_ratio=float(gross_v / gross_base), equal_gross=raw(v[m] * k))
        ps[name] = g["sharpe"]["p_gain_le_0"]
    q = dict(zip(("P", "S1"), __import__("hl_alt_crowd").bh([ps["P"], ps["S1"]])))
    twin = res["PRICE"]["paired"]["sharpe"]["gain"]
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name in ("P", "S1"):
        r = res[name]
        r["q"] = q[name]
        r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and r["gain_A"] >= 0 and r["gain_B"] >= 0
                                         and r["paired"]["sharpe"]["gain"] > twin and q[name] <= 0.20) else "RED"
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=f"F1_ETF_{name}", family="f1_etf_v1", source="flow_context", plan=PLAN,
                                       code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16] + name, commit=commit, tool_dirty=dirty,
                                       hold=1, posthoc=True, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"],
                                       q=round(q[name], 4), dsr=None, status=r["status"], flags=["OVERLAY_OF_F1", "SEEN_COMPONENTS"]))
    # descriptive: ETF z vs past 7-day return
    res["corr_etf_r7"] = {s: float(zE[s].corr(r7[s], method="spearman")) for s in ETF}
    # G sizing (descriptive)
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)
    res["G"] = {"G": raw((base * dvt)[m]), **{f"G_{k}": raw((series[k] * dvt)[m]) for k in series}}
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_etf.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, **series))[m].to_csv(out / "raw/f1_etf_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print("F1", {k: round(v, 2) for k, v in r["F1"].items()}, "corr etf~r7", {k: round(v, 2) for k, v in r["corr_etf_r7"].items()})
    for n in ("P", "S1", "PRICE"):
        x = r[n]
        print(n, x.get("status", "-"), "total %.1f%% DD %.1f Sharpe %.2f gain %.3f P %.3f A %+.3f B %+.3f q %s gross %.3f eqgross Sharpe %.2f total %.1f%%" % (
            x["total_pct"], x["dd_pct"], x["sharpe"], x["paired"]["sharpe"]["gain"], x["paired"]["sharpe"]["p_gain_le_0"], x["gain_A"], x["gain_B"],
            round(x.get("q", float("nan")), 3), x["gross_ratio"], x["equal_gross"]["sharpe"], x["equal_gross"]["total_pct"]))
        for s, st in x["states"].items():
            print("   ", s, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items()})
    print("G", json.dumps(r["G"], default=lambda o: round(o, 2)))
