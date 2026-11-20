"""F1 + E2 Hyperliquid notional rule on BTC / ETH / SOL (plan analysis/reports/hl_alt_crowd_20261119/PLAN_f1_e2_majors.md).

Decision day D uses the Hyperliquid snapshot of D - 2 (the archive publishes ~35 h late). Outcomes only to 2026-10-14 (research_core F1 book end);
the frozen forward test (2026-10-15 onward) is never touched.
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
import hl_alt_crowd as hc  # noqa: E402
import hl_alt_episodes as he  # noqa: E402
import research_core as rc  # noqa: E402

COINS = ("BTC", "ETH", "SOL")
OUT = hc.OUT
AGREE, LAG_DAYS, STACK = 0.5, 2, 0.5
FORWARD_START = pd.Timestamp("2026-10-15", tz="UTC")
PLAN = "analysis/reports/hl_alt_crowd_20261119/PLAN_f1_e2_majors.md"


def hl_z(P):
    """zE per coin on the daily calendar grid, indexed by decision day (snapshot day + LAG_DAYS)."""
    P = P[P["market"].isin(COINS)]
    sl, ss = hc.wide(P, "sl"), hc.wide(P, "ss")
    z = ((sl - ss) / (sl + ss)).apply(hc.zscore)
    z.index = pd.to_datetime(z.index, unit="ms", utc=True)
    z = z.shift(LAG_DAYS, freq="D")
    return z


def state(w, z, thr=AGREE):
    """+1 agree (Hyperliquid contrarian side = F1 side), -1 conflict, 0 neutral / unknown / F1 flat."""
    d, h = np.sign(w), -np.sign(z)
    strong = z.abs() >= thr
    out = pd.Series(0, index=w.index)
    out[(d != 0) & strong & (h == d)] = 1
    out[(d != 0) & strong & (h == -d)] = -1
    return out


def variant(name, w, z):
    st = state(w, z)
    if name == "C1":
        return w.where(st != -1, 0.0)
    if name == "C2":
        return w * st.map({1: 1.5, -1: 0.5, 0: 1.0})
    if name == "C3":
        ok = pd.DataFrame({"x": z.notna()})
        e = he.episodes(z.to_frame("x"), ok)["x"] * STACK
        return w + e.reindex(w.index).fillna(0.0)
    raise ValueError(name)


def run(out=OUT, ledger=True):
    import f1_fund_oi as fo
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    Z = hl_z(pd.read_parquet(OUT / "raw/panel.parquet"))
    W = {s: rc.crowd_targets(s, 0.75).reindex(L.days).fillna(0.0) for s in COINS}
    zd = {s: Z[s].reindex(L.days) for s in COINS}
    base, _ = fo.book(W)
    start = min(zd[s].first_valid_index() for s in COINS)
    end = rc.END
    assert end < FORWARD_START
    m = (base.index >= start) & (base.index < end)
    days = base.index[m]
    cut = days[len(days) // 2]
    res = dict(plan=PLAN, window=[str(start.date()), str(end.date())], half_cut=str(cut.date()), lag_days=LAG_DAYS)

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), max_dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    res["F1"] = raw(base[m])
    # descriptive: F1 daily return per coin by state
    desc = {}
    _, per = fo.book(W)
    for s in COINS:
        st = state(W[s], zd[s])
        r = per[s].reindex(days).fillna(0.0)
        stt = st.reindex(days)
        desc[s] = {k: dict(days=int((stt == v).sum()), mean_bps=float(r[stt == v].mean() * 1e4) if (stt == v).any() else None)
                   for k, v in (("agree", 1), ("conflict", -1), ("neutral", 0))}
        desc[s]["f1_active_days"] = int((W[s].reindex(days) != 0).sum())
    res["by_state"] = desc
    series, ps = {}, []
    for n in ("C1", "C2", "C3"):
        V = {s: variant(n, W[s], zd[s]) for s in COINS}
        v, _ = fo.book(V)
        series[n] = v
        g = overlay_paired_gain(base[m], v[m])
        h1 = rc.sharpe(v[m & (base.index < cut)]) - rc.sharpe(base[m & (base.index < cut)])
        h2 = rc.sharpe(v[m & (base.index >= cut)]) - rc.sharpe(base[m & (base.index >= cut)])
        res[n] = dict(raw(v[m]), paired=g, gain_half1=h1, gain_half2=h2,
                      raw_diff_pct=res_raw_diff(base[m], v[m]), gross_mean=float(np.mean([V[s].abs().reindex(days).mean() for s in COINS])))
        ps.append(g["sharpe"]["p_gain_le_0"])
    q = hc.bh(ps)
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for n, qq in zip(("C1", "C2", "C3"), q):
        r = res[n]
        r["q"] = qq
        r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and r["raw_diff_pct"] > 0 and r["gain_half1"] >= 0
                                         and r["gain_half2"] >= 0 and qq <= 0.20) else "RED"
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=f"F1_E2_{n}", family="f1_e2_majors_v1", source="crowd_positioning", plan=PLAN,
                                       code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16] + n, commit=commit, tool_dirty=dirty,
                                       hold=1, posthoc=True, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"],
                                       q=round(qq, 4), dsr=None, status=r["status"], flags=["OVERLAY_OF_F1", "SECOND_LOOK_S3B", "ONE_YEAR_WINDOW"]))
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_e2_majors.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, **series))[m].to_csv(out / "raw/f1_e2_majors_daily.csv")
    return res


def res_raw_diff(a, b):
    return float(((1 + b).prod() - (1 + a).prod()) * 100)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print(json.dumps({k: r[k] for k in ("window", "half_cut", "F1", "by_state")}, indent=1, default=float))
    for n in ("C1", "C2", "C3"):
        x = r[n]
        print(n, x["status"], "total %.1f%% (diff %+.1f pp) DD %.1f Sharpe %.2f gain %.2f P %.3f q %.3f halves %+.2f/%+.2f gross %.2f" % (
            x["total_pct"], x["raw_diff_pct"], x["max_dd_pct"], x["sharpe"], x["paired"]["sharpe"]["gain"], x["paired"]["sharpe"]["p_gain_le_0"],
            x["q"], x["gain_half1"], x["gain_half2"], x["gross_mean"]))
