"""Unlock short (P1_PRE, T-7 -> T-1, BTC beta hedge) shaped by volatility sizing and a crowded-short skip.

Plan: analysis/reports/unlocks_wave2_20261125/PLAN_unlocks_shape.md (commit 8718f94e, before variant results). Events, prices, funding and the
daily MTM arithmetic come unchanged from tools/unlocks_wave2_study.py; only the per-event scale changes.
Usage: py tools/unlocks_shape.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402
import unlocks_wave2_study as uw  # noqa: E402

PLAN = "analysis/reports/unlocks_wave2_20261125/PLAN_unlocks_shape.md"
OUT = ROOT / "analysis/reports/unlocks_wave2_20261125"
D = pd.Timedelta(days=1)
VOL_REF, CROWD_FUND, POS_W = 0.05, -0.003, 0.25


def features(ev, coin_1d, coin_f):
    sig, fund = [], []
    for _, r in ev.iterrows():
        e0 = pd.Timestamp(r["entry"])
        c = coin_1d[r["coin"]]
        x = c.loc[c.index < e0.normalize(), "close"].pct_change(fill_method=None).dropna().tail(30)
        sig.append(float(x.std()) if len(x) >= 20 else np.nan)
        f = coin_f[r["coin"]]
        fund.append(float(f[(f.index > e0 - 3 * D) & (f.index <= e0)].sum()))
    return pd.Series(sig, index=ev.index), pd.Series(fund, index=ev.index)


def scales(sig, fund):
    v1 = np.minimum(1.0, VOL_REF / sig).fillna(1.0)
    v2 = (fund > CROWD_FUND).astype(float)
    return {"V0": pd.Series(1.0, index=sig.index), "V1_VOLRISK": v1, "V2_CROWDSKIP": v2, "V3_BOTH": v1 * v2}


def combine(standalone, ev, scale):
    """Same concurrency rule as build_daily_mtm_from_events: weight min(0.25, 1 / active events) per day, times the variant scale."""
    days = standalone.index
    active = pd.Series(0, index=days)
    for _, r in ev.iterrows():
        e0, e1 = pd.Timestamp(r["entry"]).normalize(), pd.Timestamp(r["exit"])
        active[(days >= e0) & (days < e1)] += 1
    w = np.minimum(POS_W, 1.0 / active.replace(0, np.nan)).fillna(0.0)
    return (standalone.mul(scale.reindex(standalone.columns).to_numpy(), axis=1).sum(axis=1)) * w


def ev_stats(ev, s):
    k = s > 0
    x = ev.loc[k, "net"] * s[k]
    dt = pd.to_datetime(ev.loc[k, "t"], utc=True)
    t = rc.tstat_clustered(x.to_numpy(), dt.to_numpy(), freq="7D")
    return dict(events=int(k.sum()), mean_bps=round(float(x.mean() * 1e4), 1), median_bps=round(float(x.median() * 1e4), 1), hit=round(float((x > 0).mean()), 3),
                worst_bps=round(float(x.min() * 1e4), 1), t_week=round(float(t), 2), avg_scale=round(float(s[k].mean()), 3),
                fund_bps=round(float((ev.loc[k, "fund_net"] * s[k]).mean() * 1e4), 1),
                by_year={str(y): round(float(g.mean() * 1e4), 1) for y, g in x.groupby(dt.dt.year)})


def mtm_stats(m):
    eq = (1 + m).cumprod()
    return dict(sharpe=round(rc.sharpe(m), 2), dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), total_pct=round(float(eq.iloc[-1] - 1) * 100, 1),
                sel=round(rc.sharpe(m[m.index < rc.SEL1]), 2), test=round(rc.sharpe(m[m.index >= rc.SEL1]), 2))


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    ev = pd.read_csv(OUT / "raw/events_wave2.csv")
    ev = ev[ev["rule"] == "P1_PRE"].reset_index(drop=True)
    ev["delisted"] = ev["delisted"].astype(bool)
    coins = sorted(ev["coin"].unique())
    coin_1d = {c: uw.load_daily_ohlcv(c) for c in coins}
    coin_f = {c: uw.load_funding_rounded(c) for c in coins}
    h_1d, h_f = uw.load_daily_ohlcv("BTC"), uw.load_funding_rounded("BTC")
    standalone = pd.DataFrame({i: uw.build_daily_mtm_from_events(ev.loc[[i]], coin_1d, coin_f, h_1d, h_f, pos_weight=1.0) for i in ev.index})
    ref = uw.build_daily_mtm_from_events(ev, coin_1d, coin_f, h_1d, h_f, pos_weight=POS_W)
    sig, fund = features(ev, coin_1d, coin_f)
    S = scales(sig, fund)
    res = dict(plan=PLAN, events=len(ev), sigma30_median=round(float(sig.median()), 4), crowd_skipped=int((S["V2_CROWDSKIP"] == 0).sum()))
    mtm = {k: combine(standalone, ev, s) for k, s in S.items()}
    res["parity_V0_vs_original_mtm"] = round(float((mtm["V0"] - ref).abs().max()), 10)
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain
    for k, s in S.items():
        c = rc.contribution(mtm[k])
        res[k] = dict(event=ev_stats(ev, s), mtm=mtm_stats(mtm[k]), F1_add=c["add"].get("CROWD_F1"), corr_F1=c["corr"].get("CROWD_F1"))
        if k != "V0":
            res[k]["paired_vs_V0"] = overlay_paired_gain(mtm["V0"], mtm[k])["sharpe"]
    v0 = res["V0"]
    ok = {}
    for k in ("V1_VOLRISK", "V2_CROWDSKIP", "V3_BOTH"):
        r = res[k]
        ok[k] = bool(r["mtm"]["dd_pct"] >= v0["mtm"]["dd_pct"] + 10 and r["mtm"]["sharpe"] >= v0["mtm"]["sharpe"]
                     and r["F1_add"]["with_candidate"][1] >= v0["F1_add"]["with_candidate"][1])
    passed = [k for k in ok if ok[k]]
    res["decision"] = dict(passed=ok, primary=max(passed, key=lambda k: res[k]["mtm"]["dd_pct"]) if passed else "V0")
    OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/unlocks_shape.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(mtm).to_csv(OUT / "raw/unlocks_shape_mtm.csv")
    if not a.no_ledger:
        commit, dirty = _git()
        for k in ("V1_VOLRISK", "V2_CROWDSKIP", "V3_BOTH"):
            append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=f"UNLOCK_SHAPE_{k}", family="unlocks_shape_v1",
                                       source="token_unlock", plan=PLAN, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], commit=commit,
                                       tool_dirty=dirty, hold=6, posthoc=True, trades=res[k]["event"]["events"], sharpe=res[k]["mtm"]["sharpe"], p=None, q=None,
                                       dsr=None, status="PRIMARY" if res["decision"]["primary"] == k else "SHADOW", flags=["DATA_SEEN"]))
    print(json.dumps(res, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
