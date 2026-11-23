"""XSM parameter grid (PBO / plateau / DSR, walk-forward and CPCV descriptive) + H + 0.5 x XSM Monte Carlo.

Plan: analysis/reports/xsm_robust_20261123/PLAN_xsm_robust.md (commit 49badcd3, before results).
Weights: a numpy copy of binance_alts_study.build_xs_momentum_weights (checked equal to it on two configurations at run time).
Usage: py tools/xsm_robust.py [--no-ledger]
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
import binance_alts_study as bas  # noqa: E402
import research_core as rc  # noqa: E402
import xsm_full_universe as xfu  # noqa: E402

PLAN = "analysis/reports/xsm_robust_20261123/PLAN_xsm_robust.md"
OUT = ROOT / "analysis/reports/xsm_robust_20261123"
MODES, KS, WDS = ("7D", "14D", "7_21"), range(2, 9), range(7)
SEED = 20261123


def scores(close, elig):
    r1 = close.pct_change(fill_method=None)
    sig = r1.rolling(30, min_periods=20).std()
    r7, r14, r21 = (close.pct_change(n, fill_method=None) / sig for n in (7, 14, 21))

    def z(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)

    out = {"7D": r7, "14D": r14, "7_21": 0.5 * z(r7.where(elig)) + 0.5 * z(r21.where(elig))}
    return {m: s.where(elig & np.isfinite(s)) for m, s in out.items()}


def weights(score, close, k, wd):
    S, gone_all = score.to_numpy(float), close.isna().to_numpy()
    W = np.zeros_like(S)
    cur = np.zeros(S.shape[1])
    for i, d in enumerate(close.index):
        if d.weekday() == wd:
            row = S[i]
            ok = np.where(~np.isnan(row))[0]
            cur = np.zeros(S.shape[1])
            if len(ok) >= 2 * k + 4:
                v = row[ok]
                top = ok[np.argsort(-v, kind="stable")[:k]]
                bot = ok[np.argsort(v, kind="stable")[:k]]
                cur[top], cur[bot] = 1.0 / (2 * k), -1.0 / (2 * k)
        else:
            g = gone_all[i] & (cur != 0)
            if g.any():
                cur = cur.copy()
                cur[g] = 0.0
        W[i] = cur
    return pd.DataFrame(W, index=close.index, columns=close.columns)


def stationary_paths(n, horizon, reps, mean_block, rng):
    """Index matrix (reps x horizon) of a circular stationary bootstrap."""
    idx = np.empty((reps, horizon), int)
    idx[:, 0] = rng.integers(0, n, reps)
    new = rng.random((reps, horizon)) < 1.0 / mean_block
    jump = rng.integers(0, n, (reps, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def path_stats(R):
    eq = np.cumprod(1 + R, axis=1)
    dd = (eq / np.maximum.accumulate(np.maximum(eq, 1.0), axis=1) - 1).min(axis=1)
    ret = eq[:, -1] - 1
    q = lambda a, p: round(float(np.percentile(a, p) * 100), 1)  # noqa: E731
    return dict(p_neg=round(float((ret < 0).mean()), 3), ret_p5=q(ret, 5), ret_p50=q(ret, 50), ret_p95=q(ret, 95),
                dd_p50=q(dd, 50), dd_p95=q(dd, 5), dd_p99=q(dd, 1))


def monte_carlo(H, X, reps=10_000):
    rng = np.random.default_rng(SEED)
    out = {}
    for hz in (91, 182):
        idx = stationary_paths(len(H), hz, reps, 14, rng)
        for sc, f in (("real", 1.0), ("half_mean", 0.5), ("zero_mean", 0.0)):
            x = X - (1 - f) * X.mean()
            out[f"{hz}d_{sc}"] = dict(portfolio=path_stats(H[idx] + 0.5 * x[idx]), xsm_sleeve=path_stats(0.5 * x[idx]), h_only=path_stats(H[idx]))
    return out


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    panel = xfu.load_panel()
    close, qvol, fund = panel["close"], panel["qvol"], panel["fund_sum"]
    days = close.index
    mask = (days >= rc.SEL0) & (days < rc.END)
    elig = bas.eligible_mask(close, qvol, min_vol=bas.MIN_MED_VOL_USD)
    sc = scores(close, elig)
    for m, k in (("7D", 4), ("7_21", 3)):  # equality with the original builder
        ref = bas.build_xs_momentum_weights(close, elig, m, k=k, rebal_weekday=6)
        assert np.allclose(ref.to_numpy(), weights(sc[m], close, k, 6).to_numpy()), (m, k)
    cols = {}
    for m in MODES:
        for k in KS:
            for wd in WDS:
                cols[f"{m}_K{k}_W{wd}"] = bas.simulate_xs_weights(close, fund, weights(sc[m], close, k, wd))[0][mask]
    M = pd.DataFrame(cols)
    base = "7D_K4_W6"
    shp = M.apply(rc.sharpe)
    res = dict(plan=PLAN, n_configs=M.shape[1], base_sharpe=round(float(shp[base]), 2))
    res["grid_sharpe"] = {c: round(float(v), 2) for c, v in shp.items()}
    res["grid_summary"] = dict(median=round(float(shp.median()), 2), p10=round(float(shp.quantile(0.1)), 2), p90=round(float(shp.quantile(0.9)), 2),
                               share_gt_1=round(float((shp > 1).mean()), 3), share_gt_0=round(float((shp > 0).mean()), 3),
                               rank_of_base=int((shp > shp[base]).sum()) + 1,
                               by_mode={m: round(float(shp[[c for c in shp.index if c.startswith(m + "_K")]].median()), 2) for m in MODES},
                               by_k={k: round(float(shp[[c for c in shp.index if f"_K{k}_" in c]].median()), 2) for k in KS},
                               by_weekday={wd: round(float(shp[[c for c in shp.index if c.endswith(f"_W{wd}")]].median()), 2) for wd in WDS})
    pbo = rc.pbo_cscv(M.to_numpy(), S=16)
    wd_med = float(np.median([shp[f"7D_K4_W{wd}"] for wd in WDS]))
    k_med = float(np.median([shp[f"7D_K{k}_W6"] for k in (3, 4, 5, 6)]))
    ledger_n = sum(1 for ln in (ROOT / "analysis/reports/trial_ledger.jsonl").read_text(encoding="utf-8").splitlines() if '"name": "XSM' in ln)
    n_trials = M.shape[1] + ledger_n
    daily_sr = M.mean() / M.std()
    dsr = rc.dsr(M[base], n_trials, float(daily_sr.std()))
    res["primary"] = dict(pbo=round(pbo["pbo"], 3), pbo_pass=pbo["pbo"] <= 0.25,
                          plateau_weekday_median=round(wd_med, 2), plateau_k_median=round(k_med, 2), plateau_pass=wd_med >= 1.0 and k_med >= 1.0,
                          dsr=round(dsr, 3), dsr_n_trials=n_trials, dsr_pass=dsr >= 0.90)
    p = res["primary"]
    npass = sum([p["pbo_pass"], p["plateau_pass"], p["dsr_pass"]])
    res["weight_rule"] = "XSM_1.0_ALLOWED_AFTER_PAPER" if npass == 3 else ("XSM_ZERO_WEIGHT_WATCH" if pbo["pbo"] > 0.5 else "XSM_CAPPED_0.5")
    # descriptive walk-forward: yearly reselection on an expanding window
    wf, picks = [], {}
    for y in (2023, 2024, 2025, 2026):
        t0 = pd.Timestamp(f"{y}-01-01", tz="UTC")
        best = M[M.index < t0].apply(rc.sharpe).idxmax()
        picks[y] = best
        wf.append(M.loc[(M.index >= t0) & (M.index < pd.Timestamp(f"{y + 1}-01-01", tz="UTC")), best])
    wf = pd.concat(wf)
    fixed = M.loc[wf.index, base]
    res["walk_forward"] = dict(picks=picks, wf_sharpe=round(rc.sharpe(wf), 2), fixed_base_sharpe=round(rc.sharpe(fixed), 2),
                               wf_yearly={y: round(rc.sharpe(wf[wf.index.year == y]), 2) for y in picks},
                               fixed_yearly={y: round(rc.sharpe(fixed[fixed.index.year == y]), 2) for y in picks})
    try:
        cp = rc.cpcv_select(M.to_numpy(), n_folds=10, n_test_folds=2)
        top = np.argsort(-cp["picks"])[:5]
        res["cpcv"] = dict(path_sharpe_median=round(float(np.median(cp["path_sharpes"])), 2), path_sharpe_min=round(float(cp["path_sharpes"].min()), 2),
                           path_sharpe_max=round(float(cp["path_sharpes"].max()), 2), top_picks={M.columns[i]: int(cp["picks"][i]) for i in top})
    except ImportError as e:
        res["cpcv"] = f"skipped: {e}"
    # Monte Carlo on hold-day series
    stk = pd.read_csv(ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)
    xs = pd.read_csv(ROOT / "analysis/reports/xsm_stops_20261123/raw/xsm_stops_daily.csv", index_col=0, parse_dates=True)
    for d in (stk, xs):
        if d.index.tz is None:
            d.index = d.index.tz_localize("UTC")
    ev = pd.date_range(rc.SEL0, rc.END - pd.Timedelta(days=1), freq="D", tz="UTC")
    H = stk["H"].reindex(ev).fillna(0.0).to_numpy()
    X = xs["STOP50_M1"].reindex(ev).fillna(0.0).to_numpy()
    mc = monte_carlo(H, X)
    res["monte_carlo"] = mc
    r5 = lambda v: float(np.floor(v / 5) * 5)  # noqa: E731  round the (negative) threshold down to a 5-point step
    res["kill"] = dict(xsm_sleeve_dd_pct=r5(mc["182d_real"]["xsm_sleeve"]["dd_p99"]), portfolio_alarm_dd_pct=r5(mc["182d_real"]["portfolio"]["dd_p99"]))
    xser = pd.Series(X)
    T, sr, sk, ku = rc._moments(xser)
    res["min_trl_days_xsm"] = round(rc.min_trl(sr, sk, ku), 0)
    T2, sr2, sk2, ku2 = rc._moments(pd.Series(H + 0.5 * X))
    res["min_trl_days_portfolio"] = round(rc.min_trl(sr2, sk2, ku2), 0)
    wmax = float(weights(sc["7D"], close, 4, 6).abs().max().max())
    res["shock_4x_short"] = dict(leg_weight_xsm=wmax, portfolio_points=round(0.5 * wmax * (0.50 + 0.0316 + bas.TAKER_SIDE) * 100, 2),
                                 without_stop_points=round(0.5 * wmax * 3.0 * 100, 2))
    OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/xsm_robust.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    M.to_parquet(OUT / "raw/grid_daily.parquet")
    if not a.no_ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name="XSM_GRID_PBO", family="xsm_robust_v1",
                                   source="parameter_grid", plan=PLAN, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                                   commit=commit, tool_dirty=dirty, hold=7, posthoc=True, trades=None, sharpe=res["base_sharpe"], p=None, q=None,
                                   dsr=res["primary"]["dsr"], status=res["weight_rule"], flags=["DATA_SEEN", "ROBUSTNESS"]))
    print(json.dumps({k: v for k, v in res.items() if k != "grid_sharpe"}, indent=1, default=str))


if __name__ == "__main__":
    main()
