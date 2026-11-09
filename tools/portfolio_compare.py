"""Portfolio construction comparison (ARCHITECTURE.md phase P1 tooling): allocation methods with walk-forward weights, cost of risk reduction, historical stress, real net exposure, shock scenarios.

Baseline M0 is equal risk. An alternative beats M0 only with: paired bootstrap P(Sharpe gain <= 0) <= 0.10, BH q <= 0.20 over the alternatives, gain >= 0 before and inside the test period, gain > 0 with doubled rebalancing cost.
Weights are refit at each month start on earlier days only (expanding, at least 365 days). Rebalancing pays 5 bps per side on the change of each leg's gross position. All portfolios are scaled to 20 % annual volatility for comparison only.
Legs come from research_core (F1, TREND_LONG) or tools/candidates.py by name. A run is evidence only if its plan was committed first.
Usage: python tools/portfolio_compare.py OUT_DIR --legs F1,TREND_LONG,COIL_BREAK [--label NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_study as b  # noqa: E402
import portfolio_inventory as pi  # noqa: E402
import regime_manager as rm  # noqa: E402
import research_eval as ev  # noqa: E402

MIN_TRAIN, CAP, SHRINK = 365, 0.60, 0.50
TARGET_VOL = 0.20
REBAL = 0.0005
START = pd.Timestamp("2023-03-01", tz="UTC")
SHOCKS = (-0.20, -0.40, 0.20, 0.40)
P_MAX, Q_MAX = 0.10, 0.20


# ------------------------------------------------------------------ allocation (pure; S: covariance, returns weights summing to 1)
def shrink_cov(R, a=SHRINK):
    S = np.atleast_2d(np.cov(np.asarray(R, float), rowvar=False))
    return (1 - a) * S + a * np.diag(np.diag(S))


def cap_norm(w, cap=1.0):
    """Non-negative weights summing to 1 with no weight above cap."""
    w = np.clip(np.asarray(w, float), 0.0, None)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    if cap * len(w) < 1:
        raise ValueError("cap too small for the number of legs")
    for _ in range(len(w) + 1):
        over = w > cap + 1e-12
        if not over.any():
            break
        spare = (w[over] - cap).sum()
        w[over] = cap
        room = w < cap - 1e-12
        w[room] += spare * w[room] / w[room].sum()
    return w


def w_equal(S, cap=1.0):
    return np.full(len(S), 1 / len(S))


def w_equal_risk(S, cap=1.0):
    return cap_norm(1 / np.sqrt(np.diag(S)), cap)


def w_min_variance(S, cap=CAP):
    n = len(S)
    x0 = np.full(n, 1 / n)
    scale = np.mean(np.diag(S))
    r = minimize(lambda w: float(w @ S @ w) / scale, x0, jac=lambda w: 2 * S @ w / scale, bounds=[(0.0, max(cap, 1 / n))] * n, constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n))], method="SLSQP", options=dict(maxiter=300, ftol=1e-10))
    return cap_norm(r.x, cap) if r.success else w_equal_risk(S, cap)


def w_risk_budget(S, cap=CAP):
    """Equal risk contribution including correlations, then capped."""
    w = 1 / np.sqrt(np.diag(S))
    w = w / w.sum()
    for _ in range(500):
        rc = w * (S @ w)
        if (rc <= 0).any():
            break
        new = w * np.sqrt(rc.mean() / rc)
        new = new / new.sum()
        if np.abs(new - w).max() < 1e-10:
            w = new
            break
        w = new
    return cap_norm(w, cap)


METHODS = dict(M0_EQUAL_RISK=(w_equal_risk, 1.0), M1_EQUAL_WEIGHT=(w_equal, 1.0), M2_MIN_VARIANCE=(w_min_variance, CAP), M3_RISK_BUDGET=(w_risk_budget, CAP))


def walk_alloc(X, fn, cap, start=START, min_train=MIN_TRAIN):
    """Daily leg weights; refit at each month start on earlier days only."""
    W = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    for m0 in pd.date_range(X.index[0].normalize().replace(day=1), X.index[-1], freq="MS", tz="UTC"):
        tr = X.index < m0
        if m0 < start or tr.sum() < min_train:
            continue
        te = (X.index >= m0) & (X.index < m0 + pd.offsets.MonthBegin(1))
        if te.any():
            W.loc[te] = fn(shrink_cov(X[tr].to_numpy()), cap)
    return W.dropna()


# ------------------------------------------------------------------ risk reduction overlays (pure; multipliers known before the day)
def vol_scale(p):
    """Scale down when trailing 30-day volatility is above its own expanding median; never above 1."""
    v = p.rolling(30, min_periods=20).std().shift(1)
    return (v.expanding(min_periods=120).median() / v).clip(upper=1.0).fillna(1.0)


def stress_halve(market):
    """Half risk on days when the market's 30-day volatility is in the top 20 % of its previous 365 days."""
    rv = market.rolling(30, min_periods=20).std().shift(1)
    pct = b.trailing_pct(rv)
    return pd.Series(np.where(pct.to_numpy() >= 0.8, 0.5, 1.0), index=market.index)


def score_halve(score, threshold=3):
    """Half risk when at least `threshold` of the five stress dimensions are on (market_regime.STRESS_SCORE, known at the decision)."""
    return pd.Series(np.where(score.to_numpy() >= threshold, 0.5, 1.0), index=score.index)


# ------------------------------------------------------------------ stress and exposure (pure)
def worst_windows(market, days=5, n=8):
    """The n worst non-overlapping windows of the market by summed return. Returns (start, end) index labels."""
    roll = market.rolling(days).sum().dropna().sort_values()
    out, used = [], []
    pos = {t: i for i, t in enumerate(market.index)}
    for t in roll.index:
        e = pos[t]
        if all(abs(e - u) >= days for u in used):
            used.append(e)
            out.append((market.index[e - days + 1], t))
        if len(out) == n:
            break
    return out


def exposure_stats(pos):
    """pos: daily signed position per coin (fraction of equity) of the unified portfolio."""
    net, gross = pos.sum(axis=1), pos.abs().sum(axis=1)
    return dict(mean_gross=round(float(gross.mean()), 3), max_gross=round(float(gross.max()), 3), mean_abs_net=round(float(net.abs().mean()), 3), p99_abs_net=round(float(net.abs().quantile(0.99)), 3), max_abs_net=round(float(net.abs().max()), 3), max_single_coin=round(float(pos.abs().max().max()), 3), days_all_same_side=round(float(((pos > 0).all(axis=1) | (pos < 0).all(axis=1)).mean()), 3))


def scenario_losses(pos, shocks=SHOCKS):
    """Loss if every coin moves by the shock at once: worst across history and at the 99th percentile of days, in % of equity."""
    net = pos.sum(axis=1)
    return {f"{s:+.0%}": dict(worst_pct=round(float((net * s).min()) * 100, 2), p01_pct=round(float((net * s).quantile(0.01)) * 100, 2)) for s in shocks}


def decide(rows):
    """rows: {name: {p, gain_pre, gain_test, gain_cost2}}. Adds q and beats_m0."""
    q = b.bh({k: v["p"] for k, v in rows.items()})
    for k, v in rows.items():
        v["q"] = round(q[k], 4)
        v["beats_m0"] = bool(v["p"] <= P_MAX and q[k] <= Q_MAX and v["gain_pre"] >= 0 and v["gain_test"] >= 0 and v["gain_cost2"] > 0)
    return rows


# ------------------------------------------------------------------ study
def leg_weights(ctx, name):
    """Per-coin daily weight (before the 1/3 coin weight) of a named leg."""
    lab, days = ctx.lab, ctx.days
    if name == "F1":
        return {s: lab.w[s].fillna(0.0).where(lab.fr[s]["z24"].reindex(days).abs() >= 0.75, 0.0) for s in ctx.ca.REF}
    if name == "TREND_LONG":
        out = {}
        for s in ctx.ca.REF:
            f = lab.fr[s]
            c = f["close"].reindex(days)
            vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
            out[s] = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        return out
    import candidates as reg
    c = next(x for v in reg.FAMILIES.values() for x in v if x.name == name)
    return {s: b.weights(c.signal(d).reindex(d.index).fillna(0.0), d["size"], c.hold)[0] for s, d in ctx.frames.items()}


def load_legs(ctx, names):
    rc = ctx.rc
    idx = ctx.sl.index[ctx.mask]
    N, E, P = {}, {}, {}
    for k in names:
        W = leg_weights(ctx, k)
        nets, gs = [], []
        for s in ctx.ca.REF:
            n, g, _ = ctx.ce.coin_book(ctx.lab.fr[s], W[s], pd.Series(1 / 3, index=ctx.days), "maker", ctx.lab.wins.get(s))
            nets.append(ctx.s20.win(n, ctx.sr.START, ctx.sr.END))
            gs.append(g)
        N[k] = pd.concat(nets, axis=1).fillna(0).sum(axis=1).reindex(idx).fillna(0.0)
        E[k] = pd.concat(gs, axis=1).fillna(0).sum(axis=1).reindex(idx).fillna(0.0)
        P[k] = pd.DataFrame({s: W[s] / 3 for s in ctx.ca.REF}).reindex(idx).fillna(0.0)
    return pd.DataFrame(N), pd.DataFrame(E), P


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--legs", required=True)
    ap.add_argument("--label", default="portfolio_compare")
    a = ap.parse_args()
    from gate_reeval import paired_gain
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    ctx = ev.Ctx()
    rc = ctx.rc
    names = [x for x in a.legs.split(",") if x]
    X, E, P = load_legs(ctx, names)
    market = ctx.market[ctx.mask]
    res = dict(schema_version="portfolio_compare_v1", legs=names, costs=ctx.costs, sanity_max_diff={k: float((X[k] - ctx.sl[{"F1": "CROWD_F1"}.get(k, k)].reindex(X.index)).abs().max()) for k in names if k in ("F1", "TREND_LONG")})

    def run(W, k=None, rebal=REBAL):
        W2 = W if k is None else W.mul(k.reindex(W.index).fillna(1.0), axis=0)
        return rm.apply(X, W2, E, rebal)

    base_w = {m: walk_alloc(X, fn, cap) for m, (fn, cap) in METHODS.items()}
    runs = {m: (W, None) for m, W in base_w.items()}
    gross0 = run(base_w["M0_EQUAL_RISK"])[0]
    runs["D1_VOL_SCALE"] = (base_w["M0_EQUAL_RISK"], vol_scale(gross0))
    runs["D2_STRESS_HALF"] = (base_w["M0_EQUAL_RISK"], stress_halve(market))
    runs["D3_STRESS_SCORE"] = (base_w["M0_EQUAL_RISK"], score_halve(ctx.dims["STRESS_SCORE"][ctx.mask]))
    nets = {m: run(W, k) for m, (W, k) in runs.items()}
    idx = gross0.index
    scale = {m: TARGET_VOL / math.sqrt(365) / nets[m][0].std() for m in runs}
    scaled = {m: nets[m][0] * scale[m] for m in runs}
    pers = dict(pre=idx < rc.SEL1, test=idx >= rc.SEL1)
    reg = ctx.reg.reindex(idx)

    def card(x):
        return dict(all=pi.profile(x, market.reindex(x.index), rc), pre_sharpe=round(rc.sharpe(x[pers["pre"]]), 2), test_sharpe=round(rc.sharpe(x[pers["test"]]), 2), regime={c: round(float(x[(reg == c).to_numpy()].sum()) * 100, 2) for c in rm.CELLS})
    res["portfolios"] = {m: dict(card(v), rebal_cost_pct=round(float(nets[m][1].sum() * scale[m]) * 100, 3)) for m, v in scaled.items()}
    for k in names:
        y = X[k].reindex(idx)
        res["portfolios"][f"LEG_{k}"] = card(y * (TARGET_VOL / math.sqrt(365) / y.std()))

    rows = {}
    b0, b0c = nets["M0_EQUAL_RISK"][0], run(base_w["M0_EQUAL_RISK"], None, REBAL * 2)[0]
    for m, (W, k) in runs.items():
        if m == "M0_EQUAL_RISK":
            continue
        v = nets[m][0]
        g = paired_gain(b0.to_numpy(), v.to_numpy())
        rows[m] = dict(gain=g["gain"], ci90=g["ci90"], p=g["p_gain_le_0"], gain_pre=round(rc.sharpe(v[pers["pre"]]) - rc.sharpe(b0[pers["pre"]]), 3), gain_test=round(rc.sharpe(v[pers["test"]]) - rc.sharpe(b0[pers["test"]]), 3), gain_cost2=round(rc.sharpe(run(W, k, REBAL * 2)[0]) - rc.sharpe(b0c), 3))
    res["decision"] = decide(rows)

    base, s0 = scaled["M0_EQUAL_RISK"], res["portfolios"]["M0_EQUAL_RISK"]["all"]
    res["risk_reduction_cost"] = {m: dict(cagr_change_pts=round((res["portfolios"][m]["all"]["cagr_pct"] or 0) - (s0["cagr_pct"] or 0), 2), max_dd_change_pts=round(res["portfolios"][m]["all"]["max_dd_pct"] - s0["max_dd_pct"], 2), es5_change_pts=round(res["portfolios"][m]["all"]["es5_day_pct"] - s0["es5_day_pct"], 2), sharpe_change=round(res["portfolios"][m]["all"]["sharpe"] - s0["sharpe"], 2)) for m in ("D1_VOL_SCALE", "D2_STRESS_HALF", "D3_STRESS_SCORE")}
    res["historical_stress"] = {f"{s.date()}..{e.date()}": dict(market_pct=round(float(market[(market.index >= s) & (market.index <= e)].sum()) * 100, 2), **{m: round(float(scaled[m][(scaled[m].index >= s) & (scaled[m].index <= e)].sum()) * 100, 2) for m in runs}) for s, e in worst_windows(market.reindex(idx).fillna(0.0))}

    W0 = base_w["M0_EQUAL_RISK"] * scale["M0_EQUAL_RISK"]
    pos = sum(P[k].reindex(idx).mul(W0[k], axis=0) for k in names)
    res["unified_exposure_m0"] = dict(stats=exposure_stats(pos), scenarios=scenario_losses(pos), note="net position across legs, at the 20 % volatility comparison scale; leg positions are combined before any netting of orders")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=ev._clean), encoding="utf-8")
    pd.DataFrame(scaled).to_parquet(out / f"{a.label}_daily_net.parquet")
    L = [f"# Portföy karşılaştırması: {', '.join(names)}", "", "| portföy | CAGR % | Sharpe (önce / test) | MaxDD % | ES5 % | pozitif ay / çeyrek | en kötü 3 ay % | en iyi 20 gün çıkınca % | yeniden dengeleme % |", "|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["portfolios"].items():
        a_ = v["all"]
        L.append(f"| {m} | {a_['cagr_pct']} | {a_['sharpe']} ({v['pre_sharpe']} / {v['test_sharpe']}) | {a_['max_dd_pct']} | {a_['es5_day_pct']} | {a_['pos_month']} / {a_['pos_quarter']} | {a_['worst_3m_pct']} | {a_['ex_top20_sum_pct']} | {v.get('rebal_cost_pct', '—')} |")
    L += ["", "## M0'a karşı", "", "| portföy | kazanç | %90 aralık | P | q | önce / test | maliyet×2 | geçti |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['gain']} | {v['ci90']} | {v['p']} | {v['q']} | {v['gain_pre']} / {v['gain_test']} | {v['gain_cost2']} | {v['beats_m0']} |" for k, v in res["decision"].items()]
    L += ["", f"Risk azaltmanın maliyeti: {res['risk_reduction_cost']}.", "", f"Tarihsel stres (toplam %): {res['historical_stress']}.", "", f"Birleşik maruziyet (M0): {res['unified_exposure_m0']}."]
    (out / f"{a.label}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(dict(decision=res["decision"], cost=res["risk_reduction_cost"], exposure=res["unified_exposure_m0"], sanity=res["sanity_max_diff"], sharpes={m: (v["all"]["sharpe"], v["pre_sharpe"], v["test_sharpe"], v["all"]["max_dd_pct"]) for m, v in res["portfolios"].items()}), ensure_ascii=False, default=ev._clean), flush=True)


if __name__ == "__main__":
    main()
