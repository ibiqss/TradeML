"""Spot-perp funding carry (plan analysis/reports/carry_20261109/PLAN_carry.md).
Usage: python tools/carry_study.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import carry_sim as cs  # noqa: E402
import research_eval as ev  # noqa: E402

PLAN = "analysis/reports/carry_20261109/PLAN_carry.md"
FAMILY = "carry_v1"
COIN_WEIGHT = 1 / 3
RULES = dict(CARRY_POS=(0.10, 0.00), CARRY_HIGH=(0.20, 0.05))
LOW_SPOT_FEE = 0.00075


def hysteresis(x, on, off):
    """1 from the first day x >= on until the first day x <= off. Unknown x keeps the current state, flat at the start."""
    out, state = np.zeros(len(x)), 0.0
    for i, v in enumerate(np.asarray(x, float)):
        if np.isfinite(v):
            if state == 0.0 and v >= on:
                state = 1.0
            elif state == 1.0 and v <= off:
                state = 0.0
        out[i] = state
    return pd.Series(out, index=x.index)


def annual_funding(fund_hourly, days, hours=168):
    return (fund_hourly.rolling(hours, min_periods=120).sum() * 365 / (hours / 24)).reindex(days)


def entries(pos_daily):
    v = pos_daily.to_numpy(float)
    return int(((v == 1) & (np.r_[0.0, v[:-1]] == 0)).sum())


def margin_breaches(perp, pos, leverage=cs.PERP_LEVERAGE):
    """Open episodes in which the perp rose at least 1 / leverage from the episode's entry (the short needs more margin)."""
    p, h, n, entry, hit = perp.to_numpy(float), pos.to_numpy(float), 0, None, False
    for i in range(len(p)):
        if h[i] > 0 and entry is None:
            entry, hit = p[i], False
        elif h[i] == 0:
            entry = None
        if entry is not None and not hit and np.isfinite(p[i]) and p[i] / entry - 1 >= 1 / leverage:
            n, hit = n + 1, True
    return n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import money_flow as mf
    ctx = ev.Ctx()
    rc, grid, days = ctx.rc, ctx.lab.grid, ctx.days
    M = {}
    for s in ctx.P:
        f = ctx.lab.fr[s]
        M[s] = dict(spot=mf.kl(ctx.ca.REFSNAP / f"spot_historical/{s}USDT_1h.parquet", grid)[0]["close"].astype(float).ffill(), perp=f["close"].reindex(grid).ffill(), fund=f["fund_hourly"].reindex(grid).fillna(0.0))
        M[s]["x"] = annual_funding(M[s]["fund"], days)

    def book(rule, spot_fee=cs.SPOT_FEE, cost_mult=1.0):
        nets, carry, basis, cost, n, br = [], [], [], [], 0, 0
        for s, m in M.items():
            d = pd.Series(1.0, index=days) if rule is None else hysteresis(m["x"], *rule)
            d = d[(d.index < rc.END)]
            n += entries(d[d.index >= rc.SEL0])
            pos = cs.position_from_daily(d, grid)
            pos = pos.where(pos.index >= rc.SEL0, 0.0)
            a, b_, c_, e = cs.carry_hourly(m["spot"], m["perp"], m["fund"], pos, spot_fee * cost_mult, cs.PERP_FEE * cost_mult)
            nets.append(a), carry.append(b_), basis.append(c_), cost.append(e)
            br += margin_breaches(m["perp"], pos)
        tot = lambda v: float((sum(v) * COIN_WEIGHT).sum()) * 100  # noqa: E731
        net = cs.daily(sum(nets) * COIN_WEIGHT)
        return net, n, dict(funding_pct=round(tot(carry), 2), basis_pct=round(tot(basis), 2), cost_pct=round(tot(cost), 2), margin_breaches=br)

    items, nets_out = {}, {}
    led = ev.trial_counts(ev.read_ledger(ev.LEDGER))
    for i, (name, rule) in enumerate([("CARRY_ALWAYS", None), *RULES.items()]):
        net, n, parts = book(rule)
        r = ctx.evaluate_series(name, net, n, n_trials=led[0] + i + 1, trial_std=led[1], q=0.0)
        c2, _, _ = book(rule, cost_mult=2.0)
        low, _, _ = book(rule, spot_fee=LOW_SPOT_FEE)
        full = net.reindex(ctx.sl.index).fillna(0.0)[ctx.mask]
        r.update(accounting=parts, sharpe=round(rc.sharpe(full), 2), sharpe_cost2=round(rc.sharpe(c2.reindex(full.index).fillna(0.0)), 2), sharpe_low_spot_fee=round(rc.sharpe(low.reindex(full.index).fillna(0.0)), 2), annual_mean_pct=round(float(full.mean()) * 365 * 100, 2))
        items[name], nets_out[name] = r, full
    q = ev.b.bh({k: items[k]["p"] for k in RULES})
    for k in RULES:
        r = items[k]
        status, gates = ev.decide(dict(p=r["p"], periods=r["periods"], trades=r["trades"], one_sided=False, posthoc=False, random_p=0.0, same_source=r["source_check"]["same_source"]), q[k])
        r.update(q=round(q[k], 4), status=status, gates=gates, portfolio_candidate=bool(status == "PAPER-IZLEME" and r["portfolio"]["paired"]["p_gain_le_0"] <= ev.PORTFOLIO_P_MAX))
    items["CARRY_ALWAYS"].update(q=None, status="REFERANS", portfolio_candidate=False)
    commit, dirty = ev._git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sha = hashlib.sha256(inspect.getsource(hysteresis).encode()).hexdigest()[:8]
    for k, rule in RULES.items():
        r = items[k]
        ev.append_ledger(ev.LEDGER, dict(at=at, name=k, family=FAMILY, source="funding_carry", plan=PLAN, code_sha=f"{sha}-{rule}", commit=commit, tool_dirty=dirty, hold=None, posthoc=False, trades=r["trades"], sharpe=r["sharpe"], p=r["p"], q=r["q"], dsr=r["dsr"], status=r["status"], flags=[]))
    path.write_text(json.dumps(dict(schema_version="carry_v1", family=FAMILY, commit=commit, results=items), ensure_ascii=False, indent=1, default=ev._clean), encoding="utf-8")
    pd.DataFrame(nets_out).to_parquet(out / f"{FAMILY}_daily_net.parquet")
    for k, r in items.items():
        print(k, r["status"], "pc", r["portfolio_candidate"], json.dumps({x: r[x] for x in ("trades", "sharpe", "sharpe_cost2", "sharpe_low_spot_fee", "annual_mean_pct", "periods", "period_sharpe", "p", "q", "dsr", "accounting")}, ensure_ascii=False, default=ev._clean), json.dumps(dict(corr=r["source_check"]["corr_selection"], corr_test=r["source_check"]["corr_test"], port=r["portfolio"]["base"], with_cand=r["portfolio"]["with_candidate"], paired=r["portfolio"]["paired"], risk={y: r["risk"][y] for y in ("max_dd_pct", "es5_day_pct", "skew", "beta", "pos_quarter", "longest_underwater_days", "ex_top20_sum_pct", "worst_6m_pct")}, regime={c: v["sum_pct"] for c, v in r["regime"].items()}), ensure_ascii=False, default=ev._clean), flush=True)


if __name__ == "__main__":
    main()
