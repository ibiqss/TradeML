"""XSM family average with Barroso & Santa-Clara volatility scaling (one pre-registered trial).

Plan: analysis/reports/xsm_volscale_20261123/PLAN_xsm_volscale.md (committed before results).
Usage: py tools/xsm_volscale.py [--no-ledger]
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

PLAN = "analysis/reports/xsm_volscale_20261123/PLAN_xsm_volscale.md"
GRID = ROOT / "analysis/reports/xsm_robust_20261123/raw/grid_daily.parquet"
STACK = ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv"
OUT = ROOT / "analysis/reports/xsm_volscale_20261123"
WIN, CAP, TAKER, WEEKDAY = 126, 2.0, 0.0005, 6


def family(grid=GRID):
    X = pd.read_parquet(grid)
    X = X.loc[:, X.std() > 0].fillna(0.0)
    return X.mean(axis=1)


def scale(E, target, win=WIN, cap=CAP, weekday=WEEKDAY):
    """Scale set on each Sunday d from returns accrued up to and including d (all known at d 00:00), held for the next 7 accrual days.
    Returns the scale applied to each accrual day (s for day t was decided before t)."""
    sig = E.rolling(win, min_periods=win).std()
    raw = (target / sig).clip(0.0, cap)
    s = raw.where(E.index.weekday == weekday).ffill().fillna(1.0)
    s[sig.isna()] = 1.0
    return s.shift(1).fillna(1.0)


def scaled(E, target, taker=TAKER, **kw):
    s = scale(E, target, **kw)
    cost = s.diff().abs().fillna(0.0) * taker
    return s * E - cost, s


def run(ledger=True):
    from research_eval import overlay_paired_gain
    E = family()
    m = (E.index >= rc.SEL0) & (E.index < rc.END)
    target = E[(E.index >= rc.SEL0) & (E.index < rc.SEL1)].std()
    S, s = scaled(E, target)
    S2, _ = scaled(E, target, taker=2 * TAKER)
    e, x, x2 = E[m], S[m], S2[m]
    paired = overlay_paired_gain(e, x)["sharpe"]
    per_gain = {}
    for name, a, b in rc.PERIODS:
        k = (e.index >= a) & (e.index < b)
        per_gain[name] = float(rc.sharpe(x[k]) - rc.sharpe(e[k]))
    gain2 = float(rc.sharpe(x2) - rc.sharpe(e))
    ok = paired["gain"] > 0 and paired["p_gain_le_0"] <= 0.10 and all(per_gain[n] >= 0 for n in ("half1", "half2", "test")) and gain2 > 0
    res = dict(plan=PLAN, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), status="PAPER-IZLEME" if ok else "RED",
               sharpe_E=rc.sharpe(e), sharpe_S=rc.sharpe(x), paired=paired, period_gain=per_gain, gain_2x_cost=gain2,
               scale=dict(mean=float(s[m].mean()), p10=float(s[m].quantile(0.1)), p90=float(s[m].quantile(0.9)), at_cap=float((s[m] >= CAP).mean())))

    # descriptive: equal-vol comparison, years, crash buckets, stack with H
    xv = x * (e.std() / x.std())

    def stats(r):
        eq = (1 + r).cumprod()
        mon = r.groupby(r.index.tz_convert(None).to_period("M")).apply(lambda z: (1 + z).prod() - 1)
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax().clip(lower=1) - 1).min() * 100),
                    worst_month_pct=float(mon.min() * 100), sharpe=rc.sharpe(r))
    res["equal_vol"] = dict(E=stats(e), S=stats(xv))
    res["yearly_sharpe"] = {str(y): dict(E=round(rc.sharpe(e[e.index.year == y]), 2), S=round(rc.sharpe(x[x.index.year == y]), 2))
                            for y in sorted(set(e.index.year))}
    try:
        import xsm_diagnose as xd
        ctx = xd.market_context(e.index)
        st = np.where(ctx.mkt30_prev < -0.15, "after_fall", np.where(ctx.mkt30_prev > 0.15, "after_rise", "normal"))
        dy = np.where(ctx.mkt > 0.03, "up_day", np.where(ctx.mkt < -0.03, "down_day", "flat"))
        lab = pd.Series([f"{a}|{b}" for a, b in zip(st, dy)], index=e.index)
        res["crash_buckets_bps"] = {k: dict(days=int((lab == k).sum()), E=float(e[lab == k].mean() * 1e4), S_eqvol=float(xv[lab == k].mean() * 1e4))
                                    for k in ("after_fall|up_day", "after_rise|down_day")}
    except Exception as exc:  # noqa: BLE001
        res["crash_buckets_bps"] = dict(error=repr(exc)[:200])
    if STACK.exists():
        st = pd.read_csv(STACK, index_col=0, parse_dates=True)
        H = st["H"]
        Sh = x.copy()
        Sh.index = Sh.index - pd.Timedelta(days=1)  # accrual day -> decision day, as in xsm_full_universe.to_hold_day
        Eh = e.copy()
        Eh.index = Eh.index - pd.Timedelta(days=1)
        Sh, Eh = Sh.reindex(H.index).fillna(0.0), Eh.reindex(H.index).fillna(0.0)
        res["stack"] = {"H": stats(H), "H+0.5E": stats(H + 0.5 * Eh), "H+0.5S": stats(H + 0.5 * Sh * (Eh.std() / Sh.std()))}

    if ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=res["generated_at"], name="XSM_ENS_VOLSCALE", family="xsm_volscale_v1", source="xs_price_momentum", plan=PLAN,
                                   code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=7,
                                   posthoc=True, trades=None, sharpe=round(res["sharpe_S"], 2), p=paired["p_gain_le_0"], q=paired["p_gain_le_0"], dsr=None,
                                   status=res["status"], flags=["DATA_SEEN", "POSTHOC_FIX", "OVERLAY_OF_XSM_ENS"]))
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/xsm_volscale.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(E=E, S=S, scale=s))[m].to_csv(OUT / "raw/xsm_volscale_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(ledger="--no-ledger" not in sys.argv), indent=1, default=lambda v: round(float(v), 3)))
