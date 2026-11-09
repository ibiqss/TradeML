"""Risk profile of the existing legs (descriptive, no rule or weight is chosen here). See analysis/reports/portfolio_architecture_20261109/.
Usage: python tools/portfolio_inventory.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def month_sums(x):
    idx = x.index.tz_convert(None)
    return pd.Series(x.to_numpy(), index=idx).groupby(idx.to_period("M")).sum()


def longest_underwater(x):
    eq = np.r_[1.0, (1 + x.to_numpy()).cumprod()]
    peak, run, best = eq[0], 0, 0
    for v in eq[1:]:
        run = 0 if v >= peak else run + 1
        peak = max(peak, v)
        best = max(best, run)
    return int(best)


def expected_shortfall(x, q=0.05):
    v = np.sort(x.to_numpy())
    return float(v[: max(1, int(len(v) * q))].mean())


def effective_bets(corr):
    """Inverse Herfindahl of the correlation eigenvalues: 1 = one bet, N = N independent bets."""
    w = np.clip(np.linalg.eigvalsh(np.asarray(corr, float)), 0, None)
    w = w / w.sum()
    return float(1 / (w ** 2).sum())


def profile(x, mkt, rc):
    p = rc.perf(x)
    mon = month_sums(x)
    q = pd.Series(mon.to_numpy(), index=mon.index).groupby(mon.index.asfreq("Q")).sum()
    downside = x[x < 0]
    top = np.sort(x.to_numpy())[::-1][:20].sum()
    up, dn = mkt > 0, mkt < 0
    beta = lambda m: float(np.polyfit(mkt[m].to_numpy(), x[m].to_numpy(), 1)[0])  # noqa: E731
    growth = float((1 + x).prod())
    return dict(cagr_pct=round((growth ** (365 / len(x)) - 1) * 100, 2) if growth > 0 else None, sharpe=p["sharpe"], sortino=round(float(x.mean() / np.sqrt((downside ** 2).sum() / len(x)) * 365 ** .5), 2), calmar=p["calmar"], annual_vol_pct=round(float(x.std() * 365 ** .5 * 100), 1), max_dd_pct=p["max_dd_pct"],
                es5_day_pct=round(expected_shortfall(x) * 100, 2), worst_day_pct=p["worst_day_pct"], skew=round(float(x.skew()), 2), kurt=round(float(x.kurt()), 1), active_share=round(float((x != 0).mean()), 3),
                beta=round(beta(pd.Series(True, index=x.index)), 2), beta_up=round(beta(up), 2), beta_down=round(beta(dn), 2), pos_month=round(float((mon > 0).mean()), 3), pos_quarter=round(float((q > 0).mean()), 3),
                worst_1m_pct=round(float(mon.min()) * 100, 2), worst_3m_pct=round(float(mon.rolling(3).sum().min()) * 100, 2), worst_6m_pct=round(float(mon.rolling(6).sum().min()) * 100, 2), longest_underwater_days=longest_underwater(x),
                ex_top20_sum_pct=round(float(x.sum() - top) * 100, 2), total_sum_pct=round(float(x.sum()) * 100, 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    import research_core as rc
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    sl = rc.sleeves()
    base = ROOT / "analysis/reports/big_move_20261109/raw"
    X = pd.concat([sl, pd.read_parquet(base / "rules_daily_net.parquet")[["COIL_BREAK"]], pd.read_parquet(base / "crowd_rules_daily_net.parquet")[["BREAK_AGAINST", "CROWD_COIL"]]], axis=1)
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)].fillna(0.0)
    mk = pd.concat([L.fr[s]["close"].reindex(L.days).pct_change(fill_method=None) for s in ("BTC", "ETH", "SOL")], axis=1).mean(axis=1).shift(-1).reindex(X.index).fillna(0.0)
    rvol = mk.rolling(30, min_periods=20).std().shift(1)
    res = dict(schema_version="portfolio_inventory_v1", label="descriptive", period=[str(X.index[0]), str(X.index[-1])], market_sharpe=round(rc.sharpe(mk), 2), legs={c: profile(X[c], mk, rc) for c in X})
    res["corr_all"] = X.corr().round(2).to_dict()
    stress = mk.abs() >= 2 * rvol
    crash = mk <= mk.quantile(0.05)
    res["stress_days"], res["crash_days"] = int(stress.sum()), int(crash.sum())
    res["corr_stress"] = X[stress].corr().round(2).to_dict()
    res["mean_on_crash_days_pct"] = (X[crash].mean() * 100).round(3).to_dict()
    res["mean_on_rally_days_pct"] = (X[mk >= mk.quantile(0.95)].mean() * 100).round(3).to_dict()
    worst = {c: X[c] <= X[c].quantile(0.05) for c in X}
    res["tail_co_loss"] = {a: {b: round(float((worst[a] & worst[b]).sum() / worst[a].sum()), 2) for b in X} for a in X}
    res["effective_bets"] = {"six_legs": round(effective_bets(X.corr()), 2), "F1_TREND_COIL": round(effective_bets(X[["CROWD_F1", "TREND_LONG", "COIL_BREAK"]].corr()), 2), "three_coil_rules": round(effective_bets(X[["COIL_BREAK", "BREAK_AGAINST", "CROWD_COIL"]].corr()), 2)}
    (out / "portfolio_inventory.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
