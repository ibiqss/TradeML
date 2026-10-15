"""Can coin-specific rule choice for alts be made in advance? Persistence of per-coin rule ranking + walk-forward picks.

Plan: analysis/strategy_factory/ideas/alt_program_20261015/PLAN_coin_specific.md (commit 209dc06c), written before results.
Usage: python tools/alt_coin_specific.py OUT_DIR
"""
from __future__ import annotations

import json
import math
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

MENU = ("OWN", "BTC", "A1", "A2", "A3", "A4", "OWN_BR")
SEL, TEST = ap.SEL, ap.TEST
WF_START, STEP, LOOKBACK = pd.Timestamp("2023-09-01", tz="UTC"), pd.DateOffset(months=6), pd.Timedelta(days=548)
SEED = 20261015


def sharpe(x):
    x = x.dropna()
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 30 and x.std() > 0 else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    b = ap.build()
    days, frames, W = b["days"], b["frames"], b["W"]
    coef = pd.Series(1 / 13, index=days)
    nets = {s: pd.DataFrame({r: ce.coin_book(frames[s], pd.Series(W[r][s], index=days), coef, "taker", None)[0] for r in MENU}) for s in ap.ALTS}
    res = dict(schema_version="alt_coin_specific_v1", plan_commit="209dc06c", status="SEEN_HISTORY_TEST_OF_ADVANCE_CHOICE")

    # 1 — persistence
    per_coin, rhos, best_above = {}, [], 0
    for s, d in nets.items():
        a = pd.Series({r: sharpe(d[r][(d.index >= SEL[0]) & (d.index < SEL[1])]) for r in MENU})
        t = pd.Series({r: sharpe(d[r][(d.index >= TEST[0]) & (d.index < TEST[1])]) for r in MENU})
        rho = float(a.rank().corr(t.rank()))
        best = a.idxmax()
        above = bool(t[best] > t.median())
        best_above += above
        rhos.append(rho)
        per_coin[s] = dict(selection_sharpe=a.round(2).to_dict(), test_sharpe=t.round(2).to_dict(), spearman=round(rho, 2),
                           best_in_selection=best, its_test_sharpe=round(float(t[best]), 2), test_median=round(float(t.median()), 2), above_median=above)
        print(f"{s:5s} rho {rho:+.2f} best {best:6s} sel {a[best]:.2f} -> test {t[best]:.2f} (coin test median {t.median():.2f}) | sel {a.round(2).to_dict()}")
    perm = []
    for _ in range(10000):
        rr = []
        for s, v in per_coin.items():
            a = pd.Series(v["selection_sharpe"])
            t = pd.Series(v["test_sharpe"]).sample(frac=1, random_state=int(rng.integers(1 << 31))).to_numpy()
            rr.append(a.rank().corr(pd.Series(t, index=a.index).rank()))
        perm.append(np.mean(rr))
    mean_rho = float(np.mean(rhos))
    res["persistence"] = dict(per_coin=per_coin, mean_spearman=round(mean_rho, 3), coins_rho_positive=int(sum(r > 0 for r in rhos)),
                              p_perm=round(float(np.mean(np.array(perm) >= mean_rho)), 4), best_rule_above_test_median=f"{best_above}/13")
    print("persistence mean rho", round(mean_rho, 3), "p", res["persistence"]["p_perm"], "| best-in-selection above test median", best_above, "/13")

    # 2 — walk-forward picks
    starts = []
    t0 = WF_START
    while t0 <= days.max():
        starts.append(t0)
        t0 = t0 + STEP
    end = TEST[1]
    picks = {}
    wf = pd.Series(0.0, index=days)
    for p0 in starts:
        p1 = min(p0 + STEP, end)
        seg = (days >= p0) & (days < p1)
        row = {}
        for s, d in nets.items():
            hist = d[(d.index >= p0 - LOOKBACK) & (d.index < p0)]
            sh = pd.Series({r: sharpe(hist[r]) for r in MENU})
            if sh.notna().any() and sh.max() >= 0.7:
                r = sh.idxmax()
                row[s] = r
                wf[seg] += d[r].reindex(days[seg]).fillna(0).to_numpy()
        picks[str(p0.date())] = row
    window = (days >= WF_START) & (days < end)
    wf = wf[window]
    a3 = sum(nets[s]["A3"].reindex(days).fillna(0) for s in nets)[window]
    avg7 = sum(nets[s][list(MENU)].reindex(days).fillna(0).mean(axis=1) for s in nets)[window]
    rand = []
    for _ in range(1000):
        x = pd.Series(0.0, index=days)
        for p0 in starts:
            seg = (days >= p0) & (days < min(p0 + STEP, end))
            for s, d in nets.items():
                x[seg] += d[MENU[rng.integers(len(MENU))]].reindex(days[seg]).fillna(0).to_numpy()
        rand.append(sharpe(x[window]))
    rand = np.array(rand)
    vol = wf.std()

    def summ(x):
        y = x * (vol / x.std())
        eq = (1 + y).cumprod()
        return dict(sharpe=round(sharpe(x), 2), total_pct_at_wf_vol=round(float((eq.iloc[-1] - 1) * 100), 1),
                    max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                    last11m_pct=round(float(((1 + y[y.index >= TEST[0]]).prod() - 1) * 100), 1))
    res["walk_forward"] = dict(window=[str(WF_START.date()), str(end.date())], picks=picks, WF_PICK=summ(wf), A3_uniform=summ(a3), AVG7_uniform=summ(avg7),
                               RANDOM=dict(sharpe_median=round(float(np.nanmedian(rand)), 2), sharpe_p90=round(float(np.nanquantile(rand, .9)), 2)),
                               wf_pick_percentile_vs_random=round(float(np.nanmean(rand < sharpe(wf))), 3))
    w = res["walk_forward"]
    res["valuable"] = bool(w["WF_PICK"]["sharpe"] > w["A3_uniform"]["sharpe"] and w["WF_PICK"]["sharpe"] > w["AVG7_uniform"]["sharpe"]
                           and w["WF_PICK"]["sharpe"] > w["RANDOM"]["sharpe_p90"] and mean_rho > 0 and res["persistence"]["p_perm"] <= 0.10)
    for k in ("WF_PICK", "A3_uniform", "AVG7_uniform"):
        print(k, w[k])
    print("RANDOM", w["RANDOM"], "| WF pick percentile", w["wf_pick_percentile_vs_random"], "| valuable", res["valuable"])
    for p0, row in picks.items():
        print(" ", p0, row)
    out.mkdir(parents=True, exist_ok=True)
    (out / "alt_coin_specific.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
