"""Overfit checks for the CROWD stacked design: yearly walk-forward choice over 16 designs, parameter plateau, transfer to alts, deflated Sharpe.

Plan: analysis/reports/crowd_risk_20261015/PLAN_stack_robustness.md (commit 609916e0), written before results.
Usage: python tools/crowd_stack_robust.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_sizing import pct  # noqa: E402
from research.validation.research_statistics import deflated_sharpe  # noqa: E402

START, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
HOUR = pd.Timedelta(hours=1)
VOL = 0.30
CENTER = dict(thr=(1 / 3, 2 / 3), mults=(0.5, 1.5), L=60, cap=(0.25, 2.0))


def sh(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else float("nan")


def m2(p, thr, mults):
    return pd.Series(np.where(p <= thr[0], mults[0], np.where(p >= thr[1], mults[1], 1.0)), index=p.index).where(p.notna(), 1.0)


class Lab:
    def __init__(self):
        self.grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
        self.days = self.grid[self.grid.hour == 0]
        self.fr = {s: ca.ctx_frame(s, self.grid) for s in ca.REF + ca.ALTS}
        Z = pd.DataFrame({s: f["z24"].reindex(self.days) for s, f in self.fr.items()})
        self.base = cv.variants()["BASE"]
        self.w = {s: pd.Series(self.base(f), index=self.grid).reindex(self.days) for s, f in self.fr.items()}
        self.vol_p = {s: pct(f["volume_z"].reindex(self.days)) for s, f in self.fr.items()}
        self.br_p = {}
        for s in self.fr:
            zo = Z[[o for o in Z.columns if o != s]]
            lp, sp = pct((zo > .5).where(zo.notna()).mean(axis=1)), pct((zo < -.5).where(zo.notna()).mean(axis=1))
            self.br_p[s] = pd.Series(np.where(self.w[s] < 0, lp, sp), index=self.days)
        import maker_execution as mx
        self.wins = {s: mx.windows(s) for s in ca.REF}

    def coin(self, s, maker, vol, br, thr, mults, coef):
        mv = m2(self.vol_p[s], thr, mults) if vol else 1.0
        mb = m2(self.br_p[s], thr, mults) if br else 1.0
        m = (mv + mb) / 2 if (vol and br) else (mv if vol else mb)
        cost = "maker" if (maker and s in self.wins) else "taker"
        n, _, _ = ce.coin_book(self.fr[s], self.w[s] * m, pd.Series(coef, index=self.days), cost, self.wins.get(s))
        return n[(n.index >= START) & (n.index < END)]

    def p3(self, maker, vol, br, dvt, thr=CENTER["thr"], mults=CENTER["mults"], L=CENTER["L"], cap=CENTER["cap"]):
        x = pd.concat([self.coin(s, maker, vol, br, thr, mults, 1 / 3) for s in ca.REF], axis=1).fillna(0).sum(axis=1)
        return apply_dvt(x, L, cap) if dvt else x


def apply_dvt(x, L, cap):
    k = 1 / x.std()
    vol = x.rolling(L, min_periods=max(20, L // 2)).std().shift(1)
    return x * (1 / vol).clip(cap[0] * k, cap[1] * k).fillna(k)


def at_vol(x, scale_from):
    return x * (VOL / (scale_from.std() * math.sqrt(365)))


def perf(x):
    eq = (1 + x).cumprod()
    return dict(sharpe=round(sh(x), 2), cagr_pct=round(float((eq.iloc[-1] ** (365 / len(x)) - 1) * 100), 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = Lab()
    res = dict(schema_version="crowd_stack_robust_v1", plan_commit="609916e0", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY")
    designs = {}
    for maker, vol, br, dvt in itertools.product((0, 1), repeat=4):
        key = f"{'maker' if maker else 'taker'}{'+vol' if vol else ''}{'+breadth' if br else ''}{'+dvt' if dvt else ''}"
        designs[key] = lab.p3(maker, vol, br, dvt)
    full = {k: perf(at_vol(x, x)) for k, x in designs.items()}
    res["full_sample_30vol"] = full
    best_full = max(full, key=lambda k: full[k]["sharpe"])
    print("full-sample ranking:", sorted(((v["sharpe"], k) for k, v in full.items()), reverse=True)[:6])

    # 1 — yearly walk-forward choice
    oos_parts, picks = [], {}
    fixed_oos = {k: [] for k in designs}
    for y in (2023, 2024, 2025, 2026):
        t0, t1 = pd.Timestamp(f"{y}-01-01", tz="UTC"), min(pd.Timestamp(f"{y + 1}-01-01", tz="UTC"), END)
        train = {k: x[(x.index >= START) & (x.index < t0)] for k, x in designs.items()}
        pick = max(train, key=lambda k: sh(train[k]))
        picks[str(y)] = pick
        for k, x in designs.items():
            seg = x[(x.index >= t0) & (x.index < t1)]
            fixed_oos[k].append(at_vol(seg, train[k]))
        oos_parts.append(fixed_oos[pick][-1])
    wf = pd.concat(oos_parts)
    fixed = {k: perf(pd.concat(v)) for k, v in fixed_oos.items()}
    ens = perf(pd.concat([pd.concat(v) for v in fixed_oos.values()], axis=1).mean(axis=1))
    res["walk_forward"] = dict(picks=picks, WF=perf(wf), ENSEMBLE=ens, fixed_oos=fixed, best_full_sample_design=best_full,
                               best_full_in_oos=fixed[best_full], official_in_oos=fixed["taker"])
    print("WF picks", picks, "| WF", perf(wf), "| ENSEMBLE", ens, "| best-full", best_full, fixed[best_full], "| official", fixed["taker"], flush=True)

    # 2 — parameter plateau around the full-sample best design
    flags = dict(maker="maker" in best_full, vol="+vol" in best_full, br="+breadth" in best_full, dvt="+dvt" in best_full)
    plateau = {}
    thrs, mlts = ((0.3, 0.7), (1 / 3, 2 / 3), (0.4, 0.6)), ((0.5, 1.5), (0.6, 1.4), (0.75, 1.25))
    Ls, caps = ((30, 45, 60, 90, 120), ((0.25, 2.0), (0.5, 1.5))) if flags["dvt"] else ((60,), ((0.25, 2.0),))
    if not (flags["vol"] or flags["br"]):
        thrs, mlts = ((1 / 3, 2 / 3),), ((0.5, 1.5),)
    for thr, mu, L, cap in itertools.product(thrs, mlts, Ls, caps):
        x = lab.p3(flags["maker"], flags["vol"], flags["br"], flags["dvt"], thr, mu, L, cap)
        plateau[f"thr{thr[0]:.2f}|m{mu[0]}|L{L}|cap{cap[1]}"] = round(sh(x), 3)
    vals = np.array(list(plateau.values()))
    center = full[best_full]["sharpe"]
    res["plateau"] = dict(design=best_full, n=len(vals), sharpe_min=round(float(vals.min()), 2), sharpe_median=round(float(np.median(vals)), 2),
                          sharpe_max=round(float(vals.max()), 2), center_sharpe=center,
                          center_rank=int((vals > center).sum()) + 1, grid=plateau)
    print("plateau", {k: v for k, v in res["plateau"].items() if k != "grid"}, flush=True)

    # 3 — transfer to alts (single coin, taker, own signal)
    tr = {}
    for s in ca.ALTS:
        b0 = lab.coin(s, 0, 0, 0, CENTER["thr"], CENTER["mults"], 1.0)
        row = dict(base=round(sh(b0), 2))
        for name, (v, b) in dict(vol=(1, 0), breadth=(0, 1)).items():
            row[name] = round(sh(lab.coin(s, 0, v, b, CENTER["thr"], CENTER["mults"], 1.0)), 2)
        row["dvt"] = round(sh(apply_dvt(b0, CENTER["L"], CENTER["cap"])), 2)
        tr[s] = row
    share = {c: round(float(np.mean([r[c] > r["base"] for r in tr.values()])), 2) for c in ("vol", "breadth", "dvt")}
    res["transfer_alts"] = dict(per_coin=tr, share_improved=share)
    print("transfer share improved", share, flush=True)

    # 4 — deflated Sharpe for the full-sample best design
    dsh = [x.mean() / x.std() for x in designs.values()]
    var = float(np.var(dsh, ddof=1))
    rets = [float(v) for v in designs[best_full].to_numpy()]
    dsr = {}
    for n in (16, 300):
        o = deflated_sharpe(rets, effective_trials=n, trial_sharpe_variance=var, history_complete=False, previously_seen=True, temporally_independent=False)
        dsr[str(n)] = dict(probability=round(float(o["diagnostic_probability"]), 4), expected_max_daily_sharpe=round(float(o["expected_max_sharpe"]), 4),
                           daily_sharpe=round(float(o["unannualized_sharpe"]), 4))
    res["deflated_sharpe"] = dsr
    print("DSR", dsr)

    comps_ok = dict(plateau=bool(res["plateau"]["sharpe_median"] >= 0.9 * center), dsr16=bool(dsr["16"]["probability"] >= 0.95),
                    vol_transfer=bool(share["vol"] >= 0.6), breadth_transfer=bool(share["breadth"] >= 0.6), dvt_transfer=bool(share["dvt"] >= 0.6))
    res["checks"] = comps_ok
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_stack_robust.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("checks", comps_ok)


if __name__ == "__main__":
    main()
