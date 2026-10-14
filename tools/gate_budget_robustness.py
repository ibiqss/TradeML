"""G3 error-budget policies and G5 robustness of the gate pipelines (synthetic only; statistical gates, no alpha search).

Plan: analysis/strategy_factory/ideas/gate_audit_20261014/PLAN.md (commit 4c5e936c), written before results.
Usage: python tools/gate_budget_robustness.py OUT_DIR [--sequences 20000] [--campaigns 200]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gate_final_study as gfs  # noqa: E402
import gate_power_study as gp  # noqa: E402
from research.validation import staged_gates as sg  # noqa: E402

SEED = 20261014
NORMAL = sg.NORMAL


# ---------------------------------------------------------------- G3 budget policies
def budget_policies(rng, sequences, K=60, p_true=0.25, mu=None, total=0.05, per_year=6):
    mu = mu if mu is not None else NORMAL.inv_cdf(1 - 0.025) + NORMAL.inv_cdf(0.40)
    k = np.arange(1, K + 1)
    zeta15 = sum(1 / i ** 1.5 for i in range(1, 200000))
    fixed = {
        "k_minus_2": total * 6 / (math.pi ** 2 * k ** 2),
        "geometric_2_minus_k": total * 0.5 ** k,
        "k_minus_1.5": total / (zeta15 * k ** 1.5),
        "per_year_fixed_0.05": np.full(K, total / per_year),
        "per_campaign_0.05_no_global_control": np.full(K, total),
    }
    truth = rng.random((sequences, K)) < p_true
    z = rng.standard_normal((sequences, K)) + mu * truth
    out = {}
    def summarize(rej):
        false = rej & ~truth
        true = rej & truth
        nrej = rej.sum(axis=1)
        fdp = np.where(nrej > 0, false.sum(axis=1) / np.maximum(nrej, 1), 0.0)
        res = dict(global_fwer=round(float((false.sum(axis=1) > 0).mean()), 4), fdr=round(float(fdp.mean()), 4),
                   expected_false_confirmations=round(float(false.sum(axis=1).mean()), 3))
        for lo, hi in ((0, 10), (10, 30), (30, K)):
            tt = truth[:, lo:hi]
            res[f"tpr_campaigns_{lo + 1}_{hi}"] = round(float(true[:, lo:hi].sum() / max(tt.sum(), 1)), 3)
        yr_fwer = [(false[:, y * per_year:(y + 1) * per_year].sum(axis=1) > 0).mean() for y in range(K // per_year)]
        res["max_per_year_fwer"] = round(float(max(yr_fwer)), 4)
        return res
    for name, a in fixed.items():
        crit = norm.isf(a)  # exact for tiny alphas
        out[name] = summarize(z >= crit[None, :])
        out[name]["alpha_k"] = dict(k1=float(a[0]), k10=float(a[9]), k30=float(a[29]), k60=float(a[-1]), sum=float(a.sum()))
    # LOND (online FDR): alpha_k = total * gamma_k * (R_{k-1} + 1)
    gamma = 6 / (math.pi ** 2 * k ** 2)
    rej = np.zeros_like(truth)
    R = np.zeros(sequences)
    for i in range(K):
        a = total * gamma[i] * (R + 1)
        crit = norm.isf(np.minimum(a, 0.5))
        rej[:, i] = z[:, i] >= crit
        R += rej[:, i]
    out["LOND_online_FDR"] = summarize(rej)
    out["LOND_online_FDR"]["guarantee"] = "FDR <= 0.05 (independence); NOT a family-wise guarantee"
    for name in fixed:
        out[name]["guarantee"] = {"per_campaign_0.05_no_global_control": "none across campaigns",
                                  "per_year_fixed_0.05": "FWER <= 0.05 within each calendar year only"}.get(name, "global FWER <= 0.05 (Bonferroni over campaigns)")
    out["setup"] = dict(sequences=sequences, campaigns=K, p_true=p_true, true_z_mean=round(mu, 3), per_year=per_year)
    return out


# ---------------------------------------------------------------- G5 robustness campaigns
def campaign(world, rng, scenario, n_fam=20, rho=0.5):
    n, nf = world.n, world.nf
    if scenario == "iid_forward":
        fi = rng.integers(0, n, nf)
    else:
        fi = gp.boot_index(rng, n, nf)
    Rf, Ff = world.R[fi].copy(), world.F[fi]
    if scenario == "fat_tail_stress":
        blocks = np.arange(nf) // gp.BLOCK
        scale = np.where(rng.random(blocks.max() + 1) < 0.2, 2.0, 1.0)[blocks]
        Rf = Rf * scale[:, None]
    R = np.vstack([world.R, Rf])
    F = np.vstack([world.F, Ff])
    common = gp.ar1(rng, n + nf, 3)
    t_idx = np.arange(n + nf)
    sel_end = int(world.sel.sum())
    delta = np.full(n + nf, gp.DELTA[1.0])
    if scenario == "regime_shift_dead_after_selection":
        delta[sel_end:] = 0.0
    elif scenario == "disappear_forward":
        delta[n:] = 0.0
    elif scenario == "decay_forward":
        delta[n:] = gp.DELTA[1.0] * np.clip(1 - (t_idx[n:] - n) / nf, 0, 1)
    elif scenario == "flip_forward":
        delta[n:] = -gp.DELTA[1.0]
    xs, truth = [], []
    for i in range(n_fam):
        own = gp.ar1(rng, n + nf, 3)
        if i == 0:
            if scenario == "common_coin_signal":
                own = np.repeat(own[:, :1], 3, axis=1)
            s = -np.sign(own) * (np.abs(own) > 0.5)
            R = R + np.vstack([np.zeros((1, 3)), (delta[:, None] * s)[:-1]])
            xs.append(own)
            truth.append(True)
        else:
            r = 0.9 if scenario == "null_rho_0.9" else rho
            xs.append(math.sqrt(r) * common + math.sqrt(1 - r) * own)
            truth.append(False)
    recs = [gfs.family_record(world, x, R, F, grid=True) for x in xs]
    alive_forward = scenario not in ("regime_shift_dead_after_selection", "disappear_forward", "flip_forward")
    return recs, np.array(truth), alive_forward


def robustness(world, rng, n_campaigns):
    scen = ["baseline", "regime_shift_dead_after_selection", "disappear_forward", "decay_forward", "flip_forward", "common_coin_signal",
            "null_rho_0.9", "fat_tail_stress", "iid_forward"]
    out = {}
    for sname in scen:
        t0 = time.perf_counter()
        allrecs, truths, alive = [], [], None
        for _ in range(n_campaigns):
            recs, truth, alive = campaign(world, rng, sname)
            allrecs.append(recs)
            truths.append(truth)
        res = dict(campaigns=n_campaigns, true_signal_alive_forward=alive)
        pipes = {
            "old_no_forward": [gfs.old_pipeline(r, 2.0) for r in allrecs],
            "old_plus_confirmation_bonf2_3y": [gfs.old_plus_confirmation(r, L=3) for r in allrecs],
            "new_notfail_bonf2_3y": [gfs.new_pipeline(r, val="notfail", slots=2, kind="bonf", L=3)["confirmed"] for r in allrecs],
            "new_notfail_obf2_max3y": [gfs.new_pipeline(r, val="notfail", slots=2, kind="obf", L=3)["confirmed"] for r in allrecs],
        }
        for pname, conf in pipes.items():
            m = gfs.campaign_metrics(conf, truths)
            if not alive:
                # the "true" family is dead going forward: confirming it is an economic false positive
                dead = [any(t[i] for i in c) for c, t in zip(conf, truths)]
                m["dead_signal_confirmed"] = dict(rate=round(float(np.mean(dead)), 3), ci95=gfs.wilson(sum(dead), len(dead)))
            res[pname] = m
        order = [np.argsort(-gfs.rank_scores(r, "lower_bound"))[:5] for r in allrecs]
        res["top5_recall_lower_bound"] = round(float(np.mean([t[o].sum() / t.sum() for o, t in zip(order, truths)])), 3)
        order = [np.argsort(-gfs.rank_scores(r, "old_t_iid"))[:5] for r in allrecs]
        res["top5_recall_old_t"] = round(float(np.mean([t[o].sum() / t.sum() for o, t in zip(order, truths)])), 3)
        res["seconds"] = round(time.perf_counter() - t0, 1)
        out[sname] = res
        print(sname, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("fwer", "tpr", "dead_signal_confirmed")})
                                 for k, v in res.items()}, default=str)[:1500], flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sequences", type=int, default=20000)
    ap.add_argument("--campaigns", type=int, default=200)
    a = ap.parse_args()
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    budget = budget_policies(rng, a.sequences)
    print("budget", json.dumps(budget, default=str)[:3000], flush=True)
    world = gp.World()
    rob = robustness(world, rng, a.campaigns)
    res = dict(schema_version="gate_budget_robustness_v1", plan_commit="4c5e936c", seed=SEED, budget_policies=budget, robustness=rob,
               runtime_seconds=round(time.perf_counter() - t0, 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_budget_robustness.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
