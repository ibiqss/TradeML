"""Final comparative test of research gates on synthetic signals in real BTC/ETH/SOL returns (statistical gates only).

Plan: analysis/strategy_factory/ideas/gate_final_20261014/PLAN.md (commit 7f6eb456), written before results.
Usage: python tools/gate_final_study.py OUT_DIR [--draws 1000] [--campaigns 300]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import alpha_validation as av  # noqa: E402
import gate_power_study as gp  # noqa: E402
from research.validation import staged_gates as sg  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SEED = 20261014
NW_LAGS = 5
LOOKS = (1, 2, 3)
NORMAL = sg.NORMAL
TAUS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
TIMERS = {}


def tick(name, t0):
    TIMERS[name] = TIMERS.get(name, 0.0) + time.perf_counter() - t0


def mstats(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    se_iid = float(x.std(ddof=1) / math.sqrt(n))
    se_nw = sg.newey_west_se(x, NW_LAGS) or se_iid
    return m * 1e4, se_iid * 1e4, se_nw * 1e4, n


# ---------------------------------------------------------------- candidate records
def family_record(world, x, R, F, grid=True):
    n = world.n
    hist = slice(0, n)
    if grid:
        sm = {L: gp.smooth(x, L) for L in av.L_GRID}
        cells = {}
        for di, d in enumerate(av.DIRS):
            for ki, k in enumerate(av.K_GRID):
                for li, L in enumerate(av.L_GRID):
                    w = d * np.sign(sm[L]) * (np.abs(sm[L]) > k)
                    p, c = gp.pnl(w[hist], R[hist], F[hist])
                    cells[(di, ki, li)] = dict(w=w, p=p, c=c, s=av.sharpe(p[world.sel]))
        def plateau(ix):
            di, ki, li = ix
            vals = [cells[ix]["s"]] + [cells[nb]["s"] for nb in ((di, ki - 1, li), (di, ki + 1, li), (di, ki, li - 1), (di, ki, li + 1)) if nb in cells]
            return float(np.median(vals))
        pick = max(cells, key=plateau)
        di, ki, li = pick
        nbs = [cells[nb]["p"][world.test].mean() * 1e4 for nb in ((di, ki - 1, li), (di, ki + 1, li), (di, ki, li - 1), (di, ki, li + 1)) if nb in cells]
        P = cells[pick]
        near = bool(pick[0] == av.TRUE_CELL[0] and abs(pick[1] - av.TRUE_CELL[1]) <= 1 and abs(pick[2] - av.TRUE_CELL[2]) <= 1)
    else:
        w = -np.sign(x) * (np.abs(x) > 0.5)
        p, c = gp.pnl(w[hist], R[hist], F[hist])
        P, nbs, near = dict(w=w, p=p, c=c), [], True
    sel, test = P["p"][world.sel], P["p"][world.test]
    m, se_iid, se_nw, ns = mstats(sel)
    folds = [mstats(f) for f in np.array_split(test, 3)]
    stress, _ = gp.pnl(P["w"][hist], R[hist], F[hist], cost=1.5 * gp.COST)
    fp, _ = gp.pnl(P["w"], R, F)
    fwd = {}
    for L in LOOKS:
        fm, _, fse, fn = mstats(fp[n:n + 365 * L])
        fwd[L] = fm / fse if fse > 0 else 0.0
    return dict(sel_mean=m, sel_se_iid=se_iid, sel_se_nw=se_nw, n=ns, sel_t_iid=m / se_iid if se_iid > 0 else 0.0,
                cost_bps=float(P["c"][world.sel].mean() * 1e4), test_total=av.total(test), folds=[(f[0], f[2]) for f in folds],
                neighbors=nbs, stress=float(stress[world.test].mean() * 1e4), fwd_z=fwd, near=near,
                eff_n=ns * (se_iid / se_nw) ** 2 if se_nw > 0 else ns)


def campaign_data(world, rng, n_fam, n_true, rho, grid, sharpe=1.0):
    """Shared market path for the campaign; true families inject their own signal; null families share a common feature component."""
    t0 = time.perf_counter()
    n, nf = world.n, world.nf
    fi = gp.boot_index(rng, n, nf)
    R = np.vstack([world.R, world.R[fi]])
    F = np.vstack([world.F, world.F[fi]])
    common = gp.ar1(rng, n + nf, 3)
    xs, truth = [], []
    for i in range(n_fam):
        own = gp.ar1(rng, n + nf, 3)
        if i < n_true:
            xs.append(own)
            truth.append(True)
            s = -np.sign(own) * (np.abs(own) > 0.5)
            R = R + gp.DELTA[sharpe] * np.vstack([np.zeros((1, 3)), s[:-1]])
        else:
            xs.append(math.sqrt(rho) * common + math.sqrt(1 - rho) * own)
            truth.append(False)
    recs = [family_record(world, x, R, F, grid=grid) for x in xs]
    tick("candidate_records", t0)
    return recs, np.array(truth)


# ---------------------------------------------------------------- pipelines
def discovery(rec):
    return sg.discovery_status(mean_net_bps=rec["sel_mean"], cost_bps=rec["cost_bps"], n_obs=rec["n"], se_bps=rec["sel_se_nw"], effective_n=rec["n"], se_method="newey_west")


def rank_scores(recs, rule):
    if rule == "lower_bound":
        return np.array([r["sel_mean"] - r["sel_se_nw"] for r in recs])
    if rule == "z":
        return np.array([r["sel_mean"] / r["sel_se_nw"] for r in recs])
    if rule == "raw_mean":
        return np.array([r["sel_mean"] for r in recs])
    if rule == "old_t_iid":
        return np.array([r["sel_t_iid"] for r in recs])
    raise ValueError(rule)


def validation(rec):
    return sg.validation_status(fold_means_bps=[f[0] for f in rec["folds"]], fold_ses_bps=[f[1] for f in rec["folds"]],
                                neighbor_means_bps=rec["neighbors"], cost_stress_mean_bps=rec["stress"])


def confirm(cands, recs, slots, kind, L, alpha):
    """Returns indices confirmed under the policy (family-wise alpha over `slots`)."""
    cands = list(cands)[:slots]
    if not cands:
        return [], {}
    if kind == "bonf":
        crit = NORMAL.inv_cdf(1 - alpha / slots)
        return [i for i in cands if recs[i]["fwd_z"][L] >= crit], {}
    if kind == "holm":
        ps = sorted(((1 - NORMAL.cdf(recs[i]["fwd_z"][L]), i) for i in cands))
        out = []
        m = slots
        for k, (p, i) in enumerate(ps):
            if p <= alpha / (m - k):
                out.append(i)
            else:
                break
        return out, {}
    b = sg.sequential_boundaries(alpha / slots, tuple(l / LOOKS[-1] for l in LOOKS), kind=kind)
    out, when = [], {}
    for i in cands:
        for look, bk in zip(LOOKS, b):
            if recs[i]["fwd_z"][look] >= bk:
                out.append(i)
                when[i] = look
                break
    return out, when


def new_pipeline(recs, rank="lower_bound", val="notfail", slots=2, kind="bonf", L=2, alpha=0.05, budget=5):
    disc = [discovery(r) for r in recs]
    ok = [i for i, d in enumerate(disc) if d["status"] == sg.DISCOVERED and not d["cost_fragile"]]
    sc = rank_scores(recs, rank)
    to_val = sorted(ok, key=lambda i: sc[i], reverse=True)[:budget]
    vs = {i: validation(recs[i]) for i in to_val}
    if val == "strict":
        passed = [i for i in to_val if vs[i]["status"] == sg.VALIDATION_SUPPORTED]
    elif val == "notfail":
        passed = [i for i in to_val if vs[i]["status"] != sg.VALIDATION_FAILED]
    else:
        passed = list(to_val)
    passed = sorted(passed, key=lambda i: (vs[i]["z"] if val != "none" else sc[i]), reverse=True)
    conf, when = confirm(passed, recs, slots, kind, L, alpha)
    return dict(confirmed=conf, discovered=len(ok), to_val=len(to_val), passed_val=len(passed), when=when)


def old_pipeline(recs, tau=2.0):
    return [i for i, r in enumerate(recs) if r["sel_t_iid"] >= tau and r["test_total"] > 0]


def old_plus_confirmation(recs, slots=2, kind="bonf", L=2, alpha=0.05):
    acc = sorted(old_pipeline(recs), key=lambda i: recs[i]["sel_t_iid"], reverse=True)
    return confirm(acc, recs, slots, kind, L, alpha)[0]


def wilson(k, n):
    return gp.wilson(int(k), int(n))


def campaign_metrics(results, truths):
    """results: list of confirmed index lists; truths: list of truth arrays."""
    false = np.array([sum(not t[i] for i in c) for c, t in zip(results, truths)])
    true = np.array([sum(bool(t[i]) for i in c) for c, t in zip(results, truths)])
    ntrue = np.array([t.sum() for t in truths])
    acc = false + true
    fdp = np.where(acc > 0, false / np.maximum(acc, 1), 0.0)
    out = dict(fwer=dict(rate=round(float((false > 0).mean()), 3), ci95=wilson((false > 0).sum(), len(false))),
               fdr=dict(mean=round(float(fdp.mean()), 3), ci95=[round(float(fdp.mean() - 1.96 * fdp.std(ddof=1) / math.sqrt(len(fdp))), 3),
                                                              round(float(fdp.mean() + 1.96 * fdp.std(ddof=1) / math.sqrt(len(fdp))), 3)]))
    if ntrue.sum() > 0:
        tpr = true / np.maximum(ntrue, 1)
        out["tpr"] = dict(mean=round(float(tpr.mean()), 3), ci95=[round(float(tpr.mean() - 1.96 * tpr.std(ddof=1) / math.sqrt(len(tpr))), 3),
                                                                 round(float(tpr.mean() + 1.96 * tpr.std(ddof=1) / math.sqrt(len(tpr))), 3)])
    out["accepted_mean"] = round(float(acc.mean()), 3)
    return out


POLICIES = {
    "new_notfail_bonf2_2y": dict(val="notfail", slots=2, kind="bonf", L=2),
    "new_notfail_bonf2_3y": dict(val="notfail", slots=2, kind="bonf", L=3),
    "new_strict_bonf2_2y": dict(val="strict", slots=2, kind="bonf", L=2),
    "new_noval_bonf2_3y": dict(val="none", slots=2, kind="bonf", L=3),
    "new_notfail_bonf1_3y": dict(val="notfail", slots=1, kind="bonf", L=3),
    "new_notfail_bonf5_3y": dict(val="notfail", slots=5, kind="bonf", L=3),
    "new_notfail_holm2_3y": dict(val="notfail", slots=2, kind="holm", L=3),
    "new_notfail_obf2_max3y": dict(val="notfail", slots=2, kind="obf", L=3),
    "new_notfail_pocock2_max3y": dict(val="notfail", slots=2, kind="pocock", L=3),
    "new_notfail_bonf2_1y": dict(val="notfail", slots=2, kind="bonf", L=1),
}


def run_scenario(world, rng, name, n_campaigns, n_fam, n_true, rho, grid):
    t0 = time.perf_counter()
    allrecs, truths = [], []
    for _ in range(n_campaigns):
        recs, truth = campaign_data(world, rng, n_fam, n_true, rho, grid)
        allrecs.append(recs)
        truths.append(truth)
    t1 = time.perf_counter()
    res = dict(families=n_fam, true=n_true, rho=rho, grid=grid, campaigns=n_campaigns)
    res["old_tau2_no_forward"] = campaign_metrics([old_pipeline(r, 2.0) for r in allrecs], truths)
    res["old_tau_curve"] = {str(t): campaign_metrics([old_pipeline(r, t) for r in allrecs], truths) for t in TAUS}
    res["old_plus_confirmation_bonf2_2y"] = campaign_metrics([old_plus_confirmation(r, L=2) for r in allrecs], truths)
    res["old_plus_confirmation_bonf2_3y"] = campaign_metrics([old_plus_confirmation(r, L=3) for r in allrecs], truths)
    for pname, kw in POLICIES.items():
        outs = [new_pipeline(r, **kw) for r in allrecs]
        m = campaign_metrics([o["confirmed"] for o in outs], truths)
        m["stage_counts_mean"] = dict(discovered=round(float(np.mean([o["discovered"] for o in outs])), 2),
                                      to_validation=round(float(np.mean([o["to_val"] for o in outs])), 2),
                                      passed_validation=round(float(np.mean([o["passed_val"] for o in outs])), 2))
        if kw["kind"] in ("obf", "pocock"):
            looks = [w for o in outs for w in o["when"].values()]
            m["confirmation_look_years_mean"] = round(float(np.mean(looks)), 2) if looks else None
        res[pname] = m
    for a in (0.01, 0.10):
        res[f"new_notfail_bonf2_3y_alpha{a}"] = campaign_metrics([new_pipeline(r, val="notfail", slots=2, kind="bonf", L=3, alpha=a)["confirmed"] for r in allrecs], truths)
    if n_true > 0:
        rec_k = {}
        for rule in ("lower_bound", "z", "raw_mean", "old_t_iid"):
            rec_k[rule] = {}
            for K in (1, 3, 5, 10):
                hits = []
                for r, t in zip(allrecs, truths):
                    order = np.argsort(-rank_scores(r, rule))[:K]
                    hits.append(t[order].sum() / t.sum())
                rec_k[rule][str(K)] = round(float(np.mean(hits)), 3)
        res["recall_at_k"] = rec_k
        res["discovery_recall_true"] = round(float(np.mean([np.mean([discovery(r[i])["status"] == sg.DISCOVERED for i in np.flatnonzero(t)])
                                                            for r, t in zip(allrecs, truths)])), 3)
    tick(f"pipelines:{name}", t1)
    TIMERS[f"scenario:{name}"] = round(time.perf_counter() - t0, 1)
    print(name, json.dumps({k: v for k, v in res.items() if k not in ("old_tau_curve",)}, default=str)[:3000], flush=True)
    return res


# ---------------------------------------------------------------- single-family curves
def single_curves(world, rng, draws):
    out = {}
    for S in (0.0, 0.5, 1.0, 1.5, 2.0):
        recs = []
        for _ in range(draws):
            r, _ = campaign_data(world, rng, 1, 1 if S > 0 else 0, 0.0, True, sharpe=S if S > 0 else 1.0)
            recs.append(r[0])
        disc = [discovery(r)["status"] for r in recs]
        val = [validation(r)["status"] for r in recs]
        d = np.array([s == sg.DISCOVERED for s in disc])
        row = dict(
            old_discovery_t2=gp.rate([r["sel_t_iid"] >= 2 for r in recs]), old_complete=gp.rate([r["sel_t_iid"] >= 2 and r["test_total"] > 0 for r in recs]),
            old_test_false_rejection_given_t2=gp.rate([r["test_total"] <= 0 for r in recs if r["sel_t_iid"] >= 2]) if any(r["sel_t_iid"] >= 2 for r in recs) else None,
            new_discovered=gp.rate(d), new_underpowered=gp.rate([s == sg.UNDERPOWERED for s in disc]),
            new_unviable=gp.rate([s == sg.ECONOMICALLY_UNVIABLE for s in disc]),
            new_validation_failed_given_disc=gp.rate([v == sg.VALIDATION_FAILED for v, k in zip(val, d) if k]) if d.any() else None,
            new_validation_supported_given_disc=gp.rate([v == sg.VALIDATION_SUPPORTED for v, k in zip(val, d) if k]) if d.any() else None,
            effective_n_mean=round(float(np.mean([r["eff_n"] for r in recs])), 1), n_days=recs[0]["n"])
        for L in LOOKS:
            row[f"confirm_slot1_{L}y_given_disc"] = gp.rate([r["fwd_z"][L] >= NORMAL.inv_cdf(0.95) for r, k in zip(recs, d) if k]) if d.any() else None
            row[f"new_complete_notfail_slot1_{L}y"] = gp.rate([k and v != sg.VALIDATION_FAILED and r["fwd_z"][L] >= NORMAL.inv_cdf(0.95) for r, k, v in zip(recs, d, val)])
        b = sg.sequential_boundaries(0.05, (1 / 3, 2 / 3, 1.0), kind="obf")
        row["new_complete_notfail_slot1_obf_max3y"] = gp.rate([k and v != sg.VALIDATION_FAILED and any(r["fwd_z"][l] >= bb for l, bb in zip(LOOKS, b))
                                                              for r, k, v in zip(recs, d, val)])
        out[str(S)] = row
        print("single", S, {k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in row.items()}, flush=True)
    return out


def mde(curves, key, target=0.8):
    xs, ys = [], []
    for S in ("0.5", "1.0", "1.5", "2.0"):
        v = curves[S][key]
        xs.append(float(S))
        ys.append(v["rate"] if isinstance(v, dict) else np.nan)
    for i in range(1, len(xs)):
        if ys[i - 1] < target <= ys[i]:
            return round(xs[i - 1] + (target - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1]), 2)
    return "< 0.5" if ys[0] >= target else "> 2.0"


# ---------------------------------------------------------------- clustered rare events
def rare_events(world, rng, draws):
    n, nf = world.n, 365 * 2
    split = np.asarray(world.idx < av.HALVES["H2"][0])
    Q, H, TQ, TH, PC = (2.3, 2.6, 2.9), (1, 3), 2.6, 3, 0.004
    out = {}
    for edge in (0, 50, 100, 200, 400):
        rows = []
        for _ in range(draws):
            u = rng.standard_normal((n + nf, 3))
            common = rng.random(n + nf) < PC
            fi = gp.boot_index(rng, n, nf)
            R = np.vstack([world.R, world.R[fi]])
            F = np.vstack([world.F, world.F[fi]])
            hit_true = (u > TQ) | common[:, None]
            inj = np.zeros_like(R)
            for t, i in zip(*np.nonzero(hit_true)):
                inj[t + 1:t + 1 + TH, i] += edge / 1e4 / TH
            R = R + inj
            def evs(q, h, lo, hi):
                hit = (u > q) | common[:, None]
                ev = []
                for i in range(3):
                    nxt = -1
                    for t in np.flatnonzero(hit[lo:hi, i]) + lo:
                        if t <= nxt or t + h >= hi:
                            continue
                        ev.append((t, t + h, R[t + 1:t + 1 + h, i].sum() - F[t + 1:t + 1 + h, i].sum() - 2 * gp.COST))
                        nxt = t + h
                ev.sort()
                cid, end, c = [], -1, -1
                for s, e, _ in ev:
                    if s > end:
                        c += 1
                    end = max(end, e)
                    cid.append(c)
                net = np.array([e[2] for e in ev]) * 1e4
                return net, np.array(cid), np.array([e[0] for e in ev])
            cells = {}
            for q in Q:
                for h in H:
                    net, cid, st = evs(q, h, 0, n)
                    if len(net) < 3:
                        cells[(q, h)] = None
                        continue
                    se_c, G = sg.cluster_se(net, cid)
                    se_naive = net.std(ddof=1) / math.sqrt(len(net))
                    okh = all((split[st] == side).sum() >= 15 and net[split[st] == side].mean() > 0 for side in (True, False))
                    cells[(q, h)] = dict(mean=net.mean(), se_c=se_c, se_n=se_naive, n=len(net), G=G, okh=okh)
            pv = {str(k): (2 * (1 - NORMAL.cdf(abs(v["mean"] / v["se_c"]))) if v and v["se_c"] else 1.0) for k, v in cells.items()}
            qv = adjusted_pvalues(pv, method="BH")
            tc = cells[(TQ, TH)]
            if tc is None:
                continue
            old = qv[str((TQ, TH))] <= .10 and tc["mean"] > 0 and tc["okh"]
            d_cl = sg.discovery_status(mean_net_bps=tc["mean"], cost_bps=20.0, n_obs=tc["n"], se_bps=tc["se_c"], effective_n=tc["G"], se_method="interval_cluster")["status"]
            d_nv = sg.discovery_status(mean_net_bps=tc["mean"], cost_bps=20.0, n_obs=tc["n"], se_bps=tc["se_n"], se_method="iid")["status"]
            fnet, fcid, _ = evs(TQ, TH, n, n + nf)
            fse, _ = sg.cluster_se(fnet, fcid) if len(fnet) >= 3 else (None, 0)
            conf = bool(fse and fnet.mean() / fse >= NORMAL.inv_cdf(0.95))
            rows.append(dict(old=old, old_n100=old and tc["n"] >= 100, d_cl=d_cl, d_nv=d_nv, conf=conf, n=tc["n"], G=tc["G"],
                             t_naive=tc["mean"] / tc["se_n"] if tc["se_n"] else 0, t_cluster=tc["mean"] / tc["se_c"] if tc["se_c"] else 0))
        dc = [r["d_cl"] == sg.DISCOVERED for r in rows]
        out[str(edge)] = dict(
            draws=len(rows), events_mean=round(float(np.mean([r["n"] for r in rows])), 1), clusters_mean=round(float(np.mean([r["G"] for r in rows])), 1),
            naive_over_cluster_t_ratio=round(float(np.median([r["t_naive"] / r["t_cluster"] for r in rows if r["t_cluster"]])), 2),
            old_combo_rule=gp.rate([r["old"] for r in rows]), old_min100=gp.rate([r["old_n100"] for r in rows]),
            new_discovered_cluster_se=gp.rate(dc), new_discovered_naive_se=gp.rate([r["d_nv"] == sg.DISCOVERED for r in rows]),
            new_retained_cluster_se=gp.rate([r["d_cl"] in (sg.DISCOVERED, sg.UNDERPOWERED) for r in rows]),
            new_complete_fwd2y=gp.rate([k and r["conf"] for k, r in zip(dc, rows)]))
        print("rare", edge, {k: (v["rate"] if isinstance(v, dict) else v) for k, v in out[str(edge)].items()}, flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--campaigns", type=int, default=300)
    a = ap.parse_args()
    tracemalloc.start()
    t0 = time.perf_counter()
    world = gp.World()
    rng = np.random.default_rng(SEED)
    single = single_curves(world, rng, a.draws)
    scen = {}
    for name, kw in (("20fam_0true_rho05", dict(n_fam=20, n_true=0, rho=0.5, grid=True)), ("20fam_1true_rho05", dict(n_fam=20, n_true=1, rho=0.5, grid=True)),
                     ("20fam_3true_rho05", dict(n_fam=20, n_true=3, rho=0.5, grid=True)), ("20fam_1true_rho0", dict(n_fam=20, n_true=1, rho=0.0, grid=True)),
                     ("180trial_0true_rho05", dict(n_fam=180, n_true=0, rho=0.5, grid=False)), ("180trial_1true_rho05", dict(n_fam=180, n_true=1, rho=0.5, grid=False)),
                     ("180trial_3true_rho05", dict(n_fam=180, n_true=3, rho=0.5, grid=False))):
        scen[name] = run_scenario(world, rng, name, a.campaigns, **kw)
    rare = rare_events(world, rng, a.draws)
    mdes = {k: mde(single, k) for k in ("old_complete", "new_discovered", "new_complete_notfail_slot1_2y", "new_complete_notfail_slot1_3y",
                                         "new_complete_notfail_slot1_obf_max3y")}
    cur, peak = tracemalloc.get_traced_memory()
    res = dict(schema_version="gate_final_study_v1", plan_commit="7f6eb456", seed=SEED, draws=a.draws, campaigns=a.campaigns,
               single_family=single, mde_sharpe_at_80pct=mdes, scenarios=scen, rare_events=rare,
               runtime=dict(total_seconds=round(time.perf_counter() - t0, 1), **{k: round(v, 1) for k, v in TIMERS.items()}, peak_python_mb=round(peak / 1e6, 1)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_final_study.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("MDE", mdes, "runtime", res["runtime"])


if __name__ == "__main__":
    main()
