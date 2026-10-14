"""Old vs staged gates on synthetic alpha injected into real BTC/ETH/SOL returns (Phases 2 and 6).

Plan: analysis/strategy_factory/ideas/gate_refactor_20261014/PLAN.md (commit 1cb4597e), written before results.
Usage: python tools/gate_power_study.py OUT_DIR [--draws 1000] [--campaigns 500]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import alpha_validation as av  # noqa: E402
from research.validation import staged_gates as sg  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SEED = 20261014
DELTA = {0.0: 0.0, 0.5: 11.55e-4, 1.0: 19.60e-4, 1.5: 26.79e-4, 2.0: 34.74e-4}
FWD_YEARS = (1, 2, 3)
BLOCK = 20
COST = av.COST_SIDE
TIMERS = dict(history_grid=0.0, forward=0.0, gates=0.0, events=0.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def rate(flags):
    flags = np.asarray(flags, dtype=bool)
    return dict(rate=round(float(flags.mean()), 3), ci95=wilson(int(flags.sum()), len(flags)), n=int(len(flags)))


def ar1(rng, n, m, phi=0.9):
    e = rng.standard_normal((n, m)) * math.sqrt(1 - phi ** 2)
    e[0] = rng.standard_normal(m)
    return lfilter([1.0], [1.0, -phi], e, axis=0)


def smooth(x, L):
    if L == 1:
        return x
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    t = np.arange(len(x))
    lo = np.maximum(0, t + 1 - L)
    return (c[t + 1] - c[lo]) / (t + 1 - lo)[:, None]


def pnl(w, R, F, cost=COST):
    held = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    dw = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0))
    trade = np.vstack([np.zeros((1, w.shape[1])), dw[:-1]])
    c = cost * trade.sum(axis=1) / 3
    return (held * (R - F)).sum(axis=1) / 3 - c, c


def boot_index(rng, n_src, n_out):
    starts = rng.integers(0, n_src - BLOCK, int(math.ceil(n_out / BLOCK)))
    return (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n_out]


def ms(x):
    x = np.asarray(x)
    return float(x.mean() * 1e4), float(x.std(ddof=1) / math.sqrt(len(x)) * 1e4)


class World:
    def __init__(self):
        self.idx, self.R, self.F = av.daily_panel()
        self.n = len(self.idx)
        self.sel = np.asarray(self.idx < av.SEL[1])
        self.test = ~self.sel
        t_idx = np.flatnonzero(self.test)
        self.test_halves = (t_idx[: len(t_idx) // 2], t_idx[len(t_idx) // 2:])
        self.nf = 365 * max(FWD_YEARS)


def daily_family(world, rng, delta, shuffle=False):
    t0 = time.perf_counter()
    n, nf = world.n, world.nf
    x = ar1(rng, n + nf, 3)
    s_true = -np.sign(x) * (np.abs(x) > 0.5)
    fi = boot_index(rng, n, nf)
    R = np.vstack([world.R, world.R[fi]])
    F = np.vstack([world.F, world.F[fi]])
    R = R + delta * np.vstack([np.zeros((1, 3)), s_true[:-1]])
    xs = np.roll(x, int(rng.integers(200, 800)), axis=0) if shuffle else x
    sm = {L: smooth(xs, L) for L in av.L_GRID}
    cells = {}
    hist = slice(0, n)
    for di, d in enumerate(av.DIRS):
        for ki, k in enumerate(av.K_GRID):
            for li, L in enumerate(av.L_GRID):
                w = d * np.sign(sm[L]) * (np.abs(sm[L]) > k)
                p, c = pnl(w[hist], R[hist], F[hist])
                cells[(di, ki, li)] = dict(w=w, p=p, c=c)
    for v in cells.values():
        v["sel_sharpe"] = av.sharpe(v["p"][world.sel])
    def plateau(ix):
        vals = [cells[ix]["sel_sharpe"]]
        di, ki, li = ix
        for nb in ((di, ki - 1, li), (di, ki + 1, li), (di, ki, li - 1), (di, ki, li + 1)):
            if nb in cells:
                vals.append(cells[nb]["sel_sharpe"])
        return float(np.median(vals))
    pick = max(cells, key=plateau)
    TIMERS["history_grid"] += time.perf_counter() - t0
    t1 = time.perf_counter()
    P = cells[pick]
    ps, pt = P["p"][world.sel], P["p"][world.test]
    out = dict(pick=pick, near_true=bool(pick[0] == av.TRUE_CELL[0] and abs(pick[1] - av.TRUE_CELL[1]) <= 1 and abs(pick[2] - av.TRUE_CELL[2]) <= 1))
    out["old_disc"] = av.tstat(ps) >= 2
    out["old_full"] = out["old_disc"] and av.total(pt) > 0
    m, se = ms(ps)
    disc = sg.discovery_status(mean_net_bps=m, cost_bps=float(P["c"][world.sel].mean() * 1e4), n_obs=int(len(ps)), se_bps=se, se_method="iid")
    out["disc"] = disc
    folds = [ms(P["p"][h]) for h in world.test_halves]
    di, ki, li = pick
    nbs = [nb for nb in ((di, ki - 1, li), (di, ki + 1, li), (di, ki, li - 1), (di, ki, li + 1)) if nb in cells]
    stress, _ = pnl(P["w"][hist], R[hist], F[hist], cost=1.5 * COST)
    val = sg.validation_status(fold_means_bps=[f[0] for f in folds], fold_ses_bps=[f[1] for f in folds],
                               neighbor_means_bps=[float(cells[nb]["p"][world.test].mean() * 1e4) for nb in nbs],
                               cost_stress_mean_bps=float(stress[world.test].mean() * 1e4))
    out["val"] = val
    TIMERS["gates"] += time.perf_counter() - t1
    t2 = time.perf_counter()
    fp, _ = pnl(P["w"], R, F)
    out["fwd"] = {}
    for yrs in FWD_YEARS:
        seg = fp[n:n + 365 * yrs]
        out["fwd"][yrs] = ms(seg) + (len(seg),)
    TIMERS["forward"] += time.perf_counter() - t2
    return out


def confirm(fwd, slots):
    m, se, nobs = fwd
    return sg.confirmation_status(forward_mean_bps=m, forward_se_bps=se, n_obs=nobs, planned_n=nobs, previously_seen=False,
                                  parameters_frozen=True, preregistered=True, slots=slots)["status"] == sg.FORWARD_CONFIRMED


def single_family_curves(world, rng, draws):
    curves = {}
    for S, delta in DELTA.items():
        rows = [daily_family(world, rng, delta) for _ in range(draws)]
        curves[str(S)] = summarize_rows(rows)
        print("daily", S, {k: v["rate"] for k, v in curves[str(S)].items() if isinstance(v, dict) and "rate" in v}, flush=True)
    rows = [daily_family(world, rng, DELTA[1.0], shuffle=True) for _ in range(draws)]
    curves["shuffled_label_sharpe_1.0"] = summarize_rows(rows)
    print("shuffled", {k: v["rate"] for k, v in curves["shuffled_label_sharpe_1.0"].items() if isinstance(v, dict) and "rate" in v}, flush=True)
    return curves


def summarize_rows(rows):
    disc = [r["disc"]["status"] == sg.DISCOVERED for r in rows]
    out = dict(
        old_discovery=rate([r["old_disc"] for r in rows]), old_complete=rate([r["old_full"] for r in rows]),
        new_discovery=rate(disc), new_discovery_underpowered=rate([r["disc"]["status"] == sg.UNDERPOWERED for r in rows]),
        new_discovery_retained=rate([r["disc"]["status"] in (sg.DISCOVERED, sg.UNDERPOWERED) for r in rows]),
        new_validation_supported_given_disc=rate([r["val"]["status"] == sg.VALIDATION_SUPPORTED for r, d in zip(rows, disc) if d]) if any(disc) else None,
        new_validation_failed_given_disc=rate([r["val"]["status"] == sg.VALIDATION_FAILED for r, d in zip(rows, disc) if d]) if any(disc) else None,
        pick_near_true_rule=rate([r["near_true"] for r in rows]))
    for yrs in FWD_YEARS:
        out[f"new_complete_fwd{yrs}y"] = rate([d and r["val"]["status"] == sg.VALIDATION_SUPPORTED and confirm(r["fwd"][yrs], 1) for r, d in zip(rows, disc)])
        out[f"new_complete_valnotfailed_fwd{yrs}y"] = rate([d and r["val"]["status"] != sg.VALIDATION_FAILED and confirm(r["fwd"][yrs], 1) for r, d in zip(rows, disc)])
        out[f"confirmation_only_given_disc_fwd{yrs}y"] = rate([confirm(r["fwd"][yrs], 1) for r, d in zip(rows, disc) if d]) if any(disc) else None
    return out


def campaigns(world, rng, n_campaigns, true_families, families=20, budget_val=5, slots=2):
    stats = dict(old_false=[], old_true=[], new_false=[], new_true=[], new_disc=[], new_val=[], new_conf_entry=[], old_acc=[])
    for _ in range(n_campaigns):
        fams = [(i < true_families, daily_family(world, rng, DELTA[1.0] if i < true_families else 0.0)) for i in range(families)]
        old_acc = [is_true for is_true, r in fams if r["old_full"]]
        stats["old_acc"].append(len(old_acc))
        stats["old_false"].append(sum(not t for t in old_acc))
        stats["old_true"].append(sum(old_acc))
        disc = {i: r["disc"] for i, (_, r) in enumerate(fams)}
        promoted = sg.promote_for_validation(disc, budget_val, require_robust=False)  # v1 design: iid SE
        to_val = [i for i, v in promoted.items() if v["status"] == sg.REQUIRES_VALIDATION]
        supported = [i for i in to_val if fams[i][1]["val"]["status"] == sg.VALIDATION_SUPPORTED]
        supported = sorted(supported, key=lambda i: fams[i][1]["val"]["z"], reverse=True)[:slots]
        confirmed = [i for i in supported if confirm(fams[i][1]["fwd"][2], slots)]
        stats["new_disc"].append(sum(v["status"] == sg.DISCOVERED for v in disc.values()))
        stats["new_val"].append(len(to_val))
        stats["new_conf_entry"].append(len(supported))
        stats["new_false"].append(sum(not fams[i][0] for i in confirmed))
        stats["new_true"].append(sum(fams[i][0] for i in confirmed))
    st = {k: np.array(v) for k, v in stats.items()}
    def fdr(false, true):
        acc = false + true
        return float(np.mean(np.where(acc > 0, false / np.maximum(acc, 1), 0.0)))
    res = dict(campaigns=n_campaigns, families=families, true_families=true_families, true_sharpe=1.0,
               old=dict(fwer=rate(st["old_false"] > 0), fdr=round(fdr(st["old_false"], st["old_true"]), 3),
                        true_detection=round(float(st["old_true"].mean() / true_families), 3) if true_families else None,
                        accepted_mean=round(float(st["old_acc"].mean()), 2)),
               new=dict(fwer=rate(st["new_false"] > 0), fdr=round(fdr(st["new_false"], st["new_true"]), 3),
                        true_detection=round(float(st["new_true"].mean() / true_families), 3) if true_families else None,
                        retained_mean=dict(discovered=round(float(st["new_disc"].mean()), 2), to_validation=round(float(st["new_val"].mean()), 2),
                                           to_confirmation=round(float(st["new_conf_entry"].mean()), 2),
                                           confirmed=round(float((st["new_false"] + st["new_true"]).mean()), 2))))
    print("campaign", true_families, json.dumps(res), flush=True)
    return res


def event_family(world, rng, edge_bps, draws):
    t0 = time.perf_counter()
    n, nf = world.n, 365 * 2
    split = np.asarray(world.idx < av.HALVES["H2"][0])
    Q, H, TQ, TH = (2.0, 2.37, 2.75), (1, 3), 2.37, 3
    rows = []
    for _ in range(draws):
        u = rng.standard_normal((n + nf, 3))
        fi = boot_index(rng, n, nf)
        R = np.vstack([world.R, world.R[fi]])
        F = np.vstack([world.F, world.F[fi]])
        inj = np.zeros_like(R)
        for t, i in zip(*np.nonzero(u > TQ)):
            inj[t + 1:t + 1 + TH, i] += edge_bps / 1e4 / TH
        R = R + inj
        def events(q, h, lo, hi):
            out = []
            for i in range(3):
                nxt = -1
                for t in np.flatnonzero(u[lo:hi, i] > q) + lo:
                    if t <= nxt or t + h >= hi:
                        continue
                    out.append((t, t + h, R[t + 1:t + 1 + h, i].sum() - F[t + 1:t + 1 + h, i].sum() - 2 * COST))
                    nxt = t + h
            return sorted(out)
        def cluster_stats(ev):
            if len(ev) < 2:
                return None
            cid, end, c = [], -1, -1
            for s, e, _ in ev:
                if s > end:
                    c += 1
                end = max(end, e)
                cid.append(c)
            net = np.array([x[2] for x in ev])
            resid = pd.Series(net - net.mean()).groupby(np.array(cid)).sum().to_numpy()
            G = len(resid)
            se = math.sqrt((resid ** 2).sum() * G / max(G - 1, 1)) / len(net) if G > 1 else float("nan")
            return dict(mean=float(net.mean() * 1e4), se=float(se * 1e4), n=len(net), clusters=G, net=net, starts=np.array([x[0] for x in ev]))
        cells = {(q, h): cluster_stats(events(q, h, 0, n)) for q in Q for h in H}
        pv = {}
        okh = {}
        for k, c in cells.items():
            if c is None or not (c["se"] > 0):
                pv[f"{k}"] = 1.0
                okh[k] = False
                continue
            z = c["mean"] / c["se"]
            pv[f"{k}"] = float(2 * (1 - av.NORMAL.cdf(abs(z))))
            h1 = split[c["starts"]]
            okh[k] = bool(z > 0 and all((h1 == side).sum() >= 15 and c["net"][h1 == side].mean() > 0 for side in (True, False)))
        q = adjusted_pvalues(pv, method="BH")
        tc = cells[(TQ, TH)]
        old_pass = tc is not None and q[f"{(TQ, TH)}"] <= .10 and okh[(TQ, TH)]
        disc = sg.discovery_status(mean_net_bps=tc["mean"] if tc else 0.0, cost_bps=20.0, n_obs=tc["n"] if tc else 0,
                                   se_bps=tc["se"] if tc else None, se_method="cluster", effective_n=tc["clusters"] if tc else 0)
        fw = cluster_stats(events(TQ, TH, n, n + nf))
        conf = fw is not None and fw["se"] > 0 and sg.confirmation_status(forward_mean_bps=fw["mean"], forward_se_bps=fw["se"], n_obs=fw["n"], planned_n=fw["n"],
                                                                           previously_seen=False, parameters_frozen=True, preregistered=True, slots=1)["status"] == sg.FORWARD_CONFIRMED
        rows.append(dict(old=old_pass, old_n100=bool(old_pass and tc["n"] >= 100), disc=disc["status"], conf=conf, n=tc["n"] if tc else 0,
                         clusters=tc["clusters"] if tc else 0, fwd_n=fw["n"] if fw else 0))
    TIMERS["events"] += time.perf_counter() - t0
    d = [r["disc"] == sg.DISCOVERED for r in rows]
    res = dict(edge_bps=edge_bps, old_combo_rule=rate([r["old"] for r in rows]), old_min100_trades=rate([r["old_n100"] for r in rows]),
               new_discovered=rate(d), new_retained=rate([r["disc"] in (sg.DISCOVERED, sg.UNDERPOWERED) for r in rows]),
               new_rejected_unviable=rate([r["disc"] == sg.ECONOMICALLY_UNVIABLE for r in rows]),
               new_complete_fwd2y=rate([a and r["conf"] for a, r in zip(d, rows)]),
               events_mean=round(float(np.mean([r["n"] for r in rows])), 1), clusters_mean=round(float(np.mean([r["clusters"] for r in rows])), 1),
               forward_events_mean=round(float(np.mean([r["fwd_n"] for r in rows])), 1))
    print("event", edge_bps, {k: (v["rate"] if isinstance(v, dict) else v) for k, v in res.items()}, flush=True)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--campaigns", type=int, default=500)
    a = ap.parse_args()
    out = Path(a.out)
    world = World()
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    curves = single_family_curves(world, rng, a.draws)
    camp = dict(mixed_2_true_of_20=campaigns(world, rng, a.campaigns, 2), all_null_20=campaigns(world, rng, a.campaigns, 0))
    events = {str(e): event_family(world, rng, e, a.draws) for e in (0, 10, 20, 40, 100, 200, 400)}
    res = dict(schema_version="gate_power_study_v1", plan_commit="1cb4597e", seed=SEED, draws=a.draws, n_campaigns=a.campaigns,
               setup=dict(days=world.n, forward_years=FWD_YEARS, block_bootstrap_days=BLOCK, delta_daily=DELTA),
               daily_family=curves, campaigns=camp, event_family=events,
               runtime_seconds=dict(total=round(time.perf_counter() - t0, 1), **{k: round(v, 1) for k, v in TIMERS.items()}))
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_power_study.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
