"""Information-family confluence atlas: which agreements/conflicts between data families carry 72h returns in trends.

Rules fixed in analysis/strategy_factory/ideas/confluence_atlas_20261012/HYPOTHESES.md (commit 5c744c4a) before
this tool was run. Discovery on 2022-03..2024-07 only; discovered cells tested untouched on 2024-07..2026-10.
Exploration only, not evidence.

Usage: python tools/confluence_atlas.py OUT_DIR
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
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
COOLDOWN = pd.Timedelta(hours=72)
NORMAL = __import__("statistics").NormalDist()
FAMILIES = {
    "F1_fiyat": ("trendle", "nötr", "karşı"),
    "F2_perp_akış": ("trendle", "nötr", "karşı"),
    "F3_OI": ("birikim", "düz", "çözülme"),
    "F4_funding": ("trend_kalabalık", "nötr", "karşı_kalabalık"),
    "F5_spot_akış": ("trendle", "nötr", "karşı"),
    "F6_coinbase": ("trendle", "nötr", "karşı"),
    "F7_premium": ("trendle", "nötr", "karşı"),
    "F8_vol": ("geniş", "normal", "sıkışık"),
}
CODES = (1, 0, -1)


def tri(x, hi=.5, lo=-.5):
    return np.where(np.isnan(x), np.nan, np.where(x >= hi, 1.0, np.where(x <= lo, -1.0, 0.0)))


def panel():
    frames, _ = cc.build()
    rows = []
    for s in cc.SYMBOLS:
        f = frames[s]
        a = cv.extras(f, s)
        keep = (f.index.hour % 4 == 0) & (f.index >= START) & (np.abs(np.nan_to_num(a["tsmom"])) >= .5) & np.isfinite(a["fwd_72"])
        d = np.sign(a["tsmom"])
        states = {
            "F1_fiyat": tri(d * a["r72_z"]), "F2_perp_akış": tri(d * a["pcvd72_z"]), "F3_OI": tri(a["oi72_z"]),
            "F4_funding": tri(d * a["funding_z"]), "F5_spot_akış": tri(d * a["scvd72_z"]), "F6_coinbase": tri(d * a["cb_premium_z"]),
            "F7_premium": tri(d * a["premium_z"]), "F8_vol": tri(a["rv7_rv90"], hi=1.25, lo=.8),
        }
        fund = np.nan_to_num(a["fund_fwd_72"])
        df = pd.DataFrame(dict(symbol=s, t=f.index, d=d, net_trend=d * a["fwd_72"] - 0.002 - d * fund,
                               net_against=-d * a["fwd_72"] - 0.002 + d * fund, **states))[keep]
        rows.append(df)
    return pd.concat(rows, ignore_index=True).sort_values("t", kind="stable")


def dedupe(sub):
    kept = []
    for _, g in sub.groupby("symbol", sort=False):
        last = None
        for i, t in zip(g.index, g["t"]):
            if last is None or t >= last + COOLDOWN:
                kept.append(i)
                last = t
    return sub.loc[kept]


def clustered(v, t):
    v = np.asarray(v, dtype=float)
    if len(v) < 3:
        return None
    blocks = (pd.DatetimeIndex(t).tz_convert(None).astype("int64") // (3 * 86400 * 10 ** 9))
    r = pd.Series(v - v.mean(), index=blocks).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(v) ** 2 * len(r) / (len(r) - 1) if len(r) > 2 else 0.0
    return float(v.mean() / math.sqrt(var)) if var > 0 else None


def label(cell):
    return " + ".join(f"{fam}={FAMILIES[fam][CODES.index(code)]}" for fam, code in cell)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    p = panel()
    print("decision points", len(p), flush=True)
    fams = list(FAMILIES)
    results = []
    for level in (1, 2, 3):
        for combo in itertools.combinations(fams, level):
            for codes in itertools.product(CODES, repeat=level):
                mask = np.ones(len(p), bool)
                for fam, code in zip(combo, codes):
                    mask &= (p[fam].to_numpy() == code)
                if mask.sum() < 40:
                    continue
                ev = dedupe(p[mask])
                tr, te = ev[ev["t"] < SPLIT], ev[ev["t"] >= SPLIT]
                cell = tuple(zip(combo, codes))
                row = dict(level=level, cell=label(cell), n_train=len(tr), n_test=len(te))
                for side, col in (("TREND", "net_trend"), ("KARŞI", "net_against")):
                    row[side] = dict(train_bps=round(float(tr[col].mean() * 1e4), 1) if len(tr) else None, train_t=clustered(tr[col], tr["t"]),
                                     test_bps=round(float(te[col].mean() * 1e4), 1) if len(te) else None, test_t=clustered(te[col], te["t"]))
                results.append(row)
    print("cells measured", len(results), flush=True)
    discovered = []
    for r in results:
        need = 3.0 if r["level"] == 3 else 2.5
        ok = [s for s in ("TREND", "KARŞI") if r["n_train"] >= 40 and (r[s]["train_bps"] or 0) > 0 and (r[s]["train_t"] or 0) >= need]
        if ok:
            r["direction"] = max(ok, key=lambda s: r[s]["train_t"])
            discovered.append(r)
    tested = {f"{i}": float(1 - NORMAL.cdf(r[r["direction"]]["test_t"])) for i, r in enumerate(discovered)
              if r["n_test"] >= 20 and r[r["direction"]]["test_t"] is not None}
    q = adjusted_pvalues(tested, method="BH") if tested else {}
    for i, r in enumerate(discovered):
        side = r["direction"]
        r["q_bh"] = round(float(q[str(i)]), 4) if str(i) in q else None
        r["passed"] = bool(r["q_bh"] is not None and r["q_bh"] <= .10 and (r[side]["test_bps"] or 0) > 0)
    consistency = {}
    for lvl in (1, 2, 3):
        signs = [np.sign(r["TREND"]["train_bps"]) == np.sign(r["TREND"]["test_bps"]) for r in results
                 if r["level"] == lvl and r["n_train"] >= 40 and r["n_test"] >= 20 and r["TREND"]["test_bps"] is not None]
        consistency[lvl] = dict(cells=len(signs), same_sign_share=round(float(np.mean(signs)), 3) if signs else None)
    passed = [r for r in discovered if r["passed"]]
    fam_count = {f: sum(f in r["cell"] for r in passed) for f in fams}
    out.mkdir(parents=True, exist_ok=True)
    (out / "confluence_atlas.json").write_text(json.dumps(dict(schema_version="confluence_atlas_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        hypotheses_commit="5c744c4a", cells_measured=len(results), discovered=len(discovered), passed=len(passed),
        sign_consistency=consistency, family_count_in_passed=fam_count, discovered_cells=discovered, all_cells=results), indent=1, default=str), encoding="utf-8")
    print(f"discovered {len(discovered)}, passed {len(passed)}; consistency {consistency}; families {fam_count}")
    for r in sorted(discovered, key=lambda r: (not r["passed"], -(r[r["direction"]]["test_t"] or -9))):
        s = r["direction"]
        print(("PASS " if r["passed"] else "fail ") + f"L{r['level']} {s} | {r['cell']} | train {r['n_train']} {r[s]['train_bps']} t{r[s]['train_t']:.2f} | "
              f"test {r['n_test']} {r[s]['test_bps']} t{(r[s]['test_t'] or float('nan')):.2f} q{r['q_bh']}", flush=True)


if __name__ == "__main__":
    main()
