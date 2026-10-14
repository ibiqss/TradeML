"""POST-HOC (after gate_power_study results): campaign variants of the staged pipeline on the same synthetic families.

Variants (all with the discovery -> top-5 validation -> 2 confirmation slots structure of the plan):
  strict_2y   validation must be SUPPORTED, 2 years forward (the pre-registered design)
  notfail_2y  validation only blocks VALIDATION_FAILED (INCONCLUSIVE passes), 2 years forward
  notfail_3y  as above, 3 years forward
  noval_3y    validation skipped (advisory only), 3 years forward
Usage: python tools/gate_power_posthoc.py OUT_DIR [--campaigns 500]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gate_power_study as gp  # noqa: E402
from research.validation import staged_gates as sg  # noqa: E402

VARIANTS = dict(strict_2y=({sg.VALIDATION_SUPPORTED}, 2), notfail_2y=({sg.VALIDATION_SUPPORTED, sg.INCONCLUSIVE}, 2),
                notfail_3y=({sg.VALIDATION_SUPPORTED, sg.INCONCLUSIVE}, 3), noval_3y=(None, 3))


def run(world, rng, n_campaigns, true_families, families=20, budget_val=5, slots=2):
    acc = {v: dict(false=[], true=[]) for v in VARIANTS}
    old = dict(false=[], true=[])
    for _ in range(n_campaigns):
        fams = [(i < true_families, gp.daily_family(world, rng, gp.DELTA[1.0] if i < true_families else 0.0)) for i in range(families)]
        old["false"].append(sum(1 for t, r in fams if r["old_full"] and not t))
        old["true"].append(sum(1 for t, r in fams if r["old_full"] and t))
        promoted = sg.promote_for_validation({i: r["disc"] for i, (_, r) in enumerate(fams)}, budget_val, require_robust=False)
        to_val = [i for i, v in promoted.items() if v["status"] == sg.REQUIRES_VALIDATION]
        for name, (ok, yrs) in VARIANTS.items():
            cand = to_val if ok is None else [i for i in to_val if fams[i][1]["val"]["status"] in ok]
            key = (lambda i: fams[i][1]["disc"]["lower_bound_bps"]) if ok is None else (lambda i: fams[i][1]["val"]["z"])
            cand = sorted(cand, key=key, reverse=True)[:slots]
            conf = [i for i in cand if gp.confirm(fams[i][1]["fwd"][yrs], slots)]
            acc[name]["false"].append(sum(not fams[i][0] for i in conf))
            acc[name]["true"].append(sum(fams[i][0] for i in conf))
    def summ(d):
        f, t = np.array(d["false"]), np.array(d["true"])
        a = f + t
        return dict(fwer=gp.rate(f > 0), fdr=round(float(np.mean(np.where(a > 0, f / np.maximum(a, 1), 0))), 3),
                    true_detection=round(float(t.mean() / true_families), 3) if true_families else None)
    return dict(old_complete=summ(old), **{k: summ(v) for k, v in acc.items()})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--campaigns", type=int, default=500)
    a = ap.parse_args()
    world = gp.World()
    rng = np.random.default_rng(gp.SEED + 7)
    res = dict(schema_version="gate_power_posthoc_v1", status="POST_HOC_AFTER_RESULTS", campaigns=a.campaigns,
               mixed_2_true_of_20=run(world, rng, a.campaigns, 2), all_null_20=run(world, rng, a.campaigns, 0))
    print(json.dumps(res, indent=1))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "gate_power_posthoc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
