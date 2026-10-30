"""Compare each tool's own pass flags at 20 bps (baseline re-run) and 10 bps (plan analysis/reports/cost_recheck_20261031/PLAN_cost_recheck.md).

Every boolean leaf named passed / *_passed / accepted in the tool's JSON is matched by its path. Revived = False at 20 bps, True at 10 bps.
Usage: python tools/cost_recheck_compare.py OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE, REAL = ROOT / "analysis/generated/cost_recheck_base", ROOT / "analysis/generated/cost_recheck"


def flags(x, path=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}/{k}"
            if isinstance(v, bool) and (k == "passed" or k.endswith("_passed") or k == "accepted"):
                out[p] = v
            else:
                out.update(flags(v, p))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            key = v.get("cell") or v.get("name") or v.get("key") or i if isinstance(v, dict) else i
            out.update(flags(v, f"{path}[{key}]"))
    return out


def main():
    res = {}
    for d in sorted(p for p in REAL.iterdir() if p.is_dir()):
        for f in d.glob("*.json"):
            b = BASE / d.name / f.name
            if not b.exists():
                continue
            fb, fr = flags(json.loads(b.read_text(encoding="utf-8"))), flags(json.loads(f.read_text(encoding="utf-8")))
            common = sorted(set(fb) & set(fr))
            res[f"{d.name}/{f.name}"] = dict(flags=len(common), pass_20bps=sum(fb[k] for k in common), pass_10bps=sum(fr[k] for k in common),
                                             revived=[k for k in common if fr[k] and not fb[k]], lost=[k for k in common if fb[k] and not fr[k]])
            r = res[f"{d.name}/{f.name}"]
            print(f"{d.name:20s} flags {r['flags']:4d}  pass 20 bps {r['pass_20bps']:3d}  10 bps {r['pass_10bps']:3d}  revived {len(r['revived'])}", flush=True)
            for k in r["revived"]:
                print("    +", k, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
