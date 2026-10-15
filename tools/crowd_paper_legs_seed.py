"""Seed for tools/crowd_paper_legs.py from research (crowd_stack_robust.Lab, maker P3, 2022-03 -> 2026-10-14).

sigma_ref = std of the research maker P3 daily nets over the full research sample; a_daily_before_start = the 60 research daily nets
before --start. --research-out also writes research A and B (B / k = A x clip(sigma_ref / vol60, 0.25, 2)) daily nets for parity.
Usage: python tools/crowd_paper_legs_seed.py OUT.json [--start 2026-10-14] [--research-out R.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowd_stack_robust as sr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="2026-10-14")
    ap.add_argument("--research-out")
    a = ap.parse_args()
    x = sr.Lab().p3(1, 0, 0, 0)
    sig = float(x.std())
    t0 = pd.Timestamp(a.start, tz="UTC")
    pre = x[x.index < t0].iloc[-60:]
    Path(a.out).write_text(json.dumps(dict(schema_version="crowd_paper_legs_seed_v1", source="crowd_stack_robust.Lab.p3(maker)", sigma_ref=sig,
                                           a_daily_before_start={d.strftime("%Y-%m-%dT%H:%M:%SZ"): float(v) for d, v in pre.items()}), indent=1))
    if a.research_out:
        b = sr.apply_dvt(x, 60, (0.25, 2.0)) * sig
        Path(a.research_out).write_text(json.dumps({d.strftime("%Y-%m-%d"): [float(x[d]), float(b[d])] for d in x.index if d >= t0}))
    print("sigma_ref", sig, "pre days", len(pre))


if __name__ == "__main__":
    main()
