"""Re-run an earlier scan with the real taker round trip (plan analysis/reports/cost_recheck_20261031/PLAN_cost_recheck.md).

The tool's own source is executed under its own path (imports and ROOT unchanged) with the 20 bps taker round trip replaced by 10 bps; nothing
else changes. Output goes to analysis/generated/cost_recheck/<tool>.
Usage: python tools/cost_recheck.py TOOL [ROUND_TRIP]   (ROUND_TRIP 0.002 re-runs the baseline into analysis/generated/cost_recheck_base)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = "0.001"
PATCHES = {  # tool -> [(exact source text, replacement)]; each must occur
    "playbook_study": [("COST = 0.002", f"COST = {REAL}")],
    "playbook2_wf": [("COST, SEED, DRAWS = 0.002,", f"COST, SEED, DRAWS = {REAL},")],
    "playbook_param_wf": [],  # uses playbook_study.COST
    "intraday_atlas": [("TAKER, MAKER = 0.002, 0.0004", f"TAKER, MAKER = {REAL}, 0.0004")],
    "confluence_atlas": [('a["fwd_72"] - 0.002 - d * fund', f'a["fwd_72"] - {REAL} - d * fund'), ('a["fwd_72"] - 0.002 + d * fund', f'a["fwd_72"] - {REAL} + d * fund')],
    "exit_policy_study": [("COST, MAX_H, PATH_H = 0.002,", f"COST, MAX_H, PATH_H = {REAL},")],
    "long_hold_study": [("COST, LONGEST, SEED, DRAWS = 0.002,", f"COST, LONGEST, SEED, DRAWS = {REAL},")],
    "liquidity_sweep": [("HOLD_H, COST, RISK, LEV = 200, 0.0005, 0.0025, 1.0, 168, 0.002,", f"HOLD_H, COST, RISK, LEV = 200, 0.0005, 0.0025, 1.0, 168, {REAL},")],
    "alpha_validation": [("sd * fwd[i] - 0.002 - sd * fund[i]", f"sd * fwd[i] - {REAL} - sd * fund[i]"), ("sd * fwd[pick] - 0.002 - sd * fund[pick]", f"sd * fwd[pick] - {REAL} - sd * fund[pick]"),
                         ('led["gross"] + 0.002', f'led["gross"] + {REAL}')],
}
ARGS = {"alpha_validation": ["e1"]}


def main():
    global REAL
    tool = sys.argv[1]
    base = len(sys.argv) > 2 and sys.argv[2] == "0.002"
    REAL = sys.argv[2] if len(sys.argv) > 2 else REAL
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    import playbook_study as ps  # shared helpers of the playbook / exit / hold studies read ps.COST at call time
    ps.COST = float(REAL)
    path = ROOT / "tools" / f"{tool}.py"
    src = path.read_text(encoding="utf-8")
    for old, new in PATCHES[tool]:
        assert old in src, f"{tool}: patch target not found: {old}"
        src = src.replace(old, new.replace("0.001", REAL))
    out = ROOT / ("analysis/generated/cost_recheck_base" if base else "analysis/generated/cost_recheck") / tool
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(path), *ARGS.get(tool, []), str(out)]
    exec(compile(src, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})


if __name__ == "__main__":
    main()
