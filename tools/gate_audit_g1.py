"""G1 candidate-flow audit over real tool runs made in legacy and staged mode (see gate_audit_20261014/PLAN.md).

Usage: python tools/gate_audit_g1.py RUN_DIR OUT_DIR
RUN_DIR holds legacy/<tool>/ and staged/<tool>/ outputs plus registry/trials.jsonl (written by a run with
TRADEBOTU_TRIAL_REGISTRY pointing there). Read-only over the runs.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.validation import staged_gates as sg  # noqa: E402
from research.validation.trial_registry import TrialRegistry  # noqa: E402

IDEAS = ROOT / "analysis/strategy_factory/ideas"
TOOLS = {
    "crowd_5m": dict(legacy="crowd_5m.json", staged="crowd_5m_staged.json", campaign="crowd_5m", committed="crowd_5m_20261014/crowd_5m.json"),
    "indicator_sweep": dict(legacy="indicator_sweep.json", staged="indicator_sweep_staged.json", campaign="indicator_sweep", committed="indicator_sweep_20261012/indicator_sweep.json"),
    "combo_context_A": dict(legacy="combo_context_A.json", staged="combo_context_A_staged.json", campaign="combo_context_A", committed="combo_context_20261012/combo_context_A.json"),
    "lessons40": dict(legacy="lessons.json", staged="lessons40_staged.json", campaign="lessons40", committed="lessons40_20261013/lessons.json"),
    "playbook_params": dict(legacy="playbook_params.json", staged="playbook_params_staged.json", campaign="playbook_param_wf", committed="playbook_params_20261012/playbook_params.json"),
    "playbooks2": dict(legacy="playbooks2.json", staged="playbooks2_staged.json", campaign="playbook2_wf:playbooks2", committed="playbooks2_20261012/playbooks2.json"),
    "intraday_atlas": dict(legacy="intraday_atlas.json", staged="intraday_atlas_staged.json", campaign="intraday_atlas", committed="intraday_atlas_20261012/intraday_atlas.json"),
}
KEPT = {sg.DISCOVERED, sg.UNDERPOWERED, sg.REQUIRES_VALIDATION}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def legacy_accepted_ids(name, leg):
    """Candidate ids the legacy rule accepts (ids match the staged adapters)."""
    if name == "crowd_5m":
        return {f"W{r['W_bars']}_k{r['k']}_H{r['H_bars']}" for r in leg["cells"] if r["works"]}
    if name == "indicator_sweep":
        return {f"{r['rule']}|{r['tf']}|{r['leg']}" for r in leg["rows"] if r["passed"]}
    if name == "combo_context_A":
        return {f"{r['state']}|{r['horizon']}" for r in leg if r.get("passed")}
    if name == "lessons40":
        return {k for k, v in leg["hypotheses"].items() if v["verified_in_history"]}
    if name in ("playbook_params", "playbooks2"):
        return {f"{k}|{tuple(v['chosen_params'])}" for k, v in leg["playbooks"].items() if v.get("passed") and v.get("chosen_params")}
    if name == "intraday_atlas":
        return {f"{c['cell']}|{c['direction']}|{c['horizon']}" for c in leg["summary"]["taker"]["cells"] if c.get("taker_passed")}
    raise ValueError(name)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    reg = TrialRegistry(run / "registry" / "trials.jsonl")
    rows = reg.load()  # verifies line hashes
    res = dict(schema_version="gate_audit_g1_v1", run_dir=str(run), registry_rows=len(rows), tools={})
    for name, spec in TOOLS.items():
        lp, sp_leg, sp = run / "legacy" / name / spec["legacy"], run / "staged" / name / spec["legacy"], run / "staged" / name / spec["staged"]
        entry = dict(legacy_run_ok=lp.exists(), staged_run_ok=sp.exists())
        if not (lp.exists() and sp.exists()):
            log = (run / "staged" / name / "run.log")
            entry["error_tail"] = log.read_text(encoding="utf-8", errors="replace")[-600:] if log.exists() else None
            res["tools"][name] = entry
            continue
        leg = json.loads(lp.read_text(encoding="utf-8"))
        st = json.loads(sp.read_text(encoding="utf-8"))["candidates"]
        acc = legacy_accepted_ids(name, leg)
        statuses = {k: v["status"] for k, v in st.items()}
        counts = {}
        for s in statuses.values():
            counts[s] = counts.get(s, 0) + 1
        generated = len(st)
        pruned = sum(1 for v in st.values() if v.get("legacy_pruned"))
        legacy_rejected = generated - len(acc & set(st))
        kept = {k for k, s in statuses.items() if s in KEPT}
        flips = 0
        compared = 0
        for v in st.values():
            if v.get("naive_se_bps") and v.get("se_bps") and v.get("mean_net_bps") is not None:
                compared += 1
                naive = sg.discovery_status(mean_net_bps=v["mean_net_bps"], cost_bps=v["cost_bps"], n_obs=v["n_obs"], se_bps=v["naive_se_bps"], se_method="iid")["status"]
                robust = v["status"] if v["status"] != sg.REQUIRES_VALIDATION else sg.DISCOVERED
                flips += naive != robust
        se_quality = {}
        for v in st.values():
            se_quality[v.get("se_quality")] = se_quality.get(v.get("se_quality"), 0) + 1
        entry.update(
            generated=generated, legacy_pruned_before_generation=pruned, legacy_accepted=len(acc), legacy_rejected=legacy_rejected,
            staged_status_counts=counts, staged_retained=len(kept), staged_rejected_unviable=counts.get(sg.ECONOMICALLY_UNVIABLE, 0),
            staged_unknown_uncertainty=counts.get(sg.UNKNOWN_UNCERTAINTY, 0),
            legacy_rejected_but_staged_retained=len(kept - acc), legacy_accepted_missing_from_staged=len(acc - set(st)),
            se_quality=se_quality, naive_vs_robust_decision_flips=dict(compared=compared, flips=flips),
            registry_rows_for_campaign=sum(1 for r in rows if r["campaign"] == spec["campaign"]),
            registry_complete=sum(1 for r in rows if r["campaign"] == spec["campaign"]) == generated,
            legacy_output_identical_across_modes=sha(lp) == sha(sp_leg),
            legacy_output_identical_to_committed=sha(lp) == sha(IDEAS / spec["committed"]))
        res["tools"][name] = entry
        print(name, json.dumps(entry), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_audit_g1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
