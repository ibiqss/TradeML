"""Run archived five-strategy commands into a separate audit scope.

Does not refreeze references, edit strategy catalog, create CSV or deploy.
The four learned mechanisms are now evaluated post-training only. This is
historically inspected OOS, NOT a newly untouched holdout or 730d earned PnL.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.research_experiment import summarize_rows
OUT = ROOT / "analysis/reports/backtest_audit_20260905"
REPLAYS = ROOT / "analysis/reports/independent_signal_replays"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-models", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"status": "AUDIT_NOT_ACCEPTANCE", "live_promotion": False,
               "versions": {n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scikit-learn")},
               "published_profile_history": [], "models": []}
    for suffix in ("e594f01007ae1ee0", "acd8707232f47832", "4b6819f4fc7c0a7b", "4c1bac879e41b3a9"):
        folder = ROOT / "analysis/reports/execution_stress" / f"execution_stress_{suffix}"
        report = load(folder / "portfolio_summary.json")
        selected = report.get("portfolio_best_under_20pct_dd") or {}
        summary["published_profile_history"].append({"run": folder.name, "validity": "HISTORICAL_UNTRUSTED", **selected})
    for name in ("long_sideways_barrier_path_classifier", "long_transition_barrier_path_classifier", "short_70k_sideways_feature_guard", "short_70k_targeted_causal_ranker"):
        manifest = load(REPLAYS / f"{name}_raw_replay.json")
        old = load(ROOT / manifest["artifact_path"])
        old = old.get("result", old)
        path = OUT / f"{name}_purged_post_train.json"
        command = shlex.split(manifest["command"])
        command[0] = sys.executable
        command[command.index("--save") + 1] = str(path)
        if args.run_models and not path.exists():
            print(f"Running {name}", flush=True)
            with (OUT / f"{name}.log").open("a", encoding="utf-8") as log:
                log.write("\nAUDIT ATTEMPT: " + shlex.join(command) + "\n")
                log.flush()
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                summary["models"].append({"candidate": name, "status": "RUN_FAILED", "exit_code": completed.returncode})
                print(f"FAILED {name}: inspect log", flush=True)
                continue
        record = {"candidate": name, "archived_full_training_included": old.get("pooled", {}).get("full"),
                  "archived_holdout": old.get("pooled", {}).get("holdout"), "audit_command": command}
        if path.exists():
            new = load(path)
            new = new.get("result", new)
            record.update({"status": new.get("status"), "post_train": new.get("pooled"), "contract": new.get("evaluation_contract"), "gates": new.get("gates")})
            record["chronological_post_train_metrics"] = summarize_rows(new.get("trades", []))
            print(name, json.dumps(record["post_train"], default=str), flush=True)
        summary["models"].append(record)
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print("Audit comparison:", OUT / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
