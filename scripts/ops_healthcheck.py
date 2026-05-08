from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_exists(path: Path, label: str, errors: list[str]) -> None:
    if not path.exists():
        errors.append(f"missing: {label} -> {path}")


def main() -> int:
    errors: list[str] = []
    warns: list[str] = []

    required_paths = [
        (ROOT / "ml" / "strategy_pipeline.py", "pipeline orchestrator"),
        (ROOT / "live_trading" / "core" / "bot.py", "live bot core"),
        (ROOT / "config" / "settings.yaml", "runtime settings"),
        (ROOT / "config" / "risk.yaml", "risk config"),
        (ROOT / "strategies", "strategy registry"),
        (ROOT / "analysis" / "pipeline_runs", "pipeline runs dir"),
    ]

    for p, label in required_paths:
        check_exists(p, label, errors)

    active_ptr = ROOT / "strategies" / "active" / "active.json"
    legacy_ptr = ROOT / "strategies" / "active.json"

    if active_ptr.exists():
        data = json.loads(active_ptr.read_text(encoding="utf-8"))
        rel = data.get("active_strategy")
        if not rel:
            errors.append("active pointer exists but active_strategy is empty")
        else:
            target = ROOT / rel
            if not target.exists():
                errors.append(f"active strategy target missing: {target}")
    elif legacy_ptr.exists():
        warns.append(
            "legacy strategies/active.json exists (migrate to strategies/active/active.json)"
        )
    else:
        warns.append("no active strategy pointer found")

    run_root = ROOT / "analysis" / "pipeline_runs"
    if run_root.exists():
        latest_runs = [p for p in run_root.iterdir() if p.is_dir()]
        if not latest_runs:
            warns.append("no run directories found under analysis/pipeline_runs")

    temp_files = list(ROOT.glob("tmp_*.*"))
    if temp_files:
        warns.append(
            "temporary files present: " + ", ".join(p.name for p in temp_files[:5])
        )

    optimized = list((ROOT / "analysis").glob("strategy_optimized*.json"))
    if optimized:
        warns.append(
            "generated optimized strategy snapshots present under analysis/: "
            + ", ".join(p.name for p in optimized[:5])
        )

    if errors:
        print("[FAIL] ops healthcheck")
        for e in errors:
            print(f"  - {e}")
        if warns:
            print("[WARN]")
            for w in warns:
                print(f"  - {w}")
        return 1

    print("[OK] ops healthcheck")
    if warns:
        print("[WARN]")
        for w in warns:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
