from __future__ import annotations

import argparse
from pathlib import Path

REQUIRED = [
    "manifest.json",
    "metrics.json",
    "pipeline_summary.json",
    "run_state.json",
]

RECOMMENDED = [
    "phase1_screening.json",
    "phase2_combos.json",
    "phase3_optimized.json",
    "phase4_walkforward.json",
    "deploy_gate_report.json",
    "validation_report.json",
    "graduation_report.json",
]


def validate_run(run_dir: Path, strict: bool = False) -> int:
    print(f"[INFO] validating run: {run_dir} | strict={strict}")
    if not run_dir.exists() or not run_dir.is_dir():
        print("[ERR] run dir not found")
        return 2

    missing_required = [f for f in REQUIRED if not (run_dir / f).exists()]
    missing_recommended = [f for f in RECOMMENDED if not (run_dir / f).exists()]

    if missing_required:
        print("[ERR] missing required files:")
        for f in missing_required:
            print(f"  - {f}")
        if missing_recommended:
            print("[WARN] missing recommended files:")
            for f in missing_recommended:
                print(f"  - {f}")
        return 1

    print("[OK] required files present")
    if missing_recommended:
        if strict:
            print("[ERR] strict mode: missing recommended files:")
            for f in missing_recommended:
                print(f"  - {f}")
            return 1
        print("[WARN] missing recommended files:")
        for f in missing_recommended:
            print(f"  - {f}")
    else:
        print("[OK] all recommended files present")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate pipeline run artifact completeness"
    )
    parser.add_argument(
        "run_dir", type=str, help="Path to analysis/pipeline_runs/<run_id>"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Fail when recommended files are missing"
    )
    args = parser.parse_args()

    code = validate_run(Path(args.run_dir), strict=args.strict)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
