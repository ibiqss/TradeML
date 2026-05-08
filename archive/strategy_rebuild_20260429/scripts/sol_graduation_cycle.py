from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(command: list[str]) -> None:
    print("[RUN]", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SOL-only strategy graduation operating cadence"
    )
    parser.add_argument(
        "phase",
        choices=["pipeline", "validate", "finalize-live", "promote", "full"],
        help="Which SOL graduation phase to execute",
    )
    parser.add_argument(
        "--candidate", type=str, default="analysis/strategy_candidate.json"
    )
    parser.add_argument("--runtime-dir", type=str, default="logs/runtime")
    parser.add_argument("--trials", type=int, default=200)
    args = parser.parse_args()

    if args.phase in {"pipeline", "full"}:
        _run(
            [
                sys.executable,
                "ml/strategy_pipeline.py",
                "--symbol",
                "SOL",
                "--trials",
                str(args.trials),
            ]
        )

    if args.phase in {"validate", "full"}:
        _run(
            [
                sys.executable,
                "ml/validate_strategy.py",
                "--input",
                args.candidate,
                "--symbol",
                "SOL",
                "--save",
            ]
        )

    if args.phase in {"finalize-live", "full"}:
        _run(
            [
                sys.executable,
                "scripts/finalize_graduation.py",
                args.candidate,
                "--runtime-dir",
                args.runtime_dir,
            ]
        )

    if args.phase in {"promote", "full"}:
        _run([sys.executable, "scripts/promote_strategy.py", args.candidate])


if __name__ == "__main__":
    main()
