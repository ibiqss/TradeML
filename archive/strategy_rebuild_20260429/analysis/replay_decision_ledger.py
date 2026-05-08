# -*- coding: utf-8 -*-
"""Summarize live runtime decision ledger for graduation/replay audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.decision_ledger import summarize_runtime_artifacts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay-ready decision ledger summary")
    parser.add_argument(
        "--runtime-dir",
        type=str,
        default=str(ROOT / "logs" / "runtime"),
        help="Runtime artifact directory",
    )
    args = parser.parse_args()

    summary = summarize_runtime_artifacts(Path(args.runtime_dir))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
