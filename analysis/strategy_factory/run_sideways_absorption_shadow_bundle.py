# -*- coding: utf-8 -*-
"""Run the sideways LONG research path and emit a contract-native bundle.

This compatibility entry point deliberately does not call the old v1 JSON
bundle writer. The immutable bundle produced by the pipeline adapter is the
only output accepted by the shadow runtime.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEPS = (
    "analysis/strategy_factory/sideways_absorption_5m_execution_lab.py",
    "analysis/strategy_factory/sideways_absorption_5m_shadow_readiness.py",
    "analysis/strategy_factory/sideways_absorption_5m_independent_backtests.py",
)


def main() -> None:
    env = os.environ.copy()
    # Vectorbt's first import can JIT-compile its optional acceleration layer;
    # deterministic replay does not need JIT and is faster/less variable here.
    env["NUMBA_DISABLE_JIT"] = "1"
    for step in STEPS:
        print(f"running {step}", flush=True)
        subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, env=env, check=True)
    adapter = ROOT / "analysis" / "strategy_factory" / "sideways_absorption_5m_pipeline_adapter.py"
    subprocess.run([sys.executable, str(adapter)], cwd=ROOT, env=env, check=True)
    print("CONTRACT_NATIVE_SHADOW_BUNDLE_BUILT", flush=True)


if __name__ == "__main__":
    main()
