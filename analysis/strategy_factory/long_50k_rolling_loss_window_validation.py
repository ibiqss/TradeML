# -*- coding: utf-8 -*-
"""Full controls for the predeclared rolling-loss-window overlay.

This thin research-only adapter reuses the exact validation harness, replacing
only its causal breaker function.  It never creates a strategy candidate,
shadow bundle, or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory import long_50k_combo_circuit_breaker_validation as harness
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


COMBO_DEFAULT = harness.COMBO_DEFAULT
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_window_validation_730d_20260829.json"
WINDOW_SPEC = WindowSpec(
    name="global_loss2_window48h_pause48h",
    scope="global",
    loss_count=2,
    window_hours=48,
    cooldown_hours=48,
)


def _install_overlay(window_spec: WindowSpec) -> None:
    # The existing harness looks up apply_breaker at module scope.  Keep its
    # frozen specification fields available for the report while routing every
    # control (base, stress, shifted, latency, random) through apply_window.
    harness.SPEC = SimpleNamespace(
        name=window_spec.name,
        scope=window_spec.scope,
        loss_streak=window_spec.loss_count,
        cooldown_hours=window_spec.cooldown_hours,
        loss_sum_threshold_bps=None,
        loss_count=window_spec.loss_count,
        window_hours=window_spec.window_hours,
    )

    def _overlay(rows, _spec):
        return apply_window(rows, window_spec)

    harness.apply_breaker = _overlay


def run(
    *,
    combo_path: Path = COMBO_DEFAULT,
    save_path: Path = SAVE_DEFAULT,
    random_runs: int = 1000,
    extension_mix: str = EXTENSION_MIX,
    loss_count: int = WINDOW_SPEC.loss_count,
    window_hours: int = WINDOW_SPEC.window_hours,
    cooldown_hours: int = WINDOW_SPEC.cooldown_hours,
) -> dict:
    if int(loss_count) < 1 or int(window_hours) < 1 or int(cooldown_hours) < 1:
        raise ValueError("loss_count, window_hours and cooldown_hours must be positive")
    window_spec = WindowSpec(
        name=f"global_loss{int(loss_count)}_window{int(window_hours)}h_pause{int(cooldown_hours)}h",
        scope="global",
        loss_count=int(loss_count),
        window_hours=int(window_hours),
        cooldown_hours=int(cooldown_hours),
    )
    _install_overlay(window_spec)
    result = harness.run(
        combo_path=combo_path,
        save_path=save_path,
        random_runs=max(100, int(random_runs)),
        extension_mix=extension_mix,
    )
    # Make the report's contract explicit: it is a rolling window, not a
    # streak rule.  Rehash after these metadata-only corrections.
    result["schema_version"] = "long_50k_rolling_loss_window_validation_v1"
    result["report"] = "LONG_50K_ROLLING_LOSS_WINDOW_VALIDATION"
    result["risk_overlay"] = {
        "name": window_spec.name,
        "scope": window_spec.scope,
        "loss_count": window_spec.loss_count,
        "window_hours": window_spec.window_hours,
        "cooldown_hours": window_spec.cooldown_hours,
        "outcome_availability": "exit_time",
    }
    result["source"]["rolling_window_spec"] = {
        "loss_count": window_spec.loss_count,
        "window_hours": window_spec.window_hours,
        "cooldown_hours": window_spec.cooldown_hours,
    }
    result["source"]["extension_mix"] = extension_mix
    result["interpretation"] = (
        "The frozen alpha mix is evaluated with a causal rolling closed-loss window. "
        "All controls are research-only; no candidate, bundle, or live config is created."
    )
    result.pop("report_hash", None)
    result["report_hash"] = canonical_hash(result)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--extension-mix", default=EXTENSION_MIX)
    parser.add_argument("--loss-count", type=int, default=WINDOW_SPEC.loss_count)
    parser.add_argument("--window-hours", type=int, default=WINDOW_SPEC.window_hours)
    parser.add_argument("--cooldown-hours", type=int, default=WINDOW_SPEC.cooldown_hours)
    args = parser.parse_args()
    result = run(
        combo_path=Path(args.combo),
        save_path=Path(args.save),
        random_runs=args.random_runs,
        extension_mix=str(args.extension_mix),
        loss_count=args.loss_count,
        window_hours=args.window_hours,
        cooldown_hours=args.cooldown_hours,
    )
    for key in ("full", "recent_120d", "holdout_219d", "stress", "walk_forward_recent_120d", "monte_carlo_recent_120d", "gates", "hard_failures"):
        print(key.upper(), result[key])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
