# -*- coding: utf-8 -*-
"""Screen causal thesis exits on the exact 50k LONG family.

The entry mask is frozen (optionally with the development-stable OI/location
gate).  Exit rules inspect only the current closed candle and prior running
state; no final MFE/MAE labels are used.  This is a fast screen, not a
validation or promotion artifact.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_causal_exit_screen_730d_20260828.json"


def _exit_specs() -> list[ExitSpec]:
    variants: list[ExitSpec] = [ExitSpec("fixed_48", HORIZON_BARS)]
    for stop in (500.0, 600.0, 700.0, 800.0):
        variants.append(ExitSpec(f"hard_sl_{int(stop)}", HORIZON_BARS, hard_stop_bps=stop))
    # Small predeclared grid around the thesis-failure idea.  The checkpoint
    # variant waits for the specific confirm bar; rolling variants confirm as
    # soon as the persistence streak is reached.
    for arm, confirm, persistence, threshold, mode, confirmation in (
        (12, 24, 1, -25.0, "flow_neg", "checkpoint"),
        (12, 24, 2, -25.0, "flow_neg", "checkpoint"),
        (12, 24, 3, -25.0, "flow_neg", "checkpoint"),
        (12, 24, 2, -50.0, "ema_flow_neg", "checkpoint"),
        (18, 24, 2, -25.0, "flow_neg", "checkpoint"),
        (18, 24, 3, -25.0, "flow_neg", "checkpoint"),
        (18, 36, 2, -50.0, "ema_flow_neg", "checkpoint"),
        (18, 36, 3, -50.0, "ema_flow_neg", "checkpoint"),
        (24, 36, 2, -50.0, "flow_neg", "checkpoint"),
        (24, 36, 3, -50.0, "flow_neg", "checkpoint"),
        (12, 24, 2, -25.0, "flow_neg", "rolling"),
        (18, 36, 2, -50.0, "ema_flow_neg", "rolling"),
    ):
        variants.append(
            ExitSpec(
                f"thesis_a{arm}_c{confirm}_p{persistence}_{mode}_{confirmation}_{int(abs(threshold))}",
                HORIZON_BARS,
                time_arm_bars=arm,
                time_confirm_bars=confirm,
                time_persistence_bars=persistence,
                time_arm_threshold_bps=0.0,
                time_confirm_threshold_bps=threshold,
                time_mode=mode,
                time_confirmation_mode=confirmation,
            )
        )
    return variants


def _replay(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], exit_spec: ExitSpec, scenario: str) -> list[dict[str, Any]]:
    profile = _profile(4)
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = _non_overlapping_signal_indices(frame, np.flatnonzero(masks[symbol]).tolist(), horizon_bars=HORIZON_BARS + 4)
        values = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario=scenario, stress_bps_override=30.0 if scenario == "stress" else None, timeframe="1h")
        for row in values:
            row["symbol"] = symbol
        rows.extend(values)
    rows.sort(key=lambda row: str(row.get("signal_time", "")))
    return rows


def _periods(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"full": _summary(rows), "recent_120d": _summary(rows), "holdout_219d": _summary(rows)}
    time = pd.to_datetime([row["signal_time"] for row in rows], utc=True)
    latest = time.max()
    recent = [row for row, ts in zip(rows, time) if ts >= latest - pd.Timedelta(days=120)]
    holdout = [row for row, ts in zip(rows, time) if ts >= latest - pd.Timedelta(days=219)]
    return {"full": _summary(rows), "recent_120d": _summary(recent), "holdout_219d": _summary(holdout)}


def run(*, save: Path = SAVE_DEFAULT, stable_gate: bool = True, max_variants: int | None = None) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _scope_frames(frames, pd.Timestamp(source["scope"]["scope_start"]))
    masks = _choice_masks(frames, source)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)
    gate = None
    if stable_gate:
        gate = {"scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495}, {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974}]}
        _apply(masks, arrays, gate)
    results: list[dict[str, Any]] = []
    baseline_rows = _replay(frames, masks, ExitSpec("fixed_48", HORIZON_BARS), "base")
    baseline = _periods(baseline_rows)
    exit_specs = _exit_specs()
    if max_variants is not None:
        exit_specs = exit_specs[: max(1, int(max_variants))]
    for exit_spec in exit_specs:
        rows = _replay(frames, masks, exit_spec, "base")
        stress = _replay(frames, masks, exit_spec, "stress")
        periods = _periods(rows)
        results.append({"exit_spec": exit_spec.to_dict(), "periods": periods, "stress": _summary(stress), "delta_net_bps": float(periods["full"]["net_return_bps"] - baseline["full"]["net_return_bps"]), "delta_loss_bps": float(periods["full"]["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]), "exit_reasons": periods["full"].get("exit_reasons", {})})
    results.sort(key=lambda item: (float(item["delta_net_bps"]), -float(item["delta_loss_bps"])), reverse=True)
    report = {"schema_version": "long_50k_causal_exit_screen_v1", "report": "LONG_50K_CAUSAL_EXIT_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")}, "entry_gate": gate, "contract": {"profile_id": _profile(4).profile_id, "entry_latency_bars": 4, "horizon_bars": HORIZON_BARS, "stress_bps": 30.0}, "baseline": baseline, "results": results, "interpretation": "Causal exit screen only; no future path fields used for decisions and no candidate promotion."}
    report["report_hash"] = canonical_hash({"source": report["source"], "entry_gate": gate, "baseline": baseline, "results": results})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--no-stable-gate", action="store_true")
    parser.add_argument("--max-variants", type=int, default=None)
    args = parser.parse_args()
    report = run(save=Path(args.save), stable_gate=not args.no_stable_gate, max_variants=args.max_variants)
    print("BASE", report["baseline"]["full"])
    for item in report["results"][:20]:
        f = item["periods"]["full"]
        print(item["exit_spec"]["name"], "n=", f["trade_count"], "net=", round(f["net_return_bps"], 2), "loss=", round(f["loss_bps_abs"], 2), "delta=", round(item["delta_net_bps"], 2), "loss_delta=", round(item["delta_loss_bps"], 2), "recent=", round(item["periods"]["recent_120d"]["net_return_bps"], 2), "stress=", round(item["stress"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
