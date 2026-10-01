"""Replay fixed, causal structural invalidation rules on the current parent.

The old structural-stop reports were produced against a different 50k
composition and cannot be used as evidence for the frozen 69k parent.  This
runner rebuilds the current symbol masks and gates, then applies a small
pre-registered set of closed-bar structure levels through the shared replay
engine.  It is an audit/screen only; no rule is selected or promoted here.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_structural_invalidation_replay_20260831.json"
STRESS_BPS = 30.0
RULES: tuple[dict[str, Any], ...] = (
    {"name": "low20_prev_buffer0p5_close1", "level": "low20_prev", "buffer_atr": 0.5, "activation_bars": 6},
    {"name": "low48_prev_buffer0p5_close1", "level": "low48_prev", "buffer_atr": 0.5, "activation_bars": 6},
    {"name": "low96_prev_buffer1p0_close1", "level": "low96_prev", "buffer_atr": 1.0, "activation_bars": 6},
)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    winners, losers = values[values > 0.0], values[values < 0.0]
    equity = np.cumsum(values) if len(values) else np.asarray([], dtype=float)
    curve = np.r_[0.0, equity]
    drawdown = float(np.max(np.maximum.accumulate(curve) - curve)) if len(curve) else 0.0
    reasons: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("exit_reason", "UNKNOWN"))
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "max_drawdown_bps": drawdown,
        "worst_trade_bps": float(values.min()) if len(values) else None,
        "exit_reasons": reasons,
    }


def _split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: str(row.get("signal_time", "")))
    n = len(ordered)
    return {"train": ordered[: int(n * 0.60)], "tune": ordered[int(n * 0.60) : int(n * 0.80)], "lockbox": ordered[int(n * 0.80) :], "full": ordered}


def _replay(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], rule: dict[str, Any], scenario: str) -> list[dict[str, Any]]:
    profile = replace(_profile(4), profile_id=f"long_69k_structural_{rule['name']}")
    spec = ExitSpec(
        name=rule["name"],
        horizon_bars=HORIZON_BARS,
        stop_policy="structural_plus_time",
        structural_level=rule["level"],
        structural_buffer_atr=float(rule["buffer_atr"]),
        structural_trigger="close1",
        structural_activation_bars=int(rule["activation_bars"]),
        catastrophic_stop_pct=0.10,
        time_arm_bars=999,
        time_confirm_bars=1,
        time_persistence_bars=1,
        time_arm_threshold_bps=0.0,
        time_confirm_threshold_bps=-100.0,
        time_mode="ema_and_flow",
        time_confirmation_mode="checkpoint",
    )
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        raw = np.flatnonzero(masks[symbol]).tolist()
        eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON_BARS + 4)
        values = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=spec, latency_bars=4, scenario=scenario, stress_bps_override=STRESS_BPS if scenario == "stress" else None, timeframe="1h")
        for value in values:
            value["symbol"] = symbol
        rows.extend(values)
    return sorted(rows, key=lambda row: str(row.get("signal_time", "")))


def run(*, save: Path = DEFAULT_REPORT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    for gate in combo.get("results", [{}])[0].get("gates", []):
        _apply(masks, arrays, gate)
    results = []
    for rule in RULES:
        base = _replay(frames, masks, rule, "base")
        stress = _replay(frames, masks, rule, "stress")
        split = _split(base)
        results.append({"rule": rule, "base": {name: _summary(rows) for name, rows in split.items()}, "stress": _summary(stress), "causal": True, "selected": False})
    output = {
        "schema_version": "long_69k_parent_structural_invalidation_replay_v1",
        "report": "LONG_69K_PARENT_STRUCTURAL_INVALIDATION_REPLAY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"signal_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(COMBO_DEFAULT.relative_to(ROOT)).replace("\\", "/"), "signal_report_hash": source.get("report_hash"), "combo_report_hash": combo.get("report_hash")},
        "contract": {"signal": "closed 1h N", "entry": "N+5 open", "horizon": "H48 inclusive", "stop_trigger": "closed-bar structure close1; next open fill", "catastrophic_guard": "10% adverse gap-aware", "scheduler": "not applied in this diagnostic; full scheduler replay required"},
        "pre_registered_rules": [item for item in RULES],
        "results": results,
        "decision": {"status": "SCREEN_COMPLETE_NOT_A_CANDIDATE", "selected_rule": None, "reason": "Current-parent structural replay is complete, but no rule is promoted without scheduler-aware full ledger, loss-saved versus winner-sacrificed, stress, walk-forward and independent parity."},
    }
    output["report_hash"] = canonical_hash({**output, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    output = run(save=Path(args.save))
    print(json.dumps({"status": output["decision"]["status"], "results": [{"rule": item["rule"]["name"], "full": item["base"]["full"], "stress": item["stress"]} for item in output["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
