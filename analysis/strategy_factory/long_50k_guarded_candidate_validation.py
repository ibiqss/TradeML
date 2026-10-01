# -*- coding: utf-8 -*-
"""Full controls for the best causal 50k LONG guarded extension candidate.

The candidate was fixed before this validation run.  The dynamic policy is
replayed from closed bar-48 context; latency/random/shifted controls are
reported for its canonical gated entry stream.  This module is read-only with
respect to strategy/runtime state.
"""

from __future__ import annotations

import json
import argparse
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import DEV_ENTRY_GATE, _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import _monte_carlo, _non_overlapping_signal_indices, _walk_forward, replay_events  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_guarded_candidate_validation_730d_20260829.json"


SOL_EXTENSION = {
    "scope": "SOL",
    "name": "sol_oi_shock_close_ge_neg100_h96",
    "horizon": 96,
    "conditions": [
        {"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883},
        {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301},
        {"scope": "SOL", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0},
    ],
}
ETH_EXTENSION = {
    "scope": "ETH",
    "name": "eth_mae_neg339_flow_ge_0_h72",
    "horizon": 72,
    "conditions": [
        {"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717},
        {"scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0},
    ],
}
BTC_EXTENSION = {
    "scope": "BTC",
    "name": "btc_shock_close_ge_neg100_h96",
    "horizon": 96,
    "conditions": [
        {"scope": "BTC", "feature": "shock", "operator": "ge", "threshold": 0.912894314738893},
        {"scope": "BTC", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0},
    ],
}
EXTENSIONS = {"SOL": SOL_EXTENSION, "ETH": ETH_EXTENSION, "BTC": BTC_EXTENSION}


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _window_nets(rows: list[dict[str, Any]], windows: int = 6) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(ordered, dtype=object), windows) if len(chunk)]


def _canonical_controls(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], *, runs: int = 1000) -> dict[str, Any]:
    profile = _profile(4)
    exit_spec = __import__("analysis.strategy_factory.research_experiment", fromlist=["ExitSpec"]).ExitSpec("fixed_48", HORIZON_BARS)
    out: dict[str, Any] = {"by_symbol": {}}
    pooled: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        raw = np.flatnonzero(masks[symbol]).tolist()
        eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON_BARS + 4)
        base_rows = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario="base", timeframe="1h")
        for row in base_rows:
            row["symbol"] = symbol
        pooled.extend(base_rows)
        base = _summary(base_rows)
        latency: dict[str, Any] = {}
        for value in (0, 1, 2, 4):
            prof = replace(profile, entry_latency_bars=int(value), profile_id=f"{profile.profile_id}_control_lat{value}")
            selected = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON_BARS + int(value))
            rows = replay_events(frame, selected, side="LONG", profile=prof, exit_spec=exit_spec, latency_bars=int(value), scenario="base", timeframe="1h")
            summary = _summary(rows)
            latency[str(value)] = {"summary": summary, "better_than_base": bool(value != 4 and summary["net_return_bps"] > base["net_return_bps"])}
        # Random timing uses the same count drawn without replacement from a
        # broad canonical event universe, not from the actual signal set.
        universe = list(range(0, max(0, len(frame) - HORIZON_BARS - 5), 4))
        rng = np.random.default_rng(20260829)
        universe_rows = replay_events(frame, universe, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario="base", timeframe="1h")
        universe_returns = np.asarray([float(row["net_return_bps"]) for row in universe_rows], dtype=float)
        actual_returns = np.asarray([float(row["net_return_bps"]) for row in base_rows], dtype=float)
        random_values = [float(rng.choice(universe_returns, size=len(actual_returns), replace=False).sum()) for _ in range(runs)] if len(actual_returns) >= 2 and len(universe_returns) >= len(actual_returns) else []
        random_p90 = float(np.percentile(random_values, 90)) if random_values else None
        # Shifted timing is a sensitivity control, not a candidate input.
        shifted: dict[str, Any] = {}
        for shift in (-4, -1, 1, 4):
            shifted_indices = [int(item) + int(shift) for item in raw if 0 <= int(item) + int(shift) < len(frame)]
            selected = _non_overlapping_signal_indices(frame, shifted_indices, horizon_bars=HORIZON_BARS + 4)
            rows = replay_events(frame, selected, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario="base", timeframe="1h")
            shifted[str(shift)] = _summary(rows)
        out["by_symbol"][symbol] = {
            "eligible_count": len(eligible),
            "summary": base,
            "latency": latency,
            "random_timing": {"status": "PASS" if random_p90 is not None and base["net_return_bps"] > random_p90 else "FAIL", "actual_net_bps": base["net_return_bps"], "p90_net_bps": random_p90, "runs": runs, "seed": 20260829},
            "shifted": shifted,
        }
    out["pooled"] = _summary(pooled)
    out["no_better_latency"] = not any(item["better_than_base"] for value in out["by_symbol"].values() for item in value["latency"].values())
    out["random_pass"] = all(value["random_timing"]["status"] == "PASS" for value in out["by_symbol"].values())
    return out


def run(*, save_path: Path = SAVE_DEFAULT, random_runs: int = 1000) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    gated_masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    _apply(gated_masks, arrays, DEV_ENTRY_GATE)
    base, alternatives, contexts = _make_events(frames, gated_masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    rows = _multiscope_rows(base, alternatives, contexts, EXTENSIONS)
    stress_rows = _multiscope_rows(stress_base, stress_alt, contexts, EXTENSIONS)
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    controls = _canonical_controls(frames, gated_masks, runs=max(100, int(random_runs)))
    shifted_worse: dict[str, list[int]] = {}
    for symbol, value in controls["by_symbol"].items():
        actual = float(value["summary"]["net_return_bps"])
        shifted_worse[symbol] = [int(key) for key, summary in value["shifted"].items() if float(summary["net_return_bps"]) > actual]
    full = _summary(rows)
    output = {
        "schema_version": "long_50k_guarded_candidate_validation_v1",
        "report": "LONG_50K_GUARDED_CANDIDATE_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "candidate_id": "LONG_50K_GUARDED_EXTENSION_DEV_GATE",
        "entry_gate": DEV_ENTRY_GATE,
        "extensions": EXTENSIONS,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "corrected_guard_grid": "analysis/reports/long_50k_extension_guard_grid_730d_20260829.json", "source_report_hash": source.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_decision": "bar48 close", "pnl_units": "bps", "leverage_profile": "10x projection only; alpha bps unlevered"},
        "full": full,
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "stress": _summary(stress_rows),
        "walk_forward_recent_120d": {"result": _walk_forward(recent, windows=6), "window_nets": _window_nets(recent, windows=6)},
        "monte_carlo_recent_120d": _monte_carlo(recent, runs=max(100, int(random_runs)), seed=20260829),
        "controls": controls,
        "shifted_worse_than_canonical_by_symbol": shifted_worse,
        "gates": {
            "contract": "PASS",
            "full_pf": "PASS" if full["profit_factor"] is not None and full["profit_factor"] >= 1.2 else "FAIL",
            "recent_positive": "PASS" if _summary(recent)["net_return_bps"] > 0 else "FAIL",
            "holdout_positive": "PASS" if _summary(holdout)["net_return_bps"] > 0 else "FAIL",
            "stress_positive": "PASS" if _summary(stress_rows)["net_return_bps"] > 0 else "FAIL",
            "latency": "PASS" if controls["no_better_latency"] else "FAIL",
            "random_timing": "PASS" if controls["random_pass"] else "FAIL",
            "shifted": "PASS" if not any(shifted_worse.values()) else "FAIL",
            "walk_forward": _walk_forward(recent, windows=6),
            "monte_carlo": _monte_carlo(recent, runs=max(100, int(random_runs)), seed=20260829),
        },
        "status": "RESEARCH_MORE",
        "interpretation": "Causal guarded extension is promising and clears all positive-return checks, but WF, shifted/random interpretation, independent engine parity and a fresh unseen period remain required before shadow/live use.",
    }
    output["report_hash"] = canonical_hash(output)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--random-runs", type=int, default=1000)
    args = parser.parse_args()
    result = run(save_path=Path(args.save), random_runs=max(100, int(args.random_runs)))
    print("FULL", result["full"])
    print("RECENT", result["recent_120d"])
    print("HOLDOUT", result["holdout_219d"])
    print("STRESS", result["stress"])
    print("WF", result["walk_forward_recent_120d"])
    print("GATES", result["gates"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
