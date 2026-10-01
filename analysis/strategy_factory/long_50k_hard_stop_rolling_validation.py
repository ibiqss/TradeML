# -*- coding: utf-8 -*-
"""Full controls for the 650-bps hard-stop + rolling-loss candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory import long_50k_combo_circuit_breaker_validation as harness  # noqa: E402
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_hard_stop650_rolling_validation_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
STOP_BPS = 650.0


def _transform(rows, frames, stop_bps: float, *, stress: bool):
    return [_hard_stop_row(row, frames[str(row["symbol"])], stop_bps, stress=stress) for row in rows]


def _stop_aware_parity(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Independently replay scheduled exits and first-low stop fills.

    The generic fixed-close parity check is intentionally insufficient for a
    path-dependent stop: a stop row exits at the stop price (or adverse bar
    open), not at that bar's close.  This verifier mirrors only the declared
    mechanics and never reads a final outcome to decide whether the stop hit.
    """
    mismatches: list[dict[str, Any]] = []
    independent_total = 0.0
    declared_total = 0.0
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        entry_index = int(row["entry_index"])
        scheduled_exit = int(row.get("scheduled_exit_index", row["exit_index"]))
        actual_exit = int(row["exit_index"])
        if entry_index < 0 or scheduled_exit >= len(frame) or scheduled_exit < entry_index or actual_exit >= len(frame):
            mismatches.append({"symbol": symbol, "signal_index": row.get("signal_index"), "kind": "index_out_of_bounds"})
            continue
        entry = float(row["entry_price"])
        expected_index = scheduled_exit
        expected_price = float(frame.iloc[scheduled_exit]["close"])
        if str(row.get("exit_reason")) == "HARD_STOP":
            stop_price = float(row["initial_stop_price"])
            lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
            opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
            breach = next((idx for idx in range(entry_index, scheduled_exit + 1) if lows[idx] <= stop_price), None)
            if breach is None:
                mismatches.append({"symbol": symbol, "signal_index": row.get("signal_index"), "kind": "declared_stop_without_breach"})
            else:
                expected_index = int(breach)
                expected_price = float(opens[breach] if opens[breach] <= stop_price else stop_price)
        gross = (expected_price / entry - 1.0) * 10000.0
        fees = float(row.get("fees_bps", 0.0))
        slippage = float(row.get("slippage_bps", 0.0))
        stress = float(row.get("stress_bps", 0.0))
        independent_net = gross - fees - slippage - stress
        independent_total += independent_net
        declared_total += float(row.get("net_return_bps", 0.0))
        if expected_index != actual_exit or abs(expected_price - float(row["exit_price"])) > 1e-8 or abs(gross - float(row.get("gross_return_bps", 0.0))) > 1e-8 or abs(independent_net - float(row.get("net_return_bps", 0.0))) > 1e-8:
            mismatches.append({
                "symbol": symbol,
                "signal_index": int(row.get("signal_index", -1)),
                "kind": "stop_replay_mismatch",
                "expected_exit_index": expected_index,
                "declared_exit_index": actual_exit,
                "expected_exit_price": expected_price,
                "declared_exit_price": float(row["exit_price"]),
                "independent_net_bps": independent_net,
                "declared_net_bps": float(row.get("net_return_bps", 0.0)),
            })
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trade_count": int(len(rows)),
        "independent_net_bps": float(independent_total),
        "declared_net_bps": float(declared_total),
        "difference_bps": float(independent_total - declared_total),
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches[:20],
        "engine": "independent_first_low_stop_replay",
        "scope": "scheduled close plus declared first-low stop mechanics",
    }


def _install_wrappers(overlay: WindowSpec, stop_bps: float) -> None:
    harness.SPEC = type(
        "RollingStopSpec",
        (),
        {
            "name": overlay.name,
            "scope": overlay.scope,
            "loss_streak": overlay.loss_count,
            "cooldown_hours": overlay.cooldown_hours,
            "loss_sum_threshold_bps": None,
            "loss_count": overlay.loss_count,
            "window_hours": overlay.window_hours,
        },
    )()
    original_build = harness._build_events
    original_policy = harness._policy
    original_make = harness._make_events

    def breaker(rows, _spec):
        return apply_window(rows, overlay)

    def build(combo_path, extension_mix):
        base, stress = original_build(combo_path, extension_mix)
        frames = harness._load_frames(harness.SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
        return _transform(base, frames, stop_bps, stress=False), _transform(stress, frames, stop_bps, stress=True)

    def policy(frames, masks, extensions):
        base, stress = original_policy(frames, masks, extensions)
        return _transform(base, frames, stop_bps, stress=False), _transform(stress, frames, stop_bps, stress=True)

    def make(frames, masks, *, latency_bars=4, horizons=None):
        base, alternatives, contexts = original_make(frames, masks, latency_bars=latency_bars, horizons=horizons)
        transformed_alternatives = {
            key: _hard_stop_row(value, frames[str(value["symbol"])], stop_bps, stress=False)
            for key, value in alternatives.items()
        }
        return _transform(base, frames, stop_bps, stress=False), transformed_alternatives, contexts

    harness.apply_breaker = breaker
    harness._build_events = build
    harness._policy = policy
    harness._make_events = make
    harness._independent_schedule_parity = _stop_aware_parity


def run(
    *,
    combo_path: Path = harness.COMBO_DEFAULT,
    save_path: Path = SAVE_DEFAULT,
    random_runs: int = 1000,
    extension_mix: str = EXTENSION_MIX,
    loss_count: int = OVERLAY.loss_count,
    window_hours: int = OVERLAY.window_hours,
    cooldown_hours: int = OVERLAY.cooldown_hours,
    stop_bps: float = STOP_BPS,
) -> dict:
    if int(loss_count) < 1 or int(window_hours) < 1 or int(cooldown_hours) < 1 or float(stop_bps) <= 0:
        raise ValueError("loss_count, window_hours and cooldown_hours must be positive; stop_bps must be > 0")
    overlay = WindowSpec(
        name=f"global_loss{int(loss_count)}_window{int(window_hours)}h_pause{int(cooldown_hours)}h",
        scope="global",
        loss_count=int(loss_count),
        window_hours=int(window_hours),
        cooldown_hours=int(cooldown_hours),
    )
    _install_wrappers(overlay, float(stop_bps))
    result = harness.run(combo_path=combo_path, save_path=save_path, random_runs=max(100, int(random_runs)), extension_mix=extension_mix)
    # The stop is a runtime parameter; keeping ``650`` in the schema/report
    # name made an 800/900/1000-bps artifact look like a different contract.
    # Use one stable report identity and carry the exact stop in the overlay
    # and source fields instead.
    result["schema_version"] = "long_50k_hard_stop_rolling_validation_v2"
    result["report"] = "LONG_50K_HARD_STOP_ROLLING_VALIDATION"
    result["risk_overlay"] = {
        "name": overlay.name,
        "scope": overlay.scope,
        "loss_count": overlay.loss_count,
        "window_hours": overlay.window_hours,
        "cooldown_hours": overlay.cooldown_hours,
        "hard_stop_bps": float(stop_bps),
        "stop_effective": "entry bar onward; adverse gap fills at bar open",
        "outcome_availability": "exit_time",
    }
    result["source"]["hard_stop_bps"] = float(stop_bps)
    result["source"]["extension_mix"] = extension_mix
    result["interpretation"] = (
        f"A causal {float(stop_bps):g}-bps hard stop is applied before the rolling "
        "closed-loss window; all controls remain research-only."
    )
    result.pop("report_hash", None)
    result["report_hash"] = canonical_hash(result)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(harness.COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--extension-mix", default=EXTENSION_MIX)
    parser.add_argument("--loss-count", type=int, default=OVERLAY.loss_count)
    parser.add_argument("--window-hours", type=int, default=OVERLAY.window_hours)
    parser.add_argument("--cooldown-hours", type=int, default=OVERLAY.cooldown_hours)
    parser.add_argument("--stop-bps", type=float, default=STOP_BPS)
    args = parser.parse_args()
    result = run(
        combo_path=Path(args.combo),
        save_path=Path(args.save),
        random_runs=args.random_runs,
        extension_mix=str(args.extension_mix),
        loss_count=args.loss_count,
        window_hours=args.window_hours,
        cooldown_hours=args.cooldown_hours,
        stop_bps=args.stop_bps,
    )
    for key in ("full", "recent_120d", "holdout_219d", "stress", "walk_forward_recent_120d", "monte_carlo_recent_120d", "gates", "hard_failures"):
        print(key.upper(), result[key])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
