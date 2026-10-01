"""Build the executable research profile for the frozen 69k LONG parent.

This is deliberately a *readiness* runner, not a candidate generator.  It
closes an important historical mismatch: the global loss-window scheduler is
re-evaluated from the same stop-aware outcomes used by wallet sizing.  A
runtime must never pause (or fail to pause) based on an obsolete, unprotected
counterfactual ledger.

The runner keeps the proven parent signal/entry/horizon unchanged:

    closed 1h signal -> N+5 open -> H48/H96 vertical exit

and adds only the 10% catastrophe protection selected for the fixed 5% risk
model.  The historical add overlay is reported but disabled in this profile;
its 5m timing controls have not earned production exposure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import _build_events, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_69k_asymmetric_risk_replay_v20 import _net_at_parent_stop  # noqa: E402
from analysis.strategy_factory.long_69k_overlay_budget_replay_v21 import _replay  # noqa: E402


VERSION = "long_69k_parent_execution_readiness_v1"
SYMBOLS = ("BTC", "ETH", "SOL")
PARENT_STOP_PCT = 0.10
STRESS_EXTRA_BPS = 30.0
SCHEDULER = WindowSpec(
    name="global_loss2_window48h_pause48h",
    scope="global",
    loss_count=2,
    window_hours=48,
    cooldown_hours=48,
)
SAVE_DEFAULT = ROOT / "analysis/reports/long_69k_parent_execution_readiness_20260831.json"
LEDGER_DEFAULT = ROOT / "analysis/reports/long_69k_parent_execution_readiness_ledger_20260831.csv"


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["symbol"]), int(row["signal_index"])


def _stop_aware_rows(
    rows: Iterable[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    stress: bool,
) -> list[dict[str, Any]]:
    """Apply the parent catastrophe stop with conservative open-gap fills.

    ``_net_at_parent_stop`` checks each bar low.  When a stop is crossed it
    fills at the opening price if that open is already through the stop,
    otherwise at the stop price.  This never gives a favourable gap fill.
    """

    output: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        # The event builder is a signal ledger and predates lifecycle IDs.
        # Runtime/wallet ordering needs a stable key, so derive one solely from
        # the causal symbol/signal/entry identity when the source has none.
        row.setdefault(
            "trade_id",
            f"{row['symbol']}_sig{int(row['signal_index'])}_entry{int(row['entry_index'])}",
        )
        result = _net_at_parent_stop(frames[str(row["symbol"])], row, PARENT_STOP_PCT)
        row.update(
            {
                "exit_index": int(result["exit_index"]),
                "exit_time": str(result["exit_time"]),
                "exit_price": float(result["exit_price"]),
                "net_return_bps": float(result["net_return_bps"]) - (STRESS_EXTRA_BPS if stress else 0.0),
                "exit_reason": str(result["exit_reason"]),
                "parent_stopped": bool(result["stopped"]),
            }
        )
        # The wallet replayer consumes parent_* fields.  Keeping both names
        # makes the event and wallet ledgers directly comparable.
        row.update(
            {
                "parent_entry_time": str(row["entry_time"]),
                "parent_entry_price": float(row["entry_price"]),
                "parent_exit_time": str(row["exit_time"]),
                "parent_net_return_bps": float(row["net_return_bps"]),
                "parent_exit_reason": str(row["exit_reason"]),
                "add1_triggered": False,
                "add2_triggered": False,
                "add1_fraction": 0.0,
                "add2_fraction": 0.0,
            }
        )
        output.append(row)
    return output


def _wallet_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use the V21 conservative wallet engine with adds explicitly disabled."""

    return [
        {
            **dict(row),
            "add1_triggered": False,
            "add2_triggered": False,
            "add1_fraction": 0.0,
            "add2_fraction": 0.0,
        }
        for row in rows
    ]


def _chronological_folds(rows: Iterable[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    """Report fixed chronological folds without selecting among them."""

    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"]), int(row["signal_index"])))
    if not ordered:
        return {"status": "FAIL", "positive_windows": 0, "windows": 0, "folds": []}
    size = len(ordered)
    folds: list[dict[str, Any]] = []
    for number in range(int(windows)):
        start, end = int(size * number / windows), int(size * (number + 1) / windows)
        sample = ordered[start:end]
        metrics = _summary(sample)
        folds.append({"fold": number + 1, "trade_count": len(sample), "net_return_bps": metrics["net_return_bps"], "profit_factor": metrics["profit_factor"]})
    positive = sum(float(item["net_return_bps"]) > 0.0 for item in folds)
    return {"status": "PASS" if positive >= 5 else "FAIL", "positive_windows": positive, "windows": int(windows), "folds": folds}


def _serialize_row(row: dict[str, Any], scenario: str) -> dict[str, Any]:
    keys = (
        "trade_id", "symbol", "signal_time", "signal_index", "entry_index", "entry_time", "entry_price",
        "exit_index", "exit_time", "exit_price", "net_return_bps", "exit_reason", "parent_stopped",
        "scheduled_exit_index",
    )
    return {"scenario": scenario, **{key: row.get(key) for key in keys}}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create one stop-aware, scheduler-aware parent profile and its ledger."""

    raw_base, raw_stress = _build_events(
        ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json",
        EXTENSION_MIX,
    )
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)

    # First reproduce the historical scheduler.  This is a provenance check,
    # not the runnable safety result.
    raw_accepted, raw_scheduler = apply_window(raw_base, SCHEDULER)
    stop_base_input = _stop_aware_rows(raw_base, frames, stress=False)
    stop_stress_input = _stop_aware_rows(raw_stress, frames, stress=True)
    base_accepted, base_scheduler = apply_window(stop_base_input, SCHEDULER)
    stress_accepted, stress_scheduler = apply_window(stop_stress_input, SCHEDULER)

    raw_ids = {_identity(row) for row in raw_accepted}
    stop_ids = {_identity(row) for row in base_accepted}
    # With a loss-count-only breaker the outcome signs should be stable under
    # a protection stop.  If a later change makes that false, the report
    # highlights it rather than inheriting an invalid scheduler state.
    scheduler_parity = {
        "raw_accepted_count": len(raw_accepted),
        "stop_aware_accepted_count": len(base_accepted),
        "same_signal_universe": raw_ids == stop_ids,
        "raw_only_signals": sorted(raw_ids - stop_ids),
        "stop_only_signals": sorted(stop_ids - raw_ids),
    }

    # V21 wallet accounting is reused only for sizing/overlap mathematics; it
    # receives the already stop-aware, scheduler-aware parent ledger.
    wallet_base, wallet_base_ledger = _replay(_wallet_rows(base_accepted), overlay_budget_pct=0.000001, stress=False)
    wallet_stress, wallet_stress_ledger = _replay(_wallet_rows(stress_accepted), overlay_budget_pct=0.000001, stress=True)

    stopped = [row for row in base_accepted if bool(row.get("parent_stopped"))]
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_EXECUTION_READINESS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "strategy_status": "RESEARCH_MORE",
        "execution_profile": {
            "profile_id": "long_69k_parent_1h_nplus5_h48h96_stop10_risk5_v2",
            "side": "LONG",
            "symbols": list(SYMBOLS),
            "signal_bar": "closed 1h candle N",
            "entry": "N+5 executable 1h open",
            "entry_latency_bars": 4,
            "base_exit": "H48 vertical barrier",
            "conditional_extension": EXTENSION_MIX,
            "max_exit": "H96 vertical barrier for only the recorded SOL/BTC continuation branches",
            "parent_stop": {
                "distance_pct": PARENT_STOP_PCT * 100.0,
                "fill_policy": "bar low crosses stop; fill at open when open <= stop, otherwise stop price",
                "reason": "catastrophe protection, not selected exit alpha",
            },
            "risk": {
                "wallet_risk_pct": 5.0,
                "max_leverage": 10.0,
                "wallet_utilization_cap_pct": 85.0,
                "global_open_risk_cap_pct": 20.0,
            },
            "loss_scheduler": {
                "scope": "global",
                "loss_count": 2,
                "window_hours": 48,
                "pause_hours": 48,
                "outcome_source": "stop-aware realised parent exit only",
            },
            "adds": {
                "enabled": False,
                "reason": "existing add1/add2 5m timing did not beat shifted/random timing controls; no incremental risk until a new trigger passes",
                "historic_reference_only": "V21 parent 5% + overlay 2.5%",
            },
        },
        "lineage": {
            "base_signal_and_gate_source": "analysis/reports/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json",
            "loss_gate_source": "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json",
            "extension_mix": EXTENSION_MIX,
            "frozen_parent_ledger": "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv",
            "frozen_parent_ledger_sha256": _sha256(ROOT / "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv"),
            "reconstruction_report": "analysis/reports/long_69k_parent_reconstruction_20260904.json",
            "gate_ablation_report": "analysis/reports/long_69k_parent_gate_ablation_20260831.json",
        },
        "reference_alpha_before_safety": _summary(raw_accepted),
        "stop_aware_parent_base": _summary(base_accepted),
        "stop_aware_parent_stress": _summary(stress_accepted),
        "stop_diagnostics": {
            "stopped_parent_count": len(stopped),
            "stopped_trade_ids": [str(row["trade_id"]) for row in stopped],
            "base_return_delta_vs_raw_bps": float(_summary(base_accepted)["net_return_bps"] - _summary(raw_accepted)["net_return_bps"]),
        },
        "chronological_validation": {
            "raw_reference": _chronological_folds(raw_accepted),
            "stop_aware_parent": _chronological_folds(base_accepted),
            "stress_stop_aware_parent": _chronological_folds(stress_accepted),
            "interpretation": "The raw alpha and the realised stop-aware risk policy are both reported. The scheduler-aware result must not be mistaken for a new entry filter.",
        },
        "scheduler": {
            "raw_reference": raw_scheduler,
            "base_stop_aware": base_scheduler,
            "stress_stop_aware": stress_scheduler,
            "parity": scheduler_parity,
        },
        "wallet_projection_100usd": {
            "base": wallet_base,
            "stress": wallet_stress,
            "interpretation": "Risk-sized compounding projection, not unlevered alpha bps. Adds are disabled here.",
        },
        "remaining_gates": {
            "current_mix_shifted_and_random_timing": "REQUIRED",
            "independent_vectorbt_parity": "REQUIRED",
            "independent_backtrader_parity": "REQUIRED",
            "add_timing_controls": "FAILED_PREVIOUSLY_ADD_DISABLED",
            "shadow_fill_reconciliation": "REQUIRED",
        },
        "decision": {
            "status": "RESEARCH_MORE",
            "reason": "The parent is now specified with coherent stop-aware scheduling and sizing. It remains research-only until timing controls and independent-engine parity pass; its add overlay is explicitly disabled.",
        },
    }
    ledger = [*[_serialize_row(row, "raw_reference") for row in raw_accepted], *[_serialize_row(row, "stop_aware_base") for row in base_accepted], *[_serialize_row(row, "stop_aware_stress") for row in stress_accepted]]
    ledger.extend({"scenario": "wallet_base", **item} for item in wallet_base_ledger)
    ledger.extend({"scenario": "wallet_stress", **item} for item in wallet_stress_ledger)
    report["ledger"] = {
        "row_count": len(ledger),
        "schema": "parent event rows plus separate wallet closed-leg rows",
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    args = parser.parse_args()
    report, ledger = run()
    save_path = Path(args.save).resolve()
    ledger_path = Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "raw_bps": report["reference_alpha_before_safety"]["net_return_bps"],
        "stop_aware_bps": report["stop_aware_parent_base"]["net_return_bps"],
        "stopped": report["stop_diagnostics"]["stopped_parent_count"],
        "scheduler_same": report["scheduler"]["parity"]["same_signal_universe"],
        "wallet_final_usd": report["wallet_projection_100usd"]["base"]["final_equity_usd"],
        "report": str(save_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
