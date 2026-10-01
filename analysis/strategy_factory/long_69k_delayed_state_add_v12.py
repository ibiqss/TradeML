# -*- coding: utf-8 -*-
"""Causal delayed/recovery-gated add research for the frozen LONG core.

The V10/V11 experiments kept an add open at bar zero and tried to repair it.
This lab tests the other side of the oracle gap: keep the parent immutable and
open the add only after a closed-candle recovery state.  An early exhaustion
state blocks or removes the add.  All fills are next-open and all outcome
returns are audit labels only.
"""

from __future__ import annotations

import argparse
import hashlib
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
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_research import _build_trade_rows, _periods, _summary_field  # noqa: E402
from analysis.strategy_factory.long_69k_reversible_tactical_add_v10 import _feature_rows  # noqa: E402
from analysis.strategy_factory.long_69k_path_state_research_v11 import _partition, _state, _threshold_map  # noqa: E402


VERSION = "long_69k_delayed_state_add_v12"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_delayed_state_add_v12_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_delayed_state_add_v12_ledger_730d_20260830.csv"
ADD_FRACTION = 1.25
ADD_STOP_BPS = 1000.0
STRESS_EXTRA_BPS = 30.0
STATE_BARS = ((3, 6), (3, 6, 8, 12))
STATE_VARIANTS = ("path_only", "strict_flow", "strict_positioning", "path_flow_or_oi")


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _piece(entry: float, exit_price: float, size: float, entry_index: int, exit_index: int, reason: str) -> dict[str, Any]:
    gross = (float(exit_price) / float(entry) - 1.0) * 10000.0
    net = gross - 10.0
    return {"size": float(size), "entry_price": float(entry), "entry_index": int(entry_index), "exit_index": int(exit_index), "gross_bps": float(gross), "net_bps": float(net), "contribution_bps": float(size) * float(net), "exit_reason": str(reason)}


def _simulate_delayed(trade: dict[str, Any], frame: pd.DataFrame, states: dict[int, str], policy: str, bars: tuple[int, ...]) -> dict[str, Any]:
    """Replay an add whose first entry is a closed-bar recovery decision."""
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    start = int(trade["entry_index"]) + 1
    deadline = min(int(trade["exit_index"]), len(frame) - 1)
    if start > deadline or not np.isfinite(opens[start]):
        return {"valid": False}
    events: dict[int, tuple[float, int, str]] = {}
    current_target = 0.0
    recovery_count = 0
    for bar in bars:
        state = str(states.get(int(bar), "NEUTRAL"))
        if state == "EXHAUSTION":
            recovery_count = 0
            target = 0.0
        elif state == "RECOVERY":
            recovery_count += 1
            if policy == "delayed_half_then_full":
                target = 0.50 if recovery_count == 1 else ADD_FRACTION
            else:
                target = ADD_FRACTION
        else:
            target = current_target
        current_target = float(target)
        execution = int(trade["entry_index"]) + int(bar) + 1
        if execution > start and execution < deadline:
            events[execution] = (float(target), int(bar), state)
    active: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    lifecycle: list[dict[str, Any]] = []
    exposure_area = 0.0
    peak_exposure = 0.0
    turnover = 0.0
    for index in range(start, deadline + 1):
        bar_open = _num(opens[index])
        low = _num(lows[index])
        close = _num(closes[index])
        if low is not None:
            for item in list(active):
                stop = float(item["stop"])
                if low <= stop:
                    stop_price = bar_open if bar_open is not None and bar_open <= stop else stop
                    closed.append(_piece(item["entry_price"], stop_price, item["size"], item["entry_index"], index, "ADD_HARD_STOP"))
                    active.remove(item)
                    lifecycle.append({"type": "hard_stop", "execution_index": index, "size": float(item["size"])})
        if index in events and bar_open is not None:
            target, trigger_bar, state = events[index]
            current = float(sum(item["size"] for item in active))
            delta = target - current
            if delta < -1e-9:
                remaining = -delta
                for item in sorted(list(active), key=lambda item: int(item["entry_index"]), reverse=True):
                    amount = min(float(item["size"]), remaining)
                    if amount > 0:
                        closed.append(_piece(item["entry_price"], bar_open, amount, item["entry_index"], index, "STATE_TRIM"))
                        item["size"] -= amount
                        remaining -= amount
                        turnover += amount
                        if item["size"] <= 1e-10:
                            active.remove(item)
                    if remaining <= 1e-10:
                        break
            elif delta > 1e-9:
                active.append({"size": float(delta), "entry_price": float(bar_open), "entry_index": int(index), "stop": float(bar_open) * (1.0 - ADD_STOP_BPS / 10000.0)})
                turnover += delta
            lifecycle.append({"type": "state_allocation", "trigger_bar": int(trigger_bar), "state": state, "target_add": float(target), "delta": float(delta), "execution_index": int(index)})
        exposure = float(sum(item["size"] for item in active))
        exposure_area += exposure
        peak_exposure = max(peak_exposure, exposure)
        if index >= deadline and close is not None:
            for item in list(active):
                closed.append(_piece(item["entry_price"], close, item["size"], item["entry_index"], index, "PARENT_EXIT"))
                active.remove(item)
    contribution = float(sum(item["contribution_bps"] for item in closed))
    stress = float(sum(item["size"] * (item["net_bps"] - STRESS_EXTRA_BPS) for item in closed))
    return {"valid": True, "contribution_bps": contribution, "stress_contribution_bps": stress, "avg_add_exposure": exposure_area / max(1, deadline - start + 1), "peak_add_exposure": peak_exposure, "turnover": turnover, "lifecycle": lifecycle, "pieces": closed}


def _metric(rows: list[dict[str, Any]], base: list[dict[str, Any]], name: str) -> dict[str, Any]:
    periods = _periods(rows)
    base_periods = _periods(base)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    train_tune = _summary_field(periods["train"] + periods["tune"], "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    stress = _summary_field(periods["full"], "stress_combined_net_bps")
    base_full = _summary_field(base_periods["full"], "combined_net_bps")
    base_lock = _summary_field(base_periods["lockbox"], "combined_net_bps")
    return {"variant": name, "full": full, "train": train, "tune": tune, "train_tune": train_tune, "lockbox": lock, "stress": stress, "max_drawdown_bps": float(full["max_drawdown_bps"]), "lockbox_max_drawdown_bps": float(lock["max_drawdown_bps"]), "incremental_vs_base_bps": float(full["net_return_bps"] - base_full["net_return_bps"]), "lockbox_incremental_vs_base_bps": float(lock["net_return_bps"] - base_lock["net_return_bps"]), "risk_normalized_to_base_dd": float(full["net_return_bps"] * float(base_full["max_drawdown_bps"]) / float(full["max_drawdown_bps"])) if float(full["max_drawdown_bps"]) > 0 else None, "avg_add_exposure": float(np.mean([row.get("avg_add_exposure", 0.0) for row in periods["full"]])), "peak_add_exposure": float(max(row.get("peak_add_exposure", 0.0) for row in periods["full"])), "turnover": float(sum(row.get("add_turnover", 0.0) for row in periods["full"])), "future_outcome_used_in_rule": False}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not V5_REPORT.exists() or not V5_LEDGER.exists():
        raise FileNotFoundError("V5 artifacts are required")
    v5 = json.loads(V5_REPORT.read_text(encoding="utf-8"))
    if _sha256(V5_LEDGER) != v5.get("ledger", {}).get("sha256"):
        raise RuntimeError("V5 ledger hash mismatch")
    ledger = pd.read_csv(V5_LEDGER)
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES or abs(sum(float(t["net_return_bps"]) for t in trades) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core mismatch")
    base = ledger[ledger["experiment"].astype(str) == "bar0_add125x_base"].to_dict(orient="records")
    base.sort(key=lambda row: _ts(row["signal_time"]))
    for row in base:
        for key in ("combined_net_bps", "stress_combined_net_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
    partitions = _partition(trades)
    frontier = _feature_rows(trades, frames)
    # Derive the peak gap without using any future candle.  It is the
    # concrete "early peak then no continuation" feature used by the state.
    for rows in frontier.values():
        for row in rows:
            peak = _num(row["features"].get("running_mfe_bps"))
            current = _num(row["features"].get("current_return_bps"))
            row["features"]["peak_to_current_gap_bps"] = peak - current if peak is not None and current is not None else None
    thresholds_by_bar = {int(bar): _threshold_map([row for row in rows if partitions.get(str(row["trade_id"])) == "train"]) for bar, rows in frontier.items()}
    state_reports: dict[str, Any] = {}
    details: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    for variant in STATE_VARIANTS:
        maps: dict[int, dict[str, str]] = {}
        econ: dict[str, Any] = {}
        for bar, rows in frontier.items():
            thresholds = thresholds_by_bar[int(bar)]
            labels = [_state(row, thresholds, variant) for row in rows]
            maps[int(bar)] = {str(row["trade_id"]): label for row, label in zip(rows, labels)}
            econ[str(bar)] = {part: {state: {"count": int(sum(label == state for row, label in zip(rows, labels) if partitions.get(str(row["trade_id"])) == part)), "avg_future_add_net_bps": (float(np.mean([row["future_add_net_bps"] for row, label in zip(rows, labels) if partitions.get(str(row["trade_id"])) == part and label == state])) if any(partitions.get(str(row["trade_id"])) == part and label == state for row, label in zip(rows, labels)) else None)} for state in ("EXHAUSTION", "RECOVERY", "NEUTRAL")} for part in ("train", "tune", "lockbox")}
        state_reports[variant] = {"economics": econ}
        for bars in STATE_BARS:
            for policy in ("delayed_recovery_full", "delayed_half_then_full"):
                name = f"{variant}_{policy}_bars{'_'.join(map(str, bars))}"
                rows_out: list[dict[str, Any]] = []
                for trade in trades:
                    states = {bar: maps.get(bar, {}).get(str(trade["trade_id"]), "NEUTRAL") for bar in bars}
                    replay = _simulate_delayed(trade, frames[str(trade["symbol"])], states, policy, bars)
                    contribution = float(replay.get("contribution_bps", 0.0) or 0.0)
                    stress = float(replay.get("stress_contribution_bps", 0.0) or 0.0)
                    rows_out.append({"experiment": name, "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"]), "signal_time": str(trade["signal_time"]), "parent_net_return_bps": float(trade["net_return_bps"]), "combined_net_bps": float(trade["net_return_bps"] + contribution), "stress_combined_net_bps": float(trade["net_return_bps"] + stress), "addon_contribution_bps": contribution, "avg_add_exposure": float(replay.get("avg_add_exposure", 0.0) or 0.0), "peak_add_exposure": float(replay.get("peak_add_exposure", 0.0) or 0.0), "add_turnover": float(replay.get("turnover", 0.0) or 0.0), "states_json": json.dumps(states, ensure_ascii=False), "lifecycle_json": json.dumps(replay.get("lifecycle", []), ensure_ascii=False), "pieces_json": json.dumps(replay.get("pieces", []), ensure_ascii=False), "future_mfe_used": False})
                detail = _metric(rows_out, base, name)
                detail["state_variant"] = variant
                detail["policy"] = policy
                detail["decision_bars"] = list(bars)
                details.append(detail)
                ledger_rows.extend(rows_out)
    base_metric = _metric(base, base, "bar0_add125x_base")
    eligible = [item for item in details if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_metric["train_tune"]["net_return_bps"])]
    selected = max(eligible, key=lambda item: float(item["risk_normalized_to_base_dd"] or -1e99)) if eligible else None
    report: dict[str, Any] = {"schema_version": VERSION, "report": "LONG_69K_DELAYED_STATE_ADD_V12", "research_only": True, "side_scope": "LONG_ONLY", "strategy_candidate_generation": False, "shadow_bundle_generated": False, "live_promotion": False, "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_ledger_sha256": _sha256(V5_LEDGER)}, "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"}, "causal_contract": {"decision": "closed path state", "fill": "next candle open", "parent_immutable": True, "initial_add_fraction": 0.0, "recovery_add_fraction": ADD_FRACTION, "hard_stop_bps": ADD_STOP_BPS, "future_outcome_used_in_rule": False}, "oracle_gap_reference": {"skip_parent_losers_full_bps": 166319.41284961338, "skip_add_losers_full_bps": 168469.80486519448, "note": "future-outcome upper bounds; not executable"}, "thresholds_by_decision_bar": {str(bar): threshold for bar, threshold in thresholds_by_bar.items()}, "state_definitions": {"path_only": "peak-to-current giveback + stale high + acceptance failure versus drawdown + recovery + fresh high + acceptance", "strict_flow": "path state plus flow confirmation", "strict_positioning": "path state plus OI confirmation", "path_flow_or_oi": "path state plus flow or OI confirmation"}, "state_economics": state_reports, "base_uniform": base_metric, "policies": {"summary": [{key: item[key] for key in ("variant", "state_variant", "policy", "decision_bars", "full", "train_tune", "lockbox", "stress", "max_drawdown_bps", "lockbox_max_drawdown_bps", "incremental_vs_base_bps", "risk_normalized_to_base_dd", "avg_add_exposure", "peak_add_exposure", "turnover")} for item in details], "details": details}, "selection": {"method": "train_plus_tune 95pct baseline-net floor; lockbox untouched", "selected_variant": selected["variant"] if selected else "bar0_add125x_base", "lockbox_used_for_selection": False}, "diagnostics": diagnostics, "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Delayed recovery-gated add is exploratory until it beats the frozen bar0 add out of sample and passes wallet/margin replay."}, "ledger": {"one_row_per_trade_per_policy": True, "row_count": len(ledger_rows)}}
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, rows = run()
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    selected = report["selection"]["selected_variant"]
    detail = next((x for x in report["policies"]["details"] if x["variant"] == selected), report["base_uniform"])
    print(json.dumps({"selected_variant": selected, "selected_full_net_bps": detail["full"]["net_return_bps"], "selected_lockbox_net_bps": detail["lockbox"]["net_return_bps"], "policy_count": len(report["policies"]["details"]), "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
