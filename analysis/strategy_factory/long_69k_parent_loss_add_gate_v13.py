# -*- coding: utf-8 -*-
"""Live-translatable parent-loss gate for the frozen LONG add.

The rule is intentionally simple and causal: before an add order is sent,
measure the parent position's unrealized PnL on the last closed candle.  If it
is below the configured tolerance, do not open the add.  Final parent/add
outcomes are used only for audit metrics, never for the gate.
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


VERSION = "long_69k_parent_loss_add_gate_v13"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_loss_add_gate_v13_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_parent_loss_add_gate_v13_ledger_730d_20260830.csv"

TOLERANCES_BPS = (0.0, -25.0, -50.0, -100.0, -150.0)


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


def _parent_mark_bps(trade: dict[str, Any], frame: pd.DataFrame) -> float | None:
    index = int(trade["entry_index"])
    if index < 0 or index >= len(frame) or "close" not in frame.columns:
        return None
    close = _num(frame["close"].iloc[index])
    entry = _num(trade.get("entry_price"))
    if close is None or entry is None or entry <= 0:
        return None
    return float((close / entry - 1.0) * 10000.0)


def _effect(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
    saved = 0.0
    sacrificed = 0.0
    blocked = 0
    for left, right in zip(before, after):
        delta = float(right["addon_contribution_bps"]) - float(left["addon_contribution_bps"])
        if abs(delta) <= 1e-12:
            continue
        blocked += 1
        original = float(left["addon_contribution_bps"])
        if original < 0:
            saved += -delta
        elif original > 0:
            sacrificed += delta
    return {"blocked_add_count": blocked, "saved_add_loss_bps": saved, "sacrificed_add_winner_bps": sacrificed, "net_add_delta_bps": saved - sacrificed}


def _metric(rows: list[dict[str, Any]], base: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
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
    parent_mark = [float(row["parent_mark_bps"]) for row in periods["full"] if row.get("parent_mark_bps") is not None]
    blocked_count = int(sum(bool(row.get("add_blocked", False)) for row in periods["full"]))
    lockbox_blocked_count = int(sum(bool(row.get("add_blocked", False)) for row in periods["lockbox"]))
    saved_loss = float(sum(float(row.get("saved_add_loss_bps", 0.0)) for row in periods["full"]))
    sacrificed_winner = float(sum(float(row.get("sacrificed_add_winner_bps", 0.0)) for row in periods["full"]))
    return {"variant": f"parent_mark_gt_{str(tolerance).replace('-', 'm').replace('.', '_')}bps", "tolerance_bps": float(tolerance), "rule": "allow add iff last closed parent mark PnL > tolerance; otherwise skip add", "full": full, "train": train, "tune": tune, "train_tune": train_tune, "lockbox": lock, "stress": stress, "max_drawdown_bps": float(full["max_drawdown_bps"]), "lockbox_max_drawdown_bps": float(lock["max_drawdown_bps"]), "incremental_vs_base_bps": float(full["net_return_bps"] - base_full["net_return_bps"]), "lockbox_incremental_vs_base_bps": float(lock["net_return_bps"] - base_lock["net_return_bps"]), "blocked_add_count": blocked_count, "blocked_add_rate_pct": float(100.0 * blocked_count / len(periods["full"])) if periods["full"] else 0.0, "lockbox_blocked_add_count": lockbox_blocked_count, "saved_add_loss_bps": saved_loss, "sacrificed_add_winner_bps": sacrificed_winner, "net_add_delta_bps": saved_loss - sacrificed_winner, "parent_mark_median_bps": float(np.median(parent_mark)) if parent_mark else None, "future_outcome_used_in_rule": False}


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
        for key in ("combined_net_bps", "stress_combined_net_bps", "addon_contribution_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
    base_by_id = {str(row["trade_id"]): row for row in base}
    metrics: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    for tolerance in TOLERANCES_BPS:
        rows: list[dict[str, Any]] = []
        for trade in trades:
            before = base_by_id[str(trade["trade_id"])]
            mark = _parent_mark_bps(trade, frames[str(trade["symbol"])])
            blocked = mark is None or mark <= float(tolerance)
            after = dict(before)
            if blocked:
                after["combined_net_bps"] = float(trade["net_return_bps"])
                # Stress also removes the add's stress contribution.
                after["stress_combined_net_bps"] = float(trade["net_return_bps"])
                after["addon_contribution_bps"] = 0.0
            original_add = float(before["addon_contribution_bps"])
            saved = -original_add if blocked and original_add < 0 else 0.0
            sacrificed = original_add if blocked and original_add > 0 else 0.0
            after.update({"signal_time": str(trade["signal_time"]), "parent_mark_bps": mark, "add_blocked": bool(blocked), "saved_add_loss_bps": float(saved), "sacrificed_add_winner_bps": float(sacrificed), "tolerance_bps": float(tolerance), "future_mfe_used": False, "experiment": f"parent_mark_gt_{str(tolerance).replace('-', 'm').replace('.', '_')}bps", "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"])})
            rows.append(after)
        detail = _metric(rows, base, tolerance)
        detail["effect_vs_base"] = _effect(base, rows)
        detail["by_symbol"] = {symbol: {"trade_count": int(sum(row["symbol"] == symbol for row in rows)), "blocked": int(sum(row["symbol"] == symbol and row["add_blocked"] for row in rows)), "net_return_bps": float(sum(row["combined_net_bps"] for row in rows if row["symbol"] == symbol))} for symbol in sorted({str(row["symbol"]) for row in rows})}
        metrics.append(detail)
        output_rows.extend(rows)
    base_metric = _metric(base, base, -float("inf"))
    eligible = [item for item in metrics if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_metric["train_tune"]["net_return_bps"])]
    selected = max(eligible, key=lambda item: float(item["train_tune"]["net_return_bps"])) if eligible else None
    best_lockbox = max(metrics, key=lambda item: float(item["lockbox"]["net_return_bps"])) if metrics else None
    report: dict[str, Any] = {"schema_version": VERSION, "report": "LONG_69K_PARENT_LOSS_ADD_GATE_V13", "research_only": True, "side_scope": "LONG_ONLY", "strategy_candidate_generation": False, "shadow_bundle_generated": False, "live_promotion": False, "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_ledger_sha256": _sha256(V5_LEDGER)}, "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"}, "live_rule_contract": {"decision": "immediately before add order, using last closed parent candle mark", "allow": "parent_unrealized_pnl_bps > tolerance", "deny": "parent_unrealized_pnl_bps <= tolerance or mark missing", "fill": "next candle open after decision", "missing_data": "fail closed; no add", "parent_immutable": True, "future_outcome_used_in_rule": False}, "base_uniform": base_metric, "tolerances": {"summary": metrics, "details": metrics}, "selection": {"method": "train_plus_tune baseline net floor; lockbox untouched", "selected_variant": selected["variant"] if selected else "bar0_add125x_base", "selected_train_tune_net_bps": float(selected["train_tune"]["net_return_bps"]) if selected else float(base_metric["train_tune"]["net_return_bps"]), "best_lockbox_variant": best_lockbox["variant"] if best_lockbox else None, "best_lockbox_net_bps": float(best_lockbox["lockbox"]["net_return_bps"]) if best_lockbox else None, "lockbox_used_for_selection": False}, "diagnostics": diagnostics, "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Parent-loss gate is live-translatable but requires lockbox/WF and wallet replay before deployment."}, "ledger": {"one_row_per_trade_per_tolerance": True, "row_count": len(output_rows)}}
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, output_rows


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
    detail = next((x for x in report["tolerances"]["details"] if x["variant"] == selected), report["base_uniform"])
    print(json.dumps({"selected_variant": selected, "selected_full_net_bps": detail["full"]["net_return_bps"], "selected_lockbox_net_bps": detail["lockbox"]["net_return_bps"], "policy_count": len(report["tolerances"]["details"]), "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
