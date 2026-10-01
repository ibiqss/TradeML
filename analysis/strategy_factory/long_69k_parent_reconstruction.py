# -*- coding: utf-8 -*-
"""Reconstruct and parity-check the frozen 69k LONG parent event ledger.

The historical 69k result came from a legacy research chain.  A scalar total
is not enough to rely on it: this module resolves that chain, applies its
recorded causal scheduler, and compares every generated parent event to the
immutable raw parent ledger.  The later asymmetric-pyramid ledger is
deliberately not the source of truth for this strategy.  It remains
research-only and never creates a candidate, bundle, live config, or order.

The generated output is useful only when every trade identity, signal time,
entry time/price, exit time and net return matches the pinned source.  Any
mismatch is a NON_COMPARABLE foundation failure, not a new strategy result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402


VERSION = "long_69k_parent_reconstruction_v1"
SELECTED_VARIANT = "canonical_raw_parent"
EXPECTED_TRADES = 250
EXPECTED_NET_BPS = 69255.74988684748
SOURCE_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260831.csv"
RAW_REFERENCE_REPORT = ROOT / "analysis/reports/long_69k_raw_parent_reference_20260904.json"
REGIME_MIX_REPORT = ROOT / "analysis/reports/long_69k_parent_regime_mix_20260904.json"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260904.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260904.csv"
FROZEN_WINDOW = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)


def _resolve_archived_artifact(path: Path) -> Path:
    """Resolve a known report relocation without guessing arbitrary files.

    Reports were moved out of ``analysis/reports`` during the workspace
    cleanup.  Only the explicitly managed strategy-surface archive is a valid
    fallback, and the basename must remain identical.  Missing artifacts are
    still errors; this helper never substitutes a different ledger.
    """

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _iso(value: Any) -> str:
    return _timestamp(value).isoformat()


def _number(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite value: {value!r}")
    return number


def _source_events() -> pd.DataFrame:
    source_path = _resolve_archived_artifact(SOURCE_LEDGER)
    source = pd.read_csv(source_path)
    required = {
        "trade_id", "symbol", "signal_time", "parent_entry_time", "parent_entry_price",
        "parent_exit_time", "parent_exit_reason", "parent_net_return_bps",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"source ledger lacks required columns: {missing}")
    if len(source) != EXPECTED_TRADES or source["trade_id"].duplicated().any():
        raise ValueError("raw parent source is not 250 unique parent events")
    for name in ("signal_time", "parent_entry_time", "parent_exit_time"):
        source[name] = source[name].map(_iso)
    for name in ("parent_entry_price", "parent_net_return_bps"):
        source[name] = source[name].map(_number)
    source = source.sort_values("trade_id", kind="stable").reset_index(drop=True)
    return source


def _generated_events() -> tuple[pd.DataFrame, dict[str, Any]]:
    combo_path = _resolve_archived_artifact(COMBO_DEFAULT)
    raw, _stress = _build_events(combo_path, EXTENSION_MIX)
    accepted, scheduler = apply_window(raw, FROZEN_WINDOW)
    rows: list[dict[str, Any]] = []
    for event in accepted:
        signal_index = int(event["signal_index"])
        entry_index = int(event["entry_index"])
        symbol = str(event["symbol"]).upper()
        rows.append({
            "trade_id": f"{symbol}_sig{signal_index}_entry{entry_index}",
            "symbol": symbol,
            "signal_time": _iso(event["signal_time"]),
            "parent_entry_time": _iso(event["entry_time"]),
            "parent_entry_price": _number(event["entry_price"]),
            "parent_exit_time": _iso(event["exit_time"]),
            "parent_exit_reason": str(event.get("exit_reason", "MAX_TIME")),
            "parent_net_return_bps": _number(event["net_return_bps"]),
            "signal_index": signal_index,
            "entry_index": entry_index,
            "exit_index": int(event["exit_index"]),
            "scheduled_exit_index": int(event.get("scheduled_exit_index", event["exit_index"])),
        })
    generated = pd.DataFrame(rows).sort_values("trade_id", kind="stable").reset_index(drop=True)
    return generated, scheduler


def _compare(source: pd.DataFrame, generated: pd.DataFrame) -> list[dict[str, Any]]:
    source_by_id = source.set_index("trade_id", drop=False)
    generated_by_id = generated.set_index("trade_id", drop=False)
    all_ids = sorted(set(source_by_id.index) | set(generated_by_id.index))
    mismatches: list[dict[str, Any]] = []
    exact_fields = ("symbol", "signal_time", "parent_entry_time", "parent_exit_time", "parent_exit_reason")
    numeric_fields = ("parent_entry_price", "parent_net_return_bps")
    for trade_id in all_ids:
        expected = source_by_id.loc[trade_id] if trade_id in source_by_id.index else None
        actual = generated_by_id.loc[trade_id] if trade_id in generated_by_id.index else None
        if expected is None or actual is None:
            mismatches.append({"trade_id": trade_id, "field": "presence", "expected": expected is not None, "actual": actual is not None})
            continue
        for field in exact_fields:
            if str(expected[field]) != str(actual[field]):
                mismatches.append({"trade_id": trade_id, "field": field, "expected": str(expected[field]), "actual": str(actual[field])})
        for field in numeric_fields:
            if abs(float(expected[field]) - float(actual[field])) > 1e-6:
                mismatches.append({"trade_id": trade_id, "field": field, "expected": float(expected[field]), "actual": float(actual[field])})
    return mismatches


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    source_path = _resolve_archived_artifact(SOURCE_LEDGER)
    combo_path = _resolve_archived_artifact(COMBO_DEFAULT)
    raw_reference_path = _resolve_archived_artifact(RAW_REFERENCE_REPORT)
    regime_mix_path = _resolve_archived_artifact(REGIME_MIX_REPORT)
    source = _source_events()
    generated, scheduler = _generated_events()
    source_net = float(source["parent_net_return_bps"].sum())
    generated_net = float(generated["parent_net_return_bps"].sum()) if not generated.empty else 0.0
    mismatches = _compare(source, generated)
    passes = (
        len(source) == EXPECTED_TRADES
        and len(generated) == EXPECTED_TRADES
        and abs(source_net - EXPECTED_NET_BPS) <= 1e-5
        and abs(generated_net - EXPECTED_NET_BPS) <= 1e-5
        and not mismatches
    )
    status = "PARENT_PARITY_PASS" if passes else "NON_COMPARABLE"
    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_RECONSTRUCTION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "status": status,
        "source": {
            "source_kind": "canonical_raw_parent_ledger",
            "selected_ledger": str(source_path.relative_to(ROOT)).replace("\\", "/"),
            "selected_ledger_sha256": _sha256(source_path),
            "raw_reference_report": str(raw_reference_path.relative_to(ROOT)).replace("\\", "/") if raw_reference_path.exists() else None,
            "raw_reference_report_sha256": _sha256(raw_reference_path),
            "regime_attribution_report": str(regime_mix_path.relative_to(ROOT)).replace("\\", "/") if regime_mix_path.exists() else None,
            "regime_attribution_report_sha256": _sha256(regime_mix_path),
            "legacy_combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "legacy_combo_report_sha256": _sha256(combo_path),
            "extension_mix": EXTENSION_MIX,
            "scheduler": FROZEN_WINDOW.__dict__,
        },
        "expected": {"trades": EXPECTED_TRADES, "net_return_bps": EXPECTED_NET_BPS},
        "actual": {
            "source_trades": int(len(source)), "source_net_return_bps": source_net,
            "generated_trades": int(len(generated)), "generated_net_return_bps": generated_net,
            "generated_entry_delay_bars": sorted((generated["entry_index"] - generated["signal_index"]).unique().tolist()) if not generated.empty else [],
            "scheduler_diagnostics": scheduler,
        },
        "parity": {"pass": passes, "mismatch_count": int(len(mismatches)), "mismatches": mismatches[:100]},
        "decision": {
            "status": status,
            "next_step": (
                "Canonical raw parent reconstruction is parity-clean. Regime attribution is SIDEWAYS_LOWVOL 57,046.65 bps, TRANSITION 12,274.28 bps, and SIDEWAYS_SHOCK -65.18 bps; use this ledger as the only base for parent entry/regime/exit experiments."
                if passes else
                "Do not rank or promote parent changes. Resolve the recorded source/data/code drift first."
            ),
        },
    }
    return report, generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="report JSON path")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="reconstructed ledger CSV path")
    args = parser.parse_args()
    report, ledger = build_report()
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["reconstructed_ledger"] = str(ledger_path.relative_to(ROOT)).replace("\\", "/") if ledger_path.is_relative_to(ROOT) else str(ledger_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "actual": report["actual"], "mismatches": report["parity"]["mismatch_count"]}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PARENT_PARITY_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
