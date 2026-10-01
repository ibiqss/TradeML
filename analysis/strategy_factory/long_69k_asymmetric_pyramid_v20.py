# -*- coding: utf-8 -*-
"""Asymmetric continuation pyramid for the frozen 69k LONG core.

The first add may use the normal continuation gate.  A second, smaller add is
only allowed when the continuation score is stricter (the causal equivalent
of an A+ signal).  Parent exits remain immutable; each add keeps its own
next-open, stop and vertical-barrier lifecycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import (  # noqa: E402
    CORE_EXPECTED_NET_BPS,
    CORE_EXPECTED_TRADES,
)
from analysis.strategy_factory.long_69k_pyramid_transfer_v19 import (  # noqa: E402
    _build_trade_rows,
    _metric,
    _rows,
    _sha256,
)


VERSION = "long_69k_asymmetric_pyramid_v20"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_asymmetric_pyramid_v20_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_asymmetric_pyramid_v20_ledger_730d_20260830.csv"


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} core trades, got {len(trades)}")
    core = [{"signal_time": x["signal_time"], "net_return_bps": float(x["net_return_bps"])} for x in trades]

    # The first add uses the established score>=4 continuation gate.  The
    # second add is smaller and must clear a stricter gate; this directly tests
    # the proposed A+ rule without selecting it from final outcomes.
    variants = [
        (4, 4, 0.50, 0.25),
        (4, 4, 0.75, 0.25),
        (4, 4, 0.75, 0.50),
        (4, 4, 1.00, 0.50),
        (4, 5, 0.50, 0.25),
        (4, 5, 0.75, 0.25),
        (4, 5, 0.75, 0.50),
        (4, 5, 1.00, 0.50),
        (4, 6, 0.50, 0.25),
        (4, 6, 0.75, 0.25),
        (4, 6, 0.75, 0.50),
        (4, 6, 1.00, 0.50),
    ]
    metrics: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for first_threshold, second_threshold, first_fraction, second_fraction in variants:
        rows = _rows(
            trades,
            frames,
            score_threshold=first_threshold,
            second_score_threshold=second_threshold,
            first_fraction=first_fraction,
            second_fraction=second_fraction,
            lock_bps=None,
        )
        metric = _metric(rows, core)
        name = f"first{first_threshold}_second{second_threshold}_add{str(first_fraction).replace('.', '')}_{str(second_fraction).replace('.', '')}"
        metric.update({"variant": name, "first_score_threshold": first_threshold, "second_score_threshold": second_threshold})
        metrics.append(metric)
        ledger.extend([{**row, "variant": name} for row in rows])

    selected = max(metrics, key=lambda x: float(x["train"]["net_return_bps"] + x["tune"]["net_return_bps"])) if metrics else None
    best_lockbox = max(metrics, key=lambda x: float(x["lockbox"]["net_return_bps"])) if metrics else None
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_ASYMMETRIC_PYRAMID_V20",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {
            "decision": "closed candle",
            "fill": "next open",
            "parent": "immutable frozen core",
            "first_add": "score>=4, parent mark>0, continuation evidence",
            "second_add": "smaller add; stricter score gate; parent mark>0",
            "add_horizon_bars": 48,
            "add_stop_bps": 1000.0,
            "future_mfe_used": False,
        },
        "search": {"first_score_threshold": 4, "second_score_thresholds": [4, 5, 6], "first_fractions": [0.5, 0.75, 1.0], "second_fractions": [0.25, 0.5], "parent_lock": "disabled_by_evidence"},
        "summary": metrics,
        "selection": {"method": "train+tune only; lockbox descriptive", "selected_variant": selected["variant"] if selected else None, "best_lockbox_variant": best_lockbox["variant"] if best_lockbox else None},
        "diagnostics": diagnostics,
        "ledger": {"one_row_per_trade_per_variant": True, "row_count": len(ledger)},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Run wallet risk-sized replay and independent parity before packaging."},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run()
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    top = sorted(report["summary"], key=lambda x: float(x["lockbox"]["net_return_bps"]), reverse=True)[:8]
    print(json.dumps({"selected": report["selection"], "top_lockbox": [{"variant": x["variant"], "full": x["full"]["net_return_bps"], "lockbox": x["lockbox"]["net_return_bps"], "add1": x["add1_count"], "add2": x["add2_count"]} for x in top], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
