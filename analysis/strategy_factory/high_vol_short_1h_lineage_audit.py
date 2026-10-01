# -*- coding: utf-8 -*-
"""Audit whether the high-volatility short candidate is actually a 1h alpha.

The existing candidate is useful evidence, but its name is easy to misread:
the frozen blueprint and replay are 5m-native.  This audit makes that lineage
explicit and reports the physical time represented by each bar-based feature.
It intentionally performs no backtest, threshold search, blueprint creation,
shadow mutation, or live configuration change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPORTS = ROOT / "analysis" / "reports"

CANDIDATE_ID = "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576"
RUN_DIR = ROOT / "analysis" / "runs" / "high_vol_short_sweep_flow_soft_5m_h576_20260814T144023Z_acc4fed1a0_component_horizon_repair_v1"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _coverage(path: Path, timestamp_column: str) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path.relative_to(ROOT)), "exists": False}
    frame = pd.read_parquet(path, columns=[timestamp_column])
    ts = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True).dropna()
    return {
        "path": str(path.relative_to(ROOT)),
        "exists": True,
        "rows": int(len(ts)),
        "start": ts.min().isoformat() if len(ts) else None,
        "end": ts.max().isoformat() if len(ts) else None,
    }


def _physical_windows() -> dict[str, dict[str, Any]]:
    # These are the windows actually used by _build_hv_short_5m_frame and the
    # frozen H576 replay.  They are reported as physical time, not reinterpreted
    # as 1h windows.
    return {
        "atr_rel288": {"bars": 288, "bar": "5m", "physical": "24h baseline over 5m ATR"},
        "ret48": {"bars": 48, "bar": "5m", "physical": "4h return"},
        "high48_prev": {"bars": 48, "bar": "5m", "physical": "4h prior-high window"},
        "flow12": {"bars": 12, "bar": "5m", "physical": "1h rolling flow"},
        "oi48": {"bars": 48, "bar": "5m", "physical": "4h OI change"},
        "time_stop": {"bars": 576, "bar": "5m", "physical": "48h maximum holding period"},
    }


def build_audit() -> dict[str, Any]:
    blueprint_path = RUN_DIR / "artifacts" / "blueprint.json"
    report_path = RUN_DIR / "artifacts" / "research_report.json"
    blueprint = _read_json(blueprint_path) if blueprint_path.exists() else {}
    report = _read_json(report_path) if report_path.exists() else {}

    symbols = blueprint.get("setup", {}).get("symbols", [])
    data_coverage: dict[str, Any] = {}
    for symbol in ("BTC", "ETH", "SOL"):
        data_coverage[symbol] = {
            "historical_1h": _coverage(DATA / "historical" / f"{symbol}USDT_1h.parquet", "timestamp"),
            "historical_5m": _coverage(DATA / "historical" / f"{symbol}USDT_5m.parquet", "timestamp"),
            "aggtrade_1h": _coverage(DATA / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet", "timestamp"),
            "metrics_5m": _coverage(DATA / "futures_context" / f"{symbol}USDT_metrics_5m.parquet", "create_time"),
            "open_interest_1h": _coverage(DATA / "futures_context" / f"{symbol}USDT_open_interest_1h.parquet", "timestamp"),
        }

    full = report.get("metrics", {}).get("full", {})
    by_symbol = report.get("metrics", {}).get("by_symbol", {})
    return {
        "schema_version": "high_vol_short_1h_lineage_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "active_registry_mutated": False,
        "candidate_id": CANDIDATE_ID,
        "source": {
            "blueprint": str(blueprint_path.relative_to(ROOT)),
            "research_report": str(report_path.relative_to(ROOT)),
            "signal_implementation": "analysis/strategy_factory/regime_completion_pipeline.py::_build_hv_short_5m_frame",
        },
        "declared_contract": {
            "blueprint_timeframe": blueprint.get("setup", {}).get("timeframe"),
            "blueprint_scope_days": blueprint.get("setup", {}).get("scope_days"),
            "blueprint_symbols": symbols,
            "report_timeframe": report.get("timeframe"),
            "report_scope": report.get("metrics", {}).get("scope"),
            "observed_trade_count": full.get("trade_count"),
            "observed_by_symbol": {
                symbol: values.get("summary", {})
                for symbol, values in by_symbol.items()
                if isinstance(values, dict)
            },
        },
        "bar_to_time_mapping": _physical_windows(),
        "lineage_findings": [
            {
                "finding": "NATIVE_5M_SIGNAL",
                "severity": "HIGH",
                "detail": "The frozen setup reads 5m OHLCV, 5m flow delta, and 5m OI metrics; no 1h setup candle is part of the signal contract.",
            },
            {
                "finding": "NO_1H_ALPHA_EVIDENCE",
                "severity": "HIGH",
                "detail": "The positive report is evidence for a 5m-native candidate only. It cannot be counted as validation of a 1h primary strategy.",
            },
            {
                "finding": "WINDOW_NAME_MISMATCH",
                "severity": "MEDIUM",
                "detail": "The candidate description says 48h upper sweep rejection, but high48_prev and ret48 are 48 five-minute bars (4h). H576 is the 48h exit horizon.",
            },
            {
                "finding": "SYMBOL_SCOPE_MISMATCH",
                "severity": "MEDIUM",
                "detail": "The frozen candidate reports BTC and ETH only; SOL is not evidence for this cell.",
            },
            {
                "finding": "SAMPLE_GATE",
                "severity": "MEDIUM",
                "detail": "The observed 36 trades are below the project minimum of 80; registry RESEARCH_MORE is therefore not a validation pass.",
            },
        ],
        "data_coverage": data_coverage,
        "decision": "DO_NOT_COUNT_AS_1H_ALPHA",
        "required_next_research": [
            "Define a separate 1h causal setup contract in physical 1h windows.",
            "Keep 5m only as an execution/parity layer after the 1h setup exists.",
            "Re-run the full 1h validation gates on BTC/ETH/SOL with the common 730d window.",
            "Do not port 5m thresholds by dividing or multiplying bar counts without a frozen mechanism rationale.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        default="analysis/reports/high_vol_short_1h_lineage_audit_v1.json",
        help="research-only output path",
    )
    args = parser.parse_args()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_audit(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "candidate_id": CANDIDATE_ID,
        "decision": "DO_NOT_COUNT_AS_1H_ALPHA",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
