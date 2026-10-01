# -*- coding: utf-8 -*-
"""Legacy v1 bundle writer, intentionally disabled.

Use ``run_sideways_absorption_shadow_bundle.py``. It runs the research path
and emits a versioned immutable bundle through the pipeline adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
READINESS = ROOT / "analysis" / "reports" / "sideways_absorption_5m_shadow_readiness.json"
INDEPENDENT = ROOT / "analysis" / "reports" / "sideways_absorption_5m_independent_backtests.json"
CANONICAL = ROOT / "analysis" / "reports" / "sideways_absorption_5m_execution_lab_report.json"
OUT_JSON = ROOT / "analysis" / "reports" / "sideways_absorption_5m_shadow_bundle.json"
OUT_MD = ROOT / "analysis" / "reports" / "sideways_absorption_5m_shadow_bundle.md"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    raise SystemExit(
        "legacy sideways_absorption_5m_shadow_bundle.py is disabled; "
        "run run_sideways_absorption_shadow_bundle.py instead"
    )

    # Historical implementation retained below for audit/reference only.
    readiness = _load(READINESS)
    independent = _load(INDEPENDENT)
    canonical = _load(CANONICAL)
    primary = next(
        row for row in canonical.get("results", [])
        if row.get("name") == "base_sideways_loose_mss_delta05_W2_H12"
    )
    checks = {
        "shadow_signal_parity": readiness.get("decision") == "SHADOW_READY",
        "independent_engine_parity": independent.get("decision") == "INDEPENDENT_BACKTEST_PASS",
        "all_coin_lifecycle_pass": all(row.get("pass") is True for row in readiness.get("results", [])),
        "all_engine_coin_parity_pass": all(row.get("pass") is True for row in independent.get("engine_parity", {}).values()),
    }
    report = {
        "schema_version": "sideways_absorption_5m_shadow_bundle_v1",
        "research_only": True,
        "live_promotion": False,
        "candidate_id": "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12",
        "component": "sideways_long::absorption_mss_delta05::5m::w2::h12",
        "decision": "SHADOW_READY_WITH_INDEPENDENT_BACKTEST" if all(checks.values()) else "SHADOW_BUNDLE_BLOCKED",
        "checks": checks,
        "canonical_research": {
            "180d": primary.get("periods", {}).get("last180"),
            "last120": primary.get("periods", {}).get("last120"),
            "last54": primary.get("periods", {}).get("last54"),
        },
        "independent_backtests": independent.get("results"),
        "engine_parity": independent.get("engine_parity"),
        "shadow_readiness": readiness.get("results"),
        "source_reports": [
            str(READINESS.relative_to(ROOT)),
            str(INDEPENDENT.relative_to(ROOT)),
            str(CANONICAL.relative_to(ROOT)),
        ],
        "notes": [
            "Shadow and independent backtests use the same frozen component; no retuning occurs between them.",
            "The primary runtime remains no_trade and the paper broker remains zero-leverage/fixed-notional.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption 5M — Shadow + Independent Backtest Bundle",
        "",
        f"Karar: `{report['decision']}`",
        "",
        "| Kontrol | Sonuç |",
        "|---|---|",
    ]
    lines.extend(f"| {key} | {'PASS' if value else 'BLOCK'} |" for key, value in checks.items())
    lines += [
        "",
        "Canonical 180d / 120d / 54d sonuçları ile Vectorbt ve Backtrader sonuçları",
        "ayrı JSON kanıt dosyalarında tutulur; bu bundle yalnızca frozen sürümün",
        "shadow + backtest birlikte geçip geçmediğini kilitler.",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(report["decision"])


if __name__ == "__main__":
    main()
