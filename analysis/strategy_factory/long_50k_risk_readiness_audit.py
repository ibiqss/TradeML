# -*- coding: utf-8 -*-
"""Risk-contract audit for the frozen rolling-window alpha (research-only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.risk_contract import apply_risk_sizing  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_risk_readiness_audit_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, _ = _build_events(combo_path, EXTENSION_MIX)
    accepted, diagnostics = apply_window(base, OVERLAY)
    annotated, metrics, gates = apply_risk_sizing(
        accepted,
        leverage=10.0,
        risk_budget_pct=0.05,
        max_stop_pct=0.065,
    )
    report = {
        "schema_version": "long_50k_risk_readiness_audit_v1",
        "report": "LONG_50K_RISK_READINESS_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "overlay": OVERLAY.__dict__,
        "input_trades": len(base),
        "accepted_trades": len(accepted),
        "overlay_diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"]},
        "risk_profile": {"leverage": 10.0, "risk_budget_pct": 0.05, "max_stop_pct": 0.065},
        "risk_metrics": metrics,
        "risk_gates": gates,
        "status": "BLOCKED_MISSING_PROTECTIVE_STOPS" if metrics["missing_stop_count"] else "RISK_AUDIT_PASS",
        "annotated_row_count": len(annotated),
        "interpretation": "Price-return alpha is kept separate from wallet-risk performance. Missing protective stops block leveraged readiness; no stop is inferred.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    print("status", report["status"], "missing_stops", report["risk_metrics"]["missing_stop_count"], "risk_gate", report["risk_gates"]["risk_budget"]["status"], "compound", report["risk_metrics"]["compound"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
