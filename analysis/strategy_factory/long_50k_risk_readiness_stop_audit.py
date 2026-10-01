# -*- coding: utf-8 -*-
"""Research-only wallet-risk audit for a stopped 50k alpha variant.

This adapter deliberately keeps price-return validation and wallet sizing in
separate artifacts.  It applies the declared path-dependent stop first, then
the causal rolling-loss window, and only then projects the resulting trades
through the shared 10x risk contract.  It never creates a candidate, bundle,
shadow configuration, or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from analysis.strategy_factory.alpha_allocator import validate_leverage_plan  # noqa: E402
from analysis.strategy_factory.risk_contract import apply_risk_sizing  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_risk_readiness_stop600_window48_pause72_730d_20260829.json"
COMBO_DEFAULT = harness.COMBO_DEFAULT
DEFAULT_STOP_BPS = 600.0
DEFAULT_OVERLAY = WindowSpec("global_loss2_window48h_pause72h", "global", 2, 48, 72)


def _load_and_stop(combo_path: Path, stop_bps: float) -> list[dict[str, Any]]:
    base, _ = harness._build_events(combo_path, EXTENSION_MIX)
    frames = harness._load_frames(
        harness.SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    return [
        _hard_stop_row(row, frames[str(row["symbol"])], float(stop_bps), stress=False)
        for row in base
    ]


def run(
    *,
    combo_path: Path = COMBO_DEFAULT,
    save_path: Path = SAVE_DEFAULT,
    stop_bps: float = DEFAULT_STOP_BPS,
    loss_count: int = DEFAULT_OVERLAY.loss_count,
    window_hours: int = DEFAULT_OVERLAY.window_hours,
    cooldown_hours: int = DEFAULT_OVERLAY.cooldown_hours,
    leverage: float = 10.0,
    risk_budget_pct: float = 0.05,
    max_stop_pct: float = 0.065,
) -> dict[str, Any]:
    if float(stop_bps) <= 0 or int(loss_count) < 1 or int(window_hours) < 1 or int(cooldown_hours) < 1:
        raise ValueError("stop_bps and rolling-window parameters must be positive")
    overlay = WindowSpec(
        f"global_loss{int(loss_count)}_window{int(window_hours)}h_pause{int(cooldown_hours)}h",
        "global",
        int(loss_count),
        int(window_hours),
        int(cooldown_hours),
    )
    stopped = _load_and_stop(combo_path, float(stop_bps))
    accepted, diagnostics = apply_window(stopped, overlay)
    annotated, metrics, gates = apply_risk_sizing(
        accepted,
        leverage=float(leverage),
        risk_budget_pct=float(risk_budget_pct),
        max_stop_pct=float(max_stop_pct),
    )
    stop_distance_pct = float(stop_bps) / 10000.0
    liquidation_ok, liquidation_reason, liquidation_distance = validate_leverage_plan(
        stop_distance_pct,
        leverage=float(leverage),
        maintenance_margin_rate=0.005,
        buffer_multiple=2.0,
    )
    gates["exchange_liquidation_buffer"] = {
        "status": "PASS" if liquidation_ok else "FAIL",
        "reason": liquidation_reason,
        "stop_distance_pct": stop_distance_pct,
        "required_buffer_multiple": 2.0,
        "estimated_liquidation_distance_pct": float(liquidation_distance),
        "model": "conservative_allocator_estimate; exact exchange brackets still required for live",
    }
    all_risk_gates_pass = all(
        str(item.get("status")) == "PASS"
        for name, item in gates.items()
        if name != "account_drawdown"
    )
    report = {
        "schema_version": "long_50k_risk_readiness_stop_audit_v1",
        "report": "LONG_50K_RISK_READINESS_STOP_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
        },
        "stop": {
            "hard_stop_bps": float(stop_bps),
            "adverse_gap_fill": "bar_open",
            "effective_from": "entry_bar_onward",
        },
        "overlay": overlay.__dict__,
        "input_trades": len(stopped),
        "accepted_trades": len(accepted),
        "overlay_diagnostics": {
            "skipped_trades": diagnostics["skipped_trades"],
            "trigger_count": diagnostics["trigger_count"],
        },
        "risk_profile": {
            "leverage": float(leverage),
            "risk_budget_pct": float(risk_budget_pct),
            "max_stop_pct": float(max_stop_pct),
        },
        "risk_metrics": metrics,
        "risk_gates": gates,
        "status": "RISK_AUDIT_PASS" if all_risk_gates_pass else "RISK_AUDIT_WARN",
        "annotated_row_count": len(annotated),
        "interpretation": (
            "Wallet-sized results are a separate projection from price-return bps. "
            "The declared protective stop is applied before risk sizing; no stop is inferred."
        ),
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--stop-bps", type=float, default=DEFAULT_STOP_BPS)
    parser.add_argument("--loss-count", type=int, default=DEFAULT_OVERLAY.loss_count)
    parser.add_argument("--window-hours", type=int, default=DEFAULT_OVERLAY.window_hours)
    parser.add_argument("--cooldown-hours", type=int, default=DEFAULT_OVERLAY.cooldown_hours)
    parser.add_argument("--leverage", type=float, default=10.0)
    parser.add_argument("--risk-budget-pct", type=float, default=0.05)
    parser.add_argument("--max-stop-pct", type=float, default=0.065)
    args = parser.parse_args()
    report = run(
        combo_path=Path(args.combo),
        save_path=Path(args.save),
        stop_bps=args.stop_bps,
        loss_count=args.loss_count,
        window_hours=args.window_hours,
        cooldown_hours=args.cooldown_hours,
        leverage=args.leverage,
        risk_budget_pct=args.risk_budget_pct,
        max_stop_pct=args.max_stop_pct,
    )
    print("status", report["status"])
    print("risk_metrics", report["risk_metrics"])
    print("risk_gates", report["risk_gates"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
