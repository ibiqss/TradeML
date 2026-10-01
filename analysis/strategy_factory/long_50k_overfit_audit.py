# -*- coding: utf-8 -*-
"""Research-only stability audit for the frozen 50k rolling-loss candidate."""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)


def _block_stats(rows: list[dict[str, Any]], count: int = 6) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    output: list[dict[str, Any]] = []
    for index, chunk in enumerate(np.array_split(np.asarray(ordered, dtype=object), count), start=1):
        part = list(chunk)
        if not part:
            continue
        summary = _summary(part)
        output.append({"block": index, "start": str(part[0]["signal_time"]), "end": str(part[-1]["signal_time"]), "summary": summary})
    return output


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    accepted, diagnostics = apply_window(base, OVERLAY)
    stress_accepted, _ = apply_window(stress, OVERLAY)
    symbols: dict[str, Any] = {}
    for symbol in SYMBOLS:
        part = [row for row in accepted if str(row["symbol"]) == symbol]
        symbols[symbol] = {"summary": _summary(part), "trade_count": len(part), "blocks": _block_stats(part, 4)}
    leave_one_out: dict[str, Any] = {}
    for symbol in SYMBOLS:
        part = [row for row in accepted if str(row["symbol"]) != symbol]
        leave_one_out[f"without_{symbol}"] = _summary(part)
    blocks = _block_stats(accepted, 10)
    positive_blocks = int(sum(float(item["summary"]["net_return_bps"]) > 0 for item in blocks))
    stress_blocks = _block_stats(stress_accepted, 10)
    report = {
        "schema_version": "long_50k_overfit_audit_v1",
        "report": "LONG_50K_OVERFIT_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"overlay": OVERLAY.__dict__, "closed_candle": True, "selection": "stability audit only; no thresholds selected"},
        "overall": _summary(accepted),
        "stress": _summary(stress_accepted),
        "by_symbol": symbols,
        "leave_one_symbol_out": leave_one_out,
        "chronological_blocks_10": {"blocks": blocks, "positive_blocks": positive_blocks, "block_count": len(blocks), "status": "PASS" if positive_blocks >= 7 else "WARN"},
        "stress_blocks_10": {"blocks": stress_blocks, "positive_blocks": int(sum(float(item["summary"]["net_return_bps"]) > 0 for item in stress_blocks)), "block_count": len(stress_blocks)},
        "diagnostics": {"input_trades": len(base), "accepted_trades": len(accepted), "skipped_trades": int(diagnostics["skipped_trades"]), "trigger_count": int(diagnostics["trigger_count"])},
        "interpretation": "Stability evidence only. Positive holdout and controls do not eliminate selection bias; forward shadow observation remains required.",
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
    print("overall", report["overall"])
    print("positive_blocks", report["chronological_blocks_10"]["positive_blocks"], "/", report["chronological_blocks_10"]["block_count"])
    for symbol, item in report["by_symbol"].items():
        print(symbol, item["summary"])
    for name, item in report["leave_one_symbol_out"].items():
        print(name, item)
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
