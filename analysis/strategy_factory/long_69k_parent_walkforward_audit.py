"""Audit the two weak raw windows of the frozen LONG 69k parent policy.

This is diagnostic-only: it rebuilds the already-frozen base/gates/extension
policy and groups its final 120 calendar days by *signal time*.  It neither
retunes an entry threshold nor produces a strategy candidate.  The purpose is
to distinguish a concentrated event loss from a broad regime failure before
any change is proposed to the frozen parent blueprint.
"""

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
from analysis.strategy_factory.long_50k_combo_extension_validation import (  # noqa: E402
    COMBO_DEFAULT,
    _extension_mix,
)
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


EXTENSION_MIX = "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"
SAVE_DEFAULT = ROOT / "analysis/reports/long_69k_parent_walkforward_audit_20260831.json"


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row["net_return_bps"]) for row in rows], dtype=float)
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()),
        "winner_bps": float(winners.sum()),
        "loser_bps": float(losers.sum()),
        "loss_count": int(len(losers)),
        "worst_trade_bps": float(values.min()) if len(values) else 0.0,
        "top3_loss_bps": float(np.sort(losers)[:3].sum()) if len(losers) else 0.0,
        "positive_rate": float((values > 0.0).mean()) if len(values) else 0.0,
    }


def _build_rows() -> list[dict[str, Any]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    for gate in combo["results"][0].get("gates", []):
        _apply(masks, arrays, gate)
    rows, _stress = _policy(frames, masks, _extension_mix(EXTENSION_MIX))
    return sorted(rows, key=lambda row: str(row["signal_time"]))


def run() -> dict[str, Any]:
    rows = _build_rows()
    end = max(pd.Timestamp(row["signal_time"]) for row in rows)
    recent_start = end - pd.Timedelta(days=120)
    recent = [row for row in rows if pd.Timestamp(row["signal_time"]) >= recent_start]
    buckets = np.array_split(np.asarray(recent, dtype=object), 6)
    folds: list[dict[str, Any]] = []
    for ordinal, bucket in enumerate(buckets, start=1):
        fold_rows = list(bucket)
        per_symbol = {symbol: _summary([row for row in fold_rows if str(row["symbol"]) == symbol]) for symbol in SYMBOLS}
        worst = sorted(fold_rows, key=lambda row: float(row["net_return_bps"]))[:5]
        folds.append({
            "fold": ordinal,
            "start_signal_time": str(fold_rows[0]["signal_time"]),
            "end_signal_time": str(fold_rows[-1]["signal_time"]),
            "summary": _summary(fold_rows),
            "per_symbol": per_symbol,
            "worst_trades": [
                {
                    "trade_id": f"{row['symbol']}_sig{row['signal_index']}",
                    "symbol": row["symbol"],
                    "signal_time": str(row["signal_time"]),
                    "net_return_bps": float(row["net_return_bps"]),
                    "horizon": int(row["exit_index"]) - int(row["entry_index"]),
                }
                for row in worst
            ],
        })
    result = {
        "schema_version": "long_69k_parent_walkforward_audit_v1",
        "report": "LONG_69K_PARENT_WALK_FORWARD_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "extension_mix": EXTENSION_MIX,
        "scope": "raw unscheduled parent policy; last 120 calendar days; equal count chronological buckets",
        "recent_summary": _summary(recent),
        "folds": folds,
        "interpretation": "Negative folds identify what must be explained before a new causal filter is considered. They are not a licence to remove those trades retrospectively.",
    }
    result["report_hash"] = canonical_hash(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    output = run()
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"recent": output["recent_summary"], "fold_nets": [fold["summary"]["net_return_bps"] for fold in output["folds"]], "report": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
