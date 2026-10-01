"""Pre-registered context/coin-state screen for the frozen LONG parent.

This screen uses only context published on the signal candle and reports
chronological train/tune/lockbox plus leave-one-symbol-out partitions.  It is
not a selector: a context rule must later be replayed from the raw signal
stream with the global loss scheduler before it can affect entries or sizing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PATH_AUDIT = ROOT / "analysis/reports/long_69k_parent_path_audit_20260831.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_context_oos_screen_20260831.json"
SYMBOLS = ("BTC", "ETH", "SOL")


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(frame.get("parent_net_return_bps", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
    winners, losers = values[values > 0.0], values[values < 0.0]
    return {"trade_count": int(len(values)), "net_return_bps": float(values.sum()) if len(values) else 0.0, "winner_bps": float(winners.sum()) if len(winners) else 0.0, "loser_bps": float(losers.sum()) if len(losers) else 0.0, "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None, "win_rate_pct": float(100 * len(winners) / len(values)) if len(values) else None}


def _split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ordered = frame.sort_values(["signal_time", "symbol", "signal_index"], kind="stable").reset_index(drop=True)
    n = len(ordered)
    return {"train": ordered.iloc[: int(n * .6)], "tune": ordered.iloc[int(n * .6): int(n * .8)], "lockbox": ordered.iloc[int(n * .8):], "full": ordered}


RULES = {
    "market_and_peer_positive": [("signal_return_24h_bps", "ge", 0.0), ("signal_relative_strength_24h_bps", "ge", 0.0)],
    "peer_positive_no_funding_crowding": [("signal_relative_strength_24h_bps", "ge", 0.0), ("signal_funding_z_48", "le", 1.0)],
    "flow_positive": [("signal_flow_z_48", "ge", 0.0)],
    "oi_positive": [("signal_oi_pct_6", "ge", 0.0)],
    "market_peer_flow": [("signal_return_24h_bps", "ge", 0.0), ("signal_relative_strength_24h_bps", "ge", 0.0), ("signal_flow_z_48", "ge", 0.0)],
}


def _apply(frame: pd.DataFrame, conditions: list[tuple[str, str, float]]) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, operator, threshold in conditions:
        value = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)
        mask &= value.ge(threshold) if operator == "ge" else value.le(threshold)
    return mask.fillna(False)


def run(*, save: Path = DEFAULT_REPORT) -> dict[str, Any]:
    if not PATH_AUDIT.exists():
        output = {"schema_version": "long_69k_parent_context_oos_screen_v1", "report": "LONG_69K_PARENT_CONTEXT_OOS_SCREEN", "status": "BLOCKED_MISSING_PATH_AUDIT"}
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        return output
    frame = pd.read_csv(PATH_AUDIT)
    frame["signal_time"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
    splits = _split(frame)
    results = []
    for name, conditions in RULES.items():
        selected = {split: part.loc[_apply(part, conditions)] for split, part in splits.items()}
        loo = {}
        for symbol in SYMBOLS:
            part = frame.loc[frame["symbol"].astype(str) != symbol]
            loo[f"leave_out_{symbol}"] = _summary(part.loc[_apply(part, conditions)])
        results.append({"rule": name, "conditions": conditions, "paired_subset": {split: _summary(part) for split, part in selected.items()}, "leave_one_symbol_out": loo, "selection": "none"})
    output = {
        "schema_version": "long_69k_parent_context_oos_screen_v1",
        "report": "LONG_69K_PARENT_CONTEXT_OOS_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"path_audit": str(PATH_AUDIT.relative_to(ROOT)).replace("\\", "/"), "row_count": int(len(frame))},
        "contract": {"context_boundary": "closed signal candle N only", "windows": {name: int(len(part)) for name, part in splits.items()}, "scheduler": "not applied; subset diagnostics cannot promote a filter"},
        "rules": results,
        "decision": {"status": "SCREEN_COMPLETE_NOT_A_CANDIDATE", "selected_rule": None, "reason": "Context gradients are measured OOS and leave-one-symbol-out; raw-stream scheduler replay is required before any entry/risk change."},
    }
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    output = run(save=Path(args.save))
    print(json.dumps({"status": output["decision"]["status"], "rules": [{"rule": item["rule"], "full": item["paired_subset"]["full"], "lockbox": item["paired_subset"]["lockbox"]} for item in output.get("rules", [])]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
