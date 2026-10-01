# -*- coding: utf-8 -*-
"""Compare LONG research candidates by return and loss-tail controls.

This is a read-only audit over already produced canonical JSON reports.  It
does not run a backtest and does not promote a candidate.  The goal is to keep
portfolio selection from hiding a large loser tail behind aggregate bps.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _metrics(result: dict[str, Any], label: str) -> dict[str, Any]:
    trades = list(result.get("trades", []))
    vals = np.asarray([float(t.get("net_return_bps", 0.0)) for t in trades], dtype=float)
    losses = np.sort(vals[vals < 0]); wins = vals[vals > 0]
    abs_loss = float(-losses.sum()) if len(losses) else 0.0
    per_symbol = {}
    for symbol, payload in result.get("per_symbol", {}).items():
        svals = np.asarray([float(t.get("net_return_bps", 0.0)) for t in payload.get("trades", [])], dtype=float)
        per_symbol[symbol] = {"trade_count": int(len(svals)), "net_return_bps": float(svals.sum()), "loss_bps": float(-svals[svals < 0].sum()) if len(svals) else 0.0, "max_loss_bps": float(svals.min()) if len(svals) else None}
    full = result.get("pooled", {}).get("full", {})
    recent = result.get("pooled", {}).get("recent_120d", {})
    hold = result.get("pooled", {}).get("holdout", {})
    stress = result.get("pooled", {}).get("stress", {})
    return {
        "label": label,
        "status": result.get("status"),
        "trade_count": int(len(vals)),
        "net_return_bps": float(vals.sum()),
        "pf": full.get("pf"),
        "max_dd_bps": full.get("max_dd_bps"),
        "recent_120d_bps": recent.get("net_return_bps"),
        "holdout_bps": hold.get("net_return_bps"),
        "stress_bps": stress.get("net_return_bps"),
        "loss_count": int(len(losses)),
        "loss_bps": abs_loss,
        "avg_loss_bps": float(losses.mean()) if len(losses) else None,
        "median_loss_bps": float(np.median(losses)) if len(losses) else None,
        "p05_loss_bps": float(np.percentile(losses, 5)) if len(losses) else None,
        "worst_loss_bps": float(losses[0]) if len(losses) else None,
        "bottom10_loss_bps": float(losses[:10].sum()) if len(losses) else 0.0,
        "bottom50_loss_bps": float(losses[:50].sum()) if len(losses) else 0.0,
        "bottom10_share_of_loss": float(-losses[:10].sum() / abs_loss) if abs_loss else None,
        "win_count": int(len(wins)),
        "avg_win_bps": float(wins.mean()) if len(wins) else None,
        "per_symbol": per_symbol,
        "max_symbol_loss_bps": max((v["loss_bps"] for v in per_symbol.values()), default=0.0),
        "wf": result.get("walk_forward"),
        "mc": result.get("monte_carlo"),
        "hard_failures": result.get("hard_failures", []),
    }


def _load_results() -> list[dict[str, Any]]:
    sources = [
        ("alpha_grid_rank1", ROOT / "analysis/reports/long_alpha_mechanism_grid_research_730d_20260828.json", 0),
        ("temporal_range90_mc100", ROOT / "analysis/reports/long_temporal_context_research_730d_20260828_mc100.json", 0),
        ("separator_range90_mc100", ROOT / "analysis/reports/long_temporal_separator_research_730d_20260828_mc100.json", 0),
        ("separator_range80_mc100", ROOT / "analysis/reports/long_temporal_separator_research_730d_20260828_range80_mc100.json", 2),
        ("separator_range80_r48_03_mc100", ROOT / "analysis/reports/long_temporal_separator_research_730d_20260828_mc100.json", 7),
        ("exit_hard900", ROOT / "analysis/reports/long_temporal_exit_research_730d_20260828.json", 4),
    ]
    out = []
    for label, path, idx in sources:
        if not path.exists(): continue
        data = json.loads(path.read_text(encoding="utf-8")); results = data.get("results", [])
        if idx < len(results): out.append(_metrics(results[idx], label))
    return out


def run() -> dict[str, Any]:
    rows = _load_results()
    # A transparent loss-aware ordering for inspection only.  It rewards net
    # and PF, and penalises max DD and the extreme loss tail; it is not a gate.
    for row in rows:
        dd = abs(float(row.get("max_dd_bps") or 0.0)); tail = abs(float(row.get("bottom10_loss_bps") or 0.0));
        row["loss_aware_score"] = float(row["net_return_bps"] + 250.0 * (float(row.get("pf") or 0.0) - 1.0) - 0.50 * dd - 0.10 * tail)
    rows.sort(key=lambda x: x["loss_aware_score"], reverse=True)
    return {"schema_version": "long_loss_control_audit_v1", "report": "LONG_LOSS_CONTROL_AUDIT", "read_only": True, "research_only": True, "candidates": rows}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--save", default="analysis/reports/long_loss_control_audit_730d_20260828.json"); a = p.parse_args(); report = run(); Path(a.save).parent.mkdir(parents=True, exist_ok=True); Path(a.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in report["candidates"]:
        print(f"{row['label']} net={row['net_return_bps']:.1f} pf={row['pf'] or 0:.3f} dd={row['max_dd_bps']:.1f} n={row['trade_count']} loss_count={row['loss_count']} avg_loss={row['avg_loss_bps']:.1f} p05_loss={row['p05_loss_bps']:.1f} worst={row['worst_loss_bps']:.1f} bottom10={row['bottom10_loss_bps']:.1f} bottom10_share={row['bottom10_share_of_loss']:.2%} recent={row['recent_120d_bps']:.1f} hold={row['holdout_bps']:.1f} score={row['loss_aware_score']:.1f}")
    print(f"Saved: {a.save}")


if __name__ == "__main__": main()
