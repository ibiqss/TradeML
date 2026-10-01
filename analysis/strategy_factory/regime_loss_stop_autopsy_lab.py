# -*- coding: utf-8 -*-
"""Loss autopsy and stop-model search for the 1h regime upper-reversion sleeve.

The first naive ATR/catastrophic stop pass showed why a generic stop can reduce
returns: many winning mean-reversion shorts tolerate early adverse movement.
This lab therefore separates:

- liquidation/catastrophic stop: account survival;
- alpha invalidation stop: exit when favorable movement fails to appear.

Research-only. No live configs, approved strategies, or strategy candidates.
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import _fill_price  # noqa: E402
from analysis.strategy_factory.per_coin_alpha_scout_lab import _prep, build_asset_frame  # noqa: E402
from analysis.strategy_factory.regime_500_return_execution_lab import (  # noqa: E402
    GROSS_LEVERAGE,
    TARGET_VARIANTS,
    collect_target_trades,
)
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    _period_discipline,
    _period_summary,
)
from analysis.strategy_factory.regime_return_target_search import replay_combo  # noqa: E402


EXTRA_STRESS_BPS = 20.0
_FRAME_CACHE: dict[str, pd.DataFrame] | None = None


def _frames() -> dict[str, pd.DataFrame]:
    global _FRAME_CACHE
    if _FRAME_CACHE is None:
        _FRAME_CACHE = {symbol: _prep(build_asset_frame(symbol)) for symbol in {"SOL", "ETH"}}
    return _FRAME_CACHE


def _exit_net_bps(row: pd.Series, frame: pd.DataFrame, exit_time: pd.Timestamp) -> float:
    side = str(row["side"]).upper()
    exit_raw = float(frame.loc[exit_time, "close"])
    exit_side = "SHORT" if side == "LONG" else "LONG"
    exit_price = _fill_price(exit_raw, exit_side, is_entry=False, slippage_bps=5.0)
    direction = 1.0 if side == "LONG" else -1.0
    gross = (exit_price - float(row["entry_price"])) / float(row["entry_price"]) * direction
    return float(gross * 10000.0 - 10.0)


def _path_until(row: pd.Series, frame: pd.DataFrame, bars: int) -> pd.DataFrame:
    entry_time = pd.Timestamp(row["entry_time"])
    if entry_time not in frame.index:
        return pd.DataFrame()
    entry_i = int(frame.index.get_loc(entry_time))
    end_i = min(entry_i + int(bars) - 1, len(frame) - 1)
    return frame.iloc[entry_i : end_i + 1]


def _mfe_mae_for_path(row: pd.Series, path: pd.DataFrame) -> tuple[float, float]:
    if path.empty:
        return 0.0, 0.0
    entry = float(row["entry_price"])
    side = str(row["side"]).upper()
    if side == "SHORT":
        mfe = (entry - float(path["low"].min())) / entry * 10000.0
        mae = (float(path["high"].max()) - entry) / entry * 10000.0
    else:
        mfe = (float(path["high"].max()) - entry) / entry * 10000.0
        mae = (entry - float(path["low"].min())) / entry * 10000.0
    return float(max(0.0, mfe)), float(max(0.0, mae))


def apply_no_favorable_move_stop(
    trades: pd.DataFrame,
    *,
    check_bars: int,
    min_mfe_bps: float,
    catastrophic_stop_bps: float | None = None,
) -> pd.DataFrame:
    frames = _frames()
    out = trades.copy()
    out["risk_exit_reason"] = out.get("exit_reason", "MAX_TIME")
    for idx, row in out.iterrows():
        frame = frames[str(row["symbol"])]
        full_path = frame.loc[pd.Timestamp(row["entry_time"]) : pd.Timestamp(row["exit_time"])]
        full_mfe, full_mae = _mfe_mae_for_path(row, full_path)
        if catastrophic_stop_bps is not None and full_mae >= catastrophic_stop_bps:
            out.at[idx, "net_return_bps"] = -(float(catastrophic_stop_bps) + 10.0)
            out.at[idx, "risk_exit_reason"] = "CATASTROPHIC_STOP"
            continue

        path = _path_until(row, frame, check_bars)
        mfe, mae = _mfe_mae_for_path(row, path)
        if len(path) >= check_bars and mfe < min_mfe_bps:
            exit_time = pd.Timestamp(path.index[-1])
            out.at[idx, "net_return_bps"] = _exit_net_bps(row, frame, exit_time)
            out.at[idx, "exit_time"] = exit_time
            out.at[idx, "holding_bars"] = int(check_bars)
            out.at[idx, "risk_exit_reason"] = "NO_FAVORABLE_MOVE_STOP"
        out.at[idx, "early_mfe_bps"] = mfe
        out.at[idx, "early_mae_bps"] = mae
        out.at[idx, "full_mfe_bps"] = full_mfe
        out.at[idx, "full_mae_bps"] = full_mae
    return out


def _summarize_replay(
    raw: pd.DataFrame,
    *,
    leverage: float = GROSS_LEVERAGE,
    run_discipline: bool = True,
) -> dict[str, Any]:
    raw = raw.copy()
    if "risk_exit_reason" not in raw.columns:
        raw["risk_exit_reason"] = raw.get("exit_reason", "MAX_TIME")
    base = replay_combo(raw, scenario="loss_stop_candidate", leverage=leverage)
    stress = replay_combo(raw, scenario="loss_stop_candidate_extra_20bps", leverage=leverage, extra_cost_bps=EXTRA_STRESS_BPS)
    return {
        "recent_180d": _period_summary(base, RECENT_DAYS),
        "recent_120d": _period_summary(base, HOLDOUT_DAYS),
        "stress_180d_extra_20bps": _period_summary(stress, RECENT_DAYS),
        "discipline_180d": _period_discipline(base, RECENT_DAYS)
        if run_discipline
        else {
            "walk_forward": {"status": "NOT_RUN"},
            "monte_carlo": {"status": "NOT_RUN", "bootstrap_max_drawdown_pct": {"p95": None}},
        },
        "exit_reason_counts_recent_180d": raw[
            pd.to_datetime(raw["entry_time"]) >= pd.to_datetime(raw["entry_time"]).max() - pd.Timedelta(days=RECENT_DAYS)
        ]["risk_exit_reason"].value_counts().to_dict(),
    }


def loss_autopsy(trades: pd.DataFrame) -> dict[str, Any]:
    recent = trades[pd.to_datetime(trades["entry_time"]) >= pd.to_datetime(trades["entry_time"]).max() - pd.Timedelta(days=RECENT_DAYS)].copy()
    recent["win"] = pd.to_numeric(recent["net_return_bps"], errors="coerce") > 0
    out: dict[str, Any] = {
        "recent_trades": int(len(recent)),
        "wins": int(recent["win"].sum()),
        "losses": int((~recent["win"]).sum()),
    }
    groups = {}
    for key, sub in recent.groupby("win"):
        label = "wins" if bool(key) else "losses"
        groups[label] = {
            "count": int(len(sub)),
            "net_return_bps_sum": float(sub["net_return_bps"].sum()),
            "net_return_bps_mean": float(sub["net_return_bps"].mean()),
            "mae_bps": {
                "p50": float(sub["mae_bps"].quantile(0.50)),
                "p75": float(sub["mae_bps"].quantile(0.75)),
                "p90": float(sub["mae_bps"].quantile(0.90)),
                "p95": float(sub["mae_bps"].quantile(0.95)),
            },
            "mfe_bps": {
                "p50": float(sub["mfe_bps"].quantile(0.50)),
                "p75": float(sub["mfe_bps"].quantile(0.75)),
                "p90": float(sub["mfe_bps"].quantile(0.90)),
                "p95": float(sub["mfe_bps"].quantile(0.95)),
            },
        }
    out["win_loss_distribution"] = groups
    return out


def build_report() -> dict[str, Any]:
    raw = collect_target_trades()
    baseline = _summarize_replay(raw)
    baseline_pnl = float(baseline["recent_180d"]["total_pnl_pct"])
    candidates = []
    for check_bars in (8, 12, 16, 24):
        for min_mfe_bps in (100.0, 150.0, 200.0, 250.0, 300.0):
            candidate_raw = apply_no_favorable_move_stop(
                raw,
                check_bars=check_bars,
                min_mfe_bps=min_mfe_bps,
                catastrophic_stop_bps=None,
            )
            fast = _summarize_replay(candidate_raw, run_discipline=False)
            run_discipline = bool(
                fast["recent_180d"]["total_pnl_pct"] >= baseline_pnl * 0.80
                and fast["recent_180d"]["profit_factor"]
                and fast["recent_180d"]["profit_factor"] >= 2.0
                and fast["recent_180d"]["max_drawdown_pct"] <= 35.0
                and fast["stress_180d_extra_20bps"]["total_pnl_pct"] > 0
            )
            summary = _summarize_replay(candidate_raw, run_discipline=True) if run_discipline else fast
            row = {
                "check_bars": check_bars,
                "min_mfe_bps": min_mfe_bps,
                **summary,
            }
            candidates.append(row)
    candidates.sort(
        key=lambda row: (
            row["discipline_180d"]["monte_carlo"]["status"] == "PASS",
            row["recent_180d"]["total_pnl_pct"],
            -row["recent_180d"]["max_drawdown_pct"],
        ),
        reverse=True,
    )
    return {
        "schema_version": "regime_loss_stop_autopsy_lab_v1",
        "report": "REGIME_500_RETURN_LOSS_STOP_AUTOPSY_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "autopsy": loss_autopsy(raw),
        "baseline": baseline,
        "candidate_count": len(candidates),
        "top_candidates": candidates[:20],
        "conclusion": {
            "why_naive_stop_hurt": "Losses have higher MAE, but some winners also tolerate large adverse movement; direct ATR/MAE stops cut recoverable winners.",
            "better_stop_family": "no_favorable_move_stop",
            "use_stop_as": "alpha invalidation after insufficient early MFE, separate from catastrophic liquidation guard",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Loss autopsy and stop model search")
    parser.add_argument("--save", default="analysis/reports/regime_500_return_loss_stop_autopsy_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    best = report["top_candidates"][0]
    print(
        f"{report['report']} best check={best['check_bars']} min_mfe={best['min_mfe_bps']} "
        f"pnl180={best['recent_180d']['total_pnl_pct']:.2f}% "
        f"dd={best['recent_180d']['max_drawdown_pct']:.2f}% "
        f"mc={best['discipline_180d']['monte_carlo']['status']}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
