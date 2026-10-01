# -*- coding: utf-8 -*-
"""Five forced-flow alpha mines for SOL/BTC/ETH 1h.

This lab evaluates mechanism-first mines:

1. Large Seller Absorbed, Then Buyer Takes Control.
2. Large Buyer Exhaustion at Premium Richness.
3. Premium Panic Without Spot/Flow Followthrough.
4. BTC/ETH Shock, SOL Non-Confirmation Reversal.
5. Funding Carry Crowding + Microstructure Crack.

Research-only. No blueprint, strategy candidate, approved strategy, or live
configuration is produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 300
MIN_RECENT_TRADES = 30


@dataclass(frozen=True)
class MineSpec:
    name: str
    symbol: str
    side: str
    exit_bars: int
    trapped_actor: str
    observable_pressure: str
    release_trigger: str
    trade: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    out = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _join_funding(frame: pd.DataFrame, symbol: str, futures_dir: str | Path = "data/futures_context") -> pd.DataFrame:
    out = frame.copy()
    funding = _load(Path(futures_dir) / f"{symbol}USDT_funding.parquet")
    if funding.empty or "funding_rate" not in funding.columns:
        out["funding_rate"] = np.nan
        return out
    lhs = out.reset_index(names="timestamp").sort_values("timestamp")
    rhs = funding.reset_index(names="timestamp").sort_values("timestamp")[["timestamp", "funding_rate"]]
    joined = pd.merge_asof(lhs, rhs, on="timestamp", direction="backward")
    return joined.set_index("timestamp").reindex(out.index)


def _prep(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = _join_funding(frame, symbol)
    out["low20_prev"] = out["low"].rolling(20, min_periods=20).min().shift(1)
    out["high20_prev"] = out["high"].rolling(20, min_periods=20).max().shift(1)
    out["low50_prev"] = out["low"].rolling(50, min_periods=50).min().shift(1)
    out["high50_prev"] = out["high"].rolling(50, min_periods=50).max().shift(1)
    out["large_sell_p90_240"] = out["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_sell_p95_240"] = out["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    out["large_buy_p90_240"] = out["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_buy_p95_240"] = out["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    out["large_delta_3"] = out["large_delta_ratio_50k"].rolling(3, min_periods=3).sum()
    out["large_delta_flip_up"] = (out["large_delta_3"].shift(1) < -0.06) & (out["large_delta_ratio_50k"] > 0.005)
    out["large_delta_flip_down"] = (out["large_delta_3"].shift(1) > 0.06) & (out["large_delta_ratio_50k"] < -0.005)
    out["premium_z_slope_1"] = out["premium_z96"].diff()
    out["funding_cum_3"] = out["funding_rate"].rolling(3, min_periods=3).sum()
    out["funding_cum_9"] = out["funding_rate"].rolling(9, min_periods=6).sum()
    out["basket_impulse_z"] = (
        (out["basket_ret4"] - out["basket_ret4"].rolling(240, min_periods=120).mean())
        / out["basket_ret4"].rolling(240, min_periods=120).std().replace(0.0, np.nan)
    )
    out["relative_z_slope_1"] = out["relative_z96"].diff()
    return out


def build_mine_frames() -> dict[str, pd.DataFrame]:
    frames = build_frames()
    return {symbol: _prep(frames[symbol], symbol) for symbol in SYMBOLS}


def mine_specs(frames: dict[str, pd.DataFrame] | None = None) -> list[MineSpec]:
    specs: list[MineSpec] = []
    for symbol in SYMBOLS:
        specs.extend(
            [
                MineSpec(
                    "large_seller_absorbed_buyer_control",
                    symbol,
                    "LONG",
                    16,
                    "aggressive large sellers pressing local lows",
                    "50k sell pressure p90/p95 with local low sweep that fails to accept lower prices",
                    "same bar reclaim plus positive/neutralizing large-flow or delta",
                    "LONG because sellers spent force and buyers took control",
                    lambda f: (f["agg_large_sell_quote_50k"] > f["large_sell_p90_240"])
                    & (f["low"] < f["low20_prev"])
                    & (f["close"] > f["low20_prev"])
                    & (f["close_location"] >= 0.55)
                    & ((f["large_delta_ratio_50k"] > -0.015) | (f["delta_ratio"] > 0.02)),
                ),
                MineSpec(
                    "large_buyer_exhaustion_premium_rich",
                    symbol,
                    "SHORT",
                    16,
                    "aggressive long chasers in rich perp conditions",
                    "50k buy pressure p90/p95 with premium rich or rising",
                    "high sweep/rejection and weak close after buy pressure",
                    "SHORT because buyers spent force and failed to hold higher prices",
                    lambda f: (f["agg_large_buy_quote_50k"] > f["large_buy_p90_240"])
                    & (f["high"] > f["high20_prev"])
                    & (f["close"] < f["high20_prev"])
                    & (f["close_location"] <= 0.45)
                    & ((f["premium_z96"] > 0.75) | (f["premium_z_slope_1"] > 0.10))
                    & ((f["large_delta_ratio_50k"] < 0.025) | (f["delta_ratio"] < -0.01)),
                ),
                MineSpec(
                    "premium_panic_without_spot_flow_followthrough",
                    symbol,
                    "LONG",
                    16,
                    "perp shorts panic-pricing discount without real sell followthrough",
                    "premium_z96 < -2 while sell flow is not extreme and delta is not confirming panic",
                    "premium starts snapping back with constructive close",
                    "LONG because perp discount can normalize when spot/flow refuses downside",
                    lambda f: (f["premium_z96"] < -2.0)
                    & (f["premium_z_slope_1"] > 0.10)
                    & (f["delta_ratio"] > -0.10)
                    & (f["agg_large_sell_quote_50k"] <= f["large_sell_p95_240"])
                    & (f["close_location"] >= 0.50),
                ),
                MineSpec(
                    "funding_carry_crowding_micro_crack_long",
                    symbol,
                    "LONG",
                    16,
                    "shorts paying or crowded into negative funding",
                    "negative cumulative funding plus discounted premium",
                    "large-flow flip up or positive delta crack",
                    "LONG because short carry crowd can unwind when microstructure turns",
                    lambda f: (f["funding_cum_3"] < 0)
                    & (f["premium_z96"] < -0.75)
                    & (f["large_delta_flip_up"] | (f["delta_ratio"] > 0.04))
                    & (f["close_location"] >= 0.50),
                ),
                MineSpec(
                    "funding_carry_crowding_micro_crack_short",
                    symbol,
                    "SHORT",
                    16,
                    "longs paying or crowded into positive funding",
                    "positive cumulative funding plus rich premium",
                    "large-flow flip down or negative delta crack",
                    "SHORT because long carry crowd can unwind when microstructure turns",
                    lambda f: (f["funding_cum_3"] > 0)
                    & (f["premium_z96"] > 0.75)
                    & (f["large_delta_flip_down"] | (f["delta_ratio"] < -0.04))
                    & (f["close_location"] <= 0.50),
                ),
            ]
        )

    specs.extend(
        [
            MineSpec(
                "btc_eth_shock_sol_nonconfirmation_reversal_long",
                "SOL",
                "LONG",
                16,
                "SOL traders overreacting to BTC/ETH downside shock",
                "basket impulse negative while SOL residual underperforms excessively",
                "SOL flow/close stops confirming downside",
                "LONG mean reversion after SOL overshoots basket stress",
                lambda f: (f["basket_impulse_z"] < -1.25)
                & (f["relative_z96"] < -1.50)
                & (f["close_location"] >= 0.50)
                & ((f["large_delta_ratio_50k"] > -0.005) | (f["delta_ratio"] > 0.0)),
            ),
            MineSpec(
                "btc_eth_shock_sol_nonconfirmation_reversal_short",
                "SOL",
                "SHORT",
                16,
                "SOL traders overreacting to BTC/ETH upside shock",
                "basket impulse positive while SOL residual outperforms excessively",
                "SOL flow/close stops confirming upside",
                "SHORT mean reversion after SOL overshoots basket strength",
                lambda f: (f["basket_impulse_z"] > 1.25)
                & (f["relative_z96"] > 1.50)
                & (f["close_location"] <= 0.50)
                & ((f["large_delta_ratio_50k"] < 0.005) | (f["delta_ratio"] < 0.0)),
            ),
        ]
    )
    return specs


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


def _stats(pnl: pd.Series, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = pnl if start is None else pnl[pnl.index >= start]
    out = summarize_pnl(sub.to_numpy(dtype=float))
    if sub.empty:
        out.update({"return_pct_noncomp": None, "max_dd_pct_noncomp": None, "events_per_30d": 0.0})
        return out
    ret = sub / 10000.0
    equity = 1.0 + ret.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax()
    elapsed = max(1.0, (sub.index.max() - sub.index.min()) / pd.Timedelta(days=30))
    out["return_pct_noncomp"] = float(ret.sum() * 100.0)
    out["max_dd_pct_noncomp"] = float(dd.max() * 100.0)
    out["events_per_30d"] = float(len(sub) / elapsed)
    return out


def _controls(frame: pd.DataFrame, signal: pd.Series, spec: MineSpec, recent_start: pd.Timestamp, real_total: float | None) -> dict[str, Any]:
    shifted = {}
    for shift in (-8, -4, -2, -1, 1, 2, 4, 8):
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        shifted[str(shift)] = _stats(_pnl(frame, shifted_signal, spec.side, spec.exit_bars), recent_start)
    better_shifted = [
        key
        for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real_total is not None
        and value["total_pnl_bps"] >= real_total
    ]

    real_n = int((_pnl(frame, signal, spec.side, spec.exit_bars).index >= recent_start).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=spec.exit_bars + 1))]
    rng = np.random.default_rng(20260527)
    totals = []
    if real_n > 0 and len(eligible) > real_n:
        cfg = EventStudyConfig(horizon=spec.exit_bars, side=spec.side, cost_model="dynamic")
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            vals = pnl_for_events(frame, sampled, cfg)
            totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    randoms = pd.Series(totals).dropna()
    random_p90 = float(randoms.quantile(0.90)) if len(randoms) else None
    shifted_totals = [v["total_pnl_bps"] for v in shifted.values() if v.get("total_pnl_bps") is not None]
    shifted_p90 = float(pd.Series(shifted_totals).quantile(0.90)) if shifted_totals else None
    return {
        "status": "PASS" if not better_shifted and random_p90 is not None and real_total is not None and real_total > random_p90 else "FAIL",
        "better_shifted": better_shifted,
        "random_total_p90_bps": random_p90,
        "shifted_p90_total_bps": shifted_p90,
        "shifted": shifted,
    }


def _mfe_mae(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int = 8) -> dict[str, Any]:
    if len(events) == 0:
        return {"events": 0, "avg_mfe_bps": None, "avg_mae_bps": None, "mfe_mae_ratio": None}
    direction = 1.0 if side.upper() == "LONG" else -1.0
    rows = []
    for event in events:
        loc = frame.index.get_loc(event)
        if isinstance(loc, slice) or loc + horizon + 1 >= len(frame):
            continue
        entry = float(frame["open"].iloc[loc + 1])
        future = frame.iloc[loc + 1 : loc + horizon + 1]
        favorable = ((future["high"] - entry) / entry) * 10000.0 if direction > 0 else ((entry - future["low"]) / entry) * 10000.0
        adverse = ((entry - future["low"]) / entry) * 10000.0 if direction > 0 else ((future["high"] - entry) / entry) * 10000.0
        rows.append({"mfe": float(favorable.max()), "mae": float(adverse.max())})
    data = pd.DataFrame(rows)
    if data.empty:
        return {"events": 0, "avg_mfe_bps": None, "avg_mae_bps": None, "mfe_mae_ratio": None}
    avg_mfe = float(data["mfe"].mean())
    avg_mae = float(data["mae"].mean())
    return {
        "events": int(len(data)),
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mae > 0 else None,
    }


def _monthly(pnl: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl[pnl.index >= start]
    if sub.empty:
        return {}
    return {str(period): _stats(group) for period, group in sub.groupby(sub.index.to_period("M"))}


def _classify(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    mfe = row["mfe_mae_8h"]
    if (recent.get("trades") or 0) < MIN_RECENT_TRADES:
        failed.append("recent_trades")
    if recent.get("profit_factor") is None or recent["profit_factor"] < 1.20:
        failed.append("recent_pf")
    if recent.get("total_pnl_bps") is None or recent["total_pnl_bps"] <= 0:
        failed.append("recent_pnl")
    if holdout.get("total_pnl_bps") is None or holdout["total_pnl_bps"] <= 0:
        failed.append("holdout_pnl")
    if mfe.get("mfe_mae_ratio") is None or mfe["mfe_mae_ratio"] < 1.20:
        failed.append("mfe_mae")
    if row["controls"]["status"] != "PASS":
        failed.append("controls")
    if row["walk_forward_recent"]["status"] != "PASS":
        failed.append("walk_forward")
    if row["monte_carlo_recent"]["status"] != "PASS":
        failed.append("monte_carlo")
    if row["scenario_stress_recent"]["status"] != "PASS":
        failed.append("scenario_stress")
    if not failed:
        return "MINE_EDGE_RESEARCH_ONLY", []
    if recent.get("total_pnl_bps") is not None and recent["total_pnl_bps"] > 0:
        return "RESEARCH_MORE", failed
    return "KILL", failed


def evaluate_mine(frames: dict[str, pd.DataFrame], spec: MineSpec) -> dict[str, Any]:
    frame = frames[spec.symbol]
    signal = spec.fn(frame).fillna(False).astype(bool)
    pnl = _pnl(frame, signal, spec.side, spec.exit_bars)
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    recent_pnl = pnl[pnl.index >= recent_start]
    events = event_index(frame, signal, spec.exit_bars)
    motif_summary, motif_trades = run_motif_backtest(
        frame,
        signal,
        default_side=spec.side,
        config=MotifBacktestConfig(
            initial_capital=10_000.0,
            position_fraction=1.0,
            max_bars=spec.exit_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            stop_atr_mult=None,
            take_profit_atr_mult=None,
            allow_compounding=False,
        ),
    )
    recent_motif_trades = (
        motif_trades[pd.to_datetime(motif_trades["signal_time"]) >= recent_start]
        if not motif_trades.empty
        else motif_trades
    )
    recent_motif_summary = summarize_pnl(recent_motif_trades["pnl"].to_numpy(dtype=float)) if not recent_motif_trades.empty else summarize_pnl(np.array([]))
    if not recent_motif_trades.empty:
        recent_motif_summary["total_pnl_pct"] = float(recent_motif_trades["pnl"].sum() / 10_000.0 * 100.0)
    row: dict[str, Any] = {
        "symbol": spec.symbol,
        "name": spec.name,
        "side": spec.side,
        "exit_bars": spec.exit_bars,
        "definition": {
            "trapped_actor": spec.trapped_actor,
            "observable_pressure": spec.observable_pressure,
            "release_trigger": spec.release_trigger,
            "trade": spec.trade,
        },
        "signal_count_full": int(signal.sum()),
        "full": _stats(pnl),
        "recent_180d": _stats(pnl, recent_start),
        "recent_120d": _stats(pnl, holdout_start),
        "monthly_recent": _monthly(pnl, recent_start),
        "controls": _controls(frame, signal, spec, recent_start, _stats(pnl, recent_start).get("total_pnl_bps")),
        "mfe_mae_8h": _mfe_mae(frame, events[events >= recent_start], spec.side, horizon=8),
        "motif_backtest": {
            "full": motif_summary,
            "recent_180d": recent_motif_summary,
            "contract": "N signal -> N+1 open, fixed-time exit, no trailing, no partial, no strategy candidate",
        },
        "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
        "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
        "scenario_stress_recent": _scenario_stress(recent_pnl),
    }
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def build_report() -> dict[str, Any]:
    frames = build_mine_frames()
    results = [evaluate_mine(frames, spec) for spec in mine_specs(frames)]
    results.sort(
        key=lambda row: (
            row["decision"] != "MINE_EDGE_RESEARCH_ONLY",
            -(row["recent_180d"].get("total_pnl_bps") or -10**9),
        )
    )
    return {
        "schema_version": "forced_flow_mine_lab_v1",
        "report": "SOL_BTC_ETH_1H_FORCED_FLOW_MINE_LAB",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "results": results,
        "summary": {
            "passed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "MINE_EDGE_RESEARCH_ONLY"],
            "research_more": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "RESEARCH_MORE"],
            "killed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "KILL"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Forced-flow mine lab")
    parser.add_argument("--save", default="analysis/reports/forced_flow_mine_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['name']}: {row['decision']} "
            f"trades={recent['trades']} ret={recent['return_pct_noncomp']} "
            f"PF={recent['profit_factor']} controls={row['controls']['status']} "
            f"failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
