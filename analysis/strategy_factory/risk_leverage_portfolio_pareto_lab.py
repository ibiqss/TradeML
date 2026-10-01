# -*- coding: utf-8 -*-
"""Joint exit x risk x leverage optimization and five-surface portfolio replay.

Consumes only gate-passing candidate-specific exit ledgers. Risk is a wallet
fraction at the declared initial stop; leverage is solely a margin-capacity
ceiling. Positions are replayed chronologically with reserved margin, open-risk
caps, compounding, same-time exit-before-entry ordering, and minimum notional.

No full-sample maximum becomes executable. The lab publishes candidate and
portfolio Pareto/frontier points for later shadow selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.economic_optimization_lab import DEFAULT_PROFILE, _profile  # noqa: E402


VERSION = "risk_leverage_portfolio_pareto_lab_v2"
PROFIT_REPORT = ROOT / "analysis/reports/five_strategy_profit_harvest_20260904.json"
PROFIT_LEDGER = ROOT / "analysis/reports/five_strategy_profit_harvest_trade_ledger_20260904.csv"
PROFIT_POLICY_SEARCH_REPORT = ROOT / "analysis/reports/five_strategy_profit_portfolio_policy_search_20260904.json"
GUARD_PROFILE = ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_profit_guard_reference_v1.json"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_risk_leverage_portfolio_pareto_20260903.json"
DEFAULT_CANDIDATE_CSV = ROOT / "analysis/reports/five_strategy_candidate_risk_leverage_matrix_20260903.csv"
DEFAULT_PORTFOLIO_CSV = ROOT / "analysis/reports/five_strategy_portfolio_overlap_matrix_20260903.csv"
DEFAULT_PORTFOLIO_LEDGER = ROOT / "analysis/reports/five_strategy_portfolio_selected_trade_ledger_20260903.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_risk_leverage_portfolio_pareto_20260903.md"
DEFAULT_INCUBATION_PROFILE = ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_pareto_incubation_reference_v1.json"
INITIAL_EQUITY_USD = 100.0
MIN_NOTIONAL_USD = 5.0
LIQUIDATION_DISTANCE_UTILIZATION = 0.85
PORTFOLIO_RISK_CAPS_PCT = (5.0, 10.0, 15.0, 20.0)
CANDIDATE_PRIORITY = {
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": 10,
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER": 20,
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD": 30,
    "SHORT_70K_TARGETED_CAUSAL_RANKER": 40,
    "LONG_FROZEN_CORE_69K": 90,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    report = json.loads(PROFIT_REPORT.read_text(encoding="utf-8"))
    portfolio_policy_report = json.loads(PROFIT_POLICY_SEARCH_REPORT.read_text(encoding="utf-8"))
    if portfolio_policy_report.get("decision") != "PORTFOLIO_PROFIT_POLICY_PASS":
        raise ValueError("portfolio profit policy search has not passed")
    portfolio_policies = portfolio_policy_report["portfolio_selected_policies"]
    guard_profile = json.loads(GUARD_PROFILE.read_text(encoding="utf-8"))
    ledger = pd.read_csv(PROFIT_LEDGER)
    selected_frames = []
    for candidate_id, item in report["candidates"].items():
        policy = str(portfolio_policies.get(candidate_id, "control"))
        sample = ledger[(ledger["candidate_id"] == candidate_id) & (ledger["policy"] == policy)].copy()
        if sample.empty:
            raise ValueError(f"selected profit policy missing from ledger: {candidate_id} {policy}")
        guard = guard_profile["candidate_exit_engines"][candidate_id]
        sample["hypothesis"] = guard + "+" + policy
        selected_frames.append(sample)
    ledger = pd.concat(selected_frames, ignore_index=True)
    ledger["entry_time"] = pd.to_datetime(ledger["entry_time"], utc=True)
    ledger["exit_time"] = pd.to_datetime(ledger["exit_time"], utc=True)
    ledger["initial_stop_distance_bps"] = pd.to_numeric(ledger["initial_stop_distance_bps"], errors="coerce")
    ledger["net_return_bps"] = pd.to_numeric(ledger["net_return_bps"], errors="coerce")
    return report, portfolio_policy_report, ledger


def _settle(open_positions: list[dict[str, Any]], until: pd.Timestamp, equity: float, closed: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    remaining: list[dict[str, Any]] = []
    due = sorted((item for item in open_positions if item["exit_time"] <= until), key=lambda item: (item["exit_time"], item["candidate_id"], item["symbol"]))
    for item in due:
        equity += float(item["pnl_usd"])
        item["equity_after_usd"] = float(equity)
        closed.append(item)
    due_ids = {id(item) for item in due}
    for item in open_positions:
        if id(item) not in due_ids:
            remaining.append(item)
    return remaining, max(0.0, float(equity))


def _prepare_events(trades: pd.DataFrame) -> list[tuple[pd.Timestamp, list[dict[str, Any]]]]:
    """Sort and materialize entry events once for repeated Pareto replays."""
    ordered = trades.copy().sort_values(
        ["entry_time", "priority", "candidate_id", "symbol"], kind="stable"
    )
    return [
        (pd.Timestamp(entry_time), group.to_dict("records"))
        for entry_time, group in ordered.groupby("entry_time", sort=True)
    ]


def _replay(
    trades: pd.DataFrame,
    *,
    risk_pct: float,
    leverage: float,
    wallet_utilization: float,
    cost_buffer_pct: float,
    global_open_risk_cap_pct: float,
    symbol_lock: bool,
    position_lock_scope: str | None = None,
    prepared_events: list[tuple[pd.Timestamp, list[dict[str, Any]]]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    lock_scope = position_lock_scope or ("symbol" if symbol_lock else "none")
    if lock_scope not in {"none", "symbol", "sleeve_symbol"}:
        raise ValueError(f"unknown position lock scope: {lock_scope}")

    def lock_key(row: Mapping[str, Any]) -> object:
        if lock_scope == "symbol":
            return str(row["symbol"])
        if lock_scope == "sleeve_symbol":
            return (str(row["candidate_id"]), str(row["symbol"]))
        return object()

    events = prepared_events if prepared_events is not None else _prepare_events(trades)
    equity = INITIAL_EQUITY_USD
    peak = equity
    max_dd_pct = 0.0
    max_equity_at_risk_dd_pct = 0.0
    max_margin_pct = 0.0
    max_open_risk_pct = 0.0
    open_positions: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    scaled_entries = 0
    risk_breaches = 0
    for timestamp, group_records in events:
        open_positions, equity = _settle(open_positions, timestamp, equity, closed)
        peak = max(peak, equity)
        max_dd_pct = max(max_dd_pct, (peak - equity) / peak * 100.0 if peak > 0 else 100.0)
        open_risk_before_entries = sum(float(item["planned_risk_usd"]) for item in open_positions)
        equity_at_risk = max(0.0, equity - open_risk_before_entries)
        max_equity_at_risk_dd_pct = max(
            max_equity_at_risk_dd_pct,
            (peak - equity_at_risk) / peak * 100.0 if peak > 0 else 100.0,
        )
        if equity <= 0:
            for row in group_records:
                skipped.append({**row, "skip_reason": "RUIN"})
            continue

        candidates: list[dict[str, Any]] = []
        occupied_keys = {lock_key(item) for item in open_positions} if lock_scope != "none" else set()
        for row in group_records:
            symbol = str(row["symbol"])
            candidate_lock_key = lock_key(row)
            if lock_scope != "none" and candidate_lock_key in occupied_keys:
                reason = "SYMBOL_POSITION_LOCK" if lock_scope == "symbol" else "SLEEVE_SYMBOL_POSITION_LOCK"
                skipped.append({**row, "skip_reason": reason})
                continue
            stop_fraction = float(row["initial_stop_distance_bps"]) / 10000.0
            if stop_fraction * float(leverage) >= LIQUIDATION_DISTANCE_UTILIZATION:
                skipped.append({**row, "skip_reason": "STOP_BEYOND_LEVERAGE_LIQUIDATION_BUFFER"})
                continue
            risk_distance = stop_fraction + float(cost_buffer_pct)
            if not np.isfinite(risk_distance) or risk_distance <= 0:
                skipped.append({**row, "skip_reason": "INVALID_STOP"})
                continue
            requested_risk = equity * float(risk_pct)
            requested_notional = requested_risk / risk_distance
            candidates.append({**row, "risk_distance": risk_distance, "requested_risk_usd": requested_risk, "requested_notional_usd": requested_notional})
            if lock_scope != "none":
                occupied_keys.add(candidate_lock_key)
        if not candidates:
            continue

        open_margin = sum(float(item["margin_usd"]) for item in open_positions)
        open_risk = sum(float(item["planned_risk_usd"]) for item in open_positions)
        available_margin = max(0.0, equity * float(wallet_utilization) - open_margin)
        available_risk = max(0.0, equity * float(global_open_risk_cap_pct) - open_risk)
        requested_margin = sum(float(item["requested_notional_usd"]) / float(leverage) for item in candidates)
        requested_risk = sum(float(item["requested_risk_usd"]) for item in candidates)
        margin_scale = min(1.0, available_margin / requested_margin) if requested_margin > 0 else 0.0
        risk_scale = min(1.0, available_risk / requested_risk) if requested_risk > 0 else 0.0
        scale = min(margin_scale, risk_scale)
        for row in candidates:
            notional = float(row["requested_notional_usd"]) * scale
            if notional < MIN_NOTIONAL_USD:
                skipped.append({**row, "skip_reason": "MIN_NOTIONAL"})
                continue
            planned_risk = float(row["requested_risk_usd"]) * scale
            margin = notional / float(leverage)
            pnl = notional * float(row["net_return_bps"]) / 10000.0
            if scale < 1.0 - 1e-9:
                scaled_entries += 1
            if pnl < -planned_risk - 1e-9:
                risk_breaches += 1
            open_positions.append(
                {
                    **row,
                    "risk_pct": float(risk_pct) * 100.0,
                    "leverage": float(leverage),
                    "global_open_risk_cap_pct": float(global_open_risk_cap_pct) * 100.0,
                    "entry_equity_usd": float(equity),
                    "scale": float(scale),
                    "notional_usd": float(notional),
                    "margin_usd": float(margin),
                    "planned_risk_usd": float(planned_risk),
                    "pnl_usd": float(pnl),
                    "skip_reason": None,
                }
            )
        total_margin = sum(float(item["margin_usd"]) for item in open_positions)
        total_risk = sum(float(item["planned_risk_usd"]) for item in open_positions)
        max_margin_pct = max(max_margin_pct, 100.0 * total_margin / equity if equity > 0 else 100.0)
        max_open_risk_pct = max(max_open_risk_pct, 100.0 * total_risk / equity if equity > 0 else 100.0)
        equity_at_risk = max(0.0, equity - total_risk)
        max_equity_at_risk_dd_pct = max(
            max_equity_at_risk_dd_pct,
            (peak - equity_at_risk) / peak * 100.0 if peak > 0 else 100.0,
        )

    open_positions, equity = _settle(open_positions, pd.Timestamp.max.tz_localize("UTC"), equity, closed)
    peak = max(peak, equity)
    max_dd_pct = max(max_dd_pct, (peak - equity) / peak * 100.0 if peak > 0 else 100.0)
    closed_frame = pd.DataFrame(closed)
    if not closed_frame.empty:
        sequence = pd.concat([pd.Series([INITIAL_EQUITY_USD]), closed_frame["equity_after_usd"].astype(float)], ignore_index=True)
        peaks = sequence.cummax()
        max_dd_pct = max(max_dd_pct, float(((peaks - sequence) / peaks.replace(0.0, np.nan)).max() * 100.0))
    return_pct = (equity / INITIAL_EQUITY_USD - 1.0) * 100.0
    by_candidate = {}
    if not closed_frame.empty:
        for candidate_id, sample in closed_frame.groupby("candidate_id", sort=True):
            by_candidate[str(candidate_id)] = {"trades": int(len(sample)), "pnl_usd": float(sample["pnl_usd"].sum())}
    skipped_by_reason: dict[str, int] = {}
    skipped_by_candidate: dict[str, int] = {}
    for item in skipped:
        reason = str(item.get("skip_reason") or "UNKNOWN")
        candidate_id = str(item.get("candidate_id") or "UNKNOWN")
        skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1
        skipped_by_candidate[candidate_id] = skipped_by_candidate.get(candidate_id, 0) + 1
    summary = {
        "risk_pct": float(risk_pct) * 100.0,
        "leverage": float(leverage),
        "global_open_risk_cap_pct": float(global_open_risk_cap_pct) * 100.0,
        "initial_equity_usd": INITIAL_EQUITY_USD,
        "final_equity_usd": float(equity),
        "return_pct": float(return_pct),
        "max_closed_equity_dd_pct": float(max_dd_pct),
        "max_equity_at_risk_dd_pct": float(max(max_dd_pct, max_equity_at_risk_dd_pct)),
        "max_margin_used_pct": float(max_margin_pct),
        "max_open_declared_risk_pct": float(max_open_risk_pct),
        "accepted_trades": int(len(closed_frame)),
        "skipped_trades": int(len(skipped)),
        "scaled_entries": int(scaled_entries),
        "risk_budget_breaches": int(risk_breaches),
        "candidate_coverage_count": int(len(by_candidate)),
        "symbol_lock_skips": int(skipped_by_reason.get("SYMBOL_POSITION_LOCK", 0)),
        "sleeve_symbol_lock_skips": int(skipped_by_reason.get("SLEEVE_SYMBOL_POSITION_LOCK", 0)),
        "position_lock_scope": lock_scope,
        "liquidation_buffer_skips": int(skipped_by_reason.get("STOP_BEYOND_LEVERAGE_LIQUIDATION_BUFFER", 0)),
        "ruin": bool(equity <= 0),
        "by_candidate": by_candidate,
        "skipped_by_reason": skipped_by_reason,
        "skipped_by_candidate": skipped_by_candidate,
    }
    return summary, closed_frame


def _frontiers(
    frame: pd.DataFrame,
    *,
    group_columns: list[str],
    required_candidate_coverage: int | None = None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_columns, sort=True):
        key_values = (keys,) if not isinstance(keys, tuple) else keys
        prefix = dict(zip(group_columns, key_values))
        for dd_limit in (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0):
            eligible_mask = (
                (group["train_max_equity_at_risk_dd_pct"] <= dd_limit)
                & (group["holdout_max_equity_at_risk_dd_pct"] <= dd_limit)
                & (group["max_equity_at_risk_dd_pct"] <= dd_limit)
                & (~group["train_ruin"])
                & (~group["holdout_ruin"])
                & (group["holdout_return_pct"] > 0.0)
                & (group["liquidation_buffer_skips"] == 0)
                & (group["train_liquidation_buffer_skips"] == 0)
                & (group["holdout_liquidation_buffer_skips"] == 0)
            )
            if required_candidate_coverage is not None:
                eligible_mask &= (
                    (group["candidate_coverage_count"] == required_candidate_coverage)
                    & (group["train_candidate_coverage_count"] == required_candidate_coverage)
                    & (group["holdout_candidate_coverage_count"] == required_candidate_coverage)
                )
            eligible = group[eligible_mask]
            if eligible.empty:
                output.append({**prefix, "dd_limit_pct": dd_limit, "status": "NONE"})
                continue
            max_equity = float(eligible["train_final_equity_usd"].max())
            near = eligible[eligible["train_final_equity_usd"] >= max_equity * 0.995]
            selected = near.sort_values(
                ["leverage", "risk_pct", "train_max_equity_at_risk_dd_pct"],
                ascending=[True, True, True],
            ).iloc[0]
            output.append({**prefix, "dd_limit_pct": dd_limit, "status": "FOUND", **selected.to_dict()})
    return output


def _reference_exit_choices(candidate_matrix: pd.DataFrame) -> dict[str, str]:
    # A fixed 1% risk / 10x capacity reference lets exit families compete on
    # stop-normalized compound economics before the portfolio risk grid.
    reference = candidate_matrix[(candidate_matrix["risk_pct"] == 1.0) & (candidate_matrix["leverage"] == 10.0)]
    choices: dict[str, str] = {}
    for candidate_id, group in reference.groupby("candidate_id", sort=True):
        eligible = group[
            (~group["train_ruin"])
            & (~group["holdout_ruin"])
            & (group["holdout_return_pct"] > 0.0)
            & (group["train_skipped_trades"] == 0)
        ]
        if eligible.empty:
            eligible = group[(~group["train_ruin"]) & (~group["holdout_ruin"])]
        row = eligible.sort_values(
            ["train_final_equity_usd", "train_max_equity_at_risk_dd_pct"], ascending=[False, True]
        ).iloc[0]
        choices[str(candidate_id)] = str(row["hypothesis"])
    return choices


def _time_split(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = trades.sort_values(["entry_time", "candidate_id", "symbol"], kind="stable")
    if ordered.empty:
        return ordered.copy(), ordered.copy()
    start = pd.Timestamp(ordered["entry_time"].min())
    # Split membership must not move when an exit policy extends a trade. The
    # research contract therefore derives both ends from signal/entry time.
    end = pd.Timestamp(ordered["entry_time"].max())
    cutoff = start + (end - start) * 0.70
    return ordered[ordered["entry_time"] < cutoff].copy(), ordered[ordered["entry_time"] >= cutoff].copy()


def _window_fields(prefix: str, summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_{key}": value
        for key, value in summary.items()
        if key not in {"by_candidate", "skipped_by_reason", "skipped_by_candidate"}
    }


def _block_bootstrap_closed_equity(
    closed: pd.DataFrame,
    *,
    iterations: int = 5000,
    block_days: int = 7,
    seed: int = 20260903,
) -> dict[str, Any]:
    """Moving-block bootstrap of realized daily wallet returns.

    This is deliberately secondary to chronological overlap replay: it keeps
    clustered daily outcomes but cannot recreate intraday margin competition.
    """
    if closed.empty:
        return {"status": "MISSING", "iterations": 0}
    ordered = closed.sort_values(["exit_time", "candidate_id", "symbol"], kind="stable").copy()
    ordered["exit_day"] = pd.to_datetime(ordered["exit_time"], utc=True).dt.floor("D")
    daily_equity = ordered.groupby("exit_day", sort=True)["equity_after_usd"].last()
    full_days = pd.date_range(daily_equity.index.min(), daily_equity.index.max(), freq="D", tz="UTC")
    equity = daily_equity.reindex(full_days).ffill().fillna(INITIAL_EQUITY_USD)
    previous = equity.shift(1).fillna(INITIAL_EQUITY_USD)
    returns = (equity / previous - 1.0).to_numpy(dtype=float)
    count = len(returns)
    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(count / block_days))
    starts = rng.integers(0, count, size=(iterations, blocks_needed))
    offsets = np.arange(block_days)
    indices = (starts[:, :, None] + offsets[None, None, :]) % count
    sampled = returns[indices.reshape(iterations, -1)[:, :count]]
    curves = INITIAL_EQUITY_USD * np.cumprod(1.0 + sampled, axis=1)
    peaks = np.maximum.accumulate(np.concatenate([np.full((iterations, 1), INITIAL_EQUITY_USD), curves], axis=1), axis=1)
    padded = np.concatenate([np.full((iterations, 1), INITIAL_EQUITY_USD), curves], axis=1)
    drawdowns = np.max((peaks - padded) / np.where(peaks == 0.0, np.nan, peaks), axis=1) * 100.0
    terminal = curves[:, -1]
    return {
        "status": "DIAGNOSTIC_PASS" if float(np.quantile(terminal, 0.05)) > INITIAL_EQUITY_USD else "RESEARCH_MORE",
        "iterations": int(iterations),
        "block_days": int(block_days),
        "daily_observations": int(count),
        "terminal_equity_p05_usd": float(np.quantile(terminal, 0.05)),
        "terminal_equity_p50_usd": float(np.quantile(terminal, 0.50)),
        "terminal_equity_p95_usd": float(np.quantile(terminal, 0.95)),
        "max_dd_p50_pct": float(np.quantile(drawdowns, 0.50)),
        "max_dd_p95_pct": float(np.quantile(drawdowns, 0.95)),
        "loss_probability_pct": float(100.0 * np.mean(terminal < INITIAL_EQUITY_USD)),
        "limitation": "realized daily closed-equity blocks; does not replay intraday margin competition or open-position MAE",
    }


def run(profile_path: Path = DEFAULT_PROFILE) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    profile = _profile(profile_path)
    profit_report, portfolio_policy_report, ledger = _load_inputs()
    ledger["priority"] = ledger["candidate_id"].map(CANDIDATE_PRIORITY).fillna(999).astype(int)
    risk_grid = [float(value) for value in profile["risk_budget_grid_pct"]]
    leverage_grid = [float(value) for value in profile["leverage_grid"]]
    wallet_utilization = float(profile["wallet_utilization"])
    cost_buffer_pct = 0.004

    candidate_rows: list[dict[str, Any]] = []
    for (candidate_id, hypothesis), trades in ledger.groupby(["candidate_id", "hypothesis"], sort=True):
        prepared_events = _prepare_events(trades)
        train_trades, holdout_trades = _time_split(trades)
        train_events = _prepare_events(train_trades)
        holdout_events = _prepare_events(holdout_trades)
        for risk_pct in risk_grid:
            candidate_cap = min(0.15, risk_pct * 3.0)
            for leverage in leverage_grid:
                summary, _ = _replay(
                    trades,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=candidate_cap,
                    symbol_lock=False,
                    prepared_events=prepared_events,
                )
                train_summary, _ = _replay(
                    train_trades,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=candidate_cap,
                    symbol_lock=False,
                    prepared_events=train_events,
                )
                holdout_summary, _ = _replay(
                    holdout_trades,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=candidate_cap,
                    symbol_lock=False,
                    prepared_events=holdout_events,
                )
                candidate_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "hypothesis": hypothesis,
                        **summary,
                        **_window_fields("train", train_summary),
                        **_window_fields("holdout", holdout_summary),
                    }
                )
    candidate_matrix = pd.DataFrame(candidate_rows)
    candidate_frontiers = _frontiers(candidate_matrix, group_columns=["candidate_id"])
    exit_choices = _reference_exit_choices(candidate_matrix)

    portfolio_source = pd.concat(
        [
            ledger[(ledger["candidate_id"] == candidate_id) & (ledger["hypothesis"] == hypothesis)]
            for candidate_id, hypothesis in exit_choices.items()
        ],
        ignore_index=True,
    )
    selected_exit_trade_rows_before_exact_dedup = int(len(portfolio_source))
    # De-duplicate only within one strategy lifecycle.  Different strategies
    # are independent sleeves and may intentionally act on the same symbol,
    # side and timestamp.
    portfolio_source = portfolio_source.sort_values(["entry_time", "symbol", "side", "priority"], kind="stable")
    portfolio_source = portfolio_source.drop_duplicates(
        ["candidate_id", "entry_time", "symbol", "side"], keep="first"
    ).reset_index(drop=True)
    exact_duplicate_rows_removed = selected_exit_trade_rows_before_exact_dedup - int(len(portfolio_source))
    portfolio_rows: list[dict[str, Any]] = []
    portfolio_ledgers: dict[tuple[float, float, float], pd.DataFrame] = {}
    portfolio_events = _prepare_events(portfolio_source)
    portfolio_train, portfolio_holdout = _time_split(portfolio_source)
    portfolio_train_events = _prepare_events(portfolio_train)
    portfolio_holdout_events = _prepare_events(portfolio_holdout)
    for risk_pct in risk_grid:
        for leverage in leverage_grid:
            for cap_pct in PORTFOLIO_RISK_CAPS_PCT:
                summary, closed = _replay(
                    portfolio_source,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=cap_pct / 100.0,
                    symbol_lock=True,
                    position_lock_scope="sleeve_symbol",
                    prepared_events=portfolio_events,
                )
                train_summary, _ = _replay(
                    portfolio_train,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=cap_pct / 100.0,
                    symbol_lock=True,
                    position_lock_scope="sleeve_symbol",
                    prepared_events=portfolio_train_events,
                )
                holdout_summary, _ = _replay(
                    portfolio_holdout,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    wallet_utilization=wallet_utilization,
                    cost_buffer_pct=cost_buffer_pct,
                    global_open_risk_cap_pct=cap_pct / 100.0,
                    symbol_lock=True,
                    position_lock_scope="sleeve_symbol",
                    prepared_events=portfolio_holdout_events,
                )
                portfolio_rows.append(
                    {
                        **summary,
                        **_window_fields("train", train_summary),
                        **_window_fields("holdout", holdout_summary),
                    }
                )
                portfolio_ledgers[(risk_pct * 100.0, leverage, cap_pct)] = closed
    portfolio_matrix = pd.DataFrame(portfolio_rows)
    portfolio_frontiers = _frontiers(
        portfolio_matrix.assign(portfolio="FIVE_SURFACE"),
        group_columns=["portfolio"],
        required_candidate_coverage=5,
    )
    balanced = next((row for row in portfolio_frontiers if row["dd_limit_pct"] == 25.0 and row["status"] == "FOUND"), None)
    selected_ledger = pd.DataFrame()
    if balanced is not None:
        key = (float(balanced["risk_pct"]), float(balanced["leverage"]), float(balanced["global_open_risk_cap_pct"]))
        selected_ledger = portfolio_ledgers[key]
    portfolio_bootstrap = _block_bootstrap_closed_equity(selected_ledger) if not selected_ledger.empty else {"status": "MISSING"}

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "FIVE_STRATEGY_RISK_LEVERAGE_PORTFOLIO_PARETO",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "inputs": {
            "profit_report": str(PROFIT_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "profit_report_sha256": _sha256(PROFIT_REPORT),
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
            "profit_policy_search_report": str(PROFIT_POLICY_SEARCH_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "profit_policy_search_report_sha256": _sha256(PROFIT_POLICY_SEARCH_REPORT),
            "guard_profile": str(GUARD_PROFILE.relative_to(ROOT)).replace("\\", "/"),
            "guard_profile_sha256": _sha256(GUARD_PROFILE),
        },
        "contract": {
            "initial_equity_usd": INITIAL_EQUITY_USD,
            "risk_grid_pct": [100.0 * value for value in risk_grid],
            "leverage_grid": leverage_grid,
            "wallet_utilization_pct": 100.0 * wallet_utilization,
            "cost_buffer_pct": 100.0 * cost_buffer_pct,
            "minimum_notional_usd": MIN_NOTIONAL_USD,
            "liquidation_distance_utilization": LIQUIDATION_DISTANCE_UTILIZATION,
            "risk": "wallet fraction at stop including cost buffer",
            "leverage": "margin capacity only",
            "portfolio_position_lock_scope": "sleeve_symbol",
            "cross_sleeve_same_symbol_concurrency": True,
            "exact_duplicate_priority": "only duplicate rows inside the same candidate+symbol lifecycle are removed",
            "selection": "train70 selects; holdout30 must remain positive; DD uses conservative closed-equity-minus-open-risk reserve; 25% row is not live approval",
        },
        "exit_choices_for_portfolio_reference": exit_choices,
        "candidate_matrix_rows": len(candidate_matrix),
        "candidate_frontiers": candidate_frontiers,
        "portfolio_matrix_rows": len(portfolio_matrix),
        "overlap_source": {
            "selected_exit_trade_rows_before_exact_dedup": selected_exit_trade_rows_before_exact_dedup,
            "exact_duplicate_rows_removed": exact_duplicate_rows_removed,
            "rows_after_exact_dedup_before_position_lock": int(len(portfolio_source)),
        },
        "portfolio_frontiers": portfolio_frontiers,
        "balanced_25pct_dd_reference": balanced,
        "balanced_reference_block_bootstrap": portfolio_bootstrap,
        "decision": (
            "PARETO_READY_FOR_SHADOW_PROFILE_REVIEW"
            if balanced is not None and portfolio_policy_report.get("decision") == "PORTFOLIO_PROFIT_POLICY_PASS"
            else "PARETO_DIAGNOSTIC_ONLY_PROFIT_EXIT_UNRESOLVED"
        ),
        "artifacts": {},
    }
    lines = [
        "# Five-strategy risk/leverage + portfolio Pareto",
        "",
        f"Decision: **{report['decision']}**",
        "",
        "Risk ve kaldıraç önceden seçilmedi. Beş adayın risk-overlay varyantları ortak bileşik/margin replay'inde karşılaştırıldı.",
        "Kâr politikası sleeve toplamına göre değil, train/holdout portföy fırsat maliyetine göre seçildi; risk guard'lar değişmedi.",
        "",
        "## Portfolio için 1% risk-normalize exit seçimleri",
        "",
    ]
    for candidate_id, hypothesis in exit_choices.items():
        lines.append(f"- `{candidate_id}` → `{hypothesis}`")
    if balanced is not None:
        lines.extend(
            [
                "",
                "## 25% DD incubation reference",
                "",
                f"- Risk/trade: **{balanced['risk_pct']:.2f}%**",
                f"- Leverage capacity: **{balanced['leverage']:.0f}x**",
                f"- Global open-risk cap: **{balanced['global_open_risk_cap_pct']:.1f}%**",
                f"- $100 → **${balanced['final_equity_usd']:,.2f}**",
                f"- Full max conservative at-risk DD: **{balanced['max_equity_at_risk_dd_pct']:.2f}%**",
                f"- Train max conservative at-risk DD: **{balanced['train_max_equity_at_risk_dd_pct']:.2f}%**",
                f"- Holdout $100 → **${balanced['holdout_final_equity_usd']:,.2f}**",
                f"- Accepted/skipped: **{int(balanced['accepted_trades'])}/{int(balanced['skipped_trades'])}**",
                f"- Block-bootstrap p05 terminal: **${portfolio_bootstrap['terminal_equity_p05_usd']:,.2f}**",
                f"- Block-bootstrap DD p95: **{portfolio_bootstrap['max_dd_p95_pct']:.2f}%**",
                f"- Exact duplicates removed: **{exact_duplicate_rows_removed}**",
                f"- Sleeve+symbol lifecycle skips: **{int(balanced['sleeve_symbol_lock_skips'])}**",
            ]
        )
    lines.extend(["", "Bu referans shadow öncesi holdout/Monte Carlo ve open-equity path audit'i gerektirir; live onayı değildir.", ""])
    return report, candidate_matrix, portfolio_matrix, selected_ledger, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--candidate-csv", default=str(DEFAULT_CANDIDATE_CSV))
    parser.add_argument("--portfolio-csv", default=str(DEFAULT_PORTFOLIO_CSV))
    parser.add_argument("--portfolio-ledger", default=str(DEFAULT_PORTFOLIO_LEDGER))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    parser.add_argument("--incubation-profile", default=str(DEFAULT_INCUBATION_PROFILE))
    args = parser.parse_args()
    report, candidate, portfolio, selected_ledger, markdown = run(Path(args.profile).resolve())
    paths = {
        "json": Path(args.save).resolve(),
        "candidate_csv": Path(args.candidate_csv).resolve(),
        "portfolio_csv": Path(args.portfolio_csv).resolve(),
        "portfolio_ledger": Path(args.portfolio_ledger).resolve(),
        "markdown": Path(args.markdown).resolve(),
        "incubation_profile": Path(args.incubation_profile).resolve(),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    candidate.to_csv(paths["candidate_csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    portfolio.to_csv(paths["portfolio_csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    selected_ledger.to_csv(paths["portfolio_ledger"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    balanced = report.get("balanced_25pct_dd_reference")
    incubation = {
        "schema_version": "five_strategy_pareto_incubation_reference_v1",
        "profile_id": "five_strategy_pareto_incubation_reference_v1",
        "generated_at": report["generated_at"],
        "status": (
            "RESEARCH_REFERENCE_NOT_SHADOW_OR_LIVE_APPROVAL"
            if report["decision"] == "PARETO_READY_FOR_SHADOW_PROFILE_REVIEW"
            else "RESEARCH_MORE_PROFIT_EXIT_UNRESOLVED"
        ),
        "research_only": True,
        "live_execution": False,
        "source_report": str(paths["json"].relative_to(ROOT)).replace("\\", "/"),
        "source_report_hash": report["report_hash"],
        "selection_contract": "train70 selection; holdout30 positive; conservative equity-at-risk DD <= 25%; full sample cannot promote",
        "candidate_exit_engines": report["exit_choices_for_portfolio_reference"],
        "portfolio": None
        if balanced is None
        else {
            "risk_per_trade_pct": balanced["risk_pct"],
            "leverage_capacity": balanced["leverage"],
            "global_open_risk_cap_pct": balanced["global_open_risk_cap_pct"],
            "wallet_utilization_pct": report["contract"]["wallet_utilization_pct"],
            "minimum_notional_usd": report["contract"]["minimum_notional_usd"],
            "position_lock_scope": "sleeve_symbol",
            "cross_sleeve_same_symbol_concurrency": True,
            "exact_duplicate_priority": report["contract"]["exact_duplicate_priority"],
            "execution_cost_model": "taker entry + taker exit, 20 bps round-trip plus historical funding; maker remains diagnostic",
        },
    }
    paths["incubation_profile"].write_text(json.dumps(incubation, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "candidate_rows": len(candidate), "portfolio_rows": len(portfolio), "balanced": report["balanced_25pct_dd_reference"]}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
