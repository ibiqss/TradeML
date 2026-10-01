"""Validation-only correlation and overlap audit for the three frozen references.

The audit deliberately keeps the reference identities and their historical
trade ledgers unchanged.  It updates the market-data snapshot, builds a
deterministic hourly mark-to-market view of the fixed-notional reference
positions, and reports correlation/interval overlap as diagnostics.  It does
not select a strategy, refit a model, create a bundle, or alter shadow state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as governance

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = "three_reference_correlation_audit_20260916_v4"
CANDIDATE_VERSION = "three_reference_runtime_prepare_v1"
START = pd.Timestamp("2024-08-22T09:00:00Z")
TRAIN_END = pd.Timestamp("2026-01-15T09:00:00Z")
SYMBOLS = ("BTC", "ETH", "SOL")
IDS = (
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
)
LEDGER_PATHS = {
    IDS[0]: ROOT / "analysis/runs/three_reference_shadow_20260913_v5_0/artifacts/trades.parquet",
    IDS[1]: ROOT / "analysis/runs/three_reference_shadow_20260913_v5_1/artifacts/trades.parquet",
    IDS[2]: ROOT / "analysis/runs/three_reference_shadow_20260913_v5_2/artifacts/trades.parquet",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ref(path: Path, role: str | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"path": rel(path), "sha256": sha256(path)}
    if role:
        value["role"] = role
    return value


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    return path


def _ensure_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{symbol}: missing OHLC columns {missing}")
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if frame["timestamp"].isna().any() or frame["timestamp"].duplicated().any():
        raise ValueError(f"{symbol}: invalid or duplicate timestamps")
    frame = frame.sort_values("timestamp")
    if len(frame) > 1 and not frame["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"{symbol}: 1h continuity gap")
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["open", "high", "low", "close"]].isna().any().any() or not np.isfinite(frame[["open", "high", "low", "close"]].to_numpy()).all():
        raise ValueError(f"{symbol}: non-finite OHLC")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame["high"] < frame["low"]).any():
        raise ValueError(f"{symbol}: invalid OHLC values")
    return frame.set_index("timestamp")


def load_prices() -> tuple[dict[str, pd.DataFrame], pd.Timestamp, dict[str, Any]]:
    prices: dict[str, pd.DataFrame] = {}
    inventory: dict[str, Any] = {}
    for symbol in SYMBOLS:
        path = ROOT / "data/historical" / f"{symbol}USDT_1h.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = _ensure_frame(pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close"]), symbol)
        prices[symbol] = frame
        inventory[symbol] = {**ref(path, "data"), "rows": int(len(frame)), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}
    end = min(frame.index.max() for frame in prices.values())
    if end <= START:
        raise ValueError("updated 1h data does not reach the registered start")
    return prices, end, inventory


def load_trades(scope_end: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
    parts: list[pd.DataFrame] = []
    inventory: dict[str, Any] = {}
    for candidate in IDS:
        path = LEDGER_PATHS[candidate]
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path).copy()
        required = {"trade_id", "signal_time", "entry_time", "exit_time", "entry_price", "exit_price", "net_return_bps", "symbol", "side"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{candidate}: ledger missing {missing}")
        frame["candidate_id"] = candidate
        frame["candidate_version"] = CANDIDATE_VERSION
        for column in ("signal_time", "entry_time", "exit_time", "outcome_available_at"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
        for column in ("entry_price", "exit_price", "net_return_bps"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["symbol"] = frame["symbol"].astype(str).str.upper().str.replace("USDT", "", regex=False)
        frame["side"] = frame["side"].astype(str).str.upper()
        if frame[["signal_time", "entry_time", "exit_time", "entry_price", "exit_price", "net_return_bps"]].isna().any().any():
            raise ValueError(f"{candidate}: invalid ledger values")
        if frame["trade_id"].duplicated().any() or not frame["side"].isin(("LONG", "SHORT")).all() or not frame["symbol"].isin(SYMBOLS).all():
            raise ValueError(f"{candidate}: duplicate/invalid trade identity")
        if not (frame["signal_time"] <= frame["entry_time"]).all() or not (frame["entry_time"] < frame["exit_time"]).all():
            raise ValueError(f"{candidate}: invalid lifecycle chronology")
        frame = frame[(frame["signal_time"] >= START) & (frame["exit_time"] <= scope_end)].copy()
        if frame.empty:
            raise ValueError(f"{candidate}: no trades in audit scope")
        parts.append(frame)
        inventory[candidate] = {**ref(path, "context"), "rows": int(len(frame)), "start": frame["signal_time"].min().isoformat(), "end": frame["exit_time"].max().isoformat()}
    combined = pd.concat(parts, ignore_index=True).sort_values(["outcome_available_at", "candidate_id", "trade_id"], kind="mergesort").reset_index(drop=True)
    if combined["trade_id"].duplicated().any():
        raise ValueError("combined ledger contains duplicate trade ids")
    return combined, inventory


def _candidate_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(frame["net_return_bps"], errors="coerce").to_numpy(dtype=float) if not frame.empty else np.array([], dtype=float)
    if not len(values):
        return {"return_basis": "unlevered_fixed_notional_bps", "trade_count": 0, "net_bps": 0.0, "gross_winner_bps": 0.0, "gross_loser_bps": 0.0, "max_dd_bps": 0.0}
    ordered = frame.sort_values(["outcome_available_at", "trade_id"], kind="mergesort")
    grouped = ordered.groupby("outcome_available_at", sort=True)["net_return_bps"].sum()
    curve = np.concatenate(([0.0], grouped.to_numpy(dtype=float).cumsum()))
    return {
        "return_basis": "unlevered_fixed_notional_bps",
        "trade_count": int(len(values)),
        "net_bps": float(values.sum()),
        "gross_winner_bps": float(values[values > 0].sum()),
        "gross_loser_bps": float(values[values < 0].sum()),
        "max_dd_bps": float(np.max(np.maximum.accumulate(curve) - curve)),
    }


def _pairwise(frame: pd.DataFrame, method: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    columns = list(frame.columns)
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1:]:
            pair = frame[[left, right]].dropna()
            key = f"{left}__{right}"
            if len(pair) < 2 or pair[left].nunique() < 2 or pair[right].nunique() < 2:
                value: float | None = None
            else:
                # pandas delegates Spearman to scipy, which is intentionally
                # not a runtime dependency of this audit.  Ranking first is
                # the same tie-aware definition and keeps the run portable.
                left_values = pair[left].rank(method="average") if method == "spearman" else pair[left]
                right_values = pair[right].rank(method="average") if method == "spearman" else pair[right]
                value = float(left_values.corr(right_values, method="pearson"))
            result[key] = {"left": left, "right": right, "n_obs": int(len(pair)), "correlation": value}
    return result


def _interval_overlap(trades: pd.DataFrame, grid: pd.DatetimeIndex) -> tuple[dict[str, Any], dict[str, int]]:
    occupancy: dict[str, pd.Series] = {}
    for candidate in IDS:
        counts = pd.Series(0, index=grid, dtype="int64")
        for row in trades[trades["candidate_id"].eq(candidate)].itertuples(index=False):
            active = grid[(grid >= row.entry_time) & (grid < row.exit_time)]
            counts.loc[active] += 1
        occupancy[candidate] = counts
    pairwise: dict[str, Any] = {}
    for left_index, left in enumerate(IDS):
        for right in IDS[left_index + 1:]:
            left_active = occupancy[left] > 0
            right_active = occupancy[right] > 0
            intersection = left_active & right_active
            union = left_active | right_active
            intervals = trades[trades["candidate_id"].eq(left)]
            other = trades[trades["candidate_id"].eq(right)]
            intersecting_trades = 0
            same_symbol_intersections = 0
            for a in intervals.itertuples(index=False):
                for b in other.itertuples(index=False):
                    if max(a.entry_time, b.entry_time) < min(a.exit_time, b.exit_time):
                        intersecting_trades += 1
                        if a.symbol == b.symbol:
                            same_symbol_intersections += 1
            pairwise[f"{left}__{right}"] = {
                "left": left,
                "right": right,
                "overlap_hours": int(intersection.sum()),
                "union_hours": int(union.sum()),
                "jaccard_hours": float(intersection.sum() / union.sum()) if int(union.sum()) else 0.0,
                "intersecting_trade_pairs": int(intersecting_trades),
                "same_symbol_intersecting_trade_pairs": int(same_symbol_intersections),
            }
    peak = pd.concat(occupancy, axis=1).sum(axis=1)
    return {"pairwise": pairwise, "peak_concurrent_positions": int(peak.max()), "occupancy_hours": {candidate: int((series > 0).sum()) for candidate, series in occupancy.items()}}, {candidate: int(series.sum()) for candidate, series in occupancy.items()}


def run(output_dir: Path, registration_path: Path | None = None) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    prices, scope_end, price_inventory = load_prices()
    trades, ledger_inventory = load_trades(scope_end)
    grid = pd.date_range(START, scope_end, freq="h", tz="UTC")
    price_close = pd.DataFrame({symbol: prices[symbol]["close"].reindex(grid) for symbol in SYMBOLS})
    if price_close.isna().any().any():
        raise ValueError("updated price grid has missing marks")

    equity: dict[str, pd.Series] = {}
    for candidate in IDS:
        curve = pd.Series(0.0, index=grid)
        for row in trades[trades["candidate_id"].eq(candidate)].itertuples(index=False):
            direction = 1.0 if row.side == "LONG" else -1.0
            active = grid[(grid >= row.entry_time) & (grid < row.exit_time)]
            if len(active):
                curve.loc[active] += direction * (price_close.loc[active, row.symbol].to_numpy(dtype=float) / float(row.entry_price) - 1.0) * 10000.0
            after_exit = grid[grid >= row.exit_time]
            if len(after_exit):
                curve.loc[after_exit] += float(row.net_return_bps)
        equity[candidate] = curve
    equity_frame = pd.DataFrame(equity, index=grid)
    flow_frame = equity_frame.diff().fillna(0.0)
    mtm_frame = pd.concat([equity_frame.add_prefix("equity_bps__"), flow_frame.add_prefix("pnl_flow_bps__")], axis=1).reset_index(names="timestamp")

    asset_returns = price_close.pct_change() * 10000.0
    # Keep sparse outcome timestamps with NaNs for candidates that had no
    # trade.  ``pivot_table`` drops those rows by default, which would make a
    # pairwise event-time correlation appear to have zero observations.
    outcome = trades.groupby(["outcome_available_at", "candidate_id"])["net_return_bps"].sum().unstack("candidate_id").reindex(columns=IDS)
    overlap, _ = _interval_overlap(trades, grid)
    metrics_by_candidate: dict[str, Any] = {}
    for candidate in IDS:
        subset = trades[trades["candidate_id"].eq(candidate)]
        recent_start = max(START, scope_end - pd.Timedelta(days=120))
        metrics_by_candidate[candidate] = {
            "all": _candidate_metrics(subset),
            "train_diagnostic": _candidate_metrics(subset[subset["signal_time"] < TRAIN_END]),
            "evaluation": _candidate_metrics(subset[subset["signal_time"] >= TRAIN_END]),
            "holdout": _candidate_metrics(subset[subset["signal_time"] >= TRAIN_END]),
            "recent_120d": _candidate_metrics(subset[subset["signal_time"] >= recent_start]),
            "symbol_counts": subset.groupby("symbol").size().astype(int).to_dict(),
        }

    output_dir.mkdir(parents=True, exist_ok=False)
    mtm_path = output_dir / "strategy_mtm.parquet"
    mtm_frame.to_parquet(mtm_path, index=False)
    combined_path = output_dir / "combined_reference_trades.parquet"
    trades.to_parquet(combined_path, index=False)
    manifest = {
        "schema_version": "three_reference_correlation_audit_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "generated_at": utc_now(),
        "scope": {"start": START.isoformat(), "end": scope_end.isoformat(), "timeframe": "1h", "symbols": list(SYMBOLS), "historical_data_updated": True},
        "identity": {"candidate_ids": list(IDS), "candidate_version": CANDIDATE_VERSION, "unchanged_reference_contract": True},
        "method": {"asset_return_correlation": "Pearson and Spearman on updated 1h close returns", "strategy_correlation": "Pearson and Spearman on synchronized hourly fixed-notional MTM PnL flow", "outcome_correlation": "pairwise complete observations at outcome_available_at", "overlap": "hourly active-interval intersection and trade-pair intersection", "no_parameter_selection": True, "no_shadow_activation": True},
        "data": price_inventory,
        "source_ledgers": ledger_inventory,
        "limitations": ["Reference ledgers end before the updated tail; this is a frozen-definition correlation audit, not a fresh signal rerun.", "Fixed-notional bps are not wallet returns and do not constitute portfolio-risk PASS evidence.", "Sparse candidate event-time correlations are reported with n_obs and are not treated as stable estimates.", "Current remote shadow lifecycle rows are not merged into the immutable historical audit ledger."],
    }
    manifest_path = write_json(output_dir / "manifest.json", manifest)
    evidence = {
        "schema_version": "three_reference_correlation_audit_evidence_v1",
        "experiment_id": EXPERIMENT_ID,
        "candidate_id": IDS[0],
        "candidate_version": CANDIDATE_VERSION,
        "scope": manifest["scope"],
        "source_artifacts": {"manifest": ref(manifest_path, "context"), "combined_reference_trades": ref(combined_path, "data"), "strategy_mtm": ref(mtm_path, "data")},
        "candidate_metrics": metrics_by_candidate,
        "asset_return_correlation": {"pearson": asset_returns.corr(min_periods=24).round(6).to_dict(), "spearman": asset_returns.corr(method="spearman", min_periods=24).round(6).to_dict(), "rows": int(len(asset_returns.dropna(how="all")))},
        "strategy_mtm_correlation": {"pearson": _pairwise(flow_frame, "pearson"), "spearman": _pairwise(flow_frame, "spearman"), "equity_bps": {candidate: {"start": float(values.iloc[0]), "end": float(values.iloc[-1]), "min": float(values.min()), "max": float(values.max())} for candidate, values in equity_frame.items()}},
        "outcome_net_bps_correlation": {"pearson": _pairwise(outcome, "pearson"), "spearman": _pairwise(outcome, "spearman")},
        "interval_overlap": overlap,
        "decision": "RESEARCH_MORE",
        "observation_eligibility": "UNCHANGED",
        "portfolio_risk_status": "NON_COMPARABLE",
        "portfolio_risk_reason": "The fixed-notional source ledgers do not contain sized fills, cash funding events and a complete identity-bound position-mark timeline required by the governance portfolio_risk PASS contract.",
    }
    evidence_path = write_json(output_dir / "evidence.json", evidence)
    baseline = {
        "status": "DESCRIPTIVE_ONLY",
        "previous_launch_scope": "2024-08-22T09:00:00Z/2026-08-22T09:00:00Z",
        "updated_scope": manifest["scope"],
        "candidate_ids": list(IDS),
        "historical_trade_ledgers_unchanged": True,
        "correlation_was_not_validated_in_previous_launch_audit": True,
    }
    baseline_path = write_json(output_dir / "baseline_comparison.json", baseline)
    environment_path = write_json(output_dir / "environment.json", {"generated_at": utc_now(), "runner": ref(Path(__file__), "code"), "python": __import__("sys").version, "pandas": pd.__version__, "numpy": np.__version__, "updated_scope_end": scope_end.isoformat()})
    report_lines = [
        "# Three-reference correlation and overlap audit",
        "",
        "Decision: **RESEARCH_MORE** · shadow/runtime eligibility: **UNCHANGED** · portfolio-risk gate: **NON_COMPARABLE**.",
        "",
        f"Updated 1h data scope: **{START.isoformat()} → {scope_end.isoformat()}**. The three frozen historical ledgers were not edited or refit.",
        "",
        "## Reference metrics",
        "",
        "| Candidate | Trades | Net bps | Max DD bps | Recent 120d net bps |",
        "|---|---:|---:|---:|---:|",
    ]
    for candidate in IDS:
        item = metrics_by_candidate[candidate]
        report_lines.append(f"| {candidate} | {item['all']['trade_count']} | {item['all']['net_bps']:,.2f} | {item['all']['max_dd_bps']:,.2f} | {item['recent_120d']['net_bps']:,.2f} |")
    report_lines += ["", "## Asset return correlation (updated 1h close)", "", "```json", json.dumps(evidence["asset_return_correlation"], ensure_ascii=False, indent=2), "```", "", "## Strategy MTM flow correlation", "", "The hourly flow view preserves simultaneous active intervals and reports sample sizes; sparse event-time results are not promoted to stable estimates.", "", "```json", json.dumps(evidence["strategy_mtm_correlation"], ensure_ascii=False, indent=2), "```", "", "## Interval overlap", "", "```json", json.dumps(overlap, ensure_ascii=False, indent=2), "```", "", "## Interpretation", "", "The updated market data confirms the price-return relationship through the current closed 1h bar. Strategy correlation and interval overlap are descriptive controls only. No threshold, model, exit, risk sizing, candidate identity, shadow bundle, or live permission changed. The previous launch audit did not validate synchronous portfolio risk; this run remains `NON_COMPARABLE` for that governance gate because the source ledgers are fixed-notional reference outcomes rather than sized cash-flow/position-mark evidence.", ""]
    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    registration_ref = ref(registration_path) if registration_path else {"path": "", "sha256": ""}
    metrics = metrics_by_candidate[IDS[0]]
    checks = {name: {"status": "NOT_VALIDATED", "reason": "Correlation audit is descriptive and does not establish this gate."} for name in governance.CHECKS}
    checks["portfolio_risk"] = {"status": "NON_COMPARABLE", "reason": evidence["portfolio_risk_reason"]}
    report = {
        "schema_version": "research_report_v1",
        "experiment_id": EXPERIMENT_ID,
        "candidate_id": IDS[0],
        "candidate_version": CANDIDATE_VERSION,
        "registration": registration_ref,
        "started_at": manifest["generated_at"],
        "finished_at": utc_now(),
        "training_pnl_included_in_headline": False,
        "selected_trial_id": "correlation_overlap_diagnostic",
        "trials": [{"trial_id": "correlation_overlap_diagnostic", "status": "RESEARCH_MORE", "artifact": ref(evidence_path)}],
        "artifacts": {"ledger": ref(combined_path), "baseline_comparison": ref(baseline_path), "environment": ref(environment_path), "human_report": ref(report_path)},
        "metrics": {"train_diagnostic": metrics["train_diagnostic"], "evaluation": metrics["evaluation"], "holdout": metrics["holdout"], "recent_120d": metrics["recent_120d"]},
        "checks": checks,
        "ledger_dimensions": {"scenario_id": "UPDATED_DATA_CORRELATION_DIAGNOSTIC", "engine": "synchronized_hourly_reference_mtm_v1", "return_basis": "unlevered_fixed_notional_bps"},
        "conclusion": "Updated BTC/ETH/SOL market data was validated through the latest closed 1h bar and a deterministic three-reference overlap/correlation diagnostic was produced. The references, historical ledger identities and shadow runtime remain unchanged. Correlation is descriptive, sparse event-time estimates are qualified with n_obs, and governance portfolio risk remains NON_COMPARABLE because sized cash-flow and complete position-mark evidence is absent.",
    }
    report_path_json = write_json(output_dir / "research_report.json", report)
    return {"manifest": ref(manifest_path), "evidence": ref(evidence_path), "report": ref(report_path_json), "human_report": ref(report_path), "scope_end": scope_end.isoformat(), "candidate_metrics": metrics_by_candidate, "asset_return_correlation": evidence["asset_return_correlation"], "strategy_mtm_correlation": evidence["strategy_mtm_correlation"], "interval_overlap": overlap, "registration": registration_ref}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "analysis/reports" / EXPERIMENT_ID))
    parser.add_argument("--registration", default=None)
    args = parser.parse_args()
    registration_path = Path(args.registration).resolve() if args.registration else None
    result = run(Path(args.output_dir).resolve(), registration_path)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
