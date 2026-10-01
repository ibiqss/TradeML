# -*- coding: utf-8 -*-
"""Discover 1h price-action/context relationships without choosing a strategy.

The primary research question is:

    given only the current closed 1h candle and causal context, what does the
    future price path look like over several 1h horizons?

This module deliberately emits distributions, holdout comparisons and
permutation diagnostics.  It does not emit entries, candidates or live files.
The 5m timeframe is intentionally not part of this study.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.context_contracts import CONTEXT_CONTRACTS, get_context_contract
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


HORIZONS = (4, 8, 16, 24, 48)
# Each test block is evaluated using quantile edges fitted only on the
# preceding history.  This is a stability check, not a strategy optimizer.
WALK_FORWARD_WINDOWS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.00))
FEATURE_SPECS: tuple[dict[str, str], ...] = (
    {"id": "price_vs_ema200", "column": "price_vs_ema_200_pct", "group": "structure"},
    {"id": "ema50_slope", "column": "ema_50_slope_12_pct", "group": "structure"},
    {"id": "ema200_slope", "column": "ema_200_slope_12_pct", "group": "structure"},
    {"id": "range_position", "column": "range_position_20", "group": "structure"},
    {"id": "range_width_atr", "column": "range_width_atr_20", "group": "structure"},
    {"id": "sweep_low_reclaim", "column": "sweep_low_reclaim", "group": "liquidity"},
    {"id": "sweep_high_rejection", "column": "sweep_high_rejection", "group": "liquidity"},
    {"id": "atr_percentile", "column": "atr_pct_rank_200", "group": "volatility"},
    {"id": "volatility_change", "column": "volatility_change", "group": "volatility"},
    {"id": "impulse_signed_atr", "column": "impulse_signed_atr", "group": "candle"},
    {"id": "close_location_signed", "column": "close_location_signed", "group": "candle"},
    {"id": "body_to_range", "column": "body_to_range", "group": "candle"},
    {"id": "relative_volume", "column": "rvol_20", "group": "participation"},
    {"id": "volume_percentile", "column": "volume_percentile_96", "group": "participation"},
    {"id": "delta_flow", "column": "agg_delta_ratio", "group": "flow"},
    {"id": "funding_rate", "column": "funding_rate", "group": "positioning"},
    {"id": "oi_change", "column": "oi_change_sum_open_interest", "group": "positioning"},
    {"id": "basis", "column": "basis_pct", "group": "positioning"},
    {"id": "premium", "column": "premium_index_close", "group": "positioning"},
    {"id": "relative_strength", "column": "relative_strength_24", "group": "cross_asset"},
    {"id": "relative_strength_z", "column": "relative_strength_z_96", "group": "cross_asset"},
    {"id": "cross_sectional_rank_24", "column": "cross_sectional_rank_24", "group": "cross_asset"},
)


def feature_specs_for_family(family: str | None) -> tuple[dict[str, str], ...]:
    """Return only the features permitted by one mechanism contract."""

    if family is None or family == "all":
        return FEATURE_SPECS
    contract = get_context_contract(family)
    lookup = {spec["id"]: spec for spec in FEATURE_SPECS}
    missing = [feature_id for feature_id in contract.feature_ids if feature_id not in lookup]
    if missing:
        raise ValueError(f"context contract {family!r} references unknown features: {missing}")
    return tuple(lookup[feature_id] for feature_id in contract.feature_ids)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _rank_correlation(left: pd.Series, right: pd.Series) -> float | None:
    if len(left) < 3 or left.nunique() < 2 or right.nunique() < 2:
        return None
    return float(left.rank(method="average").corr(right.rank(method="average")))


def _future_path_labels(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    future_high = pd.concat([high.shift(-offset) for offset in range(1, horizon + 1)], axis=1).max(axis=1)
    future_low = pd.concat([low.shift(-offset) for offset in range(1, horizon + 1)], axis=1).min(axis=1)
    out = pd.DataFrame(index=frame.index)
    out["forward_return_bps"] = (close.shift(-horizon) / close - 1.0) * 10000.0
    out["mfe_long_bps"] = (future_high / close - 1.0) * 10000.0
    out["mae_long_bps"] = (future_low / close - 1.0) * 10000.0
    out["mfe_short_bps"] = (1.0 - future_low / close) * 10000.0
    out["mae_short_bps"] = (1.0 - future_high / close) * 10000.0
    out["direction"] = np.sign(out["forward_return_bps"])
    return out


def _summary(rows: pd.DataFrame, *, side: str) -> dict[str, Any]:
    if rows.empty:
        return {"events": 0}
    forward = rows["forward_return_bps"] * (1.0 if side == "LONG" else -1.0)
    mae = rows["mae_long_bps"] if side == "LONG" else rows["mae_short_bps"]
    mfe = rows["mfe_long_bps"] if side == "LONG" else rows["mfe_short_bps"]
    return {
        "events": int(len(rows)),
        "mean_directional_return_bps": float(forward.mean()),
        "median_directional_return_bps": float(forward.median()),
        "positive_direction_rate": float((forward > 0.0).mean()),
        "mean_mfe_bps": float(mfe.mean()),
        "mean_mae_bps": float(mae.mean()),
    }


def _bin_rows(rows: pd.DataFrame, *, side: str, edges: np.ndarray) -> list[dict[str, Any]]:
    if rows.empty:
        return []
    bins = np.digitize(rows["feature"].to_numpy(dtype=float), edges, right=True)
    output: list[dict[str, Any]] = []
    for bucket in range(len(edges) + 1):
        part = rows[bins == bucket]
        if part.empty:
            continue
        item = _summary(part, side=side)
        item["quantile_bucket"] = bucket + 1
        item["feature_min"] = float(part["feature"].min())
        item["feature_max"] = float(part["feature"].max())
        output.append(item)
    return output


def _walk_forward_effects(
    frame: pd.DataFrame,
    rows: pd.DataFrame,
    *,
    side: str,
) -> list[dict[str, Any]]:
    """Measure quantile separation on sequential unseen blocks.

    The state thresholds are learned from the history before each test block.
    Only compact summaries are emitted so this remains a diagnostic rather
    than another parameter search surface.
    """

    output: list[dict[str, Any]] = []
    for train_end_fraction, test_end_fraction in WALK_FORWARD_WINDOWS:
        train_end_position = min(len(frame.index) - 1, int(len(frame.index) * train_end_fraction))
        test_end_position = min(len(frame.index) - 1, int(len(frame.index) * test_end_fraction))
        train_end = frame.index[train_end_position]
        test_start = train_end
        test_end = frame.index[test_end_position]
        train = rows.loc[rows.index < train_end]
        test = rows.loc[(rows.index >= test_start) & (rows.index < test_end)]
        quantiles = train["feature"].quantile([0.20, 0.40, 0.60, 0.80]).to_numpy(dtype=float)
        edges = np.unique(quantiles)
        item: dict[str, Any] = {
            "train_end_fraction": train_end_fraction,
            "test_end_fraction": test_end_fraction,
            "train_events": int(len(train)),
            "test_events": int(len(test)),
        }
        if len(edges) < 4 or len(test) < 30:
            item["status"] = "INSUFFICIENT_EVENTS_OR_UNIQUE_VALUES"
            output.append(item)
            continue
        bins = _bin_rows(test, side=side, edges=edges)
        if len(bins) < 2:
            item["status"] = "INSUFFICIENT_TEST_BUCKETS"
            output.append(item)
            continue
        item["status"] = "OK"
        item["high_minus_low_directional_bps"] = float(
            bins[-1]["mean_directional_return_bps"] - bins[0]["mean_directional_return_bps"]
        )
        item["low_bucket_events"] = int(bins[0]["events"])
        item["high_bucket_events"] = int(bins[-1]["events"])
        output.append(item)
    return output


def _permutation_diagnostic(
    rows: pd.DataFrame,
    *,
    side: str,
    seed: int,
    permutations: int,
) -> dict[str, Any]:
    if len(rows) < 30:
        return {"status": "INSUFFICIENT_EVENTS", "events": int(len(rows))}
    feature = rows["feature"].reset_index(drop=True)
    direction = 1.0 if side == "LONG" else -1.0
    outcome = (rows["forward_return_bps"] * direction).reset_index(drop=True)
    if feature.nunique() < 2 or outcome.nunique() < 2:
        return {"status": "CONSTANT_FEATURE_OR_OUTCOME", "events": int(len(rows))}

    # Rank once.  Re-ranking with pandas inside every permutation made this
    # exploratory diagnostic needlessly expensive on multi-year 1h data.
    feature_rank = feature.rank(method="average").to_numpy(dtype=float)
    outcome_rank = outcome.rank(method="average").to_numpy(dtype=float)
    feature_centered = feature_rank - feature_rank.mean()
    outcome_centered = outcome_rank - outcome_rank.mean()
    denominator = float(np.sqrt(np.dot(feature_centered, feature_centered) * np.dot(outcome_centered, outcome_centered)))
    if denominator == 0.0:
        return {"status": "CONSTANT_FEATURE_OR_OUTCOME", "events": int(len(rows))}
    observed = float(np.dot(feature_centered, outcome_centered) / denominator)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(permutations):
        shuffled_centered = rng.permutation(outcome_rank) - outcome_rank.mean()
        correlation = float(np.dot(feature_centered, shuffled_centered) / denominator)
        values.append(abs(correlation))
    return {
        "status": "OK",
        "events": int(len(rows)),
        "observed_abs_rank_correlation": abs(float(observed)),
        "permutation_abs_correlation_p90": float(np.quantile(values, 0.90)) if values else None,
        "permutation_exceedance": float(np.mean(np.asarray(values) >= abs(float(observed)))) if values else None,
    }


def _feature_horizon_report(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    feature_spec: dict[str, str],
    horizon: int,
    symbol: str,
    permutations: int,
) -> dict[str, Any]:
    column = feature_spec["column"]
    feature = pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)), errors="coerce")
    rows = pd.DataFrame({"feature": feature, **labels}).replace([np.inf, -np.inf], np.nan).dropna(subset=["feature", "forward_return_bps"])
    if rows.empty:
        return {
            "symbol": symbol,
            "feature": feature_spec["id"],
            "column": column,
            "group": feature_spec["group"],
            "horizon_bars": horizon,
            "coverage": 0.0,
            "status": "NO_DATA",
        }
    split_time = frame.index[int(len(frame.index) * 0.70)]
    train = rows.loc[rows.index < split_time]
    holdout = rows.loc[rows.index >= split_time]
    quantiles = train["feature"].quantile([0.20, 0.40, 0.60, 0.80]).to_numpy(dtype=float)
    edges = np.unique(quantiles)
    if len(edges) < 2:
        return {
            "symbol": symbol,
            "feature": feature_spec["id"],
            "column": column,
            "group": feature_spec["group"],
            "horizon_bars": horizon,
            "coverage": float(feature.notna().mean()),
            "status": "INSUFFICIENT_UNIQUE_VALUES",
        }
    report: dict[str, Any] = {
        "symbol": symbol,
        "feature": feature_spec["id"],
        "column": column,
        "group": feature_spec["group"],
        "horizon_bars": horizon,
        "coverage": float(feature.notna().mean()),
        "train_events": int(len(train)),
        "holdout_events": int(len(holdout)),
        "train_quantile_edges": edges,
        "long": {
            "all": _summary(rows, side="LONG"),
            "train_bins": _bin_rows(train, side="LONG", edges=edges),
            "holdout_bins": _bin_rows(holdout, side="LONG", edges=edges),
            "walk_forward": _walk_forward_effects(frame, rows, side="LONG"),
            "train_permutation": _permutation_diagnostic(train, side="LONG", seed=20260822, permutations=permutations),
            "holdout_permutation": _permutation_diagnostic(holdout, side="LONG", seed=20260823, permutations=permutations),
        },
        "short": {
            "all": _summary(rows, side="SHORT"),
            "train_bins": _bin_rows(train, side="SHORT", edges=edges),
            "holdout_bins": _bin_rows(holdout, side="SHORT", edges=edges),
            "walk_forward": _walk_forward_effects(frame, rows, side="SHORT"),
            "train_permutation": _permutation_diagnostic(train, side="SHORT", seed=20260824, permutations=permutations),
            "holdout_permutation": _permutation_diagnostic(holdout, side="SHORT", seed=20260825, permutations=permutations),
        },
    }
    for side in ("long", "short"):
        bins = report[side]["holdout_bins"]
        if len(bins) >= 2:
            low, high = bins[0], bins[-1]
            report[side]["holdout_high_minus_low_directional_bps"] = float(
                high["mean_directional_return_bps"] - low["mean_directional_return_bps"]
            )
    return report


def _availability_report(
    frames: dict[str, pd.DataFrame],
    feature_specs: tuple[dict[str, str], ...] = FEATURE_SPECS,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        for spec in feature_specs:
            column = spec["column"]
            values = pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)), errors="coerce")
            output.append({
                "symbol": symbol,
                "feature": spec["id"],
                "column": column,
                "group": spec["group"],
                "rows": int(len(frame)),
                "start": frame.index.min(),
                "end": frame.index.max(),
                "non_null_rows": int(values.notna().sum()),
                "coverage": float(values.notna().mean()) if len(values) else 0.0,
            })
    return output


def run_discovery(
    *,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    permutations: int = 100,
    family: str | None = None,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
    raw_frames = build_cross_asset_frames(
        symbols,
        timeframe="1h",
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    frames, date_window = resolve_research_window(
        raw_frames,
        start=start,
        end=end,
        lookback_days=lookback_days,
    )
    feature_specs = feature_specs_for_family(family)
    context_contract = get_context_contract(family).to_dict() if family and family != "all" else None
    reports: list[dict[str, Any]] = []
    labels_by_symbol: dict[str, dict[int, pd.DataFrame]] = {}
    for symbol, frame in frames.items():
        labels_by_symbol[symbol] = {horizon: _future_path_labels(frame, horizon) for horizon in HORIZONS}
        for horizon in HORIZONS:
            for spec in feature_specs:
                reports.append(
                    _feature_horizon_report(
                        frame,
                        labels_by_symbol[symbol][horizon],
                        feature_spec=spec,
                        horizon=horizon,
                        symbol=symbol,
                        permutations=permutations,
                    )
                )

    pooled_reports: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        pooled_frame = pd.concat(
            [
                frame.assign(_symbol=symbol)
                for symbol, frame in frames.items()
            ],
            axis=0,
        ).sort_index()
        pooled_labels = pd.concat(
            [labels_by_symbol[symbol][horizon].assign(_symbol=symbol) for symbol in frames],
            axis=0,
        ).sort_index()
        for spec in feature_specs:
            pooled_reports.append(
                _feature_horizon_report(
                    pooled_frame,
                    pooled_labels,
                    feature_spec=spec,
                    horizon=horizon,
                    symbol="POOLED",
                    permutations=permutations,
                )
            )

    return {
        "schema_version": "one_hour_price_action_discovery_v1",
        "research_question": "causal_1h_state_to_forward_price_path_relationship",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "timeframe": "1h",
        "symbols": list(frames),
        "horizons_bars": list(HORIZONS),
        "family": family or "all",
        "context_contract": context_contract,
        "feature_specs": list(feature_specs),
        "search_policy": "mechanism_contract_state_distribution_first_no_entry_rule_no_optimizer",
        "date_window": date_window,
        "availability": _availability_report(frames, feature_specs),
        "symbol_feature_horizon_reports": reports,
        "pooled_feature_horizon_reports": pooled_reports,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--family", choices=["all", *sorted(CONTEXT_CONTRACTS)], default="all")
    parser.add_argument("--start", default=None, help="optional inclusive UTC-naive 1h start timestamp")
    parser.add_argument("--end", default=None, help="optional inclusive UTC-naive 1h end timestamp")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/one_hour_price_action_discovery_v1.json")
    args = parser.parse_args()
    report = run_discovery(
        symbols=tuple(str(item).upper() for item in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        permutations=args.permutations,
        family=None if args.family == "all" else args.family,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(target), "symbol_reports": len(report["symbol_feature_horizon_reports"]), "pooled_reports": len(report["pooled_feature_horizon_reports"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
