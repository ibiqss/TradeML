# -*- coding: utf-8 -*-
"""Research-only deep loss-separator search for the frozen 50k LONG family.

The scanner starts with the exact rank-1 signal family, joins only fields that
are known on the closed signal candle, and searches single/two-feature pockets
that are net negative on the executed trade set.  Shortlisted pockets are
replayed from masks with the canonical next-open/48-bar contract so removing a
signal cannot silently expose an overlapping trade.  This module never writes
candidate, approved, active, or shadow files.

This is a screen, not a validation gate.  A shortlisted rule must still pass
the full validation suite (holdout, stress, random, Monte Carlo, and
walk-forward) before it can be considered for observation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
    _summary,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    SYMBOLS,
    _feature_arrays,
    _profile,
)
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    _non_overlapping_signal_indices,
    replay_events,
)


VERSION = "long_50k_loss_separator_deep_search_v1"
CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_separator_deep_search_730d_20260828.json"

# These are all signal/entry context columns produced by the autopsy.  Future
# path columns are intentionally absent.
FEATURES = (
    "signal_range",
    "signal_ret24",
    "signal_close_ema",
    "signal_slope",
    "signal_flow",
    "signal_flow_z",
    "signal_rvol",
    "signal_peer",
    "signal_relative",
    "signal_oi6",
    "signal_oi24",
    "signal_funding_z",
    "signal_shock",
    "signal_atr_rank",
    "signal_compression",
    "signal_loc",
    "signal_upper",
    "signal_lower",
    "signal_body",
    "signal_return6",
    "signal_return12",
)


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _condition_mask(frame: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    values = pd.to_numeric(frame[spec["feature"]], errors="coerce")
    if spec["operator"] == "ge":
        return values >= float(spec["threshold"])
    if spec["operator"] == "le":
        return values <= float(spec["threshold"])
    raise ValueError(f"unsupported operator: {spec['operator']}")


def _row_condition_mask(group: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    values = pd.to_numeric(group[spec["feature"]], errors="coerce")
    if spec["operator"] == "ge":
        return values >= float(spec["threshold"])
    return values <= float(spec["threshold"])


def _condition_summary(group: pd.DataFrame, selected: pd.Series) -> dict[str, Any]:
    selected = selected.fillna(False).astype(bool)
    pocket = group.loc[selected]
    returns = pd.to_numeric(pocket["net_return_bps"], errors="coerce").dropna()
    losses = returns[returns < 0]
    winners = returns[returns > 0]
    return {
        "selected_count": int(len(returns)),
        "selected_net_bps": float(returns.sum()) if len(returns) else 0.0,
        "selected_loss_bps": float(-losses.sum()) if len(losses) else 0.0,
        "selected_winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "selected_loss_count": int(len(losses)),
        "selected_winner_count": int(len(winners)),
        "deep_loss_count": int((returns <= -300.0).sum()),
    }


def _candidate_key(scope: str, mode: str, conditions: list[dict[str, Any]]) -> str:
    normalized = [
        {
            "feature": item["feature"],
            "operator": item["operator"],
            "threshold": round(float(item["threshold"]), 12),
        }
        for item in conditions
    ]
    return canonical_hash({"scope": scope, "mode": mode, "conditions": normalized})


def _make_single_and_pair_candidates(data: pd.DataFrame, max_candidates: int) -> list[dict[str, Any]]:
    """Discover negative causal pockets on executed rows for screening.

    Quantiles are used only to make a deterministic, low-dimensional search.
    Selection is not a quality claim: exact replay and later chronological
    validation are required.
    """

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    groups = [("ALL", data)] + [(str(symbol), data[data["symbol"] == symbol]) for symbol in SYMBOLS]
    quantiles = (0.10, 0.20, 0.30, 0.70, 0.80, 0.90)

    for scope, group in groups:
        if len(group) < 25:
            continue
        # Work with contiguous numpy arrays inside the pair loop.  Calling
        # ``DataFrame.loc`` tens of thousands of times makes discovery
        # needlessly slow without changing the statistics.
        net_values = pd.to_numeric(group["net_return_bps"], errors="coerce").to_numpy(dtype=float)

        def fast_summary(selected_mask: pd.Series | np.ndarray) -> dict[str, Any]:
            mask = np.asarray(selected_mask, dtype=bool)
            values = net_values[mask]
            values = values[np.isfinite(values)]
            losses = values[values < 0]
            winners = values[values > 0]
            return {
                "selected_count": int(len(values)),
                "selected_net_bps": float(values.sum()) if len(values) else 0.0,
                "selected_loss_bps": float(-losses.sum()) if len(losses) else 0.0,
                "selected_winner_bps": float(winners.sum()) if len(winners) else 0.0,
                "selected_loss_count": int(len(losses)),
                "selected_winner_count": int(len(winners)),
                "deep_loss_count": int((values <= -300.0).sum()),
            }

        # ``all_conditions`` is needed for pair discovery.  A useful pair can
        # be negative even when each leg is positive in isolation (the
        # OI24+location pocket is exactly that case), so pairing only negative
        # singletons would miss the mechanism we are looking for.
        all_conditions: list[tuple[dict[str, Any], pd.Series, dict[str, Any]]] = []
        single: list[tuple[dict[str, Any], pd.Series, dict[str, Any]]] = []
        for feature in FEATURES:
            values = pd.to_numeric(group[feature], errors="coerce")
            clean = values.dropna()
            if len(clean) < 20 or clean.nunique() < 4:
                continue
            for quantile in quantiles:
                threshold = float(clean.quantile(quantile))
                for operator in ("le", "ge"):
                    condition = {"feature": feature, "operator": operator, "threshold": threshold, "quantile": quantile}
                    selected = _row_condition_mask(group, condition)
                    summary = fast_summary(selected)
                    if summary["selected_count"] < 8 or summary["selected_count"] > len(group) - 5:
                        continue
                    all_conditions.append((condition, selected, summary))
                    if summary["selected_net_bps"] >= 0.0:
                        continue
                    single.append((condition, selected, summary))

        # Keep enough negative pockets to form pair hypotheses, but avoid a
        # combinatorial explosion of near-duplicate quantile conditions.
        single.sort(key=lambda item: (-item[2]["selected_net_bps"], -item[2]["selected_loss_bps"]))
        single = single[:80]
        # The pair search is bounded but deliberately retains both profitable
        # and losing legs.  Prefer tail-risk-heavy pockets while preserving a
        # representative set of each feature/direction.
        all_conditions.sort(
            key=lambda item: (
                -float(item[2]["selected_loss_bps"]),
                -float(item[2]["deep_loss_count"]),
                float(item[2]["selected_count"]),
            )
        )
        all_conditions = all_conditions[:140]
        for condition, selected, summary in single:
            item = {
                "scope": scope,
                "mode": "single",
                "conditions": [condition],
                "diagnostic": summary,
                "row_level_delta_bps": -summary["selected_net_bps"],
                "loss_saved_bps": summary["selected_loss_bps"],
                "winner_cost_bps": summary["selected_winner_bps"],
            }
            key = _candidate_key(scope, "single", [condition])
            if key not in seen:
                seen.add(key)
                item["candidate_key"] = key
                candidates.append(item)

        # Pair intersections and unions preserve interpretable context gates:
        # e.g. OI expansion + late range location, or one of two separate
        # negative pockets.  Use only distinct features.
        for left_index in range(len(all_conditions)):
            left, left_mask, _ = all_conditions[left_index]
            for right_index in range(left_index + 1, len(all_conditions)):
                right, right_mask, _ = all_conditions[right_index]
                if left["feature"] == right["feature"]:
                    continue
                for mode, selected in (("and", left_mask & right_mask), ("or", left_mask | right_mask)):
                    summary = fast_summary(selected)
                    if summary["selected_count"] < 8 or summary["selected_count"] > len(group) - 5:
                        continue
                    if summary["selected_net_bps"] >= 0.0:
                        continue
                    conditions = [left, right]
                    key = _candidate_key(scope, mode, conditions)
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append({
                        "scope": scope,
                        "mode": mode,
                        "conditions": conditions,
                        "diagnostic": summary,
                        "row_level_delta_bps": -summary["selected_net_bps"],
                        "loss_saved_bps": summary["selected_loss_bps"],
                        "winner_cost_bps": summary["selected_winner_bps"],
                        "candidate_key": key,
                    })

    # A loss pocket is useful only when it is not simply paying for more
    # winners.  Rank by row-level improvement first, then by loss/winner ratio.
    for item in candidates:
        cost = float(item["winner_cost_bps"])
        saved = float(item["loss_saved_bps"])
        item["loss_saved_to_winner_cost"] = saved / cost if cost > 0 else None
    candidates.sort(
        key=lambda item: (
            float(item["row_level_delta_bps"]),
            float(item["loss_saved_to_winner_cost"] or 0.0),
            float(item["loss_saved_bps"]),
        ),
        reverse=True,
    )
    return candidates[: max(1, int(max_candidates))]


def _array_condition(arrays: dict[str, np.ndarray], spec: dict[str, Any]) -> np.ndarray:
    # Autopsy names are intentionally mapped to the feature-array names here.
    key = spec["feature"].removeprefix("signal_")
    if key == "return6":
        key = "return6"
    if key == "return12":
        key = "return12"
    if key == "ret24":
        key = "ret24"
    values = arrays.get(key)
    if values is None:
        raise KeyError(f"feature {spec['feature']} not available in replay arrays ({key})")
    finite = np.isfinite(values)
    if spec["operator"] == "ge":
        return finite & (values >= float(spec["threshold"]))
    return finite & (values <= float(spec["threshold"]))


def _replay_candidate(
    frames: dict[str, pd.DataFrame],
    base_masks: dict[str, np.ndarray],
    candidate: dict[str, Any],
    arrays: dict[str, dict[str, np.ndarray]],
    *,
    scenario: str,
) -> list[dict[str, Any]]:
    masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    scope = candidate["scope"]
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        condition_masks = [_array_condition(arrays[symbol], item) for item in candidate["conditions"]]
        excluded = condition_masks[0]
        if candidate["mode"] == "and":
            for item in condition_masks[1:]:
                excluded &= item
        elif candidate["mode"] == "or":
            for item in condition_masks[1:]:
                excluded |= item
        masks[symbol] &= ~excluded

    profile = _profile(4)
    exit_spec = ExitSpec("fixed_48", HORIZON_BARS)
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = _non_overlapping_signal_indices(
            frame,
            np.flatnonzero(masks[symbol]).tolist(),
            horizon_bars=HORIZON_BARS + 4,
        )
        rows.extend(
            replay_events(
                frame,
                eligible,
                side="LONG",
                profile=profile,
                exit_spec=exit_spec,
                latency_bars=4,
                scenario=scenario,
                stress_bps_override=30.0 if scenario == "stress" else None,
                timeframe="1h",
            )
        )
    rows.sort(key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", ""))))
    return rows


def _window_summaries(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    if not rows:
        return {"full": _summary(rows), "recent_120d": _summary(rows), "holdout_219d": _summary(rows), "recent_wf": {"positive_windows": 0, "windows": 6, "window_net_bps": []}}
    timestamps = pd.to_datetime([row["signal_time"] for row in rows], utc=True)
    latest = pd.Timestamp(timestamps.max())
    recent_start = latest - pd.Timedelta(days=120)
    holdout_start = end - pd.Timedelta(days=219)
    recent = [row for row, ts in zip(rows, timestamps) if ts >= recent_start]
    holdout = [row for row, ts in zip(rows, timestamps) if ts >= holdout_start]
    recent_values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in recent], dtype=float)
    chunks = np.array_split(np.arange(len(recent_values)), 6)
    wf = [float(recent_values[idx].sum()) if len(idx) else 0.0 for idx in chunks]
    return {
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "recent_wf": {"positive_windows": int(sum(value > 0 for value in wf)), "windows": 6, "window_net_bps": wf},
    }


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, max_candidates: int = 40) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    data = pd.read_csv(csv_path)
    data["net_return_bps"] = pd.to_numeric(data["net_return_bps"], errors="coerce")
    data = data.dropna(subset=["net_return_bps", "symbol"]).copy()
    source_end = pd.Timestamp(source["scope"]["scope_end"])
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)

    discovered = _make_single_and_pair_candidates(data, max_candidates=max_candidates)
    # Include a modest number of diagnostics from each scope so one pooled
    # condition cannot crowd every symbol-specific hypothesis out.
    selected: list[dict[str, Any]] = []
    for scope in ("ALL", "BTC", "ETH", "SOL"):
        selected.extend([item for item in discovered if item["scope"] == scope][: max(3, max_candidates // 8)])
    selected_keys = {item["candidate_key"] for item in selected}
    selected.extend([item for item in discovered if item["candidate_key"] not in selected_keys][: max_candidates])
    selected = selected[: max_candidates]

    base_rows = _replay_candidate(frames, base_masks, {"scope": "ALL", "mode": "single", "conditions": [{"feature": "signal_oi24", "operator": "ge", "threshold": float("inf")} ]}, arrays, scenario="base")
    # The inf condition excludes no finite row, so this is the exact baseline
    # replay under the same code path.  Use it for deltas and freshness.
    base_stats = _window_summaries(base_rows, source_end)
    exact: list[dict[str, Any]] = []
    for candidate in selected:
        rows = _replay_candidate(frames, base_masks, candidate, arrays, scenario="base")
        stressed = _replay_candidate(frames, base_masks, candidate, arrays, scenario="stress")
        stats = _window_summaries(rows, source_end)
        stress_stats = _summary(stressed)
        full = stats["full"]
        candidate_result = dict(candidate)
        candidate_result.update({
            "exact": stats,
            "stress": stress_stats,
            "exact_delta_net_bps": float(full["net_return_bps"] - base_stats["full"]["net_return_bps"]),
            "exact_delta_loss_bps": float(full["loss_bps_abs"] - base_stats["full"]["loss_bps_abs"]),
            "exact_replay_trade_count": int(full["trade_count"]),
            "replay_contract": {"profile_id": _profile(4).profile_id, "entry_latency_bars": 4, "horizon_bars": HORIZON_BARS, "scenario_stress_bps": 30.0},
            "controls": {"status": "NOT_RUN", "reason": "deep screen; full validation required"},
        })
        exact.append(candidate_result)
    exact.sort(key=lambda item: (float(item["exact_delta_net_bps"]), float(item["exact_delta_loss_bps"])), reverse=True)

    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_LOSS_SEPARATOR_DEEP_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"path": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash"), "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/")},
        "scope": source.get("scope"),
        "baseline": base_stats,
        "discovery": {"features": list(FEATURES), "quantiles": [0.10, 0.20, 0.30, 0.70, 0.80, 0.90], "discovered_count": len(discovered), "replayed_count": len(exact), "selection": "negative executed-row pockets; exact replay follows"},
        "results": exact,
        "interpretation": "All rules use signal-candle fields only. This report is a screen; no rule is accepted without independent full validation including walk-forward.",
    }
    report["report_hash"] = canonical_hash({"baseline": base_stats, "results": exact, "source": report["source"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--max-candidates", type=int, default=40)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), max_candidates=max(8, int(args.max_candidates)))
    print(json.dumps({"baseline": report["baseline"]["full"], "discovered": report["discovery"], "saved": args.save}, ensure_ascii=False, indent=2))
    print("TOP_EXACT")
    for result in report["results"][:20]:
        full = result["exact"]["full"]
        print(
            result["scope"],
            result["mode"],
            [(c["feature"], c["operator"], round(float(c["threshold"]), 6)) for c in result["conditions"]],
            "n=", full["trade_count"],
            "net=", round(float(full["net_return_bps"]), 2),
            "loss=", round(float(full["loss_bps_abs"]), 2),
            "delta=", round(float(result["exact_delta_net_bps"]), 2),
            "loss_delta=", round(float(result["exact_delta_loss_bps"]), 2),
        )


if __name__ == "__main__":
    main()
