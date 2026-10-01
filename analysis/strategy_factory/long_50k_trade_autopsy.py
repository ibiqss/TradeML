# -*- coding: utf-8 -*-
"""Causal trade autopsy and loss-separator probe for the 50k LONG family.

This module is deliberately research-only.  It reads the immutable exact
report for the per-symbol feature-separator family, joins signal-time context
features, and writes a complete trade-level CSV plus a compact diagnostic
report.  Optional gate probes use only information available at the signal
candle and are replayed with the same fixed-horizon contract.

It never writes a strategy registry, live config, shadow bundle, or canonical
ledger.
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
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    _feature_arrays,
    _mask_from_config,
    _profile,
    HORIZON_BARS,
    REGIME,
    SYMBOLS,
)
from analysis.strategy_factory.long_per_symbol_temporal_search import (  # noqa: E402
    _apply_rule,
    _temporal_arrays,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    _non_overlapping_signal_indices,
    ExitSpec,
    replay_events,
    save_report,
)


VERSION = "long_50k_trade_autopsy_v1"
SOURCE_REPORT = ROOT / "analysis/reports/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
FEATURE_KEYS = (
    "range", "ret24", "close_ema", "slope", "flow", "flow_z", "rvol",
    "peer", "relative", "oi6", "oi24", "funding_z", "shock", "atr_rank",
    "compression", "loc", "upper", "lower", "body",
)


def _resolve_archived_source(path: Path) -> Path:
    """Use only the managed strategy-surface archive when a source moved."""

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    if archived.exists():
        return archived
    # The immutable 730-day separator replay may be regenerated under the
    # current research run id.  It has the same ``results[0]`` contract as
    # the historical source, so use it only as an explicit, lineage-visible
    # fallback rather than silently reconstructing trades.
    regenerated = ROOT / "analysis" / "reports" / "regime_mechanism_ls_730d_219d_v1_long_separator.json"
    return regenerated if regenerated.exists() else path


def _source() -> dict[str, Any]:
    source_path = _resolve_archived_source(SOURCE_REPORT)
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if not payload.get("results"):
        raise ValueError("source report has no exact result")
    return payload


def _choice_masks(frames: dict[str, pd.DataFrame], source: dict[str, Any]) -> dict[str, np.ndarray]:
    """Reconstruct the rank-1 signal mask from its recorded mechanism choices."""

    choices = source["results"][0]["mechanism_research"]["choices"]
    masks: dict[str, np.ndarray] = {}
    scope_start = pd.Timestamp(source["scope"]["scope_start"])
    for symbol in SYMBOLS:
        frame = frames[symbol]
        choice = choices[symbol]
        base = _mask_from_config(frame, choice["base_config"]).to_numpy(dtype=bool)
        rule = dict(choice["rule"])
        base = _apply_rule(base, _temporal_arrays(frame, int(rule.get("prior_shift", 3))), rule)
        # The exact search's feature separator applies the recorded temporal
        # rule and any feature bounds.  Rank 1 has no extra bounds beyond its
        # temporal rule, but retaining this operation keeps lineage explicit.
        arrays = _feature_arrays(frame)
        # ``_feature_arrays`` uses the alpha-layer names (ret24), whereas the
        # temporal separator rules use the explicit return horizons below.
        close = pd.to_numeric(frame["close"], errors="coerce")
        arrays = dict(arrays)
        arrays.update({
            "return24": close.pct_change(24).to_numpy(dtype=float),
            "return36": close.pct_change(36).to_numpy(dtype=float),
            "return120": close.pct_change(120).to_numpy(dtype=float),
            "return168": close.pct_change(168).to_numpy(dtype=float),
        })
        for key in ("return24", "return36", "return120", "return168"):
            for side in ("min", "max"):
                value = rule.get(f"{key}_{side}")
                if value is not None and key in arrays:
                    base &= np.isfinite(arrays[key]) & ((arrays[key] >= float(value)) if side == "min" else (arrays[key] <= float(value)))
        for key in ("flow_z", "oi6", "oi24", "funding_z", "relative", "atr_rank", "shock", "compression", "rvol"):
            for side in ("min", "max"):
                value = rule.get(f"{key}_{side}")
                if value is not None and key in arrays:
                    base &= np.isfinite(arrays[key]) & ((arrays[key] >= float(value)) if side == "min" else (arrays[key] <= float(value)))
        base &= np.asarray(frame.index >= scope_start)
        masks[symbol] = base
    return masks


def _signal_trade_rows(
    frames: dict[str, pd.DataFrame],
    source: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Join all exact trades to causal signal/entry features."""

    exact = source["results"][0]
    masks = _choice_masks(frames, source)
    by_key = {(str(t["symbol"]), int(t["signal_index"])): t for t in exact.get("trades", [])}
    output: list[dict[str, Any]] = []
    eligible_by_symbol: dict[str, list[int]] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = _non_overlapping_signal_indices(frame, np.flatnonzero(masks[symbol]).tolist(), horizon_bars=HORIZON_BARS + 4)
        eligible_by_symbol[symbol] = eligible
        arrays = _feature_arrays(frame)
        for idx in eligible:
            base = by_key.get((symbol, int(idx)))
            # If the source report was generated with a changed loader, do not
            # silently invent a trade row; report the lineage mismatch.
            if base is None:
                continue
            row = dict(base)
            row["signal_time"] = pd.Timestamp(frame.index[idx]).isoformat()
            row["entry_signal_gap_bars"] = int(base.get("entry_index", idx + 5) - idx)
            row["signal_index"] = int(idx)
            entry_idx = int(base.get("entry_index", idx + 5))
            for key in FEATURE_KEYS:
                values = arrays.get(key)
                row[f"signal_{key}"] = float(values[idx]) if values is not None and np.isfinite(values[idx]) else None
                row[f"entry_{key}"] = float(values[entry_idx]) if values is not None and entry_idx < len(values) and np.isfinite(values[entry_idx]) else None
            # Derived, still causal, state descriptors at the signal candle.
            row["signal_return12"] = float(pd.to_numeric(frame["close"], errors="coerce").pct_change(12).iloc[idx]) if idx >= 12 else None
            row["signal_return6"] = float(pd.to_numeric(frame["close"], errors="coerce").pct_change(6).iloc[idx]) if idx >= 6 else None
            row["signal_hour_utc"] = int(pd.Timestamp(frame.index[idx]).hour)
            row["label"] = "WIN" if float(base.get("net_return_bps", 0.0)) > 0 else "LOSS"
            row["deep_loss"] = bool(float(base.get("net_return_bps", 0.0)) <= -300.0)
            # Future path fields are explicitly labelled diagnostic-only.
            row["future_path_time_to_mfe_bars"] = base.get("time_to_mfe_bars")
            row["future_path_time_to_mae_bars"] = base.get("time_to_mae_bars")
            row["future_path_bars_since_high_at_exit"] = base.get("bars_since_high_at_exit")
            output.append(row)
    output.sort(key=lambda x: (x["signal_time"], x["symbol"]))
    return output, eligible_by_symbol


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(r.get("net_return_bps", 0.0)) for r in rows], dtype=float)
    positive = values[values > 0]
    negative = values[values < 0]
    equity = np.cumsum(values)
    running_peak = np.maximum.accumulate(np.r_[0.0, equity])
    dd = float(np.max(running_peak[1:] - equity)) if len(values) else 0.0
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(positive)),
        "negative_trades": int(len(negative)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(positive.sum()) if len(positive) else 0.0,
        "gross_loser_bps": float(negative.sum()) if len(negative) else 0.0,
        "loss_bps_abs": float(-negative.sum()) if len(negative) else 0.0,
        "profit_factor": float(positive.sum() / abs(negative.sum())) if len(negative) else None,
        "max_drawdown_bps": dd,
        "worst_loss_bps": float(values.min()) if len(values) else None,
        "bottom10_loss_bps": float(np.sort(values)[:10].sum()) if len(values) >= 10 else float(values.sum()) if len(values) else 0.0,
    }


def _group_diagnostics(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        value = row.get(key)
        bucket = "missing" if value is None else str(value)
        groups.setdefault(bucket, []).append(row)
    return [{"value": k, **_summary(v)} for k, v in sorted(groups.items(), key=lambda x: x[0])]


def _probe_rules(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report causal separators on the already-executed exact trade set.

    This is a diagnostic first pass: it does *not* claim a gate is valid,
    because removing an existing signal can expose a later overlapping signal.
    Candidates must be replayed from masks before runtime use.
    """

    specs = [
        ("signal_funding_z_le_-1", "signal_funding_z", "le", -1.0),
        ("signal_funding_z_le_0", "signal_funding_z", "le", 0.0),
        ("signal_oi6_le_-0.02", "signal_oi6", "le", -0.02),
        ("signal_oi6_ge_0.02", "signal_oi6", "ge", 0.02),
        ("signal_oi24_le_-0.05", "signal_oi24", "le", -0.05),
        ("signal_flow_z_le_0", "signal_flow_z", "le", 0.0),
        ("signal_relative_le_-0.05", "signal_relative", "le", -0.05),
        ("signal_shock_ge_1.5", "signal_shock", "ge", 1.5),
        ("signal_atr_rank_ge_0.85", "signal_atr_rank", "ge", 0.85),
        ("signal_return12_le_0", "signal_return12", "le", 0.0),
        ("signal_return12_ge_0.05", "signal_return12", "ge", 0.05),
        ("signal_hour_22", "signal_hour_utc", "eq", 22),
    ]
    out = []
    for name, key, op, threshold in specs:
        def selected(r: dict[str, Any]) -> bool:
            value = r.get(key)
            if value is None:
                return False
            if op == "le": return float(value) <= threshold
            if op == "ge": return float(value) >= threshold
            return float(value) == threshold
        selected_rows = [r for r in rows if selected(r)]
        not_rows = [r for r in rows if not selected(r)]
        out.append({
            "name": name,
            "feature": key,
            "operator": op,
            "threshold": threshold,
            "selected": _summary(selected_rows),
            "not_selected": _summary(not_rows),
            "selected_loss_rate_pct": 100.0 * sum(float(r.get("net_return_bps", 0.0)) <= 0 for r in selected_rows) / len(selected_rows) if selected_rows else None,
            "selected_deep_loss_count": sum(bool(r.get("deep_loss")) for r in selected_rows),
        })
    return out


def _quantile_loss_scan(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find descriptive, causal feature pockets whose removal would help.

    Thresholds are computed from the *signal-time* values only.  This scan is
    deliberately diagnostic: it ranks pockets by the net return they lose,
    then requires a later mask replay before any gate can be considered.
    """

    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    numeric = [c for c in frame.columns if c.startswith("signal_") and c not in {"signal_index", "signal_time"} and pd.api.types.is_numeric_dtype(frame[c])]
    results: list[dict[str, Any]] = []
    groups = [("ALL", frame)] + [(str(symbol), frame[frame["symbol"] == symbol]) for symbol in sorted(frame["symbol"].dropna().unique())]
    for group_name, group in groups:
        if len(group) < 20:
            continue
        for feature in numeric:
            values = pd.to_numeric(group[feature], errors="coerce").dropna()
            if len(values) < 20 or values.nunique() < 3:
                continue
            for quantile in np.arange(0.05, 0.96, 0.05):
                threshold = float(values.quantile(float(quantile)))
                for operator, selected in (
                    ("le", pd.to_numeric(group[feature], errors="coerce") <= threshold),
                    ("ge", pd.to_numeric(group[feature], errors="coerce") >= threshold),
                ):
                    selected = selected.fillna(False)
                    pocket = group[selected]
                    if len(pocket) < 8 or len(pocket) > len(group) - 5:
                        continue
                    net = float(pocket["net_return_bps"].sum())
                    if net >= 0:
                        continue
                    loss = float(-pocket.loc[pocket["net_return_bps"] < 0, "net_return_bps"].sum())
                    results.append({
                        "group": group_name,
                        "feature": feature,
                        "operator": operator,
                        "threshold": threshold,
                        "quantile": float(quantile),
                        "selected_count": int(len(pocket)),
                        "selected_net_bps": net,
                        "selected_loss_bps": loss,
                        "selected_deep_loss_count": int((pocket["net_return_bps"] <= -300).sum()),
                        "drop_net_delta_bps": -net,
                    })
    results.sort(key=lambda row: (row["drop_net_delta_bps"], row["selected_loss_bps"]), reverse=True)
    return results[:100]


def _negative_conjunction_scan(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Search small two-feature causal pockets with negative aggregate return."""

    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    numeric = [c for c in frame.columns if c.startswith("signal_") and c not in {"signal_index", "signal_time", "signal_hour_utc"} and pd.api.types.is_numeric_dtype(frame[c])]
    output: list[dict[str, Any]] = []
    groups = [("ALL", frame)] + [(str(symbol), frame[frame["symbol"] == symbol]) for symbol in sorted(frame["symbol"].dropna().unique())]
    for group_name, group in groups:
        if len(group) < 30:
            continue
        conditions: list[tuple[str, str, float, np.ndarray]] = []
        for feature in numeric:
            values = pd.to_numeric(group[feature], errors="coerce")
            clean = values.dropna()
            if len(clean) < 20 or clean.nunique() < 3:
                continue
            for quantile in (0.10, 0.25, 0.50, 0.75, 0.90):
                threshold = float(clean.quantile(quantile))
                conditions.append((feature, "le", threshold, (values <= threshold).fillna(False).to_numpy()))
                conditions.append((feature, "ge", threshold, (values >= threshold).fillna(False).to_numpy()))
        for left in range(len(conditions)):
            f1, op1, t1, m1 = conditions[left]
            for right in range(left + 1, len(conditions)):
                f2, op2, t2, m2 = conditions[right]
                if f1 == f2:
                    continue
                selected = m1 & m2
                count = int(selected.sum())
                if count < 8 or count > len(group) - 5:
                    continue
                pocket = group.iloc[np.flatnonzero(selected)]
                net = float(pocket["net_return_bps"].sum())
                if net >= -100.0:
                    continue
                output.append({
                    "group": group_name,
                    "conditions": [
                        {"feature": f1, "operator": op1, "threshold": t1},
                        {"feature": f2, "operator": op2, "threshold": t2},
                    ],
                    "selected_count": count,
                    "selected_net_bps": net,
                    "selected_loss_bps": float(-pocket.loc[pocket["net_return_bps"] < 0, "net_return_bps"].sum()),
                    "selected_deep_loss_count": int((pocket["net_return_bps"] <= -300).sum()),
                    "drop_net_delta_bps": -net,
                })
    output.sort(key=lambda row: (row["drop_net_delta_bps"], row["selected_loss_bps"]), reverse=True)
    return output[:100]


def _gate_replays(
    frames: dict[str, pd.DataFrame],
    source: dict[str, Any],
    masks: dict[str, np.ndarray],
    only_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Replay a small, predeclared set of causal loss-pocket exclusions.

    The pocket thresholds were discovered descriptively, so this output is a
    validation probe rather than an accepted strategy.  Replay is exact with
    the same next-open/48-bar fixed-horizon contract; no future path field is
    used to form a gate.
    """

    arrays = {symbol: dict(_feature_arrays(frames[symbol])) for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        arrays[symbol]["return12"] = pd.to_numeric(frames[symbol]["close"], errors="coerce").pct_change(12).to_numpy(dtype=float)
    specs = [
        ("drop_eth_range_ge_1", {"ETH": [("range", "ge", 1.0)]}),
        ("drop_eth_flow_z_ge_1p7728", {"ETH": [("flow_z", "ge", 1.77283646474732)]}),
        ("drop_btc_lower_le_0p00762", {"BTC": [("lower", "le", 0.007622391955224572)]}),
        ("drop_btc_oi6_ge_0p0100", {"BTC": [("oi6", "ge", 0.010006919953770321)]}),
        ("drop_eth_range_or_flow", {"ETH": [("range", "ge", 1.0), ("flow_z", "ge", 1.77283646474732)]}),
        ("drop_eth_range_and_flow", {"ETH": [("range", "ge", 1.0), ("flow_z", "ge", 1.77283646474732, "and")]}),
        ("drop_all_oi24_and_loc", {"ALL": [("oi24", "ge", 0.01573935165636603, "and"), ("loc", "ge", 0.6739822100581487, "and")]}),
        ("drop_eth_range_and_loc", {"ETH": [("range", "ge", 1.0, "and"), ("loc", "ge", 0.6616392285356596, "and")]}),
        ("drop_eth_range_and_upper", {"ETH": [("range", "ge", 1.0, "and"), ("upper", "le", 0.3251287856915042, "and")]}),
        ("drop_all_range_and_flow_z", {"ALL": [("range", "ge", 0.9962721893491129, "and"), ("flow_z", "ge", 1.2249967139409836, "and")]}),
        ("drop_btc_relative_and_shock", {"BTC": [("relative", "le", -0.00915840186630923, "and"), ("shock", "ge", 1.793139275719343, "and")]}),
        ("drop_all_relative_and_oi24", {"ALL": [("relative", "le", -0.010594096049792423, "and"), ("oi24", "ge", 0.0005880450396253956, "and")] }),
        ("drop_all_oi24_and_upper", {"ALL": [("oi24", "ge", 0.01573935165636603, "and"), ("upper", "le", 0.30926687170551487, "and")] }),
        # Recent-window diagnostics: these are deliberately kept as probes,
        # not accepted gates, until a chronological validation run confirms
        # that they are not merely 120-day overfit.
        ("drop_all_oi24_low", {"ALL": [("oi24", "le", -0.0171)]}),
        ("drop_all_body_low", {"ALL": [("body", "le", 0.2438)]}),
        ("drop_all_return12_low", {"ALL": [("return12", "le", 0.003)]}),
        ("drop_all_slope_low", {"ALL": [("slope", "le", 0.0011)]}),
        ("drop_all_relative_low", {"ALL": [("relative", "le", -0.0002)]}),
        ("drop_all_oi24_low_and_body_low", {"ALL": [("oi24", "le", -0.0171, "and"), ("body", "le", 0.2438, "and")]}),
        ("drop_oi24_loc_or_return12_low", {"COMPLEX": "oi24_loc_or_return12_low"}),
        ("drop_oi24_loc_or_relative_low", {"COMPLEX": "oi24_loc_or_relative_low"}),
        ("drop_oi24_loc_or_relative_m0p01", {"COMPLEX": "oi24_loc_or_relative_m0p01"}),
        ("drop_oi24_loc_or_relative_m0p005", {"COMPLEX": "oi24_loc_or_relative_m0p005"}),
        ("drop_oi24_loc_or_relative_m0p015", {"COMPLEX": "oi24_loc_or_relative_m0p015"}),
        ("drop_oi24_loc_or_slope_low", {"COMPLEX": "oi24_loc_or_slope_low"}),
    ]
    profile = _profile(4)
    exit_spec = ExitSpec("fixed_48", HORIZON_BARS)
    start = pd.Timestamp(source["scope"]["scope_start"])
    end = pd.Timestamp(source["scope"]["scope_end"])

    def apply_gate(base: np.ndarray, symbol: str, rules: list[tuple[Any, ...]]) -> np.ndarray:
        keep = base.copy()
        if not rules:
            return keep
        # The first five forms are exclusions (OR).  The explicit final
        # ``and`` form is an intersection, useful for seeing whether a
        # conjunction preserves more of the edge.
        if any(len(rule) == 4 and rule[-1] == "and" for rule in rules):
            rule_values = [rule[:3] for rule in rules]
            exclude = np.ones(len(keep), dtype=bool)
            for key, op, threshold in rule_values:
                value = arrays[symbol].get(key)
                if value is None:
                    exclude &= False
                elif op == "ge":
                    exclude &= np.isfinite(value) & (value >= float(threshold))
                else:
                    exclude &= np.isfinite(value) & (value <= float(threshold))
            keep &= ~exclude
            return keep
        exclude = np.zeros(len(keep), dtype=bool)
        for key, op, threshold in rules:
            value = arrays[symbol].get(key)
            if value is None:
                continue
            exclude |= np.isfinite(value) & ((value >= float(threshold)) if op == "ge" else (value <= float(threshold)))
        return keep & ~exclude

    def replay(mask_by_symbol: dict[str, np.ndarray], scenario: str = "base") -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for symbol in SYMBOLS:
            frame = frames[symbol]
            eligible = _non_overlapping_signal_indices(
                frame,
                np.flatnonzero(mask_by_symbol[symbol]).tolist(),
                horizon_bars=HORIZON_BARS + 4,
            )
            values = replay_events(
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
            for row in values:
                row["symbol"] = symbol
                row["signal_time"] = pd.Timestamp(row["signal_time"]).isoformat()
            rows.extend(values)
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        return rows

    base_rows = replay(masks)
    base_summary = _summary(base_rows)
    output: list[dict[str, Any]] = []
    if only_names:
        specs = [item for item in specs if item[0] in only_names]
    for name, rules_by_symbol in specs:
        variant_masks = {symbol: masks[symbol].copy() for symbol in SYMBOLS}
        for symbol, rules in rules_by_symbol.items():
            if symbol == "COMPLEX":
                for target in SYMBOLS:
                    value = arrays[target]
                    crowded = (value["oi24"] >= 0.01573935165636603) & (value["loc"] >= 0.6739822100581487)
                    if rules == "oi24_loc_or_return12_low":
                        extra = value["return12"] <= 0.003
                    elif rules == "oi24_loc_or_relative_low":
                        extra = value["relative"] <= -0.0002
                    elif rules == "oi24_loc_or_relative_m0p01":
                        extra = value["relative"] <= -0.01
                    elif rules == "oi24_loc_or_relative_m0p005":
                        extra = value["relative"] <= -0.005
                    elif rules == "oi24_loc_or_relative_m0p015":
                        extra = value["relative"] <= -0.015
                    else:
                        extra = value["slope"] <= 0.0011
                    variant_masks[target] &= ~(np.isfinite(crowded) & crowded | np.isfinite(extra) & extra)
                continue
            targets = SYMBOLS if symbol == "ALL" else (symbol,)
            for target in targets:
                variant_masks[target] = apply_gate(variant_masks[target], target, rules)
        rows = replay(variant_masks)
        stress_rows = replay(variant_masks, scenario="stress")
        variant = _summary(rows)
        stress = _summary(stress_rows)
        # The contract's holdout is the final 30% of the 730-day scope;
        # recent is the last 120 days ending at the latest signal.
        latest = pd.Timestamp(max((row["signal_time"] for row in rows), default=end.isoformat()))
        recent_start = latest - pd.Timedelta(days=120)
        holdout_start = start + (end - start) * 0.70
        recent = _summary([row for row in rows if recent_start <= pd.Timestamp(row["signal_time"]) <= latest])
        holdout = _summary([row for row in rows if holdout_start <= pd.Timestamp(row["signal_time"]) <= end])
        chunks = np.array_split(np.arange(len([r for r in rows if recent_start <= pd.Timestamp(r["signal_time"]) <= latest])), 6)
        recent_rows = [row for row in rows if recent_start <= pd.Timestamp(row["signal_time"]) <= latest]
        recent_values = np.asarray([float(row["net_return_bps"]) for row in recent_rows], dtype=float)
        wf_sums = [float(recent_values[chunk].sum()) if len(chunk) else 0.0 for chunk in chunks]
        output.append({
            "name": name,
            "rules": rules_by_symbol,
            "full": variant,
            "recent_120d": recent,
            "holdout": holdout,
            "stress": stress,
            "delta_vs_baseline_full_bps": float(variant["net_return_bps"] - base_summary["net_return_bps"]),
            "delta_loss_vs_baseline_bps": float(variant["loss_bps_abs"] - base_summary["loss_bps_abs"]),
            "recent_walk_forward": {"window_net_bps": wf_sums, "positive_windows": int(sum(x > 0 for x in wf_sums)), "windows": 6},
            "replay_contract": {"profile_id": profile.profile_id, "exit": exit_spec.name, "entry_latency_bars": 4, "scenario_stress_bps": 30.0},
        })
    return output


def run(*, save: str, csv: str, only_gates: set[str] | None = None) -> dict[str, Any]:
    source = _source()
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    rows, eligible = _signal_trade_rows(frames, source)
    out_csv = ROOT / csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_TRADE_AUTOPSY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"path": str(SOURCE_REPORT.relative_to(ROOT)), "source_report_hash": source.get("report_hash"), "rank": 1},
        "contract": source["results"][0]["spec"]["execution_profile"],
        "lineage": {"eligible_signal_count_by_symbol": {k: len(v) for k, v in eligible.items()}, "trade_rows_joined": len(rows)},
        "whole_family": _summary(rows),
        "by_symbol": {symbol: _summary([r for r in rows if r["symbol"] == symbol]) for symbol in SYMBOLS},
        "by_label": {label: _summary([r for r in rows if r["label"] == label]) for label in ("WIN", "LOSS")},
        "deep_loss": _summary([r for r in rows if r["deep_loss"]]),
        "causal_feature_probes": _probe_rules(rows),
        "causal_negative_pockets": _quantile_loss_scan(rows),
        "causal_negative_conjunctions": _negative_conjunction_scan(rows),
        "exact_causal_gate_replays": _gate_replays(frames, source, _choice_masks(frames, source), only_names=only_gates),
        "group_diagnostics": {key: _group_diagnostics(rows, key) for key in ("symbol", "label", "signal_hour_utc")},
        "csv_path": str(out_csv.relative_to(ROOT)),
        "future_path_fields_are_diagnostic_only": True,
    }
    save_report(report, ROOT / save)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/long_50k_trade_autopsy_730d_20260828.json")
    parser.add_argument("--csv", default="analysis/reports/long_50k_trade_autopsy_730d_20260828.csv")
    parser.add_argument("--gate", action="append", default=[], help="run only this gate probe name; may be repeated")
    args = parser.parse_args()
    report = run(save=args.save, csv=args.csv, only_gates=set(args.gate) or None)
    print(json.dumps({"summary": report["whole_family"], "by_symbol": report["by_symbol"], "csv": report["csv_path"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
