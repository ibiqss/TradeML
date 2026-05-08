# -*- coding: utf-8 -*-
"""
Combo Builder — Phase 2 of Strategy Discovery Pipeline V2.
============================================================
Takes Phase 1 screening results, computes signal correlation matrix,
and systematically builds multi-signal combos from uncorrelated signals.

Usage:
    python ml/combo_builder.py --symbol SOL
    python ml/combo_builder.py --input analysis/pipeline_runs/latest/phase1_screening.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from analysis.scoring import (
    score_result,
    run_combo_backtest,
    FIXED_PARAMS,
    PIPELINE_BT_DEFAULTS,
)  # noqa: E402
from ml.indicator_signals import _dispatch_signal, compute_combo_signals  # noqa: E402
from ml.signal_screener import (  # noqa: E402
    SignalSummary,
    load_screening,
    _compute_regime_series,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ComboBuilder")

# Max signals in one combo
MAX_COMBO_SIZE = 4
MIN_COMBO_SIZE = 2

# Correlation threshold: below this = compatible
CORRELATION_THRESHOLD = 0.60

# Top N combos to send to Phase 3
TOP_COMBOS = 20


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass(frozen=True)
class ComboCandidate:
    """A multi-signal combo with backtest results."""

    primary: str
    confirmations: tuple[str, ...]
    regime: str
    primary_period: int
    confirm_periods: tuple[int, ...]
    sharpe: float
    total_pnl_pct: float
    win_rate: float
    max_drawdown: float
    profit_factor: float
    total_trades: int
    score: float
    correlation_avg: float  # avg pairwise correlation (lower = better)
    quality_score: float = 0.0
    filters: tuple[str, ...] = field(default_factory=tuple)
    filter_periods: tuple[int, ...] = field(default_factory=tuple)
    role_layout: dict = field(default_factory=dict)
    family_layout: dict = field(default_factory=dict)
    quarantine_used: bool = False
    active_bucket_count: int = 0
    active_bucket_ratio: float = 0.0
    pnl_concentration_top1: float = 0.0
    pnl_concentration_top3: float = 0.0


# ============================================================================
# CORRELATION MATRIX
# ============================================================================


def compute_signal_correlation(
    df: pd.DataFrame,
    viable_signals: list[SignalSummary],
) -> pd.DataFrame:
    """Compute pairwise signal correlation matrix.

    For each signal pair, measures how often they fire together
    (Jaccard similarity of signal bars).
    """
    signal_names = [s.signal_name for s in viable_signals]
    signal_periods = {s.signal_name: s.best_period for s in viable_signals}

    logger.info(f"Computing correlation for {len(signal_names)} signals...")

    future_close = df["close"].shift(-4)
    forward_ret = (future_close / df["close"]) - 1.0 - 0.0020

    # Generate signal behavior series for each signal (directional)
    long_series: dict[str, pd.Series] = {}
    short_series: dict[str, pd.Series] = {}
    signal_series: dict[str, pd.Series] = {}
    outcome_series: dict[str, pd.Series] = {}
    for sig in signal_names:
        period = signal_periods.get(sig, 14)
        try:
            long_sig, short_sig = _dispatch_signal(
                sig,
                df,
                period=period,
                mult=3.0,
                fast=period,
                slow=period * 3,
            )
            long_series[sig] = long_sig.astype(int)
            short_series[sig] = short_sig.astype(int)
            # Combined: any signal fire (kept for cofailure)
            combined = (long_sig | short_sig).astype(int)
            signal_series[sig] = combined
            directed_outcome = pd.Series(0.0, index=df.index, dtype=float)
            directed_outcome.loc[long_sig] = forward_ret.loc[long_sig]
            directed_outcome.loc[short_sig] = -forward_ret.loc[short_sig]
            outcome_series[sig] = directed_outcome.fillna(0.0)
        except Exception as e:
            logger.warning(f"Could not compute signal for {sig}: {e}")

    # Build correlation matrix using Jaccard similarity
    n = len(signal_names)
    corr_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                corr_matrix[i, j] = 1.0
                continue
            sig_i = signal_series.get(signal_names[i])
            sig_j = signal_series.get(signal_names[j])
            if sig_i is None or sig_j is None:
                corr_matrix[i, j] = 0.0
                continue

            # Directional Jaccard: measure long-long and short-short correlation
            li, lj = long_series.get(signal_names[i]), long_series.get(signal_names[j])
            si, sj = (
                short_series.get(signal_names[i]),
                short_series.get(signal_names[j]),
            )
            jaccard = 0.0
            if li is not None and lj is not None:
                both_l = (li & lj).sum()
                either_l = (li | lj).sum()
                jaccard_l = both_l / max(either_l, 1)
                both_s = (si & sj).sum()
                either_s = (si | sj).sum()
                jaccard_s = both_s / max(either_s, 1)
                jaccard = max(jaccard_l, jaccard_s)
            outcome_i = outcome_series.get(signal_names[i])
            outcome_j = outcome_series.get(signal_names[j])
            cofailure = 0.0
            if outcome_i is not None and outcome_j is not None:
                both_fire = sig_i.astype(bool) & sig_j.astype(bool)
                fired = int(both_fire.sum())
                if fired > 0:
                    both_fail = int(
                        ((outcome_i <= 0) & (outcome_j <= 0) & both_fire).sum()
                    )
                    cofailure = both_fail / fired
            corr_matrix[i, j] = max(jaccard, cofailure)

    corr_df = pd.DataFrame(corr_matrix, index=signal_names, columns=signal_names)

    # Log highly correlated pairs
    for i in range(n):
        for j in range(i + 1, n):
            if corr_matrix[i, j] > CORRELATION_THRESHOLD:
                logger.info(
                    f"  HIGH CORR: {signal_names[i]} × {signal_names[j]} = "
                    f"{corr_matrix[i, j]:.3f} (skip combo)"
                )

    return corr_df


# ============================================================================
# COMBO GENERATION
# ============================================================================


def _signal_class_rank(summary: SignalSummary) -> int:
    return {"core": 2, "speculative": 1, "reject": 0}.get(
        getattr(summary, "signal_class", "reject"), 0
    )


def _resolve_combo_regime(parts: list[SignalSummary]) -> str | None:
    non_any = [str(s.best_regime) for s in parts if str(s.best_regime) != "any"]
    if not non_any:
        return "any"
    dominant = max(set(non_any), key=non_any.count)
    mismatched = [r for r in non_any if r != dominant]
    if mismatched:
        return "any"  # Mixed regimes default to "any" instead of rejecting
    return dominant


def _screening_lane_score(summary: SignalSummary) -> float:
    return float(getattr(summary, "dominant_edge_bps", 0.0)) * max(
        float(getattr(summary, "edge_confidence", 0.0)), 0.0
    )


def _combo_evidence_metrics(trades_df: pd.DataFrame, data_index: pd.Index) -> dict:
    if trades_df is None or len(trades_df) == 0:
        return {
            "active_bucket_count": 0,
            "active_bucket_ratio": 0.0,
            "pnl_concentration_top1": 1.0,
            "pnl_concentration_top3": 1.0,
        }

    total_buckets = 4
    start = pd.Timestamp(data_index[0])
    end = pd.Timestamp(data_index[-1])
    bucket_edges = pd.date_range(start=start, end=end, periods=total_buckets + 1)
    exits = pd.to_datetime(trades_df["exit_time"], utc=True, errors="coerce")
    active_buckets = 0
    for i in range(total_buckets):
        left = bucket_edges[i]
        right = bucket_edges[i + 1]
        mask = (exits >= left) & (
            exits < right if i < total_buckets - 1 else exits <= right
        )
        if int(mask.sum()) > 0:
            active_buckets += 1

    pnl_abs = trades_df["pnl"].abs().sort_values(ascending=False)
    total_abs = float(pnl_abs.sum()) or 0.0
    if total_abs <= 0:
        top1 = 0.0
        top3 = 0.0
    else:
        top1 = float(pnl_abs.head(1).sum() / total_abs)
        top3 = float(pnl_abs.head(3).sum() / total_abs)

    return {
        "active_bucket_count": active_buckets,
        "active_bucket_ratio": round(active_buckets / total_buckets, 4),
        "pnl_concentration_top1": round(top1, 4),
        "pnl_concentration_top3": round(top3, 4),
    }


def generate_combos(
    viable: list[SignalSummary],
    corr_matrix: pd.DataFrame,
    max_size: int = MAX_COMBO_SIZE,
    min_primary_events: int = 300,
    min_confirm_avg_events: int = 120,
) -> list[dict]:
    """Generate role-aware candidate combos.

    Primary carries the alpha idea, confirmations reinforce it, filters constrain
    the regime/context. Filter-only signals never become primary.
    """
    full_pool = [
        s
        for s in viable
        if getattr(s, "signal_class", "reject") in ("core", "speculative")
    ]
    if not full_pool:
        logger.warning("Combo generation skipped: no viable signals")
        return []

    primaries = [
        s
        for s in full_pool
        if getattr(s, "role_recommendation", "reject") == "primary"
        and s.signal_class == "core"
        and not bool(getattr(s, "quarantine", False))
    ]
    confirmations = [
        s
        for s in full_pool
        if getattr(s, "role_recommendation", "reject") == "confirmation"
    ]
    filters = [
        s for s in full_pool if getattr(s, "role_recommendation", "reject") == "filter"
    ]
    if not primaries:
        logger.warning("Combo generation skipped: no primary-eligible core signals")
        return []

    signal_lookup = {s.signal_name: s for s in full_pool}
    signal_periods = {s.signal_name: s.best_period for s in full_pool}

    candidates: list[dict] = []
    seen: set[tuple] = set()

    for primary in sorted(
        primaries,
        key=lambda s: (
            float(getattr(s, "quality_score", 0.0)),
            float(getattr(s, "dominant_edge_bps", 0.0)),
        ),
        reverse=True,
    ):
        primary_events = float(getattr(primary, "total_events_any", 0))
        primary_min_required = max(
            5.0,
            min(
                float(min_primary_events),
                float(getattr(primary, "min_required_total_events", 5)),
            ),
        )
        if primary_events < primary_min_required:
            continue

        primary_family = str(getattr(primary, "profile_family", "generic"))
        candidate_confirms = [
            s
            for s in confirmations
            if s.signal_name != primary.signal_name
            and str(getattr(s, "profile_family", "generic")) != primary_family
        ]
        candidate_confirms = sorted(
            candidate_confirms,
            key=lambda s: (
                float(getattr(s, "quality_score", 0.0)),
                float(getattr(s, "edge_confidence", 0.0)),
            ),
            reverse=True,
        )
        candidate_filters = [
            s
            for s in filters
            if s.signal_name != primary.signal_name
            and str(getattr(s, "profile_family", "generic")) != primary_family
        ]
        candidate_filters = sorted(
            candidate_filters,
            key=lambda s: (
                float(getattr(s, "edge_confidence", 0.0)),
                float(getattr(s, "quality_score", 0.0)),
            ),
            reverse=True,
        )

        confirm_combos: list[tuple[str, ...]] = [tuple()]
        for count in range(1, min(2, max_size - 1) + 1):
            for combo in combinations(candidate_confirms, count):
                families = {str(getattr(s, "profile_family", "generic")) for s in combo}
                if len(families) != len(combo):
                    continue
                if sum(1 for s in combo if bool(getattr(s, "quarantine", False))) > 1:
                    continue
                confirm_combos.append(tuple(s.signal_name for s in combo))

        filter_options: list[tuple[str, ...]] = [tuple()]
        for filt in candidate_filters[:2]:
            filter_options.append((filt.signal_name,))

        for confirm_names in confirm_combos:
            confirm_summaries = [signal_lookup[s] for s in confirm_names]
            confirm_events = (
                float(
                    np.mean(
                        [
                            float(getattr(s, "total_events_any", 0))
                            for s in confirm_summaries
                        ]
                    )
                )
                if confirm_summaries
                else 0.0
            )
            if confirm_summaries:
                confirm_required = max(
                    3.0,
                    min(
                        float(min_confirm_avg_events),
                        float(
                            np.mean(
                                [
                                    float(getattr(s, "min_required_total_events", 5))
                                    * 0.5
                                    for s in confirm_summaries
                                ]
                            )
                        ),
                    ),
                )
                if confirm_events < confirm_required:
                    continue

            for filter_names in filter_options:
                key = (primary.signal_name, confirm_names, filter_names)
                if key in seen:
                    continue
                seen.add(key)

                actual_triggers = (primary.signal_name,) + confirm_names
                corrs = []
                skip = False
                for i in range(len(actual_triggers)):
                    for j in range(i + 1, len(actual_triggers)):
                        sig_i, sig_j = actual_triggers[i], actual_triggers[j]
                        if sig_i in corr_matrix.index and sig_j in corr_matrix.columns:
                            c = float(corr_matrix.loc[sig_i, sig_j])
                            corrs.append(c)
                            if c > CORRELATION_THRESHOLD:
                                skip = True
                                break
                    if skip:
                        break
                if skip:
                    continue

                filter_summaries = [signal_lookup[s] for s in filter_names]
                regime_parts = [primary] + filter_summaries
                regime_target = _resolve_combo_regime(regime_parts)
                if regime_target is None:
                    continue

                dominant_side = primary.dominant_side
                screening_edge = float(primary.dominant_edge_bps)
                confidence_parts = [float(primary.edge_confidence)]
                if confirm_summaries:
                    confirm_sides = {s.dominant_side for s in confirm_summaries}
                    if (
                        len(confirm_sides) == 1
                        and dominant_side not in confirm_sides
                        and dominant_side != "mixed"
                    ):
                        continue
                    if len(confirm_sides) == 1 and dominant_side == "mixed":
                        dominant_side = next(iter(confirm_sides))
                    screening_edge += 0.5 * float(
                        np.mean([s.dominant_edge_bps for s in confirm_summaries])
                    )
                    confidence_parts.extend(
                        float(s.edge_confidence) for s in confirm_summaries
                    )
                if filter_summaries:
                    confidence_parts.extend(
                        float(s.edge_confidence) for s in filter_summaries
                    )

                confidence = (
                    float(np.mean(confidence_parts)) if confidence_parts else 0.0
                )
                avg_corr = float(sum(corrs) / max(len(corrs), 1)) if corrs else 0.0
                filter_bonus = 0.15 * sum(
                    float(getattr(s, "quality_score", 0.0)) for s in filter_summaries
                )
                precheck_score = (
                    max(screening_edge, 0.0)
                    * (1.0 - min(avg_corr, 0.95))
                    * max(confidence, 0.0)
                )
                precheck_score += filter_bonus

                role_layout = {
                    "primary": primary.signal_name,
                    "confirmations": list(confirm_names),
                    "filters": list(filter_names),
                }
                family_layout = {
                    "primary": primary_family,
                    "confirmations": [
                        str(getattr(s, "profile_family", "generic"))
                        for s in confirm_summaries
                    ],
                    "filters": [
                        str(getattr(s, "profile_family", "generic"))
                        for s in filter_summaries
                    ],
                }

                combo_base = {
                    "signal_trigger": primary.signal_name,
                    "extra_triggers": list(confirm_names),
                    "filter_triggers": list(filter_names),
                    "signal_period": signal_periods.get(primary.signal_name, 14),
                    "extra_periods": [
                        signal_periods.get(s, 14) for s in confirm_names
                    ],
                    "filter_periods": [
                        signal_periods.get(s, 14) for s in filter_names
                    ],
                    "regime_target": regime_target,
                    "confirm_window": 3,
                    "avg_correlation": round(avg_corr, 4),
                    "heuristic_score": round(float(precheck_score), 4),
                    "quality_bonus": round(float(confidence), 4),
                    "screening_edge_bps": round(float(screening_edge), 4),
                    "entry_side_profile": dominant_side,
                    "signal_classes": [primary.signal_class]
                    + [signal_lookup[s].signal_class for s in confirm_names],
                    "precheck_pass": True,
                    "role_layout": role_layout,
                    "family_layout": family_layout,
                    "quarantine_used": any(
                        bool(getattr(s, "quarantine", False))
                        for s in confirm_summaries + filter_summaries
                    ),
                    "hard_stop_loss_atr": 2.5,
                    "tp_atr_mult": 4.0,
                    "trailing_activation_atr": 2.5,
                    "trailing_step_atr": 0.5,
                    "signal_fast_period": signal_periods.get(
                        primary.signal_name, 14
                    ),
                    "signal_slow_period": signal_periods.get(
                        primary.signal_name, 14
                    )
                    * 3,
                    "signal_mult": 3.0,
                    "max_bars": 30,
                    "cooldown_bars": 3,
                }
                candidates.append(combo_base)

                # Also generate "any"-regime variant for regime-specific combos.
                # Regime filtering can kill signal count; the backtest itself
                # determines whether the combo works across all conditions.
                if regime_target != "any":
                    any_variant = dict(combo_base)
                    any_variant["regime_target"] = "any"
                    # Slightly lower heuristic (regime-specific is preferred)
                    any_variant["heuristic_score"] = round(
                        float(precheck_score) * 0.9, 4
                    )
                    candidates.append(any_variant)

    logger.info(
        f"Generated {len(candidates)} candidate combos from {len(primaries)} primaries, "
        f"{len(confirmations)} confirmations, {len(filters)} filters"
    )
    return candidates


# ============================================================================
# COMBO RANKING (Quick Backtest)
# ============================================================================


def rank_combos(
    candidates: list[dict],
    df: pd.DataFrame,
    top_n: int = TOP_COMBOS,
    max_candidates: int = 1500,
) -> list[ComboCandidate]:
    """Backtest candidate combos and rank by score.

    Uses heuristic pre-ranking to cap expensive backtests for speed.
    """
    if max_candidates and len(candidates) > max_candidates:
        sorted_candidates = sorted(
            candidates,
            key=lambda c: float(c.get("heuristic_score", 0.0)),
            reverse=True,
        )
        candidates = sorted_candidates[: int(max_candidates)]
        logger.info(
            f"Phase2 speed cap: evaluating top {len(candidates)} heuristic candidates"
        )

    logger.info(f"Backtesting {len(candidates)} combos...")

    regime_series = _compute_regime_series(df)
    results: list[ComboCandidate] = []

    for idx, combo in enumerate(candidates):
        if (idx + 1) % 50 == 0:
            logger.info(f"  Progress: {idx + 1}/{len(candidates)}")

        try:
            combo_label = combo["signal_trigger"]
            extra_label = "+".join(combo.get("extra_triggers", []))
            filter_label = "+".join(combo.get("filter_triggers", []))
            if extra_label:
                combo_label += "+" + extra_label
            if filter_label:
                combo_label += f" |f={filter_label}"
            result = run_combo_backtest(df, combo)

            if result is None:
                logger.info(
                    f"  {combo_label}: no result (signals < 3 or backtest error)"
                )
                continue
            combo_trades = int(result.get("total_trades", 0) or 0)
            if combo_trades < 3:
                logger.info(f"  {combo_label}: only {combo_trades} trades (need >= 3)")
                continue

            s = score_result(result, n_bars=len(df))
            combo_pnl = float(result.get("total_pnl_pct", 0.0))
            combo_pf = float(result.get("profit_factor", 0.0))
            combo_sharpe = float(result.get("sharpe_ratio", 0.0))
            combo_dd = float(result.get("max_drawdown", 0.0) or 0.0)
            evidence = _combo_evidence_metrics(result.get("trades"), df.index)

            if s <= -999.0:
                logger.info(
                    f"  {combo_label}: score killed | trades={combo_trades} pnl={combo_pnl:+.1f}% dd={combo_dd:.1f}%"
                )
                continue

            if evidence["active_bucket_count"] < 2:
                logger.info(
                    f"  {combo_label}: rejected active_bucket_count={evidence['active_bucket_count']} < 2"
                )
                continue
            if evidence["pnl_concentration_top3"] > 0.85:
                logger.info(
                    f"  {combo_label}: rejected pnl_concentration_top3={evidence['pnl_concentration_top3']:.2f} > 0.85"
                )
                continue

            # SOFT GATE: Phase 2 is pre-optimization — only reject clearly bad combos.
            # Strict filtering happens in Phase 3 (optimizer) and Phase 4 (walk-forward).
            if combo_dd > 35.0:
                logger.info(f"  {combo_label}: rejected DD={combo_dd:.1f}% > 35%")
                continue

            logger.info(
                f"  {combo_label}: PASS | score={s:.4f} pnl={combo_pnl:+.1f}% sharpe={combo_sharpe:.2f} pf={combo_pf:.2f} trades={combo_trades}"
            )

            results.append(
                ComboCandidate(
                    primary=combo["signal_trigger"],
                    confirmations=tuple(combo["extra_triggers"]),
                    filters=tuple(combo.get("filter_triggers", [])),
                    regime=combo["regime_target"],
                    primary_period=combo["signal_period"],
                    confirm_periods=tuple(combo["extra_periods"]),
                    filter_periods=tuple(combo.get("filter_periods", [])),
                    sharpe=round(float(result.get("sharpe_ratio", 0.0)), 4),
                    total_pnl_pct=round(float(result.get("total_pnl_pct", 0.0)), 2),
                    win_rate=round(float(result.get("win_rate", 0.0)), 2),
                    max_drawdown=round(float(result.get("max_drawdown", 0.0)), 2),
                    profit_factor=round(float(result.get("profit_factor", 0.0)), 4),
                    total_trades=int(result.get("total_trades", 0)),
                    score=round(s, 6),
                    correlation_avg=combo.get("avg_correlation", 0.0),
                    quality_score=round(float(combo.get("quality_bonus", 0.0)), 6),
                    role_layout=dict(combo.get("role_layout", {})),
                    family_layout=dict(combo.get("family_layout", {})),
                    quarantine_used=bool(combo.get("quarantine_used", False)),
                    active_bucket_count=int(evidence["active_bucket_count"]),
                    active_bucket_ratio=float(evidence["active_bucket_ratio"]),
                    pnl_concentration_top1=float(evidence["pnl_concentration_top1"]),
                    pnl_concentration_top3=float(evidence["pnl_concentration_top3"]),
                )
            )

        except Exception as e:
            logger.warning(f"  {combo.get('signal_trigger', '?')}: backtest error: {e}")
            continue

    # Sort by composite score first (risk-adjusted), then tiebreakers
    results.sort(
        key=lambda r: (
            r.score,
            r.sharpe,
            r.profit_factor,
            -r.max_drawdown,
            r.total_pnl_pct,
        ),
        reverse=True,
    )
    top = results[:top_n]

    logger.info(f"Ranked {len(results)} successful combos, top {len(top)} selected:")
    for i, r in enumerate(top[:10]):
        confirm_label = "+".join(r.confirmations)
        filter_label = "+".join(r.filters)
        label = r.primary
        if confirm_label:
            label += "+" + confirm_label
        if filter_label:
            label += f" |f={filter_label}"
        logger.info(
            f"  #{i + 1:2d} {label:40s} | score={r.score:.4f} | "
            f"sharpe={r.sharpe:.2f} | pnl={r.total_pnl_pct:+.1f}% | "
            f"wr={r.win_rate:.1f}% | corr={r.correlation_avg:.3f} | q={r.quality_score:.3f} | "
            f"buckets={r.active_bucket_count}/4 | top3={r.pnl_concentration_top3:.2f}"
        )

    return top


# ============================================================================
# I/O
# ============================================================================


def save_combos(
    combos: list[ComboCandidate], corr_matrix: pd.DataFrame, output_dir: Path
) -> Path:
    """Save combo ranking and correlation matrix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase2_combos.json"

    payload = {
        "phase": 2,
        "total_combos_ranked": len(combos),
        "correlation_threshold": CORRELATION_THRESHOLD,
        "combos": [asdict(c) for c in combos],
        "correlation_matrix": {
            "signals": corr_matrix.index.tolist(),
            "matrix": corr_matrix.values.tolist(),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved combos to {output_path}")
    return output_path


def load_combos(path: Path) -> list[ComboCandidate]:
    """Load combo results from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [ComboCandidate(**c) for c in data.get("combos", [])]


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combo Builder — Phase 2 of Strategy Discovery Pipeline"
    )
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument(
        "--input", type=str, default=None, help="Phase 1 screening JSON"
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--top", type=int, default=TOP_COMBOS, help="Top N combos to keep"
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=700,
        help="Max heuristic-ranked candidates to fully backtest",
    )
    args = parser.parse_args()

    # Load Phase 1 results
    input_path = (
        Path(args.input)
        if args.input
        else ROOT / "analysis" / "pipeline_runs" / "latest" / "phase1_screening.json"
    )
    if not input_path.exists():
        logger.error(f"Phase 1 results not found: {input_path}")
        sys.exit(1)

    _, summaries = load_screening(input_path)
    viable = [s for s in summaries if s.viable]
    logger.info(f"Loaded {len(viable)} viable signals from Phase 1")

    if len(viable) < 2:
        logger.error("Need at least 2 viable signals to build combos")
        sys.exit(1)

    # Load data
    data_path = ROOT / "data" / "historical" / f"{args.symbol}USDT_15m.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars")

    # Phase 2a: Correlation matrix
    corr_matrix = compute_signal_correlation(df, viable)

    # Phase 2b: Generate combos
    candidates = generate_combos(viable, corr_matrix)

    # Phase 2c: Rank combos
    ranked = rank_combos(
        candidates, df, top_n=args.top, max_candidates=args.max_candidates
    )

    # Save
    output_dir = (
        Path(args.output)
        if args.output
        else ROOT / "analysis" / "pipeline_runs" / "latest"
    )
    save_combos(ranked, corr_matrix, output_dir)


if __name__ == "__main__":
    main()
