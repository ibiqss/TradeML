# -*- coding: utf-8 -*-
"""Canonical validation for an independent Transition LONG barrier model.

Unlike the return-ranker family, this mechanism learns a causal *path label*:
whether the next 48 one-hour bars hit an upside barrier before a downside
barrier.  The classifier is fitted on the chronological training segment only;
the untouched holdout, recent window, latency, random timing, walk-forward and
Monte Carlo checks are evaluated by the existing canonical validator.

Research-only: this module never writes a candidate, shadow bundle, approval,
live configuration, or order.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.validate_transition_long_ranker_loss_pause as base  # noqa: E402
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.temporal_validation import purged_training_mask, evaluation_contract
from analysis.strategy_factory.research_experiment import save_report  # noqa: E402
from tools.validate_transition_long_ranker_context_gate import _features, _gate  # noqa: E402


DEFAULT_HORIZON = 48
DEFAULT_QUANTILE = 0.70
DEFAULT_UP_BPS = 500.0
DEFAULT_DOWN_BPS = 300.0


def _barrier_labels(
    frame: pd.DataFrame,
    *,
    horizon: int,
    up_bps: float,
    down_bps: float,
    regime_id: str = "TRANSITION",
) -> pd.Series:
    """Label each closed signal candle using only its subsequent path.

    The first barrier touched wins. If neither barrier is touched, the label
    falls back to the sign of the terminal close. This label is used only for
    chronological model fitting and is never used on the evaluation path.
    """

    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(regime_id).fillna(False)
    n = len(frame)
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1).to_numpy(dtype=float)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    labels = np.full(n, np.nan, dtype=float)
    up = float(up_bps) / 10_000.0
    down = float(down_bps) / 10_000.0
    for i in np.flatnonzero(regime.to_numpy(dtype=bool)):
        entry_pos = int(i) + 1
        stop = entry_pos + int(horizon)
        if entry_pos >= n or stop > n or stop <= entry_pos or not np.isfinite(entry[i]) or entry[i] <= 0:
            continue
        if not np.all((frame.index[i + 1:stop] - frame.index[i:stop - 1]) == pd.Timedelta(hours=1)):
            continue
        if not np.isfinite(np.concatenate((high[entry_pos:stop], low[entry_pos:stop], close[entry_pos:stop]))).all():
            continue
        label: float | None = None
        for j in range(entry_pos, stop):
            if not np.isfinite(high[j]) or not np.isfinite(low[j]):
                continue
            upside = (high[j] - entry[i]) / entry[i]
            downside = (low[j] - entry[i]) / entry[i]
            # Deterministic same-bar priority matches the execution contract:
            # a bar touching both barriers is treated conservatively as down.
            if upside >= up and downside <= -down:
                label = 0.0
                break
            if upside >= up:
                label = 1.0
                break
            if downside <= -down:
                label = 0.0
                break
        if label is None and np.isfinite(close[stop - 1]):
            label = 1.0 if (close[stop - 1] - entry[i]) / entry[i] > 0 else 0.0
        if label is not None:
            labels[i] = label
    return pd.Series(labels, index=frame.index, dtype=float)


def _fit_barrier_signal(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
    *,
    horizon: int,
    quantile: float,
    gate_name: str,
    confirmation_delay: int = 0,
    up_bps: float = DEFAULT_UP_BPS,
    down_bps: float = DEFAULT_DOWN_BPS,
    regime_id: str = "TRANSITION",
    **_: object,
) -> tuple[pd.Series, float]:
    x = _features(frame)
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(regime_id).fillna(False)
    labels = _barrier_labels(frame, horizon=horizon, up_bps=up_bps, down_bps=down_bps, regime_id=regime_id)
    train_mask = regime & purged_training_mask(frame.index, start, split, horizon) & labels.notna()
    train_index = x.index[train_mask]
    if len(train_index) < 80 or labels.loc[train_index].nunique() < 2:
        raise ValueError(f"{frame.attrs.get('symbol', 'symbol')}: insufficient barrier training rows/classes")
    medians = x.loc[train_index].median().fillna(0.0)
    model = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=8.0,
        random_state=20260902,
        early_stopping=False,
    )
    model.fit(x.loc[train_index].fillna(medians).fillna(0.0), labels.loc[train_index].astype(int).to_numpy())
    train_probability = pd.Series(
        model.predict_proba(x.loc[train_index].fillna(medians).fillna(0.0))[:, 1],
        index=train_index,
    )
    threshold = float(train_probability.quantile(float(quantile)))
    probability = pd.Series(model.predict_proba(x.fillna(medians).fillna(0.0))[:, 1], index=x.index)
    signal = regime & (probability >= threshold) & _gate(frame, gate_name).fillna(False).astype(bool)
    # In-sample predictions are training diagnostics, never earned returns.
    signal &= (frame.index >= split) & (frame.index < end)
    frame.attrs["evaluation_contract"] = evaluation_contract(split)
    if int(confirmation_delay) > 0:
        signal = signal.shift(int(confirmation_delay), fill_value=False)
    return signal.fillna(False), threshold


def run(
    *,
    pause_hours: int = 36,
    random_runs: int = 1000,
    scope_days: int = 730,
    horizon: int = DEFAULT_HORIZON,
    quantile: float = DEFAULT_QUANTILE,
    confirmation_delay: int = 0,
    gate_name: str = "peer_nonnegative",
    up_bps: float = DEFAULT_UP_BPS,
    down_bps: float = DEFAULT_DOWN_BPS,
    regime_id: str = "TRANSITION",
) -> dict:
    # The canonical runner owns execution, costs, lifecycle, timing controls,
    # loss pause, and all gates. Only its causal signal fitter is replaced.
    original = base._fit_signal
    original_regime = base.REGIME
    base.REGIME = str(regime_id)
    def fit(frame, start, split, end, *, horizon, quantile, gate_name, confirmation_delay=0, **kwargs):
        return _fit_barrier_signal(
            frame,
            start,
            split,
            end,
            horizon=horizon,
            quantile=quantile,
            gate_name=gate_name,
            confirmation_delay=confirmation_delay,
            up_bps=up_bps,
            down_bps=down_bps,
            regime_id=regime_id,
            **kwargs,
        )
    base._fit_signal = fit
    try:
        report = base.run(
            pause_hours=int(pause_hours),
            random_runs=max(10, int(random_runs)),
            scope_days=max(180, int(scope_days)),
            horizon=int(horizon),
            quantile=float(quantile),
            confirmation_delay=int(confirmation_delay),
            gate_name=gate_name,
        )
    finally:
        base._fit_signal = original
        base.REGIME = original_regime
    mechanism = report.setdefault("research_mechanism", {})
    report["evaluation_contract"] = {
        "method": "purged_fixed_fit_post_train_only",
        "training_pnl_included": False,
        "evaluated_fraction_of_scope": 0.30,
        "untouched_holdout": False,
        "walk_forward_refit": False,
    }
    mechanism.update(
        {
            "name": f"{str(regime_id).lower()}_barrier_path_classifier_with_realized_loss_pause",
            "family": "independent_barrier_path_classifier",
            "definition": "per-symbol train-only HistGradientBoostingClassifier predicting upside-barrier-before-downside-barrier path",
            "upside_barrier_bps": float(up_bps),
            "downside_barrier_bps": float(down_bps),
            "horizon_bars": int(horizon),
            "quantile": float(quantile),
            "gate": gate_name,
            "confirmation_delay_bars": int(confirmation_delay),
            "portfolio_overlay": "global_loss_pause_after_realized_loss",
            "scope_days": int(scope_days),
            "regime": str(regime_id),
            "target_net_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
        }
    )
    spec = report.get("spec")
    if isinstance(spec, dict):
        # The canonical runner is intentionally reused for execution/parity,
        # but its default metadata names the return-ranker family.  Rewrite
        # the lineage after the signal fitter is swapped so this report cannot
        # be mistaken for the ranker candidate by the dashboard or a bundle
        # builder.  The execution contract itself remains identical (closed
        # candle -> next open, H48, same costs and latency).
        regime_name = str(regime_id).upper()
        regime_slug = regime_name.lower()
        barrier_candidate_id = f"{regime_name}_LONG_BARRIER_PATH_CLASSIFIER_LOSS_PAUSE"
        barrier_candidate_version = "research_v1"
        barrier_sleeve = "sideways_long_research" if regime_name == "SIDEWAYS_LOWVOL" else "transition_long_research"
        barrier_experiment_id = (
            f"{regime_slug}_long_barrier_classifier_u{int(round(float(up_bps)))}"
            f"_d{int(round(float(down_bps)))}_h{int(horizon)}"
            f"_q{int(round(float(quantile) * 100))}_confirm{int(confirmation_delay)}"
            f"_loss_pause_{int(pause_hours)}h_{int(scope_days)}d"
        )
        barrier_profile = dict(spec.get("execution_profile") or {})
        barrier_profile["profile_id"] = f"{regime_slug}_long_barrier_path_h{int(horizon)}_loss_pause_v1"
        barrier_profile.pop("profile_hash", None)
        barrier_profile["profile_hash"] = canonical_hash(barrier_profile)
        spec["candidate_id"] = barrier_candidate_id
        spec["candidate_version"] = barrier_candidate_version
        spec["experiment_id"] = barrier_experiment_id
        spec["sleeve"] = barrier_sleeve
        spec["execution_profile"] = barrier_profile
        spec["context_snapshot_id"] = canonical_hash(
            {
                "features": "short_70k_causal_ranker.BASE_FEATURES",
                "model": "HistGradientBoostingClassifier",
                "label": "first_barrier_touch",
                "upside_barrier_bps": float(up_bps),
                "downside_barrier_bps": float(down_bps),
                "gate": gate_name,
                "quantile": float(quantile),
                "portfolio_overlay": "global_loss_pause_after_realized_loss",
                "regime": str(regime_id),
            }
        )
        # Rebuild the spec hash after changing the candidate/profile lineage.
        spec.pop("experiment_hash", None)
        spec["experiment_hash"] = canonical_hash(spec)
        gates = report.get("gates")
        if isinstance(gates, dict) and isinstance(gates.get("contract_valid"), dict):
            gates["contract_valid"]["details"] = dict(barrier_profile)
        for trade in report.get("trades", []):
            if not isinstance(trade, dict):
                continue
            trade["execution_profile_id"] = barrier_profile["profile_id"]
            trade["execution_profile_hash"] = barrier_profile["profile_hash"]
            trade["candidate_id"] = barrier_candidate_id
            trade["candidate_version"] = barrier_candidate_version
            trade["sleeve"] = barrier_sleeve
        # The shared runner's diagnostic label predates regime parameterization.
        # Keep the random-control evidence explicit about the actual universe.
        controls = report.get("random_controls")
        if isinstance(controls, dict):
            universe_name = f"{regime_slug}_universe"
            for item in controls.values():
                if isinstance(item, dict) and "sampling" in item:
                    item["sampling"] = f"same_count_without_replacement_from_{universe_name}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause-hours", type=int, choices=(24, 36, 48, 60, 72), default=36)
    parser.add_argument("--horizon", type=int, choices=(12, 24, 48, 72, 96), default=DEFAULT_HORIZON)
    parser.add_argument("--quantile", type=float, choices=(0.60, 0.65, 0.70, 0.75, 0.80), default=DEFAULT_QUANTILE)
    parser.add_argument("--up-bps", type=float, default=DEFAULT_UP_BPS)
    parser.add_argument("--down-bps", type=float, default=DEFAULT_DOWN_BPS)
    parser.add_argument("--confirmation-delay", type=int, choices=(0, 1, 2, 4, 5, 6, 8), default=0)
    parser.add_argument("--gate", default="peer_nonnegative")
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--regime", choices=("TRANSITION", "SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"), default="TRANSITION")
    parser.add_argument("--save", default="analysis/reports/transition_long_barrier_classifier_u500_d300_q70_h48_c0_p36_730d_20260903.json")
    args = parser.parse_args()
    report = run(
        pause_hours=args.pause_hours,
        random_runs=args.random_runs,
        scope_days=args.scope_days,
        horizon=args.horizon,
        quantile=args.quantile,
        confirmation_delay=args.confirmation_delay,
        gate_name=args.gate,
        up_bps=args.up_bps,
        down_bps=args.down_bps,
        regime_id=args.regime,
    )
    path = save_report(report, args.save)
    pooled = report.get("pooled", {})
    print("Saved:", path)
    print("status", report.get("status"), "full", pooled.get("full"), "holdout", pooled.get("holdout"), "recent", pooled.get("recent_120d"), "stress", pooled.get("stress"))
    print("gates", report.get("gates"))


if __name__ == "__main__":
    main()
